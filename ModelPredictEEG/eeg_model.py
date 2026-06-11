"""
EEG Cognitive Performance Prediction Model
===========================================
Multi-target prediction of:
  1. Critical Thinking Level (CTL)  — continuous score + 3-class level
  2. Working Memory Level (WML)     — continuous score + 3-class level
  3. Cognitive Performance Index (CPI) — continuous score + 3-class level

Pipeline:
  - Feature engineering from raw EEG band powers
  - Robust preprocessing (StandardScaler)
  - Regression:       Random Forest + Gradient Boosting + Ridge     → Voting Ensemble
  - Classification:   Random Forest + Gradient Boosting + Logistic  → Voting Ensemble
  - Checkpoint logic: skips training if saved models already exist
  - Inference:        predict CTL / WML / CPI for any new subject
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    VotingRegressor, VotingClassifier,
)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, r2_score, mean_squared_error,
    classification_report, confusion_matrix, accuracy_score,
)
import pickle

# ─── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "eeg_cognitive_dataset.csv")
OUTPUT_DIR   = BASE_DIR
MODEL_DIR    = os.path.join(BASE_DIR, "saved_models")
os.makedirs(MODEL_DIR, exist_ok=True)

TARGETS = {
    "CTL": {"score": "CTL_score", "level": "CTL_level"},
    "WML": {"score": "WML_score", "level": "WML_level"},
    "CPI": {"score": "CPI_score", "level": "CPI_level"},
}

RANDOM_STATE = 42
TEST_SIZE    = 0.2


# ─── FEATURE HELPERS ───────────────────────────────────────────────────────────
def get_feature_columns(df):
    exclude = {
        "subject_id", "task_type", "eyes_condition", "recording_quality",
        "CTL_score", "WML_score", "CPI_score",
        "CTL_level", "WML_level", "CPI_level",
    }
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in exclude]


def encode_categoricals(df):
    df = df.copy()
    df = pd.get_dummies(df, columns=["task_type", "eyes_condition"], drop_first=False)
    df["recording_quality_good"] = (df["recording_quality"] == "good").astype(int)
    df.drop(columns=["recording_quality"], inplace=True)
    return df


# ─── MODEL BUILDERS ────────────────────────────────────────────────────────────
def build_regression_ensemble():
    rf  = RandomForestRegressor(n_estimators=200, max_depth=10,
                                min_samples_leaf=3, random_state=RANDOM_STATE)
    gb  = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                    max_depth=5, random_state=RANDOM_STATE)
    rr  = Ridge(alpha=10.0)
    ensemble = VotingRegressor(estimators=[("rf", rf), ("gb", gb), ("ridge", rr)])
    return Pipeline([("scaler", StandardScaler()), ("model", ensemble)])


def build_classification_ensemble():
    rf  = RandomForestClassifier(n_estimators=200, max_depth=10,
                                 min_samples_leaf=3, random_state=RANDOM_STATE,
                                 class_weight="balanced")
    gb  = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                     max_depth=5, random_state=RANDOM_STATE)
    lr  = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced",
                             random_state=RANDOM_STATE)
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb), ("lr", lr)],
        voting="soft",
    )
    return Pipeline([("scaler", StandardScaler()), ("model", ensemble)])


# ─── TRAINING ──────────────────────────────────────────────────────────────────
def train_and_evaluate(df, feature_cols):
    X       = df[feature_cols].fillna(0)
    results = {}

    for target_name, target_cols in TARGETS.items():
        print(f"\n{'='*60}\n  TARGET: {target_name}\n{'='*60}")

        # Regression
        y_reg = df[target_cols["score"]].values
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        reg_pipe = build_regression_ensemble()
        print(f"\n[Regression] Training for {target_name}...")
        reg_pipe.fit(X_tr, y_tr)
        y_pred_reg = reg_pipe.predict(X_te)

        reg_metrics = {
            "MAE":  mean_absolute_error(y_te, y_pred_reg),
            "RMSE": np.sqrt(mean_squared_error(y_te, y_pred_reg)),
            "R2":   r2_score(y_te, y_pred_reg),
        }
        cv_r2 = cross_val_score(build_regression_ensemble(), X, y_reg,
                                cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
                                scoring="r2")
        reg_metrics["CV_R2_mean"] = cv_r2.mean()
        reg_metrics["CV_R2_std"]  = cv_r2.std()
        print(f"  R²={reg_metrics['R2']:.4f}  MAE={reg_metrics['MAE']:.3f}  CV R²={cv_r2.mean():.4f}")

        # Classification
        y_cls     = df[target_cols["level"]].astype(str).values
        le        = LabelEncoder()
        y_cls_enc = le.fit_transform(y_cls)
        X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
            X, y_cls_enc, test_size=TEST_SIZE,
            random_state=RANDOM_STATE, stratify=y_cls_enc
        )
        cls_pipe = build_classification_ensemble()
        print(f"\n[Classification] Training for {target_name}...")
        cls_pipe.fit(X_tr_c, y_tr_c)
        y_pred_cls = cls_pipe.predict(X_te_c)
        acc    = accuracy_score(y_te_c, y_pred_cls)
        cv_acc = cross_val_score(build_classification_ensemble(), X, y_cls_enc,
                                 cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                                 scoring="accuracy")
        print(f"  Accuracy={acc:.4f}  CV Acc={cv_acc.mean():.4f}")
        print(classification_report(y_te_c, y_pred_cls,
                                    target_names=le.classes_, zero_division=0))

        results[target_name] = {
            "reg_pipe": reg_pipe, "cls_pipe": cls_pipe, "label_encoder": le,
            "reg_metrics": reg_metrics,
            "cls_accuracy": acc,
            "cv_acc_mean": cv_acc.mean(), "cv_acc_std": cv_acc.std(),
            "y_test_reg": y_te, "y_pred_reg": y_pred_reg,
            "y_test_cls": y_te_c, "y_pred_cls": y_pred_cls,
            "cm": confusion_matrix(y_te_c, y_pred_cls),
            "class_names": le.classes_,
            "feature_cols": feature_cols,
        }

        # Save
        with open(os.path.join(MODEL_DIR, f"{target_name}_regressor.pkl"),    "wb") as f: pickle.dump(reg_pipe, f)
        with open(os.path.join(MODEL_DIR, f"{target_name}_classifier.pkl"),   "wb") as f: pickle.dump(cls_pipe, f)
        with open(os.path.join(MODEL_DIR, f"{target_name}_label_encoder.pkl"),"wb") as f: pickle.dump(le, f)

    return results


# ─── INFERENCE ─────────────────────────────────────────────────────────────────
def predict_new_subject(eeg_features: dict, model_dir=MODEL_DIR):
    """
    Predict CTL, WML, CPI for a new subject.

    Parameters
    ----------
    eeg_features : dict
        Keys must match the feature columns used during training.
        Any missing derived features are filled with 0 automatically.

    Returns
    -------
    dict  e.g. {"CTL": {"score": 62.4, "level": "Medium"}, ...}
    """
    predictions = {}
    for target in ["CTL", "WML", "CPI"]:
        # Support both naming conventions (_reg / _regressor)
        def load(a, b):
            p = os.path.join(model_dir, a)
            return pickle.load(open(p if os.path.exists(p) else os.path.join(model_dir, b), "rb"))

        reg = load(f"{target}_regressor.pkl",    f"{target}_reg.pkl")
        clf = load(f"{target}_classifier.pkl",   f"{target}_cls.pkl")
        le  = load(f"{target}_label_encoder.pkl",f"{target}_le.pkl")

        X_new     = pd.DataFrame([eeg_features])
        score     = reg.predict(X_new)[0]
        level     = le.inverse_transform(clf.predict(X_new))[0]
        predictions[target] = {"score": round(float(score), 2), "level": level}

    return predictions


# ─── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  EEG COGNITIVE PERFORMANCE PREDICTION MODEL")
    print("=" * 60)

    # ── Step 1: Dataset ──────────────────────────────────────────────────────
    if os.path.exists(DATASET_PATH):
        print("\n[1/4] Dataset found — loading from disk...")
        df = pd.read_csv(DATASET_PATH)
    else:
        print("\n[1/4] Generating EEG dataset...")
        from eeg_dataset_generator import generate_full_dataset
        df = generate_full_dataset()
        df.to_csv(DATASET_PATH, index=False)
    print(f"  Shape: {df.shape}")

    # ── Step 2: Features ─────────────────────────────────────────────────────
    print("\n[2/4] Preparing features...")
    df           = encode_categoricals(df)
    feature_cols = get_feature_columns(df)
    X            = df[feature_cols].fillna(0)
    print(f"  Total features: {len(feature_cols)}")

    # ── Step 3: Load saved models OR train from scratch ───────────────────────
    print("\n[3/4] Checking saved models...")
    results = {}

    for tname, target_cols in TARGETS.items():
        # Accept both file-naming conventions
        def find(a, b):
            pa, pb = os.path.join(MODEL_DIR, a), os.path.join(MODEL_DIR, b)
            return pa if os.path.exists(pa) else (pb if os.path.exists(pb) else None)

        reg_file = find(f"{tname}_regressor.pkl",    f"{tname}_reg.pkl")
        cls_file = find(f"{tname}_classifier.pkl",   f"{tname}_cls.pkl")
        le_file  = find(f"{tname}_label_encoder.pkl",f"{tname}_le.pkl")

        if reg_file and cls_file and le_file:
            print(f"  {tname}: found on disk — skipping training.")
            with open(reg_file, "rb") as f: reg_pipe = pickle.load(f)
            with open(cls_file, "rb") as f: cls_pipe = pickle.load(f)
            with open(le_file,  "rb") as f: le       = pickle.load(f)

            y_reg     = df[target_cols["score"]].values
            y_cls_enc = le.transform(df[target_cols["level"]].astype(str).values)

            _, X_te,   _, y_te   = train_test_split(X, y_reg,     test_size=TEST_SIZE, random_state=RANDOM_STATE)
            _, X_te_c, _, y_te_c = train_test_split(X, y_cls_enc, test_size=TEST_SIZE,
                                                     random_state=RANDOM_STATE, stratify=y_cls_enc)
            y_pred_reg = reg_pipe.predict(X_te)
            y_pred_cls = cls_pipe.predict(X_te_c)

            results[tname] = {
                "reg_pipe": reg_pipe, "cls_pipe": cls_pipe, "label_encoder": le,
                "reg_metrics": {
                    "MAE":        mean_absolute_error(y_te, y_pred_reg),
                    "RMSE":       np.sqrt(mean_squared_error(y_te, y_pred_reg)),
                    "R2":         r2_score(y_te, y_pred_reg),
                    "CV_R2_mean": 0.0, "CV_R2_std": 0.0,
                },
                "cls_accuracy": accuracy_score(y_te_c, y_pred_cls),
                "cv_acc_mean": 0.0, "cv_acc_std": 0.0,
                "y_test_reg": y_te,   "y_pred_reg": y_pred_reg,
                "y_test_cls": y_te_c, "y_pred_cls": y_pred_cls,
                "cm":          confusion_matrix(y_te_c, y_pred_cls),
                "class_names": le.classes_,
                "feature_cols": feature_cols,
            }
        else:
            print(f"  {tname}: no saved model — training now...")
            results.update(train_and_evaluate(df, feature_cols))

    # ── Step 4: Predict on a new subject ─────────────────────────────────────
    print("\n[4/4] Running prediction on new subject...")

    # -------------------------------------------------------------------------
    # EDIT THESE VALUES with your actual EEG band power readings (in µV²).
    # Format:  "<Channel>_<band>": value
    # Channels: Fp1 Fp2 F3 F4 F7 F8 Fz C3 C4 Cz P3 P4 Pz O1 O2
    # Bands:    delta  theta  alpha  beta  gamma
    # -------------------------------------------------------------------------
    new_subject = {
        "Fp1_delta": 18.5, "Fp1_theta": 12.3, "Fp1_alpha":  9.1, "Fp1_beta": 14.2, "Fp1_gamma": 4.5,
        "Fp2_delta": 17.8, "Fp2_theta": 11.9, "Fp2_alpha":  9.8, "Fp2_beta": 15.1, "Fp2_gamma": 4.8,
        "F3_delta":  20.1, "F3_theta":  13.5, "F3_alpha":   8.7, "F3_beta":  13.8, "F3_gamma":  3.9,
        "F4_delta":  19.4, "F4_theta":  12.8, "F4_alpha":   9.2, "F4_beta":  14.5, "F4_gamma":  4.1,
        "F7_delta":  22.0, "F7_theta":  11.0, "F7_alpha":  10.5, "F7_beta":  12.0, "F7_gamma":  3.5,
        "F8_delta":  21.3, "F8_theta":  10.8, "F8_alpha":  10.2, "F8_beta":  12.5, "F8_gamma":  3.7,
        "Fz_delta":  18.0, "Fz_theta":  14.0, "Fz_alpha":   8.5, "Fz_beta":  15.0, "Fz_gamma":  4.3,
        "C3_delta":  17.0, "C3_theta":  10.5, "C3_alpha":  11.0, "C3_beta":  13.0, "C3_gamma":  3.8,
        "C4_delta":  16.8, "C4_theta":  10.2, "C4_alpha":  11.3, "C4_beta":  13.5, "C4_gamma":  4.0,
        "Cz_delta":  17.5, "Cz_theta":  11.5, "Cz_alpha":  10.0, "Cz_beta":  14.0, "Cz_gamma":  4.2,
        "P3_delta":  15.0, "P3_theta":   9.0, "P3_alpha":  13.0, "P3_beta":  11.0, "P3_gamma":  3.2,
        "P4_delta":  15.5, "P4_theta":   9.2, "P4_alpha":  13.5, "P4_beta":  11.5, "P4_gamma":  3.4,
        "Pz_delta":  16.0, "Pz_theta":   9.5, "Pz_alpha":  12.5, "Pz_beta":  11.8, "Pz_gamma":  3.3,
        "O1_delta":  14.0, "O1_theta":   8.0, "O1_alpha":  18.0, "O1_beta":   9.0, "O1_gamma":  2.8,
        "O2_delta":  14.5, "O2_theta":   8.2, "O2_alpha":  17.5, "O2_beta":   9.5, "O2_gamma":  2.9,
        # Metadata
        "age": 25,
        "session_duration_min": 30.0,
        # Task type — set ONE to 1, the rest to 0
        "task_type_n_back_2":        1,
        "task_type_stroop":          0,
        "task_type_raven_matrices":  0,
        "task_type_digit_span":      0,
        "task_type_tower_of_london": 0,
        # Eyes condition — set ONE to 1
        "eyes_condition_eyes_open":   1,
        "eyes_condition_eyes_closed": 0,
        # Recording quality
        "recording_quality_good": 1,
    }

    # Fill any derived features the model expects (theta/alpha ratio etc.) with 0
    new_subject_full = {col: new_subject.get(col, 0.0) for col in feature_cols}

    preds = predict_new_subject(new_subject_full)

    print("\n" + "=" * 42)
    print("  PREDICTION RESULTS FOR NEW SUBJECT")
    print("=" * 42)
    for target, result in preds.items():
        bar = "█" * int(result["score"] / 5)
        print(f"  {target}:  {result['score']:5.1f}/100  {bar:<20}  [{result['level']}]\n")
    print("=" * 42)
    print("\n✓ Done!")