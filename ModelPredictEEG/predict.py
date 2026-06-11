import pandas as pd
import pickle
import os

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")

def predict_from_csv(csv_path):
    df = pd.read_csv(csv_path)

    # Drop non-feature columns if present
    drop_cols = ["subject_id", "CTL_score", "WML_score", "CPI_score",
                 "CTL_level", "WML_level", "CPI_level", "recording_quality"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # One-hot encode if raw columns still present
    if "task_type" in df.columns:
        df = pd.get_dummies(df, columns=["task_type", "eyes_condition"])
    if "recording_quality_good" not in df.columns:
        df["recording_quality_good"] = 1

    results = []
    for target in ["CTL", "WML", "CPI"]:
        reg = pickle.load(open(f"{MODEL_DIR}/{target}_reg.pkl", "rb"))
        cls = pickle.load(open(f"{MODEL_DIR}/{target}_cls.pkl", "rb"))
        le  = pickle.load(open(f"{MODEL_DIR}/{target}_le.pkl",  "rb"))

        scores = reg.predict(df).round(2)
        levels = le.inverse_transform(cls.predict(df))

        df[f"{target}_score"] = scores
        df[f"{target}_level"] = levels

    print(df[["CTL_score","CTL_level","WML_score","WML_level","CPI_score","CPI_level"]])
    df.to_csv("predictions_output.csv", index=False)
    print("\nSaved → predictions_output.csv")

predict_from_csv("your_new_data.csv")   # ← change this to your file