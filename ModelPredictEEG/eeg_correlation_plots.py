"""
EEG Cognitive Performance – Correlation Plots
==============================================
Generates 3 scatter plots showing pairwise correlations between:
  • CTL vs WML
  • CTL vs CPI
  • WML vs CPI

Each point is colour-coded by the level of the Y-axis metric (Low/Medium/High).
A linear regression line + Pearson r / p-value annotation are overlaid.

Usage
-----
    python eeg_correlation_plots.py                       # auto-finds dataset
    python eeg_correlation_plots.py path/to/dataset.csv   # explicit path
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ── Locate dataset ─────────────────────────────────────────────────────────────
if len(sys.argv) > 1:
    CSV_PATH = sys.argv[1]
else:
    # Try next to this script first, then cwd
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_cognitive_dataset.csv"),
        "eeg_cognitive_dataset.csv",
    ]
    CSV_PATH = next((p for p in candidates if os.path.exists(p)), None)

if CSV_PATH is None or not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        "Cannot locate 'eeg_cognitive_dataset.csv'.\n"
        "Pass its path as an argument:  python eeg_correlation_plots.py <path>"
    )

print(f"Loading dataset from: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"  Rows: {len(df):,}  |  Columns: {df.shape[1]}")

# ── Validate required columns ───────────────────────────────────────────────────
REQUIRED = ["CTL_score", "WML_score", "CPI_score",
            "CTL_level", "WML_level", "CPI_level"]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

# ── Palette & ordering ─────────────────────────────────────────────────────────
LEVEL_ORDER  = ["Low", "Medium", "High"]
LEVEL_COLORS = {
    "Low":    "#EF5350",   # vivid red
    "Medium": "#FFA726",   # amber
    "High":   "#66BB6A",   # green
}
EDGE_COLOR   = "#1a1a2e"
BG_COLOR     = "#0f0f1a"
PANEL_COLOR  = "#16213e"
TEXT_COLOR   = "#e0e0f0"
GRID_COLOR   = "#1f2b4a"
REG_COLOR    = "#00d4ff"

# ── Plot pairs ─────────────────────────────────────────────────────────────────
PAIRS = [
    ("CTL_score", "WML_score", "CTL_level", "Critical Thinking (CTL)", "Working Memory (WML)"),
    ("CTL_score", "CPI_score", "CTL_level", "Critical Thinking (CTL)", "Cognitive Performance (CPI)"),
    ("WML_score", "CPI_score", "WML_level", "Working Memory (WML)",    "Cognitive Performance (CPI)"),
]

# ── Figure layout ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(19, 6.5))
fig.patch.set_facecolor(BG_COLOR)

for ax, (x_col, y_col, color_col, x_label, y_label) in zip(axes, PAIRS):
    ax.set_facecolor(PANEL_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)

    x = df[x_col].values
    y = df[y_col].values

    # ── Scatter, layered by level ──────────────────────────────────────────────
    for level in LEVEL_ORDER:
        mask = df[color_col].str.strip() == level
        if mask.sum() == 0:
            continue
        ax.scatter(
            x[mask], y[mask],
            c=LEVEL_COLORS[level],
            edgecolors=EDGE_COLOR,
            linewidths=0.4,
            s=55,
            alpha=0.82,
            label=level,
            zorder=3,
        )

    # ── Regression line ────────────────────────────────────────────────────────
    slope, intercept, r_value, p_value, _ = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 300)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color=REG_COLOR, linewidth=2.0,
            linestyle="-", zorder=4, label=f"Fit (r={r_value:.3f})")

    # Confidence band (±1 SE of the fit)
    n      = len(x)
    x_mean = x.mean()
    se     = np.sqrt(
        (np.sum((y - (slope * x + intercept)) ** 2) / (n - 2)) *
        (1 / n + (x_line - x_mean) ** 2 / np.sum((x - x_mean) ** 2))
    )
    t_crit = stats.t.ppf(0.975, df=n - 2)
    ax.fill_between(x_line, y_line - t_crit * se, y_line + t_crit * se,
                    color=REG_COLOR, alpha=0.12, zorder=2)

    # ── Stats annotation ───────────────────────────────────────────────────────
    p_str = f"p < 0.001" if p_value < 0.001 else f"p = {p_value:.4f}"
    stat_txt = f"r = {r_value:.3f}\n{p_str}\nn = {n:,}"
    ax.text(0.04, 0.96, stat_txt,
            transform=ax.transAxes,
            fontsize=9.5, color=TEXT_COLOR,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#0a0a1a",
                      edgecolor=REG_COLOR, alpha=0.85))

    # ── Axis labels & ticks ────────────────────────────────────────────────────
    ax.set_xlabel(x_label, color=TEXT_COLOR, fontsize=11, labelpad=8)
    ax.set_ylabel(y_label, color=TEXT_COLOR, fontsize=11, labelpad=8)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)

    # ── Per-panel legend ───────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(facecolor=LEVEL_COLORS[lv], edgecolor=EDGE_COLOR,
                       label=f"{lv} {color_col.replace('_level','')}")
        for lv in LEVEL_ORDER if (df[color_col].str.strip() == lv).any()
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5,
              facecolor="#0a0a1a", edgecolor=GRID_COLOR,
              labelcolor=TEXT_COLOR, framealpha=0.85)

# ── Super title ────────────────────────────────────────────────────────────────
fig.suptitle(
    "EEG Cognitive Metrics — Pairwise Correlation",
    color=TEXT_COLOR, fontsize=16, fontweight="bold", y=1.01,
    fontfamily="DejaVu Sans",
)

# ── Subtitle row ──────────────────────────────────────────────────────────────
fig.text(0.5, -0.01,
         "CTL = Critical Thinking Level  |  WML = Working Memory Level  |  CPI = Cognitive Performance Index\n"
         "Colour = cognitive level of the X-axis metric  |  Shaded band = 95 % CI of the regression",
         ha="center", color="#8899bb", fontsize=9)

plt.tight_layout(pad=2.0)

# ── Save ───────────────────────────────────────────────────────────────────────
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_correlation_plots.png")
plt.savefig(OUT_PATH, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
print(f"\nPlot saved → {OUT_PATH}")
plt.show()
