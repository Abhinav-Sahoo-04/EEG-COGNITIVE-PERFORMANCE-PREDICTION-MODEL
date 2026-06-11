"""
EEG Cognitive Scores — Connected Line Plots
============================================
3 panels:
  CTL (x) vs WML (y)
  CTL (x) vs CPI (y)
  WML (x) vs CPI (y)

Points sorted by X-axis score, then connected with a line.
This directly shows: as X rises, does Y rise too?
"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import pearsonr

# ── Locate dataset ─────────────────────────────────────────────────────────────
if len(sys.argv) > 1:
    CSV_PATH = sys.argv[1]
else:
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_cognitive_dataset.csv"),
        "eeg_cognitive_dataset.csv",
    ]
    CSV_PATH = next((p for p in candidates if os.path.exists(p)), None)

if CSV_PATH is None or not os.path.exists(CSV_PATH):
    raise FileNotFoundError("Cannot locate 'eeg_cognitive_dataset.csv'.")

df = pd.read_csv(CSV_PATH).reset_index(drop=True)
print(f"Loaded {len(df)} subjects")

# ── Theme ──────────────────────────────────────────────────────────────────────
BG    = "#0d1117"
PANEL = "#161b22"
GRID  = "#21262d"
TEXT  = "#e6edf3"
MUTED = "#8b949e"

PAIRS = [
    ("CTL_score", "WML_score", "#58a6ff", "#3fb950", "CTL Score", "WML Score", "CTL vs WML"),
    ("CTL_score", "CPI_score", "#58a6ff", "#f78166", "CTL Score", "CPI Score", "CTL vs CPI"),
    ("WML_score", "CPI_score", "#3fb950", "#f78166", "WML Score", "CPI Score", "WML vs CPI"),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(BG)
fig.suptitle("Cognitive Score Correlation — As X rises, does Y rise?",
             color=TEXT, fontsize=15, fontweight="bold", y=1.02)

for ax, (xcol, ycol, xc, yc, xlabel, ylabel, title) in zip(axes, PAIRS):
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)

    # Sort by X so the line moves left to right as X increases
    dfs = df[[xcol, ycol]].sort_values(xcol).reset_index(drop=True)
    x   = dfs[xcol].values
    y   = dfs[ycol].values

    # ── Shaded band between the two scores ──────────────────────────────────
    ax.fill_between(x, x, y,
                    where=(y >= x), alpha=0.08, color=yc,
                    label=f"{ylabel} > {xlabel}")
    ax.fill_between(x, x, y,
                    where=(y < x),  alpha=0.08, color=xc,
                    label=f"{xlabel} > {ylabel}")

    # ── Reference diagonal (y = x means perfect correlation) ────────────────
    lim_min = min(x.min(), y.min()) - 5
    lim_max = max(x.max(), y.max()) + 5
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            color="#444c56", linewidth=1.2, linestyle=":",
            label="Perfect correlation (y=x)")

    # ── Connected Y line ─────────────────────────────────────────────────────
    ax.plot(x, y, color=yc, linewidth=2.0, alpha=0.85,
            label=ylabel, zorder=4)

    # ── Dots for each subject ────────────────────────────────────────────────
    ax.scatter(x, y, color=yc, s=28, edgecolors=BG,
               linewidths=0.5, zorder=5, alpha=0.9)

    # ── Trend line (smoothed) ────────────────────────────────────────────────
    from scipy.ndimage import uniform_filter1d
    w = max(3, len(x) // 6)
    y_smooth = uniform_filter1d(y, size=w)
    ax.plot(x, y_smooth, color="#ffffff", linewidth=1.8,
            linestyle="--", alpha=0.5, label="Trend (smoothed)", zorder=6)

    # ── Pearson r annotation ─────────────────────────────────────────────────
    r, p = pearsonr(x, y)
    p_str = "p<0.001" if p < 0.001 else f"p={p:.3f}"
    direction = "↑ rises together" if r > 0.5 else ("↓ opposite" if r < -0.3 else "~ no clear trend")
    ax.text(0.04, 0.96,
            f"r = {r:+.3f}\n{p_str}\n{direction}",
            transform=ax.transAxes, fontsize=10,
            color=TEXT, fontfamily="monospace", va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BG,
                      edgecolor=yc, alpha=0.9))

    # ── Axis styling ─────────────────────────────────────────────────────────
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel(f"{xlabel}  →  (sorted low to high)", color=TEXT, fontsize=10, labelpad=6)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=10, labelpad=6)
    ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", pad=8)
    ax.tick_params(colors=TEXT, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)

    ax.legend(loc="lower right", fontsize=8,
              facecolor=BG, edgecolor=GRID, labelcolor=TEXT, framealpha=0.85)

fig.text(0.5, -0.04,
         "X-axis = one cognitive score sorted low→high  |  Y-axis = paired score for same subject\n"
         "Dotted diagonal = perfect 1:1 line  |  If Y-line hugs the diagonal → strong correlation",
         ha="center", color=MUTED, fontsize=9)

plt.tight_layout(pad=2.5)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_score_line.png")
plt.savefig(OUT, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"Saved → {OUT}")
plt.show()
