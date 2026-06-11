"""
EEG Cognitive Correlation – Rise & Fall Together
=================================================
One single plot. All 3 metrics (CTL, WML, CPI) drawn for every subject,
sorted by subject index. If they rise and fall together → correlated.

Panel 1 : Raw lines  – you see if they move together
Panel 2 : Smoothed   – clearer trend without noise
Panel 3 : Normalized – all start at same point, drift shows divergence
"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.ndimage import uniform_filter1d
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
df = df.head(40) 
print(f"Loaded {len(df)} subjects")

ctl = df["CTL_score"].values
wml = df["WML_score"].values
cpi = df["CPI_score"].values
xs  = np.arange(len(df))

# ── Theme ──────────────────────────────────────────────────────────────────────
BG    = "#0d1117"
PANEL = "#161b22"
GRID  = "#21262d"
TEXT  = "#e6edf3"
MUTED = "#8b949e"
C = {"CTL": "#58a6ff", "WML": "#3fb950", "CPI": "#f78166"}

def r_label(a, b, name_a, name_b):
    r, p = pearsonr(a, b)
    p_str = "p<0.001" if p < 0.001 else f"p={p:.3f}"
    return f"{name_a}↔{name_b}  r={r:+.3f}  ({p_str})"

# ── Figure ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(15, 13), sharex=False)
fig.patch.set_facecolor(BG)
fig.suptitle("If one goes up — do the others follow?\nCTL · WML · CPI across subjects",
             color=TEXT, fontsize=15, fontweight="bold", y=0.99)

# ══════════════════════════════════════════════════════════════════════
# PANEL 1 — Raw lines, same subject order
# KEY IDEA: all 3 lines drawn for every subject in the same order.
#           Peaks and valleys that line up = correlation.
# ══════════════════════════════════════════════════════════════════════
ax = axes[0]
ax.set_facecolor(PANEL)
ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
ax.set_axisbelow(True)

for name, vals in [("CTL", ctl), ("WML", wml), ("CPI", cpi)]:
    ax.plot(xs, vals, color=C[name], linewidth=1.6, alpha=0.9, label=name)
    ax.fill_between(xs, vals, alpha=0.07, color=C[name])

ax.set_title("① Raw scores — watch if peaks & valleys align across all 3 lines",
             color=MUTED, fontsize=10, loc="left", pad=5)
ax.set_ylabel("Score (0–100)", color=TEXT, fontsize=10)
ax.set_ylim(0, 110)
ax.set_xlabel("Subject index  →", color=MUTED, fontsize=9)

# Annotate r values
for i, (a, b, na, nb) in enumerate([
        (ctl, wml, "CTL", "WML"),
        (ctl, cpi, "CTL", "CPI"),
        (wml, cpi, "WML", "CPI")]):
    ax.text(0.01, 0.97 - i*0.10, r_label(a, b, na, nb),
            transform=ax.transAxes, fontsize=8.5, color=TEXT,
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG,
                      edgecolor=GRID, alpha=0.85))

ax.legend(loc="upper right", fontsize=10, facecolor=BG,
          edgecolor=GRID, labelcolor=TEXT)
ax.tick_params(colors=TEXT, labelsize=8)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)

# ══════════════════════════════════════════════════════════════════════
# PANEL 2 — Smoothed (rolling average, window=7)
# KEY IDEA: noise removed. The trend becomes obvious.
#           If CTL trend rises → WML/CPI trend should also rise.
# ══════════════════════════════════════════════════════════════════════
ax = axes[1]
ax.set_facecolor(PANEL)
ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
ax.set_axisbelow(True)

w = max(3, len(df) // 8)   # adaptive window
for name, vals in [("CTL", ctl), ("WML", wml), ("CPI", cpi)]:
    smooth = uniform_filter1d(vals, size=w)
    ax.plot(xs, smooth, color=C[name], linewidth=2.4, alpha=0.95, label=name)
    ax.fill_between(xs, smooth, alpha=0.09, color=C[name])
    # faint raw underneath
    ax.plot(xs, vals, color=C[name], linewidth=0.6, alpha=0.25)

ax.set_title(f"② Smoothed trend (window={w} subjects) — rising together = positively correlated",
             color=MUTED, fontsize=10, loc="left", pad=5)
ax.set_ylabel("Score (0–100)", color=TEXT, fontsize=10)
ax.set_ylim(0, 110)
ax.set_xlabel("Subject index  →", color=MUTED, fontsize=9)
ax.legend(loc="upper right", fontsize=10, facecolor=BG,
          edgecolor=GRID, labelcolor=TEXT)
ax.tick_params(colors=TEXT, labelsize=8)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)

# ══════════════════════════════════════════════════════════════════════
# PANEL 3 — Normalised (0–1) so all 3 start on equal footing
# KEY IDEA: removes scale difference.
#           If lines track each other closely → strong correlation.
#           If they diverge → weak correlation.
# ══════════════════════════════════════════════════════════════════════
ax = axes[2]
ax.set_facecolor(PANEL)
ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
ax.set_axisbelow(True)

def norm(v): return (v - v.min()) / (v.max() - v.min() + 1e-9)

for name, vals in [("CTL", ctl), ("WML", wml), ("CPI", cpi)]:
    n_vals = norm(vals)
    smooth = uniform_filter1d(n_vals, size=w)
    ax.plot(xs, smooth, color=C[name], linewidth=2.4, alpha=0.95, label=name)
    ax.fill_between(xs, smooth, alpha=0.09, color=C[name])
    ax.plot(xs, n_vals, color=C[name], linewidth=0.6, alpha=0.22)

ax.set_title("③ Normalised (0–1 scale) — if lines stay close, they move together regardless of score range",
             color=MUTED, fontsize=10, loc="left", pad=5)
ax.set_ylabel("Normalised score", color=TEXT, fontsize=10)
ax.set_ylim(-0.05, 1.15)
ax.set_xlabel("Subject index  →", color=MUTED, fontsize=9)
ax.legend(loc="upper right", fontsize=10, facecolor=BG,
          edgecolor=GRID, labelcolor=TEXT)
ax.tick_params(colors=TEXT, labelsize=8)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)

# ── Footer ─────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.005,
         "Correlation rule:  lines rising & falling TOGETHER = positive correlation  |  "
         "lines moving OPPOSITE = negative  |  lines INDEPENDENT = no correlation",
         ha="center", color=MUTED, fontsize=9)

plt.tight_layout(rect=[0, 0.02, 1, 0.97], h_pad=3.0)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eeg_correlation_final.png")
plt.savefig(OUT, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"Saved → {OUT}")
plt.show()
