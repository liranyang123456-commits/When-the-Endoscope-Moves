"""Figure (Sec. 7.1): instrument recognition against camera motion on real CholecT50 video.

Usage: python -I make_fig_motion_instrument.py <m1_confound_official.json> <motion_smoothing.json> <out_pdf>
  (a) instrument AP by RAFT-motion quintile: single-frame ResNet-50 (official protocol) and the causal
      moving average of its scores (motion_smoothing.py S1, parameter tuned on validation videos)
  (b) instrument ROC-AUC of the single frame by motion quintile, inside tertiles of image sharpness
  (c) share of frames with at least one instrument, by motion quintile
Palette: categorical slots 1-2 (#257de0 blue, #f47230 orange; validated) for (a); a one-hue blue ramp
(steps 300/450/650, monotone in lightness) for the ordered sharpness tertiles in (b), every line
direct-labelled; one series in (c).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M1, SM, OUT = (Path(a) for a in sys.argv[1:4])
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
GRID, TXT2 = "#e6e6e6", "#666666"
C1, C2 = "#257de0", "#f47230"
RAMP = ("#6aabf1", "#257de0", "#0f4a96")

m1 = json.loads(M1.read_text())
sm = json.loads(SM.read_text())
e = m1["edges"]
xl = [f"<{e[0]:.0f}", f"{e[0]:.0f}–{e[1]:.0f}", f"{e[1]:.0f}–{e[2]:.0f}", f"{e[2]:.0f}–{e[3]:.0f}", f">{e[3]:.0f}"]
x = np.arange(5)


def style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(xl, fontsize=6.4)


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), constrained_layout=True, gridspec_kw={"width_ratios": [1.05, 1.1, 0.95]})
ax = axes[0]
style(ax)
s0 = np.array(sm["by_motion_quintile"]["S0"]["i"]) * 100
s1 = np.array(sm["by_motion_quintile"]["S1"]["i"]) * 100
ax.plot(x, s0, "-^", color=C2, ms=4.5, lw=2, mec="white", mew=0.6, label="single frame", zorder=3)
ax.plot(x, s1, "-o", color=C1, ms=4.5, lw=2, mec="white", mew=0.6, label="causal moving average", zorder=3)
for xi, a, b in zip(x, s0, s1):
    ax.annotate(f"+{b - a:.1f}", (xi, b), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.2,
                color=TXT2)
ax.set_ylabel("instrument AP (%)")
ax.set_ylim(min(s0.min(), s1.min()) - 2, max(s1.max(), s0.max()) + 2.5)
ax.legend(fontsize=6.5, loc="lower left")
ax.set_title("(a) instrument AP", fontsize=8, loc="left")

ax = axes[1]
style(ax)
labels = ("blurriest third", "middle third", "sharpest third")
W = np.array(m1["auc_by_quintile_within_sharpness"]["inst"], float)
for row, col, lab, mk in zip(W, RAMP, labels, ("s", "o", "D")):
    ax.plot(x, row, "-" + mk, color=col, ms=4, lw=2, mec="white", mew=0.6, zorder=3)
    ax.annotate(lab, (x[0], row[0]), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                fontsize=5.9, color="#191919")
ax.set_xlim(-2.45, 4.4)
ax.set_ylabel("instrument ROC-AUC, single frame")
ax.set_title("(b) inside sharpness tertiles", fontsize=8, loc="left")

ax = axes[2]
style(ax)
share = np.array([q["share_instrument"] for q in m1["by_quintile"]]) * 100
ax.bar(x, share, width=0.62, color=C1, edgecolor="white", linewidth=0.6)
for xi, v in zip(x, share):
    ax.text(xi, v + 0.8, f"{v:.0f}", ha="center", fontsize=6.4)
ax.set_ylim(0, 105)
ax.set_ylabel("frames with an instrument (%)")
ax.set_title("(c) composition", fontsize=8, loc="left")
fig.supxlabel("RAFT median motion between consecutive annotated frames (px at 480-px height), quintiles", fontsize=7.5)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=200)
print("wrote", OUT, "S0", s0.round(1).tolist(), "S1", s1.round(1).tolist(), "share", share.round(1).tolist())
