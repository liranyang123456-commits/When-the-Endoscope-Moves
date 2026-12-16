"""Figure: simulated camera motion blur on real CholecT50 frames (sim_motion_blur.py results).

Usage: python -I make_fig_sim_blur.py <sim_blur.json> <out_pdf> [sim_blur_ref.json]
  (a) dose-response: single-frame instrument AP (video-wise) against blur length, mean and range over folds
  (b) bursts (25% of frames blurred in runs of 3-10, L = 12 and 24 px): instrument AP pooled over the blurred test
      frames for the single frame, the causal moving average, and the moving average told which frames are blurred
      (oracle); reference segments: the same frames without blur (sim_blur_ref.json, diag/sim_blur_ref.py), single
      frame (dotted) and moving average (dashed)
Palette: categorical slots 1-3 (#257de0, #f47230, #00b894; validated all-pairs), bars direct-labelled.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2])
REF = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
GRID, TXT2 = "#e6e6e6", "#666666"
C = ("#f47230", "#257de0", "#00b894")
folds = sorted(R, key=int)
levels = sorted(R[folds[0]]["dose"], key=int)


def style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
style(ax)
X = np.array([int(L) for L in levels])
Y = np.array([[R[f]["dose"][L]["i"] for L in levels] for f in folds]) * 100
ax.fill_between(X, Y.min(0), Y.max(0), color=C[1], alpha=0.15, lw=0)
ax.plot(X, Y.mean(0), "-o", color=C[1], ms=4.5, lw=2, mec="white", mew=0.6, zorder=3)
for x, y in zip(X, Y.mean(0)):
    ax.annotate(f"{y:.1f}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6.4)
ax.set_xticks(X)
ax.set_xlabel("blur length (px at 448-px input)")
ax.set_ylabel("instrument AP (%), single frame")
ax.set_title(f"(a) every frame blurred ({len(folds)} folds)", fontsize=8, loc="left")

ax = axes[1]
style(ax)
bl = sorted(R[folds[0]]["bursts"], key=int)
w = 0.25
labels = ("single frame", "moving average", "moving average, told which frames")
for j, (key, lab) in enumerate(zip(("S0", "S1", "S2o"), labels)):
    vals = np.array([[R[f]["bursts"][b][key]["i_corrupted_frames"] for b in bl] for f in folds]) * 100
    xs = np.arange(len(bl)) + (j - 1) * w
    ax.bar(xs, vals.mean(0), width=w * 0.92, color=C[j], label=lab, edgecolor="white", linewidth=0.6)
    for x, v in zip(xs, vals.mean(0)):
        ax.text(x, v - 1.0, f"{v:.1f}", ha="center", va="top", fontsize=6.2, color="#191919")
clean = None
if REF is not None:
    for g, b in enumerate(bl):
        x0, x1 = g - 1.5 * w, g + 1.5 * w
        r0 = np.mean([REF[f]["bursts"][b]["S0_clean_on_burst_frames"] for f in folds]) * 100
        r1 = np.mean([REF[f]["bursts"][b]["S1_clean_on_burst_frames"] for f in folds]) * 100
        ax.plot([x0, x1], [r0, r0], ls=(0, (1.5, 1.5)), lw=1.1, color="#191919")
        ax.plot([x0, x1], [r1, r1], ls=(0, (5, 3)), lw=1.1, color=TXT2)
        if g == 0:
            ax.text(x0, r0 + 0.6, f"same frames unblurred, single {r0:.1f}", ha="left", va="bottom",
                    fontsize=6.0, color="#191919")
            ax.text(x0, r1 + 0.6, f"same frames unblurred, moving avg. {r1:.1f}", ha="left", va="bottom",
                    fontsize=6.0, color=TXT2)
        clean = (r0, r1) if clean is None else clean
ax.set_xticks(np.arange(len(bl)))
ax.set_xticklabels([f"blur {b} px" for b in bl])
ax.set_ylim(40, 100)
ax.set_ylabel("instrument AP (%), blurred frames")
ax.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, handlelength=1.2, columnspacing=1.0)
ax.set_title("(b) bursts: 25% of frames, runs of 3–10", fontsize=8, loc="left")
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=200)
print("wrote", OUT, "dose", Y.mean(0).round(1).tolist(), "no-blur refs (first group)", clean)
