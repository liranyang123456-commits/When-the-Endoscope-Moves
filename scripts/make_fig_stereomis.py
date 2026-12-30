"""Figure: camera ground truth on StereoMIS (robot-held endoscope, in-vivo porcine).

Usage: python -I make_fig_stereomis.py [results_dir=results/stereomis/run] [out_pdf=paper/figs/fig_stereomis.pdf]
Reads only results CSV/JSON written by stereomis_gt.py.
  (a) coherent share c4 (Stage-A measurement) against the TRUE still share
      alpha4 (from kinematic camera flow), 3-frame pairs, per animal
  (b) c4 against frame spacing (pose-free; median and IQR per animal), with
      CholecT50 at 1 fps and StereoMIS restricted to CholecT50's motion band
  (c) skill of geometric estimators against the true camera motion, by true
      camera displacement; dashed: best single homography to the true camera flow
Palette: animals #00b894 / #f47230 / #257de0 (first three slots of the reference
categorical palette, validated all-pairs; two are below 3:1 contrast, so every
series also has its own marker shape and a legend). Panel (c) uses red #ec4647
and violet #6a4ce2 (validated all-pairs), not reused for animals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results/stereomis/run")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "paper/figs/fig_stereomis.pdf")
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
TXT2, GRID = "#666666", "#e6e6e6"
ANIMAL = {"P1": ("#00b894", "s", "pig 1"), "P2": ("#f47230", "^", "pig 2"), "P3": ("#257de0", "o", "pig 3")}
SEQ2ANIMAL = {"P1": "P1", "P3": "P3"}            # every P2_* sequence is pig 2
C_GEO, C_ORC = "#ec4647", "#6a4ce2"
CHOLEC_C4_1FPS = 0.33                       # Sec. 3, Table 1 (median c4 over all CholecT50 pairs)


def grid(ax):
    ax.grid(True, color=GRID, lw=0.5, ls="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


P = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("pairs_*.csv"))], ignore_index=True)
P = P[P["pose_valid"] == 1].copy()
P["animal"] = P["seq"].map(lambda q: SEQ2ANIMAL.get(q, "P2"))
I = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("interval_*.csv"))], ignore_index=True)
I = I[np.isfinite(I["c4"])].copy()
I["animal"] = I["seq"].map(lambda q: SEQ2ANIMAL.get(q, "P2"))
S = json.loads((RES / "summary.json").read_text())["ground_truth_pairs"]["pose_valid"]["skill_by_camera_px"]
seqs = [a for a in ANIMAL if a in set(P["animal"])]

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1, 1.15, 1.05]})

# (a) proxy validity
ax = axes[0]
grid(ax)
ax.plot([0, 1], [0, 1], ls=(0, (6, 4)), lw=1.0, color=TXT2, zorder=1)
for s in seqs:
    col, mk, lab = ANIMAL[s]
    d = P[P["animal"] == s]
    ax.scatter(d["alpha4"], d["c4"], s=9, marker=mk, color=col, edgecolors="white", linewidths=0.3,
               alpha=0.75, label=f"{lab} (n={len(d)})", zorder=3)
rho = np.corrcoef(P["c4"].rank(), P["alpha4"].rank())[0, 1]
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_xlabel("true still share $\\alpha_4$ (camera ground truth)")
ax.set_ylabel("coherent share $c_4$ (Sec. 3 measure)")
ax.legend(fontsize=6.5, loc="lower right", handletextpad=0.2, markerscale=1.3)
ax.set_title(f"(a) $c_4$ vs. $\\alpha_4$, $\\rho$ = {rho:.2f}", fontsize=8, loc="left")

# (b) temporal sampling
ax = axes[1]
grid(ax)
for s_ in seqs:
    col, mk, lab = ANIMAL[s_]
    d = I[I["animal"] == s_].groupby("gap").agg(t=("dt_s", "first"), m=("c4", "median"),
                                             lo=("c4", lambda x: x.quantile(0.25)), hi=("c4", lambda x: x.quantile(0.75)))
    ax.fill_between(d["t"], d["lo"], d["hi"], color=col, alpha=0.10, lw=0)
    ax.plot(d["t"], d["m"], "-", marker=mk, ms=4, lw=1.3, color=col, mec="white", mew=0.5, zorder=3, label=lab)
# reference line: CholecT50 at its 1-fps spacing (Table 1)
ax.axhline(CHOLEC_C4_1FPS, ls=(0, (6, 4)), lw=1.0, color=TXT2, zorder=2)
ax.text(0.0145, CHOLEC_C4_1FPS + 0.015, f"CholecT50 at 1 fps: {CHOLEC_C4_1FPS:.2f}", color=TXT2, fontsize=6.5, va="bottom")
band = I[(I["gap"] == 60) & (I["flow_med"] >= 7) & (I["flow_med"] <= 16)]
tb = float(band["dt_s"].mean())
ax.plot([tb], [band["c4"].median()], marker="s", ms=4.5, mfc="white", mec="#191919", mew=0.9, ls="none", zorder=4)
ax.annotate(f"StereoMIS at 1 s, 7–16 px: {band['c4'].median():.2f}", (tb, band["c4"].median()),
            xytext=(0, -16), textcoords="offset points", ha="right", va="top", fontsize=6.3)
ax.set_xscale("log")
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks([1 / 60, 0.05, 0.2, 0.5, 1.0])
ax.set_xticklabels(["1/60", "1/20", "0.2", "0.5", "1"])
ax.set_xlim(0.013, 1.5); ax.set_ylim(0, 1.04)
ax.set_xlabel("frame spacing (s)")
ax.set_ylabel("coherent share $c_4$ (median, IQR)")
ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.56), handletextpad=0.3)
ax.set_title("(b) $c_4$ vs. frame spacing", fontsize=8, loc="left")

# (c) estimators against the true camera motion
ax = axes[2]
grid(ax)
bands = [b for b in ("2-5", "5-10", "10-20") if b in S]
x = np.arange(len(bands))
for lab, key, col, mk, dx in (("blind RANSAC", "sparse RANSAC (own gate)", C_GEO, "s", -0.08),
                              ("RANSAC, true still set", "RANSAC on true still set, fallback blind", C_ORC, "^", 0.08)):
    y = np.array([S[b][key]["skill"] for b in bands])
    lo = np.array([S[b][key]["ci"][0] for b in bands]); hi = np.array([S[b][key]["ci"][1] for b in bands])
    ax.errorbar(x + dx, y, yerr=[y - lo, hi - y], fmt=mk + "-", ms=4, lw=1.3, color=col, ecolor=col,
                elinewidth=0.8, capsize=0, mec="white", mew=0.5, label=lab, zorder=3)
ub = np.array([S[b]["best homography to true camera flow"]["skill"] for b in bands])
ax.plot(x, ub, ls=(0, (6, 4)), lw=1.0, color=TXT2, zorder=2)
ub_txt = f"{ub.min():.2f}" if f"{ub.min():.2f}" == f"{ub.max():.2f}" else f"{ub.min():.2f}–{ub.max():.2f}"
ax.text(x[0] - 0.2, ub[0] - 0.025, f"best homography to true camera flow: {ub_txt}",
        color=TXT2, fontsize=6.2, va="top")
ax.set_xticks(x)
ax.set_xticklabels([b.replace("-", "–") for b in bands])
ax.set_xlim(-0.35, len(bands) - 0.65)
ax.set_ylim(-0.04, 1.04)
ax.set_xlabel("true camera displacement (px, 3-frame pairs)")
ax.set_ylabel("skill (1 − err / err$_{\\mathrm{id}}$)")
ax.legend(fontsize=6.5, loc="lower right", handletextpad=0.3)
ax.set_title("(c) estimators vs. ground truth", fontsize=8, loc="left")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(RES.parent / "fig_stereomis_preview.png", bbox_inches="tight", dpi=200)
print("wrote", OUT)
