"""Figure for the v3 temporal-fusion experiment (official protocol). Run on the server.

Usage: python make_figs_v3.py <v3_analysis.json> [out_dir]
Writes fig_temporal.pdf:
  (a) verb AP (global AP inside each bin, mean over folds) by quintile of the
      per-pair median apparent motion, single-frame vs temporal variants
  (b) same, by quintile of the dense-fit camera displacement
  (c) per-variant paired difference to appearance-only temporal fusion
      (verb video-wise AP, mean and 95% CI over folds)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src = Path(sys.argv[1])
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/data/egomotion/results/paper_figs_v3")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
r = json.load(open(src))
SERIES = (("single_frame", "single frame", "#7f7f7f", "s", "--"),
          ("app", "temporal: appearance", "#2471a3", "o", "-"),
          ("app+raw16", "+ raw motion (16-d)", "#c0392b", "v", "-"),
          ("app+comp", "+ compensated motion (16-d)", "#d95f02", "^", "-"),
          ("app+ego", "+ camera-motion stream", "#1b9e77", "D", "-"))
LABEL = {"temporal_gain": "temporal vs. single frame",
         "raw16_vs_app": "raw motion vs. none",
         "flow84_vs_app": "grid motion vs. none",
         "geom_comp_vs_raw16": "geom. compensation vs. raw",
         "learned_comp_vs_raw16": "learned compensation vs. raw",
         "cam_vs_shuffled": "camera warp vs. shuffled",
         "ego_vs_shuffled": "camera descriptor vs. shuffled",
         "ego_on_top_of_flow84": "camera on top of motion"}

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1, 1, 1.15]})
for ax, col, xl, title in ((axes[0], "flow_med", "median pixel displacement (px)", "(a) by apparent motion"),
                           (axes[1], "d_disp", "camera-fit displacement (px)", "(b) by camera motion")):
    b = r["bins"][col]
    e = [0] + [round(x, 1) for x in b["edges"]] + [None]
    for key, lab, c, mk, ls in SERIES:
        cv = b["curves"].get(key)
        if not cv:
            continue
        m = np.array(cv["v"]["mean"])
        ax.plot(range(5), m, mk + ls, ms=3, lw=1.1, color=c, label=lab)
        if cv["v"]["sd"] is not None:
            sd = np.array(cv["v"]["sd"]) / np.sqrt(cv["v"]["n_folds"])
            ax.fill_between(range(5), m - sd, m + sd, color=c, alpha=0.12, lw=0)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"<{e[1]}"] + [f"{e[i]}–{e[i+1]}" for i in range(1, 4)] + [f">{e[4]}"],
                       fontsize=6.5, rotation=30, ha="right")
    ax.set_xlabel(xl)
    ax.set_title(title, fontsize=8, loc="left")
axes[0].set_ylabel("verb AP (within bin)")
axes[0].legend(fontsize=6.3, loc="lower right")
ax = axes[2]
pv = r["contrasts_fold"]
names = [n for n in LABEL if n in pv]
y = np.arange(len(names))[::-1]
d = np.array([pv[n]["v"]["diff"] for n in names])
ci = np.array([pv[n]["v"].get("ci95") or 0 for n in names])
ax.errorbar(d, y, xerr=ci, fmt="o", ms=3, color="#333333", ecolor="#999999", lw=1, capsize=2)
ax.axvline(0, color="#2471a3", lw=0.8, ls=":")
ax.set_yticks(y)
ax.set_yticklabels([LABEL[n] for n in names], fontsize=6.3)
ax.set_xlabel("$\\Delta$ verb AP (paired, 95% CI over folds)")
ax.set_title("(c) pre-specified contrasts", fontsize=8, loc="left")
fig.savefig(OUT / "fig_temporal.pdf", bbox_inches="tight")
print("wrote", OUT / "fig_temporal.pdf")
