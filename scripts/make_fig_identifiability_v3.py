"""Figure fig:identifiability from the simulator v3 (RAFT-calibrated) identifiability grids.

Usage: python -I make_fig_identifiability_v3.py <p1v3_dir> <stageA_raft_stageA_v2.json> <out_pdf>
Skill (1 - error / identity error) against the still-pixel ratio alpha, three panels for the residual motion of the
still set (exact, 1 px, 2 px). Series: blind RANSAC; RANSAC on the true still set with fallback to the blind fit;
learned regression (ego-only network). Shaded: interquartile range of the coherent share c4 of all real CholecT50
pairs (RAFT). Palette: categorical slots 1-3 of the validated set (#257de0, #f47230, #00b894), as in the other
v3 figures; every series has its own marker, legend below the panels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, SA, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
GRID, TXT2 = "#e6e6e6", "#666666"
q = json.loads(SA.read_text())["coherence"]["share_within_4px"]
panels = [("", "(a) still set exactly rigid"), ("_j1", "(b) still set moves by 1 px"),
          ("_j2", "(c) still set moves by 2 px")]
series = [("blind RANSAC", "blind RANSAC", "#f47230", "s"),
          ("oracle R -> blind", "RANSAC on the true still set", "#00b894", "^"),
          ("learned ego", "learned regression", "#257de0", "o")]
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.55), sharey=True, constrained_layout=True)
for ax, (tag, title) in zip(axes, panels):
    r = json.loads((D / f"p1v2_analysis{tag}.json").read_text())["by_alpha"]
    al = sorted(float(a) for a in r)
    ax.axvspan(q["p25"], q["p75"], color="#f0f0f0", zorder=0, lw=0)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for key, label, col, mk in series:
        ax.plot(al, [r[f"{a:g}"]["est"][key]["skill"] for a in al], marker=mk, ms=4.0, lw=2.0, color=col,
                mec="white", mew=0.5, label=label, zorder=3)
    ax.axhline(0, color="#191919", lw=0.6)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xlabel(r"still-pixel ratio $\alpha$")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.02, 0.85)
axes[0].set_ylabel("skill (1 $-$ error / identity error)")
axes[0].text((q["p25"] + q["p75"]) / 2, 0.80, "real\nvideo", ha="center", va="top", fontsize=6.6, color=TXT2)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=7.0)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=200)
print("wrote", OUT, "band", round(q["p25"], 3), round(q["p75"], 3))
