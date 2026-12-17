"""Figure fig:policy from the simulator v3 policy-shortcut study with RAFT flow (results/p2v3_raft).

Usage: python -I make_fig_policy_v3.py <p2v2_results.json> <out_pdf>
  (a) dose-response: verb accuracy of the classifier trained under the independent policy against the ego error of the
      compensating warp (px), one connected series per test pool; markers = compensation (none, learned regressor,
      blind RANSAC, true warp).
  (b) policy shift: verb accuracy by test policy (anti, independent, follows) for raw and exactly compensated flow;
      line style = training policy (solid follows, dashed independent), colour = compensation; ends direct-labelled.
Colours follow the v3 identifiability figure: blue learned regression, orange blind RANSAC, green true warp / oracle;
raw flow is the neutral grey. Dotted line: chance (6 verbs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2])
acc, pools = R["acc"], R["pools"]
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
GRID, TXT2, CHANCE = "#e6e6e6", "#666666", 1 / 6
COMP = [("raw", "no compensation", "#8a8a8a", "s", "ego_err_identity_px"),
        ("comp_pred", "learned regressor", "#257de0", "^", "ego_err_pred_px"),
        ("comp_ransac", "blind RANSAC", "#f47230", "D", "ego_err_ransac_px"),
        ("comp_oracle", "true warp", "#00b894", "o", None)]
TESTS = [("anti/test", "anti"), ("independent/test", "independent"), ("follows/test", "follows")]


def style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw={"width_ratios": [1.1, 1]}, constrained_layout=True)
ax = axes[0]
style(ax)
for t, tname in TESTS:
    xs = [pools[t][e] if e else 0.0 for *_, e in COMP]
    ys = [acc[f"independent|{v}"][t]["mean"] for v, *_ in COMP]
    ax.plot(xs, ys, "-", lw=1.0, color="#c8c8c8", zorder=1)
    for (v, label, col, mk, e), x, y in zip(COMP, xs, ys):
        ax.plot(x, y, mk, ms=5.5, color=col, mec="white", mew=0.6, zorder=3)
    off_y = {"anti": -6, "independent": 5, "follows": -6}[tname]
    off_x = {"anti": 0, "independent": -2, "follows": 2}[tname]
    va_lbl = "bottom" if tname == "independent" else "top"
    ha_lbl = "center" if tname == "anti" else "left"
    ax.annotate(tname, (xs[0], ys[0]), xytext=(off_x, off_y), textcoords="offset points", fontsize=6.5, color=TXT2,
                va=va_lbl, ha=ha_lbl)
ax.axhline(CHANCE, ls=(0, (1, 2)), lw=0.9, color=TXT2)
ax.text(0.5, CHANCE + 0.002, "chance", fontsize=6.4, color=TXT2, va="bottom")
ax.set_xlabel("ego error of the compensating warp (px)")
ax.set_ylabel("verb accuracy")
ax.set_title("(a) dose$-$response (trained: independent)", fontsize=8, loc="left")
handles = [plt.Line2D([], [], marker=mk, ls="", color=col, mec="white", ms=5.5, label=label)
           for v, label, col, mk, e in COMP]
ax.legend(handles=handles, fontsize=6.8, loc="upper right")
ax.set_xlim(-2.0, 50.5)
ax.set_ylim(0.155, 0.31)

ax = axes[1]
style(ax)
x = list(range(len(TESTS)))
for v, label, col in (("raw", "raw", "#8a8a8a"), ("comp_oracle", "true warp", "#00b894")):
    for tr, ls in (("follows", "-"), ("independent", (0, (4, 2)))):
        ys = [acc[f"{tr}|{v}"][t]["mean"] for t, _ in TESTS]
        ax.plot(x, ys, ls=ls, lw=2.0, color=col, marker="o", ms=4.0, mec="white", mew=0.5, zorder=3)
        ax.annotate(f"{label}, trained {tr}", (x[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                    fontsize=6.6, va="center", color="#191919")
ax.axhline(CHANCE, ls=(0, (1, 2)), lw=0.9, color=TXT2)
ax.set_xticks(x)
ax.set_xticklabels([n for _, n in TESTS])
ax.set_xlim(-0.2, 3.6)
ax.set_xlabel("camera policy at test time")
ax.set_title("(b) policy shift", fontsize=8, loc="left")
ax.set_ylim(0.155, 0.31)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=200)
print("wrote", OUT)
