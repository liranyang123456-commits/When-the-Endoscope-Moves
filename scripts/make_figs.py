"""Generate paper figures from results JSONs. Run on server.

Outputs PDF figures to <out>/ (paper-ready, ~3.3in or 6.7in wide).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path("/data/egomotion/results/paper_figs"))
R = Path("/data/egomotion/results")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "figure.dpi": 200,
                     "axes.linewidth": 0.6, "legend.frameon": False})

# ---- Fig 1: identifiability cliff (P0)
p0 = json.load(open(R / "sim_p0/identifiability.json"))
alphas = [float(a) for a in p0["alphas"]]
plt.figure(figsize=(3.3, 2.4))
for lvl in range(4):
    ys = [p0["curves"][str(a)][lvl] if str(a) in p0["curves"] else p0["curves"][a][lvl]
          for a in p0["alphas"]]
    plt.plot(alphas, ys, "o-", ms=3, lw=1.2, label=f"L{lvl+1}")
plt.xlabel("still-pixel ratio $\\alpha$")
plt.ylabel("ego-motion error (px)")
plt.yscale("log")
plt.legend(ncol=2, fontsize=7)
plt.axvspan(0.4, 0.7, color="0.9", zorder=0)
plt.text(0.52, plt.ylim()[1] * 0.5, "cliff", ha="center", fontsize=7, color="0.4")
plt.tight_layout()
plt.savefig(OUT / "fig_identifiability.pdf")
plt.close()

# ---- Fig 2: P1 crossover (learned vs RANSAC + IoU)
p1 = json.load(open(R / "p1/p1_results.json"))
ks = sorted(p1.keys(), key=float)
alpha = [float(k) for k in ks]
learned = [p1[k]["ego_err_learned_px"] for k in ks]
ransac = [p1[k]["ego_err_ransac_px"] for k in ks]
iou = [p1[k]["mask_iou"] for k in ks]
fig, ax = plt.subplots(figsize=(3.3, 2.4))
ax.plot(alpha, ransac, "s--", ms=3, lw=1.2, color="#888", label="RANSAC")
ax.plot(alpha, learned, "o-", ms=3, lw=1.4, color="#c0392b", label="learned (ours)")
ax.set_xlabel("still-pixel ratio $\\alpha$")
ax.set_ylabel("ego-motion error (px)")
ax2 = ax.twinx()
ax2.plot(alpha, iou, "^:", ms=3, lw=1.0, color="#2471a3")
ax2.set_ylabel("stillness IoU", color="#2471a3")
ax2.tick_params(axis="y", colors="#2471a3")
ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(OUT / "fig_crossover.pdf")
plt.close()

# ---- Fig 3: camera-policy shortcut matrix (P2)
p2 = json.load(open(R / "p2/p2_results.json"))
train_policies = list(p2.keys())
test_policies = ["independent", "follows", "anti"]
fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.2), sharey=True)
for ax, tp in zip(axes, train_policies):
    x = range(len(test_policies))
    raw = [p2[tp][t]["raw"] for t in test_policies]
    comp = [p2[tp][t]["comp"] for t in test_policies]
    ax.bar([i - 0.18 for i in x], raw, width=0.34, label="raw", color="#b0b0b0")
    ax.bar([i + 0.18 for i in x], comp, width=0.34, label="compensated", color="#7fb3d5")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["indep.", "follows", "anti"], fontsize=7)
    ax.set_title(f"train: {tp}", fontsize=8)
    for i, v in enumerate(raw):
        ax.text(i - 0.18, v + 0.005, f"{v:.2f}", ha="center", fontsize=6)
axes[0].set_ylabel("verb accuracy")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(OUT / "fig_policy_matrix.pdf")
plt.close()

# ---- Fig 4: AP by ego quintile (B2)
b2 = json.load(open(R / "stageB2/stageB2_results.json"))
fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.2), sharex=True)
for ax, task in zip(axes, ("verb", "instr")):
    for feat, color, mk in (("flow", "#c0392b", "o"), ("clip", "#2471a3", "s")):
        ys = b2["table"][f"{feat}/{task}"]["bins"]
        ax.plot(range(5), ys, mk + "-", ms=3, lw=1.2, color=color, label=feat)
    ax.set_title(f"{task} AP", fontsize=8)
    ax.set_xlabel("ego-motion quintile (calm $\\to$ agitated)")
    ax.set_xticks(range(5))
axes[0].set_ylabel("AP")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(OUT / "fig_ego_bins.pdf")
plt.close()

print("figures written:", [p.name for p in OUT.glob("*.pdf")])
