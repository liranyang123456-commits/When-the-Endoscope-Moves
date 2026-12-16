"""Figure: StereoMIS camera ground truth at the CholecT50 frame spacing, scored with RAFT.

Usage: python -I make_fig_stereomis_gt1s.py <scores_dir> <cholect50_flow_csv> <out_pdf> [prefix=gt1s_]
  scores_dir          CSVs written by stereomis_gt1s.py score (gt1s_*.csv or aligned_*.csv)
  cholect50_flow_csv  per-pair RAFT motion on CholecT50: ego_metrics_raft.csv (column flow_med)
                      or flowcheck_cholect50.csv (column raft_flow_med)
Panels
  (a) observed median motion against the kinematic camera motion, pairs 1 s apart:
      RAFT follows the kinematics, Farneback saturates
  (b) motion of the scene itself when the kinematics say the camera is still,
      against the frame spacing; labels: coherent share c4 of those pairs
  (c) skill of camera estimators against the kinematic camera motion (1 - error /
      error of assuming no camera motion), pairs 1 s apart, by observed RAFT motion;
      under each band, the share of CholecT50 pairs with that motion
Palette: blue #257de0 (RAFT), orange #f47230 (Farneback), aqua #00b894 (sparse):
the first three slots of the reference categorical palette, validated all-pairs.
Two are below 3:1 contrast on white, so every series has a marker shape and a
legend or direct label.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

SC, CF, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PREFIX = sys.argv[4] if len(sys.argv) > 4 else "gt1s_"
EXCLUDE = {"P2_6"}            # kinematics and video disagree at short gaps (see PLAN_v3.md 4.6)
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
TXT2, GRID = "#666666", "#e6e6e6"
C_RAFT, C_FB, C_SP, C_CH = "#257de0", "#f47230", "#00b894", "#6d28d9"
DTS = (0.05, 1 / 6, 0.5, 1.0)
BANDS = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 80), (80, np.inf)]


def grid(ax):
    ax.grid(True, color=GRID, lw=0.5, ls="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def boot_skill(b, col, n=500, block_s=60.0, seed=0):
    blocks = (b["seq"].astype(str) + ":" + (b["a"] / (b["gap"] / b["dt_s"]) // block_s).astype(int).astype(str)).to_numpy()
    ub = np.unique(blocks)
    groups = {u: np.where(blocks == u)[0] for u in ub}
    rng = np.random.default_rng(seed)
    e, e0 = b[col].to_numpy(), b["e_id"].to_numpy()
    vals = []
    for _ in range(n):
        ix = np.concatenate([groups[u] for u in rng.choice(ub, len(ub), replace=True)])
        vals.append(1 - e[ix].mean() / e0[ix].mean())
    return np.percentile(vals, [2.5, 97.5])


P = pd.concat([pd.read_csv(f) for f in sorted(SC.glob(f"{PREFIX}*.csv"))], ignore_index=True)
P = P[(P["n_px"] >= 500) & (P["has_mask"] == 1) & ~P["seq"].isin(EXCLUDE)].copy()
P["dt"] = P["dt_s"].map(lambda x: min(DTS, key=lambda d: abs(d - x)))
one = P[P["dt"] == 1.0].copy()
ch_path = SC / "chaining_1s.csv"
if ch_path.exists():
    ch = pd.read_csv(ch_path)[["seq", "a", "e_chain_sparse_20hz"]]
    one = one.merge(ch, on=["seq", "a"], how="left")
C = pd.read_csv(CF)
cflow = (C["flow_med"] if "flow_med" in C else C["raft_flow_med"]).to_numpy(float)
if "valid_frac" in C:
    cflow = cflow[C["valid_frac"].to_numpy(float) > 0.05]
cflow = cflow[np.isfinite(cflow)]

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1, 0.9, 1.35]})

# (a) magnitude against the kinematics
ax = axes[0]
grid(ax)
m = one[one["cam_med"] >= 2]
ax.plot([2, 400], [2, 400], ls=(0, (6, 4)), lw=1.0, color=TXT2, zorder=1)
ax.scatter(m["cam_med"], m["flow_med"], s=8, marker="o", color=C_RAFT, edgecolors="white", linewidths=0.3,
           alpha=0.8, zorder=3, label="RAFT")
ax.scatter(m["cam_med"], m["fb_flow_med"], s=9, marker="^", color=C_FB, edgecolors="white", linewidths=0.3,
           alpha=0.8, zorder=3, label="Farneback")
rr = np.corrcoef(m["cam_med"].rank(), m["flow_med"].rank())[0, 1]
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(2, 400); ax.set_ylim(1, 400)
ax.set_xlabel("camera motion from kinematics (px)")
ax.set_ylabel("observed median motion (px)")
ax.legend(fontsize=6.5, loc="upper left", handletextpad=0.2, markerscale=1.3)
ax.set_title(f"(a) 1-s pairs, n={len(m)}", fontsize=8, loc="left")
ax.text(0.97, 0.04, f"RAFT: $\\rho$ = {rr:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)

# (b) the scene moves while the camera is still
ax = axes[1]
grid(ax)
st = P[P["cam_med"] < 2].groupby("dt").agg(m=("flow_med", "median"), lo=("flow_med", lambda x: x.quantile(0.25)),
                                            hi=("flow_med", lambda x: x.quantile(0.75)), c4=("c4", "median"),
                                            n=("flow_med", "size"))
ax.fill_between(st.index, st["lo"], st["hi"], color=C_RAFT, alpha=0.12, lw=0)
ax.plot(st.index, st["m"], "-o", ms=4, lw=1.3, color=C_RAFT, mec="white", mew=0.5, zorder=3)
for t, r in st.iterrows():
    ax.annotate(f"$c_4$ {r['c4']:.2f}", (t, r["m"]), xytext=(0, 6), textcoords="offset points",
                ha="center", va="bottom", fontsize=6.2)
ax.set_xscale("log")
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks([0.05, 1 / 6, 0.5, 1.0]); ax.set_xticklabels(["1/20", "1/6", "0.5", "1"])
ax.set_xlim(0.026, 1.5); ax.set_ylim(0, max(12.0, float(st["hi"].max()) * 1.1))
ax.set_xlabel("frame spacing (s)")
ax.set_ylabel("RAFT median motion (px)")
ax.set_title(f"(b) camera still, n={int(st['n'].min())}–{int(st['n'].max())}", fontsize=8, loc="left")

# (c) estimator skill at 1 s by observed motion
ax = axes[2]
grid(ax)
x = np.arange(len(BANDS))
ax.axhline(0, color="#191919", lw=0.7, zorder=2)
LO = -1.6
series = [("dense fit, RAFT (1 s)", "e_dense", C_RAFT, "o", -0.18),
          ("dense fit, Farneback (1 s)", "e_fb_dense", C_FB, "^", -0.06),
          ("sparse RANSAC (1 s)", "e_sparse", C_SP, "s", 0.06)]
if "e_chain_sparse_20hz" in one.columns and one["e_chain_sparse_20hz"].notna().all():
    series.append(("sparse RANSAC, 20-Hz chained", "e_chain_sparse_20hz", C_CH, "D", 0.18))
floor = []
for lab, col, colr, mk, dx in series:
    y, lo, hi = [], [], []
    for a_, b_ in BANDS:
        b = one[(one["flow_med"] >= a_) & (one["flow_med"] < b_)]
        y.append(1 - b[col].mean() / b["e_id"].mean())
        ci = boot_skill(b, col)
        lo.append(ci[0]); hi.append(ci[1])
        if col == "e_dense":
            floor.append(1 - b["e_hfloor"].mean() / b["e_id"].mean())
    y, lo, hi = np.array(y), np.array(lo), np.array(hi)
    yc = np.clip(y, LO, None)
    ax.errorbar(x + dx, yc, yerr=[np.clip(yc - np.clip(lo, LO, None), 0, None), np.clip(hi - yc, 0, None)],
                fmt=mk + "-", ms=4, lw=1.2, color=colr, ecolor=colr, elinewidth=0.8, capsize=0, mec="white",
                mew=0.5, label=lab, zorder=3)
    for xi, yi in zip(x + dx, y):
        if yi < LO:
            ax.annotate(f"{yi:.1f}", (xi, LO), xytext=(0, -2), textcoords="offset points", ha="center",
                        va="top", fontsize=5.8, color=TXT2)
ax.plot(x, floor, ls=(0, (6, 4)), lw=1.0, color=TXT2, zorder=2)
ax.text(x[0] - 0.3, float(np.min(floor)) + 0.03, "best homography to the kinematic camera flow",
        color=TXT2, fontsize=6.0, va="bottom")
share = [float(((cflow >= a_) & (cflow < b_)).mean()) for a_, b_ in BANDS]
ax.set_xticks(x)
ax.set_xticklabels([f"{a_:g}–{b_:g}\n{s * 100:.0f}%" if np.isfinite(b_) else f">{a_:g}\n{s * 100:.0f}%"
                    for (a_, b_), s in zip(BANDS, share)], fontsize=6.5)
ax.set_xlim(-0.5, len(BANDS) - 0.5); ax.set_ylim(LO - 0.12, 1.08)
ax.set_xlabel("observed RAFT motion over 1 s (px); share of CholecT50 pairs")
ax.set_ylabel("skill vs. no-motion guess")
ax.legend(fontsize=6.2, loc="lower right", handletextpad=0.3, bbox_to_anchor=(1.02, 0.0))
ax.set_title("(c) camera estimates, 1-s pairs", fontsize=8, loc="left")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=200)
print(f"wrote {OUT}; CholecT50 band shares {np.round(share, 3).tolist()} (n={len(cflow)})")
print(st.round(3).to_string())
