"""Figure: StereoMIS camera ground truth at the CholecT50 frame spacing, scored with RAFT.

Usage: python make_fig_stereomis_gt1s.py [scores_dir] [cholect50_flow_csv] [name] [prefix]
  scores_dir          CSVs written by stereomis_gt1s.py score (default results/stereomis/gt1s_aligned)
  cholect50_flow_csv  per-pair RAFT motion on CholecT50: ego_metrics_raft.csv (column flow_med)
                      or flowcheck_cholect50.csv (column raft_flow_med)
Panels
  (a) observed median motion against the kinematic camera motion, pairs 1 s apart
  (b) motion of the scene itself when the kinematics say the camera is still,
      against the frame spacing; labels: coherent share c4 of those pairs
  (c) skill of camera estimators against the kinematic camera motion (1 - error /
      error of assuming no camera motion), pairs 1 s apart, by observed RAFT motion;
      under each band, the share of CholecT50 pairs with that motion
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import figstyle as fs
from stereomis_gt import drop_unsynced

ARG = dict(enumerate(sys.argv))
SC = Path(ARG.get(1, fs.ROOT / "results/stereomis/gt1s_aligned"))
CF = Path(ARG.get(2, fs.ROOT / "results/cholect50_stageA_raft/ego_metrics_raft.csv"))
NAME = ARG.get(3, "fig_stereomis")
PREFIX = ARG.get(4, "aligned_")
EXCLUDE = {"P2_6"}            # kinematics and video disagree at short gaps (see PLAN_v3.md 4.6)
DTS = (0.05, 1 / 6, 0.5, 1.0)
BANDS = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 80), (80, np.inf)]
C_RAFT, C_FB = fs.OURS2, fs.ALT
fs.setup()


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
P = drop_unsynced(P[(P["n_px"] >= 500) & (P["has_mask"] == 1) & ~P["seq"].isin(EXCLUDE)]).copy()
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

fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_W, 2.75), gridspec_kw={"width_ratios": [1, 0.92, 1.65]})
fig.subplots_adjust(left=0.06, right=0.995, top=0.935, bottom=0.31, wspace=0.27)

# (a) magnitude against the kinematics
ax = axes[0]
fs.grid(ax, "both")
m = one[one["cam_med"] >= 2]
ax.plot([2, 400], [2, 400], ls=(0, (6, 4)), lw=0.8, color=fs.SLATE, zorder=1)
ax.scatter(m["cam_med"], m["flow_med"], s=7, marker="o", color=C_RAFT, edgecolors="white", linewidths=0.25,
           alpha=0.8, zorder=3, label="RAFT")
ax.scatter(m["cam_med"], m["fb_flow_med"], s=8, marker="^", color=C_FB, edgecolors="white", linewidths=0.25,
           alpha=0.8, zorder=3, label="Farneback")
rr = np.corrcoef(m["cam_med"].rank(), m["flow_med"].rank())[0, 1]
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(2, 400); ax.set_ylim(1, 400)
fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
ax.set_xticks([10, 100]); ax.set_yticks([1, 10, 100])
ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("camera motion, kinematics (px)", labelpad=1.5)
ax.set_ylabel("observed median motion (px)", labelpad=1)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, handletextpad=0.2, columnspacing=1.2, markerscale=1.6)
ax.set_title(f"(a) 1-s pairs, $n$ = {len(m)}", loc="left", pad=3)
ax.text(0.98, 0.03, f"RAFT: $\\rho$ = {rr:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)

# (b) the scene moves while the camera is still
ax = axes[1]
fs.grid(ax, "both")
st = P[P["cam_med"] < 2].groupby("dt").agg(m=("flow_med", "median"), lo=("flow_med", lambda x: x.quantile(0.25)),
                                            hi=("flow_med", lambda x: x.quantile(0.75)), c4=("c4", "median"),
                                            n=("flow_med", "size"))
ax.fill_between(st.index, st["lo"], st["hi"], color=C_RAFT, alpha=0.13, lw=0, label="quartiles")
ax.plot(st.index, st["m"], "-o", ms=4, lw=1.3, color=C_RAFT, mec="white", mew=0.5, zorder=3, label="median")
for t, r in st.iterrows():
    ax.annotate(f"$c_4$ {r['c4']:.2f}", (t, r["m"]), xytext=(3 if t > 0.9 else -2, 5), textcoords="offset points",
                ha="center" if t < 0.4 else "right", va="bottom", fontsize=6.5)
ax.set_xscale("log")
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks([0.05, 1 / 6, 0.5, 1.0]); ax.set_xticklabels(["1/20", "1/6", "1/2", "1"])
ax.set_xlim(0.03, 1.4); ax.set_ylim(0, max(12.0, float(st["hi"].max()) * 1.1))
ax.set_xlabel("frame spacing (s)", labelpad=1.5)
ax.set_ylabel("RAFT median motion (px)", labelpad=2)
ax.set_yticks(range(0, 21, 5))
h_, l_ = ax.get_legend_handles_labels()
ax.legend(h_[::-1], l_[::-1], loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, handletextpad=0.4, columnspacing=1.2)
ax.set_title(f"(b) Camera still, $n$ = {int(st['n'].min())}–{int(st['n'].max())}", loc="left", pad=3)

# (c) estimator skill at 1 s by observed motion
ax = axes[2]
fs.grid(ax)
x = np.arange(len(BANDS))
ax.axhline(0, color=fs.INK, lw=0.7, zorder=2)
LO = -1.4
series = [("RAFT dense fit, 1 s", "e_dense", C_RAFT, "o", -0.21),
          ("Farneback dense fit, 1 s", "e_fb_dense", C_FB, "^", -0.07),
          ("sparse RANSAC, 1 s", "e_sparse", fs.BASE, "s", 0.07)]
if "e_chain_sparse_20hz" in one.columns and one["e_chain_sparse_20hz"].notna().all():
    series.append(("MAF-Track, 20 Hz", "e_chain_sparse_20hz", fs.OURS, "D", 0.21))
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
    print(lab, y.round(3).tolist())
    yc = np.clip(y, LO, None)
    ax.errorbar(x + dx, yc, yerr=[np.clip(yc - np.clip(lo, LO, None), 0, None), np.clip(hi - yc, 0, None)],
                fmt=mk + "-", ms=3.8, lw=1.1, color=colr, ecolor=colr, elinewidth=0.8, capsize=0, mec="white",
                mew=0.5, label=lab, zorder=3)
    for xi, yi in zip(x + dx, y):          # values below the axis: marker at the edge, number beneath
        if yi < LO:
            ax.annotate(f"{yi:.1f}".replace("-", "\N{MINUS SIGN}"), (xi, LO), xytext=(6 if dx > 0 else -6, -3), textcoords="offset points",
                        ha="center", va="top", fontsize=6.5, color=fs.INK)
ax.plot(x, floor, ls=(0, (6, 4)), lw=0.9, color=fs.SLATE, zorder=2, label="best homography to true flow")
share = [float(((cflow >= a_) & (cflow < b_)).mean()) for a_, b_ in BANDS]
ax.set_xticks(x)
ax.set_xticklabels([f"{a_:g}–{b_:g}\n{s * 100:.0f}%" if np.isfinite(b_) else f">{a_:g}\n{s * 100:.0f}%"
                    for (a_, b_), s in zip(BANDS, share)])
ax.set_xlim(-0.5, len(BANDS) - 0.5); ax.set_ylim(LO - 0.05, 1.08)
ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_xlabel("observed RAFT motion (px); share of CholecT50 pairs", labelpad=1.5)
ax.set_ylabel("skill vs. no-motion guess", labelpad=1)
ax.legend(loc="upper center", bbox_to_anchor=(0.47, -0.24), ncol=2, handletextpad=0.4, labelspacing=0.25, columnspacing=1.4)
ax.set_title("(c) Camera estimates, 1-s pairs", loc="left", pad=3)

print(f"CholecT50 band shares {np.round(share, 3).tolist()} (n={len(cflow)})")
print(st.round(3).to_string())
fs.save(fig, NAME)
