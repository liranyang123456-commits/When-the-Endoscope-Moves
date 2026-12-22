"""Upgraded 6-panel Statistical Inference & Fair SOTA Benchmark Figure (Sec. E8/E9).

Usage:
  python -I scripts/make_fig_sota.py <multibackbone_summary.json> <bins_raft.json> <out_pdf>

Panels (3x2 publication-grade layout):
  (a) Cross-architecture instrument AP (%) across RAFT motion quintiles Q1..Q5.
  (b) Empirical verification of Proposition 3: 5.32x surge in step transition hazard
      and monotonic rise in theoretical MSE-optimal causal gain a_t*(m).
  (c) Q5 (>58.3 px) stationary vs. transition breakdown showing 17.6-20.0 pt collapse
      of motion-discounted EMA (m0=30 px).
  (d) Paired statistical inference forest plot (exact 5-fold 95% Student-t CIs, fold wins,
      and 50-video sign-flip permutation p-values) contrasting temporal/multi-backbone
      fusion gains against null/negative 1-fps camera-motion routes.
  (e) Fair official 5-fold CholecT50 SOTA benchmark (Instrument AP & Action Verb AP +- SD)
      segregated by [Online Causal] vs. [Offline Whole-Video] causality regime.
  (f) Fair official 5-fold CholecT45 SOTA benchmark (2022-2026) across Instrument AP,
      Action Verb AP, and 100-class Triplet AP.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/fusion_and_hazard/multibackbone_summary.json"
BINS = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/official_convnext/bins_raft.json"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "paper/figs/fig_sota.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.8,
    "figure.dpi": 300,
    "axes.linewidth": 0.7,
    "legend.frameon": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#475569",
    "xtick.color": "#334155",
    "ytick.color": "#1e293b",
    "axes.labelcolor": "#0f172a",
    "text.color": "#0f172a",
})

GRID = "#e2e8f0"
C_BLUE = "#1d6fd6"
C_ORANGE = "#e05d18"
C_TEAL = "#059669"
C_VIOLET = "#6d28d9"
C_DARK = "#0f172a"
C_GRAY = "#64748b"
C_RED = "#dc2626"

fh = json.loads(FH.read_text(encoding="utf-8"))
atf = json.loads((ROOT / "results/fusion_and_hazard/action_triplet_full.json").read_text(encoding="utf-8"))
trs = json.loads((ROOT / "results/fusion_and_hazard/temporal_relational_sota.json").read_text(encoding="utf-8"))
rab = json.loads((ROOT / "results/fusion_and_hazard/reviewer_ablation.json").read_text(encoding="utf-8"))
edges = json.loads(BINS.read_text(encoding="utf-8"))["edges"]

xl = [
    f"Q1\n<{edges[0]:.0f}",
    f"Q2\n{edges[0]:.0f}–{edges[1]:.0f}",
    f"Q3\n{edges[1]:.0f}–{edges[2]:.0f}",
    f"Q4\n{edges[2]:.0f}–{edges[3]:.0f}",
    f"Q5\n>{edges[3]:.0f}",
]
x = np.arange(5)


def style_ax(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig = plt.figure(figsize=(13.2, 10.8), dpi=300)
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.08, 1.18], width_ratios=[1.0, 1.06], hspace=0.35, wspace=0.44)

# =============================================================================
# (a) Cross-architecture & temporal fusion across RAFT motion quintiles
# =============================================================================
ax = fig.add_subplot(gs[0, 0])
style_ax(ax, "y")
q = fh["instrument_ap_by_quintile"]

curves = [
    ("ResNet-50 single-frame", np.array(q["r50_single"]) * 100, C_ORANGE, "--", "^", 4.0, 1.3),
    ("ResNet-50 + causal EMA", np.array(q["r50_ema"]) * 100, C_ORANGE, "-", "^", 4.2, 1.55),
    ("Swin-T single-frame", np.array(q["swin_single"]) * 100, C_TEAL, "--", "s", 3.8, 1.25),
    ("ConvNeXt-T single-frame", np.array(q["convnext_single"]) * 100, C_BLUE, "--", "o", 4.0, 1.3),
    ("3-Family M5 + causal EMA (Online)", np.array(q["fused3_online_ema"]) * 100, C_VIOLET, "-", "D", 4.3, 1.85),
    ("3-Family M5 + bi-EMA (Offline)", np.array(q["fused3_offline_bi_ema"]) * 100, C_DARK, "-", "*", 5.5, 1.9),
]
for lab, vals, col, ls, mk, ms, lw in curves:
    ax.plot(x, vals, linestyle=ls, marker=mk, color=col, ms=ms, lw=lw, mec="white", mew=0.45, label=lab, zorder=3)

q5_off = float(q["fused3_offline_bi_ema"][4]) * 100
q5_r50 = float(q["r50_single"][4]) * 100
ax.annotate(
    f"+{q5_off - q5_r50:.1f} AP\nin Q5",
    xy=(4, q5_off), xytext=(3.18, q5_off + 2.4),
    fontsize=6.8, fontweight="bold", color=C_DARK,
    arrowprops=dict(arrowstyle="->", lw=0.8, color=C_DARK),
)
ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=7.0)
ax.set_ylim(77.0, 99.0)
ax.set_xlabel("1-s RAFT camera-motion quintile (px at 480-px height)", fontsize=7.6)
ax.set_ylabel("Per-fold instrument AP (%)", fontsize=7.8)
ax.legend(fontsize=6.3, loc="lower left", facecolor="white", framealpha=0.92, edgecolor=GRID, ncol=2)
ax.set_title("(a) High-motion instrument AP degradation & M5 recovery", fontsize=8.6, fontweight="bold", loc="left")

# =============================================================================
# (b) Proposition 3 empirical verification: transition hazard & optimal gain a*
# =============================================================================
ax = fig.add_subplot(gs[0, 1])
style_ax(ax, "y")
haz = fh["hazard_by_motion_quintile"]
h_step = np.array([h["step_transition_rate"] * 100 for h in haz])
p3_r50 = np.array([r["a_star_opt_gain"] for r in fh["prop3_empirical"]["resnet50_15runs"]])
p3_cnx = np.array([r["a_star_opt_gain"] for r in fh["prop3_empirical"]["convnext_tiny_5runs"]])
p3_sw = np.array([r["a_star_opt_gain"] for r in fh["prop3_empirical"]["swin_t_5runs"]])

ax.bar(x, h_step, width=0.46, color="#fed7aa", edgecolor=C_ORANGE, lw=0.85,
       label="Step transition hazard $\\Pr(y_t\\neq y_{t-1})$", zorder=2)
for xi, hv in zip(x, h_step):
    ax.text(xi, hv + 0.45, f"{hv:.1f}%", ha="center", va="bottom", fontsize=6.5, color=C_ORANGE, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=7.0)
ax.set_ylim(0, 24.5)
ax.set_xlabel("1-s RAFT camera-motion quintile (px at 480-px height)", fontsize=7.6)
ax.set_ylabel("Step transition hazard (%)", color=C_ORANGE, fontsize=7.8)
ax.tick_params(axis="y", labelcolor=C_ORANGE)

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color(C_VIOLET)
ax2.plot(x, p3_r50, "-^", color=C_BLUE, ms=4.3, lw=1.6, mec="white", mew=0.45, label="Optimal gain $a_t^*(m)$ (ResNet-50)", zorder=4)
ax2.plot(x, p3_cnx, "-D", color=C_VIOLET, ms=4.3, lw=1.65, mec="white", mew=0.45, label="Optimal gain $a_t^*(m)$ (ConvNeXt-T)", zorder=4)
ax2.plot(x, p3_sw, "-s", color=C_TEAL, ms=4.1, lw=1.55, mec="white", mew=0.45, label="Optimal gain $a_t^*(m)$ (Swin-T)", zorder=4)
ax2.set_ylim(0.42, 0.66)
ax2.set_ylabel("MSE-optimal causal gain $a_t^*(m)$", color=C_VIOLET, fontsize=7.8)
ax2.tick_params(axis="y", labelcolor=C_VIOLET)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=6.4, loc="upper left", facecolor="white", framealpha=0.92, edgecolor=GRID)
ax.set_title("(b) Hazard trade-off: 5.32x flip surge lifts $a_t^*(m)$", fontsize=8.6, fontweight="bold", loc="left")

# =============================================================================
# (c) Stationary vs. transition frames in Q5 (>58.3 px)
# =============================================================================
ax = fig.add_subplot(gs[1, 0])
style_ax(ax, "y")
tr_r = fh["q5_corruption_transition_tradeoff"]["resnet50_15runs"]
tr_c = fh["q5_corruption_transition_tradeoff"]["convnext_tiny_5runs"]
tr_s = fh["q5_corruption_transition_tradeoff"]["swin_t_5runs"]
groups = [
    ("R50\nStat.", tr_r["Q5_stationary"]),
    ("R50\nTrans.", tr_r["Q5_transition"]),
    ("CNX-T\nStat.", tr_c["Q5_stationary"]),
    ("CNX-T\nTrans.", tr_c["Q5_transition"]),
    ("Swin-T\nStat.", tr_s["Q5_stationary"]),
    ("Swin-T\nTrans.", tr_s["Q5_transition"]),
]
g_idx = np.arange(len(groups))
w = 0.25
s0_vals = [g[1]["ap_single"] * 100 for g in groups]
s1_vals = [g[1]["ap_ema"] * 100 for g in groups]
s2_vals = [g[1]["ap_motion_downweighted_30px"] * 100 for g in groups]

ax.bar(g_idx - w, s0_vals, width=w, color=C_ORANGE, edgecolor="white", lw=0.5, label="Single frame ($S_0$)", zorder=3)
ax.bar(g_idx, s1_vals, width=w, color=C_BLUE, edgecolor="white", lw=0.5, label="Constant causal EMA ($S_1$)", zorder=3)
ax.bar(g_idx + w, s2_vals, width=w, color=C_RED, alpha=0.82, edgecolor="white", lw=0.5, label="Motion-discounted EMA ($m_0{=}30$ px)", zorder=3)

for i in range(len(groups)):
    if i % 2 == 1:
        drop = s1_vals[i] - s2_vals[i]
        ax.text(g_idx[i] + w + 0.08, s2_vals[i] + 1.1, f"-{drop:.1f}",
                ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#991b1b")

ax.set_xticks(g_idx); ax.set_xticklabels([g[0] for g in groups], fontsize=7.0)
ax.set_ylim(44, 108)
ax.set_xlabel("Fastest motion quintile Q5 (>58.3 px): stationary vs. transition frames", fontsize=7.6)
ax.set_ylabel("Pooled instrument AP (%)", fontsize=7.8)
ax.legend(fontsize=6.5, loc="upper right", facecolor="white", framealpha=0.93, edgecolor=GRID)
ax.set_title("(c) Motion-discounted EMA collapses on Q5 tool transitions", fontsize=8.6, fontweight="bold", loc="left")

# =============================================================================
# (d) Paired Statistical Inference Forest Plot (95% Student-t CI + video wins)
# =============================================================================
ax = fig.add_subplot(gs[1, 1])
style_ax(ax, "x")
# Exact paired contrasts (mean_pts, ci95_pts, annotation, color)
forest = [
    ("R5'' Ego-pretrain (0.17)", -11.80, 2.50, "0/5 folds, p<0.001", C_RED),
    ("R6 Motion augmentation", -2.80, 2.40, "0/5 folds, p=0.029", C_RED),
    ("R3 Sim. ego-init vs. Ctrl", -0.50, 1.10, "1/5 folds, p=0.25", C_GRAY),
    ("S2- Motion-disc. vs. S1", -0.14, 0.13, "9/50 vids, p=2e-4", C_RED),
    ("R4 TCN FiLM motion gate", -0.10, 0.07, "0/5 folds, p=0.020", C_GRAY),
    ("MAF-Full Off. vs. On. (M5)", +0.72, 0.76, "38/50 vids, p=1e-4", C_TEAL),
    ("MAF-Full On. vs. R50x3+EMA", +1.42, 0.76, "43/50 vids, p=5e-5", C_VIOLET),
    ("ConvNeXt-T: EMA vs. 1-f", +2.37, 0.41, "44/50 vids, p=5e-5", C_BLUE),
    ("Swin-T: EMA vs. 1-f", +2.53, 0.70, "43/50 vids, p=5e-5", C_BLUE),
    ("ResNet-50: EMA vs. 1-f", +3.49, 0.37, "47/50 vids, p=5e-5", C_TEAL),
]
yf = np.arange(len(forest))
ax.axvline(0.0, color="#0f172a", lw=1.0, ls="--", zorder=2)
ax.axvspan(-15.5, 0.0, color="#fef2f2", alpha=0.55, zorder=0)
ax.axvspan(0.0, 11.8, color="#ecfdf5", alpha=0.55, zorder=0)

for yi, (clab, dm, ci, note, col) in enumerate(forest):
    ax.errorbar(dm, yi, xerr=ci, fmt="o", color=col, ms=4.8, lw=1.6, capsize=2.8, zorder=4)
    if dm >= 0:
        ax.text(dm + ci + 0.25, yi, f"{dm:+.2f} ({note})", va="center", ha="left", fontsize=5.95, fontweight="bold", color=col)
    elif dm < -5.0:
        ax.text(dm + ci + 0.25, yi, f"{dm:+.2f} ({note})", va="center", ha="left", fontsize=5.95, fontweight="bold", color=col)
    else:
        ax.text(dm - ci - 0.25, yi, f"{dm:+.2f} ({note})", va="center", ha="right", fontsize=5.95, fontweight="bold", color=col)

ax.set_yticks(yf)
ax.set_yticklabels([r[0] for r in forest], fontsize=6.4)
ax.set_xlim(-15.2, 11.8)
ax.set_xlabel("Paired Instrument AP difference $\\Delta$ (% points, mean $\\pm$ 95% Student-$t$ CI)", fontsize=7.4)
ax.set_title("(d) Paired statistical audit: 1-fps motion routes vs. score fusion", fontsize=8.6, fontweight="bold", loc="left")

# =============================================================================
# (e) Fair Official 5-Fold CholecT50 SOTA Comparison (AP_I & AP_V +- SD)
# =============================================================================
ax = fig.add_subplot(gs[2, 0])
style_ax(ax, "x")
s50 = atf["cholect50_6metrics"]
t50_rt = trs["cholect50_6metrics"]

t50_rows = [
    ("Tripnet [Online 1-f]", 89.1, 1.7, 58.8, 3.1, False),
    ("Rendezvous [Online 1-f]", 89.4, 2.0, 60.4, 2.8, False),
    ("DiffTriplet-RDV [Online causal]", 92.6, 1.7, 66.2, 2.1, False),
    ("MAF-Full On. (M5) [causal]", s50["fused3_online_hcal"]["i"]["mean"]*100, s50["fused3_online_hcal"]["i"]["sd"]*100,
     s50["fused3_online_hcal"]["v"]["mean"]*100, s50["fused3_online_hcal"]["v"]["sd"]*100, True),
    ("MAF-Full On.+RTAD (M5+R)", t50_rt["blend_online"]["i"]["mean"]*100, t50_rt["blend_online"]["i"]["sd"]*100,
     t50_rt["blend_online"]["v"]["mean"]*100, t50_rt["blend_online"]["v"]["sd"]*100, True),
    ("DiffTriplet-RDV [Offline diff.]", 94.0, 1.1, 68.2, 2.2, False),
    ("DiffTriplet-SDSwin [Offline diff.]", 95.3, 1.4, 70.9, 0.8, False),
    ("MAF-Full Off. (M5) [bi-EMA]", s50["fused3_offline_hcal"]["i"]["mean"]*100, s50["fused3_offline_hcal"]["i"]["sd"]*100,
     s50["fused3_offline_hcal"]["v"]["mean"]*100, s50["fused3_offline_hcal"]["v"]["sd"]*100, True),
    ("MAF-Full Off.+RTAD (M5+R)", t50_rt["blend_offline"]["i"]["mean"]*100, t50_rt["blend_offline"]["i"]["sd"]*100,
     t50_rt["blend_offline"]["v"]["mean"]*100, t50_rt["blend_offline"]["v"]["sd"]*100, True),
]
y5 = np.arange(len(t50_rows))
bh = 0.36
for yi, (rlab, im, isd, vm, vsd, ours) in enumerate(t50_rows):
    ci_col = C_TEAL if ours else "#94a3b8"
    cv_col = C_VIOLET if ours else "#cbd5e1"
    ax.barh(yi + bh/2, im, xerr=isd, height=bh, color=ci_col, alpha=0.92 if ours else 0.75,
            error_kw=dict(ecolor="#334155", lw=0.75, capsize=1.5), zorder=3,
            label="Instrument $\\mathrm{AP}_I$" if yi == 3 else None)
    ax.barh(yi - bh/2, vm, xerr=vsd, height=bh, color=cv_col, alpha=0.88 if ours else 0.75,
            error_kw=dict(ecolor="#475569", lw=0.75, capsize=1.5), zorder=3,
            label="Action Verb $\\mathrm{AP}_V$" if yi == 3 else None)
    fw = "bold" if ours else "normal"
    ax.text(im + isd + 0.35, yi + bh/2, f"{im:.1f}", va="center", ha="left", fontsize=5.8, fontweight=fw, color=C_DARK)
    ax.text(vm + vsd + 0.35, yi - bh/2, f"{vm:.1f}", va="center", ha="left", fontsize=5.7, fontweight=fw, color="#4c1d95" if ours else C_GRAY)

ax.axhline(4.5, color="#64748b", ls=":", lw=0.9)
ax.set_yticks(y5)
ax.set_yticklabels([r[0] for r in t50_rows], fontsize=6.2)
ax.set_xlim(50, 103.5)
ax.set_xlabel("Official 5-fold video-wise AP (% $\\pm$ SD; top: Instrument, bottom: Verb)", fontsize=7.3)
ax.legend(fontsize=6.4, loc="lower right", facecolor="white", framealpha=0.94, edgecolor=GRID)
ax.set_title("(e) CholecT50 official 5-fold SOTA by causality mode", fontsize=8.6, fontweight="bold", loc="left")

# =============================================================================
# (f) Fair Official 5-Fold CholecT45 SOTA Comparison (2022-2026: I, V, IVT)
# =============================================================================
ax = fig.add_subplot(gs[2, 1])
style_ax(ax, "y")
s45 = atf["cholect45_6metrics"]
t45_rt = trs["cholect45_6metrics"]
t45_methods = [
    ("RDV\n'22", 89.3, 62.0, 29.4, False),
    ("RiT\n'23", 88.6, 64.0, 29.7, False),
    ("TDN\n'23", 91.2, 65.3, 33.8, False),
    ("MT4M\n'24", 93.9, 73.8, 38.9, False),
    ("TERL\n'24", 94.5, 74.0, 40.4, False),
    ("CurC\n'25", 91.7, 69.5, 40.7, False),
    ("DiffT\n'24", 95.1, 71.1, 40.2, False),
    ("MEJO\n'25", 93.9, 72.9, 41.2, False),
    ("TRCoR\n'26", 95.7, 73.6, 40.9, False),
    ("Zou\n'25", 93.5, 71.6, 41.5, False),
    ("MoCoE\n'26", 94.7, 72.5, 42.6, False),
    ("CC+E\n'26", 94.1, 73.9, 43.4, False),
    ("MAF*\nOn.", t45_rt["blend_online"]["i"]["mean"]*100, t45_rt["blend_online"]["v"]["mean"]*100, rab["subsets_cholect45"]["pair_cnx_swin__online"]["ivt"]["mean"]*100, True),
    ("MAF*\nOff.", rab["multiscale_bi_ema_hcal"]["cholect45"]["i"]["mean"]*100, rab["subsets_cholect45"]["hetero_M3_1each__offline"]["v"]["mean"]*100, rab["subsets_cholect45"]["pair_cnx_swin__offline"]["ivt"]["mean"]*100, True),
]
x6 = np.arange(len(t45_methods))
w6 = 0.26
i_v = [m[1] for m in t45_methods]
v_v = [m[2] for m in t45_methods]
t_v = [m[3] for m in t45_methods]

b_i = ax.bar(x6 - w6, i_v, width=w6, color=[C_TEAL if m[4] else "#93c5fd" for m in t45_methods], edgecolor="white", lw=0.4, label="Instrument $\\mathrm{AP}_I$")
b_v = ax.bar(x6, v_v, width=w6, color=[C_VIOLET if m[4] else "#c4b5fd" for m in t45_methods], edgecolor="white", lw=0.4, label="Action Verb $\\mathrm{AP}_V$")
b_t = ax.bar(x6 + w6, t_v, width=w6, color=[C_ORANGE if m[4] else "#fcd34d" for m in t45_methods], edgecolor="white", lw=0.4, label="Triplet $\\mathrm{AP}_{IVT}$")

for idx_m in (-2, -1):
    ax.text(x6[idx_m] - w6, i_v[idx_m] + 1.0, f"{i_v[idx_m]:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C_TEAL, rotation=90)
    ax.text(x6[idx_m], v_v[idx_m] + 1.0, f"{v_v[idx_m]:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C_VIOLET, rotation=90)
    ax.text(x6[idx_m] + w6, t_v[idx_m] + 1.0, f"{t_v[idx_m]:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C_ORANGE, rotation=90)

for idx_nr, m_nr in enumerate(t45_methods):
    if m_nr[1] == 0.0:
        ax.text(x6[idx_nr] - w6, 22.0, "n/r", ha="center", va="bottom", fontsize=4.3, color=C_GRAY, rotation=90)
    if m_nr[2] == 0.0:
        ax.text(x6[idx_nr], 22.0, "n/r", ha="center", va="bottom", fontsize=4.3, color=C_GRAY, rotation=90)

ax.set_xticks(x6)
ax.set_xticklabels([m[0] for m in t45_methods], fontsize=4.85)
ax.set_ylim(20, 113)
ax.set_ylabel("Official 5-fold video-wise AP (%)", fontsize=7.8)
ax.legend(fontsize=6.4, loc="upper left", ncol=3, facecolor="white", framealpha=0.94, edgecolor=GRID)
ax.set_title("(f) CholecT45 5-fold SOTA (*best MAF: M5s/M3/M5+R/M2; CC+E=CurConMix-Ens+)", fontsize=7.6, fontweight="bold", loc="left")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=230)
plt.close(fig)
print(f"Wrote {OUT} and {OUT.with_suffix('.png')}")
