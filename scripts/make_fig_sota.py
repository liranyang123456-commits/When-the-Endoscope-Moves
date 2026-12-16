"""Figure (Sec. E8/E9): Multi-backbone temporal fusion, Proposition 3 empirical verification,
and fair official 5-fold CholecT50 SOTA benchmark comparison.

Usage:
  python -I scripts/make_fig_sota.py <multibackbone_summary.json> <bins_raft.json> <out_pdf>

Panels (2x2 high-impact layout):
  (a) Per-fold instrument AP (%) across RAFT motion quintiles Q1..Q5 across visual backbones,
      online causal EMA, and offline zero-phase bi-EMA multi-backbone fusion.
  (b) Empirical verification of Proposition 3: 5.3x surge in step transition hazard P(y_t != y_{t-1})
      and resulting monotonic rise in theoretical optimal causal gain a_t*(m).
  (c) Q5 (>58.3 px) stationary vs. transition breakdown under single-frame (S0), constant EMA (S1),
      and motion-discounted EMA (m0=30 px).
  (d) Fair official 5-fold CholecT50 SOTA benchmark (mean +- SD across 5 folds) explicitly tagged
      by temporal causality regime ([Online Causal] vs. [Offline Whole-Video]).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FH, BINS, OUT = (Path(a) for a in sys.argv[1:4])
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.8,
    "figure.dpi": 300,
    "axes.linewidth": 0.65,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#555555",
    "xtick.color": "#444444",
    "ytick.color": "#333333",
    "axes.labelcolor": "#111827",
    "text.color": "#111827",
})
GRID = "#e5e7eb"
C_BLUE = "#257de0"
C_ORANGE = "#e86524"
C_TEAL = "#00997a"
C_VIOLET = "#6d28d9"
C_DARK = "#1e293b"
C_GRAY = "#64748b"

fh = json.loads(FH.read_text(encoding="utf-8"))
has_swin = bool(fh.get("has_swin", False))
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
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.55)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig = plt.figure(figsize=(7.4, 5.35), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.08, 1.0])

# =============================================================================
# (a) Cross-architecture & temporal fusion across RAFT motion quintiles
# =============================================================================
ax = fig.add_subplot(gs[0, 0])
style_ax(ax, "y")
q = fh["instrument_ap_by_quintile"]

fused_on_key = "fused3_online_ema" if has_swin and "fused3_online_ema" in q else "fused2_online_ema"
fused_off_key = "fused3_offline_bi_ema" if has_swin and "fused3_offline_bi_ema" in q else "fused2_offline_bi_ema"
fused_tag = "3-Backbone" if has_swin else "Multi-Backbone"

curves = [
    ("ResNet-50 single", np.array(q["r50_single"]) * 100, C_ORANGE, "--", "^", 3.7, 1.25),
    ("ResNet-50 + causal EMA", np.array(q["r50_ema"]) * 100, C_ORANGE, "-", "^", 3.9, 1.5),
]
if has_swin and "swin_single" in q:
    curves.append(("Swin-T single", np.array(q["swin_single"]) * 100, C_TEAL, "--", "s", 3.6, 1.2))
curves += [
    ("ConvNeXt-T single", np.array(q["convnext_single"]) * 100, C_BLUE, "--", "o", 3.7, 1.25),
    (f"{fused_tag} + causal EMA (Online)", np.array(q[fused_on_key]) * 100, C_VIOLET, "-", "D", 4.0, 1.75),
    (f"{fused_tag} + bi-EMA (Offline)", np.array(q[fused_off_key]) * 100, C_DARK, "-", "*", 5.0, 1.75),
]
for lab, vals, col, ls, mk, ms, lw in curves:
    ax.plot(x, vals, linestyle=ls, marker=mk, color=col, ms=ms, lw=lw, mec="white", mew=0.45, label=lab, zorder=3)

q5_off = float(q[fused_off_key][4]) * 100
q5_r50 = float(q["r50_single"][4]) * 100
ax.annotate(
    f"+{q5_off - q5_r50:.1f} AP\nin Q5",
    xy=(4, q5_off),
    xytext=(3.28, q5_off + 2.2),
    fontsize=6.1,
    fontweight="bold",
    color=C_DARK,
    arrowprops=dict(arrowstyle="->", lw=0.7, color=C_DARK),
)
ax.set_xticks(x)
ax.set_xticklabels(xl, fontsize=6.3)
ax.set_ylim(77.0, 98.8)
ax.set_xlabel("1-s RAFT motion quintile (px at 480-px height)", fontsize=7.2)
ax.set_ylabel("Per-fold instrument AP (%)", fontsize=7.4)
ax.legend(fontsize=5.55, loc="lower left", handlelength=1.7, handletextpad=0.35, labelspacing=0.19)
ax.set_title("(a) Cross-architecture recovery across motion quintiles", fontsize=8.0, fontweight="bold", loc="left")

# =============================================================================
# (b) Proposition 3 empirical verification: transition hazard & optimal gain a*
# =============================================================================
ax = fig.add_subplot(gs[0, 1])
style_ax(ax, "y")
haz = fh["hazard_by_motion_quintile"]
h_step = np.array([h["step_transition_rate"] * 100 for h in haz])
p3_r50 = np.array([r["a_star_opt_gain"] for r in fh["prop3_empirical"]["resnet50_15runs"]])
p3_cnx = np.array([r["a_star_opt_gain"] for r in fh["prop3_empirical"]["convnext_tiny_5runs"]])

bars = ax.bar(x, h_step, width=0.48, color="#fed7aa", edgecolor=C_ORANGE, lw=0.8, label="Step flip hazard $\\Pr(y_t\\neq y_{t-1})$", zorder=2)
for xi, hv in zip(x, h_step):
    ax.text(xi, hv + 0.45, f"{hv:.1f}%", ha="center", va="bottom", fontsize=5.9, color=C_ORANGE, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(xl, fontsize=6.3)
ax.set_ylim(0, 24.5)
ax.set_xlabel("1-s RAFT motion quintile (px at 480-px height)", fontsize=7.2)
ax.set_ylabel("Step transition rate (%)", color=C_ORANGE, fontsize=7.3)
ax.tick_params(axis="y", labelcolor=C_ORANGE)

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color(C_VIOLET)
ax2.spines["right"].set_linewidth(0.65)
ax2.plot(x, p3_r50, "-^", color=C_BLUE, ms=4.0, lw=1.5, mec="white", mew=0.45, label="Optimal gain $a_t^*(m)$ (ResNet-50)", zorder=4)
ax2.plot(x, p3_cnx, "-D", color=C_VIOLET, ms=4.0, lw=1.6, mec="white", mew=0.45, label="Optimal gain $a_t^*(m)$ (ConvNeXt-T)", zorder=4)
if has_swin and "swin_t_5runs" in fh["prop3_empirical"]:
    p3_sw = np.array([r["a_star_opt_gain"] for r in fh["prop3_empirical"]["swin_t_5runs"]])
    ax2.plot(x, p3_sw, "-s", color=C_TEAL, ms=3.8, lw=1.4, mec="white", mew=0.45, label="Optimal gain $a_t^*(m)$ (Swin-T)", zorder=4)
ax2.set_ylim(0.41, 0.66)
ax2.set_ylabel("Optimal causal gain $a_t^*(m)$", color=C_VIOLET, fontsize=7.3)
ax2.tick_params(axis="y", labelcolor=C_VIOLET)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=5.75, loc="upper left", handlelength=1.6, handletextpad=0.35, labelspacing=0.22)
ax.set_title("(b) Prop. 3 verification: 5.3x hazard surge lifts $a_t^*(m)$", fontsize=8.0, fontweight="bold", loc="left")

# =============================================================================
# (c) Stationary vs. transition frames in Q5 (>58.3 px)
# =============================================================================
ax = fig.add_subplot(gs[1, 0])
style_ax(ax, "y")
tr_r = fh["q5_corruption_transition_tradeoff"]["resnet50_15runs"]
tr_c = fh["q5_corruption_transition_tradeoff"]["convnext_tiny_5runs"]
groups = [
    ("R50\nStat.", tr_r["Q5_stationary"]),
    ("R50\nTrans.", tr_r["Q5_transition"]),
    ("CNX-T\nStat.", tr_c["Q5_stationary"]),
    ("CNX-T\nTrans.", tr_c["Q5_transition"]),
]
if has_swin and "swin_t_5runs" in fh["q5_corruption_transition_tradeoff"]:
    tr_s = fh["q5_corruption_transition_tradeoff"]["swin_t_5runs"]
    groups += [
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
ax.bar(g_idx + w, s2_vals, width=w, color=C_TEAL, edgecolor="white", lw=0.5, label="Motion-discounted ($m_0{=}30$ px)", zorder=3)

for i in range(len(groups)):
    if i % 2 == 1:
        drop = s1_vals[i] - s2_vals[i]
        ax.text(g_idx[i] + w + 0.06, s2_vals[i] + 0.9, f"-{drop:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#b91c1c")

ax.set_xticks(g_idx)
ax.set_xticklabels([g[0] for g in groups], fontsize=6.1)
ax.set_ylim(44, 108)
ax.set_yticks([50, 60, 70, 80, 90, 100])
ax.set_xlabel("Fastest motion quintile Q5 (>58.3 px): label state", fontsize=7.2)
ax.set_ylabel("Pooled instrument AP (%)", fontsize=7.4)
ax.legend(fontsize=5.8, loc="upper right", ncol=1, handlelength=1.3, handletextpad=0.35, labelspacing=0.22)
ax.set_title("(c) Motion discounting collapses on Q5 tool transitions", fontsize=8.0, fontweight="bold", loc="left")

# =============================================================================
# (d) Fair Official 5-Fold CholecT50 SOTA Comparison (Instrument AP +- SD)
# =============================================================================
ax = fig.add_subplot(gs[1, 1])
style_ax(ax, "x")
fs = fh["fusion_summary"]

# Every entry: (label, mean_I_AP, sd_I_AP, regime_color, is_ours)
bench_rows = [
    ("Tripnet [Online 1-f]", 89.1, 1.7, C_GRAY, False),
    ("Rendezvous [Online 1-f]", 89.4, 2.0, C_GRAY, False),
    ("DiffTriplet-RDV [Offline diff.]", 92.6, 1.7, "#94a3b8", False),
    ("Ours: R50x3+EMA [Online causal]", fs["r50_3seed_ema"]["i"]["mean"] * 100, fs["r50_3seed_ema"]["i"]["sd"] * 100, C_BLUE, True),
]
if has_swin and "swin_ema" in fs:
    bench_rows.append(
        ("Ours: Swin-T+EMA [Online causal]", fs["swin_ema"]["i"]["mean"] * 100, fs["swin_ema"]["i"]["sd"] * 100, C_BLUE, True)
    )
bench_rows += [
    ("Ours: CNX-T+EMA [Online causal]", fs["convnext_ema"]["i"]["mean"] * 100, fs["convnext_ema"]["i"]["sd"] * 100, C_BLUE, True),
    (f"Ours: {fused_tag} [Online causal]", fs[fused_on_key]["i"]["mean"] * 100, fs[fused_on_key]["i"]["sd"] * 100, C_VIOLET, True),
    ("DiffTriplet-SDSwin [Offline diff.]", 95.3, 1.4, C_ORANGE, False),
    ("Ours: CNX-T [Offline bi-EMA]", fs["convnext_bi_ema"]["i"]["mean"] * 100, fs["convnext_bi_ema"]["i"]["sd"] * 100, C_TEAL, True),
    (f"Ours: {fused_tag} [Offline bi-EMA]", fs[fused_off_key]["i"]["mean"] * 100, fs[fused_off_key]["i"]["sd"] * 100, C_TEAL, True),
]

y_pos = np.arange(len(bench_rows))
for yi, (blab, bmean, bsd, bcol, is_ours) in enumerate(bench_rows):
    ax.barh(yi, bmean, xerr=bsd, height=0.62, color=bcol, alpha=0.88 if is_ours else 0.65,
            edgecolor="white", lw=0.5, error_kw=dict(ecolor="#334155", lw=0.85, capsize=1.8), zorder=3)
    ax.text(
        bmean + bsd + 0.18, yi,
        f"{bmean:.1f}±{bsd:.1f}",
        va="center", ha="left",
        fontsize=5.85,
        fontweight="bold" if is_ours and bmean >= 94.8 else "normal",
        color="#0f172a",
    )

ax.axvline(95.3, color=C_ORANGE, ls="--", lw=0.85, zorder=2)
ax.set_yticks(y_pos)
ax.set_yticklabels([r[0] for r in bench_rows], fontsize=5.85)
ax.set_xlim(85.0, 100.6)
ax.set_xlabel("Official 5-fold video-wise instrument AP (% ± SD)", fontsize=7.2)
ax.set_title("(d) Fair official 5-fold benchmark by temporal mode", fontsize=8.0, fontweight="bold", loc="left")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), bbox_inches="tight", dpi=240)
plt.close(fig)
print(f"Wrote {OUT} (has_swin={has_swin})")
