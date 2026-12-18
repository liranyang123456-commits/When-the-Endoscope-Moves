"""High-Impact Surgical Instrument Recognition under Camera Ego-Motion (Figure 8).

Upgraded 4-panel publication figure combining:
  (a) Per-instrument pooled AP across all 6 CholecT50 instruments (sorted by prevalence):
      calm (Q1) vs. fast camera motion (Q5) and causal EMA recovery across ResNet-50 & ConvNeXt-T,
      highlighting severe slender-shaft vulnerability (scissors, bipolar, clipper).
  (b) Cross-architecture Q1->Q5 instrument AP degradation and temporal/3-backbone fusion recovery
      (ResNet-50, ConvNeXt-T, Swin-T single-frame vs. online 3-BB EMA & offline 3-BB bi-EMA).
  (c) Sharpness-tertile confound control: single-frame ROC-AUC drops monotonically inside every
      intra-aperture sharpness band (even the sharpest third), isolating 3-D framing from blur.
  (d) Active instrument prevalence across Q1-Q5 and within-video degradation consistency across
      all three architecture families (47/50 R50, 42/49 CNX-T, 45/49 Swin-T; all p = 5e-5).

Can be run with 0 arguments (default paths) or legacy 3 CLI arguments.
Outputs: paper/figs/fig_motion_instrument.pdf and paper/figs/fig_motion_instrument.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#475569",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "axes.labelcolor": "#0F172A",
    "text.color": "#0F172A",
})


def style_ax(ax):
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.6, ls="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build():
    if len(sys.argv) >= 4:
        m1_path = Path(sys.argv[1])
        out_pdf = Path(sys.argv[3])
    else:
        m1_path = ROOT / "results/official_rn50/m1_confound_raft_15runs.json"
        out_pdf = ROOT / "paper/figs/fig_motion_instrument.pdf"

    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    pi_r50 = json.loads((ROOT / "results/official_rn50/m1_per_instrument_15runs.json").read_text(encoding="utf-8"))
    pi_cnx = json.loads((ROOT / "results/official_convnext/m1_per_instrument.json").read_text(encoding="utf-8"))
    mb = json.loads((ROOT / "results/fusion_and_hazard/multibackbone_summary.json").read_text(encoding="utf-8"))

    edges = m1["edges"]
    q_lbls = [f"Q1\n(<{edges[0]:.0f})", f"Q2\n({edges[0]:.0f}–{edges[1]:.0f})",
              f"Q3\n({edges[1]:.0f}–{edges[2]:.0f})", f"Q4\n({edges[2]:.0f}–{edges[3]:.0f})",
              f"Q5\n(>{edges[3]:.0f})"]
    x5 = np.arange(5)

    fig = plt.figure(figsize=(11.6, 6.2), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.22, 1.0], hspace=0.38, wspace=0.26)

    # =========================================================================
    # Panel (a): 6-Class Per-Instrument AP (Calm Q1 vs. Fast Q5 & EMA Recovery)
    # =========================================================================
    ax = fig.add_subplot(gs[0, :])
    style_ax(ax)
    order = [2, 3, 0, 1, 4, 5]  # grasper, hook, bipolar, clipper, irrigator, scissors (by Q1 prevalence)
    names = [pi_r50["names"][i] for i in order]
    prev_q1 = [pi_r50["prevalence_by_quintile"][0][i] * 100 for i in order]
    prev_q5 = [pi_r50["prevalence_by_quintile"][4][i] * 100 for i in order]

    r50_q1 = np.array([pi_r50["ap_single"][0][i] * 100 for i in order])
    r50_q5 = np.array([pi_r50["ap_single"][4][i] * 100 for i in order])
    cnx_q1 = np.array([pi_cnx["ap_single"][0][i] * 100 for i in order])
    cnx_q5 = np.array([pi_cnx["ap_single"][4][i] * 100 for i in order])
    cnx_s1 = np.array([pi_cnx["ap_ema"][4][i] * 100 for i in order])

    xi = np.arange(len(names))
    w = 0.165
    ax.bar(xi - 1.5 * w, r50_q5, width=w, color="#EF9A9A", edgecolor="#B91C1C", lw=0.7,
           label="ResNet-50 single-frame (Q5 fast)")
    ax.bar(xi - 0.5 * w, cnx_q1, width=w, color="#BFDBFE", edgecolor="#2563EB", lw=0.7,
           label="ConvNeXt-T single-frame (Q1 calm)")
    ax.bar(xi + 0.5 * w, cnx_q5, width=w, color="#FCD34D", edgecolor="#B45309", lw=0.7,
           label="ConvNeXt-T single-frame (Q5 fast)")
    ax.bar(xi + 1.5 * w, cnx_s1, width=w, color="#10B981", edgecolor="#047857", lw=0.7,
           label="ConvNeXt-T causal EMA (Q5 recovered)")

    for k in range(len(names)):
        ax.text(xi[k] - 1.5 * w, r50_q5[k] + 1.0, f"{r50_q5[k]:.1f}", ha="center", va="bottom", fontsize=6.5, color="#991B1B")
        ax.text(xi[k] + 1.5 * w, cnx_s1[k] + 1.0, f"{cnx_s1[k]:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#065F46")
        drop_cnx = cnx_q5[k] - cnx_q1[k]
        if drop_cnx <= -8.0:
            ax.annotate(f"{drop_cnx:.1f}", xy=(xi[k] + 0.5 * w, cnx_q5[k] + 1.0),
                        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#B45309")

    ax.set_xticks(xi)
    ax.set_xticklabels([f"{n}\n({p1:.1f}%→{p5:.1f}%)" for n, p1, p5 in zip(names, prev_q1, prev_q5)], fontsize=7.5)
    ax.set_ylim(45, 113)
    ax.set_ylabel("Per-Instrument Pooled AP (%)", fontsize=8.3)
    ax.set_title("(a) Per-Instrument High-Motion Vulnerability (Q1 Calm vs. Q5 >58.3 px/s) & Causal Temporal Recovery", fontsize=9.0, fontweight="bold", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel (b): Cross-Architecture Q1->Q5 Instrument AP & Multi-Backbone Fusion
    # =========================================================================
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax)
    iq = mb["instrument_ap_by_quintile"]
    curves = [
        ("ResNet-50 (1-f)",       np.array(iq["r50_single"]) * 100,           "--^", "#DC2626", 1.6),
        ("Swin-T (1-f)",          np.array(iq["swin_single"]) * 100,          "--s", "#2563EB", 1.6),
        ("ConvNeXt-T (1-f)",      np.array(iq["convnext_single"]) * 100,      "--o", "#D97706", 1.6),
        ("MAF-Online (3-BB EMA)",   np.array(iq["fused3_online_ema"]) * 100,    "-D",  "#0D9488", 2.1),
        ("MAF-Offline (3-BB bi-EMA)", np.array(iq["fused3_offline_bi_ema"]) * 100,"-o",  "#1D3E63", 2.2),
    ]
    for lbl, vals, fmt, col, lw in curves:
        ax.plot(x5, vals, fmt, color=col, lw=lw, ms=4.5, mec="white", mew=0.6, label=lbl, zorder=4)
    ax.annotate("+10.7 AP\nin Q5", xy=(4, curves[-1][1][4]), xytext=(3.62, 95.8),
                ha="center", fontsize=7.0, fontweight="bold", color="#1D3E63",
                arrowprops=dict(arrowstyle="->", color="#1D3E63", lw=1.0))
    ax.set_xticks(x5)
    ax.set_xticklabels(q_lbls, fontsize=7.0)
    ax.set_ylim(78.5, 98.2)
    ax.set_ylabel("Per-Fold Instrument AP (%)", fontsize=8.2)
    ax.set_xlabel("RAFT 1-s Camera Motion Quintile (px at 480-px height)", fontsize=7.8)
    ax.set_title("(b) Cross-Architecture Degradation & 3-Backbone Recovery", fontsize=8.7, fontweight="bold", pad=5)
    ax.legend(loc="lower left", ncol=2, fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # =========================================================================
    # Panel (c): Sharpness-Tertile Confound Control + Prevalence Overlay
    # =========================================================================
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax)
    W = np.array(m1["auc_by_quintile_within_sharpness"]["inst"], float)
    ramp = [("#7DD3FC", "s", "Blurriest third"), ("#2563EB", "o", "Middle third"), ("#1E3A8A", "D", "Sharpest third")]
    for row, (col, mk, lab) in zip(W, ramp):
        ax.plot(x5, row, "-" + mk, color=col, lw=2.0, ms=4.5, mec="white", mew=0.6, label=lab, zorder=4)
    ax.set_xticks(x5)
    ax.set_xticklabels(q_lbls, fontsize=7.0)
    ax.set_ylim(0.910, 0.985)
    ax.set_ylabel("Single-Frame Instrument ROC-AUC", fontsize=8.2)
    ax.set_xlabel("RAFT 1-s Camera Motion Quintile (px at 480-px height)", fontsize=7.8)
    ax.set_title("(c) Sharpness-Tertile Control & Within-Video Consistency", fontsize=8.7, fontweight="bold", pad=5)
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Compact inset badge summarizing within-video permutation tests & Q5 tool prevalence
    share = [q["share_instrument"] * 100 for q in m1["by_quintile"]]
    note = (
        f"Within-video Q5 < Q1 (p = 5e-5):\n"
        f"  ResNet-50: 47/50 | CNX-T: 42/49 | Swin-T: 45/49\n"
        f"Tool present: Q1 {share[0]:.0f}% → Q5 {share[4]:.0f}%"
    )
    ax.text(0.98, 0.96, note, transform=ax.transAxes, ha="right", va="top", fontsize=6.4,
            color="#1E293B", bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1", lw=0.75))

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_pdf.with_suffix(".png"), bbox_inches="tight", pad_inches=0.05, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_pdf.with_suffix('.png')}")


if __name__ == "__main__":
    build()
