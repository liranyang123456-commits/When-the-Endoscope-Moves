"""CholecT50 instrument AP under camera ego-motion (Fig. 4), drawn at print size.

Printed width is one IEEE column (3.5 in), so the font sizes below are printed sizes.
(a) Per-instrument pooled AP, Q1 calm vs. Q5 fast, and causal EMA recovery (ConvNeXt-T).
(b) Per-fold instrument AP across motion quintiles for three backbones and MAF-Full (M5).
(c) Single-frame ROC-AUC across quintiles within each sharpness tertile (ResNet-50).
Outputs: paper/figs/fig_motion_instrument.pdf and paper/figs/fig_motion_instrument.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def style(ax):
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.4, ls="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build():
    m1 = json.loads((ROOT / "results/official_rn50/m1_confound_raft_15runs.json").read_text(encoding="utf-8"))
    pi_r50 = json.loads((ROOT / "results/official_rn50/m1_per_instrument_15runs.json").read_text(encoding="utf-8"))
    pi_cnx = json.loads((ROOT / "results/official_convnext/m1_per_instrument.json").read_text(encoding="utf-8"))
    mb = json.loads((ROOT / "results/fusion_and_hazard/multibackbone_summary.json").read_text(encoding="utf-8"))
    out_pdf = ROOT / "paper/figs/fig_motion_instrument.pdf"

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 5.6, "axes.titlesize": 6.0, "axes.titleweight": "bold",
        "axes.labelsize": 5.6, "xtick.labelsize": 5.2, "ytick.labelsize": 5.2, "legend.fontsize": 5.0,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    q_lbls = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    x5 = np.arange(5)

    fig = plt.figure(figsize=(3.5, 3.15))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.62, wspace=0.40,
                          left=0.105, right=0.995, top=0.955, bottom=0.085)

    # (a) per-instrument AP
    ax = fig.add_subplot(gs[0, :])
    style(ax)
    order = [2, 3, 0, 1, 4, 5]
    names = [pi_r50["names"][i] for i in order]
    pq1 = [pi_r50["prevalence_by_quintile"][0][i] * 100 for i in order]
    pq5 = [pi_r50["prevalence_by_quintile"][4][i] * 100 for i in order]
    r50_q5 = np.array([pi_r50["ap_single"][4][i] * 100 for i in order])
    cnx_q1 = np.array([pi_cnx["ap_single"][0][i] * 100 for i in order])
    cnx_q5 = np.array([pi_cnx["ap_single"][4][i] * 100 for i in order])
    cnx_s1 = np.array([pi_cnx["ap_ema"][4][i] * 100 for i in order])
    xi = np.arange(len(names))
    w = 0.2
    ax.bar(xi - 1.5 * w, cnx_q1, w, color="#BFDBFE", edgecolor="#2563EB", lw=0.35, label="CNX-T 1-f, Q1")
    ax.bar(xi - 0.5 * w, cnx_q5, w, color="#FCD34D", edgecolor="#B45309", lw=0.35, label="CNX-T 1-f, Q5")
    ax.bar(xi + 0.5 * w, cnx_s1, w, color="#10B981", edgecolor="#047857", lw=0.35, label="CNX-T EMA, Q5")
    ax.bar(xi + 1.5 * w, r50_q5, w, color="#EF9A9A", edgecolor="#B91C1C", lw=0.35, label="R50 1-f, Q5")
    for k in range(len(names)):
        d = cnx_q5[k] - cnx_q1[k]
        if d <= -8:
            ax.text(xi[k] - 0.5 * w, cnx_q5[k] + 1.0, f"{d:.0f}", ha="center", va="bottom", fontsize=4.6,
                    color="#B45309", fontweight="bold")
    ax.set_xticks(xi)
    ax.set_xticklabels([f"{n}\n{a:.0f}→{b:.0f}%" for n, a, b in zip(names, pq1, pq5)], fontsize=4.9)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_ylim(50, 112)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_ylabel("Pooled AP (%)", labelpad=1)
    ax.set_title("(a) Per-instrument AP, calm Q1 vs. fast Q5 (prevalence Q1→Q5)", pad=2)
    ax.legend(loc="upper center", ncol=4, frameon=False, handlelength=1.0, columnspacing=0.8,
              borderaxespad=0.0, bbox_to_anchor=(0.5, 1.02))

    # (b) per-fold AP across quintiles
    ax = fig.add_subplot(gs[1, 0])
    style(ax)
    iq = mb["instrument_ap_by_quintile"]
    curves = [
        ("R50 1-f", iq["r50_single"], "--^", "#DC2626"),
        ("Swin-T 1-f", iq["swin_single"], "--s", "#2563EB"),
        ("CNX-T 1-f", iq["convnext_single"], "--o", "#D97706"),
        ("M5 online", iq["fused3_online_ema"], "-D", "#0D9488"),
        ("M5 offline", iq["fused3_offline_bi_ema"], "-o", "#1D3E63"),
    ]
    for lab, vals, fmt, col in curves:
        ax.plot(x5, np.array(vals) * 100, fmt, color=col, lw=0.9, ms=2.2, mec="white", mew=0.3, label=lab)
    ax.set_xticks(x5)
    ax.set_xticklabels(q_lbls)
    ax.set_ylim(79, 98)
    ax.set_ylabel("Per-fold AP (%)", labelpad=1)
    ax.set_xlabel("Motion quintile", labelpad=1)
    ax.set_title("(b) Instrument AP vs. motion", pad=2)
    ax.legend(loc="lower left", ncol=2, frameon=False, handlelength=1.4, columnspacing=0.6, borderaxespad=0.1)

    # (c) sharpness tertiles
    ax = fig.add_subplot(gs[1, 1])
    style(ax)
    W = np.array(m1["auc_by_quintile_within_sharpness"]["inst"], float)
    for row, (col, mk, lab) in zip(W, [("#7DD3FC", "s", "Blurriest"), ("#2563EB", "o", "Middle"), ("#1E3A8A", "D", "Sharpest")]):
        ax.plot(x5, row, "-" + mk, color=col, lw=0.9, ms=2.2, mec="white", mew=0.3, label=lab)
    ax.set_xticks(x5)
    ax.set_xticklabels(q_lbls)
    ax.set_ylim(0.905, 0.985)
    ax.set_ylabel("R50 ROC-AUC", labelpad=1)
    ax.set_xlabel("Motion quintile", labelpad=1)
    ax.set_title("(c) Within sharpness tertiles", pad=2)
    ax.legend(loc="lower left", frameon=False, handlelength=1.4, borderaxespad=0.1)

    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    build()
