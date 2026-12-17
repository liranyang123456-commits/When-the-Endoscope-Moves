"""Generate publication-grade multi-panel figure for surgical action (10 verbs)
recognition under camera ego-motion, Q1..Q5 verb/triplet degradation & recovery,
and cross-architecture error complementarity across ResNet-50, ConvNeXt-T, Swin-T.
Outputs: paper/figs/fig_action_recognition.pdf and paper/figs/fig_action_recognition.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    d = json.loads((root / "results/fusion_and_hazard/action_triplet_full.json").read_text())
    pv = d["per_verb_q1_q5"]
    vq = d["verb_ap_by_quintile"]
    tq = d["triplet_ap_by_quintile"]
    comp = d["architecture_complementarity"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.3,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(11.6, 7.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], wspace=0.25, hspace=0.35)

    # ---- (a) Top full-width: 10-Class Per-Verb Q1 vs Q5 AP and 3-Backbone Recovery ----
    ax = fig.add_subplot(gs[0, :])
    verbs = sorted(pv.keys(), key=lambda v: -pv[v]["n_pos_all"])
    x = np.arange(len(verbs))
    w = 0.20
    q1_cnx = [pv[v]["cnx_s0"]["ap_q1"] * 100 for v in verbs]
    q5_r50 = [pv[v]["r50_s0"]["ap_q5"] * 100 for v in verbs]
    q5_cnx = [pv[v]["cnx_s0"]["ap_q5"] * 100 for v in verbs]
    q5_f3o = [pv[v]["f3_off"]["ap_q5"] * 100 for v in verbs]

    b0 = ax.bar(x - 1.5 * w, q1_cnx, width=w, color="#93C5FD", edgecolor="#1D4ED8", lw=0.6, label="ConvNeXt-T single-frame (Q1 calm)")
    b1 = ax.bar(x - 0.5 * w, q5_r50, width=w, color="#FCA5A5", edgecolor="#B91C1C", lw=0.6, label="ResNet-50 single-frame (Q5 fast)")
    b2 = ax.bar(x + 0.5 * w, q5_cnx, width=w, color="#FCD34D", edgecolor="#B45309", lw=0.6, label="ConvNeXt-T single-frame (Q5 fast)")
    b3 = ax.bar(x + 1.5 * w, q5_f3o, width=w, color="#10B981", edgecolor="#065F46", lw=0.6, label="3-Backbone bi-EMA fusion (Q5 fast)")

    for rect in b3:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}",
                ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#065F46")

    vlabels = [f"{v.replace('_', ' ')}\n(n={pv[v]['n_pos_all']:,})" for v in verbs]
    ax.set_xticks(x)
    ax.set_xticklabels(vlabels, fontsize=7.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Per-Verb Pooled AP (%)")
    ax.set_title("(a) CholecT50 10-Class Surgical Action Verb AP: Calm (Q1) vs. High Ego-Motion (Q5) and 3-Backbone Recovery")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, ncol=4, fontsize=7.0)

    # ---- (b) Bottom-left: Verb & Triplet AP across Q1..Q5 Motion Quintiles ----
    ax = fig.add_subplot(gs[1, 0])
    qs = np.arange(1, 6)
    qlabels = ["Q1\n(<12.3)", "Q2\n(12–20)", "Q3\n(20–32)", "Q4\n(32–58)", "Q5\n(>58.3 px)"]
    ax.plot(qs, np.array(vq["r50_single"]) * 100, "o:", color="#DC2626", lw=1.4, ms=4.5, label="Verb: ResNet-50 (1-f)")
    ax.plot(qs, np.array(vq["convnext_single"]) * 100, "s--", color="#D97706", lw=1.5, ms=4.5, label="Verb: ConvNeXt-T (1-f)")
    ax.plot(qs, np.array(vq["swin_single"]) * 100, "^--", color="#2563EB", lw=1.5, ms=4.5, label="Verb: Swin-T (1-f)")
    ax.plot(qs, np.array(vq["fused3_online_ema"]) * 100, "D-", color="#059669", lw=2.0, ms=5.0, label="Verb: 3-BB Online EMA")
    ax.plot(qs, np.array(vq["fused3_offline_bi_ema"]) * 100, "P-", color="#6D28D9", lw=2.1, ms=5.5, label="Verb: 3-BB Offline bi-EMA")

    ax2 = ax.twinx()
    ax2.plot(qs, np.array(tq["convnext_single"]) * 100, "v:", color="#92400E", lw=1.2, ms=4.0, alpha=0.75, label="Triplet: ConvNeXt-T (1-f)")
    ax2.plot(qs, np.array(tq["fused3_offline_hcal"]) * 100, "*-", color="#111827", lw=1.8, ms=6.2, label="Triplet: 3-BB Offline hCal")
    ax2.set_ylabel("Triplet Macro AP (%)", color="#111827")
    ax2.tick_params(axis="y", colors="#111827")
    ax2.set_ylim(10, 40)

    ax.set_xticks(qs)
    ax.set_xticklabels(qlabels)
    ax.set_ylim(38, 70)
    ax.set_xlabel("RAFT 1-s Ego-Motion Quintile (px/s)")
    ax.set_ylabel("Surgical Verb Macro AP (%)", color="#1E3A8A")
    ax.set_title("(b) Action Verb & Triplet AP Across Motion Quintiles")
    ax.grid(True, ls=":", alpha=0.45)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.5, ncol=2)

    # ---- (c) Bottom-right: Cross-Architecture Residual Correlation & Q5 Error Complementarity ----
    ax = fig.add_subplot(gs[1, 1])
    regimes = ["All Frames", "Q1 (Calm)", "Q5 (Fast Motion)"]
    rkeys = ["all", "Q1", "Q5"]
    x3 = np.arange(len(regimes))
    w3 = 0.21
    c_rc = [comp[k]["resid_corr_r50_cnx"] for k in rkeys]
    c_rs = [comp[k]["resid_corr_r50_swn"] for k in rkeys]
    c_cs = [comp[k]["resid_corr_cnx_swn"] for k in rkeys]
    uniq = [comp[k]["unique_error_correctable_by_majority"] for k in rkeys]

    p1 = ax.bar(x3 - 1.5 * w3, c_rc, width=w3, color="#60A5FA", label="Resid. corr(R50, CNX)")
    p2 = ax.bar(x3 - 0.5 * w3, c_rs, width=w3, color="#818CF8", label="Resid. corr(R50, Swin)")
    p3 = ax.bar(x3 + 0.5 * w3, c_cs, width=w3, color="#A78BFA", label="Resid. corr(CNX, Swin)")
    p4 = ax.bar(x3 + 1.5 * w3, uniq, width=w3, color="#059669", label="Single-model errors (majority-fixable)")

    for bars, col in [(p1, "#1E40AF"), (p2, "#3730A3"), (p3, "#5B21B6"), (p4, "#065F46")]:
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)

    ax.set_xticks(x3)
    ax.set_xticklabels(regimes)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Correlation $\\rho_{kl}$ / Fraction of Any-Error Frames")
    ax.set_title("(c) Cross-Architecture Diversity & Proposition 4 Mechanism")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.8, ncol=2)

    out_pdf = root / "paper/figs/fig_action_recognition.pdf"
    out_png = root / "paper/figs/fig_action_recognition.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
