"""Reviewer-Grade Fusion Ablation, Calibration & Sensitivity 4-Panel Figure.

Generates paper/figs/fig_ablation.pdf and .png from
results/fusion_and_hazard/reviewer_ablation.json:
  (a) Equal-Budget (M=3) & 7-Subset Backbone Ablation (CholecT50 Offline AP)
  (b) Temporal Filter Family Comparison on Q5 Stationary vs. Q5 Transition Frames
      (directly verifying Property 5: S2+ hazard-boost vs. S1 constant vs. S2- collapse)
  (c) Probability Calibration Reliability Audit (Brier Score & 15-Bin ECE on Q5)
  (d) Broad Hyperparameter Sensitivity Plateau over EMA / bi-EMA Gain a in [0.05, 1.0]
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
IN_JSON = ROOT / "results/fusion_and_hazard/reviewer_ablation.json"
OUT_PDF = ROOT / "paper/figs/fig_ablation.pdf"
OUT_PNG = ROOT / "paper/figs/fig_ablation.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8.3,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#0f2942"
C_BLUE = "#165db8"
C_ORANGE = "#d95f18"
C_TEAL = "#0a7c66"
C_VIOLET = "#6d28d9"
C_RED = "#c82333"
C_SLATE = "#64748b"


def build():
    d = json.loads(IN_JSON.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.065, right=0.945, top=0.935, bottom=0.085, wspace=0.28, hspace=0.38)

    # -----------------------------------------------------------------
    # (a) Equal-Budget (M=3) & Subset Backbone Ablation (Offline, T50)
    # -----------------------------------------------------------------
    ax = axes[0, 0]
    sub_keys = [
        ("r50_1seed__offline", "R50\n(1s)"),
        ("r50_3seed_homog_M3__offline", "3x R50\n(Hom. M=3)"),
        ("cnx_1seed__offline", "CNX-T\n(1s)"),
        ("swin_1seed__offline", "Swin-T\n(1s)"),
        ("pair_cnx_swin__offline", "CNX+Swin\n(M=2)"),
        ("hetero_M3_1each__offline", "R+C+S\n(Het. M=3)"),
        ("full_M5_3r50_cnx_swin__offline", "Full 3-BB\n(M=5)"),
    ]
    xs = np.arange(len(sub_keys))
    w = 0.26
    vi = [d["subsets_cholect50"][k]["i"]["mean"] * 100 for k, _ in sub_keys]
    vv = [d["subsets_cholect50"][k]["v"]["mean"] * 100 for k, _ in sub_keys]
    vivt = [d["subsets_cholect50"][k]["ivt"]["mean"] * 100 for k, _ in sub_keys]

    b1 = ax.bar(xs - w, vi, w, color=C_BLUE, label=r"Instr. $\mathrm{AP}_I$", edgecolor="white", lw=0.4)
    b2 = ax.bar(xs, vv, w, color=C_TEAL, label=r"Verb $\mathrm{AP}_V$", edgecolor="white", lw=0.4)
    b3 = ax.bar(xs + w, vivt, w, color=C_VIOLET, label=r"Triplet $\mathrm{AP}_{IVT}$", edgecolor="white", lw=0.4)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=5.4, rotation=90, color="#1e293b")

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in sub_keys], fontsize=6.2)
    ax.set_ylim(25, 125)
    ax.set_ylabel("CholecT50 Offline Video-Wise AP (%)")
    ax.set_title("(a) Equal-Budget (M=3) & Architecture Subset Ablation", fontweight="bold", color=C_NAVY, pad=6)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.94, bbox_to_anchor=(0.5, 1.01))
    ax.annotate(
        "Het. vs. Hom. (M=3): +1.30% I (p=0.030, 5/5) | +4.37% V onl. (p=0.006)",
        xy=(5 - w, vi[5] + 6.5), xytext=(0.15, 108.5),
        fontsize=5.55, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef9c3", ec="#ca8a04", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#a16207", lw=1.0, connectionstyle="arc3,rad=-0.06"),
    )

    # -----------------------------------------------------------------
    # (b) Temporal Filter Family Comparison on Q5 Stationary vs. Transition
    # -----------------------------------------------------------------
    ax = axes[0, 1]
    f_items = [
        ("single_frame", "Single Frame"),
        ("motion_disc_S2minus_m30", "Motion-Disc. S2-"),
        ("causal_median", "Causal Median"),
        ("causal_boxcar", "Causal Boxcar"),
        ("causal_ema_S1", "Causal EMA (S1)"),
        ("prop3_hazard_boost_S2plus_fix", "Prop.5 Boost (S2+)"),
        ("offline_gaussian", "Offline Gaussian"),
        ("offline_bi_ema", "Offline bi-EMA"),
    ]
    ys = np.arange(len(f_items))
    q5_stat = [d["temporal_filters_q5_stat"][k]["mean"] * 100 for k, _ in f_items]
    q5_trans = [d["temporal_filters_q5_trans"][k]["mean"] * 100 for k, _ in f_items]
    bh = 0.36
    ax.barh(ys + bh / 2, q5_stat, bh, color=C_BLUE, alpha=0.88, label=r"Q5 Stationary ($y_t=y_{t-1}$)", edgecolor="white", lw=0.4)
    ax.barh(ys - bh / 2, q5_trans, bh, color=C_ORANGE, alpha=0.92, label=r"Q5 Transition ($y_t\neq y_{t-1}$)", edgecolor="white", lw=0.4)
    for i, (st, tr) in enumerate(zip(q5_stat, q5_trans)):
        ax.text(st + 0.6, i + bh / 2, f"{st:.1f}%", va="center", ha="left", fontsize=6.0, color=C_NAVY)
        ax.text(tr + 0.6, i - bh / 2, f"{tr:.1f}%", va="center", ha="left", fontsize=6.0,
                fontweight="bold" if i in (1, 5, 7) else "normal",
                color=C_RED if i == 1 else (C_TEAL if i in (5, 7) else "#7c2d12"))
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl in f_items], fontsize=6.5)
    ax.set_xlim(48, 103)
    ax.set_ylim(-0.65, len(f_items) + 0.55)
    ax.set_xlabel("CholecT50 Q5 (>58.3 px/s) Pooled Instrument AP (%)")
    ax.set_title("(b) Temporal Filter Families on High-Motion Q5 Stationary vs. Transitions", fontweight="bold", color=C_NAVY, pad=6)
    ax.grid(axis="x", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, bbox_to_anchor=(0.5, 1.00))

    # -----------------------------------------------------------------
    # (c) Calibration Reliability Audit: Brier Score & 15-Bin ECE (Q5)
    # -----------------------------------------------------------------
    ax = axes[1, 0]
    c_models = [("r50_s0", "R50"), ("cnx_s0", "CNX-T"), ("swin_s0", "Swin-T"),
                ("f3_s0", "3-BB\n(1-f)"), ("f3_on", "3-BB\nOnline"), ("f3_off", "3-BB\nOffline")]
    xc = np.arange(len(c_models))
    wc = 0.20
    cal_i = d["calibration_brier_ece"]["instrument"]
    cal_v = d["calibration_brier_ece"]["verb"]
    i_br_q5 = [cal_i[k]["Q5"]["brier"] * 100 for k, _ in c_models]
    i_ece_q5 = [cal_i[k]["Q5"]["ece"] * 100 for k, _ in c_models]
    v_br_q5 = [cal_v[k]["Q5"]["brier"] * 100 for k, _ in c_models]
    v_ece_q5 = [cal_v[k]["Q5"]["ece"] * 100 for k, _ in c_models]

    ax.bar(xc - 1.5 * wc, i_br_q5, wc, color=C_BLUE, label="Instr. Brier (Q5)", edgecolor="white", lw=0.4)
    ax.bar(xc - 0.5 * wc, i_ece_q5, wc, color="#60a5fa", label="Instr. ECE (Q5)", edgecolor="white", lw=0.4)
    ax.bar(xc + 0.5 * wc, v_br_q5, wc, color=C_TEAL, label="Verb Brier (Q5)", edgecolor="white", lw=0.4)
    ax.bar(xc + 1.5 * wc, v_ece_q5, wc, color="#34d399", label="Verb ECE (Q5)", edgecolor="white", lw=0.4)
    for idx_m in (0, 3, 5):
        ax.text(xc[idx_m] - 0.5 * wc, i_ece_q5[idx_m] + 0.10, f"{i_ece_q5[idx_m]:.2f}", ha="center", va="bottom", fontsize=5.5, color=C_BLUE)
        ax.text(xc[idx_m] + 1.5 * wc, v_ece_q5[idx_m] + 0.10, f"{v_ece_q5[idx_m]:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_TEAL)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in c_models], fontsize=6.6)
    ax.set_ylim(0, 6.45)
    ax.set_ylabel("High-Motion Q5 Calibration Error (×100, Lower is Better)")
    ax.set_title("(c) High-Motion Q5 Probabilistic Calibration (Brier & 15-Bin ECE)", fontweight="bold", color=C_NAVY, pad=6)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.94)
    ax.annotate(
        "Verb Q5 ECE cut 6x (3.12 -> 0.51)",
        xy=(5 + 1.5 * wc, v_ece_q5[5] + 0.34), xytext=(2.85, 4.48),
        fontsize=5.65, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec=C_TEAL, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0, connectionstyle="arc3,rad=0.16"),
    )

    # -----------------------------------------------------------------
    # (d) Hyperparameter Sensitivity Sweep over Gain a in [0.05, 1.0]
    # -----------------------------------------------------------------
    ax = axes[1, 1]
    a_vals = [float(k) for k in d["gain_sensitivity"]["on_i"].keys()]
    on_i = [d["gain_sensitivity"]["on_i"][str(a)]["mean"] * 100 for a in a_vals]
    off_i = [d["gain_sensitivity"]["off_i"][str(a)]["mean"] * 100 for a in a_vals]
    on_v = [d["gain_sensitivity"]["on_v"][str(a)]["mean"] * 100 for a in a_vals]
    off_v = [d["gain_sensitivity"]["off_v"][str(a)]["mean"] * 100 for a in a_vals]

    ax.axvspan(0.20, 0.55, color="#ecfdf5", alpha=0.75, zorder=0, label="Stable plateau (a in [0.20, 0.55])")
    ax.plot(a_vals, off_i, "-o", color=C_TEAL, lw=1.9, ms=4.5, label=r"Offline bi-EMA $\mathrm{AP}_I$ (left)")
    ax.plot(a_vals, on_i, "--s", color=C_BLUE, lw=1.7, ms=4.2, label=r"Online EMA $\mathrm{AP}_I$ (left)")
    ax.set_ylim(78, 97.5)
    ax.set_xlabel("Temporal Smoothing Gain $a$ (1.0 = Single Frame)")
    ax.set_ylabel(r"Instrument $\mathrm{AP}_I$ (%)", color=C_NAVY)
    ax.tick_params(axis="y", labelcolor=C_NAVY)
    ax.grid(True, ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(a_vals, off_v, "-^", color=C_VIOLET, lw=1.8, ms=4.5, label=r"Offline bi-EMA $\mathrm{AP}_V$ (right)")
    ax2.plot(a_vals, on_v, ":d", color=C_ORANGE, lw=1.7, ms=4.2, label=r"Online EMA $\mathrm{AP}_V$ (right)")
    ax2.set_ylim(54, 74.5)
    ax2.set_ylabel(r"Action Verb $\mathrm{AP}_V$ (%)", color=C_VIOLET)
    ax2.tick_params(axis="y", labelcolor=C_VIOLET)
    ax2.spines["top"].set_visible(False)
    ax.set_title("(d) Temporal Gain Sensitivity Plateau on 3-Backbone Fusion", fontweight="bold", color=C_NAVY, pad=6)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.92)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
