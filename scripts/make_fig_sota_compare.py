"""Fair SOTA comparison figure (fig_sota_gap) for IEEE TCSVT, drawn at print size.

Compares the best published result on the official 5-fold CV split with the best
MAF variant, separately for CholecT50/CholecT45 and online/offline inference.
Online panels use frame-causal methods only.
The figure is drawn at its printed width (one IEEE column, 3.5 in), so font sizes
below are the printed sizes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figs" / "fig_sota_gap"
METRICS = ["i", "v", "t", "iv", "it", "ivt"]
LABELS = ["I", "V", "T", "IV", "IT", "IVT"]

REV = json.loads((ROOT / "results/fusion_and_hazard/reviewer_ablation.json").read_text(encoding="utf-8"))
TRS = json.loads((ROOT / "results/fusion_and_hazard/temporal_relational_sota.json").read_text(encoding="utf-8"))

# Best published official 5-fold CV value per metric with a short source tag
# (Tables XI and XII). DT-RDV / SDSwin = DiffTriplet variants, TRCoR = TRCoRSurg,
# TERL-E = TERL ensemble, CCM-E+ = CurConMix ensemble+. Single hold-out split results
# (e.g., the RDV-split MoeCo on CholecT50) are excluded.
PRIOR = {
    ("CholecT50", "Online"): [
        (92.6, "DT-RDV"), (66.2, "DT-RDV"), (45.0, "DT-RDV"),
        (42.5, "DT-RDV"), (42.4, "DT-RDV"), (35.1, "DT-RDV"),
    ],
    ("CholecT50", "Offline"): [
        (95.3, "SDSwin"), (70.9, "SDSwin"), (53.1, "SDSwin"),
        (46.4, "SDSwin"), (48.2, "SDSwin"), (40.3, "SDSwin"),
    ],
    ("CholecT45", "Online"): [
        (91.2, "TDN"), (65.3, "TDN"), (43.7, "TDN"),
        (38.3, "RiT"), (36.9, "RiT"), (33.8, "TDN"),
    ],
    ("CholecT45", "Offline"): [
        (95.7, "TRCoR"), (74.0, "TERL-E"), (52.9, "TERL-E"),
        (49.2, "CCM-E+"), (49.6, "CCM-E+"), (43.4, "CCM-E+"),
    ],
}


def _v(d, m):
    return d[m]["mean"] * 100.0


def _ours_candidates(ds_key, mode):
    t_rev = "subsets_cholect50" if ds_key == "CholecT50" else "subsets_cholect45"
    t_trs = "cholect50_6metrics" if ds_key == "CholecT50" else "cholect45_6metrics"
    if mode == "Online":
        return [
            (REV[t_rev]["hetero_M3_1each__online"], "M3"),
            (REV[t_rev]["pair_cnx_swin__online"], "M2"),
            (TRS[t_trs]["blend_online"], "M5+R"),
        ]
    return [
        (REV[t_rev]["hetero_M3_1each__offline"], "M3"),
        (REV[t_rev]["pair_cnx_swin__offline"], "M2"),
        (REV["multiscale_bi_ema_hcal"][ds_key.lower()], "M5s"),
    ]


INK, GRAY, TEAL, TERRA, TIE = "#1F2A36", "#C9CED3", "#2F6F7E", "#B5654A", "#64748B"


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.0,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.55), sharey=True)
    summary = []
    for ax, ((ds, mode), priors) in zip(axes.ravel(), PRIOR.items()):
        cands = _ours_candidates(ds, mode)
        pv = np.array([p[0] for p in priors])
        ov, tags = [], []
        for m in METRICS:
            best_val, best_tag = max((_v(d, m), tg) for d, tg in cands)
            ov.append(best_val)
            tags.append(best_tag)
        ov = np.array(ov)
        x = np.arange(len(METRICS))
        w = 0.40
        ax.bar(x - w / 2, pv, w, color=GRAY, edgecolor="#8A939C", lw=0.35)
        cols, dl = [], []
        for i in range(len(METRICS)):
            d = round(round(ov[i], 1) - pv[i], 1)
            if d > 0:
                cols.append(TEAL); dl.append(f"{d:+.1f}")
            elif d == 0.0:
                cols.append(TIE); dl.append("0.0")
            else:
                cols.append(TERRA); dl.append(f"{d:+.1f}")
            summary.append((ds, mode, LABELS[i], round(ov[i], 1), pv[i], d, tags[i], priors[i][1]))
        ax.bar(x + w / 2, ov, w, color=cols, edgecolor="#33414D", lw=0.35)
        for i in range(len(METRICS)):
            top = max(ov[i], pv[i])
            ax.text(x[i], top + 1.5, dl[i], ha="center", va="bottom", fontsize=5.2,
                    color=cols[i], fontweight="bold")
            ax.text(x[i] - w / 2, 2.0, priors[i][1], ha="center", va="bottom", fontsize=4.3,
                    color="#2B3440", rotation=90)
            ax.text(x[i] + w / 2, 2.0, tags[i], ha="center", va="bottom", fontsize=4.3,
                    color="white", fontweight="bold", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=5.6, color=INK)
        ax.tick_params(axis="x", length=0, pad=1.5)
        ax.tick_params(axis="y", labelsize=5.4, pad=1.0)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(f"{ds}, {mode.lower()}", fontsize=6.2, color=INK, fontweight="bold", pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E6E9EC", lw=0.4)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Video-wise AP (%)", fontsize=5.8, color=INK, labelpad=1.5)
    handles = [
        Patch(facecolor=GRAY, edgecolor="#8A939C", lw=0.35, label="Best published"),
        Patch(facecolor=TEAL, edgecolor="#33414D", lw=0.35, label="MAF leads"),
        Patch(facecolor=TIE, edgecolor="#33414D", lw=0.35, label="Tie"),
        Patch(facecolor=TERRA, edgecolor="#33414D", lw=0.35, label="MAF trails"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=4,
               frameon=False, fontsize=5.6, handlelength=1.2, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1), pad=0.25, w_pad=0.5, h_pad=0.4)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print("Wrote", OUT.with_suffix(".pdf"))
    for row in summary:
        print("  %-9s %-7s %-3s ours=%5.1f prior=%5.1f delta=%+5.1f (%s vs %s)" % row)


if __name__ == "__main__":
    main()
