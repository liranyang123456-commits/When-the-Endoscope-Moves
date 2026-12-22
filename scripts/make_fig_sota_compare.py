"""Fair SOTA comparison figure (fig_sota_gap) for IEEE TCSVT.

Compares the best published method on the identical official 5-fold CV split against
our best MAF family variant, separately for CholecT50/CholecT45 and Online/Offline.
Bars for our variants are hatched/annotated by backbone count (M=2 Lite, M=3, M=5 Full).
Signed margins are shown above each pair; terracotta indicates metrics where MAF trails.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figs" / "fig_sota_gap"
METRICS = ["i", "v", "t", "iv", "it", "ivt"]
LABELS = ["I", "V", "T", "IV", "IT", "IVT"]

# Load verified JSON outputs directly so plots cannot drift from result files.
REV = json.loads((ROOT / "results/fusion_and_hazard/reviewer_ablation.json").read_text(encoding="utf-8"))
TRS = json.loads((ROOT / "results/fusion_and_hazard/temporal_relational_sota.json").read_text(encoding="utf-8"))

def _v(d, m):
    return d[m]["mean"] * 100.0

# Published official 5-fold CV best values (from Tables tab:sota and tab:sota_t45).
# Single hold-out split results (e.g., RDV-split MoeCo on T50) are excluded.
PRIOR = {
    ("CholecT50", "Online"): [
        (92.6, "DiffTriplet-RDV"), (66.2, "DiffTriplet-RDV"), (45.0, "DiffTriplet-RDV"),
        (42.5, "DiffTriplet-RDV"), (42.4, "DiffTriplet-RDV"), (35.1, "DiffTriplet-RDV"),
    ],
    ("CholecT50", "Offline"): [
        (95.3, "DiffTriplet-SDSwin"), (70.9, "DiffTriplet-SDSwin"), (53.1, "DiffTriplet-SDSwin"),
        (46.4, "DiffTriplet-SDSwin"), (48.2, "DiffTriplet-SDSwin"), (40.3, "DiffTriplet-SDSwin"),
    ],
    ("CholecT45", "Online"): [
        (91.2, "TDN"), (65.3, "TDN"), (43.7, "TDN"),
        (38.3, "RiT"), (36.9, "RiT"), (33.8, "TDN"),
    ],
    ("CholecT45", "Offline"): [
        (95.7, "TRCoRSurg"), (74.0, "TERL-Ens"), (52.9, "TERL-Ens"),
        (49.2, "CurConMix-Ens+"), (49.6, "CurConMix-Ens+"), (43.4, "CurConMix-Ens+"),
    ],
}

def _ours_candidates(ds_key, mode):
    t_rev = "subsets_cholect50" if ds_key == "CholecT50" else "subsets_cholect45"
    t_trs = "cholect50_6metrics" if ds_key == "CholecT50" else "cholect45_6metrics"
    if mode == "Online":
        return [
            (REV[t_rev]["hetero_M3_1each__online"], "M3"),
            (REV[t_rev]["pair_cnx_swin__online"], "M2"),
            (TRS[t_trs]["blend_online"], "M5+R"),
        ]
    else:
        cands = [
            (REV[t_rev]["hetero_M3_1each__offline"], "M3"),
            (REV[t_rev]["pair_cnx_swin__offline"], "M2"),
            (REV["multiscale_bi_ema_hcal"][ds_key.lower()], "M5s"),
        ]
        return cands

INK, GRAY, TEAL, TERRA, MUTED = "#1F2A36", "#C4C9CE", "#3F6E7A", "#B5654A", "#56606B"

def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.0,
        "axes.linewidth": 0.65, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.55), sharey=True)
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
        w = 0.37
        TIE = "#64748B"
        ax.bar(x - w / 2, pv, w, color=GRAY, edgecolor="#7F8892", lw=0.5, label="Best published (official 5-fold CV)")
        bar_colors, bar_edges, dlt_colors, dlt_labels = [], [], [], []
        for i in range(len(METRICS)):
            dlt_r = round(round(ov[i], 1) - pv[i], 1)
            if dlt_r > 0:
                bar_colors.append(TEAL); bar_edges.append("#2A4B54"); dlt_colors.append(TEAL); dlt_labels.append(f"{dlt_r:+.1f}")
            elif dlt_r == 0.0:
                bar_colors.append(TIE); bar_edges.append("#475569"); dlt_colors.append(TIE); dlt_labels.append("0.0 (tie)")
            else:
                bar_colors.append(TERRA); bar_edges.append("#844632"); dlt_colors.append(TERRA); dlt_labels.append(f"{dlt_r:+.1f}")
        ax.bar(x + w / 2, ov, w, color=bar_colors, edgecolor=bar_edges, lw=0.5,
               label="Best MAF family (teal: lead; slate: tie; terracotta: trail)")
        for i in range(len(METRICS)):
            top = max(ov[i], pv[i])
            ax.text(x[i], top + 2.2, dlt_labels[i], ha="center", va="bottom",
                    fontsize=5.8, color=dlt_colors[i], fontweight="bold")
            ax.text(x[i] + w / 2, max(ov[i] - 4.5, 4.0), tags[i], ha="center", va="top",
                    fontsize=4.6, color="white", fontweight="bold", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"AP$_{{{lb}}}$" for lb in LABELS], fontsize=6.6, color=INK)
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(f"{ds} — {mode} (official 5-fold CV)", fontsize=7.2, color=INK, fontweight="bold", pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E8EBEE", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_ylabel("Video-wise AP (%)", fontsize=6.5, color=INK)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=GRAY, edgecolor="#7F8892", lw=0.5, label="Best published (same split)"),
        Patch(facecolor=TEAL, edgecolor="#2A4B54", lw=0.5, label="MAF family leads"),
        Patch(facecolor="#64748B", edgecolor="#475569", lw=0.5, label="Tie (0.0 pp)"),
        Patch(facecolor=TERRA, edgecolor="#844632", lw=0.5, label="MAF family trails"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.042), ncol=4, frameon=False, fontsize=6.4)
    fig.text(
        0.5, 0.012,
        "Bar tags: M2 = MAF-Lite (2-BB, 45.0 FPS), M3 = MAF (3-BB, 33.3 FPS), M5+R = MAF-Full+RTAD (5-ckpt, ~21.8 FPS), M5s = MAF-Full MS (5-ckpt, 21.9 FPS).",
        ha="center", fontsize=5.8, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    print("Wrote", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
