"""Margins of MAF over the best prior method (fig_sota_gap), drawn at print size.

Each row is one metric on the official 5-fold CV split: bar = best MAF variant minus
best prior value (pp); right column = best prior value and its method.
Online panels compare with online methods only (frame-wise, causal, or past-memory);
offline panels compare with the best prior value of either mode.
Values match Tables X and XI. Unpublished preprints are discussed in the text only.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import figstyle as fs

METRICS = ["i", "v", "t", "iv", "it", "ivt"]
LABELS = ["I", "V", "T", "IV", "IT", "IVT"]
REV = json.loads((fs.ROOT / "results/fusion_and_hazard/reviewer_ablation.json").read_text(encoding="utf-8"))
TRS = json.loads((fs.ROOT / "results/fusion_and_hazard/temporal_relational_sota.json").read_text(encoding="utf-8"))

# SDSwin = DiffTriplet-SDSwin (causal main model), TRCoR = TRCoRSurg (past-frame memory),
# CCM = CurConMix ensemble (frame-wise), CCM+ = CurConMix+ ensemble (offline), TERL = TERL ensemble.
PRIOR = {
    ("CholecT50", "online"): [
        (95.3, "SDSwin"), (70.9, "SDSwin"), (53.1, "SDSwin"),
        (46.4, "SDSwin"), (48.2, "SDSwin"), (40.3, "SDSwin"),
    ],
    ("CholecT50", "offline"): [
        (95.3, "SDSwin"), (70.9, "SDSwin"), (53.1, "SDSwin"),
        (46.4, "SDSwin"), (48.2, "SDSwin"), (40.3, "SDSwin"),
    ],
    ("CholecT45", "online"): [
        (95.7, "TRCoR"), (73.6, "TRCoR"), (51.7, "SDSwin"),
        (46.3, "CCM"), (47.4, "SDSwin"), (40.9, "TRCoR"),
    ],
    ("CholecT45", "offline"): [
        (95.7, "TRCoR"), (74.0, "TERL"), (52.9, "TERL"),
        (49.2, "CCM+"), (49.6, "CCM+"), (43.4, "CCM+"),
    ],
}


def _ours(ds, mode):
    rev = REV["subsets_cholect50" if ds == "CholecT50" else "subsets_cholect45"]
    trs = TRS["cholect50_6metrics" if ds == "CholecT50" else "cholect45_6metrics"]
    if mode == "online":
        cands = [rev["hetero_M3_1each__online"], rev["pair_cnx_swin__online"], trs["blend_online"]]
    else:
        cands = [rev["hetero_M3_1each__offline"], rev["pair_cnx_swin__offline"],
                 REV["multiscale_bi_ema_hcal"][ds.lower()]]
    return [round(max(c[m]["mean"] * 100.0 for c in cands), 1) for m in METRICS]


def main():
    fs.setup()
    fig = plt.figure(figsize=(fs.COL_W, 2.30))
    x0, pw = 0.062, 0.245
    for k, ((ds, mode), prior) in enumerate(PRIOR.items()):
        r, c = divmod(k, 2)
        ax = fig.add_axes([x0 + c * 0.505, 0.590 - r * 0.445, pw, 0.345])
        ours = _ours(ds, mode)
        y = np.arange(6)
        d = np.array([round(o - p[0], 1) for o, p in zip(ours, prior)])
        ax.barh(y, d, height=0.62, color=[fs.OURS if v > 0 else fs.TRAIL for v in d])
        ax.axvline(0, color=fs.INK, lw=0.6)
        for i in range(6):
            ax.text(d[i] + (0.10 if d[i] > 0 else -0.10), i, "0.0" if d[i] == 0 else f"{d[i]:+.1f}".replace("-", "−"),
                    va="center", ha="left" if d[i] > 0 else "right", fontsize=6.5)
            ax.text(1.05, i, f"{prior[i][0]:.1f} {prior[i][1]}", va="center", ha="left",
                    fontsize=6.5, transform=ax.get_yaxis_transform())
            print(f"  {ds} {mode:7s} {LABELS[i]:3s} ours={ours[i]:.1f} prior={prior[i][0]:.1f} {d[i]:+.1f} ({prior[i][1]})")
        ax.set_xlim(-3.3, 2.5)
        ax.set_ylim(5.55, -0.55)
        ax.set_yticks(y)
        ax.set_yticklabels(LABELS)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([-2, 0, 2])
        ax.set_xticklabels(["−2", "0", "+2"] if r == 1 else [])
        ax.spines["left"].set_visible(False)
        fs.grid(ax, "x")
        ax.set_title(f"{ds}, {mode}", loc="left", pad=2.5, x=-0.24)
        ax.text(1.05, -0.95, "Best prior", va="center", fontsize=6.5, color=fs.SLATE,
                transform=ax.get_yaxis_transform())
    fig.text(0.012, 0.012, "MAF minus best prior (pp)", ha="left", va="bottom", fontsize=6.5)
    fig.legend(handles=[Patch(facecolor=fs.OURS, label="MAF leads"), Patch(facecolor=fs.TRAIL, label="MAF trails")],
               loc="lower right", bbox_to_anchor=(1.0, -0.015), ncol=2, handlelength=1.0,
               columnspacing=0.9, handletextpad=0.4)
    fs.save(fig, "fig_sota_gap")


if __name__ == "__main__":
    main()
