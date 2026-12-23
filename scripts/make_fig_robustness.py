"""Test-time injected planar camera shift (Fig. S10), drawn 1:1 at print size.

Pooled AP of fine-tuned ResNet-18 pair recognizers when the second frame is shifted by 0-16 px (240-px height)
inside the fixed eroded aperture; mean over five folds (between-fold sd is printed).
R5' = rn18b (pretext error ratio 0.24, clean instrument AP 0.796). Data: results/audit/summary.json.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs

SERIES = [("rn18", "A_imagenet", "control (ImageNet)", fs.GRAY_D, "s"),
          ("rn18", "B_realinj", "R5: ego pretraining", fs.OURS2, "o"),
          ("rn18b", "B_realinj", "R5$'$: stronger pretraining", fs.ALT, "^"),
          ("rn18aug", "C_aug", "R6: motion augmentation", fs.BASE, "D")]
LEVELS = [0.0, 5.6, 11.2, 16.0]


def main():
    s = json.loads((fs.ROOT / "results/audit/summary.json").read_text())
    fs.setup()
    fig = plt.figure(figsize=(fs.COL_W, 1.95))
    for c, (task, name) in enumerate((("verb", "Verb"), ("inst", "Instrument"))):
        ax = fig.add_axes([0.105 + c * 0.505, 0.335, 0.375, 0.555])
        for model, cond, lab, col, mk in SERIES:
            d = s[model]
            rows = [d["per_fold"][str(k)][cond + "_inj"] for k in d["folds"]]
            y = np.array([[r[f"{v:g}"][task] for r in rows] for v in LEVELS]) * 100
            ax.plot(LEVELS, y.mean(1), "-" + mk, color=col, ms=3.6, lw=1.1, mec="white", mew=0.4, label=lab, zorder=3)
            print(f"  {task:4s} {lab:32s} n={len(rows)} {y.mean(1).round(1).tolist()} sd {y.std(1, ddof=1).round(1).tolist()}")
        ax.set_ylim(*((42.5, 46.5) if task == "verb" else (69.5, 73.5))); ax.set_yticks([43, 44, 45, 46] if task == "verb" else [70, 71, 72, 73])
        ax.set_xticks(LEVELS); ax.set_xticklabels([f"{v:g}" for v in LEVELS])
        ax.set_xlabel("injected shift (px)", labelpad=1)
        ax.set_ylabel(f"{name} AP (%)", labelpad=1)
        ax.set_title(f"({'ab'[c]}) {name}", loc="left", pad=3)
        fs.grid(ax)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.52, -0.015), ncol=2, handlelength=1.8, columnspacing=1.4,
               handletextpad=0.4, labelspacing=0.3)
    fs.save(fig, "fig_robustness")


if __name__ == "__main__":
    main()
