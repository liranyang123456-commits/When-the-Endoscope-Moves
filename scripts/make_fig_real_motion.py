"""Camera motion between CholecT50 frames 1 s apart (Fig. S2), drawn 1:1 at print size.

(a), (b) Two example pairs: observed RAFT motion, next frame, motion left after the best global homography.
(c) Distribution of the median displacement over all pairs. (d) Distribution of the coherent share c4.
The six image panels are the arrow overlays rendered by make_fig_real_raft.py on the server
(VID01 frames 213 and 2), stored as paper/figs/_real_motion_{0..5}.png.
Data: results/cholect50_stageA_raft/ego_metrics_raft.csv.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as fs


def main():
    df = pd.read_csv(fs.ROOT / "results/cholect50_stageA_raft/ego_metrics_raft.csv")
    has = (df.valid_frac > 0.05) & np.isfinite(df.flow_med)
    fm = df.flow_med[has].to_numpy()
    c4 = df.d_share2[has & np.isfinite(df.d_share2)].to_numpy()
    print(f"  pairs {len(df)}, with flow {has.sum()}; median {np.median(fm):.2f} px = {100 * np.median(fm) / 480:.1f}% of height; "
          f"c4 median {np.median(c4):.3f}, >=0.5: {100 * (c4 >= 0.5).mean():.1f}%")

    fs.setup()
    fig = plt.figure(figsize=(fs.TEXT_W, 3.55))
    gx, gy = 0.006, 0.012
    heads = ["observed motion (RAFT)", "next frame, 1 s later", "left after best global warp"]
    notes = {0: "median 5 px", 2: "median 2 px", 3: "median 88 px, arrows ×0.4", 5: "median 4 px, arrows ×0.4"}
    for i in range(6):
        r, c = divmod(i, 3)
        ax = fig.add_axes([0.030 + c * (0.3165 + gx), 0.690 - r * (0.255 + gy) - 0.02, 0.3165, 0.255])
        ax.imshow(plt.imread(fs.FIGS / f"_real_motion_{i}.png")[52:304], aspect="auto", interpolation="lanczos")
        ax.axis("off")
        if r == 0:
            ax.set_title(heads[c], fontsize=7.0, fontweight="normal", pad=3)
        if i in notes:
            ax.text(0.015, 0.035, notes[i], transform=ax.transAxes, fontsize=6.5, color="white", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", fc=fs.INK, ec="none", alpha=0.75))
        if c == 0:
            ax.text(-0.025, 1.0, f"({'ab'[r]})", transform=ax.transAxes, ha="right", va="top", fontsize=7.3, fontweight="bold")

    ax = fig.add_axes([0.070, 0.100, 0.520, 0.240])
    ax.hist(np.clip(fm, 1, 400), bins=np.logspace(0, np.log10(400), 60), color=fs.OURS2, edgecolor="white", linewidth=0.3)
    ax.axvline(np.median(fm), color=fs.INK, lw=0.9)
    ax.set_xscale("log"); ax.set_xlim(1, 400); ax.set_ylim(0, None)
    ax.set_xticks([1, 3, 10, 30, 100, 300]); ax.set_xticklabels(["1", "3", "10", "30", "100", "300"]); ax.minorticks_off()
    ax.text(1.2, ax.get_ylim()[1] * 0.96, f"median {np.median(fm):.1f} px\n({100 * np.median(fm) / 480:.1f}% of height)", va="top", fontsize=6.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel("median displacement per 1-s pair (px at 480-px height)", labelpad=1)
    ax.set_ylabel("frame pairs", labelpad=1)
    ax.set_title(f"(c) Apparent motion, {has.sum():,} of {len(df):,} pairs", loc="left", pad=3)
    fs.grid(ax)

    ax = fig.add_axes([0.680, 0.100, 0.315, 0.240])
    ax.hist(c4, bins=np.linspace(0, 1, 41), color=fs.GRAY, edgecolor="white", linewidth=0.3)
    ax.axvline(np.median(c4), color=fs.INK, lw=0.9)
    ax.axvline(0.5, color=fs.INK, lw=0.9, ls=(0, (4, 3)))
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    top = ax.get_ylim()[1]
    ax.text(0.03, top * 0.96, f"median\n{np.median(c4):.2f}", va="top", fontsize=6.5)
    ax.text(0.99, top * 0.96, f"{100 * (c4 >= 0.5).mean():.1f}% of pairs\nabove 0.5", va="top", ha="right", fontsize=6.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel("coherent share $c_4$", labelpad=1)
    ax.set_title("(d) Coherence", loc="left", pad=3)
    fs.grid(ax)
    fs.save(fig, "fig_real_motion")


if __name__ == "__main__":
    main()
