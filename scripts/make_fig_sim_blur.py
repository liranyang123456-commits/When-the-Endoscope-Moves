"""Simulated exposure blur on CholecT50 frames (Fig. S7), drawn 1:1 at print size.

(a) Every test frame blurred: single-frame instrument AP against blur length, mean and range over five folds.
(b) Bursts (25% of frames blurred, runs of 3-10 frames): pooled instrument AP on the blurred frames for the single
    frame, the causal EMA, and the EMA told which frames are blurred; and the same frames without blur.
Data: results/sim_blur/sim_blur.json (sim_motion_blur.py) and sim_blur_ref.json (diag/sim_blur_ref.py).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs


def main():
    D = fs.ROOT / "results/sim_blur"
    R = json.loads((D / "sim_blur.json").read_text())
    REF = json.loads((D / "sim_blur_ref.json").read_text())
    folds = sorted(R, key=int)
    levels = sorted(R[folds[0]]["dose"], key=int)

    fs.setup()
    fig = plt.figure(figsize=(fs.COL_W, 1.95))

    ax = fig.add_axes([0.105, 0.17, 0.365, 0.715])
    X = np.array([int(v) for v in levels])
    Y = np.array([[R[f]["dose"][v]["i"] for v in levels] for f in folds]) * 100
    ax.fill_between(X, Y.min(0), Y.max(0), color=fs.BASE, alpha=0.16, lw=0)
    ax.plot(X, Y.mean(0), "-o", color=fs.BASE, ms=3.6, lw=1.2, mec="white", mew=0.4, zorder=3)
    for x, y in zip(X, Y.mean(0)):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(3, 6 if x == 0 else 3), textcoords="offset points", fontsize=6.5)
    ax.set_xticks(X)
    ax.set_xlim(-1, 27.5); ax.set_ylim(50, 95)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_xlabel("blur length (px at 448 px)", labelpad=1)
    ax.set_ylabel("single-frame AP (%)", labelpad=1)
    ax.set_title("(a) All frames blurred", loc="left", pad=3)
    fs.grid(ax)

    ax = fig.add_axes([0.690, 0.17, 0.300, 0.715])
    bl = sorted(R[folds[0]]["bursts"], key=int)
    burst = lambda k: np.array([[R[f]["bursts"][b][k]["i_corrupted_frames"] for b in bl] for f in folds]) * 100
    ref = lambda k: np.array([[REF[f]["bursts"][b][k] for b in bl] for f in folds]) * 100
    rows = [("single frame", burst("S0"), "o", fs.BASE), ("EMA", burst("S1"), "D", fs.OURS),
            ("EMA, blur known", burst("S2o"), "s", fs.OURS2),
            ("single, no blur", ref("S0_clean_on_burst_frames"), "o", fs.GRAY_D),
            ("EMA, no blur", ref("S1_clean_on_burst_frames"), "D", fs.GRAY_D)]
    y = np.arange(len(rows))
    for i, (_, v, mk, col) in enumerate(rows):
        for j, b in enumerate(bl):
            m, yy = v[:, j].mean(), i + (-0.19 if j == 0 else 0.19)
            ax.plot([v[:, j].min(), v[:, j].max()], [yy, yy], color=col, lw=0.8, zorder=2)
            ax.plot(m, yy, mk, ms=4.2, mfc=col if j == 0 else "white", mec=col, mew=0.9, zorder=3)
            print(f"  burst {b} px {rows[i][0]:18s} {m:.1f}")
    ax.axhline(2.5, color=fs.GRID, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(4.55, -0.55); ax.set_xlim(50, 95)
    ax.set_xticks([50, 60, 70, 80, 90])
    ax.set_xlabel("AP on burst frames (%)", labelpad=1)
    ax.set_title("(b) Bursts", loc="left", pad=3, x=-0.62)
    h = [plt.Line2D([], [], marker="o", ls="none", ms=4.2, mfc=fs.INK, mec=fs.INK, label=f"{bl[0]} px"),
         plt.Line2D([], [], marker="o", ls="none", ms=4.2, mfc="white", mec=fs.INK, label=f"{bl[1]} px")]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.02, 0.985), ncol=2, handletextpad=0.1, columnspacing=0.6,
              borderaxespad=0.1)
    fs.grid(ax, "x")
    print("  dose", dict(zip(levels, Y.mean(0).round(1).tolist())))
    fs.save(fig, "fig_sim_blur")


if __name__ == "__main__":
    main()
