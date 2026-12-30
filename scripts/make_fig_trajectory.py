"""StereoMIS and SimTraj-Bench trajectory figure (Fig. 3), drawn 1:1 at print size.

(a) StereoMIS 5-s camera trajectory; (b) tissue-frame tool centroid trajectory;
(c) 5-s trajectory skill by motion regime; (d) SimTraj-Bench 6-class motion accuracy (L2, L3).
Outputs: paper/figs/fig_trajectory.pdf and paper/figs/fig_trajectory.png
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import figstyle as fs


def main():
    sm_sum = json.loads((fs.ROOT / "results/stereomis/trajectory/summary.json").read_text())
    clip = np.load(fs.ROOT / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)
    sim = json.loads((fs.ROOT / "results/simtraj/summary.json").read_text())

    fs.setup()
    fig = plt.figure(figsize=(fs.COL_W, 2.72))
    L, R, w, h = 0.122, 0.632, 0.362, 0.285
    y_top, y_bot = 0.655, 0.170

    # (a) camera trajectory
    ax = fig.add_axes([L, y_top, w, h])
    gt, ch, s1 = clip["cam_gt_xy"], clip["cam_sp20_xy"], clip["cam_sp1s_xy"]
    ax.plot(gt[:, 0], gt[:, 1], color=fs.INK, lw=1.3)
    ax.plot(ch[:, 0], ch[:, 1], color=fs.OURS, lw=1.3, ls="--")
    ax.plot(s1[:, 0], s1[:, 1], color=fs.BASE, lw=1.1, ls=":", marker="o", ms=2.4)
    ax.scatter([0], [0], s=13, c=fs.INK, marker="s", zorder=6)
    ax.annotate("start", (0, 0), xytext=(48, -78), fontsize=6.5, ha="right", va="bottom")
    ax.set_xlim(-980, 60)
    ax.set_ylim(240, -160)
    ax.set_xticks([-800, -400, 0])
    ax.set_yticks([-100, 0, 100, 200])
    ax.set_xlabel("x (px)", labelpad=0.5)
    ax.set_ylabel("y (px)", labelpad=0)
    ax.set_title("(a) Camera path, 5 s", pad=3)
    ax.text(0.99, 0.03, f"ATE {float(clip['ate_id']):.0f} → {float(clip['ate_sp20']):.0f} px",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    fs.grid(ax, "both")

    # (b) tool centroid in the tissue frame
    ax = fig.add_axes([R, y_top, w, h])
    ig, ic, ir = (clip[k] - clip[k][0] for k in ("inst_gt_xy", "inst_sp20_xy", "inst_raw_xy"))
    ax.plot(ig[:, 0], ig[:, 1], color=fs.INK, lw=1.3)
    ax.plot(ic[:, 0], ic[:, 1], color=fs.OURS, lw=1.3, ls="--")
    ax.plot(ir[:, 0], ir[:, 1], color=fs.ALT, lw=1.2, ls="-.")
    ax.scatter([0], [0], s=13, c=fs.INK, marker="s", zorder=6)
    ax.set_xlim(-220, 1330)
    ax.set_ylim(420, -580)
    ax.set_xticks([0, 500, 1000])
    ax.set_yticks([-400, 0, 400])
    ax.set_xlabel("Δx (px)", labelpad=0.5)
    ax.set_ylabel("Δy (px)", labelpad=-2)
    ax.set_title("(b) Tool centroid, 5 s", pad=3)
    ax.text(0.99, 0.03, f"ATE {float(clip['inst_ate_raw']):.0f} → {float(clip['inst_ate_sp20']):.0f} px",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    fs.grid(ax, "both")

    # (c) skill by regime
    ax = fig.add_axes([L, y_bot, w, h])
    cs, ts = sm_sum["camera_ate_by_speed"], sm_sum["instrument_traj_by_speed"]
    blocks = [sm_sum["camera_ate_all"], cs["moving_ge30px"], cs["fast_ge80px"],
              sm_sum["instrument_traj_all"], ts["moving_ge30px"]]
    s1v = [b["sparse_1s"]["skill"] for b in blocks]
    spv = [b["sparse_20hz"]["skill"] for b in blocks] + [sm_sum["instrument_traj_tip_all"]["sparse_20hz"]["skill"]]
    x, bw = np.arange(6), 0.38
    ax.bar(x[:5] - bw / 2 - 0.01, s1v, bw, color=fs.BASE)
    xs = x + np.r_[np.full(5, bw / 2 + 0.01), 0.0]
    ax.bar(xs, spv, bw, color=fs.OURS)
    for xi, v in zip(xs, spv):
        ax.text(xi, v + 0.03, f"{v:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=6.5)
    ax.axhline(0, color=fs.INK, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["all", "mov.", "fast", "all", "mov.", "tip"])
    ax.tick_params(axis="x", length=0)
    for xc, s in ((1, "camera"), (4, "tool")):
        ax.text(xc, -0.80, s, ha="center", va="center", fontsize=6.5, clip_on=False)
    ax.set_xlim(-0.6, 5.5)
    ax.set_ylim(-0.42, 0.95)
    ax.set_yticks([0, 0.5])
    ax.set_yticklabels(["0", "0.5"])
    ax.set_ylabel("5-s skill (↑)", labelpad=3)
    ax.set_title("(c) StereoMIS skill", pad=3)
    fs.grid(ax)

    # (d) SimTraj-Bench accuracy: mean and range over the 2 x 3 train/test steering policies
    ax = fig.add_axes([R, y_bot, w, h])
    x2, w2 = np.arange(2), 0.27
    for off, key, col in ((-w2, "raw", fs.ALT), (0, "chained", fs.OURS), (w2, "oracle", fs.INK)):
        cells = np.array([[100 * sim["motion_recognition"][lv]["accuracy"][tr][key][te]["mean"]
                           for tr in ("follows", "independent") for te in ("independent", "follows", "anti")]
                          for lv in ("L2", "L3")])
        m = cells.mean(1)
        ax.bar(x2 + off, m, w2 - 0.02, color=col)
        ax.errorbar(x2 + off, m, yerr=[m - cells.min(1), cells.max(1) - m], fmt="none", ecolor=fs.GRAY_D,
                    elinewidth=0.8, capsize=1.5, capthick=0.8)
        for xi, v, top in zip(x2 + off, m, cells.max(1)):
            ax.text(xi, top + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(100 / 6, color="white", lw=1.4)
    ax.axhline(100 / 6, color=fs.SLATE, ls="--", lw=0.7)
    ax.text(1.47, 100 / 6 + 2, "chance", ha="left", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x2)
    ax.set_xticklabels(["L2", "L3"])
    ax.text(0.5, -26, "camera level", ha="center", va="center", fontsize=6.5, clip_on=False)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 1.68)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("6-class acc. (%)", labelpad=1)
    ax.set_title("(d) SimTraj-Bench", pad=3)
    fs.grid(ax)

    fig.legend(handles=[
        Line2D([], [], color=fs.INK, lw=1.6, label="GT / oracle"),
        Line2D([], [], color=fs.OURS, lw=1.6, ls="--", label="MAF-Track (20 Hz)"),
        Line2D([], [], color=fs.BASE, lw=1.6, ls=":", marker="o", ms=2.4, label="1-s direct"),
        Line2D([], [], color=fs.ALT, lw=1.6, ls="-.", label="Raw (camera)"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.012), ncol=4, handlelength=1.8, columnspacing=1.0, handletextpad=0.4)
    fs.save(fig, "fig_trajectory")


if __name__ == "__main__":
    main()
