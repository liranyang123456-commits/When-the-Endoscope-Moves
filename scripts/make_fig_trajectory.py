"""StereoMIS and SimTraj-Bench trajectory figure (Fig. 3), drawn at print size.

Printed width is one IEEE column (3.5 in), so the font sizes below are printed sizes.
(a) StereoMIS 5-s camera trajectory; (b) tissue-frame tool centroid trajectory;
(c) 5-s trajectory skill by motion regime; (d) SimTraj-Bench L3 6-class motion accuracy.
Outputs: paper/figs/fig_trajectory.pdf and paper/figs/fig_trajectory.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    sm_sum = json.loads((root / "results/stereomis/trajectory/summary.json").read_text())
    sm_clip = np.load(root / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)
    sim_sum = json.loads((root / "results/simtraj/summary.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 5.6,
        "axes.titlesize": 6.0, "axes.titleweight": "bold", "axes.labelsize": 5.6,
        "xtick.labelsize": 5.2, "ytick.labelsize": 5.2, "legend.fontsize": 5.0,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(3.5, 3.05))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.42, hspace=0.62,
                           left=0.11, right=0.995, top=0.95, bottom=0.10)

    C_GT, C_CH, C_1S, C_RAW, C_BLUE, C_PURP = "#111827", "#059669", "#DC2626", "#D97706", "#1D4ED8", "#6D28D9"

    # (a) camera trajectory
    ax = fig.add_subplot(gs[0, 0])
    gt_c, ch_c, s1_c = sm_clip["cam_gt_xy"], sm_clip["cam_sp20_xy"], sm_clip["cam_sp1s_xy"]
    ax.plot(gt_c[:, 0], gt_c[:, 1], color=C_GT, lw=1.1, label="Kinematics (GT)")
    ax.plot(ch_c[:, 0], ch_c[:, 1], color=C_CH, lw=1.0, ls="--", label="MAF-Track (20 Hz)")
    ax.plot(s1_c[:, 0], s1_c[:, 1], color=C_1S, lw=0.8, ls=":", marker="o", ms=1.6, label="1-s direct")
    ax.scatter([gt_c[0, 0]], [gt_c[0, 1]], s=10, c="#2563EB", marker="s", zorder=6)
    ax.invert_yaxis()
    ax.set_title("(a) Camera path, 5 s", pad=2)
    ax.set_xlabel("x (px)", labelpad=1)
    ax.set_ylabel("y (px)", labelpad=1)
    ax.grid(True, ls=":", lw=0.4, alpha=0.5)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.1)
    ax.set_ylim(215, -230)
    ax.text(0.98, 0.04, f"ATE {float(sm_clip['ate_id']):.0f} → {float(sm_clip['ate_sp20']):.0f} px",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.0, color=C_CH)

    # (b) tool centroid in tissue frame
    ax = fig.add_subplot(gs[0, 1])
    ig, ic, ir = sm_clip["inst_gt_xy"], sm_clip["inst_sp20_xy"], sm_clip["inst_raw_xy"]
    ig0, ic0, ir0 = ig - ig[0], ic - ic[0], ir - ir[0]
    ax.plot(ig0[:, 0], ig0[:, 1], color=C_GT, lw=1.1, label="Tissue frame (GT)")
    ax.plot(ic0[:, 0], ic0[:, 1], color=C_CH, lw=1.0, ls="--", label="MAF-Track")
    ax.plot(ir0[:, 0], ir0[:, 1], color=C_RAW, lw=0.8, ls="-.", label="Camera frame")
    ax.invert_yaxis()
    ax.set_title("(b) Tool centroid, 5 s", pad=2)
    ax.set_xlabel("Δx (px)", labelpad=1)
    ax.set_ylabel("Δy (px)", labelpad=1)
    ax.grid(True, ls=":", lw=0.4, alpha=0.5)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.1, bbox_to_anchor=(0.0, 1.0))
    ax.set_xlim(-250, 1350)
    ax.set_ylim(330, -800)
    ax.text(0.98, 0.04, f"ATE {float(sm_clip['inst_ate_raw']):.0f} → {float(sm_clip['inst_ate_sp20']):.0f} px",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.0, color=C_CH)

    # (c) skill by regime
    ax = fig.add_subplot(gs[1, 0])
    groups = ["Cam\nall", "Cam\nmov.", "Cam\nfast", "Tool\nall", "Tool\nmov.", "Tip\nall"]
    s1 = [sm_sum["camera_ate_all"]["sparse_1s"]["skill"],
          sm_sum["camera_ate_by_speed"]["moving_ge30px"]["sparse_1s"]["skill"],
          sm_sum["camera_ate_by_speed"]["fast_ge80px"]["sparse_1s"]["skill"],
          sm_sum["instrument_traj_all"]["sparse_1s"]["skill"],
          sm_sum["instrument_traj_by_speed"]["moving_ge30px"]["sparse_1s"]["skill"]]
    sp = [sm_sum["camera_ate_all"]["sparse_20hz"]["skill"],
          sm_sum["camera_ate_by_speed"]["moving_ge30px"]["sparse_20hz"]["skill"],
          sm_sum["camera_ate_by_speed"]["fast_ge80px"]["sparse_20hz"]["skill"],
          sm_sum["instrument_traj_all"]["sparse_20hz"]["skill"],
          sm_sum["instrument_traj_by_speed"]["moving_ge30px"]["sparse_20hz"]["skill"],
          sm_sum["instrument_traj_tip_all"]["sparse_20hz"]["skill"]]
    x = np.arange(len(groups))
    w = 0.38
    ax.bar(x[:5] - w / 2, s1, width=w, color=C_1S, alpha=0.85, label="1-s direct")
    b2 = ax.bar(x + (np.r_[np.full(5, w / 2), 0.0]), sp, width=w, color=C_CH, label="MAF-Track")
    ax.axhline(0, color="#374151", lw=0.5)
    for rect, v in zip(b2, sp):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                fontsize=4.6, color="#065F46", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=4.9)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_ylim(-0.42, 1.12)
    ax.set_ylabel("5-s skill (↑)", labelpad=1)
    ax.set_title("(c) StereoMIS 5-s skill", pad=2)
    ax.grid(True, axis="y", ls=":", lw=0.4, alpha=0.5)
    ax.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.0, columnspacing=0.6, borderaxespad=0.05)

    # (d) SimTraj-Bench accuracy
    ax = fig.add_subplot(gs[1, 1])
    pols = ["independent", "follows", "anti"]
    rf, ri = sim_sum["motion_recognition_acc"]["follows"], sim_sum["motion_recognition_acc"]["independent"]
    raw = [50 * (rf["raw"][p] + ri["raw"][p]) for p in pols]
    ch = [50 * (rf["chained"][p] + ri["chained"][p]) for p in pols]
    orc = [50 * (rf["oracle"][p] + ri["oracle"][p]) for p in pols]
    x2 = np.arange(3)
    w2 = 0.27
    for off, vals, col, lab in [(-w2, raw, C_RAW, "Raw"), (0, ch, C_CH, "MAF-Track"), (w2, orc, C_PURP, "Oracle")]:
        bars = ax.bar(x2 + off, vals, width=w2, color=col, label=lab)
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.5, f"{r.get_height():.0f}",
                    ha="center", va="bottom", fontsize=4.6)
    ax.axhline(100 / 6, color="#6B7280", ls="--", lw=0.5)
    
    ax.set_xticks(x2)
    ax.set_xticklabels(["Indep.", "Follows", "Anti"], fontsize=5.0)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("6-class acc. (%)", labelpad=1)
    ax.set_title("(d) SimTraj-Bench L3", pad=2)
    ax.grid(True, axis="y", ls=":", lw=0.4, alpha=0.5)
    ax.plot([], [], color="#6B7280", ls="--", lw=0.5, label="Chance")
    ax.legend(loc="upper center", frameon=False, ncol=4, handlelength=1.0, columnspacing=0.5, borderaxespad=0.05, fontsize=4.8)

    out_pdf = root / "paper/figs/fig_trajectory.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
