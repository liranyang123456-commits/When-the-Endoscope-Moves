"""Generate publication-grade multi-panel figure for StereoMIS continuous 5-s
camera & ego-compensated instrument trajectory recovery and SimTraj-Bench
continuous trajectory & 6-class surgical motion-pattern recognition.
Outputs: paper/figs/fig_trajectory.pdf and paper/figs/fig_trajectory.png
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
    sm_sum = json.loads((root / "results/stereomis/trajectory/summary.json").read_text())
    sm_clip = np.load(root / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)
    sim_sum = json.loads((root / "results/simtraj/summary.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(11.4, 7.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.33)

    C_GT = "#111827"
    C_CH = "#059669"   # emerald
    C_1S = "#DC2626"   # crimson
    C_RAW = "#D97706"  # amber
    C_BLUE = "#1D4ED8"
    C_PURP = "#6D28D9"

    # ---- (a) StereoMIS 5-s Continuous Camera Trajectory (best clip) ----
    ax = fig.add_subplot(gs[0, 0])
    gt_c = sm_clip["cam_gt_xy"]
    ch_c = sm_clip["cam_sp20_xy"]
    s1_c = sm_clip["cam_sp1s_xy"]
    ax.plot(gt_c[:, 0], gt_c[:, 1], color=C_GT, lw=2.2, label="GT 6-DoF kinematics", zorder=4)
    ax.plot(ch_c[:, 0], ch_c[:, 1], color=C_CH, lw=1.9, ls="--", label="20-Hz chained homography", zorder=5)
    ax.plot(s1_c[:, 0], s1_c[:, 1], color=C_1S, lw=1.6, ls=":", marker="o", ms=3.5, label="1-s direct homography", zorder=3)
    ax.scatter([gt_c[0, 0]], [gt_c[0, 1]], s=55, c="#2563EB", marker="s", zorder=6, label="Start ($t=0$ s)")
    ax.scatter([gt_c[-1, 0]], [gt_c[-1, 1]], s=65, c=C_GT, marker="*", zorder=6)
    ax.scatter([ch_c[-1, 0]], [ch_c[-1, 1]], s=55, c=C_CH, marker="^", zorder=6)
    ax.invert_yaxis()
    seq_name = str(sm_clip["seq"])
    sf = int(sm_clip["start_frame"])
    ax.set_title(f"(a) StereoMIS 5-s Camera Trajectory ({seq_name}, f{sf})")
    ax.set_xlabel("Camera-projected $x$ displacement (px)")
    ax.set_ylabel("Camera-projected $y$ displacement (px)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="center left", frameon=True, facecolor="white", framealpha=0.92)
    ax.text(
        0.97, 0.05,
        f"Identity ATE: {float(sm_clip['ate_id']):.1f} px\n20-Hz ATE: {float(sm_clip['ate_sp20']):.1f} px",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=C_CH, lw=0.8),
    )

    # ---- (b) StereoMIS Ego-Compensated Surgical Instrument Trajectory ----
    ax = fig.add_subplot(gs[0, 1])
    ig = sm_clip["inst_gt_xy"]
    ic = sm_clip["inst_sp20_xy"]
    ir = sm_clip["inst_raw_xy"]
    # Offset all trajectories to start at (0, 0) for clear visual comparison
    ig0 = ig - ig[0]
    ic0 = ic - ic[0]
    ir0 = ir - ir[0]
    ax.plot(ig0[:, 0], ig0[:, 1], color=C_GT, lw=2.2, label="GT tissue-frame trajectory", zorder=4)
    ax.plot(ic0[:, 0], ic0[:, 1], color=C_CH, lw=1.9, ls="--", label="Ego-compensated (20-Hz warp)", zorder=5)
    ax.plot(ir0[:, 0], ir0[:, 1], color=C_RAW, lw=1.6, ls="-.", alpha=0.9, label="Raw camera-frame (uncomp.)", zorder=3)
    ax.scatter([0], [0], s=55, c="#2563EB", marker="s", zorder=6)
    ax.scatter([ig0[-1, 0]], [ig0[-1, 1]], s=65, c=C_GT, marker="*", zorder=6)
    ax.scatter([ic0[-1, 0]], [ic0[-1, 1]], s=55, c=C_CH, marker="^", zorder=6)
    ax.invert_yaxis()
    ax.set_title("(b) Ego-Compensated Instrument Centroid Trajectory (5 s)")
    ax.set_xlabel("Relative tissue-frame $\\Delta x$ (px)")
    ax.set_ylabel("Relative tissue-frame $\\Delta y$ (px)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax.text(
        0.97, 0.05,
        f"Raw ATE: {float(sm_clip['inst_ate_raw']):.1f} px\nCompensated: {float(sm_clip['inst_ate_sp20']):.1f} px",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec=C_RAW, lw=0.8),
    )

    # ---- (c) StereoMIS 5-s Trajectory ATE & Skill Across Motion Regimes ----
    ax = fig.add_subplot(gs[1, 0])
    groups = [
        "Cam All\n(n=180)",
        "Cam Moving\n(n=82)",
        "Cam Fast\n(n=65)",
        "Inst All\n(n=68)",
        "Inst Moving\n(n=30)",
        "Tip All\n(n=68)",
    ]
    s1_vals = [
        sm_sum["camera_ate_all"]["sparse_1s"]["skill"],
        sm_sum["camera_ate_by_speed"]["moving_ge30px"]["sparse_1s"]["skill"],
        sm_sum["camera_ate_by_speed"]["fast_ge80px"]["sparse_1s"]["skill"],
        sm_sum["instrument_traj_all"]["sparse_1s"]["skill"],
        sm_sum["instrument_traj_by_speed"]["moving_ge30px"]["sparse_1s"]["skill"],
        0.0,
    ]
    sp20_vals = [
        sm_sum["camera_ate_all"]["sparse_20hz"]["skill"],
        sm_sum["camera_ate_by_speed"]["moving_ge30px"]["sparse_20hz"]["skill"],
        sm_sum["camera_ate_by_speed"]["fast_ge80px"]["sparse_20hz"]["skill"],
        sm_sum["instrument_traj_all"]["sparse_20hz"]["skill"],
        sm_sum["instrument_traj_by_speed"]["moving_ge30px"]["sparse_20hz"]["skill"],
        sm_sum["instrument_traj_tip_all"]["sparse_20hz"]["skill"],
    ]
    fb20_vals = [
        sm_sum["camera_ate_all"]["fb_20hz"]["skill"],
        sm_sum["camera_ate_by_speed"]["moving_ge30px"]["fb_20hz"]["skill"],
        sm_sum["camera_ate_by_speed"]["fast_ge80px"]["fb_20hz"]["skill"],
        sm_sum["instrument_traj_all"]["fb_20hz"]["skill"],
        sm_sum["instrument_traj_by_speed"]["moving_ge30px"]["fb_20hz"]["skill"],
        np.nan,
    ]
    x = np.arange(len(groups))
    w = 0.26
    b1 = ax.bar(x[:5] - w, s1_vals[:5], width=w, color=C_1S, alpha=0.85, label="1-s direct sparse")
    b2 = ax.bar(x, sp20_vals, width=w, color=C_CH, alpha=0.92, label="20-Hz chained sparse")
    b3 = ax.bar(x[:5] + w, fb20_vals[:5], width=w, color=C_BLUE, alpha=0.82, label="20-Hz chained Farneback")
    ax.axhline(0.0, color="#374151", lw=0.9)
    for rect, val in zip(b2, sp20_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.025, f"{val:+.2f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065F46")
    for rect, val in zip(b1, s1_vals[:5]):
        va = "top" if val < 0 else "bottom"
        dy = -0.025 if val < 0 else 0.018
        dx = -0.03 if val >= 0 else 0.0
        ax.text(rect.get_x() + rect.get_width() / 2 + dx, val + dy, f"{val:+.2f}",
                ha="center", va=va, fontsize=6.3, color="#991B1B")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(-0.46, 0.85)
    ax.set_ylabel("5-s Trajectory Skill ($1 - \\mathrm{ATE}/\\mathrm{ATE}_0$)")
    ax.set_title("(c) StereoMIS 5-s Camera & Instrument Trajectory Skill")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # ---- (d) SimTraj-Bench: 6-Class Instrument Motion Pattern Recognition ----
    ax = fig.add_subplot(gs[1, 1])
    policies = ["independent", "follows", "anti"]
    pol_labels = ["Independent\nCamera", "Camera Follows\nTool", "Anti-Phase\nCamera"]
    rec_f = sim_sum["motion_recognition_acc"]["follows"]
    rec_i = sim_sum["motion_recognition_acc"]["independent"]
    raw_acc = [0.5 * (rec_f["raw"][p] + rec_i["raw"][p]) * 100 for p in policies]
    ch_acc = [0.5 * (rec_f["chained"][p] + rec_i["chained"][p]) * 100 for p in policies]
    or_acc = [0.5 * (rec_f["oracle"][p] + rec_i["oracle"][p]) * 100 for p in policies]
    x2 = np.arange(len(policies))
    w2 = 0.25
    r1 = ax.bar(x2 - w2, raw_acc, width=w2, color=C_RAW, alpha=0.88, label="Raw camera-frame traj.")
    r2 = ax.bar(x2, ch_acc, width=w2, color=C_CH, alpha=0.92, label="Chained ego-compensated")
    r3 = ax.bar(x2 + w2, or_acc, width=w2, color=C_PURP, alpha=0.80, label="Oracle GT compensation")
    ax.axhline(100.0 / 6.0, color="#6B7280", ls="--", lw=0.9, label="6-class chance (16.7%)")
    for bars, col in [(r1, "#92400E"), (r2, "#065F46"), (r3, "#4C1D95")]:
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.4, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax.set_xticks(x2)
    ax.set_xticklabels(pol_labels)
    ax.set_ylim(0, 126)
    ax.set_ylabel("6-Class Motion Pattern Accuracy (%)")
    ax.set_title("(d) SimTraj-Bench Instrument Motion Recognition (L3)")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.94, ncol=2)

    out_pdf = root / "paper/figs/fig_trajectory.pdf"
    out_png = root / "paper/figs/fig_trajectory.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
