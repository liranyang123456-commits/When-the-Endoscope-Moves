"""Clean, Unified Single-Tint Academic Neural & Fusion Architecture Figure (Figure 2).

Polished details:
  - Single light academic tint (#F1F6FB / #E1ECF7) + deep navy (#1D3E63) + white cards.
  - Standard CVPR / PlotNeuralNet 3D cuboids for all neural networks.
  - Smooth Bezier S-curve arrows throughout with zero text or box collisions.
  - Border-cropped real surgical frames + vector-annotated RAFT optical flow.
  - All text center-aligned and cleanly padded inside sub-boxes.

Outputs: paper/figs/fig_architecture.pdf and paper/figs/fig_architecture.png
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fig_3d_primitives import (  # noqa: E402
    PAL, crop_surgical_frame, render_flow_field,
    rbox, banner, curved_arrow, scurve_arrow, draw_cuboid, draw_cnn_row,
    place_real_img, place_tilted_frame, draw_op_circle,
)

ROOT = HERE.parent
OUT_PDF = ROOT / "paper/figs/fig_architecture.pdf"
OUT_PNG = ROOT / "paper/figs/fig_architecture.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_assets():
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    qc = np.load(ROOT / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)
    sm_clip = np.load(ROOT / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)

    f_prev = crop_surgical_frame(ag["imgs_prev"][2], 0.14, 0.06)
    f_curr = crop_surgical_frame(ag["imgs_curr"][2], 0.14, 0.06)
    f_alt = crop_surgical_frame(ag["imgs_curr"][1], 0.14, 0.06)
    f_flow = render_flow_field(ag["flow_rgbs"][1], ag["flow_uvs"][1], 0.14, 0.06)

    sm_mask_ov = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_mask_overlay.jpg").convert("RGB"))
    sm_full = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_f9000.jpg").convert("RGB"))
    h_half = sm_full.shape[0] // 2
    sm_left = sm_full[:h_half, :]
    sm_right = sm_full[h_half:, :]

    sim_f_p = ROOT / "paper/figs/_sim_frame_thumb.png"
    sim_m_p = ROOT / "paper/figs/_sim_mask_thumb.png"
    sim_f = crop_surgical_frame(np.asarray(Image.open(sim_f_p).convert("RGB")), 0.13, 0.10) if sim_f_p.exists() else f_curr
    sim_m = crop_surgical_frame(np.asarray(Image.open(sim_m_p).convert("RGB")), 0.13, 0.10) if sim_m_p.exists() else f_flow

    return {
        "f_prev": f_prev, "f_curr": f_curr, "f_alt": f_alt, "f_flow": f_flow,
        "sm_left": sm_left, "sm_right": sm_right, "sm_mask": sm_mask_ov,
        "sim_f": sim_f, "sim_m": sim_m,
        "qc": qc, "sm_clip": sm_clip,
    }


def add_filter_signal_inset(fig, rect, qc):
    t = np.arange(len(qc["frames"]))
    r50 = qc["r50_i"].astype(float)
    fon = qc["f3_on_i"].astype(float)
    foff = qc["f3_off_i"].astype(float)
    gt = qc["gt_i"].astype(float)
    ax_s = fig.add_axes(rect)
    ax_s.set_facecolor("#F8FAFC")
    ax_s.fill_between(t, 0, gt, color="#E2E8F0", alpha=0.75)
    ax_s.plot(t, r50, color="#94A3B8", lw=0.9, ls=":", label="1-f")
    ax_s.plot(t, fon, color=PAL["accent"], lw=1.25, ls="--", label="EMA")
    ax_s.plot(t, foff, color=PAL["header"], lw=1.45, label="bi-EMA")
    ax_s.set_xlim(0, len(t) - 1); ax_s.set_ylim(-0.20, 1.08)
    ax_s.set_xticks([]); ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor(PAL["card_bd"])
        sp.set_linewidth(0.75)
    ax_s.legend(loc="lower left", ncol=3, fontsize=4.55, frameon=True, facecolor="white", framealpha=0.92,
                edgecolor="none", handlelength=1.1, columnspacing=0.45, borderpad=0.16)
    ax_s.set_title("Real VID02 Score Filtering (Fwd / Bwd)", fontsize=5.3, fontweight="bold", color=PAL["header"], pad=2)


def add_b1_traj_inset(fig, rect, sm_clip):
    gt = sm_clip["cam_gt_xy"]
    ch = sm_clip["cam_sp20_xy"]
    s1 = sm_clip["cam_sp1s_xy"]
    ax_t = fig.add_axes(rect)
    ax_t.set_facecolor("#F8FAFC")
    ax_t.plot(s1[:, 0], s1[:, 1], color="#94A3B8", lw=1.0, ls=":", marker="o", ms=2.0, label="1-s")
    ax_t.plot(gt[:, 0], gt[:, 1], color="#0F172A", lw=1.35, label="GT")
    ax_t.plot(ch[:, 0], ch[:, 1], color=PAL["accent"], lw=1.35, ls="--", label="20-Hz")
    ax_t.invert_yaxis()
    ax_t.set_xticks([]); ax_t.set_yticks([])
    for sp in ax_t.spines.values():
        sp.set_edgecolor(PAL["card_bd"])
        sp.set_linewidth(0.75)
    ax_t.legend(loc="lower left", fontsize=4.7, frameon=True, facecolor="white",
                edgecolor="none", handlelength=1.1, borderpad=0.18, labelspacing=0.12)
    ax_t.set_title("5-s StereoMIS Path", fontsize=5.2, fontweight="bold", color=PAL["header"], pad=1.5)


def build():
    A = load_assets()
    fw, fh = 13.4, 6.40
    asp = fw / fh
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL (a): Proposed Multi-Backbone Temporal Score Fusion Network
    # =========================================================================
    top_y, top_h = 0.412, 0.576
    rbox(ax, 0.008, top_y, 0.984, top_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.15, r=0.010, zorder=1)
    banner(ax, 0.008, top_y + top_h - 0.041, 0.984, 0.041,
           "(a) Proposed Leak-Free Multi-Backbone Temporal Score Fusion & Hierarchical Triplet Calibration Architecture",
           dark=True, fs=7.5, zorder=4)

    cy = top_y + 0.012
    ch = 0.511

    # 5 Compact Stages with wide 0.025 curved-arrow channels
    # S0: 0.016..0.128 (w=0.112)
    # S1: 0.153..0.427 (w=0.274)
    # S2: 0.452..0.608 (w=0.156)
    # S3: 0.633..0.813 (w=0.180)
    # S4: 0.838..0.984 (w=0.146)

    # --- Stage 1: Real Surgical Video Stream Input ---
    s0x, s0w = 0.016, 0.112
    rbox(ax, s0x, cy, s0w, ch, zorder=2)
    banner(ax, s0x + 0.005, cy + ch - 0.032, s0w - 0.010, 0.026, "1. Video Input", dark=False, fs=6.15)
    place_tilted_frame(ax, A["f_alt"],  s0x + 0.009, cy + 0.280, 0.054, 0.182, shear_y=0.16, zorder=3)
    place_tilted_frame(ax, A["f_prev"], s0x + 0.026, cy + 0.274, 0.054, 0.182, shear_y=0.16, zorder=4)
    place_tilted_frame(ax, A["f_curr"], s0x + 0.044, cy + 0.268, 0.056, 0.182, shear_y=0.16, zorder=5)
    ax.text(s0x + s0w / 2, cy + 0.240, "RGB Sequence (1 fps)", ha="center", va="center",
            fontsize=5.75, fontweight="bold", color=PAL["header"], zorder=6)
    ax.text(s0x + s0w / 2, cy + 0.212, "448×448×3 | CholecT50/T45", ha="center", va="center",
            fontsize=5.25, color=PAL["slate"], zorder=6)
    rbox(ax, s0x + 0.007, cy + 0.010, s0w - 0.014, 0.184, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=0.8, ls="--", zorder=3)
    place_real_img(ax, A["f_flow"], s0x + 0.012, cy + 0.064, s0w - 0.024, 0.120, zorder=4)
    ax.text(s0x + s0w / 2, cy + 0.034, "1-s RAFT Flow (Audit Only)\nZero Flow at Inference",
            ha="center", va="center", fontsize=5.05, fontweight="bold", color=PAL["accent"], linespacing=1.25, zorder=5)

    # --- Stage 2: Classic 3D Heterogeneous Visual Encoders & 4-Task Heads ---
    s1x, s1w = 0.153, 0.274
    rbox(ax, s1x, cy, s1w, ch, zorder=2)
    banner(ax, s1x + 0.006, cy + ch - 0.032, s1w - 0.012, 0.026,
           "2. Heterogeneous 3-D Encoders & 4-Task Heads", dark=False, fs=6.15)

    bb_rows = [
        ("ResNet-50 (×3)", "Residual CNN | 23.8M | 2048-d", "resnet",   cy + 0.330),
        ("ConvNeXt-Tiny",  "7×7 DWConv | 27.9M | 768-d",   "convnext", cy + 0.178),
        ("Swin-Tiny (ViT)","Shifted-Win | 27.6M | 768-d",  "swin",     cy + 0.026),
    ]
    head_centers_y = []
    for title, spec, kind, ry in bb_rows:
        rh = 0.138
        rbox(ax, s1x + 0.007, ry, s1w - 0.014, rh, fc=PAL["stage_bg"], ec=PAL["card_bd"], lw=0.8, r=0.007, zorder=3)
        ax.text(s1x + s1w / 2, ry + rh - 0.015, f"{title}  ({spec})",
                ha="center", va="center", fontsize=5.35, fontweight="bold", color=PAL["header"], zorder=6)
        yc_row = ry + 0.058
        draw_cnn_row(ax, s1x + 0.015, yc_row, w_tot=0.160, h_max=0.068, kind=kind, zorder=5)
        # 4 parallel 3D task-head slabs cleanly padded INSIDE sub-box
        hx = s1x + 0.192
        rbox(ax, hx - 0.004, ry + 0.010, 0.073, 0.098, fc="white", ec=PAL["stage_bd"], lw=0.75, r=0.005, zorder=4)
        ax.text(hx + 0.0325, ry + 0.096, "4-Task Heads", ha="center", va="center",
                fontsize=4.95, fontweight="bold", color=PAL["accent"], zorder=6)
        for hi, hh in enumerate((0.022, 0.028, 0.034, 0.044)):
            bx_h = hx + 0.002 + hi * 0.0162
            draw_cuboid(ax, bx_h, ry + 0.032, 0.010, hh, dx=0.003, dy=0.004,
                        fc=PAL["cub_2"] if hi < 3 else PAL["cub_3"], lw=0.55, zorder=6)
        ax.text(hx + 0.0325, ry + 0.019, "6 | 10 | 15 | 100", ha="center", va="center",
                fontsize=4.65, fontweight="bold", color=PAL["slate"], zorder=6)
        curved_arrow(ax, s1x + 0.174, yc_row, hx - 0.005, yc_row, rad=-0.08, lw=1.1, ms=7.8, halo=False)
        head_centers_y.append(yc_row)

    # --- Stage 3: Classic 3D Cross-Architecture Simplex Score Fusion ---
    s2x, s2w = 0.452, 0.156
    rbox(ax, s2x, cy, s2w, ch, zorder=2)
    banner(ax, s2x + 0.006, cy + ch - 0.032, s2w - 0.012, 0.026,
           "3. Simplex Score Fusion", dark=False, fs=6.15)

    in_ys = [cy + 0.382, cy + 0.314, cy + 0.246]
    for idx_s, iy in enumerate(in_ys):
        draw_cuboid(ax, s2x + 0.012, iy, 0.032, 0.038, dx=0.007, dy=0.009,
                    fc=PAL["cub_1"] if idx_s == 0 else (PAL["cub_2"] if idx_s == 1 else PAL["cub_3"]),
                    stripe=True, zorder=5)
        scurve_arrow(ax, s2x + 0.050, iy + 0.019, s2x + 0.075, cy + 0.333,
                     lw=1.1, ms=8.0, halo=False)
    draw_op_circle(ax, s2x + 0.088, cy + 0.333, r=0.015, symbol="Σw", asp=asp, fs=5.6, zorder=8)
    draw_cuboid(ax, s2x + 0.114, cy + 0.275, 0.023, 0.112, dx=0.007, dy=0.011,
                fc=PAL["cub_3"], stripe=True, zorder=6)
    curved_arrow(ax, s2x + 0.097, cy + 0.333, s2x + 0.113, cy + 0.333, rad=0.0, lw=1.15, ms=8.0, halo=False)
    ax.text(s2x + s2w / 2, cy + 0.220, "Fused Score Stream (T×131)",
            ha="center", va="center", fontsize=5.3, fontweight="bold", color=PAL["header"], zorder=6)

    rbox(ax, s2x + 0.007, cy + 0.102, s2w - 0.014, 0.098, fc=PAL["stage_bg"], ec=PAL["card_bd"], lw=0.8, zorder=3)
    ax.text(s2x + s2w / 2, cy + 0.151,
            "Convex Simplex Combination\nProb. or Logit Space\n43.6% Unique Single-Arch Errors",
            ha="center", va="center", fontsize=5.35, color=PAL["ink"], linespacing=1.32, zorder=5)
    rbox(ax, s2x + 0.007, cy + 0.014, s2w - 0.014, 0.074, fc=PAL["sub_pill"], ec=PAL["stage_bd"], lw=0.85, ls="--", zorder=3)
    ax.text(s2x + s2w / 2, cy + 0.051,
            "Leak-Free Val Tuning\n5 Val Videos / Fold (Zero Test)",
            ha="center", va="center", fontsize=5.3, fontweight="bold", color=PAL["header"], linespacing=1.3, zorder=5)

    # --- Stage 4: Hazard-Aware Temporal Filtering ---
    s3x, s3w = 0.633, 0.180
    rbox(ax, s3x, cy, s3w, ch, zorder=2)
    banner(ax, s3x + 0.006, cy + ch - 0.032, s3w - 0.012, 0.026,
           "4. Hazard-Aware Filtering", dark=False, fs=6.15)
    add_filter_signal_inset(fig, [s3x + 0.013, cy + 0.256, s3w - 0.026, 0.194], A["qc"])
    curved_arrow(ax, s3x + 0.024, cy + 0.233, s3x + s3w - 0.024, cy + 0.233, rad=-0.08, lw=1.2, ms=8.5, halo=False)
    curved_arrow(ax, s3x + s3w - 0.024, cy + 0.215, s3x + 0.024, cy + 0.215, rad=-0.08, lw=1.1, ms=8.0, ls="--", halo=False)

    rbox(ax, s3x + 0.007, cy + 0.110, s3w - 0.014, 0.088, fc=PAL["stage_bg"], ec=PAL["card_bd"], lw=0.8, zorder=3)
    ax.text(s3x + s3w / 2, cy + 0.178, "Online Causal EMA (Zero Lag)", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=PAL["header"], zorder=5)
    ax.text(s3x + s3w / 2, cy + 0.138, "Constant/boosted gain on past frames\nAvoids 5.3× Q5 transition-lag collapse",
            ha="center", va="center", fontsize=5.2, color=PAL["ink"], linespacing=1.28, zorder=5)

    rbox(ax, s3x + 0.007, cy + 0.014, s3w - 0.014, 0.086, fc=PAL["stage_bg"], ec=PAL["card_bd"], lw=0.8, zorder=3)
    ax.text(s3x + s3w / 2, cy + 0.080, "Offline Zero-Phase bi-EMA", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color=PAL["header"], zorder=5)
    ax.text(s3x + s3w / 2, cy + 0.041, "Forward + backward pass (<0.01 ms)\nSymmetric noise suppression",
            ha="center", va="center", fontsize=5.2, color=PAL["ink"], linespacing=1.28, zorder=5)

    # --- Stage 5: Classic 3D Hierarchical Calibration & Final Predictions ---
    s4x, s4w = 0.838, 0.146
    rbox(ax, s4x, cy, s4w, ch, zorder=2)
    banner(ax, s4x + 0.006, cy + ch - 0.032, s4w - 0.012, 0.026,
           "5. Calibration & Output", dark=False, fs=6.1)

    rbox(ax, s4x + 0.007, cy + 0.244, s4w - 0.014, 0.220, fc=PAL["stage_bg"], ec=PAL["card_bd"], lw=0.85, zorder=3)
    ax.text(s4x + s4w / 2, cy + 0.444, "Hierarchical Calibration",
            ha="center", va="center", fontsize=5.7, fontweight="bold", color=PAL["header"], zorder=5)
    for ci, (cl, cy_c) in enumerate([("I(6)", 0.394), ("V(10)", 0.353), ("T(15)", 0.312)]):
        ax.text(s4x + 0.023, cy + cy_c + 0.011, cl, ha="center", va="center", fontsize=4.85, fontweight="bold", color=PAL["ink"])
        draw_cuboid(ax, s4x + 0.039, cy + cy_c, 0.016, 0.022, dx=0.004, dy=0.005, fc=PAL["cub_2"], zorder=5)
        scurve_arrow(ax, s4x + 0.059, cy + cy_c + 0.011, s4x + 0.079, cy + 0.364,
                     lw=1.0, ms=7.2, halo=False)
    draw_op_circle(ax, s4x + 0.089, cy + 0.364, r=0.012, symbol="×", asp=asp, fs=6.0, zorder=8)
    draw_cuboid(ax, s4x + 0.109, cy + 0.321, 0.018, 0.084, dx=0.005, dy=0.008, fc=PAL["cub_3"], stripe=True, zorder=6)
    ax.text(s4x + s4w / 2, cy + 0.272, "Factorized Prior & RTAD Blend\n(I, V, T → 100 Triplets)",
            ha="center", va="center", fontsize=5.1, color=PAL["ink"], linespacing=1.25, zorder=5)

    curved_arrow(ax, s4x + s4w / 2, cy + 0.242, s4x + s4w / 2, cy + 0.208, rad=0.14, lw=1.55, ms=10.5)

    rbox(ax, s4x + 0.007, cy + 0.014, s4w - 0.014, 0.190, fc="white", ec=PAL["stage_bd"], lw=0.9, zorder=3)
    banner(ax, s4x + 0.011, cy + 0.168, s4w - 0.022, 0.025, "6 Official Benchmarks", dark=False, fs=5.7)
    ax.text(
        s4x + s4w / 2, cy + 0.088,
        "6 Instruments ($\\mathrm{AP}_\\mathrm{I}$)\n"
        "10 Action Verbs ($\\mathrm{AP}_\\mathrm{V}$)\n"
        "15 Targets ($\\mathrm{AP}_\\mathrm{T}$)\n"
        "Pairs ($\\mathrm{AP}_\\mathrm{IV}, \\mathrm{AP}_\\mathrm{IT}$)\n"
        "100 Triplets ($\\mathrm{AP}_\\mathrm{IVT}$)\n"
        "33.3–45.0 FPS on A100",
        ha="center", va="center", fontsize=5.35, color=PAL["ink"], linespacing=1.34, zorder=5,
    )

    # Smooth S-Curve Inter-Stage Arrows across Panel (a) (zero box intrusion!)
    scurve_arrow(ax, s0x + s0w + 0.002, cy + 0.355, s1x - 0.002, head_centers_y[0], lw=1.6, ms=10.5)
    scurve_arrow(ax, s0x + s0w + 0.002, cy + 0.325, s1x - 0.002, head_centers_y[1], lw=1.6, ms=10.5)
    scurve_arrow(ax, s0x + s0w + 0.002, cy + 0.295, s1x - 0.002, head_centers_y[2], lw=1.6, ms=10.5)

    scurve_arrow(ax, s1x + s1w + 0.002, head_centers_y[0], s2x + 0.010, in_ys[0] + 0.019, lw=1.6, ms=10.5)
    scurve_arrow(ax, s1x + s1w + 0.002, head_centers_y[1], s2x + 0.010, in_ys[1] + 0.019, arch=0.010, lw=1.6, ms=10.5)
    scurve_arrow(ax, s1x + s1w + 0.002, head_centers_y[2], s2x + 0.010, in_ys[2] + 0.019, lw=1.6, ms=10.5)

    scurve_arrow(ax, s2x + s2w + 0.002, cy + 0.333, s3x - 0.002, cy + 0.333, arch=0.014, lw=1.7, ms=11.0)
    scurve_arrow(ax, s3x + s3w + 0.002, cy + 0.333, s4x - 0.002, cy + 0.348, arch=0.014, lw=1.7, ms=11.0)

    # =========================================================================
    # PANEL (b): Classic 3D Network & Real-Image Trajectory/Audit Modules
    # =========================================================================
    bot_y, bot_h = 0.012, 0.384
    cw = 0.318
    b_xs = [0.008, 0.341, 0.674]

    # --- (b1) 20-Hz Chained Warp & Trajectory Stabilizer ---
    bx = b_xs[0]
    rbox(ax, bx, bot_y, cw, bot_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.1, r=0.010, zorder=1)
    banner(ax, bx, bot_y + bot_h - 0.037, cw, 0.037,
           "(b1) 20-Hz Chained Warp & Trajectory Stabilizer", dark=True, fs=6.7)
    rbox(ax, bx + 0.007, bot_y + 0.096, cw - 0.014, 0.240, zorder=2)

    place_tilted_frame(ax, A["sm_left"],  bx + 0.015, bot_y + 0.132, 0.048, 0.180, shear_y=0.17, zorder=4)
    place_tilted_frame(ax, A["sm_right"], bx + 0.043, bot_y + 0.132, 0.048, 0.180, shear_y=0.17, zorder=5)
    place_tilted_frame(ax, A["sm_mask"],  bx + 0.071, bot_y + 0.132, 0.048, 0.180, shear_y=0.17, zorder=6)
    for ky in (0.176, 0.224, 0.266):
        ax.plot([bx + 0.035, bx + 0.065, bx + 0.095],
                [bot_y + ky, bot_y + ky + 0.006, bot_y + ky + 0.002],
                "-o", color="white", mec=PAL["header"], ms=2.3, lw=0.85, zorder=8)
    ax.text(bx + 0.067, bot_y + 0.113, "20-Hz StereoMIS Stack", ha="center", va="center",
            fontsize=5.1, fontweight="bold", color=PAL["header"], zorder=7)

    scurve_arrow(ax, bx + 0.122, bot_y + 0.220, bx + 0.143, bot_y + 0.220, arch=0.010, lw=1.35, ms=9.0)
    for hi_m in range(3):
        draw_cuboid(ax, bx + 0.146 + hi_m * 0.013, bot_y + 0.184 + hi_m * 0.010, 0.022, 0.056,
                    dx=0.005, dy=0.007, fc=PAL["cub_2"], grid=3, zorder=5 + hi_m)
    ax.text(bx + 0.170, bot_y + 0.154, "Chained 3×3\n8-DOF Warps", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=PAL["accent"], linespacing=1.2, zorder=7)
    scurve_arrow(ax, bx + 0.197, bot_y + 0.220, bx + 0.214, bot_y + 0.220, arch=0.010, lw=1.35, ms=9.0)
    add_b1_traj_inset(fig, [bx + 0.216, bot_y + 0.122, 0.088, 0.182], A["sm_clip"])

    rbox(ax, bx + 0.007, bot_y + 0.008, cw - 0.014, 0.080, zorder=2)
    ax.text(
        bx + cw / 2, bot_y + 0.048,
        "Eroded aperture → Shi-Tomasi + LK + 8-DOF RANSAC chaining\n"
        "Cuts 5-s camera ATE by 60.1% & stabilizes tissue-frame tool paths",
        ha="center", va="center", fontsize=5.4, color=PAL["ink"], linespacing=1.35, zorder=5,
    )

    # --- (b2) StillNet 3-D U-Net Ego & Stillness Auditor (Channel labels INSIDE cuboids, zero overlap!) ---
    bx = b_xs[1]
    rbox(ax, bx, bot_y, cw, bot_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.1, r=0.010, zorder=1)
    banner(ax, bx, bot_y + bot_h - 0.037, cw, 0.037,
           "(b2) StillNet 3-D U-Net Ego & Stillness Auditor (E3/R2/R3)", dark=True, fs=6.5)
    rbox(ax, bx + 0.007, bot_y + 0.096, cw - 0.014, 0.240, zorder=2)

    place_tilted_frame(ax, A["sim_f"], bx + 0.014, bot_y + 0.148, 0.045, 0.152, shear_y=0.17, zorder=5)
    ax.text(bx + 0.036, bot_y + 0.122, "Pair 6×240×320", ha="center", va="center",
            fontsize=4.9, fontweight="bold", color=PAL["header"], zorder=6)
    scurve_arrow(ax, bx + 0.061, bot_y + 0.222, bx + 0.077, bot_y + 0.222, arch=0.008, lw=1.2, ms=8.2)

    unet_specs = [
        (bx + 0.080, bot_y + 0.154, 0.016, 0.122, PAL["cub_1"], "32"),
        (bx + 0.107, bot_y + 0.170, 0.018, 0.090, PAL["cub_2"], "64"),
        (bx + 0.136, bot_y + 0.186, 0.024, 0.058, PAL["cub_3"], "128"),
        (bx + 0.171, bot_y + 0.170, 0.018, 0.090, PAL["cub_2"], "64"),
        (bx + 0.200, bot_y + 0.154, 0.016, 0.122, PAL["cub_1"], "32"),
    ]
    for ux, uy, uw, uh, ucol, uch in unet_specs:
        draw_cuboid(ax, ux, uy, uw, uh, dx=0.0055, dy=0.0085, fc=ucol, label=uch, label_fs=4.7, zorder=5)
    for ui in range(4):
        x_a = unet_specs[ui][0] + unet_specs[ui][2] + 0.0045
        x_b = unet_specs[ui + 1][0] - 0.001
        ax.plot([x_a, x_b], [bot_y + 0.215, bot_y + 0.215], color=PAL["cub_edge"], lw=0.9, zorder=4)

    curved_arrow(ax, bx + 0.089, bot_y + 0.286, bx + 0.208, bot_y + 0.286, rad=-0.22, lw=1.1, ms=7.8, ls="--", halo=False)
    curved_arrow(ax, bx + 0.117, bot_y + 0.269, bx + 0.180, bot_y + 0.269, rad=-0.20, lw=1.1, ms=7.8, ls="--", halo=False)
    ax.text(bx + 0.148, bot_y + 0.319, "Skip Connections", ha="center", va="center",
            fontsize=4.9, color=PAL["accent"], fontweight="bold", zorder=7)

    scurve_arrow(ax, bx + 0.222, bot_y + 0.236, bx + 0.246, bot_y + 0.258, lw=1.2, ms=8.2)
    place_real_img(ax, A["sim_m"], bx + 0.248, bot_y + 0.212, 0.055, 0.096, zorder=5)
    ax.text(bx + 0.275, bot_y + 0.320, "Still Mask (1×240×320)", ha="center", va="center",
            fontsize=4.75, fontweight="bold", color=PAL["header"], zorder=6)

    # Clean non-overlapping curved path underneath U-Net from bottleneck E3(128) -> MLP
    curved_arrow(ax, bx + 0.148, bot_y + 0.184, bx + 0.238, bot_y + 0.142, rad=0.28, lw=1.2, ms=8.2)
    for mi, mh in enumerate((0.044, 0.044, 0.030)):
        draw_cuboid(ax, bx + 0.242 + mi * 0.020, bot_y + 0.126, 0.011, mh,
                    dx=0.004, dy=0.006, fc=PAL["cub_head"] if mi < 2 else PAL["cub_3"], zorder=6)
    ax.text(bx + 0.269, bot_y + 0.111, "MLP (128→128→8 Offsets)", ha="center", va="center",
            fontsize=4.75, fontweight="bold", color=PAL["accent"], zorder=6)

    rbox(ax, bx + 0.007, bot_y + 0.008, cw - 0.014, 0.080, zorder=2)
    ax.text(
        bx + cw / 2, bot_y + 0.048,
        "Conv3×3 + GroupNorm(8) + SiLU encoder-decoder with dual heads\n"
        "Audits Simulator v3 identifiability & R2/R3 ego-pretraining transfer",
        ha="center", va="center", fontsize=5.4, color=PAL["ink"], linespacing=1.35, zorder=5,
    )

    # --- (b3) Causal Dilated TCN + FiLM Auditor (Zero text overlap!) ---
    bx = b_xs[2]
    rbox(ax, bx, bot_y, cw, bot_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.1, r=0.010, zorder=1)
    banner(ax, bx, bot_y + bot_h - 0.037, cw, 0.037,
           "(b3) Causal Dilated TCN + FiLM Auditor (R4 & Seq. Audit)", dark=True, fs=6.5)
    rbox(ax, bx + 0.007, bot_y + 0.096, cw - 0.014, 0.240, zorder=2)

    draw_cuboid(ax, bx + 0.020, bot_y + 0.238, 0.024, 0.056, dx=0.006, dy=0.008, fc=PAL["cub_2"], stripe=True, zorder=5)
    ax.text(bx + 0.035, bot_y + 0.314, "App. 256-d", ha="center", va="center",
            fontsize=4.9, fontweight="bold", color=PAL["header"], zorder=6)

    place_real_img(ax, A["f_flow"], bx + 0.014, bot_y + 0.130, 0.038, 0.064, zorder=4)
    draw_cuboid(ax, bx + 0.057, bot_y + 0.136, 0.016, 0.048, dx=0.005, dy=0.007, fc=PAL["cub_1"], zorder=5)
    ax.text(bx + 0.043, bot_y + 0.113, "Flow 16/84-d", ha="center", va="center",
            fontsize=4.85, fontweight="bold", color=PAL["accent"], zorder=6)

    # FiLM Gate label placed ABOVE circle so bottom arrow has 100% clear space!
    ax.text(bx + 0.096, bot_y + 0.258, "FiLM Gate", ha="center", va="center",
            fontsize=4.85, fontweight="bold", color=PAL["header"], zorder=7)
    draw_op_circle(ax, bx + 0.096, bot_y + 0.222, r=0.014, symbol="γ,β", asp=asp, fs=5.3, zorder=8)
    scurve_arrow(ax, bx + 0.050, bot_y + 0.266, bx + 0.085, bot_y + 0.228, lw=1.1, ms=7.8, halo=False)
    scurve_arrow(ax, bx + 0.077, bot_y + 0.162, bx + 0.088, bot_y + 0.209, lw=1.1, ms=7.8, halo=False)

    # Center: Classic 3D Stacked Causal Dilated Conv1d Slabs (dilation labels centered ON front face!)
    tcn_x, tcn_w = bx + 0.128, 0.118
    slab_ys = [bot_y + 0.132, bot_y + 0.178, bot_y + 0.224, bot_y + 0.270]
    slab_lbls = ["d = 1", "d = 2, 4", "d = 8, 16", "d = 32"]
    for si, (sy, sl) in enumerate(zip(slab_ys, slab_lbls)):
        draw_cuboid(ax, tcn_x, sy, tcn_w, 0.025, dx=0.007, dy=0.009,
                    fc=PAL["cub_1"] if si == 0 else (PAL["cub_2"] if si < 3 else PAL["cub_3"]),
                    label=sl, label_fs=4.65, zorder=5 + si)
    # Curved causal dilated receptive-field tree on left/right of slab tops
    t_end = tcn_x + tcn_w * 0.90
    for si in range(3):
        y_from = slab_ys[si] + 0.025
        y_to = slab_ys[si + 1] + 0.001
        span = (0.24 + si * 0.26) * tcn_w
        curved_arrow(ax, t_end, y_from, t_end, y_to, rad=0.0, lw=0.95, ms=6.6, halo=False, zorder=11)
        curved_arrow(ax, t_end - span, y_from, t_end, y_to, rad=-0.16, lw=0.95, ms=6.6, halo=False, zorder=11)
    ax.text(tcn_x + tcn_w / 2, bot_y + 0.318, "6 Causal Dilated Layers (RF = 127 s)",
            ha="center", va="center", fontsize=5.0, fontweight="bold", color=PAL["header"], zorder=8)
    scurve_arrow(ax, bx + 0.107, bot_y + 0.222, tcn_x - 0.002, bot_y + 0.146, lw=1.15, ms=8.0, halo=False)

    # Right: Clean S-curve fan-out from top causal output to 4 Multi-Label Head 3D bars
    out_hx = bx + 0.273
    for hi, (hl, hy_o) in enumerate([("I", 0.270), ("V", 0.232), ("T", 0.194), ("IVT", 0.156)]):
        scurve_arrow(ax, tcn_x + tcn_w + 0.007, slab_ys[-1] + 0.015, out_hx - 0.002, bot_y + hy_o + 0.011,
                     lw=1.0, ms=7.2, halo=False)
        draw_cuboid(ax, out_hx, bot_y + hy_o, 0.013, 0.022, dx=0.004, dy=0.005,
                    fc=PAL["cub_2"] if hi < 3 else PAL["cub_3"], zorder=6)
        ax.text(out_hx + 0.026, bot_y + hy_o + 0.011, hl, ha="center", va="center",
                fontsize=4.85, fontweight="bold", color=PAL["header"], zorder=7)

    rbox(ax, bx + 0.007, bot_y + 0.008, cw - 0.014, 0.080, zorder=2)
    ax.text(
        bx + cw / 2, bot_y + 0.048,
        "6 residual causal Conv1d blocks (width 256, k=3) + FiLM motion gate\n"
        "Audited alongside Causal GRU, BiGRU, Bi-Transformer, MS-TCN & RTAD",
        ha="center", va="center", fontsize=5.4, color=PAL["ink"], linespacing=1.35, zorder=5,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.025, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
