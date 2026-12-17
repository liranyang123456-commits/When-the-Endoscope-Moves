"""Clean, Unified Single-Tint Academic Overall Framework Figure (Figure 1).

Polished details:
  - Single light academic tint (#F1F6FB / #E1ECF7) + deep navy (#1D3E63) + white cards.
  - Graceful cubic-Bezier S-curve arrows (guaranteed zero card-border collisions,
    harmonious horizontal exit/entry curvature).
  - Classic CVPR / PlotNeuralNet 3D cuboids for all neural network modules.
  - Border-cropped real surgical frames + vector-annotated RAFT optical flow +
    real StereoMIS robotic mask & 5-s trajectory + actual Simulator v3 GT masks.
  - All text center-aligned with tight, balanced spacing and minimal whitespace.

Outputs: paper/figs/fig_framework.pdf and paper/figs/fig_framework.png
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
    rbox, banner, curved_arrow, scurve_arrow, ortho_arrow, draw_cuboid, draw_cnn_row,
    place_real_img, place_tilted_frame, draw_op_circle,
)

ROOT = HERE.parent
OUT_PDF = ROOT / "paper/figs/fig_framework.pdf"
OUT_PNG = ROOT / "paper/figs/fig_framework.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_real_assets():
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    qc = np.load(ROOT / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)
    sm_clip = np.load(ROOT / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)

    # Real CholecT50 laparoscopic RGB & vector-annotated RAFT flow (black side bars cropped)
    ch_prev = crop_surgical_frame(ag["imgs_prev"][2], margin_x=0.14, margin_y=0.06)
    ch_curr = crop_surgical_frame(ag["imgs_curr"][2], margin_x=0.14, margin_y=0.06)
    ch_flow = render_flow_field(ag["flow_rgbs"][1], ag["flow_uvs"][1], margin_x=0.14, margin_y=0.06)
    ch_hook = crop_surgical_frame(ag["imgs_curr"][1], margin_x=0.14, margin_y=0.06)
    ch_alt = crop_surgical_frame(ag["imgs_curr"][5], margin_x=0.13, margin_y=0.05)

    # Real StereoMIS da Vinci Xi stereo frames & instrument segmentation mask
    sm_mask_ov = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_mask_overlay.jpg").convert("RGB"))
    sm_full = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_f9000.jpg").convert("RGB"))
    h_sm = sm_full.shape[0] // 2
    sm_left = sm_full[:h_sm, :]
    sm_right = sm_full[h_sm:, :]

    # Actual Simulator v3 rendered frame & pixel-level GT mask (cropped inside circular aperture)
    sim_f_p = ROOT / "paper/figs/_sim_frame_thumb.png"
    sim_m_p = ROOT / "paper/figs/_sim_mask_thumb.png"
    sim_f = crop_surgical_frame(np.asarray(Image.open(sim_f_p).convert("RGB")), 0.13, 0.10) if sim_f_p.exists() else ch_curr
    sim_m = crop_surgical_frame(np.asarray(Image.open(sim_m_p).convert("RGB")), 0.13, 0.10) if sim_m_p.exists() else ch_flow

    return {
        "ch_prev": ch_prev, "ch_curr": ch_curr, "ch_hook": ch_hook,
        "ch_flow": ch_flow, "ch_alt": ch_alt,
        "sm_mask": sm_mask_ov, "sm_left": sm_left, "sm_right": sm_right,
        "sim_f": sim_f, "sim_m": sim_m,
        "qc": qc, "sm_clip": sm_clip,
    }


def draw_mini_traj_inset(fig, rect, sm_clip):
    ig = sm_clip["inst_gt_xy"] - sm_clip["inst_gt_xy"][0]
    ic = sm_clip["inst_sp20_xy"] - sm_clip["inst_sp20_xy"][0]
    ir = sm_clip["inst_raw_xy"] - sm_clip["inst_raw_xy"][0]
    ax_in = fig.add_axes(rect)
    ax_in.set_facecolor("#F8FAFC")
    ax_in.plot(ir[:, 0], ir[:, 1], color="#94A3B8", lw=1.1, ls=":", label="Raw")
    ax_in.plot(ig[:, 0], ig[:, 1], color="#0F172A", lw=1.45, label="GT")
    ax_in.plot(ic[:, 0], ic[:, 1], color=PAL["accent"], lw=1.45, ls="--", label="20-Hz")
    ax_in.invert_yaxis()
    ax_in.set_xticks([]); ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor(PAL["card_bd"])
        sp.set_linewidth(0.75)
    ax_in.legend(loc="upper left", fontsize=4.7, frameon=True, facecolor="white", framealpha=0.90,
                 edgecolor="none", handlelength=1.2, borderpad=0.18, labelspacing=0.12)
    ax_in.set_title("Real 5-s Tool Path", fontsize=5.35, fontweight="bold", color=PAL["header"], pad=2)


def draw_mini_ema_inset(fig, rect, qc):
    t = np.arange(len(qc["frames"]))
    r50 = qc["r50_v"].astype(float)
    f3 = qc["f3_off_v"].astype(float)
    gt = qc["gt_v"].astype(float)
    ax_in = fig.add_axes(rect)
    ax_in.set_facecolor("#F8FAFC")
    ax_in.fill_between(t, 0, gt, color="#E2E8F0", alpha=0.75)
    ax_in.plot(t, r50, color="#94A3B8", lw=0.95, ls="--", label="1-f")
    ax_in.plot(t, f3, color=PAL["header"], lw=1.45, label="Fused")
    ax_in.set_xlim(0, len(t) - 1); ax_in.set_ylim(-0.20, 1.08)
    ax_in.set_xticks([]); ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor(PAL["card_bd"])
        sp.set_linewidth(0.75)
    ax_in.legend(loc="lower left", ncol=2, fontsize=4.6, frameon=True, facecolor="white", framealpha=0.90,
                 edgecolor="none", handlelength=1.1, columnspacing=0.5, borderpad=0.16)
    ax_in.set_title("Q5 Action Score Recovery", fontsize=5.3, fontweight="bold", color=PAL["header"], pad=2)


def build():
    A = load_real_assets()
    fw, fh = 13.2, 5.65
    asp = fw / fh
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Centered Header & Conceptual Flow Line
    ax.text(
        0.5, 0.974,
        "Unified Framework for Endoscopic Ego-Motion Identifiability, Trajectory Stabilization, and Surgical Recognition",
        ha="center", va="center", fontsize=9.35, fontweight="bold", color=PAL["header"],
    )
    ax.text(
        0.5, 0.945,
        "1. Multi-Source Inputs   →   2A. Geometric Audit & ≥20 Hz Stabilization (Paths)   |   Diagnostic Pivot   →   2B. Multi-Backbone Score Fusion (1 fps)   →   3. Unified Outputs",
        ha="center", va="center", fontsize=6.25, color=PAL["slate"],
    )

    # Symmetric 3-column geometry with clean S-curve channels (width 0.042 each side)
    lx, lw = 0.008, 0.210
    mx, mw = 0.260, 0.480
    rx, rw = 0.782, 0.210
    y0, h_col = 0.012, 0.914

    # =========================================================================
    # STAGE 1: Multi-Source Surgical Inputs
    # =========================================================================
    rbox(ax, lx, y0, lw, h_col, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.1, r=0.010, zorder=1)
    banner(ax, lx + 0.006, y0 + h_col - 0.041, lw - 0.012, 0.035, "1. Multi-Source Inputs", dark=True, fs=7.15)

    c1_h = 0.276
    # Card 1A: Real Robotic Stereo Kinematics (StereoMIS) -> aligns horizontally with 2A & 3A
    c1a_y = 0.600
    rbox(ax, lx + 0.006, c1a_y, lw - 0.012, c1_h, zorder=2)
    banner(ax, lx + 0.010, c1a_y + c1_h - 0.032, lw - 0.020, 0.026,
           "Robotic Kinematics (StereoMIS)", dark=False, fs=6.2)
    place_real_img(ax, A["sm_left"], lx + 0.011, c1a_y + 0.064, 0.091, 0.172, zorder=4)
    place_real_img(ax, A["sm_mask"], lx + 0.108, c1a_y + 0.064, 0.091, 0.172, zorder=4)
    ax.text(lx + lw / 2, c1a_y + 0.041, "da Vinci Xi 6-DoF Pose & Stereo Depth",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=PAL["ink"], zorder=5)
    ax.text(lx + lw / 2, c1a_y + 0.018, "10 stereo videos (20–60 Hz) + tool masks",
            ha="center", va="center", fontsize=5.5, color=PAL["slate"], zorder=5)

    # Card 1B: Actual 2.5-D Surgical Simulator & SimTraj-Bench -> feeds 2A cleanly
    c1b_y = 0.311
    rbox(ax, lx + 0.006, c1b_y, lw - 0.012, c1_h, zorder=2)
    banner(ax, lx + 0.010, c1b_y + c1_h - 0.032, lw - 0.020, 0.026,
           "2.5-D Simulator & SimTraj-Bench", dark=False, fs=6.2)
    place_real_img(ax, A["sim_f"], lx + 0.011, c1b_y + 0.064, 0.091, 0.172, zorder=4)
    place_real_img(ax, A["sim_m"], lx + 0.108, c1b_y + 0.064, 0.091, 0.172, zorder=4)
    ax.text(lx + lw / 2, c1b_y + 0.041, "Exact Pixel Stillness & Deformation GT",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=PAL["ink"], zorder=5)
    ax.text(lx + lw / 2, c1b_y + 0.018, "Controlled rigid support & 6 motion classes",
            ha="center", va="center", fontsize=5.5, color=PAL["slate"], zorder=5)

    # Card 1C: Real Clinical Video (CholecT50 / CholecT45) -> feeds 2B directly & 2A without crossing
    c1c_y = 0.022
    rbox(ax, lx + 0.006, c1c_y, lw - 0.012, c1_h, zorder=2)
    banner(ax, lx + 0.010, c1c_y + c1_h - 0.032, lw - 0.020, 0.026,
           "Clinical Video (CholecT50 / T45)", dark=False, fs=6.2)
    place_real_img(ax, A["ch_hook"], lx + 0.011, c1c_y + 0.064, 0.091, 0.172, zorder=4)
    place_real_img(ax, A["ch_flow"], lx + 0.108, c1c_y + 0.064, 0.091, 0.172, zorder=4)
    ax.text(lx + lw / 2, c1c_y + 0.041, "50 Surgeries at 1 fps (100,801 Pairs)",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=PAL["ink"], zorder=5)
    ax.text(lx + lw / 2, c1c_y + 0.018, "Camera, organ drift & tool motion mixed",
            ha="center", va="center", fontsize=5.5, color=PAL["slate"], zorder=5)

    # =========================================================================
    # STAGE 2A: Geometric Identifiability & >=20 Hz Trajectory Stabilization
    # =========================================================================
    b2a_y, b2a_h = 0.514, 0.412
    rbox(ax, mx, b2a_y, mw, b2a_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.1, r=0.010, zorder=1)
    banner(ax, mx + 0.007, b2a_y + b2a_h - 0.041, mw - 0.014, 0.035,
           "2A. Geometric Identifiability Diagnosis & Video-Rate (≥20 Hz) Trajectory Stabilization",
           dark=True, fs=6.95)

    sub_w = 0.219
    a1x = mx + 0.008
    a2x = mx + mw - 0.008 - sub_w   # leaves a clean 0.026 gap for inner curved arrow
    sub_h = 0.351

    # Module 2A-1: Still-Set Identifiability & 1-fps Audit (3D tilted border-free surgical layers)
    rbox(ax, a1x, b2a_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a1x + 0.006, b2a_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "Still-Set Identifiability & 1-fps Audit", dark=False, fs=6.15)
    place_tilted_frame(ax, A["ch_hook"], a1x + 0.012, b2a_y + 0.106, 0.056, 0.204, shear_y=0.17, zorder=4)
    place_tilted_frame(ax, A["sim_m"],   a1x + 0.081, b2a_y + 0.106, 0.056, 0.204, shear_y=0.17, zorder=5)
    place_tilted_frame(ax, A["ch_flow"], a1x + 0.150, b2a_y + 0.106, 0.056, 0.204, shear_y=0.17, zorder=6)
    curved_arrow(ax, a1x + 0.065, b2a_y + 0.208, a1x + 0.083, b2a_y + 0.208, rad=-0.16, lw=1.25, ms=8.5)
    curved_arrow(ax, a1x + 0.134, b2a_y + 0.208, a1x + 0.152, b2a_y + 0.208, rad=-0.16, lw=1.25, ms=8.5)
    ax.text(a1x + sub_w / 2, b2a_y + 0.086, "RGB Pair  →  Rigid Support  →  1-s Flow",
            ha="center", va="center", fontsize=5.35, fontweight="bold", color=PAL["accent"], zorder=7)
    ax.text(
        a1x + sub_w / 2, b2a_y + 0.043,
        "Organ drift (6.3–12.9 px/s) blinds 1-s warps <50 px\n"
        "All 6 canonical 1-fps motion-fusion routes fail",
        ha="center", va="center", fontsize=5.5, color=PAL["ink"], linespacing=1.32, zorder=7,
    )

    # Module 2A-2: 20-Hz Warp Chaining & Tool Trajectory Recovery
    rbox(ax, a2x, b2a_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a2x + 0.006, b2a_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "20-Hz Chaining & Tool Path Recovery", dark=False, fs=6.15)
    place_tilted_frame(ax, A["sm_left"],  a2x + 0.009, b2a_y + 0.110, 0.046, 0.194, shear_y=0.17, zorder=4)
    place_tilted_frame(ax, A["sm_right"], a2x + 0.034, b2a_y + 0.110, 0.046, 0.194, shear_y=0.17, zorder=5)
    place_tilted_frame(ax, A["sm_mask"],  a2x + 0.059, b2a_y + 0.110, 0.046, 0.194, shear_y=0.17, zorder=6)
    for ky in (0.165, 0.215, 0.262):
        ax.plot([a2x + 0.029, a2x + 0.055, a2x + 0.082],
                [b2a_y + ky, b2a_y + ky + 0.006, b2a_y + ky + 0.002],
                "-o", color="white", mec=PAL["header"], ms=2.4, lw=0.85, zorder=8)
    ax.text(a2x + 0.057, b2a_y + 0.086, "20-Hz LK+RANSAC",
            ha="center", va="center", fontsize=5.25, fontweight="bold", color=PAL["accent"], zorder=7)
    draw_mini_traj_inset(fig, [a2x + 0.113, b2a_y + 0.100, 0.097, 0.200], A["sm_clip"])
    ax.text(
        a2x + sub_w / 2, b2a_y + 0.043,
        "Overcomes 1-s correspondence loss without deep flow\n"
        "Stabilizes continuous camera & tissue-frame tool paths",
        ha="center", va="center", fontsize=5.5, color=PAL["ink"], linespacing=1.32, zorder=7,
    )
    ortho_arrow(ax, a1x + sub_w + 0.002, b2a_y + 0.195, a2x - 0.002, b2a_y + 0.195, lw=1.75, ms=11.0)

    # =========================================================================
    # CENTER DIAGNOSTIC PIVOT BANNER (Strictly vertical connectors 2A -> Pivot -> 2B)
    # =========================================================================
    piv_y, piv_h = 0.451, 0.032
    banner(ax, mx + 0.018, piv_y, mw - 0.036, piv_h,
           "Diagnostic Pivot: 1-fps warps fail (<50 px) & Q5 transition hazard jumps 5.32×  →  Fuse in Score Space",
           dark=False, fs=5.8, zorder=8)
    mid_cx = mx + mw / 2
    # Symmetric twin strictly vertical arrows bridging 2A -> Pivot -> 2B
    ortho_arrow(ax, mid_cx - 0.09, b2a_y - 0.002, mid_cx - 0.09, piv_y + piv_h + 0.002, lw=1.6, ms=9.8)
    ortho_arrow(ax, mid_cx + 0.09, b2a_y - 0.002, mid_cx + 0.09, piv_y + piv_h + 0.002, lw=1.6, ms=9.8)
    ortho_arrow(ax, mid_cx - 0.09, piv_y - 0.002, mid_cx - 0.09, 0.426, lw=1.6, ms=9.8)
    ortho_arrow(ax, mid_cx + 0.09, piv_y - 0.002, mid_cx + 0.09, 0.426, lw=1.6, ms=9.8)

    # =========================================================================
    # STAGE 2B: Heterogeneous Multi-Backbone & Hazard-Aware Fusion
    # =========================================================================
    b2b_y, b2b_h = 0.012, 0.412
    rbox(ax, mx, b2b_y, mw, b2b_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.1, r=0.010, zorder=1)
    banner(ax, mx + 0.007, b2b_y + b2b_h - 0.041, mw - 0.014, 0.035,
           "2B. Heterogeneous Multi-Backbone & Hazard-Aware Temporal Fusion (1 fps)",
           dark=True, fs=6.95)

    # Module 2B-1: Classic 3D Neural Network Cuboid Streams
    rbox(ax, a1x, b2b_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a1x + 0.006, b2b_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "Complementary Visual Backbones", dark=False, fs=6.15)
    rows_3d = [
        ("ResNet-50",   "resnet",   b2b_y + 0.276),
        ("ConvNeXt-T",  "convnext", b2b_y + 0.203),
        ("Swin-T (ViT)","swin",     b2b_y + 0.130),
    ]
    for r_lbl, r_kind, r_yc in rows_3d:
        ax.text(a1x + 0.033, r_yc, r_lbl, ha="center", va="center",
                fontsize=5.4, fontweight="bold", color=PAL["header"], zorder=6)
        draw_cnn_row(ax, a1x + 0.064, r_yc, w_tot=0.114, h_max=0.052, kind=r_kind, zorder=5)
        draw_cuboid(ax, a1x + 0.189, r_yc - 0.018, 0.016, 0.034, dx=0.005, dy=0.007,
                    fc=PAL["sub_pill"], stripe=True, zorder=6)
        ax.plot([a1x + 0.178, a1x + 0.189], [r_yc, r_yc], color=PAL["cub_edge"], lw=0.85, zorder=5)

    ax.text(a1x + sub_w / 2, b2b_y + 0.084, "Parallel 4-Task Heads: I(6) | V(10) | T(15) | IVT(100)",
            ha="center", va="center", fontsize=5.3, fontweight="bold", color=PAL["accent"], zorder=7)
    ax.text(
        a1x + sub_w / 2, b2b_y + 0.042,
        "43.6% of errors unique to a single architecture\n"
        "Beats equal-budget (M=3) homogeneous ensembles",
        ha="center", va="center", fontsize=5.5, color=PAL["ink"], linespacing=1.32, zorder=7,
    )

    # Module 2B-2: Classic 3D Score Fusion + Filter + Real Q5 Recovery Curve
    rbox(ax, a2x, b2b_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a2x + 0.006, b2b_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "Hazard-Aware Filtering & Calibration", dark=False, fs=6.15)
    for si, sy in enumerate((0.254, 0.200, 0.146)):
        draw_cuboid(ax, a2x + 0.010, b2b_y + sy, 0.025, 0.034, dx=0.006, dy=0.008,
                    fc=PAL["cub_1"] if si == 0 else (PAL["cub_2"] if si == 1 else PAL["cub_3"]),
                    stripe=True, zorder=5)
        scurve_arrow(ax, a2x + 0.040, b2b_y + sy + 0.017, a2x + 0.056, b2b_y + 0.217,
                     lw=1.05, ms=7.2, halo=False)
    draw_op_circle(ax, a2x + 0.064, b2b_y + 0.217, r=0.0115, symbol="Σw", asp=asp, fs=5.0, zorder=8)
    curved_arrow(ax, a2x + 0.070, b2b_y + 0.217, a2x + 0.083, b2b_y + 0.217, rad=0.0, lw=1.05, ms=6.8, halo=False)
    draw_cuboid(ax, a2x + 0.084, b2b_y + 0.168, 0.019, 0.092, dx=0.0055, dy=0.0085,
                fc=PAL["cub_3"], stripe=True, zorder=6)
    ax.text(a2x + 0.056, b2b_y + 0.108, "Simplex + EMA/bi-EMA\n+ hCal / RTAD", ha="center", va="center",
            fontsize=5.1, fontweight="bold", color=PAL["header"], linespacing=1.25, zorder=7)
    draw_mini_ema_inset(fig, [a2x + 0.113, b2b_y + 0.102, 0.097, 0.198], A["qc"])
    ax.text(
        a2x + sub_w / 2, b2b_y + 0.042,
        "Constant/boosted gain avoids 5.32× Q5 transition lag\n"
        "Cuts Q5 action calibration error (ECE) six-fold",
        ha="center", va="center", fontsize=5.5, color=PAL["ink"], linespacing=1.32, zorder=7,
    )
    ortho_arrow(ax, a1x + sub_w + 0.002, b2b_y + 0.195, a2x - 0.002, b2b_y + 0.195, lw=1.75, ms=11.0)

    # =========================================================================
    # STAGE 3: Unified Surgical Outputs (Compact, Center-Aligned, Full Space)
    # =========================================================================
    rbox(ax, rx, y0, rw, h_col, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.1, r=0.010, zorder=1)
    banner(ax, rx + 0.006, y0 + h_col - 0.041, rw - 0.012, 0.035, "3. Unified Outputs", dark=True, fs=7.15)

    # Card 3A: Stabilized Camera & Tool Paths
    rbox(ax, rx + 0.006, c1a_y, rw - 0.012, c1_h, zorder=2)
    banner(ax, rx + 0.010, c1a_y + c1_h - 0.032, rw - 0.020, 0.026,
           "Stabilized Camera & Tool Paths", dark=False, fs=6.2)
    place_real_img(ax, A["sm_mask"], rx + 0.012, c1a_y + 0.098, rw - 0.024, 0.138, zorder=4)
    # Overlay actual normalized StereoMIS 5-s tool trajectories (raw vs 20-Hz compensated)
    ig_r = A["sm_clip"]["inst_gt_xy"]
    ic_r = A["sm_clip"]["inst_sp20_xy"]
    ir_r = A["sm_clip"]["inst_raw_xy"]
    all_xy = np.vstack([ig_r, ic_r, ir_r])
    xmin_p, ymin_p = all_xy.min(axis=0)
    xmax_p, ymax_p = all_xy.max(axis=0)
    span_x = max(float(xmax_p - xmin_p), 1.0)
    span_y = max(float(ymax_p - ymin_p), 1.0)
    def _map_xy(arr):
        mx_p = rx + 0.026 + (arr[:, 0] - xmin_p) / span_x * (rw - 0.052)
        my_p = c1a_y + 0.224 - (arr[:, 1] - ymin_p) / span_y * 0.112
        return mx_p, my_p
    x_ir, y_ir = _map_xy(ir_r)
    x_ig, y_ig = _map_xy(ig_r)
    x_ic, y_ic = _map_xy(ic_r)
    ax.plot(x_ir, y_ir, ls=":", lw=1.25, color="#F8FAFC", zorder=6)
    ax.plot(x_ig, y_ig, ls="-", lw=1.75, color="#FACC15", zorder=7)
    ax.plot(x_ic, y_ic, ls="--", lw=1.35, color="#38BDF8", zorder=8)
    ax.text(
        rx + rw / 2, c1a_y + 0.049,
        "StereoMIS 5-s Camera ATE Cut 60.1%\n"
        "Tool Tip ATE Cut 31.3–38.5%\n"
        "SimTraj 6-Action Acc.: 50% → 93.3%",
        ha="center", va="center", fontsize=5.6, color=PAL["ink"], linespacing=1.33, zorder=5,
    )

    # Card 3B: Surgical Instrument Recognition
    rbox(ax, rx + 0.006, c1b_y, rw - 0.012, c1_h, zorder=2)
    banner(ax, rx + 0.010, c1b_y + c1_h - 0.032, rw - 0.020, 0.026,
           "Surgical Instrument Recognition", dark=False, fs=6.2)
    place_real_img(ax, A["ch_alt"], rx + 0.012, c1b_y + 0.098, 0.092, 0.138, zorder=4)
    # Exact measured probabilities on displayed VID14 Q5 frame (Irrigator, 52.7 px/s)
    tools_demo = [("Irrigator (On.)", 0.88), ("Irrigator (Off.)", 0.87), ("1-f ResNet-50", 0.15)]
    for ti, (tn, tv) in enumerate(tools_demo):
        by = c1b_y + 0.206 - ti * 0.043
        ax.text(rx + 0.151, by + 0.013, f"{tn}: {tv:.2f}", ha="center", va="center",
                fontsize=4.95, fontweight="bold", color=PAL["ink"], zorder=5)
        rbox(ax, rx + 0.109, by - 0.006, 0.085, 0.011, fc="#E2E8F0", ec="none", r=0.002, zorder=4)
        rbox(ax, rx + 0.109, by - 0.006, 0.085 * tv, 0.011, fc=PAL["accent"] if ti < 2 else "#94A3B8", ec="none", r=0.002, zorder=5)
    ax.text(
        rx + rw / 2, c1b_y + 0.049,
        "High-Motion Q5 Drop Fully Repaired\n"
        "CholecT50: 95.4% Online / 96.1% Offline\n"
        "CholecT45: 96.6% AP (33.3–45.0 FPS)",
        ha="center", va="center", fontsize=5.6, color=PAL["ink"], linespacing=1.33, zorder=5,
    )

    # Card 3C: Surgical Action & Triplet SOTA
    rbox(ax, rx + 0.006, c1c_y, rw - 0.012, c1_h, zorder=2)
    banner(ax, rx + 0.010, c1c_y + c1_h - 0.032, rw - 0.020, 0.026,
           "Surgical Action & Triplet SOTA", dark=False, fs=6.2)
    place_real_img(ax, A["ch_curr"], rx + 0.012, c1c_y + 0.098, 0.092, 0.138, zorder=4)
    # Exact measured probabilities on displayed VID25 Q5 frame (Bipolar, Coagulate, Liver; 137.5 px/s)
    acts_demo = [("Coagulate (V)", 0.87), ("Triplet (IVT)", 0.81), ("1-f R50 (V)", 0.06)]
    for ti, (tn, tv) in enumerate(acts_demo):
        by = c1c_y + 0.206 - ti * 0.043
        ax.text(rx + 0.151, by + 0.013, f"{tn}: {tv:.2f}", ha="center", va="center",
                fontsize=4.95, fontweight="bold", color=PAL["ink"], zorder=5)
        rbox(ax, rx + 0.109, by - 0.006, 0.085, 0.011, fc="#E2E8F0", ec="none", r=0.002, zorder=4)
        rbox(ax, rx + 0.109, by - 0.006, 0.085 * tv, 0.011, fc=PAL["header"] if ti < 2 else "#94A3B8", ec="none", r=0.002, zorder=5)
    ax.text(
        rx + rw / 2, c1c_y + 0.049,
        "10 Action Verbs, IV/IT & 100 Triplets\n"
        "Verb AP: 72.1% (T50) / 73.3% (T45)\n"
        "Triplet AP: 40.4% (T50) / 41.7% (T45)",
        ha="center", va="center", fontsize=5.6, color=PAL["ink"], linespacing=1.33, zorder=5,
    )

    # =========================================================================
    # STRICTLY ORTHOGONAL INTER-STAGE ARROWS (Horizontal/Vertical, Zero Crossings)
    # =========================================================================
    xL0, xL1 = lx + lw + 0.002, mx - 0.002
    ortho_arrow(ax, xL0, 0.740, xL1, 0.740, lw=1.8, ms=11.5)                              # 1A (StereoMIS) -> 2A (straight H)
    ortho_arrow(ax, xL0, 0.450, xL1, 0.635, mid_frac=0.35, lw=1.75, ms=11.0)              # 1B (Simulator) -> 2A (clean H-V-H)
    ortho_arrow(ax, xL0, 0.238, xL1, 0.560, mid_frac=0.68, lw=1.60, ms=10.5, ls="--")     # 1C (Clinical) -> 2A 1-fps audit (parallel, zero crossing)
    ortho_arrow(ax, xL0, 0.160, xL1, 0.160, lw=1.85, ms=11.5)                             # 1C (Clinical) -> 2B main fusion (straight H)

    xR0, xR1 = mx + mw + 0.002, rx - 0.002
    ortho_arrow(ax, xR0, 0.738, xR1, 0.738, lw=1.8, ms=11.5)                              # 2A -> 3A (straight H)
    ortho_arrow(ax, xR0, 0.285, xR1, 0.450, mid_frac=0.50, lw=1.8, ms=11.5)               # 2B -> 3B (clean H-V-H)
    ortho_arrow(ax, xR0, 0.160, xR1, 0.160, lw=1.8, ms=11.5)                              # 2B -> 3C (straight H)

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.025, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
