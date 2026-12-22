"""High-Level Unified Conceptual Framework & Regime-Boundary Overview (Figure 1).

Distinct from Figure 2 (which details 3-D neural architectures & tensor dimensions),
Figure 1 visually illustrates the surgical ego-motion entanglement problem using
3-D medical renderings paired with real laparoscopic frames and empirical regime
charts, presenting the dual-regime Motion-Aware Fusion (MAF) framework:
  - MAF-Track: video-rate (>=20 Hz) chained homography trajectory stabilization
  - MAF / MAF-Lite: 1-fps heterogeneous multi-backbone score fusion (Online & Offline)

Visual style:
  - Unified single light Elsevier / Information Fusion ice-blue palette.
  - Purely straight horizontal/vertical inter-box arrows (zero bends, zero crossings).
  - Crisp 3-D medical renders + real border-cropped surgical imagery + empirical insets.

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
    rbox, banner, curved_arrow, ortho_arrow,
    place_real_img,
)

ROOT = HERE.parent
OUT_PDF = ROOT / "paper/figs/fig_framework.pdf"
OUT_PNG = ROOT / "paper/figs/fig_framework.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _trim_white(arr: np.ndarray, thresh: int = 248, pad: int = 8) -> np.ndarray:
    """Tightly trim excess white margins around a 3-D rendered inset."""
    mask = (arr < thresh).any(axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return arr
    h, w = arr.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1].copy()


def load_assets():
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    sm_clip = np.load(ROOT / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)

    ch_curr = crop_surgical_frame(ag["imgs_curr"][2], margin_x=0.14, margin_y=0.06)
    ch_flow = render_flow_field(ag["flow_rgbs"][1], ag["flow_uvs"][1], margin_x=0.14, margin_y=0.06)
    ch_hook = crop_surgical_frame(ag["imgs_curr"][1], margin_x=0.14, margin_y=0.06)
    ch_alt = crop_surgical_frame(ag["imgs_curr"][5], margin_x=0.13, margin_y=0.05)

    sm_mask_ov = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_mask_overlay.jpg").convert("RGB"))
    sm_full = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_f9000.jpg").convert("RGB"))
    h_sm = sm_full.shape[0] // 2
    sm_left = sm_full[:h_sm, :]

    sim_f_p = ROOT / "paper/figs/_sim_frame_thumb.png"
    sim_m_p = ROOT / "paper/figs/_sim_mask_thumb.png"
    sim_f = crop_surgical_frame(np.asarray(Image.open(sim_f_p).convert("RGB")), 0.13, 0.10) if sim_f_p.exists() else ch_curr
    sim_m = crop_surgical_frame(np.asarray(Image.open(sim_m_p).convert("RGB")), 0.13, 0.10) if sim_m_p.exists() else ch_flow

    # 3-D medical renders depicting the physical ego-motion problem & dual-regime solution
    r1 = np.asarray(Image.open(ROOT / "paper/figs/raw_render_insets.png").convert("RGB"))
    h1, w1 = r1.shape[:2]
    ren_aperture_flow = _trim_white(r1[:, : w1 // 3], pad=6)
    ren_scope_chain = _trim_white(r1[:, w1 // 3 : 2 * w1 // 3], pad=10)

    r2 = np.asarray(Image.open(ROOT / "paper/figs/raw_render_insets_v2.png").convert("RGB"))
    h2, w2 = r2.shape[:2]
    ren_robot_frustum = _trim_white(r2[: h2 // 2, : w2 // 2], pad=6)
    ren_layered_decomp = _trim_white(r2[: h2 // 2, w2 // 2 :], pad=10)

    return {
        "ch_curr": ch_curr, "ch_hook": ch_hook, "ch_flow": ch_flow, "ch_alt": ch_alt,
        "sm_mask": sm_mask_ov, "sm_left": sm_left,
        "sim_f": sim_f, "sim_m": sim_m, "sm_clip": sm_clip,
        "ren_aperture_flow": ren_aperture_flow,
        "ren_scope_chain": ren_scope_chain,
        "ren_robot_frustum": ren_robot_frustum,
        "ren_layered_decomp": ren_layered_decomp,
    }


def draw_regime_skill_inset(fig, rect):
    """Compact real-data bar chart comparing 1-s direct vs 20-Hz MAF-Track (StereoMIS & SimTraj)."""
    import json
    sm_chain = json.loads((ROOT / "results/stereomis/gt1s_aligned/chaining_summary.json").read_text(encoding="utf-8"))
    sm_traj = json.loads((ROOT / "results/stereomis/trajectory/summary.json").read_text(encoding="utf-8"))
    st = json.loads((ROOT / "results/simtraj/summary.json").read_text(encoding="utf-8"))
    cf = sm_chain["camera_fast_ge30px"]
    ax_r = fig.add_axes(rect)
    ax_r.set_facecolor("#FFFFFF")
    cats = ["1-s Fast\nCam", "5-s Cam\nATE", "5-s Tool\nTip", "SimTraj\n6-Act"]
    base_v = [
        cf["sparse_1s_direct"]["skill"] * 100.0,
        sm_traj["camera_ate_all"]["sparse_1s"]["skill"] * 100.0,
        0.0,
        st["motion_recognition_acc"]["follows"]["raw"]["independent"] * 100.0,
    ]
    ours_v = [
        cf["sparse_20hz_chained"]["skill"] * 100.0,
        sm_traj["camera_ate_all"]["sparse_20hz"]["skill"] * 100.0,
        sm_traj["instrument_traj_tip_all"]["sparse_20hz"]["skill"] * 100.0,
        st["motion_recognition_acc"]["follows"]["chained"]["independent"] * 100.0,
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax_r.bar(x - w / 2, base_v, width=w, color="#D5D9DD", edgecolor="#8A939C", lw=0.55, label="1-s / Raw")
    ax_r.bar(x + w / 2, ours_v, width=w, color="#5E8F99", edgecolor="#3F6E7A", lw=0.55, label="MAF-Track")
    for xi, ov in zip(x, ours_v):
        ax_r.text(xi + w / 2, ov + 3.0, f"{ov:.1f}", ha="center", va="bottom", fontsize=4.2, color=PAL["ink"])
    ax_r.set_ylim(0, 118)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(cats, fontsize=4.15, color=PAL["ink"])
    ax_r.set_yticks([0, 50, 100])
    ax_r.set_yticklabels(["0", "50", "100"], fontsize=4.15, color=PAL["slate"])
    ax_r.grid(True, axis="y", color="#ECEEF0", lw=0.45)
    ax_r.set_axisbelow(True)
    for sp in ("top", "right"):
        ax_r.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_r.spines[sp].set_edgecolor(PAL["card_bd"])
        ax_r.spines[sp].set_linewidth(0.65)
    ax_r.legend(loc="upper left", ncol=1, fontsize=4.0, frameon=True, facecolor="white",
                edgecolor="none", handlelength=0.9, borderpad=0.12, labelspacing=0.2)
    ax_r.set_title("Skill (%) & 6-Class Acc. (%)", fontsize=4.85, color=PAL["ink"], pad=2.0)


def draw_hazard_gain_inset(fig, rect):
    """Compact empirical chart: Q1->Q5 transition hazard surge & 3-backbone mean optimal gain a*."""
    import json
    mb = json.loads((ROOT / "results/fusion_and_hazard/multibackbone_summary.json").read_text(encoding="utf-8"))
    haz = [r["step_transition_rate"] * 100.0 for r in mb["hazard_by_motion_quintile"]]
    bks = ("resnet50_15runs", "convnext_tiny_5runs", "swin_t_5runs")
    astar = [float(np.mean([mb["prop3_empirical"][b][q]["a_star_opt_gain"] for b in bks])) for q in range(5)]
    ratio = haz[4] / haz[0]
    ax_h = fig.add_axes(rect)
    ax_h.set_facecolor("#FFFFFF")
    qs = np.arange(5)
    ax_h.bar(qs, haz, width=0.52, color="#E8C9BC", edgecolor="#8A939C", lw=0.65, label="Flip Hazard (%)")
    ax_h.set_ylim(0, 19.8)
    ax_h.set_xticks(qs)
    ax_h.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=4.7, color=PAL["ink"])
    ax_h.set_yticks([0, 7, 14])
    ax_h.set_yticklabels(["0", "7", "14%"], fontsize=4.4, color=PAL["slate"])
    ax_h.grid(True, axis="y", color="#ECEEF0", lw=0.5)
    ax_h.set_axisbelow(True)
    ax_h2 = ax_h.twinx()
    ax_h2.plot(qs, astar, "-o", color=PAL["accent"], lw=1.45, ms=3.1, mec="white", mew=0.4, label="Mean Opt. a*")
    ax_h2.set_ylim(0.46, 0.66)
    ax_h2.set_yticks([0.50, 0.60])
    ax_h2.set_yticklabels(["0.5", "0.6"], fontsize=4.4, color=PAL["accent"])
    for sp in ("top",):
        ax_h.spines[sp].set_visible(False)
        ax_h2.spines[sp].set_visible(False)
    ax_h.spines["left"].set_edgecolor(PAL["card_bd"])
    ax_h.spines["bottom"].set_edgecolor(PAL["card_bd"])
    ax_h2.spines["right"].set_edgecolor(PAL["card_bd"])
    ax_h.legend(loc="upper left", fontsize=4.15, frameon=True, facecolor="white", edgecolor="none", handlelength=1.0, borderpad=0.14)
    ax_h2.legend(loc="upper center", bbox_to_anchor=(0.66, 1.02), fontsize=4.15, frameon=True, facecolor="white", edgecolor="none", handlelength=1.0, borderpad=0.14)
    ax_h.text(4.0, haz[4] + 0.9, f"{ratio:.2f}×", ha="center", va="bottom", fontsize=4.75, fontweight="bold", color=PAL["ink"])
    ax_h.set_title("Transition Hazard vs. 3-BB Mean Opt. Gain a*", fontsize=4.95, color=PAL["ink"], pad=2.5)


def build():
    A = load_assets()
    fw, fh = 13.2, 5.72
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Centered Header & Conceptual Flow Line
    ax.text(
        0.5, 0.975,
        "Motion-Aware Fusion (MAF): Ego-Motion Identifiability, Trajectory Stabilization, and Surgical Recognition",
        ha="center", va="center", fontsize=9.25, fontweight="bold", color=PAL["ink"],
    )
    ax.text(
        0.5, 0.946,
        "1. Multi-Source Surgical Evidence   →   2A. Physical Mixing & Video-Rate MAF-Track   |   Diagnostic Pivot   →   2B. 1-fps Score-Space MAF   →   3. Unified Outputs",
        ha="center", va="center", fontsize=6.05, color=PAL["slate"],
    )

    lx, lw = 0.008, 0.210
    mx, mw = 0.256, 0.488
    rx, rw = 0.782, 0.210
    y0, h_col = 0.012, 0.914

    # =========================================================================
    # STAGE 1: Multi-Source Evidence Domains (3-D Surgical Renders + Real Data)
    # =========================================================================
    rbox(ax, lx, y0, lw, h_col, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.05, r=0.010, zorder=1)
    banner(ax, lx + 0.006, y0 + h_col - 0.041, lw - 0.012, 0.035, "1. Multi-Source Evidence", dark=True, fs=7.1)

    c1_h = 0.276
    c1a_y, c1b_y, c1c_y = 0.600, 0.311, 0.022

    # Card 1A: Robotic Kinematics (StereoMIS) — 3D robotic laparoscope frustum + real mask
    rbox(ax, lx + 0.006, c1a_y, lw - 0.012, c1_h, zorder=2)
    banner(ax, lx + 0.010, c1a_y + c1_h - 0.032, lw - 0.020, 0.026,
           "Robotic Kinematics (StereoMIS)", dark=False, fs=6.15)
    place_real_img(ax, A["ren_robot_frustum"], lx + 0.011, c1a_y + 0.064, 0.091, 0.172, zorder=4)
    place_real_img(ax, A["sm_mask"],           lx + 0.108, c1a_y + 0.064, 0.091, 0.172, zorder=4)
    ax.text(lx + lw / 2, c1a_y + 0.041, "da Vinci Xi 6-DoF Pose & Stereo Depth",
            ha="center", va="center", fontsize=5.7, color=PAL["ink"], zorder=5)
    ax.text(lx + lw / 2, c1a_y + 0.018, "10 stereo videos (20–60 Hz) + tool masks",
            ha="center", va="center", fontsize=5.45, color=PAL["slate"], zorder=5)

    # Card 1B: 2.5-D Simulator & SimTraj-Bench
    rbox(ax, lx + 0.006, c1b_y, lw - 0.012, c1_h, zorder=2)
    banner(ax, lx + 0.010, c1b_y + c1_h - 0.032, lw - 0.020, 0.026,
           "2.5-D Simulator & SimTraj-Bench", dark=False, fs=6.15)
    place_real_img(ax, A["sim_f"], lx + 0.011, c1b_y + 0.064, 0.091, 0.172, zorder=4)
    place_real_img(ax, A["sim_m"], lx + 0.108, c1b_y + 0.064, 0.091, 0.172, zorder=4)
    ax.text(lx + lw / 2, c1b_y + 0.041, "Exact Pixel Stillness & Deformation GT",
            ha="center", va="center", fontsize=5.7, color=PAL["ink"], zorder=5)
    ax.text(lx + lw / 2, c1b_y + 0.018, "Controlled rigid support & 6 motion classes",
            ha="center", va="center", fontsize=5.45, color=PAL["slate"], zorder=5)

    # Card 1C: Clinical Video (CholecT50 / T45) — 3D endoscopic ego-motion render + real RAFT flow
    rbox(ax, lx + 0.006, c1c_y, lw - 0.012, c1_h, zorder=2)
    banner(ax, lx + 0.010, c1c_y + c1_h - 0.032, lw - 0.020, 0.026,
           "Clinical Video (CholecT50 / T45)", dark=False, fs=6.15)
    place_real_img(ax, A["ren_aperture_flow"], lx + 0.011, c1c_y + 0.064, 0.091, 0.172, zorder=4)
    place_real_img(ax, A["ch_flow"],           lx + 0.108, c1c_y + 0.064, 0.091, 0.172, zorder=4)
    ax.text(lx + lw / 2, c1c_y + 0.041, "50 Surgeries at 1 fps (100,801 Pairs)",
            ha="center", va="center", fontsize=5.7, color=PAL["ink"], zorder=5)
    ax.text(lx + lw / 2, c1c_y + 0.018, "Camera, organ drift & tool motion mixed",
            ha="center", va="center", fontsize=5.45, color=PAL["slate"], zorder=5)

    # =========================================================================
    # STAGE 2A: Geometric Identifiability & Video-Rate Regime (MAF-Track)
    # =========================================================================
    b2a_y, b2a_h = 0.514, 0.412
    rbox(ax, mx, b2a_y, mw, b2a_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.05, r=0.010, zorder=1)
    banner(ax, mx + 0.007, b2a_y + b2a_h - 0.041, mw - 0.014, 0.035,
           "2A. Physical Motion Entanglement & Video-Rate Regime (MAF-Track, ≥20 Hz)",
           dark=True, fs=6.9)

    sub_w = 0.223
    a1x = mx + 0.008
    a2x = mx + mw - 0.008 - sub_w
    sub_h = 0.351

    # Module 2A-1: 3-D Layered Scene Decomposition & 1-fps Limit
    rbox(ax, a1x, b2a_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a1x + 0.006, b2a_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "3-D Layered Motion Mixing & 1-fps Limit", dark=False, fs=6.05)
    # High-impact 3-D exploded surgical layers render
    place_real_img(ax, A["ren_layered_decomp"], a1x + 0.010, b2a_y + 0.112, sub_w - 0.088, 0.202,
                   border_col=PAL["card_bd"], lw=0.75, zorder=4)
    # Clean side callout pills labeling the 3 physical motion layers
    layer_tags = [
        ("Camera SE(3)", r"Warp $W_H$", b2a_y + 0.264),
        ("Organ Drift", "6–13 px/s", b2a_y + 0.197),
        ("Tool Motion", r"Parallax $S$", b2a_y + 0.130),
    ]
    for t_top, t_sub, ly in layer_tags:
        rbox(ax, a1x + sub_w - 0.072, ly, 0.064, 0.044, fc=PAL["sub_pill"], ec=PAL["sub_pill_bd"], lw=0.65, r=0.004, zorder=5)
        ax.text(a1x + sub_w - 0.040, ly + 0.029, t_top, ha="center", va="center", fontsize=4.65, fontweight="bold", color=PAL["ink"], zorder=6)
        ax.text(a1x + sub_w - 0.040, ly + 0.011, t_sub, ha="center", va="center", fontsize=4.45, color=PAL["slate"], zorder=6)
    ax.text(a1x + sub_w / 2, b2a_y + 0.088, r"$F(x)=W_H(x)+S(x)+\varepsilon(x)$  |  Rate: $v_{\mathrm{cam}}/f_s < r_{\max}$",
            ha="center", va="center", fontsize=4.95, fontweight="bold", color=PAL["ink"], zorder=7)
    ax.text(
        a1x + sub_w / 2, b2a_y + 0.043,
        "Coherent organ drift blinds 1-fps warps <50 px (75.5% of pairs)\n"
        "All 6 canonical 1-fps camera-motion fusion routes fail on CholecT50",
        ha="center", va="center", fontsize=5.25, color=PAL["slate"], linespacing=1.32, zorder=7,
    )

    # Module 2A-2: Video-Rate Chaining (MAF-Track) — 3D multi-frustum render + empirical bar chart
    rbox(ax, a2x, b2a_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a2x + 0.006, b2a_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "Video-Rate Chaining (MAF-Track, ≥20 Hz)", dark=False, fs=6.05)
    place_real_img(ax, A["ren_scope_chain"], a2x + 0.009, b2a_y + 0.116, 0.094, 0.194,
                   border_col=PAL["card_bd"], lw=0.75, zorder=4)
    draw_regime_skill_inset(fig, [a2x + 0.121, b2a_y + 0.144, sub_w - 0.130, 0.156])
    ax.text(a2x + sub_w / 2, b2a_y + 0.088, r"Chained Homographies $H_{0\leftarrow t}$ & Inverse Tool Stabilization",
            ha="center", va="center", fontsize=4.95, fontweight="bold", color=PAL["ink"], zorder=7)
    ax.text(
        a2x + sub_w / 2, b2a_y + 0.043,
        "20-Hz chaining eliminates 1-s track loss (99.7% step acceptance)\n"
        "Stabilizes camera & tissue-frame tool paths (details in Fig. 2b1)",
        ha="center", va="center", fontsize=5.25, color=PAL["slate"], linespacing=1.32, zorder=7,
    )
    ortho_arrow(ax, a1x + sub_w + 0.002, b2a_y + 0.185, a2x - 0.002, b2a_y + 0.185, lw=1.75, ms=11.0)

    # =========================================================================
    # CENTER DIAGNOSTIC PIVOT BANNER (Strictly Vertical Straight Arrows)
    # =========================================================================
    piv_y, piv_h = 0.451, 0.032
    banner(ax, mx + 0.016, piv_y, mw - 0.032, piv_h,
           "Diagnostic Pivot: 1-fps warps fail (<50 px) & Q5 flip hazard surges 5.32×  →  Switch to Score-Space MAF",
           dark=False, fs=5.7, zorder=8)
    mid_cx = mx + mw / 2
    ortho_arrow(ax, mid_cx - 0.09, b2a_y - 0.002, mid_cx - 0.09, piv_y + piv_h + 0.002, lw=1.6, ms=9.8)
    ortho_arrow(ax, mid_cx + 0.09, b2a_y - 0.002, mid_cx + 0.09, piv_y + piv_h + 0.002, lw=1.6, ms=9.8)
    ortho_arrow(ax, mid_cx - 0.09, piv_y - 0.002, mid_cx - 0.09, 0.426, lw=1.6, ms=9.8)
    ortho_arrow(ax, mid_cx + 0.09, piv_y - 0.002, mid_cx + 0.09, 0.426, lw=1.6, ms=9.8)

    # =========================================================================
    # STAGE 2B: 1-fps Heterogeneous Multi-Backbone Score Fusion (MAF / MAF-Lite)
    # =========================================================================
    b2b_y, b2b_h = 0.012, 0.412
    rbox(ax, mx, b2b_y, mw, b2b_h, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.05, r=0.010, zorder=1)
    banner(ax, mx + 0.007, b2b_y + b2b_h - 0.041, mw - 0.014, 0.035,
           "2B. 1-fps Score-Space Fusion (MAF, MAF-Lite & MAF-Full): Diversity & Hazard Awareness",
           dark=True, fs=6.9)

    # Module 2B-1: Architectural Complementarity Principle
    rbox(ax, a1x, b2b_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a1x + 0.006, b2b_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "Cross-Family Error Decorrelation", dark=False, fs=6.05)
    fams = [
        ("Local Residual CNN", "ResNet-50 (3×3 conv)", b2b_y + 0.258),
        ("Large-Kernel ConvNet", "ConvNeXt-T (7×7 DW)", b2b_y + 0.200),
        ("Hierarchical ViT", "Swin-T (Shifted Win.)", b2b_y + 0.142),
    ]
    for fname, fdesc, fy in fams:
        rbox(ax, a1x + 0.012, fy, 0.108, 0.046, fc=PAL["sub_pill"], ec=PAL["sub_pill_bd"], lw=0.75, r=0.005, zorder=4)
        ax.text(a1x + 0.066, fy + 0.030, fname, ha="center", va="center", fontsize=5.15, color=PAL["ink"], zorder=5)
        ax.text(a1x + 0.066, fy + 0.012, fdesc, ha="center", va="center", fontsize=4.65, color=PAL["slate"], zorder=5)
        curved_arrow(ax, a1x + 0.121, fy + 0.023, a1x + 0.143, b2b_y + 0.223, rad=0.0, lw=1.0, ms=7.2, halo=False)
    rbox(ax, a1x + 0.145, b2b_y + 0.146, 0.067, 0.154, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=0.85, r=0.006, zorder=4)
    ax.text(a1x + 0.1785, b2b_y + 0.270, "43.6%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PAL["ink"], zorder=5)
    ax.text(a1x + 0.1785, b2b_y + 0.233, "Errors Unique\nto 1 Family", ha="center", va="center", fontsize=4.8, color=PAL["slate"], linespacing=1.2, zorder=5)
    ax.text(a1x + 0.1785, b2b_y + 0.184, "ρ = 0.78–0.82\nHet > Hom\n(5/5 folds)", ha="center", va="center", fontsize=4.75, color=PAL["ink"], linespacing=1.25, zorder=5)
    ax.text(a1x + sub_w / 2, b2b_y + 0.104, "MAF-Lite (M2, 45 FPS) | MAF (M3, 33 FPS) | Full (M5, 22 FPS)",
            ha="center", va="center", fontsize=4.95, fontweight="bold", color=PAL["ink"], zorder=7)
    ax.text(
        a1x + sub_w / 2, b2b_y + 0.048,
        "Exposure blur explains only 7% of Q5 drop (3-D viewpoint shift)\n"
        "Beats equal-budget (M=3) homogeneous ensembles (p ≤ 0.030)",
        ha="center", va="center", fontsize=5.25, color=PAL["slate"], linespacing=1.32, zorder=7,
    )

    # Module 2B-2: Hazard-Aware Temporal Filtering & Calibration
    rbox(ax, a2x, b2b_y + 0.009, sub_w, sub_h, zorder=2)
    banner(ax, a2x + 0.006, b2b_y + sub_h - 0.023, sub_w - 0.012, 0.026,
           "Hazard-Aware Filtering & Triplet Calibration", dark=False, fs=6.05)
    draw_hazard_gain_inset(fig, [a2x + 0.025, b2b_y + 0.138, sub_w - 0.050, 0.164])
    ax.text(a2x + sub_w / 2, b2b_y + 0.084, "MAF-Online (Causal EMA)  |  MAF-Offline (Zero-Phase bi-EMA + hCal)",
            ha="center", va="center", fontsize=4.85, fontweight="bold", color=PAL["ink"], zorder=7)
    ax.text(
        a2x + sub_w / 2, b2b_y + 0.043,
        "Motion discounting collapses Q5 transitions (-17.6 to -21.8 pp); constant/boosted\n"
        "gain avoids lag & cuts Q5 verb calibration error (ECE) by 84%",
        ha="center", va="center", fontsize=5.25, color=PAL["slate"], linespacing=1.32, zorder=7,
    )
    ortho_arrow(ax, a1x + sub_w + 0.002, b2b_y + 0.185, a2x - 0.002, b2b_y + 0.185, lw=1.75, ms=11.0)

    # =========================================================================
    # STAGE 3: Unified Surgical Outputs
    # =========================================================================
    rbox(ax, rx, y0, rw, h_col, fc=PAL["stage_bg"], ec=PAL["stage_bd"], lw=1.05, r=0.010, zorder=1)
    banner(ax, rx + 0.006, y0 + h_col - 0.041, rw - 0.012, 0.035, "3. Unified Outputs", dark=True, fs=7.1)

    # Card 3A: MAF-Track Stabilized Camera & Tool Paths
    rbox(ax, rx + 0.006, c1a_y, rw - 0.012, c1_h, zorder=2)
    banner(ax, rx + 0.010, c1a_y + c1_h - 0.032, rw - 0.020, 0.026,
           "MAF-Track: Stabilized Paths", dark=False, fs=6.15)
    place_real_img(ax, A["sm_mask"], rx + 0.012, c1a_y + 0.098, rw - 0.024, 0.138, zorder=4)
    ig_r, ic_r, ir_r = A["sm_clip"]["inst_gt_xy"], A["sm_clip"]["inst_sp20_xy"], A["sm_clip"]["inst_raw_xy"]
    all_xy = np.vstack([ig_r, ic_r, ir_r])
    xmin_p, ymin_p = all_xy.min(axis=0)
    xmax_p, ymax_p = all_xy.max(axis=0)
    span_x, span_y = max(float(xmax_p - xmin_p), 1.0), max(float(ymax_p - ymin_p), 1.0)
    def _map_xy(arr):
        return (rx + 0.026 + (arr[:, 0] - xmin_p) / span_x * (rw - 0.052),
                c1a_y + 0.224 - (arr[:, 1] - ymin_p) / span_y * 0.112)
    for arr, ls_k, lw_k, col_k, z_k in [
        (ir_r, ":", 1.25, "#FFFFFF", 6), (ig_r, "-", 1.75, "#E0B04F", 7), (ic_r, "--", 1.35, "#7FB3BC", 8)
    ]:
        xp, yp = _map_xy(arr)
        ax.plot(xp, yp, ls=ls_k, lw=lw_k, color=col_k, zorder=z_k)
    ax.text(
        rx + rw / 2, c1a_y + 0.049,
        "StereoMIS 5-s Camera ATE Cut 60.1%\n"
        "Tool Tip/Centroid ATE Cut 31.3–38.5%\n"
        "SimTraj 6-Action Acc.: 83.3–94.4%",
        ha="center", va="center", fontsize=5.5, color=PAL["ink"], linespacing=1.33, zorder=5,
    )

    # Card 3B: MAF Surgical Instrument Recognition
    rbox(ax, rx + 0.006, c1b_y, rw - 0.012, c1_h, zorder=2)
    banner(ax, rx + 0.010, c1b_y + c1_h - 0.032, rw - 0.020, 0.026,
           "MAF: Instrument Recognition", dark=False, fs=6.15)
    place_real_img(ax, A["ch_alt"], rx + 0.012, c1b_y + 0.098, 0.092, 0.138, zorder=4)
    tools_demo = [("MAF-Online", 0.88), ("MAF-Offline", 0.87), ("1-f ResNet-50", 0.15)]
    for ti, (tn, tv) in enumerate(tools_demo):
        by = c1b_y + 0.206 - ti * 0.043
        ax.text(rx + 0.151, by + 0.013, f"{tn}: {tv:.2f}", ha="center", va="center",
                fontsize=4.9, color=PAL["ink"], zorder=5)
        rbox(ax, rx + 0.109, by - 0.006, 0.085, 0.011, fc="#EEF0F1", ec="none", r=0.002, zorder=4)
        rbox(ax, rx + 0.109, by - 0.006, 0.085 * tv, 0.011, fc="#6F9AA3" if ti < 2 else "#CBD5E1", ec="none", r=0.002, zorder=5)
    ax.text(
        rx + rw / 2, c1b_y + 0.049,
        "Removes 57% of Q5 Single-Frame Error\n"
        "CholecT50: 95.4% Online / 96.0% Offline\n"
        "CholecT45: 96.6% AP (21.9–45.0 FPS)",
        ha="center", va="center", fontsize=5.5, color=PAL["ink"], linespacing=1.33, zorder=5,
    )

    # Card 3C: MAF / MAF-Lite Action & Triplet SOTA
    rbox(ax, rx + 0.006, c1c_y, rw - 0.012, c1_h, zorder=2)
    banner(ax, rx + 0.010, c1c_y + c1_h - 0.032, rw - 0.020, 0.026,
           "MAF / Lite: Action & Triplet SOTA", dark=False, fs=6.15)
    place_real_img(ax, A["ch_curr"], rx + 0.012, c1c_y + 0.098, 0.092, 0.138, zorder=4)
    acts_demo = [("Coagulate (V)", 0.87), ("Triplet (IVT)", 0.81), ("1-f R50 (V)", 0.06)]
    for ti, (tn, tv) in enumerate(acts_demo):
        by = c1c_y + 0.206 - ti * 0.043
        ax.text(rx + 0.151, by + 0.013, f"{tn}: {tv:.2f}", ha="center", va="center",
                fontsize=4.9, color=PAL["ink"], zorder=5)
        rbox(ax, rx + 0.109, by - 0.006, 0.085, 0.011, fc="#EEF0F1", ec="none", r=0.002, zorder=4)
        rbox(ax, rx + 0.109, by - 0.006, 0.085 * tv, 0.011, fc="#6F9AA3" if ti < 2 else "#CBD5E1", ec="none", r=0.002, zorder=5)
    ax.text(
        rx + rw / 2, c1c_y + 0.049,
        "10 Action Verbs, IV/IT & 100 Triplets\n"
        "Verb AP: 72.1% (T50) / 73.3% (T45)\n"
        "Triplet AP: 40.4% (T50) / 41.7% (T45)",
        ha="center", va="center", fontsize=5.5, color=PAL["ink"], linespacing=1.33, zorder=5,
    )

    # Purely Straight Horizontal Inter-Stage Arrows (Zero Bends, Mirror Symmetric)
    xL0, xL1 = lx + lw + 0.002, mx - 0.002
    y_2a_mid = b2a_y + b2a_h / 2.0
    y_2b_mid = b2b_y + b2b_h / 2.0
    ortho_arrow(ax, xL0, y_2a_mid, xL1, y_2a_mid, lw=2.0, ms=12.5)
    ortho_arrow(ax, xL0, y_2b_mid, xL1, y_2b_mid, lw=2.0, ms=12.5)

    xR0, xR1 = mx + mw + 0.002, rx - 0.002
    ortho_arrow(ax, xR0, y_2a_mid, xR1, y_2a_mid, lw=2.0, ms=12.5)
    ortho_arrow(ax, xR0, y_2b_mid, xR1, y_2b_mid, lw=2.0, ms=12.5)

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.025, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
