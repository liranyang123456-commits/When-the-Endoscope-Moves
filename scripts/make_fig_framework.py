"""Upgraded Formula-Free Overall Framework Figure (Multi-Stage 3D Renders + Real Visuals).

Combines 7 scientific 3D renders (from raw_render_insets.png and raw_render_insets_v2.png)
with real laparoscopic frame/flow thumbnails and concise architectural labels (zero formulas)
to present the complete end-to-end story:
  1. Moving Endoscope Inputs & Three Complementary Evidence Domains
     (Clinical CholecT50/T45, Robotic StereoMIS da Vinci Xi, Calibrated 2.5-D Simulator)
  2A. Geometric Identifiability & Video-Rate Trajectory Stabilization Branch
     (2.5-D Still-Set vs. Organ-Drift Decomposition -> 20-Hz Chained Camera & Tool Trajectories)
  2B. Heterogeneous Multi-Backbone & Hazard-Aware Temporal Fusion Branch
     (Parallel CNN/ConvNet/ViT Encoders -> Zero-Phase / Causal Hazard-Aware Score Filtering)
  3. Unified Surgical Recognition & Trajectory Understanding Outputs
     (Instruments, Fine-Grained Surgical Actions & Triplets, Stabilized Tool-Tip Paths)

Outputs: paper/figs/fig_framework.pdf and paper/figs/fig_framework.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RAW1 = ROOT / "paper/figs/raw_render_insets.png"
RAW2 = ROOT / "paper/figs/raw_render_insets_v2.png"
AG_NPZ = ROOT / "results/fusion_and_hazard/action_gallery.npz"
OUT_PDF = ROOT / "paper/figs/fig_framework.pdf"
OUT_PNG = ROOT / "paper/figs/fig_framework.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#0f2942"
C_ORANGE = "#d95f18"
C_ORANGE_BG = "#fff6f0"
C_ORANGE_BD = "#f3b893"
C_BLUE = "#1d68c4"
C_BLUE_BG = "#f0f6ff"
C_BLUE_BD = "#93bef2"
C_VIOLET = "#5b21b6"
C_VIOLET_BG = "#f6f2ff"
C_VIOLET_BD = "#c4b0f7"
C_TEAL = "#0a7c66"
C_TEAL_BG = "#eefaf6"
C_TEAL_BD = "#88d4c3"
C_INK = "#0f172a"
C_SLATE = "#475569"
C_BORDER = "#cbd5e1"


def trim_white(sub: np.ndarray, thr: int = 247, pad: int = 8) -> np.ndarray:
    non_w = np.any(sub < thr, axis=2)
    ys, xs = np.where(non_w)
    if len(ys) == 0:
        return sub
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(sub.shape[0], int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(sub.shape[1], int(xs.max()) + pad)
    return sub[y0:y1, x0:x1]


def load_renders():
    im1 = np.asarray(Image.open(RAW1).convert("RGB"))
    W1 = im1.shape[1]
    r1_scope = trim_white(im1[:, :int(W1 * 0.325)])
    r1_chain = trim_white(im1[:, int(W1 * 0.33):int(W1 * 0.665)])
    r1_3bb = trim_white(im1[:, int(W1 * 0.67):])

    im2 = np.asarray(Image.open(RAW2).convert("RGB"))
    H2, W2 = im2.shape[:2]
    r2_robot = trim_white(im2[:int(H2 * 0.50), :int(W2 * 0.50)])
    r2_layers = trim_white(im2[:int(H2 * 0.50), int(W2 * 0.50):])
    r2_prism = trim_white(im2[int(H2 * 0.50):, :int(W2 * 0.48)])
    r2_outputs = trim_white(im2[int(H2 * 0.50):, int(W2 * 0.48):])
    return {
        "scope": r1_scope,
        "chain": r1_chain,
        "backbones": r1_3bb,
        "robot": r2_robot,
        "layers": r2_layers,
        "prism": r2_prism,
        "outputs": r2_outputs,
    }


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.010, zorder=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0015,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def pill(ax, x, y, w, h, text, fc, tc="white", fs=7.4, zorder=4):
    rbox(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=0.007, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold", zorder=zorder + 1)


def arr(ax, x0, y0, x1, y1, color=C_NAVY, lw=1.45, rad=0.0, ls="-", zorder=7):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.2,head_width=3.0",
                        connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(a)


def place_img(ax, img_arr, x, y, w, h, fig_aspect, zorder=3, cover=False):
    ih, iw = img_arr.shape[:2]
    box_aspect = (w * fig_aspect) / h
    img_aspect = iw / ih
    if cover:
        ax.imshow(img_arr, extent=[x, x + w, y, y + h], aspect="auto", interpolation="lanczos", zorder=zorder)
        return
    if img_aspect > box_aspect:
        dw, dh = w, (w * fig_aspect) / img_aspect
    else:
        dh, dw = h, (h * img_aspect) / fig_aspect
    cx, cy = x + w / 2, y + h / 2
    ax.imshow(img_arr, extent=[cx - dw / 2, cx + dw / 2, cy - dh / 2, cy + dh / 2],
              aspect="auto", interpolation="lanczos", zorder=zorder)


def build():
    R = load_renders()
    ag = np.load(AG_NPZ, allow_pickle=True)
    real_rgb = ag["imgs_curr"][1]
    real_flow = ag["flow_rgbs"][1]

    fw, fh = 13.0, 6.2
    asp = fw / fh
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Top Title Banner
    ax.text(
        0.5, 0.968,
        "Unified Framework for Endoscopic Ego-Motion Identifiability, Trajectory Stabilization, and Surgical Instrument & Action Recognition",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_NAVY,
    )
    ax.plot([0.012, 0.988], [0.942, 0.942], color=C_BORDER, lw=0.8)

    # =========================================================================
    # COLUMN 1: Multi-Source Surgical Inputs & Motion Challenge (x: 0.012..0.222)
    # =========================================================================
    lx, lw = 0.012, 0.210
    rbox(ax, lx, 0.030, lw, 0.896, fc=C_ORANGE_BG, ec=C_ORANGE_BD, lw=1.1, r=0.013, zorder=1)
    pill(ax, lx + 0.007, 0.874, lw - 0.014, 0.042, "1. Multi-Source Inputs & Challenge", fc=C_ORANGE, fs=7.3)

    # Card 1A: Moving Clinical Laparoscope (CholecT50 & CholecT45)
    rbox(ax, lx + 0.007, 0.592, lw - 0.014, 0.268, fc="white", ec=C_ORANGE_BD, lw=0.85, zorder=2)
    place_img(ax, R["scope"], lx + 0.012, 0.658, 0.095, 0.192, asp, zorder=3)
    place_img(ax, real_rgb, lx + 0.112, 0.758, 0.096, 0.088, asp, zorder=3, cover=True)
    place_img(ax, real_flow, lx + 0.112, 0.660, 0.096, 0.088, asp, zorder=3, cover=True)
    ax.text(lx + lw / 2, 0.635, "Clinical Video (CholecT50 / T45)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_ORANGE, zorder=4)
    ax.text(lx + lw / 2, 0.608, "50 surgeries (1 fps): camera, organ & tool mix",
            ha="center", va="center", fontsize=5.85, color=C_SLATE, zorder=4)

    # Card 1B: Robotic Stereo Kinematics (StereoMIS)
    rbox(ax, lx + 0.007, 0.316, lw - 0.014, 0.262, fc="white", ec=C_ORANGE_BD, lw=0.85, zorder=2)
    place_img(ax, R["robot"], lx + 0.014, 0.382, lw - 0.028, 0.188, asp, zorder=3)
    ax.text(lx + lw / 2, 0.358, "Robotic Kinematics (StereoMIS)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_ORANGE, zorder=4)
    ax.text(lx + lw / 2, 0.331, "da Vinci Xi 6-DoF pose, stereo depth & masks",
            ha="center", va="center", fontsize=5.85, color=C_SLATE, zorder=4)

    # Card 1C: Calibrated 2.5-D Surgical Simulator & SimTraj-Bench (actual simulator renders)
    rbox(ax, lx + 0.007, 0.042, lw - 0.014, 0.260, fc="white", ec=C_ORANGE_BD, lw=0.85, zorder=2)
    sim_f_p = ROOT / "paper/figs/_sim_frame_thumb.png"
    sim_m_p = ROOT / "paper/figs/_sim_mask_thumb.png"
    if sim_f_p.exists() and sim_m_p.exists():
        sf_im = np.asarray(Image.open(sim_f_p).convert("RGB"))
        sm_im = np.asarray(Image.open(sim_m_p).convert("RGB"))
        place_img(ax, sf_im, lx + 0.013, 0.118, 0.094, 0.168, asp, zorder=3)
        place_img(ax, sm_im, lx + 0.113, 0.118, 0.094, 0.168, asp, zorder=3)
    else:
        place_img(ax, R["layers"], lx + 0.014, 0.108, lw - 0.028, 0.186, asp, zorder=3)
    ax.text(lx + lw / 2, 0.084, "2.5-D Simulator & SimTraj-Bench",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_ORANGE, zorder=4)
    ax.text(lx + lw / 2, 0.057, "Exact still masks, organ drift & 6 motion classes",
            ha="center", va="center", fontsize=5.85, color=C_SLATE, zorder=4)

    # =========================================================================
    # CENTER-TOP BRANCH 2A: Geometric Identifiability & Trajectory Stabilization
    # =========================================================================
    mx, mw = 0.244, 0.512
    rbox(ax, mx, 0.502, mw, 0.424, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.1, r=0.013, zorder=1)
    pill(ax, mx + 0.008, 0.874, mw - 0.016, 0.042,
         "2A. Geometric Identifiability Diagnosis & Video-Rate Trajectory Stabilization", fc=C_BLUE, fs=7.3)

    # Module A1: Still-Set vs. Coherent Organ Drift Identifiability
    a1x, a1w = mx + 0.009, 0.240
    rbox(ax, a1x, 0.518, a1w, 0.342, fc="white", ec=C_BLUE_BD, lw=0.9, zorder=2)
    ax.text(a1x + a1w / 2, 0.840, "Camera Identifiability & 1-fps Audit",
            ha="center", va="center", fontsize=6.85, fontweight="bold", color=C_BLUE, zorder=4)
    place_img(ax, R["layers"], a1x + 0.012, 0.652, a1w - 0.024, 0.172, asp, zorder=3)
    ax.text(
        a1x + 0.010, 0.585,
        "• Rigid support & velocity-dominance bounds\n"
        "• 1-s direct warps fail below 50 px (organ drift)\n"
        "• 6 canonical 1-fps motion-fusion routes audited",
        ha="left", va="center", fontsize=5.95, color=C_INK, linespacing=1.38, zorder=4,
    )

    # Module A2: 20-Hz Homography Chaining & Instrument Trajectory Recovery
    a2x, a2w = mx + 0.263, 0.240
    rbox(ax, a2x, 0.518, a2w, 0.342, fc="white", ec=C_BLUE_BD, lw=0.9, zorder=2)
    ax.text(a2x + a2w / 2, 0.840, "20-Hz Chaining & Tool Path Recovery",
            ha="center", va="center", fontsize=6.85, fontweight="bold", color=C_BLUE, zorder=4)
    place_img(ax, R["chain"], a2x + 0.012, 0.652, a2w - 0.024, 0.172, asp, zorder=3)
    ax.text(
        a2x + 0.010, 0.585,
        "• Video-rate sparse warp chaining (no deep flow)\n"
        "• Reconstructs continuous 5-s camera trajectories\n"
        "• Inverse warp stabilizes tissue-frame tool paths",
        ha="left", va="center", fontsize=5.95, color=C_INK, linespacing=1.38, zorder=4,
    )
    arr(ax, a1x + a1w + 0.002, 0.695, a2x - 0.002, 0.695, color=C_BLUE, lw=1.4)

    # Diagnostic insight callout bridging Branch 2A -> Branch 2B
    pill(ax, mx + 0.048, 0.468, 0.416, 0.026,
         "Diagnostic Finding: Avoid fragile 1-fps warps & motion discounting  |  Fuse in score space",
         fc="#334155", tc="white", fs=5.9, zorder=8)
    arr(ax, mx + 0.256, 0.502, mx + 0.256, 0.456, color="#334155", lw=1.2, zorder=6)

    # =========================================================================
    # CENTER-BOTTOM BRANCH 2B: Multi-Backbone & Hazard-Aware Temporal Fusion
    # =========================================================================
    rbox(ax, mx, 0.030, mw, 0.426, fc=C_VIOLET_BG, ec=C_VIOLET_BD, lw=1.1, r=0.013, zorder=1)
    pill(ax, mx + 0.008, 0.404, mw - 0.016, 0.042,
         "2B. Heterogeneous Multi-Backbone & Hazard-Aware Temporal Fusion", fc=C_VIOLET, fs=7.3)

    # Module B1: Heterogeneous Visual Backbones (CNN + ConvNeXt + Swin-T)
    b1x, b1w = mx + 0.009, 0.240
    rbox(ax, b1x, 0.046, b1w, 0.344, fc="white", ec=C_VIOLET_BD, lw=0.9, zorder=2)
    ax.text(b1x + b1w / 2, 0.370, "Complementary Visual Backbones",
            ha="center", va="center", fontsize=6.85, fontweight="bold", color=C_VIOLET, zorder=4)
    place_img(ax, R["backbones"], b1x + 0.015, 0.180, b1w - 0.030, 0.175, asp, zorder=3)
    ax.text(
        b1x + 0.010, 0.112,
        "• ResNet-50 + ConvNeXt-Tiny + Swin-Tiny\n"
        "• Decorrelated errors under fast 3-D viewpoint shift\n"
        "• Parallel Instrument, Verb, Target & Triplet heads",
        ha="left", va="center", fontsize=5.95, color=C_INK, linespacing=1.38, zorder=4,
    )

    # Module B2: Hazard-Aware Temporal Filtering & Relational Calibration
    b2x, b2w = mx + 0.263, 0.240
    rbox(ax, b2x, 0.046, b2w, 0.344, fc="white", ec=C_VIOLET_BD, lw=0.9, zorder=2)
    ax.text(b2x + b2w / 2, 0.370, "Hazard-Aware Filtering & Calibration",
            ha="center", va="center", fontsize=6.85, fontweight="bold", color=C_VIOLET, zorder=4)
    place_img(ax, R["prism"], b2x + 0.012, 0.182, b2w - 0.024, 0.172, asp, zorder=3)
    ax.text(
        b2x + 0.010, 0.112,
        "• Constant gain avoids 5.3x motion-transition lag\n"
        "• Online causal EMA & offline zero-phase bi-EMA\n"
        "• Hierarchical calibration & RTAD relational blend",
        ha="left", va="center", fontsize=5.95, color=C_INK, linespacing=1.38, zorder=4,
    )
    arr(ax, b1x + b1w + 0.002, 0.222, b2x - 0.002, 0.222, color=C_VIOLET, lw=1.4)

    # =========================================================================
    # COLUMN 3: Unified Surgical Intelligence Outputs (x: 0.778..0.988)
    # =========================================================================
    rx, rw = 0.778, 0.210
    rbox(ax, rx, 0.030, rw, 0.896, fc=C_TEAL_BG, ec=C_TEAL_BD, lw=1.1, r=0.013, zorder=1)
    pill(ax, rx + 0.007, 0.874, rw - 0.014, 0.042, "3. Unified Surgical Outputs", fc=C_TEAL, fs=7.3)

    # Visual Hero Render at top of Column 3
    rbox(ax, rx + 0.007, 0.576, rw - 0.014, 0.284, fc="white", ec=C_TEAL_BD, lw=0.9, zorder=2)
    place_img(ax, R["outputs"], rx + 0.012, 0.625, rw - 0.024, 0.226, asp, zorder=3)
    ax.text(rx + rw / 2, 0.598, "Tools • Action Triplets • Trajectories",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_TEAL, zorder=4)

    out_cards = [
        ("Stabilized Camera & Tool Paths",
         "• 5-s StereoMIS camera ATE cut 60.1%\n"
         "• Ego-compensated tool tip & centroid\n"
         "• SimTraj 6-action acc.: 50% -> 93.3%", C_BLUE, 0.402),
        ("Surgical Instrument Recognition",
         "• High-motion Q5 drop fully recovered\n"
         "• CholecT50: 95.4% online / 96.0% offline\n"
         "• CholecT45: 96.5% AP (33.3 FPS A100)", C_VIOLET, 0.222),
        ("Surgical Action & Triplet SOTA",
         "• 10 verbs, IV/IT pairs & 100 triplets\n"
         "• Verb AP: 72.1% (T50) / 73.3% (T45)\n"
         "• Triplet AP: 41.0% on CholecT45", C_TEAL, 0.042),
    ]
    for ct, cd, cc, cy in out_cards:
        rbox(ax, rx + 0.007, cy, rw - 0.014, 0.166, fc="white", ec=C_BORDER, lw=0.85, zorder=2)
        pill(ax, rx + 0.012, cy + 0.128, rw - 0.024, 0.030, ct, fc=cc, fs=6.35)
        ax.text(rx + 0.014, cy + 0.064, cd, ha="left", va="center",
                fontsize=5.9, color=C_INK, linespacing=1.38, zorder=4)

    # Inter-column arrows
    arr(ax, lx + lw + 0.002, 0.720, mx - 0.002, 0.720, color=C_ORANGE, lw=1.5)
    arr(ax, lx + lw + 0.002, 0.445, mx - 0.002, 0.640, color=C_ORANGE, lw=1.4, rad=-0.10)
    arr(ax, lx + lw + 0.002, 0.175, mx - 0.002, 0.580, color=C_ORANGE, lw=1.3, rad=-0.15)
    arr(ax, lx + lw + 0.002, 0.660, mx - 0.002, 0.260, color=C_VIOLET, lw=1.45, rad=0.12)

    arr(ax, mx + mw + 0.002, 0.695, rx - 0.002, 0.710, color=C_BLUE, lw=1.5)
    arr(ax, mx + mw + 0.002, 0.650, rx - 0.002, 0.485, color=C_BLUE, lw=1.4, rad=-0.08)
    arr(ax, mx + mw + 0.002, 0.250, rx - 0.002, 0.305, color=C_VIOLET, lw=1.5)
    arr(ax, mx + mw + 0.002, 0.190, rx - 0.002, 0.125, color=C_TEAL, lw=1.5)

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
