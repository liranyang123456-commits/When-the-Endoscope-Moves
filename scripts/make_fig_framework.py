"""Formula-Free Overall System Framework Figure (3D Render Insets + Clean Pipeline Flow).

Produces a zero-equation, publication-grade system overview for Information Fusion,
illustrating the end-to-end closed loop from laparoscopic video acquisition through
motion/trajectory identifiability and heterogeneous multi-backbone temporal fusion
to surgical instrument, action/triplet, and stabilized trajectory outputs.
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
RAW_IMG = ROOT / "paper/figs/raw_render_insets.png"
OUT_PDF = ROOT / "paper/figs/fig_framework.pdf"
OUT_PNG = ROOT / "paper/figs/fig_framework.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#102a43"
C_BLUE = "#1d6fd6"
C_BLUE_BG = "#f0f6fe"
C_BLUE_BD = "#93c0f5"
C_ORANGE = "#d95f18"
C_ORANGE_BG = "#fff5ee"
C_ORANGE_BD = "#f4b58d"
C_TEAL = "#0b8770"
C_TEAL_BG = "#edf9f6"
C_TEAL_BD = "#84d4c2"
C_VIOLET = "#6327c7"
C_VIOLET_BG = "#f5f0fe"
C_VIOLET_BD = "#c1a4f7"
C_SLATE = "#475569"
C_INK = "#111827"
C_BORDER = "#cbd5e1"
C_LIGHT = "#f8fafc"


def crop_three_insets(path: Path) -> list[np.ndarray]:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    _, W, _ = arr.shape
    slices = [(0, int(W * 0.325)), (int(W * 0.33), int(W * 0.665)), (int(W * 0.67), W)]
    crops = []
    for x0, x1 in slices:
        sub = arr[:, x0:x1]
        non_white = np.any(sub < 248, axis=2)
        ys, xs = np.where(non_white)
        if len(ys) > 0:
            pad = 10
            sub = sub[max(0, int(ys.min()) - pad):min(sub.shape[0], int(ys.max()) + pad),
                      max(0, int(xs.min()) - pad):min(sub.shape[1], int(xs.max()) + pad)]
        crops.append(sub)
    return crops


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.011, zorder=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.002,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def pill(ax, x, y, w, h, text, fc, tc="white", fs=7.8, zorder=4):
    rbox(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=0.008, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold", zorder=zorder + 1)


def arr(ax, x0, y0, x1, y1, color=C_NAVY, lw=1.5, rad=0.0, ls="-", zorder=6):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.5,head_width=3.2",
                        connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(a)


def place_img(ax, img_arr, x, y, w, h, fig_aspect, zorder=3):
    ih, iw = img_arr.shape[:2]
    box_aspect = (w * fig_aspect) / h
    img_aspect = iw / ih
    if img_aspect > box_aspect:
        dw, dh = w, (w * fig_aspect) / img_aspect
    else:
        dh, dw = h, (h * img_aspect) / fig_aspect
    cx, cy = x + w / 2, y + h / 2
    ax.imshow(img_arr, extent=[cx - dw / 2, cx + dw / 2, cy - dh / 2, cy + dh / 2],
              aspect="auto", interpolation="lanczos", zorder=zorder)


def build():
    insets = crop_three_insets(RAW_IMG)
    fw, fh = 12.0, 5.5
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title bar
    ax.text(0.5, 0.966,
            "Endoscopic Ego-Motion Identifiability, Trajectory Stabilization, and Multi-Backbone Surgical Recognition Framework",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_NAVY)
    ax.plot([0.015, 0.985], [0.938, 0.938], color=C_BORDER, lw=0.8)

    # -------------------------------------------------------------------------
    # LEFT COLUMN: Multi-Source Surgical Inputs & Clinical Problem
    # -------------------------------------------------------------------------
    lx, lw = 0.015, 0.215
    rbox(ax, lx, 0.045, lw, 0.870, fc=C_ORANGE_BG, ec=C_ORANGE_BD, lw=1.1, r=0.014, zorder=1)
    pill(ax, lx + 0.008, 0.862, lw - 0.016, 0.044, "1. Input Video & Problem", fc=C_ORANGE, fs=7.6)

    rbox(ax, lx + 0.008, 0.505, lw - 0.016, 0.340, fc="white", ec=C_ORANGE_BD, lw=0.9, zorder=2)
    place_img(ax, insets[0], lx + 0.014, 0.555, lw - 0.028, 0.280, fw / fh, zorder=3)
    ax.text(lx + lw / 2, 0.528, "Moving Endoscope View",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=4)

    # Three evidence domains stacked cleanly
    domains = [
        ("Clinical Benchmark", "CholecT50 & CholecT45 (1 fps)\nInstruments, Actions, Triplets"),
        ("Robotic Kinematics", "StereoMIS da Vinci Xi (20–60 Hz)\nCamera Pose, Depth & Tool Masks"),
        ("Controlled Simulator", "Calibrated 2.5-D Surgical Scenes\nExact Still Regions & Tool Paths"),
    ]
    dy = 0.365
    for title, desc in domains:
        rbox(ax, lx + 0.008, dy, lw - 0.016, 0.118, fc="white", ec=C_BORDER, lw=0.8, zorder=2)
        ax.text(lx + 0.016, dy + 0.092, title, ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_ORANGE, zorder=4)
        ax.text(lx + 0.016, dy + 0.042, desc, ha="left", va="center", fontsize=6.15, color=C_SLATE, linespacing=1.32, zorder=4)
        dy -= 0.132

    # -------------------------------------------------------------------------
    # CENTER-TOP BRANCH A: Geometric Identifiability & Trajectory Recovery
    # -------------------------------------------------------------------------
    mx, mw = 0.258, 0.485
    rbox(ax, mx, 0.500, mw, 0.415, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.1, r=0.014, zorder=1)
    pill(ax, mx + 0.008, 0.862, mw - 0.016, 0.044,
         "2A. Camera Identifiability Audit & Stabilized Trajectory Recovery Branch", fc=C_BLUE, fs=7.6)

    # Visual inset on left of Branch A
    rbox(ax, mx + 0.010, 0.520, 0.165, 0.325, fc="white", ec=C_BLUE_BD, lw=0.9, zorder=2)
    place_img(ax, insets[1], mx + 0.015, 0.575, 0.155, 0.260, fw / fh, zorder=3)
    ax.text(mx + 0.0925, 0.545, "Video-Rate Camera\nWarp Chaining",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_INK, linespacing=1.25, zorder=4)

    # Three pipeline cards inside Branch A
    a_cards = [
        (mx + 0.192, 0.700, 0.282, 0.145, "Geometric Identifiability Diagnosis",
         "• Separates rigid background support from coherent organ drift\n"
         "• Shows 1-fps direct warps fail under slow-to-moderate motion\n"
         "• Audits 6 canonical 1-fps motion-fusion routes vs. controls"),
        (mx + 0.192, 0.520, 0.282, 0.155, "20-Hz Chaining & Instrument Trajectory Stabilization",
         "• Chains classical sparse warps at video rate without deep flow\n"
         "• Reconstructs continuous 5-s endoscopic camera trajectories\n"
         "• Inverts camera ego-motion to recover tissue-frame tool paths"),
    ]
    for bx, by, bw, bh, bt, bd in a_cards:
        rbox(ax, bx, by, bw, bh, fc="white", ec=C_BORDER, lw=0.85, zorder=2)
        ax.text(bx + 0.009, by + bh - 0.024, bt, ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_BLUE, zorder=4)
        ax.text(bx + 0.009, by + (bh - 0.036) / 2, bd, ha="left", va="center", fontsize=6.25, color=C_INK, linespacing=1.42, zorder=4)
    arr(ax, mx + 0.175, 0.770, mx + 0.190, 0.770, color=C_BLUE, lw=1.3)
    arr(ax, mx + 0.175, 0.595, mx + 0.190, 0.595, color=C_BLUE, lw=1.3)

    # -------------------------------------------------------------------------
    # CENTER-BOTTOM BRANCH B: Multi-Backbone Recognition & Hazard-Aware Fusion
    # -------------------------------------------------------------------------
    rbox(ax, mx, 0.045, mw, 0.430, fc=C_VIOLET_BG, ec=C_VIOLET_BD, lw=1.1, r=0.014, zorder=1)
    pill(ax, mx + 0.008, 0.422, mw - 0.016, 0.044,
         "2B. Heterogeneous Multi-Backbone & Hazard-Aware Temporal Fusion Branch", fc=C_VIOLET, fs=7.6)

    # Visual inset on left of Branch B
    rbox(ax, mx + 0.010, 0.065, 0.165, 0.340, fc="white", ec=C_VIOLET_BD, lw=0.9, zorder=2)
    place_img(ax, insets[2], mx + 0.015, 0.125, 0.155, 0.270, fw / fh, zorder=3)
    ax.text(mx + 0.0925, 0.092, "CNN + ConvNet + ViT\nTemporal Score Fusion",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_INK, linespacing=1.25, zorder=4)

    # Three horizontal modules in Branch B
    b_cards = [
        (mx + 0.192, 0.250, 0.282, 0.155, "Cross-Architecture Visual Encoders & Multi-Task Heads",
         "• Parallel ResNet-50, ConvNeXt-Tiny, and Swin-Tiny backbones\n"
         "• Complementary error patterns under rapid viewpoint shifts\n"
         "• Jointly predict Instruments, Action Verbs, Targets & Triplets"),
        (mx + 0.192, 0.065, 0.282, 0.160, "Hazard-Aware Temporal Filtering & Relational Calibration",
         "• Constant-gain filtering avoids transition lag during motion\n"
         "• Online causal streaming mode & offline zero-phase bi-EMA\n"
         "• Leak-free hierarchical calibration aligns components & triplets"),
    ]
    for bx, by, bw, bh, bt, bd in b_cards:
        rbox(ax, bx, by, bw, bh, fc="white", ec=C_BORDER, lw=0.85, zorder=2)
        ax.text(bx + 0.009, by + bh - 0.024, bt, ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_VIOLET, zorder=4)
        ax.text(bx + 0.009, by + (bh - 0.036) / 2, bd, ha="left", va="center", fontsize=6.25, color=C_INK, linespacing=1.42, zorder=4)
    arr(ax, mx + 0.175, 0.325, mx + 0.190, 0.325, color=C_VIOLET, lw=1.3)
    arr(ax, mx + 0.175, 0.145, mx + 0.190, 0.145, color=C_VIOLET, lw=1.3)
    arr(ax, mx + 0.333, 0.250, mx + 0.333, 0.227, color=C_VIOLET, lw=1.3)

    # -------------------------------------------------------------------------
    # RIGHT COLUMN: Unified Surgical Understanding Outputs
    # -------------------------------------------------------------------------
    rx, rw = 0.770, 0.215
    rbox(ax, rx, 0.045, rw, 0.870, fc=C_TEAL_BG, ec=C_TEAL_BD, lw=1.1, r=0.014, zorder=1)
    pill(ax, rx + 0.008, 0.862, rw - 0.016, 0.044, "3. Unified Clinical Outputs", fc=C_TEAL, fs=7.6)

    outputs = [
        ("Stabilized Motion & Trajectories",
         "• Continuous camera trajectories\n• Ego-compensated tool tip paths\n• Action-policy shortcut removal\n• Verified on StereoMIS & SimTraj",
         C_BLUE),
        ("Surgical Instrument Recognition",
         "• High-motion failure repaired\n• Strict online causal streaming\n• Offline zero-phase whole-video\n• Surpasses diffusion SOTA",
         C_VIOLET),
        ("Action Verb & Triplet Recognition",
         "• 10 surgical verbs & 100 triplets\n• Pairwise tool-verb & tool-target\n• Per-verb high-motion recovery\n• Evaluated on CholecT50 & T45",
         C_TEAL),
        ("Evidence-Backed Design Rules",
         "• Use video-rate chaining for pose\n• Avoid 1-fps motion discounting\n• Fuse diverse visual backbones\n• 11 benchmark audit safeguards",
         C_NAVY),
    ]
    oy = 0.655
    for title, desc, col in outputs:
        rbox(ax, rx + 0.008, oy, rw - 0.016, 0.185, fc="white", ec=C_BORDER, lw=0.85, zorder=2)
        rbox(ax, rx + 0.008, oy + 0.150, rw - 0.016, 0.035, fc=col, ec="none", lw=0, r=0.006, zorder=3)
        ax.text(rx + rw / 2, oy + 0.1675, title, ha="center", va="center",
                fontsize=6.65, fontweight="bold", color="white", zorder=4)
        ax.text(rx + 0.016, oy + 0.074, desc, ha="left", va="center",
                fontsize=6.15, color=C_INK, linespacing=1.42, zorder=4)
        oy -= 0.200

    # Main connecting arrows between columns
    arr(ax, lx + lw + 0.002, 0.68, mx - 0.003, 0.70, color=C_NAVY, lw=1.8)
    arr(ax, lx + lw + 0.002, 0.30, mx - 0.003, 0.26, color=C_NAVY, lw=1.8)
    arr(ax, mx + mw + 0.002, 0.72, rx - 0.003, 0.74, color=C_BLUE, lw=1.8)
    arr(ax, mx + mw + 0.002, 0.32, rx - 0.003, 0.44, color=C_VIOLET, lw=1.8)
    arr(ax, mx + mw + 0.002, 0.16, rx - 0.003, 0.24, color=C_TEAL, lw=1.8)
    # Feedback / design guidance arrow from Branch A to Branch B
    arr(ax, mx + 0.333, 0.498, mx + 0.333, 0.477, color=C_ORANGE, lw=1.5, ls="--")
    ax.text(mx + 0.343, 0.487, "Informs fusion design (no 1-fps motion gating)",
            ha="left", va="center", fontsize=5.8, style="italic", color=C_ORANGE, zorder=7)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
