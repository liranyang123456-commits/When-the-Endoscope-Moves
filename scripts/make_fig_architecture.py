"""Detailed Neural Network & Multi-Backbone Temporal Fusion Architecture Figure.

Generates paper/figs/fig_architecture.pdf & .png showing:
  (a) Proposed Leak-Free Multi-Backbone Temporal Score Fusion & Relational Calibration
      Network (ResNet-50 x3 + ConvNeXt-Tiny + Swin-Tiny -> Multi-Task Heads -> Convex
      Score Fusion -> Online Causal EMA / Offline Zero-Phase bi-EMA -> Hierarchical
      Triplet Calibration), with exact tensor dimensions and parameter counts.
  (b) Controlled Comparison & Trajectory Modules audited in this study:
      (b1) 20-Hz Chained Sparse Homography & Inverse-Warp Instrument Trajectory Stabilizer
      (b2) StillNet UNet Joint Stillness/Ego Regression Network
      (b3) Causal Dilated TCN with FiLM Motion Conditioning
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "paper/figs/fig_architecture.pdf"
OUT_PNG = ROOT / "paper/figs/fig_architecture.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#102a43"
C_BLUE = "#1d6fd6"
C_BLUE_BG = "#eff6ff"
C_ORANGE = "#d95f18"
C_ORANGE_BG = "#fff7ed"
C_TEAL = "#0b8770"
C_TEAL_BG = "#ecfdf5"
C_VIOLET = "#6d28d9"
C_VIOLET_BG = "#f5f3ff"
C_SLATE = "#475569"
C_INK = "#111827"
C_BORDER = "#cbd5e1"
C_GRAY_BG = "#f8fafc"


def box(ax, x, y, w, h, fc, ec, lw=0.95, r=0.008, ls="-", zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0015,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, fs=6.4, fw="normal", col=C_INK, ha="center", va="center", zorder=5, ls=1.25):
    ax.text(x, y, s, fontsize=fs, fontweight=fw, color=col, ha=ha, va=va, linespacing=ls, zorder=zorder)


def arr(ax, x0, y0, x1, y1, col=C_SLATE, lw=1.25, rad=0.0, ls="-", zorder=6):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=4.8,head_width=2.8",
                        connectionstyle=f"arc3,rad={rad}", color=col, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(a)


def draw_stack(ax, x, y, w, h, n, fc, ec, dx=0.005, dy=0.005, zorder=2):
    for i in range(n - 1, -1, -1):
        box(ax, x + i * dx, y + i * dy, w, h, fc=fc, ec=ec, lw=0.75, r=0.004, zorder=zorder + (n - i) * 0.1)


def build():
    fig = plt.figure(figsize=(12.0, 6.2), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL (a): Proposed Multi-Backbone Temporal Fusion & Relational Calibration
    # =========================================================================
    box(ax, 0.012, 0.405, 0.976, 0.580, fc=C_GRAY_BG, ec=C_BORDER, lw=1.0, r=0.012, zorder=1)
    box(ax, 0.012, 0.942, 0.976, 0.043, fc=C_NAVY, ec="none", lw=0, r=0.008, zorder=3)
    txt(ax, 0.025, 0.9635,
        "(a) Proposed Leak-Free Multi-Backbone Temporal Score Fusion & Hierarchical Triplet Calibration Architecture",
        fs=8.0, fw="bold", col="white", ha="left")

    # Input frame sequence
    draw_stack(ax, 0.025, 0.635, 0.068, 0.125, 3, fc="#e2e8f0", ec=C_SLATE, dx=0.005, dy=0.007, zorder=2)
    txt(ax, 0.064, 0.700, "RGB Frame\nSequence\n448x448x3\n(1 fps)", fs=6.2, fw="bold", col=C_NAVY)
    txt(ax, 0.064, 0.595, "CholecT50 / T45\nOfficial 5-Fold", fs=5.8, col=C_SLATE)

    # Three Heterogeneous Visual Backbones
    bbs = [
        (0.790, "ResNet-50 (3 Seeds)", "Classical Residual CNN\nStages 1-4 -> GAP\n25.6M params | 2048-d", C_ORANGE_BG, C_ORANGE),
        (0.610, "ConvNeXt-Tiny", "Modern Depthwise ConvNet\n7x7 DWConv + LN -> GAP\n28.6M params | 768-d", C_BLUE_BG, C_BLUE),
        (0.430, "Swin-Tiny", "Hierarchical Shifted-Window ViT\nStages 1-4 -> LN + GAP\n28.3M params | 768-d", C_TEAL_BG, C_TEAL),
    ]
    for by, name, desc, bg, ec in bbs:
        box(ax, 0.130, by, 0.175, 0.130, fc=bg, ec=ec, lw=1.1, zorder=3)
        txt(ax, 0.2175, by + 0.103, name, fs=6.9, fw="bold", col=ec)
        txt(ax, 0.2175, by + 0.048, desc, fs=5.85, col=C_INK)
        arr(ax, 0.105, 0.695, 0.128, by + 0.065, col=ec, lw=1.3)

        # Multi-Task Linear Heads per backbone
        box(ax, 0.332, by + 0.012, 0.120, 0.106, fc="white", ec=ec, lw=0.95, zorder=3)
        txt(ax, 0.392, by + 0.092, "4-Task Linear Heads", fs=6.2, fw="bold", col=C_INK)
        txt(ax, 0.392, by + 0.044, "Instr (6) | Verb (10)\nTarg (15) | Trip (100)\nBCE Multi-Label", fs=5.65, col=C_SLATE)
        arr(ax, 0.306, by + 0.065, 0.330, by + 0.065, col=ec, lw=1.2)

    # Cross-Architecture Score Fusion Block
    box(ax, 0.486, 0.525, 0.132, 0.305, fc=C_VIOLET_BG, ec=C_VIOLET, lw=1.15, zorder=3)
    txt(ax, 0.552, 0.802, "Cross-Architecture\nScore Fusion", fs=6.9, fw="bold", col=C_VIOLET)
    box(ax, 0.496, 0.640, 0.112, 0.115, fc="white", ec=C_VIOLET, lw=0.8, zorder=4)
    txt(ax, 0.552, 0.697, "Convex Simplex\nCombination\n(Prob. or Logit)", fs=6.0, fw="bold", col=C_INK)
    box(ax, 0.496, 0.540, 0.112, 0.082, fc="#fefce8", ec="#ca8a04", lw=0.8, ls="--", zorder=4)
    txt(ax, 0.552, 0.581, "Leak-Free Tuning\n5 Val Videos / Fold\n(Zero Test Access)", fs=5.6, col="#854d0e")
    for by, _, _, _, ec in bbs:
        arr(ax, 0.453, by + 0.065, 0.484, 0.695, col=ec, lw=1.25)

    # Dual-Mode Hazard-Aware Temporal Filtering
    box(ax, 0.648, 0.695, 0.145, 0.220, fc=C_BLUE_BG, ec=C_BLUE, lw=1.1, zorder=3)
    txt(ax, 0.7205, 0.888, "Online Causal Mode", fs=6.8, fw="bold", col=C_BLUE)
    txt(ax, 0.7205, 0.790,
        "Constant-Gain Causal EMA\n(Zero Future Frames)\n\nAvoids 5.3x Transition Lag\nUnder Fast Endoscope Motion",
        fs=5.8, col=C_INK, ls=1.3)

    box(ax, 0.648, 0.435, 0.145, 0.230, fc=C_TEAL_BG, ec=C_TEAL, lw=1.1, zorder=3)
    txt(ax, 0.7205, 0.638, "Offline Whole-Video Mode", fs=6.8, fw="bold", col=C_TEAL)
    txt(ax, 0.7205, 0.532,
        "Zero-Phase Bidirectional\nEMA (Forward + Backward)\n\nSymmetric Noise Suppression\nMatched to Offline SOTA",
        fs=5.8, col=C_INK, ls=1.3)

    arr(ax, 0.619, 0.735, 0.646, 0.805, col=C_BLUE, lw=1.35)
    arr(ax, 0.619, 0.625, 0.646, 0.550, col=C_TEAL, lw=1.35)

    # Hierarchical Relational Calibration & Final Outputs
    box(ax, 0.822, 0.435, 0.152, 0.480, fc="white", ec=C_NAVY, lw=1.15, zorder=3)
    box(ax, 0.822, 0.875, 0.152, 0.040, fc=C_VIOLET, ec="none", lw=0, r=0.006, zorder=4)
    txt(ax, 0.898, 0.895, "Hierarchical Calibration", fs=6.6, fw="bold", col="white")
    txt(ax, 0.898, 0.795,
        "Component-Triplet\nFactorized Consistency\n& Support Prior\n(I, V, T -> IVT)", fs=5.9, col=C_INK, ls=1.32)
    box(ax, 0.832, 0.450, 0.132, 0.255, fc=C_TEAL_BG, ec=C_TEAL, lw=0.9, zorder=4)
    txt(ax, 0.898, 0.680, "Final Predictions", fs=6.5, fw="bold", col=C_TEAL)
    txt(ax, 0.898, 0.560,
        "• 6 Instruments (AP_I)\n• 10 Action Verbs (AP_V)\n• 15 Targets (AP_T)\n• Pairs (AP_IV, AP_IT)\n• 100 Triplets (AP_IVT)",
        fs=5.75, col=C_INK, ha="left", ls=1.42)
    # Adjust left-aligned block properly
    ax.texts[-1].set_position((0.839, 0.558))

    arr(ax, 0.794, 0.805, 0.820, 0.805, col=C_BLUE, lw=1.3)
    arr(ax, 0.794, 0.550, 0.820, 0.550, col=C_TEAL, lw=1.3)
    arr(ax, 0.898, 0.735, 0.898, 0.708, col=C_VIOLET, lw=1.25)

    # =========================================================================
    # PANEL (b): Controlled Motion-Decoupling & Trajectory Architectures
    # =========================================================================
    # (b1) 20-Hz Chained Homography & Trajectory Stabilizer
    box(ax, 0.012, 0.020, 0.312, 0.358, fc="white", ec=C_BLUE, lw=1.0, r=0.010, zorder=1)
    box(ax, 0.012, 0.338, 0.312, 0.040, fc=C_BLUE, ec="none", lw=0, r=0.007, zorder=3)
    txt(ax, 0.168, 0.358, "(b1) 20-Hz Chained Warp & Trajectory Stabilizer", fs=6.8, fw="bold", col="white")
    steps_b1 = [
        ("Video-Rate Frames (20 Hz)", "Eroded Interior Aperture Mask", 0.270),
        ("Sparse LK + RANSAC Steps", "8-DOF Homography + Quality Gate", 0.190),
        ("Cumulative Matrix Chaining", "Recovers 5-s Camera Trajectory", 0.110),
        ("Inverse Camera Stabilization", "Maps Tool Masks -> Tissue-Frame Path", 0.032),
    ]
    for t1, t2, y0 in steps_b1:
        box(ax, 0.028, y0, 0.280, 0.056, fc=C_BLUE_BG, ec=C_BLUE, lw=0.75, zorder=2)
        txt(ax, 0.168, y0 + 0.037, t1, fs=6.1, fw="bold", col=C_NAVY)
        txt(ax, 0.168, y0 + 0.015, t2, fs=5.55, col=C_SLATE)
    for y0 in (0.270, 0.190, 0.110):
        arr(ax, 0.168, y0, 0.168, y0 - 0.022, col=C_BLUE, lw=1.1)

    # (b2) StillNet UNet Architecture
    box(ax, 0.344, 0.020, 0.312, 0.358, fc="white", ec=C_ORANGE, lw=1.0, r=0.010, zorder=1)
    box(ax, 0.344, 0.338, 0.312, 0.040, fc=C_ORANGE, ec="none", lw=0, r=0.007, zorder=3)
    txt(ax, 0.500, 0.358, "(b2) StillNet UNet Ego & Stillness Auditor", fs=6.8, fw="bold", col="white")
    # Encoder-decoder mini diagram
    txt(ax, 0.500, 0.320, "Conv3x3 + GroupNorm(8) + SiLU blocks (R2/R3/E3)", fs=5.35, col=C_SLATE)
    box(ax, 0.358, 0.244, 0.068, 0.056, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.8)
    txt(ax, 0.392, 0.272, "Frame Pair\n6x240x320", fs=5.4, fw="bold")
    enc_blocks = [(0.440, 0.252, "E1: 32"), (0.494, 0.202, "E2: 64"), (0.548, 0.152, "E3: 128")]
    for ex, ey, el in enc_blocks:
        box(ax, ex, ey, 0.044, 0.042, fc="#fed7aa", ec=C_ORANGE, lw=0.8)
        txt(ax, ex + 0.022, ey + 0.021, el, fs=5.4, fw="bold", col=C_NAVY)
    arr(ax, 0.427, 0.272, 0.439, 0.272, col=C_ORANGE, lw=1.0)
    arr(ax, 0.484, 0.260, 0.494, 0.236, col=C_ORANGE, lw=1.0)
    arr(ax, 0.538, 0.210, 0.548, 0.184, col=C_ORANGE, lw=1.0)
    # Two heads
    box(ax, 0.362, 0.036, 0.128, 0.092, fc="#fff7ed", ec=C_ORANGE, lw=0.8)
    txt(ax, 0.426, 0.082, "Decoder D2(64)->D1(32)\nStillness Mask Head\n(1x240x320)", fs=5.5, col=C_INK)
    box(ax, 0.512, 0.036, 0.130, 0.092, fc="#fff7ed", ec=C_ORANGE, lw=0.8)
    txt(ax, 0.577, 0.082, "GAP / Still-Guided Pool\nMLP(128->128->8)\nCorner Offsets", fs=5.5, col=C_INK)
    arr(ax, 0.558, 0.152, 0.455, 0.130, col=C_ORANGE, lw=1.05)
    arr(ax, 0.575, 0.152, 0.575, 0.130, col=C_ORANGE, lw=1.05)

    # (b3) Causal Dilated TCN + FiLM Motion Gate
    box(ax, 0.676, 0.020, 0.312, 0.358, fc="white", ec=C_VIOLET, lw=1.0, r=0.010, zorder=1)
    box(ax, 0.676, 0.338, 0.312, 0.040, fc=C_VIOLET, ec="none", lw=0, r=0.007, zorder=3)
    txt(ax, 0.832, 0.358, "(b3) Causal Dilated TCN + FiLM Auditor (R4)", fs=6.8, fw="bold", col="white")
    box(ax, 0.690, 0.258, 0.132, 0.062, fc=C_VIOLET_BG, ec=C_VIOLET, lw=0.8)
    txt(ax, 0.756, 0.289, "Appearance Stream\nResNet-50 2048-d -> 256", fs=5.45, fw="bold")
    box(ax, 0.840, 0.258, 0.134, 0.062, fc=C_ORANGE_BG, ec=C_ORANGE, lw=0.8)
    txt(ax, 0.907, 0.289, "Motion / Ego Stream\n16-d / 84-d / 19-d / Shuf", fs=5.45, fw="bold")
    box(ax, 0.690, 0.175, 0.284, 0.056, fc="#f3e8ff", ec=C_VIOLET, lw=0.85)
    txt(ax, 0.832, 0.203, "Early Projection Sum  or  FiLM Modulation (MLP 64 -> scale & shift)", fs=5.65, fw="bold", col=C_VIOLET)
    box(ax, 0.690, 0.098, 0.284, 0.058, fc=C_VIOLET_BG, ec=C_VIOLET, lw=0.85)
    txt(ax, 0.832, 0.127, "6 Residual Causal Dilated Conv1d Layers (width 256, k=3)\nDilations 1, 2, 4, 8, 16, 32  |  Receptive Field = 127 s", fs=5.55, col=C_INK)
    box(ax, 0.690, 0.032, 0.284, 0.046, fc=C_GRAY_BG, ec=C_SLATE, lw=0.8)
    txt(ax, 0.832, 0.055, "4 Multi-Label Heads (I, V, T, IVT) — 5 Folds x 3 Seeds", fs=5.65, fw="bold", col=C_NAVY)
    arr(ax, 0.756, 0.258, 0.756, 0.233, col=C_VIOLET, lw=1.1)
    arr(ax, 0.907, 0.258, 0.907, 0.233, col=C_ORANGE, lw=1.1)
    arr(ax, 0.832, 0.175, 0.832, 0.158, col=C_VIOLET, lw=1.1)
    arr(ax, 0.832, 0.098, 0.832, 0.080, col=C_VIOLET, lw=1.1)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
