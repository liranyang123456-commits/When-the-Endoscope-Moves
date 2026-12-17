"""3D-Rendered Neural Network & Multi-Backbone Fusion Architecture Figure (Figure 2).

Follows the same museum-grade 3D-module + real-image + concise-text visual language
as Figure 1 while conveying exact neural architecture details, tensor dimensions,
and overall system logic:
  Panel (a) Proposed Leak-Free Multi-Backbone Temporal Score Fusion & Calibration Network:
      Real 448x448x3 Clinical Video -> 3D Heterogeneous Visual Encoders
      (ResNet-50 x3 + ConvNeXt-Tiny + Swin-Tiny, parallel 4-task heads: 6/10/15/100)
      -> 3D Simplex Score-Fusion Prism (leak-free val weights)
      -> 3D Dual-Mode Wave Filter (Online Causal EMA / Offline Zero-Phase bi-EMA)
      -> Hierarchical Triplet Calibration & RTAD Blend -> 6 Official Benchmark Outputs.
  Panel (b) 3D-Rendered Trajectory & Controlled Audit Modules:
      (b1) 20-Hz Chained Sparse Homography & Inverse-Warp Tool Trajectory Stabilizer
      (b2) StillNet UNet Joint Stillness-Mask & Corner-Offset Auditor (R2/R3/E3)
      (b3) Causal Dilated TCN + FiLM Motion Conditioning Auditor (R4)

Outputs: paper/figs/fig_architecture.pdf and paper/figs/fig_architecture.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parents[1]
RAW_ARCH = ROOT / "paper/figs/raw_arch_renders.png"
AG_NPZ = ROOT / "results/fusion_and_hazard/action_gallery.npz"
OUT_PDF = ROOT / "paper/figs/fig_architecture.pdf"
OUT_PNG = ROOT / "paper/figs/fig_architecture.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#0f2942"
C_BLUE = "#165db8"
C_BLUE_BG = "#f1f7ff"
C_BLUE_BD = "#8ab8f0"
C_ORANGE = "#c85212"
C_ORANGE_BG = "#fff7f2"
C_ORANGE_BD = "#f2b38a"
C_VIOLET = "#5b21b6"
C_VIOLET_BG = "#f7f3ff"
C_VIOLET_BD = "#bfa6f5"
C_TEAL = "#0a7862"
C_TEAL_BG = "#eefaf6"
C_TEAL_BD = "#82d1bf"
C_INK = "#0f172a"
C_SLATE = "#475569"
C_BORDER = "#cbd5e1"
C_GRAY_BG = "#f8fafc"


def trim_white(sub: np.ndarray, thr: int = 242, pad: int = 3) -> np.ndarray:
    non_w = np.any(sub < thr, axis=2)
    ys, xs = np.where(non_w)
    if len(ys) == 0:
        return sub
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(sub.shape[0], int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(sub.shape[1], int(xs.max()) + pad)
    return sub[y0:y1, x0:x1]


def load_3d_modules():
    im = np.asarray(Image.open(RAW_ARCH).convert("RGB"))
    # Measured white gutter cuts on 1024x1536 grid: row=507, col1=484, col2=993
    return {
        "backbones": trim_white(im[:504, :522]),
        "prism": trim_white(im[:504, 522:990]),
        "wave": trim_white(im[:504, 994:]),
        "chaining": trim_white(im[510:, :484]),
        "unet": trim_white(im[510:, 488:990]),
        "tcn": trim_white(im[510:, 994:]),
    }


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.010, ls="-", zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0012,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def pill(ax, x, y, w, h, text, fc, tc="white", fs=7.1, zorder=4):
    rbox(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=0.007, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold", zorder=zorder + 1)


def bold_arrow(ax, x0, y0, x1, y1, color=C_NAVY, lw=2.3, ms=13.5, zorder=10):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.62,head_width=0.40",
        mutation_scale=ms,
        color=color, lw=lw, zorder=zorder,
        path_effects=[pe.Stroke(linewidth=lw + 2.0, foreground="white"), pe.Normal()],
    )
    ax.add_patch(a)


def place_img(ax, img_arr, x, y, w, h, fig_aspect, zorder=3, mode="contain"):
    ih, iw = img_arr.shape[:2]
    box_aspect = (w * fig_aspect) / h
    img_aspect = iw / ih
    if mode == "cover":
        if img_aspect > box_aspect:
            new_w = max(2, int(round(ih * box_aspect)))
            x0 = (iw - new_w) // 2
            crop = img_arr[:, x0:x0 + new_w]
        else:
            new_h = max(2, int(round(iw / box_aspect)))
            y0 = (ih - new_h) // 2
            crop = img_arr[y0:y0 + new_h, :]
        ax.imshow(crop, extent=[x, x + w, y, y + h], aspect="auto", interpolation="lanczos", zorder=zorder)
        return
    if img_aspect > box_aspect:
        dw, dh = w, (w * fig_aspect) / img_aspect
    else:
        dh, dw = h, (h * img_aspect) / fig_aspect
    cx, cy = x + w / 2, y + h / 2
    ax.imshow(img_arr, extent=[cx - dw / 2, cx + dw / 2, cy - dh / 2, cy + dh / 2],
              aspect="auto", interpolation="lanczos", zorder=zorder)


def build():
    M = load_3d_modules()
    ag = np.load(AG_NPZ, allow_pickle=True)
    f_prev = ag["imgs_prev"][4]   # scissors+cut real clinical frame
    f_curr = ag["imgs_curr"][4]
    f_flow = ag["flow_rgbs"][4]

    fw, fh = 13.6, 7.15
    asp = fw / fh
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # =========================================================================
    # TOP SECTION (a): Proposed Multi-Backbone Temporal Score Fusion Network
    # =========================================================================
    top_y, top_h = 0.422, 0.562
    rbox(ax, 0.010, top_y, 0.980, top_h, fc=C_GRAY_BG, ec=C_BORDER, lw=1.15, r=0.013, zorder=1)
    pill(ax, 0.010, top_y + top_h - 0.042, 0.980, 0.042,
         "(a) Proposed Leak-Free Multi-Backbone Temporal Score Fusion & Hierarchical Triplet Calibration Architecture",
         fc=C_NAVY, fs=7.8, zorder=4)

    # 5 Clean Left-to-Right Modular Stages inside Panel (a) with generous arrow gaps (0.024 each)
    # S0 Input:    0.018..0.132 (w=0.114)
    # S1 Backbones:0.156..0.404 (w=0.248)
    # S2 Fusion:   0.428..0.602 (w=0.174)
    # S3 Filter:   0.626..0.816 (w=0.190)
    # S4 Output:   0.840..0.982 (w=0.142)
    cy_card = top_y + 0.016
    ch_card = 0.492

    # --- Stage 0: Real Surgical Video Stream Input ---
    s0x, s0w = 0.018, 0.114
    rbox(ax, s0x, cy_card, s0w, ch_card, fc="white", ec=C_ORANGE_BD, lw=1.0, zorder=2)
    pill(ax, s0x + 0.005, cy_card + ch_card - 0.036, s0w - 0.010, 0.031, "1. Video Input", fc=C_ORANGE, fs=6.45)
    # Stacked real clinical frames
    rbox(ax, s0x + 0.018, cy_card + 0.305, s0w - 0.026, 0.132, fc="white", ec=C_SLATE, lw=0.75, r=0.004, zorder=3)
    place_img(ax, f_prev, s0x + 0.020, cy_card + 0.307, s0w - 0.030, 0.128, asp, zorder=4, mode="cover")
    rbox(ax, s0x + 0.010, cy_card + 0.278, s0w - 0.026, 0.132, fc="white", ec=C_ORANGE, lw=1.1, r=0.004, zorder=5)
    place_img(ax, f_curr, s0x + 0.012, cy_card + 0.280, s0w - 0.030, 0.128, asp, zorder=6, mode="cover")
    ax.text(s0x + s0w / 2, cy_card + 0.244, "RGB Stream (1 fps)", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=C_NAVY, zorder=6)
    ax.text(s0x + s0w / 2, cy_card + 0.214, "Tensor: 448×448×3\nCholecT50 / T45", ha="center", va="center",
            fontsize=5.65, color=C_SLATE, linespacing=1.3, zorder=6)
    # Small RAFT optical flow thumbnail strictly for diagnostic stratification (dashed note)
    rbox(ax, s0x + 0.008, cy_card + 0.014, s0w - 0.016, 0.172, fc=C_ORANGE_BG, ec=C_ORANGE_BD, lw=0.8, ls="--", zorder=3)
    place_img(ax, f_flow, s0x + 0.014, cy_card + 0.068, s0w - 0.028, 0.108, asp, zorder=4, mode="cover")
    ax.text(s0x + s0w / 2, cy_card + 0.039, "RAFT Flow (Audit Only)\nZero Flow at Inference",
            ha="center", va="center", fontsize=5.35, fontweight="bold", color=C_ORANGE, linespacing=1.25, zorder=5)

    # --- Stage 1: 3D Heterogeneous Visual Backbones + 4-Task Heads ---
    s1x, s1w = 0.156, 0.248
    rbox(ax, s1x, cy_card, s1w, ch_card, fc="white", ec=C_BLUE_BD, lw=1.05, zorder=2)
    pill(ax, s1x + 0.006, cy_card + ch_card - 0.036, s1w - 0.012, 0.031,
         "2. Heterogeneous 3-Family Encoders & 4-Task Heads", fc=C_BLUE, fs=6.45)
    # Large 3D Isometric Pyramids Render
    place_img(ax, M["backbones"], s1x + 0.006, cy_card + 0.184, s1w - 0.012, 0.264, asp, zorder=3, mode="contain")
    # 3 color-coded crisp specification strips aligned with the 3D render colors
    specs = [
        ("ResNet-50 (3 seeds)", "Residual CNN | 23.8M | 2048-d -> 4 Heads (6/10/15/100)", C_ORANGE, C_ORANGE_BG, cy_card + 0.128),
        ("ConvNeXt-Tiny", "7×7 DWConv | 27.9M | 768-d -> 4 Heads (6/10/15/100)", C_BLUE, C_BLUE_BG, cy_card + 0.072),
        ("Swin-Tiny (ViT)", "Shifted-Window | 27.6M | 768-d -> 4 Heads (6/10/15/100)", C_VIOLET, C_VIOLET_BG, cy_card + 0.016),
    ]
    for nm, ds, col, bg, yy in specs:
        rbox(ax, s1x + 0.008, yy, s1w - 0.016, 0.048, fc=bg, ec=col, lw=0.8, r=0.005, zorder=3)
        ax.text(s1x + 0.014, yy + 0.033, nm, ha="left", va="center", fontsize=5.95, fontweight="bold", color=col, zorder=5)
        ax.text(s1x + 0.014, yy + 0.013, ds, ha="left", va="center", fontsize=5.35, color=C_INK, zorder=5)

    # --- Stage 2: 3D Cross-Architecture Simplex Score Fusion Prism ---
    s2x, s2w = 0.428, 0.174
    rbox(ax, s2x, cy_card, s2w, ch_card, fc="white", ec=C_VIOLET_BD, lw=1.05, zorder=2)
    pill(ax, s2x + 0.006, cy_card + ch_card - 0.036, s2w - 0.012, 0.031,
         "3. Simplex Score Fusion", fc=C_VIOLET, fs=6.45)
    place_img(ax, M["prism"], s2x + 0.006, cy_card + 0.176, s2w - 0.012, 0.272, asp, zorder=3, mode="contain")
    rbox(ax, s2x + 0.008, cy_card + 0.088, s2w - 0.016, 0.080, fc=C_VIOLET_BG, ec=C_VIOLET_BD, lw=0.8, r=0.006, zorder=3)
    ax.text(s2x + s2w / 2, cy_card + 0.128,
            "Convex Simplex Blend\nProb. or Logit Space\n43.6% unique single-arch errors",
            ha="center", va="center", fontsize=5.65, color=C_INK, linespacing=1.32, zorder=5)
    rbox(ax, s2x + 0.008, cy_card + 0.016, s2w - 0.016, 0.062, fc="#fefce8", ec="#ca8a04", lw=0.85, ls="--", r=0.006, zorder=3)
    ax.text(s2x + s2w / 2, cy_card + 0.047,
            "Leak-Free Val Tuning\n5 Val Videos / Fold (Zero Test)",
            ha="center", va="center", fontsize=5.55, fontweight="bold", color="#854d0e", linespacing=1.28, zorder=5)

    # --- Stage 3: 3D Dual-Mode Hazard-Aware Temporal Wave Filter ---
    s3x, s3w = 0.626, 0.190
    rbox(ax, s3x, cy_card, s3w, ch_card, fc="white", ec=C_TEAL_BD, lw=1.05, zorder=2)
    pill(ax, s3x + 0.006, cy_card + ch_card - 0.036, s3w - 0.012, 0.031,
         "4. Hazard-Aware Filtering", fc=C_TEAL, fs=6.45)
    place_img(ax, M["wave"], s3x + 0.006, cy_card + 0.194, s3w - 0.012, 0.252, asp, zorder=3, mode="contain")
    # Two clear mode cards below 3D filter
    rbox(ax, s3x + 0.008, cy_card + 0.104, s3w - 0.016, 0.080, fc=C_BLUE_BG, ec=C_BLUE, lw=0.85, r=0.006, zorder=3)
    ax.text(s3x + s3w / 2, cy_card + 0.166, "Online Causal Mode (Zero Lag)", ha="center", va="center",
            fontsize=5.85, fontweight="bold", color=C_BLUE, zorder=5)
    ax.text(s3x + s3w / 2, cy_card + 0.128, "Constant-gain EMA (no future frames)\nAvoids 5.3x Q5 transition-lag collapse",
            ha="center", va="center", fontsize=5.45, color=C_INK, linespacing=1.26, zorder=5)
    rbox(ax, s3x + 0.008, cy_card + 0.016, s3w - 0.016, 0.078, fc=C_TEAL_BG, ec=C_TEAL, lw=0.85, r=0.006, zorder=3)
    ax.text(s3x + s3w / 2, cy_card + 0.076, "Offline Whole-Video Mode", ha="center", va="center",
            fontsize=5.85, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(s3x + s3w / 2, cy_card + 0.039, "Zero-phase bidirectional bi-EMA\nSymmetric noise suppression (<0.01 ms)",
            ha="center", va="center", fontsize=5.45, color=C_INK, linespacing=1.26, zorder=5)

    # --- Stage 4: Hierarchical Calibration & 6-Metric Surgical Outputs ---
    s4x, s4w = 0.840, 0.142
    rbox(ax, s4x, cy_card, s4w, ch_card, fc="white", ec=C_NAVY, lw=1.1, zorder=2)
    pill(ax, s4x + 0.006, cy_card + ch_card - 0.036, s4w - 0.012, 0.031,
         "5. Calibration & Output", fc=C_NAVY, fs=6.35)
    rbox(ax, s4x + 0.008, cy_card + 0.258, s4w - 0.016, 0.188, fc=C_VIOLET_BG, ec=C_VIOLET, lw=0.9, r=0.007, zorder=3)
    ax.text(s4x + s4w / 2, cy_card + 0.422, "Hierarchical Calibration",
            ha="center", va="center", fontsize=6.05, fontweight="bold", color=C_VIOLET, zorder=5)
    ax.text(s4x + s4w / 2, cy_card + 0.340,
            "• Factorized (I, V, T) -> IVT\n"
            "• Support prior calibration\n"
            "• Optional RTAD residual\n"
            "  relational blend (val-tuned)",
            ha="center", va="center", fontsize=5.45, color=C_INK, linespacing=1.35, zorder=5)
    bold_arrow(ax, s4x + s4w / 2, cy_card + 0.256, s4x + s4w / 2, cy_card + 0.214, color=C_VIOLET, lw=2.2, ms=12.5)
    rbox(ax, s4x + 0.008, cy_card + 0.016, s4w - 0.016, 0.194, fc=C_TEAL_BG, ec=C_TEAL, lw=0.95, r=0.007, zorder=3)
    ax.text(s4x + s4w / 2, cy_card + 0.188, "6 Official Benchmarks",
            ha="center", va="center", fontsize=6.05, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(s4x + 0.014, cy_card + 0.098,
            "• 6 Instruments (AP_I)\n"
            "• 10 Action Verbs (AP_V)\n"
            "• 15 Targets (AP_T)\n"
            "• Pairs (AP_IV, AP_IT)\n"
            "• 100 Triplets (AP_IVT)\n"
            "• 33.3 FPS on A100",
            ha="left", va="center", fontsize=5.55, color=C_INK, linespacing=1.36, zorder=5)

    # Bold Symmetric Arrows Connecting Stages 1 -> 2 -> 3 -> 4 -> 5
    arr_y = cy_card + 0.315
    bold_arrow(ax, s0x + s0w + 0.002, arr_y, s1x - 0.002, arr_y, color=C_ORANGE, lw=2.5, ms=14.0)
    bold_arrow(ax, s1x + s1w + 0.002, arr_y, s2x - 0.002, arr_y, color=C_BLUE, lw=2.5, ms=14.0)
    bold_arrow(ax, s2x + s2w + 0.002, arr_y, s3x - 0.002, arr_y, color=C_VIOLET, lw=2.5, ms=14.0)
    bold_arrow(ax, s3x + s3w + 0.002, arr_y, s4x - 0.002, arr_y, color=C_TEAL, lw=2.5, ms=14.0)

    # =========================================================================
    # BOTTOM SECTION (b): 3D-Rendered Trajectory & Controlled Motion-Audit Modules
    # =========================================================================
    bot_y, bot_h = 0.016, 0.386
    cw = 0.314
    xs_b = [0.010, 0.343, 0.676]

    panels_b = [
        (
            xs_b[0], C_BLUE, C_BLUE_BG, C_BLUE_BD,
            "(b1) 20-Hz Chained Warp & Trajectory Stabilizer",
            M["chaining"],
            "Video-Rate (>=20 Hz) Geometric Branch (StereoMIS / SimTraj)",
            "• Eroded aperture -> Shi-Tomasi + LK + 8-DOF RANSAC homography\n"
            "• Cumulative matrix chaining reconstructs 5-s camera path (ATE -60.1%)\n"
            "• Inverse cumulative warp maps tool masks to stabilized tissue frame",
        ),
        (
            xs_b[1], C_ORANGE, C_ORANGE_BG, C_ORANGE_BD,
            "(b2) StillNet UNet Ego & Stillness Auditor (R2/R3/E3)",
            M["unet"],
            "Controlled Decoupling Encoder-Decoder (6×240×320 Frame Pair)",
            "• Encoder E1(32)->E2(64)->E3(128) with Conv3×3 + GN(8) + SiLU\n"
            "• Dual heads: Decoder D2->D1 still mask (1×240×320) & 8-d corner MLP\n"
            "• Audited for Simulator v3 identifiability & downstream R2/R3 transfer",
        ),
        (
            xs_b[2], C_VIOLET, C_VIOLET_BG, C_VIOLET_BD,
            "(b3) Causal Dilated TCN + FiLM Auditor (R4 & Seq. Audit)",
            M["tcn"],
            "Controlled Motion-Conditioned Sequence Head (RF = 127 s)",
            "• ResNet-50 2048-d -> 256-d fused with 16/84/19-d flow via FiLM gating\n"
            "• 6 residual causal dilated Conv1d layers (d = 1, 2, 4, 8, 16, 32; k=3)\n"
            "• Audited alongside Causal GRU, BiGRU, Bi-Transformer, MS-TCN & RTAD",
        ),
    ]

    for bx, col, bg, bd, title, img, subh, bullets in panels_b:
        rbox(ax, bx, bot_y, cw, bot_h, fc="white", ec=bd, lw=1.1, r=0.012, zorder=1)
        pill(ax, bx, bot_y + bot_h - 0.038, cw, 0.038, title, fc=col, fs=6.7, zorder=4)
        # Large 3D Isometric Module Render occupying top 58% of card
        place_img(ax, img, bx + 0.008, bot_y + 0.120, cw - 0.016, 0.220, asp, zorder=3, mode="contain")
        # Concise technical summary card underneath
        rbox(ax, bx + 0.008, bot_y + 0.010, cw - 0.016, 0.104, fc=bg, ec=bd, lw=0.8, r=0.007, zorder=3)
        ax.text(bx + cw / 2, bot_y + 0.098, subh, ha="center", va="center",
                fontsize=5.8, fontweight="bold", color=col, zorder=5)
        ax.text(bx + 0.014, bot_y + 0.048, bullets, ha="left", va="center",
                fontsize=5.45, color=C_INK, linespacing=1.34, zorder=5)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
