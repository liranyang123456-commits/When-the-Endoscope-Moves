"""Publication-grade Overall Framework Figure (3D Render Insets + Crisp Vector Layout & Math).

Combines the clean, text-free 3D scientific illustrations from
`paper/figs/raw_render_insets.png` with crisp vector boxes, typography, and
mathematical notation for Information Fusion.

Usage:
  python -I scripts/make_fig_framework.py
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
    "mathtext.fontset": "stix",
})

# Color palette aligned with all data figures
C_NAVY = "#132a4a"
C_BLUE = "#257de0"
C_BLUE_BG = "#f2f7fd"
C_BLUE_BD = "#9ec5f5"
C_ORANGE = "#e86524"
C_ORANGE_BG = "#fff6f0"
C_ORANGE_BD = "#f6b894"
C_TEAL = "#00997a"
C_TEAL_BG = "#effaf7"
C_TEAL_BD = "#8cdbc9"
C_VIOLET = "#6d28d9"
C_VIOLET_BG = "#f6f2fe"
C_VIOLET_BD = "#c4a8f8"
C_SLATE = "#475569"
C_INK = "#111827"
C_BORDER = "#cbd5e1"


def crop_three_insets(path: Path) -> list[np.ndarray]:
    """Split the 3-column text-free render sheet into tightly cropped panels."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    H, W, _ = arr.shape
    slices = [(0, int(W * 0.325)), (int(W * 0.33), int(W * 0.665)), (int(W * 0.67), W)]
    crops = []
    for x0, x1 in slices:
        sub = arr[:, x0:x1]
        non_white = np.any(sub < 248, axis=2)
        ys, xs = np.where(non_white)
        if len(ys) > 0:
            pad = 12
            y0c = max(0, int(ys.min()) - pad)
            y1c = min(sub.shape[0], int(ys.max()) + pad)
            x0c = max(0, int(xs.min()) - pad)
            x1c = min(sub.shape[1], int(xs.max()) + pad)
            sub = sub[y0c:y1c, x0c:x1c]
        crops.append(sub)
    return crops


def rounded_box(ax, x, y, w, h, fc, ec, lw=1.0, r=0.012, zorder=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def header_pill(ax, x, y, w, h, text, fc, tc="white", fs=8.0, zorder=4):
    rounded_box(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=0.009, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold", zorder=zorder + 1)


def arrow(ax, x0, y0, x1, y1, color=C_SLATE, lw=1.5, rad=0.0, ls="-", zorder=5):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(a)


def place_image(ax, img_arr, x, y, w, h, zorder=3):
    ih, iw = img_arr.shape[:2]
    fig_aspect = 11.4 / 5.45
    box_aspect = (w * fig_aspect) / h
    img_aspect = iw / ih
    if img_aspect > box_aspect:
        draw_w = w
        draw_h = (w * fig_aspect) / img_aspect
    else:
        draw_h = h
        draw_w = (h * img_aspect) / fig_aspect
    cx, cy = x + w / 2, y + h / 2
    extent = [cx - draw_w / 2, cx + draw_w / 2, cy - draw_h / 2, cy + draw_h / 2]
    ax.imshow(img_arr, extent=extent, aspect="auto", interpolation="lanczos", zorder=zorder)


def build():
    insets = crop_three_insets(RAW_IMG)

    fig = plt.figure(figsize=(11.4, 5.45), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Top Title Banner
    ax.text(
        0.5, 0.968,
        "Identifiability-Aware Diagnostic & Multi-Backbone Temporal Fusion Framework for Laparoscopic Instrument Recognition",
        ha="center", va="center", fontsize=10.1, fontweight="bold", color=C_NAVY
    )
    ax.plot([0.018, 0.982], [0.943, 0.943], color=C_BORDER, lw=0.8)

    # Three Main Columns
    col_y, col_h = 0.035, 0.888
    cols = [
        (0.018, 0.298, C_ORANGE_BG, C_ORANGE_BD, C_ORANGE, "STAGE I  |  Motion Problem & Theory"),
        (0.348, 0.304, C_BLUE_BG,   C_BLUE_BD,   C_BLUE,   "STAGE II  |  Identifiability & 6-Route Audit"),
        (0.684, 0.298, C_VIOLET_BG, C_VIOLET_BD, C_VIOLET, "STAGE III  |  Multi-Backbone Temporal Fusion"),
    ]
    for cx, cw, bg, bd, hc, title in cols:
        rounded_box(ax, cx, col_y, cw, col_h, fc=bg, ec=bd, lw=1.1, r=0.015, zorder=1)
        header_pill(ax, cx + 0.010, col_y + col_h - 0.056, cw - 0.020, 0.044, title, fc=hc, fs=7.9)

    # Inter-stage main arrows
    arrow(ax, 0.318, 0.50, 0.346, 0.50, color=C_NAVY, lw=2.0)
    arrow(ax, 0.654, 0.50, 0.682, 0.50, color=C_NAVY, lw=2.0)

    # =========================================================================
    # STAGE I CONTENT
    # =========================================================================
    x1, w1 = 0.028, 0.278
    rounded_box(ax, x1, 0.530, w1, 0.320, fc="white", ec=C_ORANGE_BD, lw=0.9, r=0.010, zorder=2)
    place_image(ax, insets[0], x1 + 0.008, 0.565, w1 - 0.016, 0.275, zorder=3)
    ax.text(x1 + w1 / 2, 0.546, r"Laparoscopic View $\Omega$: Ego-Motion + Scene Motion",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=4)

    rounded_box(ax, x1, 0.345, w1, 0.160, fc="white", ec=C_BORDER, lw=0.85, r=0.010, zorder=2)
    ax.text(x1 + 0.010, 0.484, "1. Motion Mixture & Still Set (Sec. 3.1)",
            ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_ORANGE, zorder=4)
    ax.text(x1 + w1 / 2, 0.438, r"$F(x) = W_H(x) + S(x) + \varepsilon(x), \quad \mathcal{R}=\{x\in\Omega: S(x)=0\}$",
            ha="center", va="center", fontsize=7.4, color=C_INK, zorder=4)
    ax.text(x1 + 0.010, 0.380,
            r"• CholecT50 (100,801 pairs): med. 25.7 px/s; $c_4 \geq 0.5$ in 38.1%" + "\n" +
            r"• Failure M1: -8.5 to -10.0 AP in Q5 (>58 px); blur < 10% of loss",
            ha="left", va="center", fontsize=6.45, color=C_SLATE, linespacing=1.38, zorder=4)

    rounded_box(ax, x1, 0.052, w1, 0.270, fc="white", ec=C_ORANGE_BD, lw=0.85, r=0.010, zorder=2)
    ax.text(x1 + 0.010, 0.302, "2. Three Formal Theoretical Bounds",
            ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_NAVY, zorder=4)
    props_lines = [
        r"• Prop. 1 (Non-uniqueness): $H$ unidentifiable without still set $\mathcal{R}$;",
        r"   practical stability requires wide support, not merely 4 pure points.",
        r"• Prop. 2 (Dominant coherence): RANSAC locks onto tissue drift",
        r"   whenever $|T\cap L| > |\mathcal{R}\cap L|$ ($v_{\mathrm{cam}} \lesssim v_{\mathrm{tissue}}$).",
        r"• Prop. 3 (Hazard trade-off): Optimal causal filter gain rises with",
        r"   state-transition hazard $\delta^2(m)$: $a_t^*(m)=\frac{V+\delta^2(m)}{V+\delta^2(m)+\sigma^2(m)}$.",
    ]
    py = 0.271
    for i, line in enumerate(props_lines):
        ax.text(x1 + 0.010, py, line, ha="left", va="center", fontsize=6.35, color=C_INK, zorder=4)
        py -= 0.033 if i < 4 else 0.039

    arrow(ax, x1 + w1 / 2, 0.530, x1 + w1 / 2, 0.507, color=C_ORANGE, lw=1.2)
    arrow(ax, x1 + w1 / 2, 0.345, x1 + w1 / 2, 0.324, color=C_ORANGE, lw=1.2)

    # =========================================================================
    # STAGE II CONTENT
    # =========================================================================
    x2, w2 = 0.358, 0.284
    rounded_box(ax, x2, 0.530, w2, 0.320, fc="white", ec=C_BLUE_BD, lw=0.9, r=0.010, zorder=2)
    place_image(ax, insets[1], x2 + 0.008, 0.565, w2 - 0.016, 0.275, zorder=3)
    ax.text(x2 + w2 / 2, 0.546, "StereoMIS Kinematics & 20-Hz Homography Chaining",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=4)

    rounded_box(ax, x2, 0.312, w2, 0.193, fc="white", ec=C_BORDER, lw=0.85, r=0.010, zorder=2)
    ax.text(x2 + 0.010, 0.485, "1. Ground-Truth Identifiability & Chaining (E2–E4)",
            ha="left", va="center", fontsize=7.25, fontweight="bold", color=C_BLUE, zorder=4)
    e2_txt = (
        r"• StereoMIS (10 seqs, 3,156 pairs): tissue drifts 6.3–12.9 px/s" + "\n" +
        r"   coherently ($c_4=0.88$–$1.00$) while the camera is still." + "\n" +
        r"• 20-Hz sparse chaining lifts fast ($\geq 30$ px) skill $0.05 \rightarrow 0.77$," + "\n" +
        r"   matching 1-s RAFT (0.74), yet fails if $v_{\mathrm{cam}} < 30$ px/s." + "\n" +
        r"• Simulator v3 (3,072 pairs $\times 3$): support & rigidity break RANSAC."
    )
    ax.text(x2 + 0.010, 0.394, e2_txt, ha="left", va="center",
            fontsize=6.35, color=C_INK, linespacing=1.38, zorder=4)

    rounded_box(ax, x2, 0.052, w2, 0.236, fc="white", ec=C_BLUE_BD, lw=0.85, r=0.010, zorder=2)
    ax.text(x2 + 0.010, 0.268, "2. Controlled 6-Route Fusion Audit at 1 fps (E7)",
            ha="left", va="center", fontsize=7.25, fontweight="bold", color=C_NAVY, zorder=4)
    routes = [
        ("R1  Policy-shift compensation", "Sim: graded by ego err"),
        ("R2  Sim-encoder feature fusion", r"$\leq$ Random enc. (-0.6)"),
        ("R3  Sim-pretrained backbone", "Null (-0.5 AP, p=.25)"),
        ("R4  Compensated flow + FiLM TCN", r"Null ($\pm 0.1$ AP, 0/5)"),
        ("R5  Fixed-aperture ego pretrain", "Negative (-0.3 to -11.8)"),
        ("R6  Camera-motion augmentation", "Hurts (-2.8 AP, p=.029)"),
    ]
    ry = 0.233
    for rname, rres in routes:
        ax.text(x2 + 0.010, ry, rname, ha="left", va="center", fontsize=6.2, color=C_INK, fontweight="bold", zorder=4)
        ax.text(x2 + w2 - 0.010, ry, rres, ha="right", va="center", fontsize=6.1, color=C_SLATE, zorder=4)
        ry -= 0.032

    arrow(ax, x2 + w2 / 2, 0.530, x2 + w2 / 2, 0.507, color=C_BLUE, lw=1.2)
    arrow(ax, x2 + w2 / 2, 0.312, x2 + w2 / 2, 0.290, color=C_BLUE, lw=1.2)

    # =========================================================================
    # STAGE III CONTENT
    # =========================================================================
    x3, w3 = 0.694, 0.278
    rounded_box(ax, x3, 0.530, w3, 0.320, fc="white", ec=C_VIOLET_BD, lw=0.9, r=0.010, zorder=2)
    place_image(ax, insets[2], x3 + 0.008, 0.565, w3 - 0.016, 0.275, zorder=3)
    ax.text(x3 + w3 / 2, 0.546, r"Heterogeneous Visual Streams $\rightarrow$ Temporal Fusion",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=4)

    rounded_box(ax, x3, 0.312, w3, 0.193, fc="white", ec=C_BORDER, lw=0.85, r=0.010, zorder=2)
    ax.text(x3 + 0.010, 0.485, "1. Why Constant Gain Beats Discounting (E8)",
            ha="left", va="center", fontsize=7.2, fontweight="bold", color=C_VIOLET, zorder=4)
    e8_txt = (
        r"• Transition hazard $\Pr(y_t\neq y_{t-1})$ jumps $5.3\times$ (2.6% $\rightarrow$ 14.1%)." + "\n" +
        r"• Motion discounting ($m_0=30$ px) collapses Q5 transition AP" + "\n" +
        r"   by 18–20 pts (R50 $-17.6$, Swin-T $-19.4$, ConvNeXt $-20.0$)." + "\n" +
        r"• Validation-tuned constant gain avoids lag while repairing" + "\n" +
        r"   high-motion loss across CNN, ConvNet, and ViT backbones."
    )
    ax.text(x3 + 0.010, 0.394, e8_txt, ha="left", va="center",
            fontsize=6.35, color=C_INK, linespacing=1.38, zorder=4)

    rounded_box(ax, x3, 0.052, w3, 0.236, fc="white", ec=C_VIOLET_BD, lw=0.95, r=0.010, zorder=2)
    ax.text(x3 + 0.010, 0.268, "2. Leak-Free Cross-Architecture Fusion (E9)",
            ha="left", va="center", fontsize=7.2, fontweight="bold", color=C_NAVY, zorder=4)
    ax.text(x3 + w3 / 2, 0.226,
            r"$p_t^{(\mathbf{w})}=\sum_k w_k p_t^{(k)}, \quad q_t=(1-a)q_{t-1}+a\,p_t^{(\mathbf{w})}$",
            ha="center", va="center", fontsize=7.2, color=C_VIOLET, zorder=4)
    res_txt = (
        r"• Backbones: ResNet-50 (3 seeds) + ConvNeXt-T + Swin-T" + "\n" +
        r"• Zero test leakage: $(\mathbf{w}, a)$ tuned strictly on 5 val videos/fold" + "\n" +
        r"• Online causal fusion: 95.2% Instr. AP, 70.7% Verb (89.9% in Q5)" + "\n" +
        r"• Offline zero-phase bi-EMA: 95.9% Instr., 71.9% Verb (beats SOTA)"
    )
    ax.text(x3 + 0.010, 0.128, res_txt, ha="left", va="center",
            fontsize=6.35, color=C_INK, linespacing=1.42, zorder=4)

    arrow(ax, x3 + w3 / 2, 0.530, x3 + w3 / 2, 0.507, color=C_VIOLET, lw=1.2)
    arrow(ax, x3 + w3 / 2, 0.312, x3 + w3 / 2, 0.290, color=C_VIOLET, lw=1.2)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
