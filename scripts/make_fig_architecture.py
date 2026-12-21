"""Publication-grade System & Neural Architecture Diagram (Figure 2).

Designed in clean CVPR / IEEE TMI / ESWA engineering diagram style:
  - Pure white canvas, crisp minimal borders, subtle semantic color coding.
  - Clear visual separation between OURS (solid frames) and diagnostic
    comparators (compact dashed grey box).
  - Explicit tensor dimensions, equations, parameter counts, and A100 FPS.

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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fig_3d_primitives import crop_surgical_frame, render_flow_field  # noqa: E402

ROOT = HERE.parent
OUT_PDF = ROOT / "paper/figs/fig_architecture.pdf"
OUT_PNG = ROOT / "paper/figs/fig_architecture.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
})

C = {
    "ink": "#1A202C",
    "muted": "#4A5568",
    "line": "#334155",
    "border": "#CBD5E1",
    "cnn_fc": "#EDF2F7", "cnn_ec": "#64748B",
    "cnx_fc": "#EBF8FF", "cnx_ec": "#2B6CB0",
    "vit_fc": "#F5F0FF", "vit_ec": "#6B46C1",
    "fus_fc": "#F0FDF4", "fus_ec": "#2F855A",
    "cal_fc": "#FFFBEB", "cal_ec": "#B7791F",
    "trk_fc": "#F2F8FC", "trk_ec": "#1E5AA8",
    "aud_fc": "#F8FAFC", "aud_ec": "#94A3B8",
}


def box(ax, x, y, w, h, fc="white", ec="#94A3B8", lw=0.85, ls="-", r=0.004, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, col=C["line"], lw=1.2, ms=9.2, ls="-", rad=0.0, zorder=10):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.52,head_width=0.30",
        mutation_scale=ms,
        connectionstyle=f"arc3,rad={rad}",
        color=col, lw=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def img_tile(ax, arr, x, y, w, h, ec=C["border"], lw=0.75, zorder=5):
    ax.imshow(arr, extent=(x, x + w, y, y + h), aspect="auto", interpolation="bilinear", zorder=zorder)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ec, linewidth=lw, zorder=zorder + 1))


def op_node(ax, cx, cy, sym, r=0.013, asp=2.1, ec=C["ink"], fc="white", fs=6.8, zorder=9):
    from matplotlib.patches import Ellipse
    el = Ellipse((cx, cy), width=2 * r / asp, height=2 * r, facecolor=fc, edgecolor=ec, lw=1.0, zorder=zorder)
    ax.add_patch(el)
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=C["ink"], zorder=zorder + 1)


def draw_pyramid_blocks(ax, x0, yc, w_tot, h_max, fc, ec, zorder=5):
    """Crisp flat-vector 4-stage hierarchical encoder representation."""
    widths = [0.015, 0.018, 0.022, 0.026]
    heights = [h_max, h_max * 0.78, h_max * 0.58, h_max * 0.42]
    gap = (w_tot - sum(widths)) / 3.0
    cx = x0
    for i, (bw, bh) in enumerate(zip(widths, heights)):
        box(ax, cx, yc - bh / 2, bw, bh, fc=fc, ec=ec, lw=0.75, r=0.002, zorder=zorder)
        if i < 3:
            ax.plot([cx + bw, cx + bw + gap], [yc, yc], color=ec, lw=0.85, zorder=zorder - 1)
        cx += bw + gap
    return cx - gap


def load_assets():
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    qc = np.load(ROOT / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)
    sm_clip = np.load(ROOT / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)
    f_prev = crop_surgical_frame(ag["imgs_prev"][2], 0.14, 0.06)
    f_curr = crop_surgical_frame(ag["imgs_curr"][2], 0.14, 0.06)
    sm_mask = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_mask_overlay.jpg").convert("RGB"))
    return {"f_prev": f_prev, "f_curr": f_curr, "sm_mask": sm_mask, "qc": qc, "sm_clip": sm_clip}


def add_filter_inset(fig, rect, qc):
    t = np.arange(len(qc["frames"]))
    r50 = qc["r50_i"].astype(float)
    fon = qc["f3_on_i"].astype(float)
    foff = qc["f3_off_i"].astype(float)
    gt = qc["gt_i"].astype(float)
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    ax.fill_between(t, 0, gt, color="#E2E8F0", alpha=0.7)
    ax.plot(t, r50, ":", color="#94A3B8", lw=0.85, label="1-f")
    ax.plot(t, fon, "--", color=C["cnx_ec"], lw=1.2, label="EMA")
    ax.plot(t, foff, "-", color=C["fus_ec"], lw=1.4, label="bi-EMA")
    ax.set_xlim(0, len(t) - 1); ax.set_ylim(-0.18, 1.08)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(C["border"]); sp.set_linewidth(0.7)
    ax.legend(loc="lower left", ncol=3, fontsize=4.6, frameon=True, facecolor="white",
              edgecolor="none", handlelength=1.0, columnspacing=0.45, borderpad=0.14)
    ax.set_title("VID02 Score Stream (Online vs. Offline)", fontsize=5.3, fontweight="bold", color=C["ink"], pad=2.0)


def add_traj_inset(fig, rect, sm_clip):
    gt = sm_clip["cam_gt_xy"]
    ch = sm_clip["cam_sp20_xy"]
    s1 = sm_clip["cam_sp1s_xy"]
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    ax.plot(s1[:, 0], s1[:, 1], ":", color="#94A3B8", lw=0.95, marker="o", ms=1.8, label="1-s direct")
    ax.plot(gt[:, 0], gt[:, 1], "-", color=C["ink"], lw=1.35, label="GT kinematics")
    ax.plot(ch[:, 0], ch[:, 1], "--", color=C["trk_ec"], lw=1.35, label="MAF-Track")
    ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(C["border"]); sp.set_linewidth(0.7)
    ax.legend(loc="lower left", fontsize=4.65, frameon=True, facecolor="white",
              edgecolor="none", handlelength=1.1, borderpad=0.15, labelspacing=0.12)
    ax.set_title("5-s StereoMIS Camera Path", fontsize=5.3, fontweight="bold", color=C["ink"], pad=2.0)


def build():
    A = load_assets()
    fw, fh = 13.2, 6.25
    asp = fw / fh
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL (a): Proposed MAF / MAF-Lite 1-fps Recognition Pipeline (OURS)
    # =========================================================================
    ty, th = 0.375, 0.610
    box(ax, 0.008, ty, 0.984, th, fc="white", ec=C["ink"], lw=1.0, r=0.006, zorder=1)
    ax.text(0.018, ty + th - 0.025,
            "(a) Proposed 1-fps Recognition Architecture: MAF (3-Family, 33.3 FPS) & MAF-Lite (2-Family, 45.0 FPS) — Zero Optical Flow at Inference",
            ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["ink"], zorder=4)
    ax.plot([0.008, 0.992], [ty + th - 0.048, ty + th - 0.048], color=C["border"], lw=0.8, zorder=3)

    cy = ty + 0.018
    ch = th - 0.082
    y_mid = cy + ch * 0.52

    # --- Col 1: Input Frame Sequence ---
    c0x, c0w = 0.018, 0.108
    ax.text(c0x + c0w / 2, cy + ch - 0.012, "Input RGB Stream", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=C["ink"])
    img_tile(ax, A["f_prev"], c0x + 0.008, cy + 0.258, 0.072, 0.175, ec=C["border"], lw=0.8, zorder=4)
    img_tile(ax, A["f_curr"], c0x + 0.026, cy + 0.232, 0.074, 0.175, ec=C["ink"], lw=0.9, zorder=5)
    ax.text(c0x + c0w / 2, cy + 0.194, r"$I_t \in \mathbb{R}^{448\times 448\times 3}$" + "\n1-fps Endoscopic RGB",
            ha="center", va="center", fontsize=5.55, color=C["ink"], linespacing=1.3)
    box(ax, c0x + 0.004, cy + 0.026, c0w - 0.008, 0.118, fc="#F8FAFC", ec=C["border"], lw=0.75, ls="--", r=0.004, zorder=3)
    ax.text(c0x + c0w / 2, cy + 0.085,
            "Flow-Free Design\nNo 1-fps homography\nor optical flow computed\nduring recognition",
            ha="center", va="center", fontsize=5.15, color=C["muted"], linespacing=1.32, zorder=4)

    # --- Col 2: Stage 1 Heterogeneous Encoders + 4-Task Heads ---
    c1x, c1w = 0.150, 0.278
    ax.text(c1x + c1w / 2, cy + ch - 0.012, "Stage 1: Heterogeneous Encoders & 4-Task Heads (Eq. 10)",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=C["ink"])

    rows = [
        ("ResNet-50 (CNN)",    "23.8M | 2048-d", C["cnn_fc"], C["cnn_ec"], cy + 0.348),
        ("ConvNeXt-T (7×7 DW)","27.9M | 768-d",  C["cnx_fc"], C["cnx_ec"], cy + 0.194),
        ("Swin-T (ViT)",       "27.6M | 768-d",  C["vit_fc"], C["vit_ec"], cy + 0.040),
    ]
    row_ys = []
    for name, spec, ffc, fec, ry in rows:
        rh = 0.132
        box(ax, c1x + 0.004, ry, c1w - 0.008, rh, fc="white", ec=fec, lw=0.9, r=0.004, zorder=3)
        ax.text(c1x + 0.012, ry + rh - 0.020, f"{name}  ({spec})",
                ha="left", va="center", fontsize=5.6, fontweight="bold", color=C["ink"], zorder=5)
        yc_r = ry + 0.052
        end_x = draw_pyramid_blocks(ax, c1x + 0.014, yc_r, w_tot=0.140, h_max=0.068, fc=ffc, ec=fec, zorder=5)
        # 4 parallel linear task heads
        hx = c1x + 0.174
        box(ax, hx, ry + 0.014, 0.092, 0.082, fc="#F8FAFC", ec=C["border"], lw=0.7, r=0.003, zorder=4)
        ax.text(hx + 0.046, ry + 0.082, "4-Task Linear Heads", ha="center", va="center", fontsize=4.95, fontweight="bold", color=C["ink"], zorder=5)
        for hi, (tl, tw) in enumerate([("I:6", 0.016), ("V:10", 0.018), ("T:15", 0.018), ("IVT:100", 0.024)]):
            bx = hx + 0.004 + hi * 0.021
            box(ax, bx, ry + 0.022, 0.019, 0.042, fc=ffc, ec=fec, lw=0.6, r=0.002, zorder=5)
            ax.text(bx + 0.0095, ry + 0.043, tl.split(":")[0], ha="center", va="center", fontsize=4.6, fontweight="bold", color=C["ink"], zorder=6)
        arrow(ax, end_x + 0.002, yc_r, hx - 0.002, yc_r, col=fec, lw=1.0, ms=7.8)
        row_ys.append(yc_r)

    # Dashed bracket marking MAF-Lite (ConvNeXt-T + Swin-T)
    box(ax, c1x - 0.002, cy + 0.032, c1w + 0.004, 0.302, fc="none", ec=C["fus_ec"], lw=1.0, ls="--", r=0.005, zorder=6)
    ax.text(c1x + c1w - 0.006, cy + 0.022, "MAF-Lite subset (55.5M, 45.0 FPS)",
            ha="right", va="top", fontsize=5.15, fontweight="bold", color=C["fus_ec"], zorder=7)

    # Distribution arrows from input to 3 backbones
    xm0 = c0x + c0w + 0.011
    ax.plot([c0x + c0w + 0.002, xm0], [row_ys[1], row_ys[1]], color=C["line"], lw=1.2, zorder=8)
    ax.plot([xm0, xm0], [row_ys[2], row_ys[0]], color=C["line"], lw=1.2, zorder=8)
    for ry_c in row_ys:
        arrow(ax, xm0, ry_c, c1x + 0.003, ry_c, col=C["line"], lw=1.15, ms=8.5)

    # --- Col 3: Stage 2 Simplex Score Fusion ---
    c2x, c2w = 0.452, 0.148
    ax.text(c2x + c2w / 2, cy + ch - 0.012, "Stage 2: Score Fusion",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=C["ink"])
    box(ax, c2x, cy + 0.036, c2w, ch - 0.072, fc=C["fus_fc"], ec=C["fus_ec"], lw=0.9, r=0.005, zorder=2)

    # Fusion nodes
    op_node(ax, c2x + 0.044, row_ys[1], r"$\Sigma_w$", r=0.017, asp=asp, ec=C["fus_ec"], fc="white", fs=6.8)
    # Connect 3 rows into Sigma_w
    xm1 = c1x + c1w + 0.012
    for ry_c, col_c in zip(row_ys, [C["cnn_ec"], C["cnx_ec"], C["vit_ec"]]):
        ax.plot([c1x + c1w - 0.002, xm1], [ry_c, ry_c], color=col_c, lw=1.05, zorder=8)
    ax.plot([xm1, xm1], [row_ys[2], row_ys[0]], color=C["line"], lw=1.15, zorder=8)
    arrow(ax, xm1, row_ys[1], c2x + 0.035, row_ys[1], col=C["fus_ec"], lw=1.25, ms=9.0)

    # Fused tensor box
    box(ax, c2x + 0.078, row_ys[1] - 0.068, 0.056, 0.136, fc="white", ec=C["fus_ec"], lw=0.85, r=0.003, zorder=4)
    ax.text(c2x + 0.106, row_ys[1] + 0.022, r"$p_t^{(\mathbf{w})}$" + "\n" + r"$\ell_t^{(\mathbf{w})}$",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=C["ink"], linespacing=1.45, zorder=5)
    ax.text(c2x + 0.106, row_ys[1] - 0.044, r"$T\times 131$", ha="center", va="center", fontsize=5.3, color=C["muted"], zorder=5)
    arrow(ax, c2x + 0.053, row_ys[1], c2x + 0.077, row_ys[1], col=C["fus_ec"], lw=1.15, ms=8.5)

    ax.text(c2x + c2w / 2, cy + 0.132,
            r"$\mathbf{w}\in\Delta^{M-1}$ (Eq. 11)" + "\nStrict val-only tuning\n(5 val videos / fold)\n43.6% unique errors",
            ha="center", va="center", fontsize=5.2, color=C["ink"], linespacing=1.35, zorder=5)

    # --- Col 4: Stage 3 Hazard-Aware Temporal Filtering ---
    c3x, c3w = 0.622, 0.186
    ax.text(c3x + c3w / 2, cy + ch - 0.012, "Stage 3: Hazard-Aware Filtering",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=C["ink"])
    box(ax, c3x, cy + 0.036, c3w, ch - 0.072, fc="white", ec=C["border"], lw=0.9, r=0.005, zorder=2)
    add_filter_inset(fig, [c3x + 0.011, cy + 0.252, c3w - 0.022, 0.182], A["qc"])

    # Two operating modes cleanly boxed
    box(ax, c3x + 0.008, cy + 0.140, c3w - 0.016, 0.088, fc=C["cnx_fc"], ec=C["cnx_ec"], lw=0.75, r=0.003, zorder=3)
    ax.text(c3x + c3w / 2, cy + 0.205, "MAF-Online (Causal EMA, Eqs. 14 & 16)", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=C["trk_ec"], zorder=5)
    ax.text(c3x + c3w / 2, cy + 0.165, r"$q_t = (1-a)q_{t-1} + a\,p_t^{(\mathbf{w})}$" + "  (0 future frames)\nConstant / hazard-boosted gain (no Q5 lag)",
            ha="center", va="center", fontsize=4.95, color=C["ink"], linespacing=1.28, zorder=5)

    box(ax, c3x + 0.008, cy + 0.044, c3w - 0.016, 0.086, fc=C["fus_fc"], ec=C["fus_ec"], lw=0.75, r=0.003, zorder=3)
    ax.text(c3x + c3w / 2, cy + 0.108, "MAF-Offline MS (Zero-Phase, Eq. 20)", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=C["fus_ec"], zorder=5)
    ax.text(c3x + c3w / 2, cy + 0.068, r"$q_t^{\mathrm{ms}} = \beta q_t^{\mathrm{bi}}(a_{\mathrm{slow}}) + (1-\beta)q_t^{\mathrm{bi}}(a_{\mathrm{fast}})$" + "\nZero phase lag & strictly lower variance (Eq. 19)",
            ha="center", va="center", fontsize=4.9, color=C["ink"], linespacing=1.28, zorder=5)

    # --- Col 5: Stage 4 Hierarchical Calibration & Output ---
    c4x, c4w = 0.830, 0.152
    ax.text(c4x + c4w / 2, cy + ch - 0.012, "Stage 4: hCal & Output",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=C["ink"])
    box(ax, c4x, cy + 0.036, c4w, ch - 0.072, fc=C["cal_fc"], ec=C["cal_ec"], lw=0.9, r=0.005, zorder=2)

    box(ax, c4x + 0.008, cy + 0.258, c4w - 0.016, 0.186, fc="white", ec=C["cal_ec"], lw=0.75, r=0.003, zorder=3)
    ax.text(c4x + c4w / 2, cy + 0.422, "Hierarchical Calibration (hCal)", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color="#975A16", zorder=5)
    ax.text(c4x + c4w / 2, cy + 0.340,
            r"$S_{t,j}^{\mathrm{hcal}} = \mu_j(\lambda q^{\mathrm{IVT}}+(1-\lambda)q^{\mathrm{log}})^{g_0}$" + "\n"
            + r"$\times\;[(q^I)^{w_I}(q^V)^{w_V}(q^T)^{w_T}]^{1-g_0}$" + "\n(Eq. 22) + optional RTAD (Eq. 23)",
            ha="center", va="center", fontsize=4.95, color=C["ink"], linespacing=1.42, zorder=5)

    arrow(ax, c4x + c4w / 2, cy + 0.256, c4x + c4w / 2, cy + 0.222, col=C["cal_ec"], lw=1.25, ms=9.0)

    box(ax, c4x + 0.008, cy + 0.044, c4w - 0.016, 0.176, fc="white", ec=C["ink"], lw=0.8, r=0.003, zorder=3)
    ax.text(c4x + c4w / 2, cy + 0.198, "6 Official Task Scores", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(c4x + c4w / 2, cy + 0.116,
            "6 Instruments ($\mathrm{AP}_I$)\n10 Verbs ($\mathrm{AP}_V$)\n15 Targets ($\mathrm{AP}_T$)\nPairs ($\mathrm{AP}_{IV}, \mathrm{AP}_{IT}$, Eq. 24)\n100 Triplets ($\mathrm{AP}_{IVT}$)",
            ha="center", va="center", fontsize=5.15, color=C["ink"], linespacing=1.32, zorder=5)

    # Horizontal stage arrows
    arrow(ax, c2x + c2w + 0.002, row_ys[1], c3x - 0.002, row_ys[1], col=C["line"], lw=1.4, ms=10.0)
    arrow(ax, c3x + c3w + 0.002, row_ys[1], c4x - 0.002, row_ys[1], col=C["line"], lw=1.4, ms=10.0)

    # =========================================================================
    # PANEL (b): Video-Rate Geometric Stabilizer MAF-Track (OURS, Left 57%)
    # =========================================================================
    by, bh = 0.016, 0.338
    b1x, b1w = 0.008, 0.566
    box(ax, b1x, by, b1w, bh, fc=C["trk_fc"], ec=C["trk_ec"], lw=1.0, r=0.006, zorder=1)
    ax.text(b1x + 0.012, by + bh - 0.024,
            "(b) Proposed Video-Rate Branch: MAF-Track (≥20 Hz Chained Homography Stabilizer, GPU-Free)",
            ha="left", va="center", fontsize=7.0, fontweight="bold", color=C["trk_ec"], zorder=4)
    ax.plot([b1x, b1x + b1w], [by + bh - 0.046, by + bh - 0.046], color="#BFD7EE", lw=0.8, zorder=3)

    # 4 crisp blocks across MAF-Track
    my = by + 0.022
    mh = bh - 0.084
    # M1: Frame + Aperture
    box(ax, b1x + 0.010, my, 0.114, mh, fc="white", ec=C["trk_ec"], lw=0.75, r=0.004, zorder=3)
    img_tile(ax, A["sm_mask"], b1x + 0.017, my + 0.084, 0.100, 0.152, ec=C["border"], lw=0.6, zorder=4)
    ax.text(b1x + 0.067, my + 0.042, "1. Eroded Aperture $\Omega$\n20–60 Hz Video + Mask",
            ha="center", va="center", fontsize=5.15, color=C["ink"], linespacing=1.25, zorder=5)

    # M2: Sparse LK + Gated RANSAC
    box(ax, b1x + 0.144, my, 0.128, mh, fc="white", ec=C["trk_ec"], lw=0.75, r=0.004, zorder=3)
    ax.text(b1x + 0.208, my + 0.214, "2. Gated Step Homography", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=C["trk_ec"], zorder=5)
    ax.text(b1x + 0.208, my + 0.126,
            "Shi-Tomasi corners\nPyramidal LK flow\n8-DOF RANSAC (3 px)\nGate: ≥20 inliers,\nratio > 0.30, else $I_3$",
            ha="center", va="center", fontsize=5.05, color=C["ink"], linespacing=1.32, zorder=5)
    ax.text(b1x + 0.208, my + 0.024, "99.7% pass rate", ha="center", va="center",
            fontsize=5.1, fontweight="bold", color=C["fus_ec"], zorder=5)

    # M3: Inverse Chain & Tool Projection
    box(ax, b1x + 0.292, my, 0.130, mh, fc="white", ec=C["trk_ec"], lw=0.75, r=0.004, zorder=3)
    ax.text(b1x + 0.357, my + 0.214, "3. Inverse Chain & Proj.", ha="center", va="center",
            fontsize=5.35, fontweight="bold", color=C["trk_ec"], zorder=5)
    ax.text(b1x + 0.357, my + 0.138,
            r"$\hat{H}_{0\leftarrow t} = \hat{H}_1^{-1}\hat{H}_2^{-1}\cdots\hat{H}_t^{-1}$" + "\n(Eq. 7)\n\n"
            + r"$\hat{u}_t^{\mathrm{tis}} = \pi(\hat{H}_{0\leftarrow t}\tilde{u}_t^{\mathrm{cam}})$" + "\n(Eq. 8)",
            ha="center", va="center", fontsize=5.35, color=C["ink"], linespacing=1.22, zorder=5)
    ax.text(b1x + 0.357, my + 0.024, "Lipschitz bound (Eq. 9)", ha="center", va="center",
            fontsize=5.0, color=C["muted"], zorder=5)

    # M4: Stabilized Trajectory Plot
    add_traj_inset(fig, [b1x + 0.440, my + 0.044, 0.116, mh - 0.068], A["sm_clip"])
    ax.text(b1x + 0.498, my + 0.016, "Cam ATE −60.1% | Tool −31–39%",
            ha="center", va="center", fontsize=5.0, fontweight="bold", color=C["trk_ec"], zorder=5)

    ym_b = my + mh / 2
    arrow(ax, b1x + 0.124, ym_b, b1x + 0.144, ym_b, col=C["trk_ec"], lw=1.25, ms=9.0)
    arrow(ax, b1x + 0.272, ym_b, b1x + 0.292, ym_b, col=C["trk_ec"], lw=1.25, ms=9.0)
    arrow(ax, b1x + 0.422, ym_b, b1x + 0.439, ym_b, col=C["trk_ec"], lw=1.25, ms=9.0)

    # =========================================================================
    # PANEL (c): Diagnostic Audit Comparators (Evaluated in E3 & E7, Right 40%)
    # =========================================================================
    b2x, b2w = 0.592, 0.400
    box(ax, b2x, by, b2w, bh, fc=C["aud_fc"], ec=C["aud_ec"], lw=0.95, ls="--", r=0.006, zorder=1)
    ax.text(b2x + 0.012, by + bh - 0.024,
            "(c) Diagnostic Audit Comparators (Evaluated Against MAF in E3 & E7)",
            ha="left", va="center", fontsize=6.8, fontweight="bold", color=C["muted"], zorder=4)
    ax.plot([b2x, b2x + b2w], [by + bh - 0.046, by + bh - 0.046], color=C["border"], lw=0.8, ls="--", zorder=3)

    # Sub-block c1: StillNet Dual-Head U-Net (E3, R2, R3)
    c1_y, c1_h = by + 0.156, 0.124
    box(ax, b2x + 0.010, c1_y, b2w - 0.020, c1_h, fc="white", ec=C["border"], lw=0.8, r=0.004, zorder=3)
    ax.text(b2x + 0.018, c1_y + c1_h - 0.018,
            "StillNet Dual-Head U-Net (E3 Identifiability & Routes R2/R3)",
            ha="left", va="center", fontsize=5.55, fontweight="bold", color=C["ink"], zorder=5)
    # Compact 5-block U-Net schematic
    ux0 = b2x + 0.020
    uyc = c1_y + 0.039
    for ui, (uw, uh, ul) in enumerate([(0.024, 0.056, "32"), (0.024, 0.044, "64"), (0.028, 0.032, "128"), (0.024, 0.044, "64"), (0.024, 0.056, "32")]):
        ux = ux0 + ui * 0.032
        box(ax, ux, uyc - uh / 2, uw, uh, fc="#EDF2F7" if ui != 2 else "#CBD5E1", ec=C["muted"], lw=0.65, r=0.002, zorder=4)
        ax.text(ux + uw / 2, uyc, ul, ha="center", va="center", fontsize=4.8, fontweight="bold", color=C["ink"], zorder=5)
        if ui < 4:
            ax.plot([ux + uw, ux + 0.032], [uyc, uyc], color=C["muted"], lw=0.7, zorder=3)
    arrow(ax, ux0 + 0.012, uyc + 0.031, ux0 + 0.140, uyc + 0.031, col=C["muted"], lw=0.8, ms=6.0, ls="--", rad=-0.11)
    ax.text(b2x + 0.282, c1_y + 0.049,
            "Dual heads: Still mask $\\hat{\\mathcal{R}}$ + 8-DOF offsets\n"
            "Result: Outperforms RANSAC at $\\alpha \\leq 0.3$,\n"
            "but R2/R3 clinical transfer ≤ random ctrl",
            ha="center", va="center", fontsize=4.95, color=C["muted"], linespacing=1.28, zorder=5)
    arrow(ax, ux0 + 0.156, uyc, b2x + 0.194, uyc, col=C["muted"], lw=0.95, ms=7.0)

    # Sub-block c2: Causal Dilated TCN + FiLM & Neural Sequence Heads (R4, E9)
    c2_y, c2_h = by + 0.018, 0.124
    box(ax, b2x + 0.010, c2_y, b2w - 0.020, c2_h, fc="white", ec=C["border"], lw=0.8, r=0.004, zorder=3)
    ax.text(b2x + 0.018, c2_y + c2_h - 0.018,
            "Causal Dilated TCN + FiLM & 5 Neural Sequence Heads (R4, E7, E9)",
            ha="left", va="center", fontsize=5.55, fontweight="bold", color=C["ink"], zorder=5)
    # Compact 4-layer dilated stack
    tx0 = b2x + 0.020
    for si, (sy_off, sl) in enumerate([(0.012, "d=1"), (0.032, "d=2,4"), (0.052, "d=8,16"), (0.072, "d=32")]):
        box(ax, tx0, c2_y + sy_off, 0.072, 0.016, fc="#EDF2F7", ec=C["muted"], lw=0.65, r=0.002, zorder=4)
        ax.text(tx0 + 0.036, c2_y + sy_off + 0.008, sl, ha="center", va="center", fontsize=4.6, color=C["ink"], zorder=5)
    box(ax, tx0 + 0.086, c2_y + 0.024, 0.058, 0.056, fc="#FFF5F5", ec="#E5989B", lw=0.65, r=0.003, zorder=4)
    ax.text(tx0 + 0.115, c2_y + 0.052, "FiLM\nGate\n(Flow)", ha="center", va="center", fontsize=4.8, color="#9B2C2C", linespacing=1.15, zorder=5)
    arrow(ax, tx0 + 0.086, c2_y + 0.052, tx0 + 0.073, c2_y + 0.052, col="#9B2C2C", lw=0.9, ms=6.8)
    ax.text(b2x + 0.278, c2_y + 0.052,
            "150 TCN runs + MS-TCN / GRU / BiGRU /\n"
            "Bi-Trans / RTAD on identical 3-BB streams\n"
            "Result: Flow=null; trails MAF by 3.2–5.4 IVT AP",
            ha="center", va="center", fontsize=4.95, color=C["muted"], linespacing=1.28, zorder=5)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
