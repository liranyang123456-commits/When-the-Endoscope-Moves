"""Publication-grade Conceptual Framework & Dual-Regime Paradigm (Figure 1).

Designed in clean IEEE TMI / Medical Image Analysis / ESWA vector style:
  - Pure white canvas, crisp thin-line containers, restrained semantic colors.
  - ZERO AI-generated 3D clipart: uses genuine clinical/robotic frames,
    clean mathematical equations, and real empirical plots from results/.
  - Clearly conveys our core thesis: Sampling-Rate & Transition-Hazard Duality
    -> Regime I (Video-Rate MAF-Track) vs. Regime II (1-fps Score-Space MAF).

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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fig_3d_primitives import crop_surgical_frame, render_flow_field  # noqa: E402

ROOT = HERE.parent
OUT_PDF = ROOT / "paper/figs/fig_framework.pdf"
OUT_PNG = ROOT / "paper/figs/fig_framework.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
})

# Restrained publication palette (Nature / IEEE TMI style)
C = {
    "ink": "#1A202C",
    "muted": "#4A5568",
    "line": "#334155",
    "border": "#CBD5E1",
    "diag_bg": "#FFF8F6",      # Subtle warm tint for problem/diagnosis
    "diag_bd": "#D97757",
    "diag_acc": "#C0392B",
    "reg1_bg": "#F2F8FC",      # Muted steel-teal tint for Regime I (MAF-Track)
    "reg1_bd": "#2B6CB0",
    "reg1_acc": "#1E5AA8",
    "reg2_bg": "#F3FAF6",      # Muted sage-green tint for Regime II (MAF 1-fps)
    "reg2_bd": "#2F855A",
    "reg2_acc": "#236B46",
    "out_bg": "#F8FAFC",       # Neutral slate for validated outcomes
    "out_bd": "#64748B",
    "amber": "#B7791F",
}


def box(ax, x, y, w, h, fc="white", ec="#94A3B8", lw=0.9, ls="-", r=0.005, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def sec_header(ax, x, y, w, h, tag, title, col, bg, zorder=4):
    box(ax, x, y, w, h, fc=bg, ec=col, lw=0.85, r=0.004, zorder=zorder)
    ax.text(
        x + 0.007, y + h / 2, tag,
        ha="left", va="center", fontsize=7.3, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", fc=col, ec="none"),
        zorder=zorder + 2,
    )
    ax.text(
        x + 0.032, y + h / 2, title,
        ha="left", va="center", fontsize=7.5, fontweight="bold", color=C["ink"],
        zorder=zorder + 2,
    )


def arrow(ax, x0, y0, x1, y1, col=C["line"], lw=1.35, ms=10.0, ls="-", rad=0.0, zorder=10):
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


def load_assets():
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    sm_clip = np.load(ROOT / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)
    ch_rgb = crop_surgical_frame(ag["imgs_curr"][2], margin_x=0.14, margin_y=0.06)
    ch_flow = render_flow_field(ag["flow_rgbs"][1], ag["flow_uvs"][1], margin_x=0.14, margin_y=0.06)
    sm_mask = np.asarray(Image.open(ROOT / "data/raw/stereomis_p3_mask_overlay.jpg").convert("RGB"))
    return {"ch_rgb": ch_rgb, "ch_flow": ch_flow, "sm_mask": sm_mask, "sm_clip": sm_clip}


def plot_warp_failure_chart(fig, rect):
    """Real StereoMIS 1-s direct skill vs observed RAFT displacement bands."""
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    bands = ["0-10", "10-20", "20-30", "30-50", "50-80", ">80"]
    skills = [-0.62, -0.42, -0.38, -0.02, 0.43, 0.71]
    x = np.arange(len(bands))
    cols = ["#E5989B" if s < 0 else "#6BA3D6" for s in skills]
    ecs = ["#B83B44" if s < 0 else "#1E5AA8" for s in skills]
    ax.axvspan(-0.5, 3.5, color="#FFF1F0", alpha=0.85, zorder=0)
    ax.axhline(0, color="#334155", lw=0.75, zorder=1)
    ax.bar(x, skills, width=0.62, color=cols, edgecolor=ecs, lw=0.6, zorder=2)
    ax.text(1.5, 0.56, "75.5% of CholecT50\n(<50 px: skill ≤ 0)", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=C["diag_acc"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#E5989B", lw=0.5))
    ax.set_ylim(-0.78, 0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(bands, fontsize=5.1, color=C["ink"])
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.set_yticklabels(["-0.5", "0", "+0.5"], fontsize=5.1, color=C["muted"])
    ax.set_xlabel("1-s Motion (px)", fontsize=5.4, color=C["ink"], labelpad=1.5)
    ax.set_ylabel("Warp Skill", fontsize=5.4, color=C["ink"], labelpad=1.5)
    ax.set_title("1-fps Geometric Failure (E2)", fontsize=5.9, fontweight="bold", color=C["ink"], pad=2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.45)
    ax.set_axisbelow(True)


def plot_hazard_chart(fig, rect):
    """Real CholecT50 Q1-Q5 flip hazard surge (5.32x) & rising optimal gain a*."""
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    qs = np.arange(5)
    haz = [2.64, 3.61, 5.61, 8.58, 14.07]
    astar = [0.516, 0.530, 0.551, 0.581, 0.608]
    ax.bar(qs, haz, width=0.54, color="#FDE2D8", edgecolor=C["diag_bd"], lw=0.65, label="Flip hazard (%)", zorder=2)
    ax.set_ylim(0, 18.5)
    ax.set_xticks(qs)
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=5.2, color=C["ink"])
    ax.set_yticks([0, 7, 14])
    ax.set_yticklabels(["0", "7", "14%"], fontsize=5.0, color=C["muted"])
    ax.set_xlabel("Motion Quintile", fontsize=5.4, color=C["ink"], labelpad=1.5)
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.45)
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    ax2.plot(qs, astar, "-o", color=C["reg2_acc"], lw=1.4, ms=3.2, mec="white", mew=0.4, label=r"Opt. $a_t^*$", zorder=4)
    ax2.set_ylim(0.47, 0.65)
    ax2.set_yticks([0.50, 0.60])
    ax2.set_yticklabels(["0.5", "0.6"], fontsize=5.0, color=C["reg2_acc"])
    ax.text(3.85, 15.6, "5.32×", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C["diag_acc"])
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.set_title("Hazard-Gain Inversion (E8)", fontsize=5.9, fontweight="bold", color=C["ink"], pad=2.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=4.7, frameon=True,
              facecolor="white", edgecolor="none", handlelength=1.0, borderpad=0.15, labelspacing=0.15)


def plot_stereo_traj_inset(fig, rect, sm_clip):
    """Real StereoMIS 5-s instrument trajectory stabilization."""
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    ig = sm_clip["inst_gt_xy"]
    ic = sm_clip["inst_sp20_xy"]
    ir = sm_clip["inst_raw_xy"]
    ax.plot(ir[:, 0], ir[:, 1], ":", color="#94A3B8", lw=1.15, label="Raw cam.")
    ax.plot(ig[:, 0], ig[:, 1], "-", color=C["ink"], lw=1.55, label="GT tissue")
    ax.plot(ic[:, 0], ic[:, 1], "--", color=C["reg1_acc"], lw=1.45, label="MAF-Track")
    ax.scatter([ig[0, 0]], [ig[0, 1]], s=14, color=C["reg2_acc"], zorder=6)
    ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(C["border"])
        sp.set_linewidth(0.7)
    ax.legend(loc="lower left", fontsize=4.85, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none", handlelength=1.2, borderpad=0.15, labelspacing=0.15)
    ax.set_title("StereoMIS 5-s Tool Trajectory", fontsize=5.8, fontweight="bold", color=C["ink"], pad=2.0)


def plot_q1q5_recovery_inset(fig, rect):
    """Real CholecT50 Q1->Q5 instrument AP: single-frame drop vs MAF recovery."""
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    qs = np.arange(5)
    r50 = [91.1, 90.4, 89.5, 87.2, 80.7]
    cnx = [93.9, 93.4, 92.6, 90.8, 85.6]
    maf_on = [96.0, 95.8, 95.6, 94.7, 90.1]
    maf_off = [96.7, 96.6, 96.4, 95.7, 91.7]
    ax.plot(qs, r50, ":^", color="#94A3B8", lw=1.0, ms=2.8, label="ResNet-50 (1-f)")
    ax.plot(qs, cnx, "--s", color="#64748B", lw=1.05, ms=2.6, label="ConvNeXt-T (1-f)")
    ax.plot(qs, maf_on, "-o", color=C["reg1_acc"], lw=1.35, ms=3.0, label="MAF-Online")
    ax.plot(qs, maf_off, "-D", color=C["reg2_acc"], lw=1.5, ms=3.0, label="MAF-Offline MS")
    ax.annotate("−10.4", xy=(4, 80.7), xytext=(3.12, 81.3), fontsize=5.1,
                color=C["diag_acc"], fontweight="bold")
    ax.annotate("+11.0", xy=(4, 91.7), xytext=(3.15, 95.3), fontsize=5.1,
                color=C["reg2_acc"], fontweight="bold")
    ax.set_ylim(78.0, 99.5)
    ax.set_xticks(qs)
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=5.1, color=C["ink"])
    ax.set_yticks([80, 88, 96])
    ax.set_yticklabels(["80", "88", "96%"], fontsize=5.0, color=C["muted"])
    ax.set_xlabel("Motion Quintile", fontsize=5.3, color=C["ink"], labelpad=1.2)
    ax.set_ylabel("Instr. AP", fontsize=5.3, color=C["ink"], labelpad=1.2)
    ax.set_title("CholecT50 Q1-Q5 Recovery (E5, E9)", fontsize=5.8, fontweight="bold", color=C["ink"], pad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.45)
    ax.legend(loc="lower left", fontsize=4.55, frameon=True, facecolor="white",
              framealpha=0.92, edgecolor="none", handlelength=1.1, borderpad=0.14, labelspacing=0.14)


def build():
    A = load_assets()
    fw, fh = 13.0, 5.45
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Column geometry (generous white space, zero clutter)
    xA, wA = 0.008, 0.312
    xB, wB = 0.342, 0.422
    xC, wC = 0.786, 0.206
    y0, H = 0.018, 0.964

    # =========================================================================
    # COLUMN (a): Physical Problem & Empirical Diagnosis (C1, C3)
    # =========================================================================
    box(ax, xA, y0, wA, H, fc="white", ec=C["border"], lw=0.95, r=0.006, zorder=1)
    sec_header(ax, xA + 0.007, y0 + H - 0.056, wA - 0.014, 0.048,
               "a", "Endoscopic Motion Entanglement & Diagnosis (C1, C3)",
               C["diag_acc"], C["diag_bg"], zorder=3)

    # Top real-image strip: clinical RGB + RAFT flow + equation
    y_img = 0.655
    img_tile(ax, A["ch_rgb"],  xA + 0.014, y_img, 0.136, 0.235, ec=C["border"], lw=0.8)
    img_tile(ax, A["ch_flow"], xA + 0.162, y_img, 0.136, 0.235, ec=C["border"], lw=0.8)
    ax.text(xA + 0.082, y_img + 0.246, "Clinical Frame $I_t$ (CholecT50)",
            ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C["ink"])
    ax.text(xA + 0.230, y_img + 0.246, "Apparent Flow $F(x)$ (1-s RAFT)",
            ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C["ink"])

    # Crisp physical decomposition bar
    box(ax, xA + 0.014, 0.535, wA - 0.028, 0.104, fc=C["diag_bg"], ec="#E9B5A5", lw=0.75, r=0.004, zorder=3)
    ax.text(xA + wA / 2, 0.614,
            r"$F(x) \;=\; W_H(x) \;+\; S(x) \;+\; \varepsilon(x)$   (Eq. 3)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C["ink"], zorder=4)
    ax.text(xA + wA / 2, 0.566,
            "Camera SE(3) warp + Coherent organ drift (6.3–12.9 px/s) + Tool parallax\n"
            "Fast scope motion cuts tool AP 8.5–10.0 pts (exposure blur = only 7%)",
            ha="center", va="center", fontsize=5.45, color=C["muted"], linespacing=1.35, zorder=4)

    # Bottom empirical evidence charts (side by side)
    plot_warp_failure_chart(fig, [xA + 0.036, 0.145, 0.118, 0.335])
    plot_hazard_chart(fig,       [xA + 0.184, 0.145, 0.114, 0.335])

    # Takeaway footer inside Column (a)
    ax.text(xA + wA / 2, 0.048,
            "Two Broken Assumptions:  (1) 1-fps warps fail <50 px (all 6 routes fail, E7);\n"
            "(2) Motion-discounted EMA collapses Q5 transitions by 17.6–20.0 AP (E8).",
            ha="center", va="center", fontsize=5.45, fontweight="bold", color=C["diag_acc"], linespacing=1.32, zorder=4)

    # =========================================================================
    # COLUMN (b): Dual-Regime Paradigm (Core Theoretical Law & MAF Framework)
    # =========================================================================
    box(ax, xB, y0, wB, H, fc="white", ec=C["border"], lw=0.95, r=0.006, zorder=1)
    sec_header(ax, xB + 0.007, y0 + H - 0.056, wB - 0.014, 0.048,
               "b", "Dual-Regime Motion-Aware Fusion (MAF) Framework (C1, C2, C4)",
               C["ink"], "#F1F5F9", zorder=3)

    # --- Upper Panel: Regime I (Video-Rate Geometry >= 20 Hz) ---
    r1_y, r1_h = 0.525, 0.380
    box(ax, xB + 0.010, r1_y, wB - 0.020, r1_h, fc=C["reg1_bg"], ec=C["reg1_bd"], lw=1.0, r=0.005, zorder=2)
    ax.text(xB + 0.020, r1_y + r1_h - 0.026,
            "Regime I  |  Video-Rate Trajectory Stabilization (≥20 Hz):  MAF-Track (Ours, C2)",
            ha="left", va="center", fontsize=6.55, fontweight="bold", color=C["reg1_acc"], zorder=4)
    ax.text(xB + 0.020, r1_y + r1_h - 0.058,
            r"Identifiability condition (Eq. 6):  $v_{\mathrm{cam}} > v_{\mathrm{tis}}$  &  step shift $\Delta t \cdot v_{\mathrm{cam}} \ll r_{\max}$",
            ha="left", va="center", fontsize=5.65, color=C["muted"], zorder=4)

    # 3 clean sequential engineering blocks inside Regime I
    b1_y, b1_h = r1_y + 0.072, 0.218
    # Step 1: Real StereoMIS + aperture mask
    box(ax, xB + 0.018, b1_y, 0.112, b1_h, fc="white", ec=C["reg1_bd"], lw=0.75, r=0.004, zorder=3)
    img_tile(ax, A["sm_mask"], xB + 0.025, b1_y + 0.070, 0.098, 0.132, ec=C["border"], lw=0.6, zorder=4)
    ax.text(xB + 0.074, b1_y + 0.036, "Eroded Aperture $\Omega$\n20–60 Hz Stream", ha="center", va="center",
            fontsize=5.35, color=C["ink"], linespacing=1.22, zorder=5)

    # Step 2: Gated LK+RANSAC Chain
    box(ax, xB + 0.152, b1_y, 0.122, b1_h, fc="white", ec=C["reg1_bd"], lw=0.75, r=0.004, zorder=3)
    ax.text(xB + 0.213, b1_y + 0.184, "Classical 20-Hz Chain", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=C["reg1_acc"], zorder=5)
    ax.text(xB + 0.213, b1_y + 0.124,
            "Shi-Tomasi + LK\n8-DOF RANSAC Gate\n(≥20 inl., >0.30, $I_3$ fb)",
            ha="center", va="center", fontsize=5.15, color=C["ink"], linespacing=1.28, zorder=5)
    ax.text(xB + 0.213, b1_y + 0.036,
            r"$\hat{H}_{0\leftarrow t} = \hat{H}_1^{-1}\cdots\hat{H}_t^{-1}$",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=C["ink"], zorder=5)

    # Step 3: Tissue-Frame Projection
    box(ax, xB + 0.296, b1_y, 0.108, b1_h, fc="white", ec=C["reg1_bd"], lw=0.75, r=0.004, zorder=3)
    ax.text(xB + 0.350, b1_y + 0.184, "Inverse Projection", ha="center", va="center",
            fontsize=5.65, fontweight="bold", color=C["reg1_acc"], zorder=5)
    ax.text(xB + 0.350, b1_y + 0.118,
            r"$\hat{u}_t^{\mathrm{tis}} = \pi(\hat{H}_{0\leftarrow t}\tilde{u}_t^{\mathrm{cam}})$" + "\n(Eqs. 7–9)",
            ha="center", va="center", fontsize=5.7, color=C["ink"], linespacing=1.35, zorder=5)
    ax.text(xB + 0.350, b1_y + 0.036,
            "GPU-Free (CPU RT)\n99.7% Step Accept",
            ha="center", va="center", fontsize=5.2, fontweight="bold", color=C["reg1_acc"], linespacing=1.2, zorder=5)

    arrow(ax, xB + 0.130, b1_y + b1_h / 2, xB + 0.152, b1_y + b1_h / 2, col=C["reg1_acc"], lw=1.3, ms=9.5)
    arrow(ax, xB + 0.274, b1_y + b1_h / 2, xB + 0.296, b1_y + b1_h / 2, col=C["reg1_acc"], lw=1.3, ms=9.5)

    ax.text(xB + wB / 2, r1_y + 0.034,
            "Overcomes 1-s track loss (fast 1-s skill 0.052 → 0.766); validated on StereoMIS & SimTraj-Bench",
            ha="center", va="center", fontsize=5.35, color=C["muted"], zorder=4)

    # --- Middle Regime Boundary Divider ---
    div_y = 0.466
    box(ax, xB + 0.025, div_y, wB - 0.050, 0.042, fc="#FEFCE8", ec="#D69E2E", lw=0.85, ls="--", r=0.004, zorder=4)
    ax.text(xB + wB / 2, div_y + 0.021,
            "Regime Boundary:  At 1 fps, organ drift blinds warps (<50 px)  ⇒  Decouple Semantics from Flow",
            ha="center", va="center", fontsize=5.6, fontweight="bold", color="#744210", zorder=5)

    # --- Lower Panel: Regime II (1-fps Semantic Recognition) ---
    r2_y, r2_h = 0.032, 0.418
    box(ax, xB + 0.010, r2_y, wB - 0.020, r2_h, fc=C["reg2_bg"], ec=C["reg2_bd"], lw=1.0, r=0.005, zorder=2)
    ax.text(xB + 0.020, r2_y + r2_h - 0.026,
            "Regime II  |  1-fps Semantic Recognition (Flow-Free):  MAF & MAF-Lite (Ours, C4)",
            ha="left", va="center", fontsize=6.55, fontweight="bold", color=C["reg2_acc"], zorder=4)
    ax.text(xB + 0.020, r2_y + r2_h - 0.058,
            r"Theoretical basis:  Error decorrelation ($\rho_{kl}=0.78$–$0.82$, Eq. 12)  &  Hazard optimality ($a_t^*(m)$, Eq. 16)",
            ha="left", va="center", fontsize=5.65, color=C["muted"], zorder=4)

    b2_y, b2_h = r2_y + 0.078, 0.252
    # Stage 1: Heterogeneous Backbones
    box(ax, xB + 0.018, b2_y, 0.114, b2_h, fc="white", ec=C["reg2_bd"], lw=0.75, r=0.004, zorder=3)
    ax.text(xB + 0.075, b2_y + 0.224, "1. 3-Family Encoders", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=C["reg2_acc"], zorder=5)
    fams = [
        ("ResNet-50 (CNN)", "#EDF2F7", "#64748B", b2_y + 0.156),
        ("ConvNeXt-T (7×7)", "#EBF8FF", "#3182CE", b2_y + 0.098),
        ("Swin-T (ViT)",     "#FAF5FF", "#6B46C1", b2_y + 0.040),
    ]
    for fn, ffc, fec, fy in fams:
        box(ax, xB + 0.025, fy, 0.100, 0.044, fc=ffc, ec=fec, lw=0.65, r=0.003, zorder=4)
        ax.text(xB + 0.075, fy + 0.022, fn, ha="center", va="center", fontsize=5.15, fontweight="bold", color=C["ink"], zorder=5)
    ax.text(xB + 0.075, b2_y + 0.017, "43.6% unique errors", ha="center", va="center",
            fontsize=4.95, color=C["muted"], zorder=5)

    # Stage 2: Simplex Fusion + Hazard Filter
    box(ax, xB + 0.152, b2_y, 0.128, b2_h, fc="white", ec=C["reg2_bd"], lw=0.75, r=0.004, zorder=3)
    ax.text(xB + 0.216, b2_y + 0.224, "2. Score Fusion & Filter", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=C["reg2_acc"], zorder=5)
    box(ax, xB + 0.160, b2_y + 0.136, 0.112, 0.064, fc="#F8FAFC", ec=C["border"], lw=0.6, r=0.003, zorder=4)
    ax.text(xB + 0.216, b2_y + 0.168, r"Simplex: $p_t^{(\mathbf{w})}=\sum w_k p_t^{(k)}$" + "\n(Leak-free val. tuned)",
            ha="center", va="center", fontsize=5.0, color=C["ink"], linespacing=1.25, zorder=5)
    box(ax, xB + 0.160, b2_y + 0.036, 0.112, 0.084, fc="#F0FDF4", ec="#86EFAC", lw=0.65, r=0.003, zorder=4)
    ax.text(xB + 0.216, b2_y + 0.078,
            "MAF-Online: Causal EMA\nMAF-Offline: MS bi-EMA\n(Zero lag, <0.01 ms)",
            ha="center", va="center", fontsize=4.95, color=C["ink"], linespacing=1.28, zorder=5)

    # Stage 3: Hierarchical Calibration
    box(ax, xB + 0.300, b2_y, 0.104, b2_h, fc="white", ec=C["reg2_bd"], lw=0.75, r=0.004, zorder=3)
    ax.text(xB + 0.352, b2_y + 0.224, "3. hCal & Output", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=C["reg2_acc"], zorder=5)
    ax.text(xB + 0.352, b2_y + 0.146,
            r"$S_{t,j}^{\mathrm{hcal}}$ (Eq. 22)" + "\nProb. + Logit +\n(I, V, T) Marginals",
            ha="center", va="center", fontsize=5.1, color=C["ink"], linespacing=1.30, zorder=5)
    box(ax, xB + 0.307, b2_y + 0.022, 0.090, 0.068, fc="#F8FAFC", ec=C["border"], lw=0.6, r=0.003, zorder=4)
    ax.text(xB + 0.352, b2_y + 0.056, "MAF: 33.3 FPS\nMAF-Lite: 45.0 FPS\n(Zero Optical Flow)",
            ha="center", va="center", fontsize=4.9, fontweight="bold", color=C["reg2_acc"], linespacing=1.22, zorder=5)

    arrow(ax, xB + 0.132, b2_y + b2_h / 2, xB + 0.152, b2_y + b2_h / 2, col=C["reg2_acc"], lw=1.3, ms=9.5)
    arrow(ax, xB + 0.280, b2_y + b2_h / 2, xB + 0.300, b2_y + b2_h / 2, col=C["reg2_acc"], lw=1.3, ms=9.5)

    ax.text(xB + wB / 2, r2_y + 0.036,
            "Beats equal-budget homogeneous M=3 (p ≤ 0.030) & 5 neural sequence heads (+3.2–5.4 IVT AP)",
            ha="center", va="center", fontsize=5.35, color=C["muted"], zorder=4)

    # =========================================================================
    # COLUMN (c): Validated Multi-Domain Outcomes
    # =========================================================================
    box(ax, xC, y0, wC, H, fc="white", ec=C["border"], lw=0.95, r=0.006, zorder=1)
    sec_header(ax, xC + 0.007, y0 + H - 0.056, wC - 0.014, 0.048,
               "c", "Validated Gains (E1–E9)",
               C["out_bd"], C["out_bg"], zorder=3)

    # Top outcome card (Regime I: Trajectory Stabilization)
    box(ax, xC + 0.009, 0.525, wC - 0.018, 0.380, fc=C["out_bg"], ec=C["reg1_bd"], lw=0.85, r=0.005, zorder=2)
    plot_stereo_traj_inset(fig, [xC + 0.020, 0.680, wC - 0.040, 0.195], A["sm_clip"])
    ax.text(xC + wC / 2, 0.602,
            "StereoMIS (5-s Robotic Paths)\n"
            "Camera ATE:  −60.1% (41.6 px)\n"
            "Tool ATE:  −31.3% to −38.5%\n"
            "SimTraj 6-Action: 50% → 93.3%",
            ha="center", va="center", fontsize=5.45, color=C["ink"], linespacing=1.38, zorder=4)

    # Bottom outcome card (Regime II: Recognition & Calibration SOTA)
    box(ax, xC + 0.009, 0.032, wC - 0.018, 0.418, fc=C["out_bg"], ec=C["reg2_bd"], lw=0.85, r=0.005, zorder=2)
    plot_q1q5_recovery_inset(fig, [xC + 0.044, 0.218, wC - 0.060, 0.200])
    ax.text(xC + wC / 2, 0.104,
            "CholecT50 & CholecT45 (5-Fold)\n"
            "Instr. AP:  96.1% / 96.6% (−57% Q5 err)\n"
            "Verb AP:   72.1% / 73.3% (−84% ECE)\n"
            "Triplet AP: 40.4% / 41.7% (45 FPS)",
            ha="center", va="center", fontsize=5.4, color=C["ink"], linespacing=1.36, zorder=4)

    # Inter-column straight connectors
    arrow(ax, xA + wA + 0.002, 0.715, xB - 0.002, 0.715, col=C["reg1_acc"], lw=1.7, ms=11.5)
    arrow(ax, xA + wA + 0.002, 0.240, xB - 0.002, 0.240, col=C["reg2_acc"], lw=1.7, ms=11.5)
    arrow(ax, xB + wB + 0.002, 0.715, xC - 0.002, 0.715, col=C["reg1_acc"], lw=1.7, ms=11.5)
    arrow(ax, xB + wB + 0.002, 0.240, xC - 0.002, 0.240, col=C["reg2_acc"], lw=1.7, ms=11.5)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
