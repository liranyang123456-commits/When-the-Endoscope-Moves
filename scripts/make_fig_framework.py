"""Upgraded Formula-Free Overall Framework Figure (Max-Fill 3D Renders + Symmetric Arrows + Clear Logic).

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
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parents[1]
RAW1 = ROOT / "paper/figs/raw_render_insets.png"
RAW2 = ROOT / "paper/figs/raw_render_insets_v2.png"
RAW_ARCH = ROOT / "paper/figs/raw_arch_renders.png"
AG_NPZ = ROOT / "results/fusion_and_hazard/action_gallery.npz"
OUT_PDF = ROOT / "paper/figs/fig_framework.pdf"
OUT_PNG = ROOT / "paper/figs/fig_framework.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#0f2942"
C_ORANGE = "#c85212"
C_ORANGE_BG = "#fff7f2"
C_ORANGE_BD = "#f2b38a"
C_BLUE = "#165db8"
C_BLUE_BG = "#f1f7ff"
C_BLUE_BD = "#8ab8f0"
C_VIOLET = "#5b21b6"
C_VIOLET_BG = "#f7f3ff"
C_VIOLET_BD = "#bfa6f5"
C_TEAL = "#0a7862"
C_TEAL_BG = "#eefaf6"
C_TEAL_BD = "#82d1bf"
C_INK = "#0f172a"
C_SLATE = "#475569"
C_BORDER = "#cbd5e1"


def trim_white(sub: np.ndarray, thr: int = 242, pad: int = 2) -> np.ndarray:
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

    im2 = np.asarray(Image.open(RAW2).convert("RGB"))
    H2, W2 = im2.shape[:2]
    r2_robot = trim_white(im2[:int(H2 * 0.50), :int(W2 * 0.50)])
    r2_layers = trim_white(im2[:int(H2 * 0.50), int(W2 * 0.50):])
    r2_outputs = trim_white(im2[int(H2 * 0.50):, int(W2 * 0.48):])

    im3 = np.asarray(Image.open(RAW_ARCH).convert("RGB"))
    r3_backbones = trim_white(im3[:504, :522])
    r3_wave = trim_white(im3[:504, 994:])
    return {
        "scope": r1_scope,
        "chain": r1_chain,
        "robot": r2_robot,
        "layers": r2_layers,
        "backbones": r3_backbones,
        "wave": r3_wave,
        "outputs": r2_outputs,
    }


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.010, zorder=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0012,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(p)
    return p


def pill(ax, x, y, w, h, text, fc, tc="white", fs=7.4, zorder=4):
    rbox(ax, x, y, w, h, fc=fc, ec="none", lw=0, r=0.007, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold", zorder=zorder + 1)


def bold_arrow(ax, x0, y0, x1, y1, color=C_NAVY, lw=2.3, ms=13.5, zorder=10):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.62,head_width=0.40",
        mutation_scale=ms,
        color=color, lw=lw, zorder=zorder,
        path_effects=[pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()],
    )
    ax.add_patch(a)


def ortho_arrow(ax, pts, color=C_NAVY, lw=2.2, ms=13.0, zorder=10):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round",
                zorder=zorder,
                path_effects=[pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()])
    bold_arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ms=ms, zorder=zorder)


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
    R = load_renders()
    ag = np.load(AG_NPZ, allow_pickle=True)
    real_rgb = ag["imgs_curr"][1]
    real_flow = ag["flow_rgbs"][1]

    fw, fh = 13.6, 6.65
    asp = fw / fh
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Top Title Banner + Explicit Logic Subtitle
    ax.text(
        0.5, 0.976,
        "Unified Framework: Endoscopic Camera Ego-Motion Identifiability, Trajectory Stabilization, and Surgical Recognition",
        ha="center", va="center", fontsize=9.9, fontweight="bold", color=C_NAVY,
    )
    ax.text(
        0.5, 0.948,
        "Overall Logic: (1) Multi-Source Surgical Inputs  ->  (2A) Diagnose Identifiability & Stabilize >=20 Hz Tool Paths  ->  (2B) Repair 1-fps Recognition via 3-Backbone Fusion  ->  (3) Unified Outputs",
        ha="center", va="center", fontsize=6.45, color=C_SLATE, style="italic",
    )
    ax.plot([0.010, 0.990], [0.930, 0.930], color=C_BORDER, lw=0.9)

    # Strictly Symmetric 3-Column Layout with Wide Clean Arrow Channels (0.044 each side)
    # Left: 0.010..0.220 (w=0.210) | Ch-L: 0.220..0.264 (w=0.044)
    # Mid:  0.264..0.736 (w=0.472) | Ch-R: 0.736..0.780 (w=0.044)
    # Right:0.780..0.990 (w=0.210)
    lx, lw = 0.010, 0.210
    mx, mw = 0.264, 0.472
    rx, rw = 0.780, 0.210
    col_y0, col_h = 0.018, 0.898

    # =========================================================================
    # STAGE 1: Multi-Source Inputs & Motion Challenge
    # =========================================================================
    rbox(ax, lx, col_y0, lw, col_h, fc=C_ORANGE_BG, ec=C_ORANGE_BD, lw=1.2, r=0.013, zorder=1)
    pill(ax, lx + 0.006, 0.869, lw - 0.012, 0.039, "Stage 1: Multi-Source Inputs", fc=C_ORANGE, fs=7.35)

    # Card 1A: Clinical Video (CholecT50/T45) — max-filled visuals
    c1a_y, c1a_h = 0.594, 0.265
    rbox(ax, lx + 0.006, c1a_y, lw - 0.012, c1a_h, fc="white", ec=C_ORANGE_BD, lw=0.9, zorder=2)
    place_img(ax, R["scope"], lx + 0.009, c1a_y + 0.052, 0.097, 0.207, asp, zorder=3, mode="contain")
    place_img(ax, real_rgb, lx + 0.110, c1a_y + 0.158, 0.091, 0.100, asp, zorder=3, mode="cover")
    place_img(ax, real_flow, lx + 0.110, c1a_y + 0.052, 0.091, 0.100, asp, zorder=3, mode="cover")
    ax.text(lx + lw / 2, c1a_y + 0.035, "Clinical Video (CholecT50 / T45)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_ORANGE, zorder=4)
    ax.text(lx + lw / 2, c1a_y + 0.014, "50 surgeries (1 fps): RGB + RAFT flow",
            ha="center", va="center", fontsize=5.75, color=C_SLATE, zorder=4)

    # Card 1B: Robotic Stereo Kinematics (StereoMIS) — enlarged full-width render
    c1b_y, c1b_h = 0.312, 0.270
    rbox(ax, lx + 0.006, c1b_y, lw - 0.012, c1b_h, fc="white", ec=C_ORANGE_BD, lw=0.9, zorder=2)
    place_img(ax, R["robot"], lx + 0.009, c1b_y + 0.050, lw - 0.018, 0.215, asp, zorder=3, mode="contain")
    ax.text(lx + lw / 2, c1b_y + 0.035, "Robotic Kinematics (StereoMIS)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_ORANGE, zorder=4)
    ax.text(lx + lw / 2, c1b_y + 0.014, "da Vinci Xi 6-DoF pose, depth & masks",
            ha="center", va="center", fontsize=5.75, color=C_SLATE, zorder=4)

    # Card 1C: 2.5-D Simulator & SimTraj-Bench — enlarged dual simulator visuals
    c1c_y, c1c_h = 0.030, 0.270
    rbox(ax, lx + 0.006, c1c_y, lw - 0.012, c1c_h, fc="white", ec=C_ORANGE_BD, lw=0.9, zorder=2)
    sim_f_p = ROOT / "paper/figs/_sim_frame_thumb.png"
    sim_m_p = ROOT / "paper/figs/_sim_mask_thumb.png"
    if sim_f_p.exists() and sim_m_p.exists():
        sf_im = np.asarray(Image.open(sim_f_p).convert("RGB"))
        sm_im = np.asarray(Image.open(sim_m_p).convert("RGB"))
        place_img(ax, sf_im, lx + 0.010, c1c_y + 0.052, 0.093, 0.210, asp, zorder=3, mode="cover")
        place_img(ax, sm_im, lx + 0.107, c1c_y + 0.052, 0.093, 0.210, asp, zorder=3, mode="cover")
    else:
        place_img(ax, R["layers"], lx + 0.009, c1c_y + 0.050, lw - 0.018, 0.212, asp, zorder=3, mode="contain")
    ax.text(lx + lw / 2, c1c_y + 0.035, "2.5-D Simulator & SimTraj-Bench",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_ORANGE, zorder=4)
    ax.text(lx + lw / 2, c1c_y + 0.014, "Exact still masks, drift & 6 motion classes",
            ha="center", va="center", fontsize=5.75, color=C_SLATE, zorder=4)

    # =========================================================================
    # STAGE 2A (Top Center): Geometric Identifiability & >=20 Hz Trajectory Branch
    # =========================================================================
    # Leave generous vertical gap 0.422..0.520 (h=0.098) for visible Diagnostic Pivot + top/bottom arrows!
    b2a_y, b2a_h = 0.520, 0.396
    rbox(ax, mx, b2a_y, mw, b2a_h, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.2, r=0.013, zorder=1)
    pill(ax, mx + 0.007, b2a_y + 0.349, mw - 0.014, 0.039,
         "Stage 2A: Geometric Identifiability Diagnosis & >=20 Hz Trajectory Stabilization", fc=C_BLUE, fs=7.05)

    # Symmetric sub-cards with wide 0.034 internal arrow gap
    sub_w = 0.211
    a1x = mx + 0.008
    a2x = mx + mw - 0.008 - sub_w
    sub_h = 0.330

    # Module A1
    rbox(ax, a1x, b2a_y + 0.010, sub_w, sub_h, fc="white", ec=C_BLUE_BD, lw=0.95, zorder=2)
    ax.text(a1x + sub_w / 2, b2a_y + 0.324, "1. Still-Set Identifiability & 1-fps Audit",
            ha="center", va="center", fontsize=6.45, fontweight="bold", color=C_BLUE, zorder=4)
    place_img(ax, R["layers"], a1x + 0.005, b2a_y + 0.098, sub_w - 0.010, 0.214, asp, zorder=3, mode="contain")
    ax.text(
        a1x + 0.008, b2a_y + 0.050,
        "• Rigid support & organ-drift bounds\n"
        "• 1-s warps fail <50 px (75.5% of pairs)\n"
        "• 6 canonical 1-fps ego routes audited",
        ha="left", va="center", fontsize=5.7, color=C_INK, linespacing=1.28, zorder=4,
    )

    # Module A2
    rbox(ax, a2x, b2a_y + 0.010, sub_w, sub_h, fc="white", ec=C_BLUE_BD, lw=0.95, zorder=2)
    ax.text(a2x + sub_w / 2, b2a_y + 0.324, "2. 20-Hz Chaining & Tool Path Recovery",
            ha="center", va="center", fontsize=6.45, fontweight="bold", color=C_BLUE, zorder=4)
    place_img(ax, R["chain"], a2x + 0.005, b2a_y + 0.098, sub_w - 0.010, 0.214, asp, zorder=3, mode="contain")
    ax.text(
        a2x + 0.008, b2a_y + 0.050,
        "• Classical 20-Hz sparse warp chaining\n"
        "• Reconstructs 5-s camera trajectories\n"
        "• Inverse warp stabilizes tool tip paths",
        ha="left", va="center", fontsize=5.7, color=C_INK, linespacing=1.28, zorder=4,
    )
    bold_arrow(ax, a1x + sub_w + 0.003, b2a_y + 0.205, a2x - 0.003, b2a_y + 0.205, color=C_BLUE, lw=2.5, ms=14.5)

    # =========================================================================
    # CENTRAL LOGIC PIVOT (2A -> 2B): Clearly visible top stem + pill + bottom arrow!
    # =========================================================================
    mid_cx = mx + mw / 2
    # Upper connector from 2A bottom (0.520) into pivot banner (0.488)
    bold_arrow(ax, mid_cx, 0.520, mid_cx, 0.488, color=C_NAVY, lw=2.3, ms=13.0, zorder=12)
    pill(ax, mx + 0.014, 0.451, mw - 0.028, 0.035,
         "Diagnostic Pivot: 1-fps warps fail & transition hazard jumps 5.3x  =>  Switch to Score-Space Fusion",
         fc=C_NAVY, tc="white", fs=5.9, zorder=11)
    # Lower connector from pivot banner bottom (0.451) into 2B top (0.416)
    bold_arrow(ax, mid_cx, 0.451, mid_cx, 0.416, color=C_NAVY, lw=2.3, ms=13.0, zorder=12)

    # =========================================================================
    # STAGE 2B (Bottom Center): Heterogeneous Multi-Backbone & Hazard-Aware Fusion
    # =========================================================================
    b2b_y, b2b_h = 0.018, 0.396
    rbox(ax, mx, b2b_y, mw, b2b_h, fc=C_VIOLET_BG, ec=C_VIOLET_BD, lw=1.2, r=0.013, zorder=1)
    pill(ax, mx + 0.007, b2b_y + 0.349, mw - 0.014, 0.039,
         "Stage 2B: Heterogeneous Multi-Backbone & Hazard-Aware Temporal Fusion (1 fps)", fc=C_VIOLET, fs=7.05)

    # Module B1 — high-contrast 3D heterogeneous pyramids render
    rbox(ax, a1x, b2b_y + 0.010, sub_w, sub_h, fc="white", ec=C_VIOLET_BD, lw=0.95, zorder=2)
    ax.text(a1x + sub_w / 2, b2b_y + 0.324, "1. Complementary Visual Backbones",
            ha="center", va="center", fontsize=6.45, fontweight="bold", color=C_VIOLET, zorder=4)
    place_img(ax, R["backbones"], a1x + 0.005, b2b_y + 0.098, sub_w - 0.010, 0.214, asp, zorder=3, mode="contain")
    ax.text(
        a1x + 0.008, b2b_y + 0.050,
        "• ResNet-50 + ConvNeXt-T + Swin-T\n"
        "• 43.6% errors unique to 1 architecture\n"
        "• Parallel Instr., Verb, Target & Triplet",
        ha="left", va="center", fontsize=5.7, color=C_INK, linespacing=1.28, zorder=4,
    )

    # Module B2 — crisp 3D bidirectional wave-filtering lenses render
    rbox(ax, a2x, b2b_y + 0.010, sub_w, sub_h, fc="white", ec=C_VIOLET_BD, lw=0.95, zorder=2)
    ax.text(a2x + sub_w / 2, b2b_y + 0.324, "2. Hazard-Aware Filtering & Calibration",
            ha="center", va="center", fontsize=6.45, fontweight="bold", color=C_VIOLET, zorder=4)
    place_img(ax, R["wave"], a2x + 0.005, b2b_y + 0.098, sub_w - 0.010, 0.214, asp, zorder=3, mode="contain")
    ax.text(
        a2x + 0.008, b2b_y + 0.050,
        "• Constant gain avoids 5.3x transition lag\n"
        "• Online EMA & offline zero-phase bi-EMA\n"
        "• Hierarchical calibration & RTAD blend",
        ha="left", va="center", fontsize=5.7, color=C_INK, linespacing=1.28, zorder=4,
    )
    bold_arrow(ax, a1x + sub_w + 0.003, b2b_y + 0.205, a2x - 0.003, b2b_y + 0.205, color=C_VIOLET, lw=2.5, ms=14.5)

    # =========================================================================
    # STAGE 3: Unified Surgical Outputs (Exact Mirror of Stage 1)
    # =========================================================================
    rbox(ax, rx, col_y0, rw, col_h, fc=C_TEAL_BG, ec=C_TEAL_BD, lw=1.2, r=0.013, zorder=1)
    pill(ax, rx + 0.006, 0.869, rw - 0.012, 0.039, "Stage 3: Unified Outputs", fc=C_TEAL, fs=7.35)

    # Hero Output Render — enlarged to fill top card
    rbox(ax, rx + 0.006, 0.594, rw - 0.012, 0.265, fc="white", ec=C_TEAL_BD, lw=0.9, zorder=2)
    place_img(ax, R["outputs"], rx + 0.008, 0.626, rw - 0.016, 0.228, asp, zorder=3, mode="contain")
    ax.text(rx + rw / 2, 0.610, "Stabilized Paths • Tools • Action Triplets",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_TEAL, zorder=4)

    out_cards = [
        ("Stabilized Camera & Tool Paths",
         "• 5-s StereoMIS cam ATE cut 60.1%\n"
         "• Ego-stabilized tool tip & centroid\n"
         "• SimTraj 6-action: 50% -> 93.3%", C_BLUE, 0.406),
        ("Surgical Instrument Recognition",
         "• High-motion Q5 drop fully repaired\n"
         "• CholecT50: 95.4% on / 96.1% off\n"
         "• CholecT45: 96.6% AP (33-45 FPS)", C_VIOLET, 0.218),
        ("Action Verb & Triplet SOTA",
         "• 10 verbs, IV/IT pairs & 100 triplets\n"
         "• Verb AP: 72.1% (T50) / 73.3% (T45)\n"
         "• Triplet: 40.4% (T50) / 41.7% (T45)", C_TEAL, 0.030),
    ]
    for ct, cd, cc, cy in out_cards:
        rbox(ax, rx + 0.006, cy, rw - 0.012, 0.176, fc="white", ec=C_BORDER, lw=0.9, zorder=2)
        pill(ax, rx + 0.011, cy + 0.138, rw - 0.022, 0.030, ct, fc=cc, fs=6.25)
        ax.text(rx + 0.012, cy + 0.068, cd, ha="left", va="center",
                fontsize=5.8, color=C_INK, linespacing=1.35, zorder=4)

    # =========================================================================
    # SYMMETRIC, NON-OVERLAPPING, HIGH-VISIBILITY INTER-COLUMN BUS ARROWS
    # =========================================================================
    # Left Channel (0.220..0.264): 2 clean symmetric rails at x=0.236 (violet) & x=0.249 (orange)
    # 1A -> 2A direct horizontal arrow (top symmetry anchor at y=0.726)
    bold_arrow(ax, lx + lw + 0.002, 0.726, mx - 0.002, 0.726, color=C_BLUE, lw=2.5, ms=14.5)
    # 1A -> 2B clean dedicated rail (violet, x=0.235) down to 2B middle (y=0.216)
    ortho_arrow(ax, [(lx + lw + 0.002, 0.660), (0.235, 0.660), (0.235, 0.216), (mx - 0.002, 0.216)],
                color=C_VIOLET, lw=2.4, ms=14.0)
    # 1B & 1C merge cleanly into a single orange kinematic/GT trunk at x=0.250 -> enters 2A at y=0.618
    ax.plot([lx + lw + 0.002, 0.250], [0.447, 0.447], color=C_ORANGE, lw=2.2, solid_capstyle="round", zorder=9,
            path_effects=[pe.Stroke(linewidth=4.4, foreground="white"), pe.Normal()])
    ax.plot([lx + lw + 0.002, 0.250], [0.165, 0.165], color=C_ORANGE, lw=2.2, solid_capstyle="round", zorder=9,
            path_effects=[pe.Stroke(linewidth=4.4, foreground="white"), pe.Normal()])
    ortho_arrow(ax, [(0.250, 0.165), (0.250, 0.618), (mx - 0.002, 0.618)],
                color=C_ORANGE, lw=2.3, ms=14.0, zorder=10)

    # Right Channel (0.736..0.780): Exact Symmetric Mirror of Left Channel
    # 2A -> Hero Output direct horizontal arrow (exact mirror at y=0.726)
    bold_arrow(ax, mx + mw + 0.002, 0.726, rx - 0.002, 0.726, color=C_BLUE, lw=2.5, ms=14.5)
    # 2A -> Stabilized Paths card via clean right bus x=0.758
    ortho_arrow(ax, [(mx + mw + 0.002, 0.618), (0.758, 0.618), (0.758, 0.494), (rx - 0.002, 0.494)],
                color=C_BLUE, lw=2.3, ms=14.0)
    # 2B -> Instrument & Action/Triplet cards via clean symmetric split at x=0.758
    ortho_arrow(ax, [(mx + mw + 0.002, 0.260), (0.758, 0.260), (0.758, 0.306), (rx - 0.002, 0.306)],
                color=C_VIOLET, lw=2.3, ms=14.0)
    ortho_arrow(ax, [(mx + mw + 0.002, 0.172), (0.758, 0.172), (0.758, 0.118), (rx - 0.002, 0.118)],
                color=C_TEAL, lw=2.3, ms=14.0)

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.03, dpi=240)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    build()
