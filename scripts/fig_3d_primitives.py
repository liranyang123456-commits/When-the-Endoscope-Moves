"""Shared vector 3D neural-network primitives and real surgical frame utilities.

Provides clean, CVPR / PlotNeuralNet / Information-Fusion style 3D isometric cuboids,
skip connections, dilated TCN stacks, U-Net encoder-decoder blocks, smooth Bezier
S-curve arrows (guaranteed non-intruding), and border-cropped real surgical frames
with optical-flow vector overlays under a unified single-tint academic palette.
"""
from __future__ import annotations

import cv2
import numpy as np
import matplotlib.colors as mcolors
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Ellipse
import matplotlib.patheffects as pe

# Unified single-light-color Elsevier / Information Fusion academic palette
# All containers, banners, and 3D cuboids stay light; all text uses one consistent soft charcoal.
PAL = {
    "stage_bg": "#FAFAF8",      # Ultra-light airy ice-blue container tint
    "stage_bd": "#C9CDD2",      # Soft steel-blue container border
    "card_bg": "#FFFFFF",       # Crisp white inner module cards
    "card_bd": "#DADDE1",       # Subtle light-blue inner card border
    "header_bg": "#E9EDF0",     # Soft light-blue main stage banner (NO dark heavy bar)
    "header_bd": "#AEB6BF",     # Clean border for main stage banner
    "sub_pill": "#F3F4F5",      # Lighter ice-blue tint for sub-headers & highlights
    "sub_pill_bd": "#D3D7DC",   # Subtle border for sub-header pills
    "header": "#1F2A36",        # Single consistent charcoal-slate text color (titles)
    "accent": "#3F6E7A",        # Soft steel-blue for arrows & plot accents ONLY
    "cub_1": "#E4ECEE",         # 3D cuboid light face 1
    "cub_2": "#CFDDE1",         # 3D cuboid light face 2
    "cub_3": "#B9CCD3",         # 3D cuboid light face 3
    "cub_head": "#E6E3DC",      # 3D cuboid neutral light-slate for linear heads
    "cub_edge": "#33414F",      # Soft vector outline for 3D cuboids
    "ink": "#1F2A36",           # Same unified charcoal-slate for all body text
    "slate": "#56606B",         # Slightly softer charcoal for secondary captions
}


def _tint(hex_col: str, factor: float) -> tuple[float, float, float]:
    r, g, b = mcolors.to_rgb(hex_col)
    if factor >= 0:
        return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor)
    f = 1.0 + factor
    return (r * f, g * f, b * f)


def crop_surgical_frame(img_rgb: np.ndarray, margin_x: float = 0.14, margin_y: float = 0.06) -> np.ndarray:
    """Crop away black endoscopic side borders so real surgical tissue fills the frame."""
    h, w = img_rgb.shape[:2]
    x0, x1 = int(round(w * margin_x)), int(round(w * (1.0 - margin_x)))
    y0, y1 = int(round(h * margin_y)), int(round(h * (1.0 - margin_y)))
    return img_rgb[y0:y1, x0:x1].copy()


def render_flow_field(flow_rgb: np.ndarray, flow_uv: np.ndarray | None = None,
                      margin_x: float = 0.14, margin_y: float = 0.06) -> np.ndarray:
    """Crop black borders from RAFT HSV flow image and draw crisp subsampled motion vectors."""
    vis = flow_rgb.copy()
    if flow_uv is not None:
        H, W = vis.shape[:2]
        gh, gw = flow_uv.shape[:2]
        scale = max(float(np.percentile(np.hypot(flow_uv[..., 0], flow_uv[..., 1]), 90)), 1.0)
        for iy in range(1, gh - 1, 2):
            for ix in range(2, gw - 2, 2):
                py = int(round((iy + 0.5) * H / gh))
                px = int(round((ix + 0.5) * W / gw))
                if vis[py, px].max() < 25:
                    continue
                du = float(flow_uv[iy, ix, 0]) / scale * 13.0
                dv = float(flow_uv[iy, ix, 1]) / scale * 13.0
                p1 = (px - int(round(du * 0.45)), py - int(round(dv * 0.45)))
                p2 = (px + int(round(du * 0.55)), py + int(round(dv * 0.55)))
                cv2.arrowedLine(vis, p1, p2, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.36)
                cv2.arrowedLine(vis, p1, p2, (15, 35, 62), 1, cv2.LINE_AA, tipLength=0.36)
    return crop_surgical_frame(vis, margin_x=margin_x, margin_y=margin_y)


def rbox(ax, x, y, w, h, fc=PAL["card_bg"], ec=PAL["card_bd"], lw=0.95, r=0.008, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.001,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def banner(ax, x, y, w, h, text, dark=True, fs=7.1, zorder=4):
    fc = PAL["header_bg"] if dark else PAL["sub_pill"]
    ec = PAL["header_bd"] if dark else PAL["sub_pill_bd"]
    tc = PAL["ink"]
    lw = 0.85 if dark else 0.70
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=0.0055, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold" if dark else "normal", zorder=zorder + 1)


def curved_arrow(ax, x0, y0, x1, y1, rad=0.0, color=PAL["accent"], lw=1.65,
                 ms=11.0, ls="-", halo=True, zorder=12):
    """Smooth arc arrow for local connections."""
    effects = [pe.Stroke(linewidth=lw + 1.8, foreground="white"), pe.Normal()] if halo else None
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.55,head_width=0.33",
        mutation_scale=ms,
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw, linestyle=ls, zorder=zorder,
        path_effects=effects,
    )
    ax.add_patch(a)
    return a


def scurve_arrow(ax, x0, y0, x1, y1, arch: float = 0.0, tension: float = 0.54,
                 vertical: bool = False, color=PAL["accent"], lw=1.75,
                 ms=11.5, ls="-", halo=True, zorder=12):
    """Graceful cubic-Bezier S-curve arrow (TikZ out=0,in=180 style).

    Stays strictly inside [x0, x1] without ever cutting into adjacent cards,
    exits horizontally, and arrives horizontally with smooth organic curvature.
    When y0 == y1, `arch` adds a gentle symmetric arch.
    """
    if not vertical:
        dx = x1 - x0
        c1 = (x0 + tension * dx, y0 + arch)
        c2 = (x1 - tension * dx, y1 + arch)
    else:
        dy = y1 - y0
        c1 = (x0 + arch, y0 + tension * dy)
        c2 = (x1 + arch, y1 - tension * dy)
    path = MplPath([ (x0, y0), c1, c2, (x1, y1) ],
                   [ MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4 ])
    effects = [pe.Stroke(linewidth=lw + 1.9, foreground="white"), pe.Normal()] if halo else None
    a = FancyArrowPatch(
        path=path,
        arrowstyle="-|>,head_length=0.56,head_width=0.34",
        mutation_scale=ms,
        color=color, lw=lw, linestyle=ls, zorder=zorder,
        path_effects=effects,
    )
    ax.add_patch(a)
    return a


def ortho_arrow(ax, x0, y0, x1, y1, mid_frac: float = 0.5, orientation: str = "h",
                corner: float = 0.004, color=PAL["accent"], lw=1.75,
                ms=11.2, ls="-", halo=True, zorder=12):
    """Strictly orthogonal (horizontal/vertical) inter-box arrow with tiny rounded corners.

    - If aligned (|y1-y0| < 1e-4 or |x1-x0| < 1e-4), draws a perfectly straight H or V arrow.
    - Otherwise draws an H-V-H (orientation='h') or V-H-V (orientation='v') Manhattan path
      with subtle rounded elbows so bends look crisp and publication-grade.
    """
    effects = [pe.Stroke(linewidth=lw + 1.9, foreground="white"), pe.Normal()] if halo else None
    if abs(y1 - y0) < 1e-4 or abs(x1 - x0) < 1e-4:
        path = MplPath([(x0, y0), (x1, y1)], [MplPath.MOVETO, MplPath.LINETO])
    elif orientation == "h":
        xm = x0 + mid_frac * (x1 - x0)
        sx1 = 1.0 if xm >= x0 else -1.0
        sx2 = 1.0 if x1 >= xm else -1.0
        sy = 1.0 if y1 >= y0 else -1.0
        rx = min(corner, abs(xm - x0) * 0.45, abs(x1 - xm) * 0.45)
        ry = min(corner * 1.8, abs(y1 - y0) * 0.45)
        verts = [
            (x0, y0),
            (xm - sx1 * rx, y0),
            (xm, y0), (xm, y0 + sy * ry),
            (xm, y1 - sy * ry),
            (xm, y1), (xm + sx2 * rx, y1),
            (x1, y1),
        ]
        codes = [
            MplPath.MOVETO,
            MplPath.LINETO,
            MplPath.CURVE3, MplPath.CURVE3,
            MplPath.LINETO,
            MplPath.CURVE3, MplPath.CURVE3,
            MplPath.LINETO,
        ]
        path = MplPath(verts, codes)
    else:
        ym = y0 + mid_frac * (y1 - y0)
        sy1 = 1.0 if ym >= y0 else -1.0
        sy2 = 1.0 if y1 >= ym else -1.0
        sx = 1.0 if x1 >= x0 else -1.0
        ry = min(corner * 1.8, abs(ym - y0) * 0.45, abs(y1 - ym) * 0.45)
        rx = min(corner, abs(x1 - x0) * 0.45)
        verts = [
            (x0, y0),
            (x0, ym - sy1 * ry),
            (x0, ym), (x0 + sx * rx, ym),
            (x1 - sx * rx, ym),
            (x1, ym), (x1, ym + sy2 * ry),
            (x1, y1),
        ]
        codes = [
            MplPath.MOVETO,
            MplPath.LINETO,
            MplPath.CURVE3, MplPath.CURVE3,
            MplPath.LINETO,
            MplPath.CURVE3, MplPath.CURVE3,
            MplPath.LINETO,
        ]
        path = MplPath(verts, codes)
    a = FancyArrowPatch(
        path=path,
        arrowstyle="-|>,head_length=0.56,head_width=0.34",
        mutation_scale=ms,
        color=color, lw=lw, linestyle=ls, zorder=zorder,
        path_effects=effects,
    )
    ax.add_patch(a)
    return a


def ortho_bus_split(ax, x0, y0, x1, y_targets, mid_frac: float = 0.50,
                    color=PAL["accent"], lw=1.65, ms=10.5, halo=True, zorder=12):
    """Strictly orthogonal 1-to-N horizontal-vertical-horizontal distribution bus with seamless T-junctions."""
    xm = x0 + mid_frac * (x1 - x0)
    ys_all = list(y_targets) + [y0]
    ymin, ymax = min(ys_all), max(ys_all)
    # Draw white halo layer underneath first so junctions never get notched
    if halo:
        ax.plot([x0, xm], [y0, y0], color="white", lw=lw + 2.0, solid_capstyle="round", zorder=zorder - 0.2)
        ax.plot([xm, xm], [ymin, ymax], color="white", lw=lw + 2.0, solid_capstyle="round", zorder=zorder - 0.2)
        for yt in y_targets:
            ax.plot([xm, x1 - 0.004], [yt, yt], color="white", lw=lw + 2.0, solid_capstyle="round", zorder=zorder - 0.2)
    # Crisp foreground stem, spine, and horizontal arrow branches
    ax.plot([x0, xm], [y0, y0], color=color, lw=lw, solid_capstyle="round", zorder=zorder + 0.1)
    ax.plot([xm, xm], [ymin, ymax], color=color, lw=lw, solid_capstyle="round", zorder=zorder + 0.1)
    for yt in y_targets:
        ortho_arrow(ax, xm, yt, x1, yt, color=color, lw=lw, ms=ms, halo=False, zorder=zorder + 0.1)


def draw_cuboid(ax, x, y, w, h, dx=0.008, dy=0.012, fc=PAL["cub_2"],
                ec=PAL["cub_edge"], lw=0.55, grid=0, stripe=False, label: str = "",
                label_fs: float = 4.8, zorder=5):
    """Draw a classic CVPR / PlotNeuralNet 3D oblique cuboid tensor block."""
    c_front = mcolors.to_rgb(fc)
    c_top = _tint(fc, 0.45)
    c_side = _tint(fc, -0.22)

    front = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                    closed=True, facecolor=c_front, edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder)
    top = Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
                  closed=True, facecolor=c_top, edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder)
    side = Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                   closed=True, facecolor=c_side, edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder)
    ax.add_patch(top)
    ax.add_patch(side)
    ax.add_patch(front)
    # Subtle top-lit vertical gradient on the front face (no glow), clipped to the face.
    grad = np.linspace(0.0, 1.0, 64)[:, None]
    c_hi, c_lo = np.array(_tint(fc, 0.30)), np.array(_tint(fc, -0.06))
    img = (c_lo[None, None, :] * (1 - grad[..., None]) + c_hi[None, None, :] * grad[..., None])
    im = ax.imshow(img, extent=(x, x + w, y, y + h), origin="lower", aspect="auto",
                   interpolation="bicubic", zorder=zorder + 0.05)
    im.set_clip_path(front)
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True,
                         fill=False, edgecolor=ec, lw=lw, joinstyle="round", zorder=zorder + 0.1))

    if grid > 1:
        for k in range(1, grid):
            gx = x + w * (k / grid)
            gy = y + h * (k / grid)
            ax.plot([gx, gx], [y, y + h], color=ec, lw=0.40, alpha=0.50, zorder=zorder + 0.2)
            ax.plot([x, x + w], [gy, gy], color=ec, lw=0.40, alpha=0.50, zorder=zorder + 0.2)
    if stripe:
        for k in (0.33, 0.67):
            sx = x + w * k
            ax.plot([sx, sx], [y, y + h], color=ec, lw=0.38, alpha=0.42, zorder=zorder + 0.2)
            ax.plot([sx, sx + dx], [y + h, y + h + dy], color=ec, lw=0.38, alpha=0.42, zorder=zorder + 0.2)
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=label_fs, fontweight="normal", color=PAL["ink"], zorder=zorder + 0.6)


def draw_cnn_row(ax, x0, yc, w_tot, h_max, kind="resnet", zorder=5):
    """Draw a classic 4-stage 3D backbone pyramid + GAP bar in [x0, x0+w_tot]."""
    stages = [
        (0.00, 0.14, 1.00, PAL["cub_1"]),
        (0.22, 0.16, 0.78, PAL["cub_2"]),
        (0.46, 0.19, 0.60, PAL["cub_2"]),
        (0.72, 0.22, 0.44, PAL["cub_3"]),
    ]
    dx = w_tot * 0.048
    dy = h_max * 0.15
    centers = []
    for rx, rw, rh_f, col in stages:
        bx = x0 + rx * w_tot * 0.84
        bw = rw * w_tot * 0.84
        bh = h_max * rh_f
        by = yc - bh / 2 - dy * 0.25
        g = 3 if (kind == "swin") else (2 if (kind == "convnext" and rx < 0.3) else 0)
        st = (kind == "convnext" and rx >= 0.3)
        draw_cuboid(ax, bx, by, bw, bh, dx=dx, dy=dy, fc=col, grid=g, stripe=st, zorder=zorder)
        centers.append((bx, by, bw, bh))

    for i in range(len(centers) - 1):
        x_a = centers[i][0] + centers[i][2] + dx * 0.65
        x_b = centers[i + 1][0] - 0.001
        ax.plot([x_a, x_b], [yc - dy * 0.1, yc - dy * 0.1], color=PAL["cub_edge"], lw=0.85, zorder=zorder - 0.5)

    if kind == "resnet":
        for i in (0, 2):
            xa = centers[i][0] + centers[i][2] * 0.5
            xb = centers[i + 1][0] + centers[i + 1][2] * 0.5
            ya = centers[i][1] + centers[i][3] + dy * 0.85
            yb = centers[i + 1][1] + centers[i + 1][3] + dy * 0.85
            arc = FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-|>,head_length=0.35,head_width=0.22",
                                  mutation_scale=7.5, connectionstyle="arc3,rad=-0.42",
                                  color=PAL["accent"], lw=0.75, zorder=zorder + 2)
            ax.add_patch(arc)

    gx = x0 + w_tot * 0.89
    gw = w_tot * 0.075
    gh = h_max * 0.64
    gy = yc - gh / 2 - dy * 0.25
    draw_cuboid(ax, gx, gy, gw, gh, dx=dx * 0.8, dy=dy * 0.8, fc=PAL["cub_head"], zorder=zorder)
    ax.plot([centers[-1][0] + centers[-1][2] + dx * 0.65, gx], [yc - dy * 0.1, yc - dy * 0.1],
            color=PAL["cub_edge"], lw=0.85, zorder=zorder - 0.5)


def place_real_img(ax, img_rgb: np.ndarray, x: float, y: float, w: float, h: float,
                   border_col=PAL["cub_edge"], lw=0.8, zorder=4):
    """Center-crop and place a real surgical RGB image filling [x, x+w] x [y, y+h] cleanly."""
    ih, iw = img_rgb.shape[:2]
    fig = ax.figure
    fw, fh = fig.get_size_inches()
    target_asp = (w * fw) / max(h * fh, 1e-6)
    src_asp = iw / max(ih, 1)
    if src_asp > target_asp:
        nw = max(4, int(round(ih * target_asp)))
        x0 = (iw - nw) // 2
        crop = img_rgb[:, x0:x0 + nw]
    else:
        nh = max(4, int(round(iw / target_asp)))
        y0 = (ih - nh) // 2
        crop = img_rgb[y0:y0 + nh, :]
    ax.imshow(crop, extent=[x, x + w, y, y + h], aspect="auto", interpolation="lanczos", zorder=zorder)
    if lw > 0:
        p = Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                    closed=True, facecolor="none", edgecolor=border_col, lw=lw, zorder=zorder + 0.5)
        ax.add_patch(p)


def place_tilted_frame(ax, img_rgb: np.ndarray, x: float, y: float, w: float, h: float,
                       shear_y: float = 0.17, border_col=PAL["cub_edge"], lw=0.9, zorder=5):
    """Project a real surgical RGB image onto an isometric 3D tilted plane (RGBA) with crisp border."""
    H, W = 220, 175
    resized = cv2.resize(img_rgb, (W, H), interpolation=cv2.INTER_AREA)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[:, :, :3] = resized
    rgba[:, :, 3] = 255

    sh_px = int(round(abs(shear_y) * H))
    out_h = H + sh_px
    src = np.float32([[0, 0], [W - 1, 0], [0, H - 1]])
    if shear_y >= 0:
        dst = np.float32([[0, sh_px], [W - 1, 0], [0, sh_px + H - 1]])
        poly = [(x, y), (x + w, y + h * (sh_px / out_h)),
                (x + w, y + h), (x, y + h * (H / out_h))]
    else:
        dst = np.float32([[0, 0], [W - 1, sh_px], [0, H - 1]])
        poly = [(x, y + h * (sh_px / out_h)), (x + w, y),
                (x + w, y + h * (H / out_h)), (x, y + h)]
    M = cv2.getAffineTransform(src, dst)
    warped = cv2.warpAffine(rgba, M, (W, out_h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    ax.imshow(warped, extent=[x, x + w, y, y + h], aspect="auto", interpolation="lanczos", zorder=zorder)
    ax.add_patch(Polygon(poly, closed=True, facecolor="none", edgecolor=border_col, lw=lw, zorder=zorder + 0.3))
    return poly


def draw_op_circle(ax, cx, cy, r, symbol, asp, fc=PAL["sub_pill"], ec=PAL["cub_edge"], fs=6.6, zorder=8):
    el = Ellipse((cx, cy), width=2 * r / asp, height=2 * r, facecolor=fc, edgecolor=ec, lw=0.80, zorder=zorder)
    ax.add_patch(el)
    ax.text(cx, cy, symbol, ha="center", va="center", fontsize=fs, fontweight="normal", color=PAL["ink"], zorder=zorder + 1)
