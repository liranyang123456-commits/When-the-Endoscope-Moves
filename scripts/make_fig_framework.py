"""Framework overview (Fig. 1), drawn 1:1 at print size from real frames and measured data only.

1  Evidence: one real frame pair per domain (StereoMIS + tool mask, Simulator v3 + exact still mask,
   CholecT50 + RAFT flow).
2A Video rate: (left) the three motion layers of one frame pair, drawn as tilted planes textured with the
   real StereoMIS frame, the simulator still mask and the StereoMIS tool mask; (right) an actual MAF-Track
   mosaic (build_fig1_assets.py) with the measured valid-warp rates and 5-s skill.
2B 1 fps: three encoder families, simplex score fusion, causal / zero-phase filtering, and the measured
   tool-flip hazard by motion quintile.
3  Outputs: measured 5-s path-error reductions, the measured tool and verb scores on one high-motion frame,
   and instrument AP.
No generated imagery: every picture is a dataset frame, a simulator frame, or measured flow.
Outputs: paper/figs/fig_framework.pdf and paper/figs/fig_framework.png
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.transforms import Affine2D
from PIL import Image
from scipy import ndimage

import figstyle as fs
from fig_3d_primitives import crop_surgical_frame, draw_cuboid, render_flow_field

W, H = fs.TEXT_W, 3.25
PANEL, EDGE, CARD = "#F6F8FA", "#C9D0D8", "#FFFFFF"
TEAL_BG, BLUE_BG = "#E6F3F1", "#EAEEFB"
C_R, C_C, C_S = "#A9B7C6", "#8FC9C1", "#A9B6EE"        # one tint per encoder family (as in Fig. 2)


def crop_to(img, aspect):
    """Centre-crop to width/height = aspect."""
    h, w = img.shape[:2]
    if w / h > aspect:
        nw = int(round(h * aspect)); x = (w - nw) // 2
        return img[:, x:x + nw]
    nh = int(round(w / aspect)); y = (h - nh) // 2
    return img[y:y + nh]


def load():
    fa = np.load(fs.FIGS / "fig1_assets.npz")
    ag = np.load(fs.ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    rd = lambda p: json.loads((fs.ROOT / p).read_text(encoding="utf-8"))  # noqa: E731
    mb = rd("results/fusion_and_hazard/multibackbone_summary.json")
    return dict(fa=fa, ag=ag, meta=json.loads(str(ag["meta_json"])),
                chain=rd("results/stereomis/gt1s_aligned/chaining_summary.json")["camera_moving_ge2px"],
                traj=rd("results/stereomis/trajectory/summary.json"),
                hazard=mb["hazard_by_motion_quintile"],
                astar=[q["a_star_opt_gain"] for q in mb["prop3_empirical"]["resnet50_15runs"]])


def main():
    D = load()
    fa, ag, meta = D["fa"], D["ag"], D["meta"]
    fs.setup()
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")

    def rbox(x, y, w, h, fc=PANEL, ec=EDGE, lw=0.6, r=0.05, ls="-", z=0):
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def panel(x, y, w, h, title, fc=PANEL):
        rbox(x, y, w, h, fc=fc)
        bg.text(x + 0.07, y + h - 0.15, title, fontsize=7.6, fontweight="bold", va="baseline", color=fs.INK)

    def text(x, y, s, size=6.5, ha="left", **kw):
        kw.setdefault("va", "center"); kw.setdefault("zorder", 8)
        return bg.text(x, y, s, fontsize=size, ha=ha, **kw)

    def axes(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    def image(img, x, y, w, h, edge="white"):
        ax = axes(x, y, w, h)
        ax.imshow(crop_to(img, w / h), aspect="auto", interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(edge); s.set_linewidth(0.5)
        return ax

    def arrow(p, q, c=fs.SLATE, lw=1.0, ms=7, **kw):
        bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c,
                                     shrinkA=0, shrinkB=0, zorder=7, **kw))

    def box(x, y, w, h, s, ec=fs.OURS2, size=6.6, bold=False):
        rbox(x, y, w, h, fc="white", ec=ec, lw=0.7, r=0.035, z=3)
        text(x + w / 2, y + h / 2, s, size=size, ha="center", linespacing=1.12,
             fontweight="bold" if bold else "normal")

    def plane(img, x, y, w, h, sk, z):
        """`img` drawn on a tilted plane: bottom edge (x, y)-(x+w, y), top edge shifted right by `sk`."""
        ih, iw = img.shape[:2]
        m = Affine2D(np.array([[w / iw, -sk / ih, x + sk], [0, -h / ih, y + h], [0, 0, 1]]))
        im = bg.imshow(img, extent=(0, iw, ih, 0), transform=m + bg.transData, interpolation="lanczos",
                       zorder=z, aspect="auto")
        corners = [(x, y), (x + w, y), (x + w + sk, y + h), (x + sk, y + h)]
        im.set_clip_path(Polygon(corners, closed=True, transform=bg.transData))
        bg.add_patch(Polygon(corners, closed=True, fill=False, ec="white", lw=1.4, zorder=z + 0.1))
        bg.add_patch(Polygon(corners, closed=True, fill=False, ec=fs.SLATE, lw=0.5, zorder=z + 0.2))
        return corners

    # ================================================================ 1 Evidence
    xa, wa = 0.03, 1.78
    panel(xa, 0.03, wa, H - 0.06, "1  Evidence in three domains")
    k = 3                                                  # t = 3 s of the Fig. 3 clip: tool in view
    shot, mask = fa["shots"][k], fa["masks"][k]
    tint = np.where(mask[..., None], (0.35 * shot + 0.65 * np.array([0, 200, 185])).astype(np.uint8), shot)
    sim_f = np.asarray(Image.open(fs.FIGS / "_sim_frame_thumb.png").convert("RGB"))
    sim_m = np.asarray(Image.open(fs.FIGS / "_sim_mask_thumb.png").convert("RGB"))
    ch = 1                                                 # VID79 hook dissection
    ch_f = crop_surgical_frame(ag["imgs_curr"][ch], margin_x=0.14, margin_y=0.06)
    ch_u = render_flow_field(ag["flow_rgbs"][ch], ag["flow_uvs"][ch], margin_x=0.14, margin_y=0.06)
    cards = [("StereoMIS: robot, 26–60 Hz", "6-DoF kinematics, tool masks", shot, tint),
             ("Simulator v3 / SimTraj-Bench", "exact still mask, 6 motion classes", sim_f, sim_m),
             ("CholecT50/T45: clinical, 1 fps", "50 surgeries, 100,801 pairs", ch_f, ch_u)]
    ch_h, top = 0.975, H - 0.29
    tw, th = 0.785, 0.555
    for r, (head, sub, a, b) in enumerate(cards):
        y = top - (r + 1) * ch_h + 0.035
        rbox(xa + 0.05, y, wa - 0.10, ch_h - 0.06, fc=CARD, r=0.035, z=1)
        text(xa + 0.10, y + ch_h - 0.165, head, size=6.8, fontweight="bold")
        image(a, xa + 0.10, y + 0.185, tw, th)
        image(b, xa + 0.10 + tw + 0.04, y + 0.185, tw, th)
        text(xa + 0.10, y + 0.095, sub, color=fs.SLATE)

    # ===================================================== 2A video rate (MAF-Track)
    xb, wb = 1.93, 3.42
    ha_ = 1.60
    ya = H - 0.03 - ha_
    panel(xb, ya, wb, ha_, "2A  Video rate (≥20 Hz): separate the motion, then chain warps", TEAL_BG)

    # left: three motion layers of one frame pair
    xl, wl = xb + 0.06, 1.62
    rbox(xl, ya + 0.06, wl, ha_ - 0.33, fc=CARD, r=0.035, z=1)
    text(xl + 0.06, ya + ha_ - 0.40, "One frame pair = three motions", size=6.8, fontweight="bold")
    grid = shot.copy()
    for gx in range(0, grid.shape[1], 50):
        grid[:, gx:gx + 2] = (255, 255, 255)
    for gy in range(0, grid.shape[0], 50):
        grid[gy:gy + 2, :] = (255, 255, 255)
    tool_only = np.where(mask[..., None], np.array([0, 200, 185], np.uint8), (0.30 * shot + 0.70 * 236).astype(np.uint8))
    pw, ph, sk = 0.56, 0.20, 0.15
    layers = [(grid, "camera warp $W_H$", "SE(3), dominant"),
              (sim_m, "organ drift $S$", "6.3–13.2 px/s"),
              (tool_only, "tool motion", "articulation, parallax")]
    for i, (img, nm, note) in enumerate(layers):
        yy = ya + 0.88 - i * 0.26
        c = plane(img, xl + 0.07, yy, pw, ph, sk, z=3 + 3 * (2 - i))
        text(c[2][0] + 0.06, yy + ph / 2 + 0.055, nm, size=6.6, fontweight="bold")
        text(c[2][0] + 0.06, yy + ph / 2 - 0.065, note, color=fs.SLATE)
    text(xl + wl / 2, ya + 0.235, r"$F = W_H + S + \varepsilon$", size=7.0, ha="center")
    text(xl + wl / 2, ya + 0.115, "a 1-s warp fits $W_H$ only if $v_{\\mathrm{cam}} > v_{\\mathrm{tis}}$",
         ha="center", color=fs.SLATE)

    # right: MAF-Track mosaic + measured rates
    xr0, wr = xl + wl + 0.06, xb + wb - 0.06 - (xl + wl + 0.06)
    rbox(xr0, ya + 0.06, wr, ha_ - 0.33, fc=CARD, r=0.035, z=1)
    text(xr0 + 0.06, ya + ha_ - 0.40, "MAF-Track: chained 20-Hz warps", size=6.8, fontweight="bold")
    mos, path, quads = fa["mosaic"].copy(), fa["path"], fa["quads"]
    lab_, n = ndimage.label((mos < 250).any(2))            # drop fragments detached from the mosaic
    keep = lab_ == (1 + np.argmax(ndimage.sum(np.ones_like(lab_), lab_, range(1, n + 1))))
    rgba = np.dstack([mos, (keep * 255).astype(np.uint8)])
    y1 = 440
    mh = 0.62
    mw = mh * mos.shape[1] / y1
    ax = axes(xr0 + (wr - mw) / 2, ya + ha_ - 0.49 - mh, mw, mh)
    ax.imshow(rgba, interpolation="lanczos", aspect="auto")
    for q in quads[[0, 2, 5]]:
        ax.add_patch(plt.Polygon(q, closed=True, fill=False, ec="white", lw=1.4))
        ax.add_patch(plt.Polygon(q, closed=True, fill=False, ec=fs.OURS, lw=0.7))
    ax.plot(*path.T, color="white", lw=2.0)
    ax.plot(*path.T, color=fs.INK, lw=0.9)
    for i, (dx, dy, s) in zip((0, -1), ((-46, 2, "0 s"), (-14, 44, "5 s"))):
        ax.plot(*path[i], "o", ms=3.2, mfc=fs.INK, mec="white", mew=0.6)
        ax.text(path[i][0] + dx, path[i][1] + dy, s, fontsize=6.5, fontweight="bold", color="white",
                ha="center", va="center")
    ax.set_xlim(0, mos.shape[1]); ax.set_ylim(y1, 0); ax.axis("off")

    chain, cam = D["chain"], D["traj"]["camera_ate_all"]
    metrics = (("Valid warps", chain["sparse_1s_pass"] * 100, chain["chain_20hz_step_pass"] * 100, 100, "{:.1f}%"),
               ("5-s camera skill", cam["sparse_1s"]["skill"], cam["sparse_20hz"]["skill"], 1.0, "{:.2f}"))
    nx = xr0 + 0.06
    cw = (wr - 0.12 - 0.42 - 0.06) / 2
    for m, nm in enumerate(("1-s", "chained")):
        text(nx, ya + 0.25 - m * 0.14, nm)
    for j, (title, v1, v2, full, fmt) in enumerate(metrics):
        cx = nx + 0.42 + j * (cw + 0.06)
        text(cx, ya + 0.39, title, size=6.6, fontweight="bold")
        for m, (nm, v, c) in enumerate((("1-s", v1, fs.BASE), ("chained", v2, fs.OURS))):
            yy = ya + 0.25 - m * 0.14
            bx, bw = cx, cw
            bg.add_patch(plt.Rectangle((bx, yy - 0.045), bw, 0.09, fc="#EEF1F4", ec="none", zorder=2))
            bg.add_patch(plt.Rectangle((bx, yy - 0.045), max(bw * v / full, 0.01), 0.09, fc=c, ec="none", zorder=3))
            inside = v / full > 0.6
            text(bx + bw * v / full + (-0.03 if inside else 0.03), yy, fmt.format(v), ha="right" if inside else "left",
                 color="white" if inside else fs.INK, fontweight="bold" if inside else "normal")

    # ------------------------------------------------------------- 2A -> 2B bridge
    yb0 = ya - 0.215
    rbox(xb + 0.30, yb0, wb - 0.60, 0.17, fc="white", ec=fs.SLATE, lw=0.6, r=0.06, z=2)
    text(xb + wb / 2, yb0 + 0.085, "At 1 fps most 1-s warps fail and tool exchanges peak in fast motion",
         ha="center", fontstyle="italic", color=fs.INK)
    arrow((xb + wb / 2, ya - 0.005), (xb + wb / 2, yb0 + 0.17), lw=0.9, ms=6)
    hb = yb0 - 0.045 - 0.03
    arrow((xb + wb / 2, yb0), (xb + wb / 2, 0.03 + hb + 0.005), lw=0.9, ms=6)

    # ====================================================== 2B 1 fps: MAF score fusion
    panel(xb, 0.03, wb, hb, "2B  Clinical 1 fps: fuse and filter scores, not flow (MAF)", BLUE_BG)
    ex, ew = xb + 0.06, 1.24
    rbox(ex, 0.09, ew, hb - 0.32, fc=CARD, r=0.035, z=1)
    rows = (("ResNet-50", "CNN", C_R), ("ConvNeXt-T", "large-kernel CNN", C_C), ("Swin-T", "vision Transformer", C_S))
    ys = [0.95, 0.69, 0.43]
    for y, (nm, fam, col) in zip(ys, rows):
        bx = ex + 0.07
        for cwid, chh in ((0.045, 0.16), (0.065, 0.125), (0.09, 0.09), (0.12, 0.06)):
            draw_cuboid(bg, bx, y - chh / 2, cwid, chh, dx=0.022, dy=0.022, fc=col, lw=0.4, zorder=4)
            bx += cwid + 0.035
        text(bx + 0.05, y + 0.055, nm, size=6.6, fontweight="bold")
        text(bx + 0.05, y - 0.065, fam, color=fs.SLATE)
    text(ex + ew / 2, 0.19, "complementary errors:\n43.6% made by one family", ha="center", color=fs.SLATE, linespacing=1.1)

    fx = ex + ew + 0.17
    for y in ys:
        arrow((ex + ew + 0.01, y), (fx - 0.005, 0.69 + (y - 0.69) * 0.35), ms=5, lw=0.8)
    bg.add_patch(Circle((fx + 0.13, 0.69), 0.12, fc="white", ec=fs.OURS2, lw=0.9, zorder=6))
    text(fx + 0.13, 0.69, "Σ", size=8.5, ha="center", fontweight="bold")
    text(fx + 0.13, 0.465, "simplex\nweights", ha="center", linespacing=1.05)
    gx = fx + 0.37
    for yb, s in ((0.86, "causal EMA\n(online)"), (0.40, "bi-EMA\n(offline)")):
        arrow((fx + 0.25, 0.69 + (0.05 if yb > 0.6 else -0.05)), (gx, yb + 0.12), ms=5, lw=0.8)
        box(gx, yb, 0.62, 0.24, s)
    text(gx + 0.31, 0.25, "+ hCal triplet\ncalibration", ha="center", color=fs.SLATE, linespacing=1.1)

    hx = gx + 0.72
    hw = xb + wb - 0.08 - hx
    ax = axes(hx, 0.20, hw, 0.60)
    v = [h["step_transition_rate"] * 100 for h in D["hazard"]]
    ax.bar(range(5), v, width=0.72, color=[fs.GRAY] * 4 + [fs.TRAIL])
    for i in (0, 4):
        ax.text(i, v[i] + 0.4, f"{v[i]:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xlim(-0.55, 4.55); ax.set_ylim(0, max(v) * 1.28)
    ax.set_xticks(range(5), [f"Q{i}" for i in range(1, 6)]); ax.set_yticks([])
    ax.spines["left"].set_visible(False); ax.tick_params(axis="x", length=0, pad=1.5)
    ax.patch.set_alpha(0)
    text(hx + hw / 2, 1.07, "Tool flips (%/s)", size=6.6, ha="center", fontweight="bold")
    text(hx + hw / 2, 0.95, f"Q1→Q5: {v[4] / v[0]:.2f}×", ha="center", color=fs.SLATE)

    # ================================================================ 3 Outputs
    xc = xb + wb + 0.12
    wc = W - 0.03 - xc
    panel(xc, 0.03, wc, H - 0.06, "3  Outputs")
    tr = D["traj"]
    text(xc + 0.07, H - 0.39, "Stabilized 5-s paths (error)", color=fs.SLATE)
    for j, (val, small) in enumerate(((tr["camera_ate_all"]["sparse_20hz"]["skill"], "camera"),
                                      (tr["instrument_traj_all"]["sparse_20hz"]["skill"], "tool"))):
        xx = xc + 0.07 + j * 0.80
        text(xx, H - 0.60, f"−{val * 100:.1f}%", size=11, fontweight="bold", color=fs.OURS)
        text(xx, H - 0.78, small)
    bg.plot([xc + 0.07, xc + wc - 0.07], [H - 0.90] * 2, color=EDGE, lw=0.6)

    g = 2                                                  # VID25: bipolar coagulates liver
    m = meta[g]
    text(xc + 0.07, H - 1.03, f"CholecT50 {m['video']}, {m['flow_med']:.0f} px/s pan", color=fs.SLATE)
    fr = crop_surgical_frame(ag["imgs_curr"][g], margin_x=0.14, margin_y=0.06)
    iw, ih = 0.56, 1.04
    iy = H - 1.15 - ih
    image(fr, xc + 0.07, iy, iw, ih)
    bx0 = xc + 0.07 + iw + 0.07
    bwid = xc + wc - 0.07 - bx0
    srcs = (("R50", "r50", fs.GRAY_D), ("online", "f3_on", fs.OURS), ("offline", "f3_off", fs.OURS2))
    for gi, (head, idx) in enumerate(((f"tool: {m['inst']}", 0), (f"verb: {m['verb']}", 1))):
        y_h = iy + ih - 0.05 - gi * 0.55
        text(bx0, y_h, head, size=6.6, fontweight="bold")
        for j, (nm, key, col) in enumerate(srcs):
            yy = y_h - 0.15 - j * 0.125
            val = m[key][idx]
            text(bx0, yy, nm)
            bx1, bw1 = bx0 + 0.39, bwid - 0.39
            bg.add_patch(plt.Rectangle((bx1, yy - 0.04), bw1, 0.08, fc="white", ec=EDGE, lw=0.3, zorder=2))
            bg.add_patch(plt.Rectangle((bx1, yy - 0.04), max(bw1 * val, 0.008), 0.08, fc=col, zorder=3))
            inside = val > 0.6
            text(bx1 + bw1 * val + (-0.025 if inside else 0.025), yy, f"{val:.2f}", ha="right" if inside else "left",
                 color="white" if inside else fs.INK, fontweight="bold")
    bg.plot([xc + 0.07, xc + wc - 0.07], [iy - 0.10] * 2, color=EDGE, lw=0.6)

    ty = iy - 0.23
    cols = (xc + 0.07, xc + wc - 0.50, xc + wc - 0.09)
    text(cols[0], ty, "Instrument AP", color=fs.SLATE)
    for x, s in zip(cols[1:], ("online", "offline")):
        text(x, ty, s, ha="right")
    for j, (nm, on, off) in enumerate((("CholecT50", "95.4", "96.0"), ("CholecT45", "96.0", "96.6"))):
        yy = ty - 0.18 - j * 0.17
        text(cols[0], yy, nm, size=6.8)
        text(cols[1], yy, on, size=7.6, ha="right", fontweight="bold", color=fs.OURS)
        text(cols[2], yy, off, size=7.6, ha="right", fontweight="bold", color=fs.OURS2)

    # ------------------------------------------------------------- panel arrows
    for y in (ya + ha_ / 2, 0.03 + hb / 2):
        arrow((xa + wa + 0.015, y), (xb - 0.015, y), lw=1.4, ms=9)
        arrow((xb + wb + 0.015, y), (xc - 0.015, y), lw=1.4, ms=9)
    fs.save(fig, "fig_framework")


if __name__ == "__main__":
    main()
