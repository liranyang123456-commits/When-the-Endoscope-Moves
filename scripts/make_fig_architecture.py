"""Architecture figures, drawn 1:1 at print size (7.16 in).

fig_architecture      (Fig. 2)   MAF recognition pipeline at 1 fps.
fig_architecture_aux  (Fig. S11) MAF-Track, StillNet and the FiLM-gated causal TCN.
All images and curves are real data; tensor shapes and parameter counts match Sec. II.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

import figstyle as fs
from fig_3d_primitives import crop_surgical_frame, draw_cuboid, render_flow_field

W = fs.TEXT_W
PANEL, EDGE, CARD = "#F6F8FA", "#C9D0D8", "#FFFFFF"
C_R, C_C, C_S = "#A9B7C6", "#8FC9C1", "#A9B6EE"        # one tint per backbone family


class Canvas:
    """A figure whose background axes are in inches, plus small drawing helpers."""

    def __init__(self, h):
        fs.setup()
        self.h = h
        self.fig = plt.figure(figsize=(W, h))
        self.bg = self.fig.add_axes([0, 0, 1, 1])
        self.bg.set_xlim(0, W); self.bg.set_ylim(0, h); self.bg.axis("off")

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / W, y / self.h, w / W, h / self.h])

    def panel(self, x, y, w, h, title, fc=PANEL, size=7.4):
        self.bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                         fc=fc, ec=EDGE, lw=0.6, zorder=0))
        self.text(x + 0.07, y + h - 0.145, title, size=size, fontweight="bold", ha="left", va="baseline")

    def card(self, x, y, w, h, fc=CARD, ec=EDGE, ls="-"):
        self.bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.035",
                                         fc=fc, ec=ec, lw=0.6, ls=ls, zorder=1))

    def text(self, x, y, s, size=6.6, ha="center", **kw):
        kw.setdefault("va", "center"); kw.setdefault("zorder", 8); kw.setdefault("linespacing", 1.15)
        return self.bg.text(x, y, s, fontsize=size, ha=ha, **kw)

    def arrow(self, p, q, lw=0.9, ms=6, c=fs.SLATE, **kw):
        self.bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c,
                                          shrinkA=0, shrinkB=0, zorder=7, **kw))

    def image(self, img, x, y, w, h, z=3):
        ih, iw = img.shape[:2]
        if iw / ih > w / h:
            nw = int(ih * w / h); o = (iw - nw) // 2; img = img[:, o:o + nw]
        else:
            nh = int(iw * h / w); o = (ih - nh) // 2; img = img[o:o + nh]
        ax = self.axes(x, y, w, h); ax.set_zorder(z)
        ax.imshow(img, aspect="auto", interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("white"); s.set_linewidth(0.7)
        return ax

    def cuboid(self, x, y, w, h, fc, d=0.04, **kw):
        draw_cuboid(self.bg, x, y, w, h, dx=d, dy=d, fc=fc, lw=0.45, zorder=kw.pop("zorder", 4), **kw)


def data():
    ag = np.load(fs.ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    qc = np.load(fs.ROOT / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)
    clip = np.load(fs.ROOT / "results/stereomis/trajectory/best_clip.npz", allow_pickle=True)
    return ag, qc, clip, np.load(fs.FIGS / "fig1_assets.npz")


def main_figure():
    ag, qc, _, _ = data()
    H = 2.12
    c = Canvas(H)
    y0, ph, gap = 0.03, H - 0.06, 0.15
    ws = [0.92, 2.10, 1.13, 1.52, 0.83]
    ws[-1] = W - 0.06 - sum(ws[:-1]) - 4 * gap
    xs = [0.03 + sum(ws[:i]) + i * gap for i in range(5)]
    for x, w, t in zip(xs, ws, ("1  Video", "2  Encoders with 4 task heads", "3  Score fusion",
                                "4  Temporal filter", "5  Calibrate")):
        c.panel(x, y0, w, ph, t)
    ym = y0 + ph / 2 - 0.05
    for i in range(4):
        c.arrow((xs[i] + ws[i] + 0.015, ym), (xs[i + 1] - 0.015, ym), lw=1.4, ms=8)

    # 1 input: three real consecutive-context frames
    x, w = xs[0], ws[0]
    frames = [crop_surgical_frame(f, 0.14, 0.06) for f in
              (ag["imgs_prev"][2], ag["imgs_prev"][2], ag["imgs_curr"][2])]
    for i, f in enumerate(frames[1:]):
        c.image(f, x + 0.07 + 0.14 * i, y0 + 1.02 - 0.17 * i, 0.64, 0.56, z=3 + i)
    c.text(x + w / 2, y0 + 0.66, "RGB, 1 fps", size=6.8)
    c.text(x + w / 2, y0 + 0.52, "448 × 448")
    c.card(x + 0.07, y0 + 0.09, w - 0.14, 0.29, ls="--")
    c.text(x + w / 2, y0 + 0.235, "no optical\nflow input")

    # 2 encoders
    x, w = xs[1], ws[1]
    rows = (("ResNet-50", "23.8M, 2048-d", C_R), ("ConvNeXt-T/B", "27.9/87.7M", C_C), ("Swin-T/B", "27.6/86.9M", C_S))
    rh, pitch = 0.52, 0.575
    for r, (nm, spec, col) in enumerate(rows):
        y = y0 + ph - 0.24 - rh - r * pitch
        c.card(x + 0.06, y, w - 0.12, rh)
        c.text(x + 0.12, y + rh - 0.10, nm, size=6.8, ha="left", fontweight="bold")
        c.text(x + w - 0.12, y + rh - 0.10, spec, ha="right", color=fs.SLATE)
        bx = x + 0.15
        for cw, chh in ((0.07, 0.235), (0.11, 0.18), (0.16, 0.13), (0.24, 0.085)):   # 112² → 14² stages
            c.cuboid(bx, y + 0.155 - chh / 2, cw, chh, col, d=0.032)
            bx += cw + 0.075
        c.arrow((bx - 0.015, y + 0.17), (bx + 0.135, y + 0.17), ms=5, lw=0.8)
        for k, (t, hh) in enumerate((("I", 0.05), ("V", 0.07), ("T", 0.09), ("IVT", 0.17))):
            hx = bx + 0.20 + k * 0.16 + (0.02 if k == 3 else 0)
            c.cuboid(hx, y + 0.135, 0.07, hh, col, d=0.022)
            c.text(hx + 0.045, y + 0.07, t, size=6.5)

    # 3 fusion
    x, w = xs[2], ws[2]
    for r, col in enumerate((C_R, C_C, C_S)):
        yy = ym + 0.40 - r * 0.29
        c.cuboid(x + 0.09, yy - 0.06, 0.17, 0.11, col, d=0.03)
        c.arrow((x + 0.31, yy + 0.01), (x + 0.475, ym + 0.05 * (1 - r)), ms=5, lw=0.8)
    c.bg.add_patch(Circle((x + 0.56, ym), 0.085, fc="white", ec=fs.OURS2, lw=0.9, zorder=6))
    c.text(x + 0.56, ym, "Σ", size=8, fontweight="bold")
    c.arrow((x + 0.65, ym), (x + 0.79, ym), ms=5, lw=0.8)
    c.cuboid(x + 0.81, ym - 0.24, 0.10, 0.44, "#CFE3DF", d=0.045)
    c.text(x + 0.885, ym + 0.37, r"$N_{\mathrm{f}}$ × 131", size=6.5)
    c.text(x + w / 2, y0 + ph - 0.33, r"$p=\sum_k w_k\,p_k$", size=7.2)
    import json
    tp = json.loads((fs.ROOT / "results/fusion_and_hazard/multibackbone_summary.json").read_text())["tuned_params"]
    wm = np.mean([tp[f]["f3_online"]["i"]["w"] for f in tp], axis=0)
    c.card(x + 0.06, y0 + 0.07, w - 0.12, 0.53)
    c.text(x + w / 2, y0 + 0.475, "mean tool weight", size=6.5, color=fs.SLATE)
    for k, (nm, col, v) in enumerate(zip(("R50", "CNX", "Swin"), (C_R, C_C, C_S), wm)):
        yy = y0 + 0.34 - k * 0.10
        c.text(x + 0.12, yy, nm, ha="left")
        bx0, bw0 = x + 0.42, w - 0.42 - 0.36
        c.bg.add_patch(Rectangle((bx0, yy - 0.035), bw0 * v / max(wm), 0.07, fc=col, ec=fs.SLATE, lw=0.3, zorder=5))
        c.text(x + w - 0.12, yy, f"{v:.2f}", ha="right", fontweight="bold")

    # 4 filter: real VID02 clip
    x, w = xs[3], ws[3]
    ax = c.axes(x + 0.09, y0 + 0.86, w - 0.18, 0.80)
    t = np.arange(len(qc["frames"]))
    ax.fill_between(t, 0, qc["gt_i"].astype(float), color="#E3E6EA", lw=0, step="mid")
    ax.plot(t, qc["r50_i"], color=fs.GRAY_D, lw=0.9, ls=":")
    ax.plot(t, qc["f3_on_i"], color=fs.OURS, lw=1.3)
    ax.plot(t, qc["f3_off_i"], color=fs.OURS2, lw=1.3, ls="--")
    ax.set_xlim(0, len(t) - 1); ax.set_ylim(0, 1.03); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(EDGE)
    c.text(x + w / 2, y0 + 0.775, "P(scissors), VID02, 45 s", size=6.5, color=fs.SLATE)
    for yy, col, ls, a, b in ((0.60, fs.OURS, "-", "Online:", "causal EMA"), (0.435, fs.OURS2, "--", "Offline:", "bi-EMA"),
                              (0.27, fs.GRAY_D, ":", "Input:", "raw R50 score")):
        c.bg.plot([x + 0.10, x + 0.32], [y0 + yy] * 2, color=col, ls=ls, lw=1.4, zorder=5)
        c.text(x + 0.38, y0 + yy, a, ha="left", fontweight="bold")
        c.text(x + 0.77, y0 + yy, b, ha="left")
    c.bg.add_patch(Rectangle((x + 0.10, y0 + 0.07), 0.22, 0.09, fc="#D5DAE0", ec="none", zorder=5))
    c.text(x + 0.38, y0 + 0.112, "label: tool present", ha="left")

    # 5 calibration and outputs
    x, w = xs[4], ws[4]
    c.card(x + 0.05, y0 + 1.20, w - 0.10, 0.57)
    c.text(x + w / 2, y0 + 1.665, "hCal", size=7.2, fontweight="bold")
    c.text(x + w / 2, y0 + 1.42, "IVT score\n× I, V, T prior")
    c.arrow((x + w / 2, y0 + 1.19), (x + w / 2, y0 + 1.06), ms=6)
    c.card(x + 0.05, y0 + 0.07, w - 0.10, 0.97)
    for k, (a, b) in enumerate((("Tool", "6"), ("Verb", "10"), ("Target", "15"), ("IV, IT", "pairs"), ("IVT", "100"))):
        yy = y0 + 0.92 - k * 0.175
        c.text(x + 0.11, yy, a, ha="left")
        c.text(x + w - 0.11, yy, b, ha="right", fontweight="bold")
    fs.save(c.fig, "fig_architecture")


def aux_figure():
    ag, _, clip, fa = data()
    H = 2.05
    c = Canvas(H)
    gap = 0.10
    pw = (W - 0.06 - 2 * gap) / 3
    xs = [0.03 + i * (pw + gap) for i in range(3)]
    ph = H - 0.06
    for x, t in zip(xs, ("(b1) MAF-Track", "(b2) StillNet U-Net", "(b3) Causal TCN + FiLM gate")):
        c.panel(x, 0.03, pw, ph, t)

    # (b1) frames -> gated step warps -> chained path
    x = xs[0]
    for i, k in enumerate((1, 3, 5)):
        c.image(fa["shots"][k], x + 0.07 + 0.09 * i, 1.13 - 0.13 * i, 0.56, 0.45, z=3 + i)
    c.text(x + 0.44, 0.74, "video rate", size=6.5)
    c.arrow((x + 0.84, 1.16), (x + 0.97, 1.16))
    for i in range(3):
        c.cuboid(x + 0.99 + 0.075 * i, 1.00 + 0.05 * i, 0.20, 0.26, "#8FC9C1", d=0.03, grid=3, zorder=6 - i)
    c.text(x + 1.20, 0.80, "3 × 3 warps", size=6.5)
    c.arrow((x + 1.42, 1.16), (x + 1.53, 1.16))
    ax = c.axes(x + 1.56, 0.98, pw - 1.56 - 0.07, 0.58)
    for key, col, ls in (("cam_gt_xy", fs.INK, "-"), ("cam_sp20_xy", fs.OURS, "--"), ("cam_sp1s_xy", fs.BASE, ":")):
        ax.plot(*clip[key].T, color=col, ls=ls, lw=1.2)
    ax.invert_yaxis(); ax.margins(0.08); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(EDGE)
    for i, (n, col, ls) in enumerate((("true", fs.INK, "-"), ("chained", fs.OURS, "--"), ("1-s", fs.BASE, ":"))):
        yy = 0.90 - 0.12 * i
        c.bg.plot([x + 1.62, x + 1.80], [yy, yy], color=col, ls=ls, lw=1.2)
        c.text(x + 1.84, yy, n, size=6.5, ha="left")
    c.card(x + 0.06, 0.09, pw - 0.12, 0.44)
    c.text(x + pw / 2, 0.31, "Eroded aperture, Shi–Tomasi corners,\npyramidal LK, 8-DOF RANSAC (3 px),\nidentity fallback, chained on CPU", size=6.5)

    # (b2) U-Net
    x = xs[1]
    sim_f = np.asarray(Image.open(fs.FIGS / "_sim_frame_thumb.png").convert("RGB"))
    sim_m = np.asarray(Image.open(fs.FIGS / "_sim_mask_thumb.png").convert("RGB"))
    c.image(crop_surgical_frame(sim_f, 0.13, 0.10), x + 0.06, 1.00, 0.42, 0.42)
    c.text(x + 0.27, 0.90, "frame pair", size=6.5)
    c.arrow((x + 0.49, 1.21), (x + 0.575, 1.21), ms=5)
    cols = ("#DCE6F2", "#B9CCE6", "#8FAEDB", "#B9CCE6", "#DCE6F2")
    ux = x + 0.585
    tops = []
    for ch_, hh, col in zip((32, 64, 128, 64, 32), (0.60, 0.44, 0.28, 0.44, 0.60), cols):
        c.cuboid(ux, 1.21 - hh / 2, 0.175, hh, col, d=0.03, label=str(ch_), label_fs=6.5)
        tops.append((ux + 0.10, 1.21 + hh / 2 + 0.035)); ux += 0.217
    for a, b, rad in ((0, 4, -0.18), (1, 3, -0.22)):
        c.arrow(tops[a], tops[b], ms=5, lw=0.7, ls="--", connectionstyle=f"arc3,rad={rad}")
    c.arrow((ux - 0.005, 1.32), (ux + 0.09, 1.32), ms=5)
    mx = x + pw - 0.06 - 0.46
    c.image(crop_surgical_frame(sim_m, 0.13, 0.10), mx, 1.15, 0.46, 0.38)
    c.text(mx + 0.23, 1.63, "still mask", size=6.5)
    c.bg.plot([tops[2][0]] * 2, [1.06, 0.76], color=fs.SLATE, lw=0.9)
    c.arrow((tops[2][0], 0.76), (mx - 0.13, 0.76), ms=5)
    c.text(mx + 0.17, 0.80, "warp offsets\n(MLP, 8-d)", size=6.5)
    c.card(x + 0.06, 0.09, pw - 0.12, 0.44)
    c.text(x + pw / 2, 0.31, "Conv 3×3, GroupNorm(8), SiLU; MLP\n128→128→8. Audits identifiability and\nego-motion pretraining (E3, R2/R3)", size=6.5)

    # (b3) FiLM-gated causal TCN
    x = xs[2]
    c.cuboid(x + 0.13, 1.33, 0.30, 0.17, C_S, d=0.035)
    c.text(x + 0.30, 1.63, "appearance", size=6.5)
    c.image(render_flow_field(ag["flow_rgbs"][1], ag["flow_uvs"][1], 0.14, 0.06), x + 0.08, 0.81, 0.44, 0.32)
    c.text(x + 0.30, 0.71, "motion", size=6.5)
    gx, gy = x + 0.80, 1.18
    c.bg.add_patch(Circle((gx, gy), 0.115, fc="white", ec=fs.OURS2, lw=0.9, zorder=6))
    c.text(gx, gy, "γ, β", size=6.8)
    c.text(gx, gy + 0.19, "FiLM", size=6.5)
    c.arrow((x + 0.48, 1.42), (gx - 0.10, gy + 0.06), ms=5)
    c.arrow((x + 0.53, 0.97), (gx - 0.10, gy - 0.06), ms=5)
    tx, tw = x + 1.02, 0.80
    c.arrow((gx + 0.12, gy), (tx - 0.01, gy), ms=5)
    for i, d_ in enumerate((1, 2, 4, 8, 16, 32)):
        c.cuboid(tx, 0.68 + i * 0.158, tw, 0.105, ["#DCE6F2", "#CBDAEE", "#B9CCE6", "#A8C0E2", "#97B3DE", "#8FAEDB"][i],
                 d=0.03, label=f"dilation {d_}", label_fs=6.5, zorder=4 + i)
    c.arrow((tx + tw + 0.035, gy), (tx + tw + 0.13, gy), ms=5)
    for i, n in enumerate(("I", "V", "T", "IVT")):
        c.text(x + pw - 0.18, gy + 0.27 - 0.18 * i, n, size=6.8, fontweight="bold")
    c.card(x + 0.06, 0.09, pw - 0.12, 0.44)
    c.text(x + pw / 2, 0.31, "6 residual causal Conv1d blocks (width\n256, k = 3, receptive field 127 s); audited\nwith GRU, Transformer, MS-TCN, RTAD", size=6.5)
    fs.save(c.fig, "fig_architecture_aux")


if __name__ == "__main__":
    main_figure()
    aux_figure()
