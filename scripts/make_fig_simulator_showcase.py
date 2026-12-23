"""Simulator v3 ground truth and SimTraj-Bench example clips (supplementary figure).

Row 1, one frame pair at the still ratio and camera calibration of the two-frame
experiments: rendered frame, layer masks, displacement to the next frame and the
part left after the true camera warp is removed. Displacements are computed from
the simulator's own camera, tissue and tool motion and checked by warping frame t
onto frame t+1; nothing is redrawn or rescaled for display.

Row 2, SimTraj-Bench: the first clip of each class at L3 whose tool stays in view,
with the paths computed by simtraj_bench.run_clip (no selection by result).

Also writes the frame/mask thumbnails used by Fig. 1 and the auxiliary
architecture figure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs

sys.path.insert(0, str(fs.ROOT / "src"))
from egomotion import surg_sim as SS  # noqa: E402
import simtraj_bench as STB  # noqa: E402

H, W = 240, 320
TEX = fs.ROOT / "data/sim_textures/toolfree"
CALIB = fs.ROOT / "results/p1v5/calib_sim_v3.json"
C_STILL, C_ORGAN, C_TOOL = "#10B981", "#F59E0B", "#3B82F6"


def rgb(hexcol):
    return np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)], float)


def homog(M, x, y):
    q = np.stack([x, y, np.ones_like(x)], -1) @ M.T
    return q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]


def pair_displacement(cfg: SS.SceneConfig, clip: dict, t: int):
    """Exact displacement of every pixel of frame t to frame t+1, and its scene part.

    Repeats render_clip's random draws to recover the still map, the deformation
    pattern and the tool pose. A tissue point shows texture coordinate
    u = X - d_t(X) at reference position X, so its position at t+1 solves
    X' = u + d_{t+1}(X') (fixed-point iteration).
    """
    rng = np.random.default_rng(cfg.seed)
    rigid = SS.rigid_region_mask(cfg, rng).astype(np.float32)
    ins = SS.Instrument(cfg.instruments[0], rng, H, W)
    ts = [i / 4.0 for i in range(cfg.n_frames)]
    Hs = SS.camera_trajectory(cfg, rng, (H, W), [SS.instrument_activity(ins, s, H, W) for s in ts])
    assert np.allclose(Hs, clip["ego_H"])
    fields = SS.draw_deform_fields(cfg, rng, H, W)
    xy = (ins.cx, ins.cy)
    disp = [SS.deformation_field(cfg, fields, ts[k], H, W, xy) for k in (t, t + 1)]

    def d(k, X, Y):
        X, Y = X.astype(np.float32), Y.astype(np.float32)
        s = cv2.remap(rigid, X, Y, cv2.INTER_NEAREST, borderValue=0.0)
        return cv2.remap(disp[k], X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101) * (1 - s)[..., None]

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    X, Y = homog(np.linalg.inv(Hs[t]), xx, yy)
    d0 = d(0, X, Y)
    ux, uy = X - d0[..., 0], Y - d0[..., 1]
    X1, Y1 = X.copy(), Y.copy()
    for _ in range(30):
        d1 = d(1, X1, Y1)
        X1, Y1 = ux + d1[..., 0], uy + d1[..., 1]
    tool = clip["instrument_masks"][t]
    p0, p1 = ins.pose(ts[t], H, W), ins.pose(ts[t + 1], H, W)
    X1 = np.where(tool, X + p1[0] - p0[0], X1)            # "sweep" is a pure translation
    Y1 = np.where(tool, Y + p1[1] - p0[1], Y1)
    x1, y1 = homog(Hs[t + 1], X1, Y1)
    xc, yc = homog(Hs[t + 1], X, Y)                       # camera only
    total = np.stack([x1 - xx, y1 - yy], -1)
    return total, np.stack([x1 - xc, y1 - yc], -1)


def background(name):
    im = cv2.imread(str(TEX / name), cv2.IMREAD_COLOR)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def main():
    fs.setup()
    saved = {k: getattr(SS, k) for k in ("MEDIAN_STEP_PX", "LEVEL_SCALE", "ROT_PER_PX", "LOGZ_PER_PX", "LOG_SIGMA", "JERK_P")}
    names = sorted(p.name for p in TEX.glob("*.png"))
    p2 = [n for n in names if n.startswith("P2")]
    test = [n for n in names if not n.startswith("P2")]

    # ---- row 1: pair with ground truth
    SS.apply_calibration(CALIB)
    cfg = SS.SceneConfig(seed=11, n_frames=2, ego_level=2, static_ratio=0.40, deform="breathing",
                         deform_mag=0.8 * SS.MEDIAN_STEP_PX, layout="scattered", instruments=["sweep"],
                         img_size=(H, W))
    clip = SS.render_clip(cfg, background(p2[31]))
    total, scene = pair_displacement(cfg, clip, 0)
    f0, f1 = (clip["frames"][i].astype(np.float32) for i in (0, 1))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    back = cv2.remap(f1, xx + total[..., 0].astype(np.float32), yy + total[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderValue=(np.nan,) * 3)
    inn = np.isfinite(back).all(-1)
    print(f"photometric check: |I0 - I1(x+F)| median {np.median(np.abs(back - f0)[inn]):.2f}, "
          f"unwarped {np.median(np.abs(f1 - f0)[inn]):.2f} grey levels")
    still, tool = clip["static_masks"][0], clip["instrument_masks"][0]
    organ = ~still & ~tool
    print(f"scene motion on still set: max {np.linalg.norm(scene, axis=-1)[still].max():.4f} px; "
          f"organ median {np.median(np.linalg.norm(scene, axis=-1)[organ]):.1f} px; "
          f"tool {np.median(np.linalg.norm(scene, axis=-1)[tool]):.1f} px; "
          f"camera {np.median(np.linalg.norm(total - scene, axis=-1)):.1f} px; still share {still.mean():.2f}")

    shot = cv2.cvtColor(clip["frames"][0], cv2.COLOR_BGR2RGB)
    masks = shot.astype(float)
    for m, c, a in ((still, C_STILL, .55), (organ, C_ORGAN, .55), (tool, C_TOOL, .85)):
        masks[m] = (1 - a) * masks[m] + a * rgb(c)
    masks = masks.astype(np.uint8)
    cv2.imwrite(str(fs.FIGS / "_sim_frame_thumb.png"), cv2.cvtColor(shot, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(fs.FIGS / "_sim_mask_thumb.png"), cv2.cvtColor(masks, cv2.COLOR_RGB2BGR))
    pale = (0.25 * cv2.cvtColor(cv2.cvtColor(shot, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB) + 0.75 * 255).astype(np.uint8)

    fw, fh = fs.TEXT_W, 2.86
    fig = plt.figure(figsize=(fw, fh))
    gap = 0.07
    w1 = (fw - 0.04 - 3 * gap) / 4
    h1 = w1 * H / W

    def axes(x, y, w, h, title):
        ax = fig.add_axes([x / fw, y / fh, w / fw, h / fh])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(fs.GRAY); s.set_linewidth(0.5)
        ax.set_title(title, fontsize=6.8, pad=2.5, loc="left")
        return ax

    ytop = fh - 0.18 - h1
    step = 20
    gy, gx = np.mgrid[step // 2:H:step, step // 2:W:step]
    for j, title in enumerate(("(a) Rendered frame $t$", "(b) Exact layer masks",
                               "(c) Motion to frame $t{+}1$", "(d) After removing camera warp")):
        ax = axes(0.02 + j * (w1 + gap), ytop, w1, h1, title)
        ax.imshow((shot, masks, pale, pale)[j])
        if j >= 2:
            F = (total, scene)[j - 2][gy, gx]
            for m, c in ((still, C_STILL), (organ, "#C77700"), (tool, "#1D4ED8")):
                q = m[gy, gx]
                ax.quiver(gx[q], gy[q], F[q, 0], F[q, 1], color=c, angles="xy", scale_units="xy", scale=1,
                          width=0.007, headwidth=3.6, headlength=4, headaxislength=3.6, minlength=0.1)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
    fig.legend(handles=[Patch(color=C_STILL, label=r"still set R ($\alpha=0.4$)"),
                        Patch(color=C_ORGAN, label="deforming tissue"), Patch(color=C_TOOL, label="tool")],
               loc="center", bbox_to_anchor=(0.5, (ytop - 0.09) / fh), ncol=3, handlelength=1.0, handleheight=0.7,
               columnspacing=1.6)

    # ---- row 2: first valid clip of every class, benchmark code and calibration
    for k, v in saved.items():
        setattr(SS, k, v)
    for k, v in STB.MOTION.items():
        setattr(SS, k, v)
    labels = ("sweep", "grasp-cycle", "pull", "dissect-osc.", "insert", "withdraw")
    w2 = (fw - 0.04 - 5 * gap) / 6
    h2 = w2 * H / W
    y2 = 0.21
    for i, pat in enumerate(STB.PATTERNS):
        bgim = background(test[(2 * i + 1) * len(test) // 12])
        for seed in range(100 + i, 200, len(labels)):
            c = SS.SceneConfig(seed=seed, n_frames=STB.N_FRAMES, ego_level=3, static_ratio=0.55,
                               deform=SS.DEFORMS[1 + i % 3], deform_mag=1.5, layout=SS.LAYOUTS[i % 4],
                               instruments=[pat], img_size=(H, W), cam_policy="follows", policy_beta=0.9,
                               still_jitter=0.5)
            r = STB.run_clip(c, bgim)
            if r is not None:
                break
        print(f"{pat}: seed {seed}, tool ATE {r['inst_ate_raw']:.1f} -> {r['inst_ate_ch']:.2f} px")
        ax = axes(0.02 + i * (w2 + gap), y2, w2, h2, f"({'efghij'[i]}) {labels[i]}")
        ax.imshow(cv2.cvtColor(SS.render_clip(c, bgim)["frames"][0], cv2.COLOR_BGR2RGB))
        ax.plot(*r["raw_c"].T, color="white", lw=2.0); ax.plot(*r["raw_c"].T, color=fs.ALT, lw=1.1)
        ax.plot(*r["gt_c"].T, color="white", lw=3.4); ax.plot(*r["gt_c"].T, color=fs.INK, lw=2.4)
        ax.plot(*r["ch_c"].T, color="#5FE0D0", lw=0.9)
        ax.plot(*r["raw_c"][0], "o", ms=3.2, mfc="white", mec=fs.INK, mew=0.7, zorder=9)
        allp = np.concatenate([r["raw_c"], r["gt_c"], r["ch_c"]])
        assert (allp >= 0).all() and (allp[:, 0] <= W).all() and (allp[:, 1] <= H).all() or print("  path leaves view")
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
    fig.legend(handles=[Line2D([], [], color=fs.ALT, lw=1.4, label="tool path in camera frame"),
                        Line2D([], [], color=fs.INK, lw=2.4, label="true path in tissue frame"),
                        Line2D([], [], color="#5FE0D0", lw=1.2, label="chained homographies (drawn on the true path)"),
                        Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec=fs.INK, label="start")],
               loc="center", bbox_to_anchor=(0.5, 0.09 / fh), ncol=4, handlelength=1.6, columnspacing=1.6)
    fs.save(fig, "fig_simulator_showcase")


if __name__ == "__main__":
    main()
