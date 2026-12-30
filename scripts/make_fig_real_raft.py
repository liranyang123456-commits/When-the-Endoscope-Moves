"""Fig. 2 (Sec. 3) with RAFT flow: example pairs, motion and coherent-share distributions.

Same layout as make_figs_v2.fig_real (Farneback); the flow is RAFT-large at the
Stage-A work height (stageA_raft.work / raft_batch), and the distributions are
read from the RAFT Stage-A table. Run on the server.

Usage: python make_fig_real_raft.py <ego_metrics_raft.csv> <out_pdf>
Palette: blue #257de0 and orange #f47230, slots 1-2 of the reference palette
(validated); each panel carries one series, so no legend is needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageA_raft as sa  # noqa: E402

DATA = Path("/data/egomotion/data/cholect50/data")
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
C1, C2 = "#257de0", "#f47230"


def _arrows(img, fx, fy, step=36, scale=1.0, color=(255, 255, 0)):
    o = img.copy()
    pts = [(x, y) for y in range(step // 2, o.shape[0], step) for x in range(step // 2, o.shape[1], step)]
    for width, col in ((5, (0, 0, 0)), (3, color)):
        for (x, y) in pts:
            dx, dy = fx[y, x] * scale, fy[y, x] * scale
            if np.hypot(dx, dy) < 2.5:
                continue
            cv2.arrowedLine(o, (x, y), (int(round(x + dx)), int(round(y + dy))), col, width, tipLength=0.3,
                            line_type=cv2.LINE_AA)
    return o


def _example(vid, i, scale=1.0):
    a = cv2.cvtColor(cv2.imread(str(DATA / vid / f"{i:06d}.png")), cv2.COLOR_BGR2RGB)
    b = cv2.cvtColor(cv2.imread(str(DATA / vid / f"{i + 1:06d}.png")), cv2.COLOR_BGR2RGB)
    g480 = [sa.resize_to_height(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)) for x in (a, b)]
    wa, wb, valid, s, rw, hw = sa.work(g480[0], g480[1])
    fv = sa.raft_batch([wa], [wb])[0]
    yy, xx = np.mgrid[4:240:8, 4:rw:8]
    ok = valid[yy.ravel(), xx.ravel()] > 0
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    H, _ = cv2.findHomography(p0, p1, cv2.RANSAC, 1.0, maxIters=3000, confidence=0.995)
    gy, gx = np.mgrid[0:240, 0:rw]
    ph = np.stack([gx, gy, np.ones_like(gx)], -1).astype(np.float64) @ H.T
    res = np.stack([fv[..., 0] - (ph[..., 0] / ph[..., 2] - gx), fv[..., 1] - (ph[..., 1] / ph[..., 2] - gy)], -1)
    vm = valid.astype(bool)
    mag = np.hypot(fv[..., 0], fv[..., 1])[vm] / s
    rmag = np.hypot(res[..., 0], res[..., 1])[vm] / s
    h, w = a.shape[:2]
    up = lambda f: cv2.resize(f.astype(np.float32), (854, 480), interpolation=cv2.INTER_LINEAR) * (480 / 240)
    a8 = cv2.resize(a, (854, 480), interpolation=cv2.INTER_AREA)
    b8 = cv2.resize(b, (854, 480), interpolation=cv2.INTER_AREA)
    f_up, r_up = up(fv), up(res)
    return (_arrows(a8, f_up[..., 0], f_up[..., 1], scale=scale), b8,
            _arrows(a8, r_up[..., 0], r_up[..., 1], scale=scale),
            float(np.median(mag)), float(np.median(rmag)))


def main():
    df = pd.read_csv(sys.argv[1])
    out = Path(sys.argv[2])
    has = (df.valid_frac > 0.05) & np.isfinite(df.flow_med)
    fig = plt.figure(figsize=(6.7, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.3])
    examples = [("VID01", 213, 1.0), ("VID01", 2, 0.4)]     # (video, previous-frame file index, arrow scale)
    titles = ["observed motion $F$ (RAFT)", "next frame (1 s later)", "motion left after the best\nglobal camera warp"]
    for r, (vid, i, sc) in enumerate(examples):
        *panels, m, rm = _example(vid, i, sc)
        tag = "" if sc == 1.0 else f", arrows \u00d7{sc:g}"
        for c, im in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(im, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(titles[c], fontsize=7.6)
            if c == 0:
                ax.text(0.02, 0.04, f"median {m:.0f} px{tag}", transform=ax.transAxes, fontsize=6.5, color="white",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#191919", ec="none", alpha=0.7))
            if c == 2:
                ax.text(0.02, 0.04, f"median {rm:.0f} px{tag}", transform=ax.transAxes, fontsize=6.5, color="white",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#191919", ec="none", alpha=0.7))
        fig.text(-0.012, 1.0 - r * 0.285 - 0.05, f"({chr(97 + r)})", fontsize=9, fontweight="bold",
                 transform=fig.transFigure)
        print(f"example {vid} {i}: median motion {m:.1f} px, residual {rm:.1f} px", flush=True)
    ax1 = fig.add_subplot(gs[2, 0:2])
    ax2 = fig.add_subplot(gs[2, 2])
    fm = df.flow_med[has].to_numpy()
    bins = np.logspace(np.log10(0.3), np.log10(400), 70)
    ax1.hist(np.clip(fm, 0.3, 400), bins=bins, color=C1, edgecolor="white", linewidth=0.3)
    ax1.set_xscale("log")
    med = float(np.median(fm))
    ax1.axvline(med, color="#191919", lw=1)
    ax1.text(med * 1.1, ax1.get_ylim()[1] * 0.97, f"median {med:.1f} px\n({100 * med / 480:.1f}% of image height per s)",
             fontsize=7.0, va="top", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax1.set_xlabel("median pixel displacement per frame pair (px, log scale)")
    ax1.set_ylabel("frame pairs")
    ax1.set_title(f"(c) apparent motion, all {len(df):,} frame pairs", fontsize=7.8, loc="left")
    c4 = df.d_share2[has & np.isfinite(df.d_share2)].to_numpy()
    ax2.hist(c4, bins=40, color=C2, edgecolor="white", linewidth=0.3)
    ax2.axvline(0.5, color="#191919", lw=1, ls=(0, (6, 4)))
    frac = (c4 >= 0.5).mean() * 100
    ax2.text(0.53, ax2.get_ylim()[1] * 0.97, f"majority-\ncoherent:\n{frac:.1f}%", fontsize=7.0, va="top",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax2.axvline(np.median(c4), color="#191919", lw=1)
    ax2.text(np.median(c4) - 0.03, ax2.get_ylim()[1] * 0.97, f"median\n{np.median(c4):.2f}", fontsize=7.0, ha="right",
             va="top", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax2.set_xlabel("coherent share $c_4$", fontsize=8.5)
    ax2.set_title("(d) coherence", fontsize=7.8, loc="left")
    ax2.tick_params(labelsize=7)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(f"wrote {out}: median {med:.2f}, c4 median {np.median(c4):.3f}, c4>=0.5 {frac:.1f}%", flush=True)


if __name__ == "__main__":
    main()
