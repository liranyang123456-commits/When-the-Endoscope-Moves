"""Paper figures (v2 experiments). Run on the server.

Usage: python make_figs_v2.py <figure> [out_dir]
  figure in {real, identifiability, policy, ap_bins, all}
Outputs PDF figures to <out>/ (default /data/egomotion/results/paper_figs_v2).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path("/data/egomotion/results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else RES / "paper_figs_v2")
DATA = Path("/data/egomotion/data/cholect50/data")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "figure.dpi": 300, "axes.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
C_RAW, C_ORC, C_PRED, C_GEO = "#7f7f7f", "#1b9e77", "#7570b3", "#d95f02"


def _arrows(img, fx, fy, step=36, scale=1.6, color=(255, 255, 0)):
    """Yellow arrows with a dark outline, drawn on a full-resolution image."""
    o = img.copy()
    pts = [(x, y) for y in range(step // 2, o.shape[0], step) for x in range(step // 2, o.shape[1], step)]
    for (x, y) in pts:
        dx, dy = fx[y, x] * scale, fy[y, x] * scale
        if np.hypot(dx, dy) < 2.5:
            continue
        end = (int(round(x + dx)), int(round(y + dy)))
        cv2.arrowedLine(o, (x, y), end, (0, 0, 0), 5, tipLength=0.3, line_type=cv2.LINE_AA)
    for (x, y) in pts:
        dx, dy = fx[y, x] * scale, fy[y, x] * scale
        if np.hypot(dx, dy) < 2.5:
            continue
        end = (int(round(x + dx)), int(round(y + dy)))
        cv2.arrowedLine(o, (x, y), end, color, 3, tipLength=0.3, line_type=cv2.LINE_AA)
    return o


def _example(vid, i):
    """(observed-flow panel, next frame, residual panel) for the pair (i, i+1)."""
    a = cv2.cvtColor(cv2.imread(str(DATA / vid / f"{i:06d}.png")), cv2.COLOR_BGR2RGB)
    b = cv2.cvtColor(cv2.imread(str(DATA / vid / f"{i+1:06d}.png")), cv2.COLOR_BGR2RGB)
    h, w = a.shape[:2]
    s = 240 / h
    rw = int(w * s)
    ga = cv2.cvtColor(cv2.resize(a, (rw, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, (rw, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    fv = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    yy, xx = np.mgrid[4:240:8, 4:rw:8]
    p0 = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel(), xx.ravel()].astype(np.float64)
    H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 1.0, maxIters=3000, confidence=0.995)
    gy, gx = np.mgrid[0:240, 0:rw]
    ph = np.stack([gx, gy, np.ones_like(gx)], -1).astype(np.float64) @ H.T
    res = np.stack([fv[..., 0] - (ph[..., 0] / ph[..., 2] - gx),
                    fv[..., 1] - (ph[..., 1] / ph[..., 2] - gy)], -1)
    up = lambda f: cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) * (h / 240)
    a = cv2.resize(a, (854, 480), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (854, 480), interpolation=cv2.INTER_AREA)
    f_up, r_up = up(fv), up(res)
    return (_arrows(a, f_up[..., 0], f_up[..., 1]), b,
            _arrows(a, r_up[..., 0], r_up[..., 1]))


def fig_real():
    df = pd.read_csv(RES / "cholect50_stageA_v2/ego_metrics_v2.csv")
    has = (df.valid_frac > 0.05) & np.isfinite(df.flow_med)
    fig = plt.figure(figsize=(6.7, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.3])
    examples = [("VID01", 213), ("VID01", 2)]      # (video, previous-frame file index)
    titles = ["observed motion $F$", "next frame (1 s later)",
              "motion left after the best\nglobal camera warp"]
    for r, (vid, i) in enumerate(examples):
        panels = _example(vid, i)
        for c, im in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(im, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(titles[c], fontsize=7.6)
        fig.text(-0.012, 1.0 - r * 0.285 - 0.05, f"({chr(97 + r)})", fontsize=9,
                 fontweight="bold", transform=fig.transFigure)
    ax1 = fig.add_subplot(gs[2, 0:2])
    ax2 = fig.add_subplot(gs[2, 2])
    fm = df.flow_med[has].to_numpy()
    ax1.hist(np.clip(fm, 0, 40), bins=80, color="#4a7fb5")
    med = float(np.median(fm))
    ax1.axvline(med, color="k", lw=1)
    ax1.text(med + 0.8, ax1.get_ylim()[1] * 0.88, f"median {med:.1f} px\n(2.3% of image height per s)",
             fontsize=7.2, va="top")
    ax1.set_xlabel("median pixel displacement per frame pair (px)")
    ax1.set_ylabel("frame pairs")
    ax1.set_title("(c) apparent motion, all 100,801 frame pairs", fontsize=7.8, loc="left")
    c4 = df.d_share2[has & np.isfinite(df.d_share2)].to_numpy()
    ax2.hist(c4, bins=40, color="#c0504d")
    ax2.axvline(0.5, color="k", lw=1, ls="--")
    frac = (c4 >= 0.5).mean() * 100
    ax2.text(0.52, ax2.get_ylim()[1] * 0.9, f"majority-\ncoherent:\n{frac:.1f}%", fontsize=7.0, va="top")
    ax2.axvline(np.median(c4), color="k", lw=1)
    ax2.text(np.median(c4) - 0.03, ax2.get_ylim()[1] * 0.45, f"median\n{np.median(c4):.2f}", fontsize=7.0, ha="right")
    ax2.set_xlabel("coherent share $c_4$", fontsize=8.5)
    ax2.set_title("(d) stillness", fontsize=7.8, loc="left")
    ax2.tick_params(labelsize=7)
    fig.savefig(OUT / "fig_real_motion.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_real_motion.pdf", flush=True)


def fig_identifiability():
    """Skill vs stillness ratio at three levels of residual motion of the still set."""
    sa = json.load(open(RES / "cholect50_stageA_v2/stageA_v2.json"))
    q = sa["coherence"]["share_within_4px"]
    panels = [("", "still set exactly rigid"), ("_j1", "still set jitters by 1 px"),
              ("_j2", "still set jitters by 2 px")]
    series = [("blind RANSAC", "blind RANSAC", C_GEO, "s"),
              ("oracle R -> blind", "RANSAC on the true still set", C_ORC, "^"),
              ("learned ego", "learned regression", C_PRED, "o")]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3), sharey=True, constrained_layout=True)
    for ax, (tag, title), letter in zip(axes, panels, "abc"):
        r = json.load(open(RES / f"p1v2/p1v2_analysis{tag}.json"))["by_alpha"]
        al = sorted(float(a) for a in r)
        ax.axvspan(q["p25"], q["p75"], color="0.9", zorder=0)
        for key, label, col, mk in series:
            ax.plot(al, [r[f"{a:g}"]["est"][key]["skill"] for a in al], marker=mk, ms=2.6, lw=1.1,
                    color=col, label=label)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"({letter}) {title}", fontsize=7.6, loc="left")
        ax.set_xlabel(r"still-pixel ratio $\alpha$")
        ax.set_xlim(-0.03, 1.03)
    axes[0].set_ylabel("skill (1 $-$ error / identity error)")
    axes[0].text((q["p25"] + q["p75"]) / 2, 0.05, "real\nvideo", ha="center", fontsize=7.0, color="0.35",
                 transform=axes[0].get_xaxis_transform())
    axes[2].legend(fontsize=7.0, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(OUT / "fig_identifiability.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_identifiability.pdf", flush=True)


def fig_policy():
    r = json.load(open(RES / "p2v2/p2v2_results.json"))
    acc, pools = r["acc"], r["pools"]
    tests = ["independent/test", "follows/test", "anti/test"]
    comp = [("raw", "no compensation (raw flow)", C_RAW, "s"),
            ("comp_pred", "learned regressor", C_PRED, "^"),
            ("comp_ransac", "blind RANSAC", C_GEO, "D"),
            ("comp_oracle", "true warp", C_ORC, "o")]
    err_of = {"raw": "ego_err_identity_px", "comp_pred": "ego_err_pred_px",
              "comp_ransac": "ego_err_ransac_px", "comp_oracle": 0.0}
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.8), gridspec_kw={"width_ratios": [1, 1.15]},
                             constrained_layout=True)
    ax = axes[0]
    for t in tests:
        for v, label, col, mk in comp:
            e = err_of[v] if isinstance(err_of[v], float) else pools[t][err_of[v]]
            y = acc[f"independent|{v}"][t]["mean"]
            ax.plot(e, y, mk, ms=4.5, color=col)
        ax.plot([pools[t][err_of[v]] if not isinstance(err_of[v], float) else 0.0 for v, *_ in comp],
                [acc[f"independent|{v}"][t]["mean"] for v, *_ in comp], "-", lw=0.8,
                color="0.75", zorder=0)
    ax.set_xlabel(r"ego error of the compensating warp (px)")
    ax.set_ylabel("verb accuracy")
    ax.set_title("(a) dose$-$response", fontsize=8, loc="left")
    ax.annotate("independent", (14.15, 0.287), xytext=(9.5, 0.278), fontsize=7.0)
    ax.annotate("follows", (17.15, 0.286), xytext=(15.6, 0.268), fontsize=7.0)
    ax.annotate("anti", (11.11, 0.274), xytext=(6.2, 0.288), fontsize=7.0)
    handles = [plt.Line2D([], [], marker=mk, ls="", color=col, ms=4, label=label)
               for v, label, col, mk in comp]
    ax.legend(handles=handles, fontsize=7.0, loc="lower left", borderaxespad=0.4)
    ax = axes[1]
    x = np.arange(3)
    for k, (v, label, col, mk) in enumerate(comp[::3]):          # raw and oracle only
        for tr, off, alpha in (("follows", -0.16, 1.0), ("independent", 0.16, 0.55)):
            ys = [acc[f"{tr}|{v}"][t]["mean"] for t in tests]
            ax.bar(x + off + (k - 0.5) * 0.14, ys, width=0.13, color=col, alpha=alpha,
                   label=f"{label}, trained {tr}")
    ax.set_xticks(x)
    ax.set_xticklabels(["independent", "follows", "anti"], fontsize=7)
    ax.set_xlabel("camera policy at test time")
    ax.set_title("(b) policy shift: raw vs.\ compensated", fontsize=8, loc="left")
    ax.legend(fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_ylim(0.24, 0.50)
    fig.savefig(OUT / "fig_policy.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_policy.pdf", flush=True)


def fig_ap_bins():
    r = json.load(open(RES / "probes_v2/probes_v2_results.json"))
    t = r["table"]
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.4), constrained_layout=True)
    for ax, feat, col, title in zip(axes[:2], ("flow84", "clip"), ("#c0392b", "#2471a3"),
                                    ("(a) flow features", "(b) CLIP features")):
        for task, mk, ls in (("verb", "o", "-"), ("inst", "s", "--")):
            ax.plot(range(5), t[feat][task]["by_flow_bin"], mk + ls, ms=3, lw=1.2, color=col, label=task)
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"{a:.0f}–{b:.0f}" for a, b in r["flow_med_range_by_bin"]],
                           fontsize=7.0, rotation=30, ha="right")
        ax.set_xlabel("median pixel displacement (px)")
        ax.set_title(title, fontsize=8, loc="left")
    axes[0].set_ylabel("AP (5-fold mean)")
    axes[0].legend(fontsize=7)
    ax = axes[2]
    for feat, col, label in (("flow84", "#c0392b", "flow"), ("clip", "#2471a3", "CLIP")):
        ax.plot(range(5), t[feat]["verb"]["by_share_bin"], "o-", ms=3, lw=1.2, color=col, label=label)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{a:.2f}–{b:.2f}" for a, b in r["share_range_by_bin"]],
                       fontsize=7.0, rotation=30, ha="right")
    ax.set_xlabel("coherent share $c_4$", fontsize=8.5)
    ax.set_title("(c) verb AP vs. stillness", fontsize=8, loc="left")
    ax.legend(fontsize=7)
    fig.savefig(OUT / "fig_ap_bins.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_ap_bins.pdf", flush=True)


def fig_robustness():
    """Test AP under additional injected camera motion, by training condition."""
    s = json.load(open(RES / "audit/summary.json"))
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.3), sharey=False, constrained_layout=True)
    series = []
    for model, cond, label, col, mk in (
            ("rn18", "A_imagenet", "control (ImageNet init)", "#555555", "s"),
            ("rn18", "B_realinj", "R5: ego pretraining", C_PRED, "o"),
            ("rn18b", "B_realinj", "R5, stronger pretraining", C_ORC, "^"),
            ("rn18aug", "C_aug", "R6: camera-motion augmentation", C_GEO, "D")):
        d = s.get(model)
        if not d:
            continue
        rows = [v for v in (d["per_fold"][str(k)].get(cond + "_inj") for k in d["folds"])
                if v is not None]
        if rows:
            series.append((label, col, mk, {lvl: [r[lvl] for r in rows] for lvl in rows[0]}))
    levs = [f"{l:g}" for l in (0.0, 5.6, 11.2, 16.0)]
    xs = np.array([0.0, 5.6, 11.2, 16.0])
    for ax, task, letter in zip(axes, ("verb", "inst"), "ab"):
        for label, col, mk, rows in series:
            if not all(lvl in rows and rows[lvl] for lvl in levs):
                continue
            ys = np.array([[r[task] for r in rows[lvl]] for lvl in levs])
            ax.plot(xs, ys.mean(1), marker=mk, ms=3.2, lw=1.2, color=col, label=label)
            ax.fill_between(xs, ys.mean(1) - ys.std(1), ys.mean(1) + ys.std(1), color=col, alpha=0.15, lw=0)
        ax.set_xlabel(r"injected camera step at test time (px)")
        ax.set_ylabel(f"{task} AP")
        ax.set_title(f"({letter}) {'verb' if task == 'verb' else 'instrument'}", fontsize=8, loc="left")
    axes[0].legend(fontsize=7.0, loc="lower left")
    fig.savefig(OUT / "fig_robustness.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_robustness.pdf", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    todo = ["real", "identifiability", "policy", "ap_bins", "robustness"] if which == "all" else [which]
    for name in todo:
        try:
            globals()[f"fig_{name}"]()
        except Exception as e:  # noqa: BLE001 - report which figure is not ready
            print(f"{name}: not ready ({type(e).__name__}: {e})", flush=True)
