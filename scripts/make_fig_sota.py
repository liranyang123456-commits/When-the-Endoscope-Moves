"""Motion quintiles, transition hazard, and paired tests (Fig. S8), drawn 1:1 at print size.

(a) Per-fold instrument AP by 1-s RAFT motion quintile, single frames vs. causal / bi-directional EMA.
(b) Rate of instrument-set changes between consecutive frames, and the MSE-optimal causal gain it implies.
(c) Q5 frames split into stationary and transition frames, for three single-backbone streams.
(d) Paired instrument-AP differences (5 folds, 95% Student-t interval) with fold or video wins.
The benchmark comparison is in Tables X/XI and Fig. 7 of the paper and is not repeated here.
Data: results/fusion_and_hazard/multibackbone_summary.json, results/official_convnext/bins_raft.json;
rows R3-R6 and S2- of (d) are the values of supplementary Tables `audit` and `stats`.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs

D = json.loads((fs.ROOT / "results/fusion_and_hazard/multibackbone_summary.json").read_text())
P3X = json.loads((fs.ROOT / "results/prop3_exact/prop3_exact.json").read_text())
EDGES = json.loads((fs.ROOT / "results/official_convnext/bins_raft.json").read_text())["edges"]
STREAMS = [("resnet50_15runs", "R50", "-^", fs.GRAY_D), ("convnext_tiny_5runs", "CNX-T", "-o", fs.BASE),
           ("swin_t_5runs", "Swin-T", "-s", fs.ALT)]
# label, mean, half-width of the 95% interval, wins, p (from the supplementary tables)
AUDIT = [("R5$^{\\prime\\prime}$: strongest ego pretraining", -11.8, 2.5, "0/5 folds", "p<.001"), ("R6: motion augmentation", -2.8, 2.4, "0/5 folds", "p=.029"),
         ("R3: sim. ego initialization", 0.2, 0.9, "2/5 folds", "p=.52"), ("R50: discounted vs. constant EMA", -0.14, 0.13, "9/50 videos", "p=2e-4"),
         ("R4: motion-gated TCN", -0.10, 0.07, "0/5 folds", "p=.020")]
FUSION = [("fused3_offline_vs_online_i", "M5: offline vs. online"), ("fused3_online_vs_r50_3seed_ema", "M5 online vs. 3×R50 + EMA"),
          ("convnext_ema_vs_single", "CNX-T: EMA vs. single frame"), ("swin_ema_vs_single", "Swin-T: EMA vs. single frame"),
          ("r50_ema_vs_single", "R50: EMA vs. single frame")]


def main():
    fs.setup()
    fig = plt.figure(figsize=(fs.TEXT_W, 4.55))
    x = np.arange(5)
    b = [f"{e:.0f}" for e in EDGES]
    ticks = [f"Q1\n<{b[0]}", f"Q2\n{b[0]}–{b[1]}", f"Q3\n{b[1]}–{b[2]}", f"Q4\n{b[2]}–{b[3]}", f"Q5\n>{b[3]}"]

    # (a) quintile curves
    ax = fig.add_axes([0.055, 0.640, 0.405, 0.320])
    q = D["instrument_ap_by_quintile"]
    for k, lab, fmt, col in (("fused3_offline_bi_ema", "M5 + bi-EMA (offline)", "-D", fs.OURS2), ("fused3_online_ema", "M5 + EMA (online)", "-o", fs.OURS),
                             ("r50_ema", "R50 + EMA", "-^", fs.GRAY_D), ("convnext_single", "CNX-T single frame", "--o", fs.BASE),
                             ("swin_single", "Swin-T single frame", "--s", fs.ALT), ("r50_single", "R50 single frame", "--^", fs.GRAY_D)):
        v = np.array(q[k]) * 100
        ax.plot(x, v, fmt, color=col, lw=1.1, ms=3.4, mec="white", mew=0.3, label=lab)
        print(f"  (a) {lab:24s} {v.round(1).tolist()}")
    ax.set_xticks(x); ax.set_xticklabels(ticks)
    ax.set_xlim(-0.2, 4.2); ax.set_ylim(74, 98); ax.set_yticks([75, 80, 85, 90, 95])
    ax.set_xlabel("1-s camera motion (px at 480-px height)", labelpad=1)
    ax.set_ylabel("instrument AP (%)", labelpad=1)
    ax.set_title("(a) Instrument AP vs. camera motion", loc="left", pad=4)
    ax.legend(loc="lower left", ncol=2, handlelength=2.0, columnspacing=1.0, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
    fs.grid(ax)

    # (b) two measures on two stacked axes
    ax = fig.add_axes([0.555, 0.825, 0.440, 0.135])
    h = np.array([r["step_transition_rate"] for r in D["hazard_by_motion_quintile"]]) * 100
    ax.bar(x, h, width=0.55, color=fs.GRAY)
    for xi, v in zip(x, h):
        ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    print(f"  (b) hazard {h.round(2).tolist()}  Q5/Q1 = {h[4] / h[0]:.2f}")
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(0, 19); ax.set_yticks([0, 5, 10, 15]); ax.set_xticks(x); ax.set_xticklabels([])
    ax.set_ylabel("changes (%)", labelpad=5)
    ax.set_title("(b) Instrument changes per 1-s step, and optimal gain", loc="left", pad=4)
    fs.grid(ax)
    ax = fig.add_axes([0.555, 0.640, 0.440, 0.150])
    for k, lab, fmt, col in STREAMS:
        g = np.array([r["a_star_exact"] for r in P3X[k]["rows"]])
        ax.plot(x, g, fmt, color=col, lw=1.1, ms=3.4, mec="white", mew=0.3, label=lab)
        print(f"  (b) gain {lab:7s} {g.round(3).tolist()}")
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(0.35, 0.63); ax.set_yticks([0.4, 0.5, 0.6])
    ax.set_xticks(x); ax.set_xticklabels(ticks)
    ax.set_xlabel("1-s camera motion (px at 480-px height)", labelpad=1)
    ax.set_ylabel("optimal gain", labelpad=1)
    ax.legend(loc="upper left", ncol=3, handlelength=1.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)
    fs.grid(ax)

    # (c) stationary vs. transition frames in Q5
    ax = fig.add_axes([0.055, 0.080, 0.325, 0.385])
    pos, labs = [], []
    for g, (reg, name) in enumerate((("Q5_stationary", "stationary"), ("Q5_transition", "transition"))):
        for j, (k, lab, _, _) in enumerate(STREAMS):
            r = D["q5_corruption_transition_tradeoff"][k][reg]
            p = g * 3.6 + j
            s0, s1, s2 = (100 * r[m] for m in ("ap_single", "ap_ema", "ap_motion_downweighted_30px"))
            ax.vlines(p, min(s0, s1, s2), max(s0, s1, s2), color=fs.GRID, lw=2.0, zorder=1)
            for v, mk, col, dx, ha in ((s0, "o", fs.BASE, 5, "left"), (s1, "o", fs.OURS, 5, "left"), (s2, "s", fs.ALT, 5, "left")):
                ax.plot(p, v, mk, color=col, ms=4.6, mec="white", mew=0.4, zorder=3)
            print(f"  (c) {lab:7s} {name:10s} single {s0:.1f}  EMA {s1:.1f}  discounted {s2:.1f}  ({s2 - s1:+.1f})")
            if g == 1:
                ax.annotate(f"−{s1 - s2:.1f}", (p, (s1 + s2) / 2), xytext=(3, 0), textcoords="offset points", va="center", ha="left", fontsize=6.5)
            pos.append(p); labs.append(lab)
        ax.text(g * 3.6 + 1, 97.5, name, ha="center", va="center", fontsize=7.0)
    ax.axvline(2.8, color=fs.GRID, lw=0.8)
    ax.set_xticks(pos); ax.set_xticklabels(labs); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 6.4); ax.set_ylim(48, 100); ax.set_yticks([50, 60, 70, 80, 90])
    ax.set_ylabel("pooled instrument AP (%)", labelpad=1)
    ax.set_title("(c) Fastest quintile (Q5)", loc="left", pad=4)
    for mk, col, lab in (("o", fs.BASE, "single frame"), ("o", fs.OURS, "EMA"), ("s", fs.ALT, "motion-discounted")):
        ax.plot([], [], mk, color=col, ms=4.6, mec="white", mew=0.4, label=lab)
    ax.legend(loc="lower left", labelspacing=0.25, handletextpad=0.1, borderaxespad=0.1)
    fs.grid(ax)

    # (d) paired differences
    ax = fig.add_axes([0.632, 0.080, 0.165, 0.385])
    rows = list(AUDIT)
    for k, lab in FUSION:
        f, v = D["contrasts"][k]["fold"], D["contrasts"][k]["video"]
        rows.append((lab, 100 * f["diff"], 100 * f["ci95_half"], f"{v['wins']}/{v['n_videos']} videos", f"p={v['p_perm']:.0e}".replace("e-0", "e-")))
    y = np.arange(len(rows))
    for yi, (lab, m, ci, w, p) in zip(y, rows):
        sig = abs(m) > ci
        col = fs.GRAY_D if not sig else (fs.OURS if m > 0 else fs.TRAIL)
        ax.plot([m - ci, m + ci], [yi, yi], color=col, lw=1.3, solid_capstyle="butt", zorder=2)
        ax.plot(m, yi, "o", color=col, ms=4.2, mec="white", mew=0.4, zorder=3)
        t = f"{m:+.2f}" if abs(m) < 1 or yi >= len(AUDIT) else f"{m:+.1f}"
        for xt, s, ha in ((1.22, t.replace("-", "−"), "right"), (1.74, w, "right"), (1.80, p.replace("e-", "e−"), "left")):
            ax.text(xt, yi, s, transform=ax.get_yaxis_transform(), va="center", ha=ha, fontsize=6.5)
        print(f"  (d) {lab:36s} {m:+.2f} ± {ci:.2f}  {w}, {p}")
    ax.axvline(0, color=fs.INK, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-15, 5.2); ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xticks([-15, -10, -5, 0, 5]); ax.set_xticklabels(["−15", "−10", "−5", "0", "+5"])
    ax.set_xlabel("instrument AP difference (pp)", labelpad=1)
    ax.set_title("(d) Paired differences in instrument AP", loc="left", pad=4, x=-1.16)
    ax.spines["left"].set_visible(False)
    fs.grid(ax, "x")
    fs.save(fig, "fig_sota")


if __name__ == "__main__":
    main()
