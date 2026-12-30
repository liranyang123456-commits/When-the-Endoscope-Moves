"""CholecT50 instrument AP under camera ego-motion (Fig. 4), drawn 1:1 at print size.

(a) Per-instrument pooled AP, Q1 calm vs. Q5 fast, and causal EMA recovery (ConvNeXt-T).
(b) Per-fold instrument AP across motion quintiles for three backbones and MAF-Full (M5).
(c) Single-frame ROC-AUC across quintiles within each sharpness tertile (ResNet-50).
Outputs: paper/figs/fig_motion_instrument.pdf and paper/figs/fig_motion_instrument.png
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs


def main():
    R = fs.ROOT / "results"
    load = lambda p: json.loads((R / p).read_text(encoding="utf-8"))
    m1 = load("official_rn50/m1_confound_raft_15runs.json")
    pi_r50 = load("official_rn50/m1_per_instrument_15runs.json")
    pi_cnx = load("official_convnext/m1_per_instrument.json")
    iq = load("fusion_and_hazard/multibackbone_summary.json")["instrument_ap_by_quintile"]

    fs.setup()
    fig = plt.figure(figsize=(fs.COL_W, 2.85))

    # (a) per-instrument AP: a dot plot, because the axis does not start at zero
    ax = fig.add_axes([0.115, 0.635, 0.875, 0.255])
    order = [2, 3, 0, 1, 4, 5]
    names = [pi_r50["names"][i] for i in order]
    prev = np.array(pi_r50["prevalence_by_quintile"]) * 100
    ap = lambda d, k, q: np.array([d[k][q][i] * 100 for i in order])
    q1, q5, ema, r50 = ap(pi_cnx, "ap_single", 0), ap(pi_cnx, "ap_single", 4), ap(pi_cnx, "ap_ema", 4), ap(pi_r50, "ap_single", 4)
    x = np.arange(6)
    ax.vlines(x - 0.10, q5, q1, color=fs.BASE, lw=1.0, zorder=2)
    kw = dict(ls="none", mec="white", mew=0.4, zorder=3)
    ax.plot(x - 0.10, q1, marker="o", ms=4.6, color=fs.INK, label="CNX-T, Q1", **kw)
    ax.plot(x - 0.10, q5, marker="o", ms=4.6, color=fs.BASE, label="CNX-T, Q5", **kw)
    ax.plot(x + 0.10, ema, marker="D", ms=4.0, color=fs.OURS, label="CNX-T + EMA, Q5", **kw)
    ax.plot(x + 0.30, r50, marker="^", ms=4.6, color=fs.GRAY_D, label="R50, Q5", **kw)
    for k in range(6):
        d = q5[k] - q1[k]
        if d <= -8:
            ax.text(x[k] - 0.17, (q1[k] + q5[k]) / 2, f"−{abs(d):.0f}", ha="right", va="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([])
    for k, (n, i) in enumerate(zip(names, order)):
        for dy, s in ((-9, n), (-17, f"{prev[0][i]:.0f}→{prev[4][i]:.0f}%")):
            ax.annotate(s, (k, 0), xycoords=("data", "axes fraction"), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="baseline", fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 5.6)
    ax.set_ylim(50, 102)
    ax.set_yticks([60, 80, 100])
    ax.set_ylabel("Pooled AP (%)", labelpad=1)
    fig.text(0.547, 0.988, "(a) Per-instrument AP, calm Q1 vs. fast Q5 (prevalence below)", ha="center", va="top",
             fontsize=7.3, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 0.965), ncol=4, handlelength=0.8, columnspacing=1.0,
              handletextpad=0.4, borderaxespad=0)
    fs.grid(ax)

    x5 = np.arange(5)
    # (b) per-fold AP across quintiles
    ax = fig.add_axes([0.115, 0.105, 0.358, 0.345])
    for lab, key, fmt, col in [
        ("M5 offline", "fused3_offline_bi_ema", "-D", fs.OURS2), ("M5 online", "fused3_online_ema", "-o", fs.OURS),
        ("CNX-T", "convnext_single", "--o", fs.BASE), ("Swin-T", "swin_single", "--s", fs.ALT),
        ("R50", "r50_single", "--^", fs.GRAY_D),
    ]:
        ax.plot(x5, np.array(iq[key]) * 100, fmt, color=col, lw=1.1, ms=3.0, mec="white", mew=0.3, label=lab)
    ax.set_ylim(70.5, 97.5)
    ax.set_yticks([75, 80, 85, 90, 95])
    ax.set_ylabel("Per-fold AP (%)", labelpad=2)
    ax.set_title("(b) AP vs. motion", pad=3)
    ax.legend(loc="lower left", ncol=2, handlelength=1.7, columnspacing=0.8, handletextpad=0.4,
              borderaxespad=0.0, labelspacing=0.25, bbox_to_anchor=(0.0, 0.0))

    # (c) sharpness tertiles: an ordered variable, so one hue from light to dark
    ax2 = fig.add_axes([0.632, 0.105, 0.358, 0.345])
    W = np.array(m1["auc_by_quintile_within_sharpness"]["inst"], float)
    for row, col, mk, lab in zip(W, ("#7DB7E8", "#3B7DD8", "#1B3A7A"), "soD", ("blurriest third", "middle third", "sharpest third")):
        ax2.plot(x5, row, "-" + mk, color=col, lw=1.1, ms=3.0, mec="white", mew=0.3, label=lab)
    ax2.set_ylim(0.892, 0.982)
    ax2.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98])
    ax2.set_ylabel("R50 ROC-AUC", labelpad=2)
    ax2.set_title("(c) By image sharpness", pad=3)
    ax2.legend(loc="lower left", handlelength=1.7, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25)

    for a in (ax, ax2):
        a.set_xticks(x5)
        a.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
        a.set_xlabel("Motion quintile", labelpad=0.5)
        fs.grid(a)
    fs.save(fig, "fig_motion_instrument")


if __name__ == "__main__":
    main()
