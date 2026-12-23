"""Internal ablation curves of MAF on CholecT50 (Fig. S9), drawn 1:1 at print size.

(a) Backbone subsets, offline: instrument, verb and triplet AP (mean +- sd over five folds), one panel per task.
(b) Temporal filter families on Q5 stationary vs. transition frames (pooled instrument AP, M5 stream).
(c) Q5 calibration: Brier score and 15-bin ECE (x100) for instruments and verbs, one panel per task.
(d) Temporal gain sweep on the M5 stream: instrument and verb AP, one panel per task.
Data: results/fusion_and_hazard/reviewer_ablation.json.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs

SUB = [("r50_1seed", "R50"), ("r50_3seed_homog_M3", "3$\\times$R50 ($M$=3)"), ("cnx_1seed", "CNX-T"), ("swin_1seed", "Swin-T"),
       ("pair_cnx_swin", "MAF-Lite (M2)"), ("hetero_M3_1each", "MAF (M3)"), ("full_M5_3r50_cnx_swin", "MAF-Full (M5)")]
FILT = [("single_frame", "single frame"), ("motion_disc_S2minus_m30", "motion-disc. $S_2^-$"), ("causal_median", "causal median"),
        ("causal_boxcar", "causal boxcar"), ("causal_ema_S1", "causal EMA $S_1$"), ("prop3_hazard_boost_S2plus_fix", "hazard boost $S_2^+$"),
        ("offline_gaussian", "offline Gaussian"), ("offline_bi_ema", "offline bi-EMA")]
CAL = [("r50_s0", "R50"), ("cnx_s0", "CNX-T"), ("swin_s0", "Swin-T"), ("f3_s0", "M5, 1-f"), ("f3_on", "M5 online"), ("f3_off", "M5 offline")]


def main():
    d = json.loads((fs.ROOT / "results/fusion_and_hazard/reviewer_ablation.json").read_text(encoding="utf-8"))
    fs.setup()
    H = 4.05
    fig = plt.figure(figsize=(fs.TEXT_W, H))
    top, bot, h1, h2 = 0.590, 0.085, 0.335, 0.335

    # (a) subsets
    y = np.arange(len(SUB))
    for c, (task, name) in enumerate((("i", "instrument"), ("v", "verb"), ("ivt", "triplet"))):
        ax = fig.add_axes([0.108 + c * 0.133, top, 0.120, h1])
        m = np.array([d["subsets_cholect50"][k + "__offline"][task]["mean"] for k, _ in SUB]) * 100
        s = np.array([d["subsets_cholect50"][k + "__offline"][task]["sd"] for k, _ in SUB]) * 100
        ours = y >= 4
        for sel, col in ((~ours, fs.GRAY_D), (ours, fs.OURS2)):
            ax.errorbar(m[sel], y[sel], xerr=s[sel], fmt="o", ms=4.0, color=col, elinewidth=0.8, mec="white", mew=0.4, zorder=3)
        for yi, v in zip(y, m):
            ax.annotate(f"{v:.1f}", (v, yi), xytext=(0, 3.4), textcoords="offset points", ha="center", va="bottom", fontsize=6.5)
        lo, hi = (m - s).min(), (m + s).max()
        ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
        ax.set_ylim(len(SUB) - 0.5, -0.75)
        ax.set_yticks(y); ax.set_yticklabels([n for _, n in SUB] if c == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        ax.set_xlabel(f"{name} AP (%)", labelpad=1)
        fs.grid(ax, "x")
        print("  (a)", task, m.round(1).tolist())
        if c == 0:
            ax.set_title("(a) Backbone subsets, offline", loc="left", pad=4, x=-0.80)

    # (b) filters on Q5 stationary / transition frames
    ax = fig.add_axes([0.655, top, 0.335, h1])
    y = np.arange(len(FILT))
    st = np.array([d["temporal_filters_q5_stat"][k]["mean"] for k, _ in FILT]) * 100
    tr = np.array([d["temporal_filters_q5_trans"][k]["mean"] for k, _ in FILT]) * 100
    ax.hlines(y, tr, st, color=fs.GRAY, lw=1.0, zorder=2)
    ax.plot(st, y, "o", ms=4.6, color=fs.INK, mec="white", mew=0.4, zorder=3, label="stationary frames")
    ax.plot(tr, y, "D", ms=4.4, color=fs.BASE, mec="white", mew=0.4, zorder=3, label="tool-transition frames")
    for yi, a, b in zip(y, st, tr):
        ax.annotate(f"{a:.1f}", (a, yi), xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=6.5)
        ax.annotate(f"{b:.1f}", (b, yi), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=6.5)
    print("  (b) stat", st.round(1).tolist(), "trans", tr.round(1).tolist())
    ax.set_xlim(48, 98); ax.set_ylim(len(FILT) - 0.5, -0.6)
    ax.set_yticks(y); ax.set_yticklabels([n for _, n in FILT]); ax.tick_params(axis="y", length=0)
    ax.set_xticks([50, 60, 70, 80, 90])
    ax.set_xlabel("pooled instrument AP on Q5 (%)", labelpad=1)
    ax.set_title("(b) Temporal filters, Q5", loc="left", pad=4, x=-0.36)
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.985), ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    fs.grid(ax, "x")

    # (c) calibration on Q5
    y = np.arange(len(CAL))
    for c, task in enumerate(("instrument", "verb")):
        ax = fig.add_axes([0.108 + c * 0.200, bot, 0.185, h2])
        q = d["calibration_brier_ece"][task]
        for key, lab, mk, col in (("brier", "Brier score", "o", fs.GRAY_D), ("ece", "15-bin ECE", "D", fs.ALT)):
            v = np.array([q[k]["Q5"][key] for k, _ in CAL]) * 100
            ax.hlines(y + (-0.20 if key == "brier" else 0.20), 0, v, color=col, lw=1.0, zorder=2)
            ax.plot(v, y + (-0.20 if key == "brier" else 0.20), mk, ms=4.0, color=col, mec="white", mew=0.4, label=lab, zorder=3)
            for yi, x in zip(y, v):
                ax.annotate(f"{x:.2f}", (x, yi + (-0.20 if key == "brier" else 0.20)), xytext=(4, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=6.5)
            print("  (c)", task, key, v.round(2).tolist())
        ax.set_xlim(0, 7.6); ax.set_ylim(len(CAL) - 0.5, -0.5)
        ax.set_xticks([0, 2, 4, 6])
        ax.set_yticks(y); ax.set_yticklabels([n for _, n in CAL] if c == 0 else []); ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"{task} error ($\\times$100)", labelpad=1)
        fs.grid(ax, "x")
        if c == 0:
            ax.set_title("(c) Calibration, Q5", loc="left", pad=4, x=-0.52)
        else:
            ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.985), ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)

    # (d) gain sweep
    g = d["gain_sensitivity"]
    a = [float(k) for k in g["on_i"]]
    for c, (t, name) in enumerate((("i", "instrument"), ("v", "verb"))):
        ax = fig.add_axes([0.590 + c * 0.220, bot, 0.180, h2])
        ax.axvspan(0.20, 0.50, color="#EEF1F4", lw=0, zorder=0)
        for key, lab, mk, col in (("off_", "offline bi-EMA", "D", fs.OURS2), ("on_", "online EMA", "o", fs.OURS)):
            v = np.array([g[key + t][str(x)]["mean"] for x in a]) * 100
            ax.plot(a, v, "-" + mk, ms=3.6, lw=1.2, color=col, mec="white", mew=0.4, label=lab, zorder=3)
            print("  (d)", t, key, dict(zip(a, v.round(2).tolist())))
        ax.set_xlim(0, 1.04); ax.set_xticks([0, 0.2, 0.5, 1.0]); ax.set_xticklabels(["0", "0.2", "0.5", "1"])
        ax.set_xlabel("smoothing gain $a$", labelpad=1)
        ax.set_ylabel(f"{name} AP (%)", labelpad=1)
        fs.grid(ax)
        if c == 0:
            ax.set_title("(d) Gain sweep, M5", loc="left", pad=4, x=-0.26)
        else:
            ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.985), ncol=2, handletextpad=0.4, columnspacing=0.8, handlelength=1.6,
                      borderaxespad=0.1)
    fs.save(fig, "fig_ablation")


if __name__ == "__main__":
    main()
