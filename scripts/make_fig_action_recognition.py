"""Action verbs under camera motion and error decorrelation (Fig. S5), drawn 1:1 at print size.

(a) Per-verb pooled AP: ConvNeXt-T in calm (Q1) and fast (Q5) frames, ResNet-50 in Q5, and M5 with bi-EMA in Q5.
(b) Macro verb AP across motion quintiles; (c) macro triplet AP, on its own axis.
(d) Residual correlation of backbone pairs, and share of any-error frames that a majority vote would correct.
Data: results/fusion_and_hazard/action_triplet_full.json.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs


def main():
    d = json.loads((fs.ROOT / "results/fusion_and_hazard/action_triplet_full.json").read_text())
    pv, comp = d["per_verb_q1_q5"], d["architecture_complementarity"]
    fs.setup()
    fig = plt.figure(figsize=(fs.TEXT_W, 3.75))

    # (a) per-verb AP
    ax = fig.add_axes([0.055, 0.665, 0.940, 0.270])
    verbs = sorted(pv, key=lambda v: -pv[v]["n_pos_all"])
    x = np.arange(len(verbs))
    get = lambda m, q: np.array([pv[v][m][q] for v in verbs]) * 100
    q1, q5, r50, m5 = get("cnx_s0", "ap_q1"), get("cnx_s0", "ap_q5"), get("r50_s0", "ap_q5"), get("f3_off", "ap_q5")
    ax.vlines(x - 0.12, q5, q1, color=fs.BASE, lw=1.0, zorder=2)
    kw = dict(ls="none", mec="white", mew=0.4, zorder=3)
    ax.plot(x - 0.12, q1, "o", ms=5.0, color=fs.INK, label="CNX-T single frame, Q1 (calm)", **kw)
    ax.plot(x - 0.12, q5, "o", ms=5.0, color=fs.BASE, label="CNX-T single frame, Q5 (fast)", **kw)
    ax.plot(x + 0.12, r50, "^", ms=5.0, color=fs.GRAY_D, label="R50 single frame, Q5", **kw)
    ax.plot(x + 0.12, m5, "D", ms=4.6, color=fs.OURS2, label="M5 + bi-EMA, Q5", **kw)
    for xi, v in zip(x, m5):
        ax.annotate(f"{v:.0f}", (xi + 0.12, v), xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=6.5)
    for v, a, b, c, e in zip(verbs, q1, q5, r50, m5):
        print(f"  {v:10s} CNX Q1 {a:.1f}  CNX Q5 {b:.1f}  R50 Q5 {c:.1f}  M5off Q5 {e:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v.replace('null_verb', 'null')}\n{pv[v]['n_pos_all']:,}" for v in verbs])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(verbs) - 0.45); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("pooled AP (%)", labelpad=1)
    ax.set_title("(a) Verbs (positives below)", loc="left", pad=4)
    ax.legend(loc="lower right", bbox_to_anchor=(1.003, 0.985), ncol=4, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.1)
    fs.grid(ax)

    # (b), (c) quintiles
    q = np.arange(5)
    curves = [("fused3_offline_{}", "M5 offline", "-D", fs.OURS2), ("fused3_online_{}", "M5 online", "-o", fs.OURS),
              ("convnext_single", "CNX-T", "--o", fs.BASE), ("swin_single", "Swin-T", "--s", fs.ALT),
              ("r50_single", "R50", "--^", fs.GRAY_D)]
    for c, (key, name) in enumerate((("verb_ap_by_quintile", "verb"), ("triplet_ap_by_quintile", "triplet"))):
        ax = fig.add_axes([0.055 + c * 0.225, 0.150, 0.175, 0.360])
        for k, lab, fmt, col in curves:
            v = np.array(d[key][k.format("hcal")]) * 100
            ax.plot(q, v, fmt, color=col, lw=1.1, ms=3.2, mec="white", mew=0.3, label=lab)
            print(f"  {name} {lab:10s} {v.round(1).tolist()}")
        ax.set_xticks(q); ax.set_xticklabels([f"Q{i + 1}" for i in q])
        ax.set_xlabel("motion quintile", labelpad=0.5)
        ax.set_ylabel(f"macro {name} AP (%)", labelpad=1)
        ax.set_title(f"({'bc'[c]}) {name.capitalize()} AP vs. motion", loc="left", pad=4)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
        fs.grid(ax)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.255, -0.008), ncol=5, handlelength=1.9, columnspacing=1.0, handletextpad=0.4)

    # (d) residual correlation and correctable errors
    ax = fig.add_axes([0.655, 0.150, 0.340, 0.360])
    rows = [("resid_corr_r50_cnx", "corr. R50, CNX-T"), ("resid_corr_r50_swn", "corr. R50, Swin-T"),
            ("resid_corr_cnx_swn", "corr. CNX-T, Swin-T"), ("unique_error_correctable_by_majority", "majority-fixable errors")]
    y = np.arange(len(rows))
    for k, (reg, lab, mk, col, dy) in enumerate((("all", "all frames", "s", fs.GRAY_D, -0.30), ("Q1", "Q1", "o", fs.INK, 0.0),
                                                 ("Q5", "Q5", "D", fs.BASE, 0.30))):
        v = np.array([comp[reg][r] for r, _ in rows])
        ax.hlines(y + dy, 0, v, color=col, lw=0.9, zorder=2)
        ax.plot(v, y + dy, mk, ms=3.8, color=col, mec="white", mew=0.3, label=lab, zorder=3)
        for yi, z in zip(y, v):
            ax.annotate(f"{z:.2f}", (z, yi + dy), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=6.5)
        print("  (d)", reg, v.round(3).tolist())
    ax.set_xlim(0, 1.0); ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks(y); ax.set_yticklabels([r for _, r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("residual correlation, or share of any-error frames", labelpad=0.5)
    ax.set_title("(d) Backbone errors", loc="left", pad=4, x=-0.42)
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 0.985), ncol=3, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    fs.grid(ax, "x")
    fs.save(fig, "fig_action_recognition")


if __name__ == "__main__":
    main()
