"""CholecT50 high-motion qualitative timeline (Fig. 5), drawn 1:1 at print size.

Row 0: six keyframes (red border: Q5 motion). (a) RAFT median flow with Q5 threshold.
(b) P(instrument) and (c) P(verb) for single-frame ResNet-50, motion-discounted EMA,
and MAF (M3) online / offline.
Outputs: paper/figs/fig_qualitative.pdf and paper/figs/fig_qualitative.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs

Q5 = 58.301
RED = "#C62828"


def main():
    d = np.load(fs.ROOT / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)
    t = np.arange(len(d["frames"]))
    flow = d["flow_med"].astype(float)
    kf_rel, kf_imgs = d["kf_rel"].astype(int), d["kf_imgs"]
    hi = flow >= Q5

    fs.setup()
    fig = plt.figure(figsize=(fs.COL_W, 2.95))
    x0, w = 0.112, 0.878

    iw = (w - 5 * 0.012) / 6
    for j, rel in enumerate(kf_rel):
        ax = fig.add_axes([x0 + j * (iw + 0.012), 0.845, iw, 0.108])
        ax.imshow(kf_imgs[j], aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(RED if hi[rel] else fs.SLATE)
            sp.set_linewidth(1.4 if hi[rel] else 0.6)
        ax.set_title(f"{rel} s, {flow[rel]:.0f} px", fontsize=6.5, fontweight="normal", pad=2)

    def shade(ax):
        i = 0
        while i < len(t):
            if hi[i]:
                j = i
                while j < len(t) and hi[j]:
                    j += 1
                ax.axvspan(i - 0.5, j - 0.5, color="#FBE3E1", lw=0, zorder=0)
                i = j
            else:
                i += 1
        for rel in kf_rel:
            ax.axvline(rel, color=fs.GRAY_D, ls=":", lw=0.5, zorder=1)
        ax.set_xlim(0, len(t) - 1)
        ax.set_xticks([0, 10, 20, 30, 40])

    ax = fig.add_axes([x0, 0.640, w, 0.125])
    shade(ax)
    ax.plot(t, flow, color=fs.INK, lw=1.0)
    ax.axhline(Q5, color=RED, ls="--", lw=0.7)
    ax.set_ylim(0, flow.max() * 1.12)
    ax.set_ylabel("Flow (px)", labelpad=1)
    ax.set_title("(a) RAFT median flow; dashed: Q5 threshold (58.3 px)", loc="left", pad=2.5)
    ax.set_xticklabels([])

    lines = [("Single-frame R50", fs.GRAY_D, ":", 1.0), ("Motion-disc. EMA", fs.BASE, "-.", 1.0),
             ("MAF online (M3)", fs.OURS, "-", 1.3), ("MAF offline (M3)", fs.OURS2, "--", 1.2)]
    for y0, tag, key, name in ((0.405, "b", "i", str(d["inst_name"])), (0.175, "c", "v", str(d["verb_name"]))):
        ax = fig.add_axes([x0, y0, w, 0.165])
        shade(ax)
        ax.fill_between(t, 0, d[f"gt_{key}"].astype(float), step="mid", color="#DDE1E6", lw=0, zorder=0.5)
        for (_, col, ls, lw), k in zip(lines, ("r50", "mdisc", "f3_on", "f3_off")):
            ax.plot(t, d[f"{k}_{key}"].astype(float), color=col, ls=ls, lw=lw)
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_ylabel("Prob.", labelpad=1)
        ax.set_title(f"({tag}) P({name})", loc="left", pad=2.5)
        if tag == "b":
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)", labelpad=0.5)

    handles = [Line2D([], [], color=c, ls=ls, lw=lw + 0.2, label=lab) for lab, c, ls, lw in lines]
    handles += [Patch(facecolor="#DDE1E6", label="Ground truth"), Patch(facecolor="#FBE3E1", label="Q5 motion")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, -0.012), ncol=3, handlelength=1.8,
               columnspacing=1.2, handletextpad=0.4, labelspacing=0.3)
    fs.save(fig, "fig_qualitative")


if __name__ == "__main__":
    main()
