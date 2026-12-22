"""CholecT50 high-motion qualitative timeline (Fig. 6), drawn at print size.

Printed width is one IEEE column (3.5 in), so the font sizes below are printed sizes.
Row 0: six keyframes (red border: Q5 motion). (a) RAFT median flow with Q5 threshold.
(b) P(instrument) and (c) P(verb) for single-frame ResNet-50, motion-discounted EMA,
and MAF (M3) online / offline.
Outputs: paper/figs/fig_qualitative.pdf and paper/figs/fig_qualitative.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    d = np.load(root / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)
    frames = d["frames"].astype(int)
    t = np.arange(len(frames))
    inst_name, verb_name = str(d["inst_name"]), str(d["verb_name"])
    flow = d["flow_med"].astype(float)
    gt_i, gt_v = d["gt_i"].astype(float), d["gt_v"].astype(float)
    series = {
        "i": [d["r50_i"], d["mdisc_i"], d["f3_on_i"], d["f3_off_i"]],
        "v": [d["r50_v"], d["mdisc_v"], d["f3_on_v"], d["f3_off_v"]],
    }
    kf_rel, kf_imgs = d["kf_rel"].astype(int), d["kf_imgs"]
    q5 = 58.301

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 5.6, "axes.titlesize": 5.8, "axes.titleweight": "bold",
        "axes.labelsize": 5.4, "xtick.labelsize": 5.0, "ytick.labelsize": 5.0, "legend.fontsize": 5.0,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(3.5, 3.15))
    outer = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[0.62, 0.62, 0.78, 0.78], hspace=0.50,
                              left=0.095, right=0.99, top=0.965, bottom=0.135)
    gs_img = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0], wspace=0.06)
    for j in range(6):
        ax = fig.add_subplot(gs_img[0, j])
        ax.imshow(kf_imgs[j])
        rel = int(kf_rel[j])
        hi = float(flow[rel]) >= q5
        for sp in ax.spines.values():
            sp.set_edgecolor("#DC2626" if hi else "#2563EB")
            sp.set_linewidth(1.0 if hi else 0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"t={rel}s\n{flow[rel]:.0f} px", fontsize=4.8, fontweight="normal",
                     color="#991B1B" if hi else "#1E3A8A", pad=1.5)

    def shade(ax):
        hi = flow >= q5
        i = 0
        while i < len(t):
            if hi[i]:
                j = i
                while j < len(t) and hi[j]:
                    j += 1
                ax.axvspan(i - 0.5, j - 0.5, color="#FEE2E2", alpha=0.8, lw=0, zorder=0)
                i = j
            else:
                i += 1
        for rel in kf_rel:
            ax.axvline(rel, color="#9CA3AF", ls=":", lw=0.4, zorder=1)

    ax1 = fig.add_subplot(outer[1])
    shade(ax1)
    ax1.fill_between(t, 0, flow, color="#3B82F6", alpha=0.2, lw=0)
    ax1.plot(t, flow, color="#1D4ED8", lw=0.8)
    ax1.axhline(q5, color="#DC2626", ls="--", lw=0.6)
    ax1.text(len(t) - 1, q5 + 6, "Q5 threshold", fontsize=4.8, color="#DC2626", ha="right", va="bottom")
    ax1.set_xlim(0, len(t) - 1)
    ax1.set_ylim(0, max(flow.max() * 1.2, 18))
    ax1.set_ylabel("Flow (px)", labelpad=1)
    ax1.set_title("(a) Camera motion (RAFT median flow)", pad=1.5, loc="left")
    ax1.set_xticklabels([])

    styles = [("Single-frame R50", "#9CA3AF", ":", 0.7), ("Motion-disc. EMA", "#D97706", "-.", 0.8),
              ("MAF online (M3)", "#059669", "-", 1.0), ("MAF offline (M3)", "#7C3AED", "--", 0.9)]
    for k, (row, key, gt, name, ttl) in enumerate([
        (outer[2], "i", gt_i, inst_name, f"(b) P({inst_name})"),
        (outer[3], "v", gt_v, verb_name, f"(c) P({verb_name})"),
    ]):
        ax = fig.add_subplot(row)
        shade(ax)
        ax.fill_between(t, 0, gt, step="mid", color="#E5E7EB", alpha=0.9, lw=0, label="Ground truth")
        for (lab, col, ls, lw), s in zip(styles, series[key]):
            ax.plot(t, np.asarray(s, float), color=col, ls=ls, lw=lw, label=lab)
        ax.set_xlim(0, len(t) - 1)
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("Prob.", labelpad=1)
        ax.set_title(ttl, pad=1.5, loc="left")
        if k == 0:
            ax.set_xticklabels([])
            handles, labels = ax.get_legend_handles_labels()
        else:
            ax.set_xlabel("Time (s); red bands: Q5 motion", labelpad=1)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, handlelength=1.6,
               columnspacing=0.8, bbox_to_anchor=(0.5, -0.005))
    out_pdf = root / "paper/figs/fig_qualitative.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
