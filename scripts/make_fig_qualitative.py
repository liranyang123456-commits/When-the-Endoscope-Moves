"""Generate real CholecT50 high-motion qualitative clinical case study figure.
Shows 6 RGB keyframes with RAFT flow magnitudes, the 45-s ego-motion trajectory
with Q5 threshold, and probability timelines for both surgical instrument and
surgical action verb across single-frame ResNet-50, motion-discounted EMA,
online 3-backbone fusion, and offline 3-backbone fusion.
Outputs: paper/figs/fig_qualitative.pdf and paper/figs/fig_qualitative.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    d = np.load(root / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)

    vid = str(d["video"])
    frames = d["frames"].astype(int)
    t = np.arange(len(frames))
    inst_name = str(d["inst_name"])
    verb_name = str(d["verb_name"])
    flow = d["flow_med"].astype(float)
    gt_i, gt_v = d["gt_i"].astype(float), d["gt_v"].astype(float)
    r50_i, r50_v = d["r50_i"].astype(float), d["r50_v"].astype(float)
    md_i, md_v = d["mdisc_i"].astype(float), d["mdisc_v"].astype(float)
    f3on_i, f3on_v = d["f3_on_i"].astype(float), d["f3_on_v"].astype(float)
    f3off_i, f3off_v = d["f3_off_i"].astype(float), d["f3_off_v"].astype(float)
    kf_rel = d["kf_rel"].astype(int)
    kf_imgs = d["kf_imgs"]

    q5_thr = 58.301

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(11.4, 7.2), dpi=300)
    outer = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[1.35, 0.95, 1.05, 1.05], hspace=0.34)

    # ---- Row 0: 6 RGB Keyframes ----
    gs_img = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0], wspace=0.07)
    for j in range(6):
        ax = fig.add_subplot(gs_img[0, j])
        ax.imshow(kf_imgs[j])
        rel = int(kf_rel[j])
        fnum = int(frames[rel])
        fl = float(flow[rel])
        is_q5 = fl >= q5_thr
        border_col = "#DC2626" if is_q5 else "#2563EB"
        for sp in ax.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.8 if is_q5 else 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        tag = " [Q5]" if is_q5 else ""
        ax.set_title(f"t={rel}s (f{fnum})\nflow={fl:.1f} px{tag}", fontsize=7.4,
                     color="#991B1B" if is_q5 else "#1E3A8A", pad=3)

    # Helper to shade Q5 bursts and mark keyframe lines
    def mark_q5_and_kf(ax):
        hi = flow >= q5_thr
        in_seg = False
        s0 = 0
        for i in range(len(t)):
            if hi[i] and not in_seg:
                s0 = i; in_seg = True
            elif not hi[i] and in_seg:
                ax.axvspan(s0 - 0.5, i - 0.5, color="#FEE2E2", alpha=0.65, zorder=0)
                in_seg = False
        if in_seg:
            ax.axvspan(s0 - 0.5, len(t) - 0.5, color="#FEE2E2", alpha=0.65, zorder=0)
        for rel in kf_rel:
            ax.axvline(rel, color="#9CA3AF", ls=":", lw=0.75, zorder=1)

    # ---- Row 1: RAFT Ego-Motion Magnitude ----
    ax1 = fig.add_subplot(outer[1])
    mark_q5_and_kf(ax1)
    ax1.fill_between(t, 0, flow, color="#3B82F6", alpha=0.18, zorder=2)
    ax1.plot(t, flow, color="#1D4ED8", lw=1.8, label="RAFT median optical flow (px/s)", zorder=3)
    ax1.axhline(q5_thr, color="#DC2626", ls="--", lw=1.1, label=f"Q5 high-motion threshold ({q5_thr:.2f} px/s)", zorder=4)
    ax1.set_xlim(0, len(t) - 1)
    ax1.set_ylim(0, max(flow.max() * 1.32, 18))
    ax1.set_ylabel("Flow (px/s)")
    ax1.set_title(f"(a) CholecT50 Clinical Clip ({vid}, frames {frames[0]}–{frames[-1]}): Camera Ego-Motion Profile")
    ax1.grid(True, axis="y", ls=":", alpha=0.4)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, ncol=2)
    ax1.set_xticklabels([])

    # ---- Row 2: Instrument Recognition Timeline ----
    ax2 = fig.add_subplot(outer[2])
    mark_q5_and_kf(ax2)
    ax2.fill_between(t, 0, gt_i, step="mid", color="#E5E7EB", alpha=0.85, label="GT presence (active)", zorder=1)
    ax2.step(t, gt_i, where="mid", color="#111827", lw=1.2, ls="-", zorder=2)
    ax2.plot(t, r50_i, color="#9CA3AF", lw=1.25, ls=":", marker="o", ms=2.4, label="Single-frame ResNet-50", zorder=3)
    ax2.plot(t, md_i, color="#D97706", lw=1.55, ls="-.", label="Motion-discounted EMA (R50)", zorder=4)
    ax2.plot(t, f3on_i, color="#059669", lw=1.9, label="Online 3-backbone EMA", zorder=5)
    ax2.plot(t, f3off_i, color="#7C3AED", lw=1.8, ls="--", label="Offline 3-backbone bi-EMA", zorder=6)
    ax2.set_xlim(0, len(t) - 1)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_ylabel(f"P({inst_name})")
    ax2.set_title(f"(b) Instrument Recognition Probability Timeline ({inst_name}): Motion Bursts & Tool Transitions")
    ax2.grid(True, axis="y", ls=":", alpha=0.4)
    ax2.set_xticklabels([])

    # ---- Row 3: Action Verb Recognition Timeline ----
    ax3 = fig.add_subplot(outer[3])
    mark_q5_and_kf(ax3)
    ax3.fill_between(t, 0, gt_v, step="mid", color="#E5E7EB", alpha=0.85, label=f"GT presence ({verb_name})", zorder=1)
    ax3.step(t, gt_v, where="mid", color="#111827", lw=1.2, ls="-", zorder=2)
    ax3.plot(t, r50_v, color="#9CA3AF", lw=1.25, ls=":", marker="o", ms=2.4, label="Single-frame ResNet-50", zorder=3)
    ax3.plot(t, md_v, color="#D97706", lw=1.55, ls="-.", label="Motion-discounted EMA (R50)", zorder=4)
    ax3.plot(t, f3on_v, color="#059669", lw=1.9, label="Online 3-backbone EMA", zorder=5)
    ax3.plot(t, f3off_v, color="#7C3AED", lw=1.8, ls="--", label="Offline 3-backbone bi-EMA", zorder=6)
    ax3.set_xlim(0, len(t) - 1)
    ax3.set_ylim(-0.05, 1.08)
    ax3.set_xlabel("Clip time $t$ (s at 1 Hz; shaded red bands indicate Q5 high ego-motion bursts)")
    ax3.set_ylabel(f"P({verb_name})")
    ax3.set_title(f"(c) Surgical Action Verb Probability Timeline ({verb_name}): Single-Frame Dropout vs. 3-Backbone Recovery")
    ax3.grid(True, axis="y", ls=":", alpha=0.4)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.025),
               ncol=5, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)

    out_pdf = root / "paper/figs/fig_qualitative.pdf"
    out_png = root / "paper/figs/fig_qualitative.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
