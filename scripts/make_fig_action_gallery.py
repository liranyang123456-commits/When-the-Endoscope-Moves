"""Generate multi-case visual gallery of surgical instrument & action recognition
under fast camera ego-motion on CholecT50 (6 instruments x 6 surgical actions).

For each of 6 clinical cases from Fold-1 unseen test videos:
  - Left: Real laparoscopic RGB frame I_t annotated with ground-truth <I, V, T> triplet
  - Middle: Dense RAFT optical-flow field F(x) (HSV color wheel + motion vectors)
  - Right: Predicted confidence bars for Instrument (I), Surgical Action Verb (V),
           and Action Triplet (IVT) comparing Single-Frame ResNet-50, Motion-Discounted
           EMA (m0=30 px), Online 3-Backbone EMA, and Offline 3-Backbone bi-EMA.

Outputs: paper/figs/fig_action_gallery.pdf and .png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Draw at print width (full IEEE text width, 7.16 in); font sizes are printed sizes."""
    d = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    imgs_curr = d["imgs_curr"]
    flow_rgbs = d["flow_rgbs"]
    flow_uvs = d["flow_uvs"].astype(np.float32)
    meta = json.loads(str(d["meta_json"]))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.0, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.16, 2.42))
    outer = gridspec.GridSpec(2, 3, figure=fig, wspace=0.22, hspace=0.30,
                              left=0.075, right=0.995, top=0.945, bottom=0.135)
    C_R50, C_MD, C_ON, C_OFF = "#ef4444", "#f59e0b", "#2563eb", "#059669"

    for idx, m in enumerate(meta):
        r, c = divmod(idx, 3)
        cell = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[r, c], height_ratios=[0.9, 0.62], hspace=0.12)
        top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=cell[0, 0], wspace=0.04)
        is_q5 = m["flow_med"] >= 58.301
        bcol = "#dc2626" if is_q5 else "#d97706"

        ax_img = fig.add_subplot(top[0, 0])
        ax_img.imshow(imgs_curr[idx])
        ax_img.set_xticks([]); ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_edgecolor(bcol); sp.set_linewidth(0.9)
        trip_disp = m["triplet"].replace(",", ", ")
        ax_img.set_title(f"({chr(97 + idx)}) {m['video']} f{m['frame']}: <{trip_disp}>",
                         fontsize=5.6, fontweight="bold", loc="left", pad=1.5, color="#0f172a")

        ax_fl = fig.add_subplot(top[0, 1])
        ax_fl.imshow(flow_rgbs[idx])
        uv = flow_uvs[idx]
        ih, iw = flow_rgbs[idx].shape[:2]
        gy = np.linspace(10, ih - 10, uv.shape[0]); gx = np.linspace(12, iw - 12, uv.shape[1])
        GX, GY = np.meshgrid(gx, gy)
        bright = flow_rgbs[idx].mean(axis=2) > 25
        valid = np.array([[bright[int(yy), int(xx)] for xx in gx] for yy in gy])
        U = np.where(valid, uv[..., 0], 0.0); V = np.where(valid, uv[..., 1], 0.0)
        mx = max(float(np.hypot(U, V).max()), 1.0)
        ax_fl.quiver(GX[::2, ::2], GY[::2, ::2], U[::2, ::2] / mx * 22.0, V[::2, ::2] / mx * 22.0,
                     angles="xy", scale_units="xy", scale=1.0, color="#0f172a", width=0.012, headwidth=3.4)
        ax_fl.set_xticks([]); ax_fl.set_yticks([])
        for sp in ax_fl.spines.values():
            sp.set_edgecolor("#94a3b8"); sp.set_linewidth(0.5)
        ax_fl.text(0.5, 0.04, f"{m['flow_med']:.0f} px ({'Q5' if is_q5 else 'Q4'})", transform=ax_fl.transAxes,
                   ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#991b1b" if is_q5 else "#92400e",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=bcol, lw=0.4, alpha=0.92))

        ax_b = fig.add_subplot(cell[1, 0])
        cats = [m["inst"], m["verb"], "triplet"]
        y = np.arange(3); h = 0.2
        for off, vals, col in [(1.5, m["r50"], C_R50), (0.5, m["mdisc"], C_MD), (-0.5, m["f3_on"], C_ON), (-1.5, m["f3_off"], C_OFF)]:
            ax_b.barh(y + off * h, vals, height=h, color=col)
        for yi in range(3):
            ax_b.text(min(m["f3_off"][yi] + 0.02, 1.0), yi - 1.5 * h, f"{m['f3_off'][yi]:.2f}", va="center", ha="left",
                      fontsize=4.8, fontweight="bold", color="#065f46")
            ax_b.text(min(m["r50"][yi] + 0.02, 1.0), yi + 1.5 * h, f"{m['r50'][yi]:.2f}", va="center", ha="left",
                      fontsize=4.8, color="#991b1b")
        ax_b.axvline(0.5, color="#94a3b8", ls="--", lw=0.4)
        ax_b.set_yticks(y)
        ax_b.set_yticklabels(cats, fontsize=5.2)
        ax_b.invert_yaxis()
        ax_b.set_xlim(0, 1.18)
        ax_b.set_xticks([0, 0.5, 1.0])
        ax_b.set_xticklabels(["0", "0.5", "1"], fontsize=5.0)
        ax_b.tick_params(axis="y", length=0, pad=1)
        ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)
        ax_b.grid(True, axis="x", ls=":", lw=0.4, alpha=0.5)

    leg = [Patch(facecolor=C_R50, label="Single-frame ResNet-50"),
           Patch(facecolor=C_MD, label="Motion-discounted EMA ($m_0$=30 px)"),
           Patch(facecolor=C_ON, label="MAF-Full (M5) online"),
           Patch(facecolor=C_OFF, label="MAF-Full (M5) offline")]
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=5.8,
               handlelength=1.2, columnspacing=1.2)
    out_pdf = ROOT / "paper/figs/fig_action_gallery.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("Saved", out_pdf)


if __name__ == "__main__":
    main()
