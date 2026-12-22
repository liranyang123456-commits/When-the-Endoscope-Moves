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
    d = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    imgs_curr = d["imgs_curr"]
    flow_rgbs = d["flow_rgbs"]
    flow_uvs = d["flow_uvs"].astype(np.float32)
    meta = json.loads(str(d["meta_json"]))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(12.6, 7.8), dpi=300)
    outer = gridspec.GridSpec(3, 2, figure=fig, wspace=0.12, hspace=0.26)

    C_R50 = "#ef4444"
    C_MD = "#f59e0b"
    C_ON = "#2563eb"
    C_OFF = "#059669"

    for idx, m in enumerate(meta):
        r, c = divmod(idx, 2)
        cell = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[r, c],
            height_ratios=[0.13, 1.0], hspace=0.06,
        )
        ax_hdr = fig.add_subplot(cell[0, 0])
        ax_hdr.axis("off")
        trip_disp = m["triplet"].replace(",", ", ")
        ax_hdr.text(
            0.0, 0.35,
            f"({chr(97+idx)}) {m['video']} (frame {m['frame']})  |  Active Triplet: <{trip_disp}>",
            ha="left", va="center", fontsize=7.7, fontweight="bold", color="#0f172a",
        )

        sub = gridspec.GridSpecFromSubplotSpec(
            1, 4, subplot_spec=cell[1, 0],
            width_ratios=[0.98, 0.98, 0.56, 1.04], wspace=0.05,
        )

        # 1. RGB Frame
        ax_img = fig.add_subplot(sub[0, 0])
        ax_img.imshow(imgs_curr[idx])
        ax_img.set_xticks([]); ax_img.set_yticks([])
        is_q5 = m["flow_med"] >= 58.301
        bcol = "#dc2626" if is_q5 else "#d97706"
        for sp in ax_img.spines.values():
            sp.set_edgecolor(bcol); sp.set_linewidth(1.4)
        ax_img.text(
            0.03, 0.05, f"GT: {m['inst']} + {m['verb']}",
            transform=ax_img.transAxes, ha="left", va="bottom",
            fontsize=6.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="none", alpha=0.84),
        )

        # 2. Dense RAFT Optical Flow + Quiver
        ax_fl = fig.add_subplot(sub[0, 1])
        ax_fl.imshow(flow_rgbs[idx])
        uv = flow_uvs[idx]  # (12, 20, 2)
        ih, iw = flow_rgbs[idx].shape[:2]
        gy = np.linspace(10, ih - 10, uv.shape[0])
        gx = np.linspace(12, iw - 12, uv.shape[1])
        GX, GY = np.meshgrid(gx, gy)
        # Mask quiver outside endoscopic circle
        bright = flow_rgbs[idx].mean(axis=2) > 25
        valid_q = np.array([[bright[int(y), int(x)] for x in gx] for y in gy])
        U = np.where(valid_q, uv[..., 0], 0.0)
        V = np.where(valid_q, uv[..., 1], 0.0)
        max_vec = max(float(np.hypot(U, V).max()), 1.0)
        ax_fl.quiver(GX[::2, ::2], GY[::2, ::2], U[::2, ::2] / max_vec * 22.0, V[::2, ::2] / max_vec * 22.0,
                     angles="xy", scale_units="xy", scale=1.0, color="#0f172a", width=0.010, headwidth=3.4)
        ax_fl.set_xticks([]); ax_fl.set_yticks([])
        for sp in ax_fl.spines.values():
            sp.set_edgecolor("#94a3b8"); sp.set_linewidth(0.9)
        qtag = "Q5 Fast" if is_q5 else "Q4 Motion"
        ax_fl.text(
            0.5, 0.05, f"Flow: {m['flow_med']:.1f} px/s ({qtag})",
            transform=ax_fl.transAxes, ha="center", va="bottom",
            fontsize=6.2, fontweight="bold", color="#991b1b" if is_q5 else "#92400e",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=bcol, lw=0.7, alpha=0.92),
        )

        # Spacer column for y-tick labels + 3. Recognition Confidence Bar Chart
        ax_sp = fig.add_subplot(sub[0, 2])
        ax_sp.axis("off")
        ax_b = fig.add_subplot(sub[0, 3])
        cats = [f"Tool\n({m['inst']})", f"Action\n({m['verb']})", "Triplet\n(IVT)"]
        y = np.arange(3)
        h = 0.19
        v_r50 = m["r50"]
        v_md = m["mdisc"]
        v_on = m["f3_on"]
        v_off = m["f3_off"]

        ax_b.barh(y + 1.5 * h, v_r50, height=h, color=C_R50, alpha=0.86)
        ax_b.barh(y + 0.5 * h, v_md, height=h, color=C_MD, alpha=0.88)
        ax_b.barh(y - 0.5 * h, v_on, height=h, color=C_ON, alpha=0.90)
        bars_off = ax_b.barh(y - 1.5 * h, v_off, height=h, color=C_OFF, alpha=0.94)

        for yi in range(3):
            ax_b.text(min(v_off[yi] + 0.03, 0.98), yi - 1.5 * h, f"{v_off[yi]:.2f}",
                      va="center", ha="left", fontsize=5.9, fontweight="bold", color="#065f46")
            ax_b.text(min(v_r50[yi] + 0.03, 0.98), yi + 1.5 * h, f"{v_r50[yi]:.2f}",
                      va="center", ha="left", fontsize=5.7, color="#991b1b")

        ax_b.axvline(0.5, color="#94a3b8", ls="--", lw=0.7)
        ax_b.set_yticks(y)
        ax_b.set_yticklabels(cats, fontsize=6.4)
        ax_b.invert_yaxis()
        ax_b.set_xlim(0, 1.24)
        ax_b.set_xticks([0.0, 0.5, 1.0])
        ax_b.set_xticklabels(["0", "0.5", "1.0"], fontsize=6.2)
        if r == 2:
            ax_b.set_xlabel("Predicted Probability", fontsize=6.6)
        ax_b.grid(True, axis="x", ls=":", alpha=0.45)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)

    leg = [
        Patch(facecolor=C_R50, label="Single-Frame ResNet-50 (drops out under fast camera motion)"),
        Patch(facecolor=C_MD, label="Motion-Discounted EMA (m0=30 px; transition lag)"),
        Patch(facecolor=C_ON, label="Ours: Online 3-Family MAF-Full (M5) Causal EMA"),
        Patch(facecolor=C_OFF, label="Ours: Offline 3-Family MAF-Full (M5) Zero-Phase bi-EMA"),
    ]
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, -0.025),
               ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.5)

    out_pdf = ROOT / "paper/figs/fig_action_gallery.pdf"
    out_png = ROOT / "paper/figs/fig_action_gallery.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=230)
    plt.close(fig)
    print("Saved", out_pdf, "and", out_png)


if __name__ == "__main__":
    main()
