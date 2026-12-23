"""Six high-motion CholecT50 actions (Supplementary Fig. S12), drawn 1:1 at 7.16 in.

Each panel: the frame, its 1-s RAFT flow, and the scores of the labelled instrument, verb and
triplet for single-frame ResNet-50, motion-discounted EMA and MAF-Full (M5) online / offline.
Frames were picked by `extract_action_gallery.py` for a large MAF gain, so they are examples,
not an average. Outputs: paper/figs/fig_action_gallery.pdf / .png
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import figstyle as fs
from fig_3d_primitives import crop_surgical_frame, render_flow_field

METHODS = (("r50", "ResNet-50, single frame", fs.GRAY_D), ("mdisc", "Motion-discounted EMA", fs.ALT),
           ("f3_on", "MAF-Full online (M5)", fs.OURS), ("f3_off", "MAF-Full offline (M5)", fs.OURS2))


def main():
    d = np.load(fs.ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    meta = json.loads(str(d["meta_json"]))
    fs.setup()
    H = 4.55
    fig = plt.figure(figsize=(fs.TEXT_W, H))
    pw, x0 = 2.28, 0.05
    for i, m in enumerate(meta):
        r, c = divmod(i, 3)
        x, top = x0 + c * (pw + 0.11), H - 0.05 - r * 2.13
        ax_t = lambda a, b, w, h: fig.add_axes([a / fs.TEXT_W, b / H, w / fs.TEXT_W, h / H])  # noqa: E731
        fig.text(x / fs.TEXT_W, (top - 0.08) / H, f"({chr(97 + i)}) {m['triplet'].replace(',', ', ').replace('_', ' ')}",
                 fontsize=7.3, fontweight="bold", va="center")
        ih = 0.78
        for k, img in enumerate((crop_surgical_frame(d["imgs_curr"][i], 0.12, 0.05),
                                 render_flow_field(d["flow_rgbs"][i], d["flow_uvs"][i], 0.12, 0.05))):
            ax = ax_t(x + k * (pw / 2 + 0.01), top - 0.20 - ih, pw / 2 - 0.02, ih)
            ax.imshow(img, aspect="auto", interpolation="lanczos")
            ax.axis("off")
        fig.text((x + 0.01) / fs.TEXT_W, (top - 0.20 - ih - 0.075) / H, f"{m['video']}, f{m['frame']}", fontsize=6.5,
                 va="center", color=fs.SLATE)
        q = "Q5" if m["flow_med"] >= 58.301 else "Q4"
        fig.text((x + pw / 2 + 0.01) / fs.TEXT_W, (top - 0.20 - ih - 0.075) / H, f"flow {m['flow_med']:.0f} px/s ({q})",
                 fontsize=6.5, va="center", color=fs.SLATE)

        ax = ax_t(x + 0.44, top - 1.98, pw - 0.44 - 0.02, 0.83)
        h = 0.19
        for k, (key, _, col) in enumerate(METHODS):
            y = np.arange(3) + (k - 1.5) * (h + 0.02)
            ax.barh(y, m[key], height=h, color=col)
            if key in ("r50", "f3_off"):
                for yi, v, on in zip(y, m[key], m["f3_on"]):
                    ax.text((max(v, on) if key == "f3_off" else v) + 0.02, yi, f"{v:.2f}", fontsize=6.5, va="center")
        ax.set_yticks(range(3), [m["inst"], m["verb"], "triplet"]); ax.set_ylim(2.5, -0.5)
        ax.set_xlim(0, 1.13); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.tick_params(axis="y", length=0)
        fs.grid(ax, "x")
    fig.legend(handles=[Patch(fc=c, label=n) for _, n, c in METHODS], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.1, columnspacing=1.6, fontsize=7)
    fs.save(fig, "fig_action_gallery")


if __name__ == "__main__":
    main()
