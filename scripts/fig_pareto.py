"""Accuracy-throughput trade-off of the MAF variants.

No new experiments: parameter counts and FPS come from the latency benchmark
(one A100, batch 1, bf16, encoders in sequence, 448^2), AP_I / AP_IVT from the
official 5-fold CholecT50 evaluation (results/), and the best prior online
value is DiffTriplet-SDSwin (95.3 / 40.3).
Output: figs/fig_pareto.pdf (+ .png); set FIG_OUT to change the directory.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parents[1] / "figs"))

# name, params (M), FPS, I_on, I_off, IVT_on, IVT_off
VARIANTS = [
    ("MAF-Lite", 55.5, 54.3, 95.3, 95.9, 39.0, 40.4),
    ("MAF-Full", 126.9, 26.4, 95.2, 95.9, 38.3, 39.6),
    ("MAF-B", 174.6, 30.7, 96.1, 96.4, 42.0, 42.8),
    ("MAF-XL", 301.5, 14.2, 96.2, 96.6, 41.1, 41.9),
]
PRIOR = {"I": 95.3, "IVT": 40.3}  # DiffTriplet-SDSwin, online
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"
VIDEO_RATE = 25.0

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
panels = [("I", 3, 4, "Instrument AP (%)", (94.9, 96.9)),
          ("IVT", 5, 6, "Triplet AP (%)", (37.4, 43.4))]
offsets = {"MAF-Lite": (-4, 5), "MAF-Full": (4, -11), "MAF-B": (5, 4), "MAF-XL": (5, -3)}

for ax, (key, i_on, i_off, ylab, ylim) in zip(axes, panels):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axvline(VIDEO_RATE, color=INK2, linestyle="--", linewidth=0.8)
    ax.text(VIDEO_RATE - 0.6, ylim[1], "25 fps\nvideo rate", color=INK2,
            fontsize=6.5, ha="right", va="top")
    ax.axhline(PRIOR[key], color=INK2, linestyle=":", linewidth=0.9)
    ax.text(10.5, PRIOR[key], "best prior (online)", color=INK2, fontsize=6.5,
            ha="left", va="bottom")
    for name, params, fps, *ap in VARIANTS:
        row = (name, params, fps, *ap)
        on, off = row[i_on], row[i_off]
        ax.plot([fps, fps], [on, off], color="#c8c8c8", linewidth=1.0, zorder=1)
        ax.scatter(fps, on, s=30, color=BLUE, edgecolor="white", linewidth=1.5,
                   zorder=3, marker="o")
        ax.scatter(fps, off, s=30, facecolor="white", edgecolor=ORANGE,
                   linewidth=1.6, zorder=3, marker="s")
        dx, dy = offsets[name]
        ax.annotate(f"{name}\n{params:.0f}M", (fps, on), textcoords="offset points",
                    xytext=(dx, dy), fontsize=6.5, color=INK,
                    ha="left" if dx > 0 else "right", va="center")
    ax.set_xlim(10, 60)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Encoder throughput (frames/s, one A100)")
    ax.set_ylabel(ylab)

h_on = axes[0].scatter([], [], s=30, color=BLUE, marker="o", label="Online (causal EMA)")
h_off = axes[0].scatter([], [], s=30, facecolor="white", edgecolor=ORANGE,
                        linewidth=1.6, marker="s", label="Offline (bi-EMA)")
fig.legend(handles=[h_on, h_off], loc="outside upper center", ncol=2, frameon=False,
           fontsize=7)
axes[0].set_title("(a) Instrument presence", fontsize=8, color=INK, loc="left")
axes[1].set_title("(b) Action triplets", fontsize=8, color=INK, loc="left")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_pareto.pdf")
fig.savefig(OUT / "fig_pareto.png", dpi=200)
print("wrote", OUT / "fig_pareto.pdf")
