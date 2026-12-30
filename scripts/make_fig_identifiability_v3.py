"""Supplementary figure fig_identifiability: which estimators recover the camera warp as the still set shrinks.

Usage: python make_fig_identifiability_v3.py <p1_dir> <stageA_v2.json>   (reads p1v2_analysis{,_j1,_j2}.json)
  (a)-(c) skill (1 - corner error / identity error) against the still ratio alpha for an exactly rigid still set and
          for 1-px and 2-px residual tissue motion. Every rejected fit falls back to the identity warp.
  (d)     share of pairs whose fit passes the quality gate, exactly rigid still set.
Shaded: interquartile range of the coherent share c4 over the CholecT50 1-s pairs (RAFT).
Drawn 1:1 at text width; see figstyle.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import figstyle as fs
from figstyle import plt

D, SA = Path(sys.argv[1]), Path(sys.argv[2])
SERIES = [("blind RANSAC", "RANSAC on all tracks", fs.BASE, "s"),
          ("oracle R -> identity", "RANSAC on the true still set", fs.OURS, "^"),
          ("learned ego", "learned regression", fs.OURS2, "o")]
PANELS = [("", "(a) Still set exactly rigid"), ("_j1", "(b) Still set moves by 1 px"),
          ("_j2", "(c) Still set moves by 2 px")]


def main():
    fs.setup()
    q = json.loads(SA.read_text())["coherence"]["share_within_4px"]
    data = {t: json.loads((D / f"p1v2_analysis{t}.json").read_text())["by_alpha"] for t, _ in PANELS}
    fig, axes = plt.subplots(1, 4, figsize=(fs.TEXT_W, 2.05))
    fig.subplots_adjust(left=0.058, right=0.995, top=0.90, bottom=0.265, wspace=0.27)

    def draw(ax, r, get, keys):
        al = sorted(float(a) for a in r)
        ax.axvspan(q["p25"], q["p75"], color="#EEF1F4", lw=0, zorder=0)
        fs.grid(ax)
        for key, label, col, mk in SERIES:
            if key in keys:
                ax.plot(al, [get(r[f"{a:g}"]["est"][key]) for a in al], marker=mk, ms=4, lw=1.5, color=col,
                        mec="white", mew=0.5, label=label, zorder=3)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
        ax.set_xlabel(r"Still ratio $\alpha$")

    top = max(r["est"][k]["skill"] for d in data.values() for r in d.values() for k, *_ in SERIES)
    ymax = 0.1 * int(top * 10 + 1.999)
    for ax, (t, title) in zip(axes, PANELS):
        draw(ax, data[t], lambda e: e["skill"], [s[0] for s in SERIES])
        ax.set_ylim(-0.02, ymax)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(r"Skill ($\uparrow$)", labelpad=2)
    draw(axes[3], data[""], lambda e: 100 * e["ok_rate"], [s[0] for s in SERIES[:2]])
    axes[3].set_yticks(range(0, 101, 20))
    axes[3].set_ylim(-3, 103)
    axes[3].set_title("(d) Accepted fits, as in (a)", loc="left")
    axes[3].set_ylabel("Pairs passing the gate (%)", labelpad=1)
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, fc="#E3E8ED", lw=0))
    lab.append("CholecT50 coherent share $c_4$, interquartile range")
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.53, -0.015), ncol=4, columnspacing=1.6, handlelength=2.0)
    print("c4 IQR", round(q["p25"], 3), round(q["p75"], 3))
    return fs.save(fig, sys.argv[3] if len(sys.argv) > 3 else "fig_identifiability")


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
