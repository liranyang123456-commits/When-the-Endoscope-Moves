"""Supplementary figure fig_policy: the camera-policy shortcut on Simulator v3 (RAFT flow).

Usage: python make_fig_policy_v3.py <p2v2_results.json>
  (a) policy shift: verb accuracy by test policy for a probe trained while the camera follows the tools, on raw tool
      flow and after removing the true camera warp; dashed, the same two inputs with an independent training policy.
  (b) dose-response: accuracy of the independent-policy probe against the corner error of the removed warp, one line
      per test policy, marker = warp source.
Error bars: SD over the probe seeds. Dotted line: chance (6 verbs). Drawn 1:1 at text width; see figstyle.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import figstyle as fs
from figstyle import plt

R = json.loads(Path(sys.argv[1]).read_text())
ACC, POOLS = R["acc"], R["pools"]
CHANCE = 100 / 6
COMP = [("raw", "none (raw flow)", fs.GRAY_D, "s", "ego_err_identity_px"),
        ("comp_pred", "learned regression", fs.OURS2, "^", "ego_err_pred_px"),
        ("comp_ransac", "RANSAC on all tracks", fs.BASE, "D", "ego_err_ransac_px"),
        ("comp_oracle", "true warp", fs.OURS, "o", None)]
TESTS = [("follows/test", "follows"), ("independent/test", "independent"), ("anti/test", "anti")]


def get(tr, v, t):
    a = ACC[f"{tr}|{v}"][t]
    return 100 * a["mean"], 100 * a["sd"]


def main():
    fs.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXT_W, 2.25), gridspec_kw={"width_ratios": [1, 1.05]})
    fig.subplots_adjust(left=0.058, right=0.992, top=0.91, bottom=0.155, wspace=0.17)
    vals = [100 * s["mean"] for d in ACC.values() for s in d.values()]
    lo, hi = 14, 5 * (int(max(vals) // 5) + 1) + 3

    for v, label, col in (("raw", "raw flow", fs.GRAY_D), ("comp_oracle", "true warp removed", fs.OURS)):
        for tr, ls, dx in (("follows", "-", -0.03), ("independent", (0, (3.5, 2)), 0.03)):
            y, e = zip(*(get(tr, v, t) for t, _ in TESTS))
            a.errorbar([i + dx for i in range(3)], y, yerr=e, ls=ls, lw=1.5, color=col, marker="o", ms=4, mec="white",
                       mew=0.5, elinewidth=0.7, capsize=0, zorder=3, label=f"{label}, trained on {tr}")
    a.set_xticks(range(3), [n for _, n in TESTS])
    a.set_xlim(-0.25, 2.25)
    a.set_xlabel("Camera policy at test time")
    a.set_ylabel("Verb accuracy (%)", labelpad=2)
    a.set_title("(a) Policy shift", loc="left")
    L = plt.Line2D
    a.legend(handles=[L([], [], color=fs.GRAY_D, lw=1.5, marker="o", mec="white", ms=4, label="raw flow"),
                      L([], [], color=fs.OURS, lw=1.5, marker="o", mec="white", ms=4, label="true warp removed"),
                      L([], [], color=fs.SLATE, lw=1.2, label="trained on follows"),
                      L([], [], color=fs.SLATE, lw=1.2, ls=(0, (3.5, 2)), label="trained on independent")],
             loc="upper left", ncol=2, columnspacing=1.2, handlelength=2.4, labelspacing=0.3, borderpad=0.1)

    for t, name in TESTS:
        xs = [POOLS[t][e] if e else 0.0 for *_, e in COMP]
        ys = [get("independent", v, t)[0] for v, *_ in COMP]
        o = sorted(range(4), key=lambda i: xs[i])
        b.plot([xs[i] for i in o], [ys[i] for i in o], "-", lw=0.9, color="#C5CBD2", zorder=1)
        for (v, _l, col, mk, _e), x, y in zip(COMP, xs, ys):
            b.errorbar(x, y, yerr=get("independent", v, t)[1], fmt=mk, ms=4.6, color=col, mec="white", mew=0.5,
                       elinewidth=0.7, zorder=3)
        b.annotate(name, (xs[0], ys[0]), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                   fontsize=fs.MIN_PT, color=fs.SLATE)
    xmax = max(POOLS[t]["ego_err_identity_px"] for t, _ in TESTS)
    b.set_xlim(-1.5, xmax * 1.17)
    b.set_xticks(range(0, int(xmax * 1.17) + 1, 10))
    b.set_xlabel("Corner error of the removed camera warp (px)")
    b.set_title("(b) Trained on the independent policy", loc="left")
    b.legend(handles=[plt.Line2D([], [], marker=mk, ls="", color=c, mec="white", ms=4.8, label=lab)
                      for _v, lab, c, mk, _e in COMP], loc="upper right", ncol=2, columnspacing=1.2,
             handletextpad=0.2, labelspacing=0.3, borderpad=0.1)
    for ax in (a, b):
        fs.grid(ax)
        ax.axhline(CHANCE, ls=(0, (1, 2)), lw=0.9, color=fs.SLATE)
        ax.set_yticks(range(15, hi, 5))
        ax.set_ylim(lo, hi)
    a.text(-0.22, CHANCE - 0.25, "chance", fontsize=fs.MIN_PT, color=fs.SLATE, va="top")
    return fs.save(fig, sys.argv[2] if len(sys.argv) > 2 else "fig_policy")


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
