"""Graphical SOTA comparison (fig_sota_gap), drawn at print size; every value is parsed from the paper's two SOTA tables.

(a),(b) AP_I against AP_IVT for every method on the official 5-fold CV that reports both (filled = online, open = offline).
(c),(d) Best MAF variant minus best prior method per metric. Online bars compare with online methods only; offline bars
compare with the best prior value of either mode. Unpublished preprints are discussed in the text only.
"""
from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figstyle as fs

TEX = (fs.ROOT / "paper/tcsvt/sec5_exp_p3.tex").read_text(encoding="utf-8")
METRICS = ["I", "V", "T", "IV", "IT", "IVT"]
SHORT = {"DiffTriplet (SDSwin)": "SDSwin", "TRCoRSurg": "TRCoR", "TERL-Ens": "TERL",
         "CurConMix-Ens": "CCM", "CurConMix-Ens+": "CCM+"}


def table(label: str) -> list[dict]:
    """Ranked rows of one SOTA table; slash-separated cells (several model sizes) become separate entries."""
    i = TEX.index(f"\\label{{{label}}}")
    out = []
    for line in TEX[i:TEX.index("\\bottomrule", i)].split("\\\\"):
        c = line.split("&")
        if len(c) < 10 or "(logit)" in c[0] or any(w in c[3] for w in ("Mode", "split", "Challenge")):
            continue
        name = re.sub(r"\\cite\{[^}]*\}|\\smash\{\$[^$]*\$\}|\\(midrule|textbf)|[{}~$]", "", c[0])
        name = re.sub(r"\s+", " ", re.sub(r"\\multicolumn.*?(?=\n|$)", "", name)).strip()
        vals = [[float(v) for v in re.findall(r"\d+\.\d+", re.sub(r"\\sd\{[^}]*\}", "", x))] for x in c[4:10]]
        ours = any(w in name for w in ("MAF", "EMA", "15 runs"))
        for k in range(max(map(len, vals))):
            out.append(dict(name=name, k=k, ours=ours, online=c[3].strip().startswith("On"),
                            v=[x[k] if k < len(x) else None for x in vals]))
    return out


def best(rows, m, **kw):
    r = [x for x in rows if x["v"][m] is not None and all(x[a] == b for a, b in kw.items())]
    top = max(r, key=lambda x: x["v"][m])
    return top["v"][m], SHORT.get(top["name"], top["name"])


# hand-placed labels: (table, name, size index) -> (text, dx, dy, ha) in points
LAB = {
    ("tab:sota", "Tripnet", 0): ("Tripnet, ResNet-50 (ours)", 5, -1, "left"),
    ("tab:sota", "Attention Tripnet", 0): ("Att. Tripnet", 4, 1, "left"),
    ("tab:sota", "Rendezvous", 0): ("Rendezvous", 4, 1, "left"),
    ("tab:sota", "DiffTriplet (RDV)", 0): ("DiffTriplet-RDV", -4, 0, "right"),
    ("tab:sota", "DiffTriplet (SDSwin)", 0): ("DiffTriplet-SDSwin", -4, 1, "right"),
    ("tab:sota", "ConvNeXt-T + EMA", 0): ("ConvNeXt-T+EMA", -4, -4, "right"),
    ("tab:sota_t45", "Tripnet", 0): ("Tripnet", 4, 0, "left"),
    ("tab:sota_t45", "Rendezvous", 0): ("Rendezvous", 4, 0, "left"),
    ("tab:sota_t45", "RiT", 0): ("RiT", 0, 6.5, "center"),
    ("tab:sota_t45", "TDN (TripDis)", 0): ("TDN", 4, -2, "left"),
    ("tab:sota_t45", "CurConMix-Ens", 0): ("CurConMix", -4, 1, "right"),
    ("tab:sota_t45", "TERL-T", 0): ("TERL-T", 0, -7, "center"),
    ("tab:sota_t45", "TRCoRSurg", 0): ("TRCoRSurg", 0, 25, "center"),
    ("tab:sota_t45", "CurConMix-Ens+", 0): ("CurConMix-Ens+", -4, 1, "right"),
    ("tab:sota_t45", "DiffTriplet (SDSwin)", 0): ("SDSwin", 2, -20, "center"),
}


def scatter(ax, label, title):
    rows = table(label)
    for r in rows:
        x, y = r["v"][0], r["v"][5]
        if x is None or y is None:
            continue
        col = fs.OURS if r["ours"] else fs.SLATE
        ax.plot(x, y, marker="D" if r["ours"] else "o", ms=4.4 if r["ours"] else 4.6, mec=col, mew=0.9, ls="none",
                mfc=col if r["online"] else "white", zorder=4 if r["ours"] else 3)
        if (label, r["name"], r["k"]) in LAB and (r["name"] != "DiffTriplet (RDV)" or r["online"]):
            t, dx, dy, ha = LAB[label, r["name"], r["k"]]
            far = abs(dy) > 12  # label moved away from a crowded spot: draw a thin leader
            ax.annotate(t, (x, y), arrowprops=dict(arrowstyle="-", lw=0.5, color=fs.SLATE, shrinkA=0, shrinkB=2) if far else None, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.5, color=fs.INK)
    ax.set_title(title, loc="left", pad=3)
    ax.set_xlabel("Instrument AP (%)", labelpad=1.5)
    ax.set_ylabel("Triplet AP (%)", labelpad=1.5)
    ax.set_xlim(87.8, 97.3)
    ax.set_ylim(23, 46)
    ax.set_xticks(range(88, 98, 2))
    ax.set_yticks(range(25, 46, 5))
    fs.grid(ax, "both")


def margins(ax, label, title):
    rows = table(label)
    y = np.arange(6)
    for off, mode in ((-0.21, "online"), (0.21, "offline")):
        on = mode == "online"
        for m in range(6):
            ours = best(rows, m, ours=True, online=on)[0]
            prior, who = best(rows, m, ours=False, online=True) if on else best(rows, m, ours=False)
            d = round(ours - prior, 1)
            col = fs.OURS if d > 0 else fs.TRAIL
            ax.barh(m + off, d, height=0.36, facecolor=col if on else "white", edgecolor=col, lw=0.8)
            inside = d > 2.6  # long bar: label inside, so it does not run into the "best prior" column
            ax.text(d - 0.10 if inside else d + (0.10 if d >= 0 else -0.10), m + off,
                    "0.0" if d == 0 else f"{d:+.1f}".replace("-", "−"), va="center",
                    ha="right" if inside or d < 0 else "left", fontsize=6.5,
                    color="white" if inside and on else fs.INK)
            ax.text(1.02, m + off, f"{prior:.1f} {who}", va="center", ha="left", fontsize=6.5,
                    transform=ax.get_yaxis_transform())
            print(f"  {label} {mode:7s} {METRICS[m]:3s} ours={ours:.1f} prior={prior:.1f} {d:+.1f} ({who})")
    ax.axvline(0, color=fs.INK, lw=0.6)
    ax.text(1.02, -0.85, "best prior", transform=ax.get_yaxis_transform(), fontsize=6.5, color=fs.SLATE, va="center")
    ax.set_xlim(-1.75, 4.25)
    ax.set_ylim(5.55, -0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(METRICS)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([-1, 0, 1, 2, 3])
    ax.set_xticklabels(["−1", "0", "+1", "+2", "+3"])
    ax.spines["left"].set_visible(False)
    fs.grid(ax, "x")
    ax.set_title(title, loc="left", pad=3, x=-0.12)
    ax.set_xlabel("MAF minus best prior (pp)", labelpad=1.5)


def main():
    fs.setup()
    W, H = 7.16, 2.45
    fig = plt.figure(figsize=(W, H))
    b, h = 0.235, 0.685
    scatter(fig.add_axes([0.041, b, 0.200, h]), "tab:sota", "(a) CholecT50")
    scatter(fig.add_axes([0.283, b, 0.200, h]), "tab:sota_t45", "(b) CholecT45")
    margins(fig.add_axes([0.530, b, 0.142, h]), "tab:sota", "(c) CholecT50")
    margins(fig.add_axes([0.779, b, 0.142, h]), "tab:sota_t45", "(d) CholecT45")
    mk = lambda c, m, f, t: Line2D([], [], marker=m, ls="none", ms=4.6, mec=c, mfc=c if f else "white", mew=0.9, label=t)
    fig.legend(handles=[mk(fs.OURS, "D", 1, "ours, online"), mk(fs.OURS, "D", 0, "ours, offline"),
                        mk(fs.SLATE, "o", 1, "prior, online"), mk(fs.SLATE, "o", 0, "prior, offline")],
               loc="lower left", bbox_to_anchor=(0.035, -0.02), ncol=4, handletextpad=0.2, columnspacing=1.0)
    fig.legend(handles=[Patch(facecolor=fs.OURS, label="MAF leads"), Patch(facecolor=fs.TRAIL, label="MAF trails"),
                        Patch(facecolor=fs.SLATE, edgecolor=fs.SLATE, label="online"),
                        Patch(facecolor="white", edgecolor=fs.SLATE, label="offline")],
               loc="lower right", bbox_to_anchor=(0.985, -0.02), ncol=4, handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
    fs.save(fig, "fig_sota_gap")


if __name__ == "__main__":
    main()
