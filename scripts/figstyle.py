"""Shared print-size style for all TCSVT figures.

Every figure is drawn 1:1 at the width it is printed, so font sizes in the
scripts are the sizes on paper. No text may be smaller than MIN_PT; `save`
measures the rendered figure and fails if any text is below that or runs off
the canvas.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper" / "figs"

COL_W = 3.49    # IEEE single column (in)
TEXT_W = 7.16   # IEEE full text width (in)
MIN_PT = 6.5
BASE_PT = 7.0

INK = "#1F2A36"      # text, ground truth
SLATE = "#56606B"    # secondary text, reference lines
GRID = "#E3E6EA"
GRAY = "#AEB6BF"     # neutral baseline fill
GRAY_D = "#7C8794"   # neutral baseline line

# Categorical colours: one fixed colour per method across all figures.
OURS = "#00897B"     # MAF / MAF-Track
OURS2 = "#3B5BDB"    # MAF, second mode (offline)
BASE = "#D97706"     # direct 1-s warp / single-frame baseline
ALT = "#A23B8F"      # raw or motion-discounted variant
TRAIL = "#B5553A"    # negative pole of the lead/trail pair


def _family():
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next(n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in names)


def setup(base: float = BASE_PT):
    fam = _family()
    plt.rcParams.update({
        "font.family": fam, "font.size": base,
        "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic",
        "mathtext.bf": f"{fam}:bold",
        "axes.titlesize": base + 0.3, "axes.titleweight": "bold", "axes.labelsize": base,
        "axes.titlecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": SLATE,
        "xtick.labelsize": MIN_PT, "ytick.labelsize": MIN_PT, "legend.fontsize": MIN_PT,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "lines.solid_capstyle": "round", "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name: str, dpi: int = 300, scale: float = 1.0):
    """Check text size and clipping, then write PDF + PNG. `scale` = printed/drawn width."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    bad = []
    hidden = {id(t) for ax in fig.axes if not ax.axison for a in (ax.xaxis, ax.yaxis)
              for t in a.findobj(matplotlib.text.Text)}
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or id(t) in hidden:
            continue
        ax = t.axes
        bb = t.get_window_extent(rend)
        if ax is not None and t in (ax.get_xticklabels() + ax.get_yticklabels()):
            lo, hi = sorted(ax.get_xlim() if t in ax.get_xticklabels() else ax.get_ylim())
            p = t.get_position()[0 if t in ax.get_xticklabels() else 1]
            if not (lo - 1e-9 <= p <= hi + 1e-9) or not ax.axison:
                continue
        if t.get_fontsize() * scale < MIN_PT - 1e-6:
            bad.append(f"{t.get_fontsize() * scale:.2f} pt: {s!r}")
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            bad.append(f"clipped: {s!r}")
    if bad:
        print(f"[{name}] text problems:\n  " + "\n  ".join(bad))
    out = FIGS / f"{name}.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=dpi)
    plt.close(fig)
    print(f"Wrote {out}  ({'OK' if not bad else str(len(bad)) + ' problems'})")
    return not bad
