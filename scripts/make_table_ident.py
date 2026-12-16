"""LaTeX body rows for Table tab:ident (identifiability on the calibrated simulator).

Usage: python -I make_table_ident.py <p1_dir>    (reads p1v2_analysis{,_j1,_j2}.json)
Rows per grid: blind RANSAC skill; RANSAC on the true still set with fallback to the blind fit, gate pass rate in
parentheses; learned regression (ego-only network, mean over training seeds). Columns alpha = 1, 0.6, 0.4, 0.3, 0.2, 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ALPHAS = ("1", "0.6", "0.4", "0.3", "0.2", "0")
GRIDS = (("", "exactly rigid"), ("_j1", "moves by 1\\,px"), ("_j2", "moves by 2\\,px"))


def f2(x):
    s = f"{x:.2f}"
    return s.replace("0.", ".", 1) if x >= 0 else "$-$" + f"{-x:.2f}".replace("0.", ".", 1)


def main():
    d = Path(sys.argv[1])
    out = []
    for k, (tag, name) in enumerate(GRIDS):
        r = json.loads((d / f"p1v2_analysis{tag}.json").read_text())["by_alpha"]
        if k:
            out.append("\\midrule")
        out.append(f"\\multirow{{3}}{{*}}{{{name}}}")
        out.append(" & blind RANSAC & " + " & ".join(f2(r[a]["est"]["blind RANSAC"]["skill"]) for a in ALPHAS) + "\\\\")
        cells = []
        for a in ALPHAS:
            e = r[a]["est"]
            cells.append(f"{f2(e['oracle R -> blind']['skill'])} ({f2(e['oracle R -> identity']['ok_rate'])})")
        out.append(" & true still set & " + " & ".join(cells) + "\\\\")
        out.append(" & learned regression & " + " & ".join(f2(r[a]["est"]["learned ego"]["skill"]) for a in ALPHAS)
                   + "\\\\")
    print("\n".join(out))


if __name__ == "__main__":
    main()
