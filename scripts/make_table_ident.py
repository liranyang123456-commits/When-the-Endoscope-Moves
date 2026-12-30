"""LaTeX body rows for Table tab:ident (identifiability on the calibrated simulator).

Usage: python -I make_table_ident.py <p1_dir>    (reads p1v2_analysis{,_j1,_j2}.json)
Rows per grid (tissue exactly rigid, or moving by 1 or 2 px): blind RANSAC skill; RANSAC on the true still set with
fallback to the blind fit where the acceptance gate rejects it; that gate's pass rate; StillNet (warp regression,
mean over training seeds). Columns alpha = 1, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ALPHAS = ("1", "0.8", "0.6", "0.4", "0.3", "0.2", "0.1", "0")
GRIDS = (("", "Exact"), ("_j1", "1~px"), ("_j2", "2~px"))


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
        out.append(f"\\multirow{{4}}{{*}}{{{name}}}")
        for label, est, key in (("Blind RANSAC", "blind RANSAC", "skill"), ("Oracle (RANSAC)", "oracle R -> blind", "skill"),
                                ("\\quad pass rate", "oracle R -> identity", "ok_rate"), ("StillNet", "learned ego", "skill")):
            out.append(f" & {label} & " + " & ".join(f2(r[a]["est"][est][key]) for a in ALPHAS) + "\\\\")
    print("\n".join(out))


if __name__ == "__main__":
    main()
