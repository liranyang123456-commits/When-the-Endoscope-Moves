"""LaTeX body rows for Table tab:policy (camera-policy shift on the simulator).

Usage: python -I make_table_policy.py <p2v2_results.json>
Rows: training policy x compensation (none, learned regressor, blind RANSAC, true warp); the ego error in parentheses
is that of the warp on the in-distribution test pool of the training policy. Columns: verb accuracy on the
independent, follows and anti test pools, mean +- sd over the three head seeds.
"""
from __future__ import annotations

import json
import sys

COMP = [("raw", "Raw flow", None), ("comp_pred", "StillNet", "ego_err_pred_px"),
        ("comp_ransac", "Blind RANSAC", "ego_err_ransac_px"), ("comp_oracle", "True warp", 0.0)]
TESTS = ("independent/test", "follows/test", "anti/test")


def main():
    r = json.load(open(sys.argv[1]))
    acc, pools = r["acc"], r["pools"]
    out = []
    for k, tr in enumerate(("follows", "independent")):
        if k:
            out.append("\\midrule")
        name = {"follows": "Follows", "independent": "Indep."}[tr]
        out.append(f"\\multirow{{4}}{{*}}{{{name}}}")
        for v, label, e in COMP:
            if e is None:
                lab = label
            elif isinstance(e, float):
                lab = f"{label} (0\\,px)"
            else:
                lab = f"{label} ({pools[tr + '/test'][e]:.1f}\\,px)"
            cells = [f"{acc[f'{tr}|{v}'][t]['mean']:.3f}{{\\scriptsize$\\pm$.{round(acc[f'{tr}|{v}'][t]['sd'] * 1000):03d}}}"
                     for t in TESTS]
            out.append(f" & {lab} & " + " & ".join(cells) + "\\\\")
    print("\n".join(out))


if __name__ == "__main__":
    main()
