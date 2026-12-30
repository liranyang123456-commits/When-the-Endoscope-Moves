"""Apply the pre-specified framing rule (PLAN_v3.md 4.8, primary metric instrument AP since 2026-12-16, 4.9).

"Compensated camera-motion features improve recognition" requires, for at least one compensation contrast
(geom_comp_vs_raw16, compgrid_vs_grid, gated_comp_vs_raw16; and the FiLM gate_vs_gate_shuf of 4.9):
  1. fold-level paired t-test p < 0.05 with >= 4 of 5 folds positive,
  2. video-level sign-flip permutation p < 0.05 in the same direction,
  3. the compensated variant itself above appearance alone (its *_vs_app contrast positive).
Usage: python -I decide_framing.py <v3_analysis.json> [more ...]
"""
from __future__ import annotations

import json
import sys

PRIMARY = ("geom_comp_vs_raw16", "compgrid_vs_grid", "gated_comp_vs_raw16", "gate_vs_gate_shuf")
VS_APP = {"geom_comp_vs_raw16": "comp_vs_app", "compgrid_vs_grid": "compgrid_vs_app",
          "gated_comp_vs_raw16": "gated_vs_app", "gate_vs_gate_shuf": "gate_vs_app"}
OTHER = ("raw16_vs_app", "flow84_vs_app", "cam_vs_shuffled", "ego_vs_shuffled", "ego_on_top_of_flow84",
         "raw16_vs_shuffled", "comp_vs_shuffled", "compgrid_vs_shuffled",
         "temporal_gain")


def fmt(d):
    if not d:
        return "-"
    p = d.get("p", d.get("p_perm"))
    wins = d.get("wins")
    n = d.get("n", d.get("n_videos"))
    return f"{d['diff'] * 100:+.2f} (p {p:.3g}, {wins}/{n})"


def main():
    any_pass = False
    for path in sys.argv[1:]:
        r = json.load(open(path))
        cf, cv = r.get("contrasts_fold", {}), r.get("contrasts_video", {})
        print(f"\n== {path}")
        for metric in ("i", "v"):
            print(f"  metric {metric}:")
            for name in PRIMARY + OTHER:
                if name not in cf:
                    continue
                f, v = cf[name].get(metric), cv.get(name, {}).get(metric)
                ok = ""
                if name in PRIMARY and f and v:
                    c1 = f["p"] < 0.05 and f["diff"] > 0 and f["wins"] >= 4
                    c2 = v["p_perm"] < 0.05 and v["diff"] > 0
                    va = cf.get(VS_APP[name], {}).get(metric)
                    c3 = bool(va) and va["diff"] > 0
                    ok = f"  criteria {int(c1)}{int(c2)}{int(c3)}" + ("  PASS" if c1 and c2 and c3 else "")
                    any_pass |= (c1 and c2 and c3 and metric == "i")
                print(f"    {name:22s} fold {fmt(f):28s} video {fmt(v):28s}{ok}")
    print("\nDecision (instrument AP, pre-specified):", "METHOD PAPER" if any_pass else "CORRECTED DIAGNOSTIC PAPER")


if __name__ == "__main__":
    main()
