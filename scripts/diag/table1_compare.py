"""Print the Table-1 quantities of Sec. 3 from two stageA_v2.json files side by side.

Usage: python -I table1_compare.py <farneback stageA_v2.json> <raft stageA_v2.json> [model_check_raft.json]
"""
from __future__ import annotations

import json
import sys

A, B = (json.load(open(p)) for p in sys.argv[1:3])
MC = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None


def g(d, *ks):
    for k in ks:
        d = d[k]
    return d


ROWS = [
    ("pairs with usable view", ("coverage", "pairs_with_usable_view")),
    ("motion median", ("motion", "flow_med_all", "p50")),
    ("motion median CI", ("motion", "ci_median_flow_med")),
    ("motion p25", ("motion", "flow_med_all", "p25")),
    ("motion p75", ("motion", "flow_med_all", "p75")),
    ("motion p90", ("motion", "flow_med_all", "p90")),
    ("motion p99", ("motion", "flow_med_all", "p99")),
    ("share > 10 px", ("motion", "flow_med_gt", "gt_10")),
    ("share > 20 px", ("motion", "flow_med_gt", "gt_20")),
    ("share > 20 px CI", ("motion", "flow_med_gt", "ci_gt_20")),
    ("share > 50 px", ("motion", "flow_med_gt", "gt_50")),
    ("motion with instrument", ("motion", "flow_med_with_instrument", "p50")),
    ("motion without instrument", ("motion", "flow_med_without_instrument", "p50")),
    ("c2 median", ("coherence", "share_within_2px", "p50")),
    ("c4 median", ("coherence", "share_within_4px", "p50")),
    ("c4 p25", ("coherence", "share_within_4px", "p25")),
    ("c4 p75", ("coherence", "share_within_4px", "p75")),
    ("c4 median CI", ("coherence", "ci_median_share4")),
    ("c6 median", ("coherence", "share_within_6px", "p50")),
    ("c4 >= 0.5", ("coherence", "share4_ge_0.5")),
    ("c4 >= 0.5 CI", ("coherence", "ci_share4_ge_0.5")),
    ("c4 >= 0.8", ("coherence", "share4_ge_0.8")),
    ("static median", ("coherence", "static_share(<2px)", "p50")),
    ("static p25", ("coherence", "static_share(<2px)", "p25")),
    ("static p75", ("coherence", "static_share(<2px)", "p75")),
    ("static >= 0.5", ("coherence", "static_ge_0.5")),
    ("static >= 0.8", ("coherence", "static_ge_0.8")),
    ("residual median after warp", ("coherence", "residual_med_after_comp", "p50")),
    ("dense tight support >= 0.5", ("coverage", "dense_tight_support(>=0.5)")),
    ("dense loose support >= 0.5", ("coverage", "dense_loose_support(>=0.5)")),
    ("dominant fit mean disp median", ("dominant_fit", "mean_disp_when_supported", "p50")),
    ("per-video median motion p25", ("heterogeneity", "per_video_median_flow_med", "p25")),
    ("per-video median motion p75", ("heterogeneity", "per_video_median_flow_med", "p75")),
    ("per-video median c4 p25", ("heterogeneity", "per_video_median_share4", "p25")),
    ("per-video median c4 p75", ("heterogeneity", "per_video_median_share4", "p75")),
    ("ICC motion", ("heterogeneity", "icc_flow_med")),
    ("ICC c4", ("heterogeneity", "icc_share4")),
    ("sparse accepted", ("coverage", "sparse_ok")),
    ("sparse corner disp median", ("sparse", "corner_disp_when_ok", "p50")),
    ("sparse disp > 20 px", ("sparse", "disp_gt_20_when_ok")),
]
fmt = lambda x: (f"[{x[0]:.3f}, {x[1]:.3f}]" if isinstance(x, list) else f"{x:.3f}") if x is not None else "-"
print(f"{'quantity':34s} {'Farneback':>18s} {'RAFT':>18s}")
for name, ks in ROWS:
    try:
        a = g(A, *ks)
    except (KeyError, TypeError):
        a = None
    try:
        b = g(B, *ks)
    except (KeyError, TypeError):
        b = None
    print(f"{name:34s} {fmt(a):>18s} {fmt(b):>18s}")
if "per_verb" in B:
    pv = B["per_verb"]
    print("per verb (RAFT): " + ", ".join(f"{k} {v['flow_med']:.1f}px c4 {v['share4']:.2f}" for k, v in pv.items()))
if MC:
    for kind in ("real", "self", "self_noise"):
        if kind in MC:
            v = MC[kind]
            print(kind, "n", v["n"], "mag_med p50 %.3f" % v["mag_med"]["p50"],
                  " ".join(f"{c} {v[c]['p50']:.3f}" for c in v if "@" in c), "hom@2>=0.5", round(v["share_hom2_ge_0.5"], 3))
