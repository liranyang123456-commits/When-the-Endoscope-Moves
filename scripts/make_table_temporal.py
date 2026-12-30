"""LaTeX rows for Table tab:temporal: camera motion as an input to a causal temporal model
(official protocol, video-wise AP, mean over five folds and three temporal seeds, backbone seed 0).

Usage: python -I make_table_temporal.py <v3_analysis_inst_selected.json> <v3_analysis_gate.json> <motion_smoothing_seed0.json>

Columns: input, instrument AP, verb AP, pre-specified control, difference to that control, difference to the same
input shuffled within each video. Differences: instrument AP points (folds better of 5, paired t-test p over folds),
verb AP difference in brackets. "pending" marks a contrast that is not yet in the analysis file.
"""
from __future__ import annotations

import json
import sys

ROWS = [  # label, variant, pre-specified contrast, control label, shuffled contrast
    ("$+$ pooled RAFT flow (16-d)", "app+raw16", "raw16_vs_app", "appearance", "raw16_vs_shuffled"),
    ("$+$ pooled flow, camera warp removed", "app+comp", "geom_comp_vs_raw16", "raw flow", "comp_vs_shuffled"),
    ("$+$ grid descriptor of the flow (84-d)", "app+flow84", "flow84_vs_app", "appearance", None),
    ("$+$ grid descriptor, camera warp removed", "app+compgrid", "compgrid_vs_grid", "raw grid",
     "compgrid_vs_shuffled"),
    ("$+$ pooled flow, warp removed only above 50\\,px", "app+gated", "gated_comp_vs_raw16", "raw flow", None),
    ("$+$ camera-warp parameters (8-d)", "app+cam", None, None, "cam_vs_shuffled"),
    ("$+$ motion statistics (19-d)", "app+ego", "ego_vs_app", "appearance", "ego_vs_shuffled"),
    ("FiLM gate from the motion statistics", "app+gate", "gate_vs_app", "appearance", "gate_vs_gate_shuf"),
]


def signed(x):
    return f"${x * 100:+.2f}$"


def cell(src, name):
    if name is None:
        return "---"
    d = src.get("contrasts_fold", {}).get(name)
    if d is None and name == "ego_vs_app":
        d = src.get("temporal_paired_vs_app", {}).get("app+ego")
    if not d:
        return "pending"
    i, v = d["i"], d["v"]
    p = i["p"]
    ps = "$<$.001" if p < 0.001 else ("1.00" if p >= 0.995 else f"{p:.2f}".lstrip("0"))
    return f"{signed(i['diff'])} ({i['wins']}/{i['n']}, {ps}) [{signed(v['diff'])}]"


def main():
    R = json.load(open(sys.argv[1]))
    G = json.load(open(sys.argv[2]))
    S = json.load(open(sys.argv[3]))
    T = R["temporal"]
    sf, s1, a = T["single_frame"], S["fold_mean"]["S1"], T["app"]
    out = [f"single frame (ResNet-50) & {sf['i']['mean'] * 100:.1f} & {sf['v']['mean'] * 100:.1f} & --- & --- & --- \\\\",
           f"causal moving average of its scores & {s1['i']['mean'] * 100:.1f} & {s1['v']['mean'] * 100:.1f} "
           f"& --- & --- & --- \\\\",
           "\\midrule",
           f"TCN, appearance only & {a['i']['mean'] * 100:.1f} & {a['v']['mean'] * 100:.1f} & --- & --- & --- \\\\"]
    for label, vn, pre, plab, shuf in ROWS:
        src = G if vn == "app+gate" else R
        t = src["temporal"].get(vn)
        if t is None:
            continue
        out.append(f"\\quad {label} & {t['i']['mean'] * 100:.1f} & {t['v']['mean'] * 100:.1f} & {plab or '---'} & "
                   f"{cell(src, pre)} & {cell(src, shuf)} \\\\")
    print("\n".join(out))


if __name__ == "__main__":
    main()
