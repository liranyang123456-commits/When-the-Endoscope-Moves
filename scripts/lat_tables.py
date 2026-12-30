"""Print LaTeX table bodies / compact summaries from the v2 result files.

Usage: python lat_tables.py <kind> <path-to-json>
  kind in {ident, audit, probes}
Purely a formatting helper: no number is typed by hand.
"""
from __future__ import annotations

import json
import sys


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def ident(path):
    r = json.load(open(path))
    keys = list(r["by_alpha"].keys())
    first = r["by_alpha"][keys[0]]
    gates = sorted({k.rsplit("_s", 1)[0] for k in first if k.startswith("ransac_gate_")})
    cols = [("true_disp", "true"), ("ransac_blind", "blind"), ("ransac_oracle", "oracle")]
    cols += [(g, g.replace("ransac_gate_", "gate:")) for g in gates]
    cols += [(f"learned_{v}", v) for v in ("ego", "full", "guided") if f"learned_{v}" in first]
    print("alpha | " + " | ".join(f"{name:>14}" for _, name in cols))
    for k in keys:
        row = r["by_alpha"][k]
        cells = []
        for key, name in cols:
            c = row.get(key)
            if c is None:
                cells.append(f"{'--':>14}")
            elif key == "true_disp":
                cells.append(f"{c:14.2f}")
            elif "err_fb" in c:
                cells.append(f"{c['skill']:6.2f} ok{c['ok_rate']:.2f}")
            else:
                cells.append(f"{c['skill']:6.2f} sd{row.get(key + '_seedstd', {}).get('err', float('nan')):.2f}")
        print(f"{k:>5} | " + " | ".join(cells))
    print("\noverall:", json.dumps({k: (v if k == "true_disp" else {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in r["overall"].items()}, indent=0)[:1500])
    print("mask IoU:", {k: round(v, 3) for k, v in r["mask_iou_mean"].items()})
    print("\nby alpha x level (skill): blind / oracle / learned_full")
    for a, d in r["by_alpha_level"].items():
        print(a, "  ".join(f"L{l}: {d[l]['ransac_blind']['skill']:.2f}/{d[l]['ransac_oracle']['skill']:.2f}/{d[l]['learned_full']['skill']:.2f} (true {d[l]['true_disp']:.1f})" for l in d))
    for name in ("by_ratio", "by_deform", "by_layout", "by_level"):
        d = r[name]
        print(f"\n{name}:", {k: (round(v["true_disp"], 1), round(v["ransac_blind"]["skill"], 2), round(v["ransac_oracle"]["skill"], 2), round(v["learned_full"]["skill"], 2)) for k, v in d.items()})


def audit(path):
    s = json.load(open(path))
    for model, d in s.items():
        print(f"== {model}: folds {d['folds']} seeds {d['seeds']}")
        for task in ("verb", "inst", "trip"):
            for proto in ("sel", "last"):
                t = d["tasks"].get(f"{proto}/{task}")
                if not t:
                    continue
                print(f"  {proto:4}/{task:4}: route {t['route_mean']:.4f}±{t['route_sd']:.4f}  ctrl {t['ctrl_mean']:.4f}±{t['ctrl_sd']:.4f}  "
                      f"gap {t['gap_mean']:+.4f} sd {t['gap_sd']:.4f} CI±{t['gap_ci95_halfwidth_df4']:.4f} t {t['gap_t']:.2f} p {t['gap_p']:.3f} "
                      f"folds+ {t['folds_route_better']}/{t['n_folds']} runs+ {t['runs_route_better']}/{t['n_runs']}")
        for k, row in d["per_fold"].items():
            print(f"  fold {k}: pretrain ego {[(round(p['ego_err_px'], 2), round(p['err_over_identity'], 2)) for p in row.get('pretrain_ego', [])]}")
        print("  selected epochs:", d.get("selected_epochs"))


def probes(path):
    r = json.load(open(path))
    print("n", r["n"], "| motion bins", [(round(a, 1), round(b, 1)) for a, b in r["flow_med_range_by_bin"]], r["n_by_bin"])
    print("share bins", [(round(a, 2), round(b, 2)) for a, b in r["share_range_by_bin"]], r["n_by_sbin"])
    for name, t in r["table"].items():
        for task, v in t.items():
            fb = [None if x is None else round(x, 3) for x in v["by_flow_bin"]]
            sb = [None if x is None else round(x, 3) for x in v["by_share_bin"]]
            print(f"{name:>15}/{task:>5}: {v['mean']:.4f}±{v['sd']:.3f} | motion {fb} | coherence {sb}")


if __name__ == "__main__":
    kind, path = sys.argv[1], sys.argv[2]
    {"ident": ident, "audit": audit, "probes": probes}[kind](path)
