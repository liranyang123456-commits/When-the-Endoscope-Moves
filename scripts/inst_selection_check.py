"""How much does selecting the epoch on validation instrument AP (instead of verb AP) change instrument AP?

Reads the per-epoch histories that rn50_official.py (runs.json) and temporal_fusion.py (results.json)
already store; no retraining. Test AP at the epoch chosen on validation i, vs. at the epoch chosen on
validation v. Usage: python inst_selection_check.py <official_rn50_dir> <temporal_results_json> <out_json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

od, tf, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
res = {"backbone": {}, "temporal": {}}
runs = json.loads((od / "runs.json").read_text())
for k, v in runs.items():
    h = v["hist"]
    ev, ei = int(v["selected_epoch"]), int(np.argmax([x["val"]["i"] for x in h]))
    res["backbone"][k] = {"epoch_sel_v": ev, "epoch_sel_i": ei,
                          "test_at_sel_v": {c: h[ev]["test"][c] for c in ("i", "v", "t", "ivt")},
                          "test_at_sel_i": {c: h[ei]["test"][c] for c in ("i", "v", "t", "ivt")}}
    print(f"{k}: sel_v ep{ev} test i {h[ev]['test']['i']:.4f} | sel_i ep{ei} test i {h[ei]['test']['i']:.4f}", flush=True)
by_seed = {}
for k, r in res["backbone"].items():
    seed = k.split("/")[-1]
    by_seed.setdefault(seed, []).append(r)
res["backbone_mean"] = {s: {"i_sel_v": float(np.mean([r["test_at_sel_v"]["i"] for r in rs])),
                            "i_sel_i": float(np.mean([r["test_at_sel_i"]["i"] for r in rs])),
                            "i_sel_i_sd": float(np.std([r["test_at_sel_i"]["i"] for r in rs])),
                            "v_sel_i": float(np.mean([r["test_at_sel_i"]["v"] for r in rs])),
                            "n_folds": len(rs)} for s, rs in by_seed.items()}
print("backbone means:", json.dumps(res["backbone_mean"]), flush=True)
T = json.loads(tf.read_text())
diff, changed = [], []
for fold, fv in T.items():
    for key, r in fv.items():
        if key == "single_frame" or "hist" not in r:
            continue
        h = r["hist"]
        ev, ei = int(np.argmax([x["val"]["v"] for x in h])), int(np.argmax([x["val"]["i"] for x in h]))
        changed.append(ev != ei)
        diff.append(h[ei]["val"]["i"] - h[ev]["val"]["i"])
res["temporal"] = {"n_runs": len(diff), "share_other_checkpoint": float(np.mean(changed)),
                   "mean_val_i_gain": float(np.mean(diff))}
print("temporal:", res["temporal"], flush=True)
out.write_text(json.dumps(res, indent=1))
