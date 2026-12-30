"""Q5 instrument AP (fast frames, pooled over test frames) for the Base-encoder variants (reviewer R1-M8, round 2).

Same streams, validation tuning, and filters as scripts/s4_eval.py: MAF-B = NEW (ConvNeXt-B + Swin-B),
MAF-XL = MIX3 (equal-weight M5 families + ConvNeXt-B + Swin-B). Q5 is the fastest RAFT motion quintile
(>58.3 px/s), and the value is the class-mean pooled AP over the Q5 frames of each test fold, averaged over
folds, as for the Tiny rows of Table IX.

Usage: python -I scripts/s4_q5.py <out_json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_official import classwise  # noqa: E402
from fusion_multibackbone import simplex_grid_2, simplex_grid_3  # noqa: E402
from rn50_official import split  # noqa: E402
from run_p1_2_unified_m3_ablation import load_ctx, tune_simplex_filter  # noqa: E402
from s4_eval import streams  # noqa: E402

SETS = {"M2B": (["cnxB", "swinB"], simplex_grid_2()), "M7": (["oldmix", "cnxB", "swinB"], simplex_grid_3()),
        "M5": (["r50x3", "cnxT", "swinT"], simplex_grid_3())}


def main():
    out_json = Path(sys.argv[1])
    arch, ctx = load_ctx()
    video, lab, lab6, is_t45, seqs, qbin, m_flow, step_chg, maps = ctx["base"]
    res = {n: {m: [] for m in ("single", "online", "offline")} for n in SETS}
    for k in range(1, 6):
        _, vav, tev = split(k)
        te = np.isin(video, tev)
        val_slices = [np.where(video == v)[0] for v in vav]
        q5 = te & (qbin == 4)
        L, P = streams(arch, k, video, lab["frame"])
        for name, (keys, grid) in SETS.items():
            Pl = [P[n] for n in keys]
            for mode in ("single", "online", "offline"):
                Q = tune_simplex_filter(Pl, mode, lab, video, val_slices, seqs, vav, tev, grid)
                res[name][mode].append(float(np.nanmean(classwise(lab["i"][q5], Q["i"][q5]))))
            print(f"fold {k} {name}: " + " ".join(f"{m} {100*res[name][m][-1]:.2f}" for m in res[name]), flush=True)
    out = {n: {m: {"mean": float(np.mean(v)), "folds": v} for m, v in d.items()} for n, d in res.items()}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=1))
    for n, d in out.items():
        print(n, {m: round(100 * v["mean"], 2) for m, v in d.items()})


if __name__ == "__main__":
    main()
