"""Best leak-free instrument AP from the trained single-frame models: seed ensemble + causal moving average.

For each official fold: average the single-frame probabilities of the available backbone seeds (epoch chosen
on validation by rn50_official.py), then apply the causal EMA of motion_smoothing.py with its constant tuned
on that fold's validation videos (instrument mAP). Reports video-wise mAP (ivtmetrics compute_video_AP) for
i, v, t, ivt: single seed (mean over seeds), ensemble, ensemble + EMA. Everything is selected on validation.

Usage: python ensemble_smoothing.py <cholect50_root> <run_dir> <out_json> [backbone=resnet50]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import load_maps, video_map  # noqa: E402
from motion_smoothing import A_GRID, ema  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402

COMPS = ("i", "v", "t", "ivt")


def main():
    root, od, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    bb = sys.argv[4] if len(sys.argv) > 4 else "resnet50"
    lab = load_frames(root, Path("/data/egomotion/data/raw/cholect50_hf"), load_maps(root))
    video, frame = lab["video"], lab["frame"]
    seqs = {}
    for v in np.unique(video):
        j = np.where(video == v)[0]
        seqs[v] = j[np.argsort(frame[j])]
    res = {"folds": {}}
    agg = {m: {c: [] for c in COMPS} for m in ("single_mean", "ensemble", "ensemble_ema", "single_ema_mean")}
    for k in range(1, 6):
        files = sorted(glob.glob(str(od / f"logits_{bb}_fold{k}_seed*.npz")))
        if not files:
            continue
        trv, vav, tev = split(k)
        va, te = np.isin(video, vav), np.isin(video, tev)
        P = []
        for f in files:
            z = np.load(f)
            assert (z["video"].astype(str) == video).all()
            P.append({c: 1 / (1 + np.exp(-z[c].astype(np.float64))) for c in COMPS})
        E = {c: np.mean([p[c] for p in P], 0) for c in COMPS}
        a = max((video_map(video[va], lab["i"][va], ema(E["i"], np.full(len(video), a_), seqs, vav)[va]), a_)
                for a_ in A_GRID)[1]
        r = {"seeds": [Path(f).stem.split("_")[-1] for f in files], "ema_a": a}
        r["single_mean"] = {c: float(np.mean([video_map(video[te], lab[c][te], p[c][te]) for p in P])) for c in COMPS}
        r["ensemble"] = {c: video_map(video[te], lab[c][te], E[c][te]) for c in COMPS}
        Q = {c: ema(E[c], np.full(len(video), a), seqs, tev) for c in COMPS}
        r["ensemble_ema"] = {c: video_map(video[te], lab[c][te], Q[c][te]) for c in COMPS}
        se = []
        for p in P:
            a1 = max((video_map(video[va], lab["i"][va], ema(p["i"], np.full(len(video), a_), seqs, vav)[va]), a_)
                     for a_ in A_GRID)[1]
            se.append({c: video_map(video[te], lab[c][te], ema(p[c], np.full(len(video), a1), seqs, tev)[te]) for c in COMPS})
        r["single_ema_mean"] = {c: float(np.mean([x[c] for x in se])) for c in COMPS}
        res["folds"][k] = r
        for m in agg:
            for c in COMPS:
                agg[m][c].append(r[m][c])
        print(f"fold{k} seeds {r['seeds']} a={a}: i single {r['single_mean']['i']:.4f} ens {r['ensemble']['i']:.4f} "
              f"single+ema {r['single_ema_mean']['i']:.4f} ens+ema {r['ensemble_ema']['i']:.4f}", flush=True)
    res["mean"] = {m: {c: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else None}
                       for c, x in d.items()} for m, d in agg.items()}
    out.write_text(json.dumps(res, indent=1))
    for m, d in res["mean"].items():
        print(m, " ".join(f"{c} {v['mean'] * 100:.1f}±{(v['sd'] or 0) * 100:.1f}" for c, v in d.items()), flush=True)


if __name__ == "__main__":
    main()
