"""Which instruments lose most with camera motion? Per-class instrument ROC-AUC and AP by RAFT-motion quintile.

Single-frame ResNet-50 (official protocol) test predictions of every fold and available seed, as m1_confound.py.
Also: the same for the causal moving average of motion_smoothing.py (S1, constant tuned on validation), to
show where temporal context recovers the loss.

Usage: python m1_per_instrument.py <cholect50_root> <official_rn50_dir> <ego_metrics_raft.csv> <bins_raft.json> <out_json>
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import ap_binary, load_maps, video_map  # noqa: E402
from m1_confound import auc_per_class  # noqa: E402
from motion_smoothing import A_GRID, ema  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402


import os

BACKBONE = os.environ.get("BACKBONE", "resnet50")


def main():
    root, od, ego_csv, bins_json, out = (Path(a) for a in sys.argv[1:6])
    lab = load_frames(root, Path("/data/egomotion/data/raw/cholect50_hf"), load_maps(root))
    video, frame = lab["video"], lab["frame"]
    names = [l.split(maxsplit=1)[1] for l in (root / "dict/instrument.txt").read_text().splitlines() if l.strip()]
    eg = pd.read_csv(ego_csv, usecols=["video", "frame", "flow_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame]))
    m = np.full(len(video), np.nan)
    m[ix >= 0] = eg["flow_med"].to_numpy()[ix[ix >= 0]]
    edges = np.array(json.loads(bins_json.read_text())["edges"])
    q = np.where(np.isfinite(m), np.searchsorted(edges, np.nan_to_num(m), side="right"), -1)
    seqs = {}
    for v in np.unique(video):
        j = np.where(video == v)[0]
        seqs[v] = j[np.argsort(frame[j])]
    S0, S1, Ys, Qs = [], [], [], []
    for k in range(1, 6):
        trv, vav, tev = split(k)
        va, te = np.isin(video, vav), np.isin(video, tev)
        for f in sorted(glob.glob(str(od / f"logits_{BACKBONE}_fold{k}_seed*.npz"))):
            z = np.load(f)
            P = 1 / (1 + np.exp(-z["i"].astype(np.float64)))
            a = max((video_map(video[va], lab["i"][va], ema(P, np.full(len(video), a_), seqs, vav)[va]), a_)
                    for a_ in A_GRID)[1]
            Q = ema(P, np.full(len(video), a), seqs, tev)
            S0.append(P[te]); S1.append(Q[te]); Ys.append(lab["i"][te]); Qs.append(q[te])
    S0, S1, Y, q = np.concatenate(S0), np.concatenate(S1), np.concatenate(Ys), np.concatenate(Qs)
    res = {"names": names, "edges": edges.tolist(), "prevalence_by_quintile": [], "auc_single": [], "auc_ema": [],
           "ap_single": [], "ap_ema": []}
    for b in range(5):
        mb = q == b
        res["prevalence_by_quintile"].append(Y[mb].mean(0).tolist())
        res["auc_single"].append(auc_per_class(Y[mb], S0[mb]).tolist())
        res["auc_ema"].append(auc_per_class(Y[mb], S1[mb]).tolist())
        res["ap_single"].append([ap_binary(Y[mb][:, c], S0[mb][:, c]) for c in range(Y.shape[1])])
        res["ap_ema"].append([ap_binary(Y[mb][:, c], S1[mb][:, c]) for c in range(Y.shape[1])])
    out.write_text(json.dumps(res, indent=1))
    A0, A1 = np.array(res["auc_single"]), np.array(res["auc_ema"])
    P0, P1 = np.array(res["ap_single"]), np.array(res["ap_ema"])
    prev = np.array(res["prevalence_by_quintile"])
    for c, n in enumerate(names):
        print(f"{n:12s} prev {prev[0, c]:.3f}->{prev[4, c]:.3f} | AUC single {A0[0, c]:.3f}->{A0[4, c]:.3f} "
              f"({A0[4, c] - A0[0, c]:+.3f}) ema {A1[0, c]:.3f}->{A1[4, c]:.3f} | AP single {P0[0, c]:.3f}->{P0[4, c]:.3f} "
              f"ema {P1[0, c]:.3f}->{P1[4, c]:.3f}", flush=True)


if __name__ == "__main__":
    main()
