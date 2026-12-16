"""Is the instrument-recognition loss on moving frames a loss at instrument transitions?

The camera is repositioned between instrument actions, so frames with large camera motion may be frames on
which an instrument enters or leaves the view, where a 1-fps presence label is ambiguous. A frame is a
transition frame when the set of instruments present differs from that of the previous or the next annotated
frame of the same video (consecutive annotation indices only).

Reports, per RAFT-motion quintile (edges of bins_raft.json): the share of transition frames, and instrument
ROC-AUC on transition and on non-transition frames; and the within-video test of m1_confound.py (most vs
least moving quintile) restricted to non-transition frames.

Usage: python m1_transitions.py <cholect50_root> <mirror> <stageA_raft_dir> <official_rn50_dir> <out_json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_e2e import load_items  # noqa: E402
from m1_confound import auc_per_class, perm_test  # noqa: E402
from rn50_official import split  # noqa: E402


def main():
    root, mirror, stageA, od, out = (Path(a) for a in sys.argv[1:6])
    runs = json.loads((od / "runs.json").read_text())
    items = load_items(root, mirror)
    lab = {(v, int(f)): i for i, (v, f) in enumerate(zip(items["video"], items["frame"]))}
    Yi_all = np.asarray(items["Yi"])
    ego = pd.read_csv(stageA / "ego_metrics_raft.csv").set_index(["video", "frame"])
    edges = np.array(json.loads((od / "bins_raft.json").read_text())["edges"])
    # transition flag per labelled frame (by video and annotation index)
    key_to_inst = {(v, int(f)): Yi_all[i] for i, (v, f) in enumerate(zip(items["video"], items["frame"]))}
    trans = {}
    for (v, f), y in key_to_inst.items():
        t = False
        for g in (f - 1, f + 1):
            yn = key_to_inst.get((v, g))
            if yn is not None and (yn != y).any():
                t = True
        trans[(v, f)] = t
    L, V, F = [], [], []
    for k in runs:
        f = od / f"logits_{k.replace('/', '_')}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        te = np.isin(z["video"].astype(str), split(int(k.split("fold")[1].split("/")[0]))[2])
        L.append(z["i"][te].astype(np.float32)); V.append(z["video"].astype(str)[te]); F.append(z["frame"].astype(int)[te])
    S, V, F = np.concatenate(L), np.concatenate(V), np.concatenate(F)
    ix = ego.index.get_indexer(pd.MultiIndex.from_arrays([V, F]))
    fm = np.where(ix >= 0, ego["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    li = np.array([lab.get((v, f), -1) for v, f in zip(V, F)])
    ok = np.isfinite(fm) & (li >= 0)
    S, V, F, fm, li = S[ok], V[ok], F[ok], fm[ok], li[ok]
    Y = Yi_all[li]
    T = np.array([trans[(v, int(f))] for v, f in zip(V, F)])
    q = np.searchsorted(edges, fm, side="right")
    res = {"n": int(len(S)), "share_transition": float(T.mean()), "by_quintile": []}
    for b in range(5):
        m = q == b
        r = {"share_transition": float(T[m].mean()),
             "auc_all": float(np.nanmean(auc_per_class(Y[m], S[m]))),
             "auc_non_transition": float(np.nanmean(auc_per_class(Y[m & ~T], S[m & ~T]))),
             "auc_transition": float(np.nanmean(auc_per_class(Y[m & T], S[m & T])))}
        res["by_quintile"].append(r)
        print(f"Q{b + 1}: transition share {r['share_transition']:.3f} | AUC all {r['auc_all']:.3f} "
              f"non-transition {r['auc_non_transition']:.3f} transition {r['auc_transition']:.3f}", flush=True)
    diffs = []
    for v in np.unique(V):
        mv = (V == v) & ~T
        lo, hi = mv & (q == 0), mv & (q == 4)
        if lo.sum() < 50 or hi.sum() < 50:
            continue
        a_lo, a_hi = auc_per_class(Y[lo], S[lo]), auc_per_class(Y[hi], S[hi])
        both = np.isfinite(a_lo) & np.isfinite(a_hi)
        if both.any():
            diffs.append(float(np.mean(a_hi[both] - a_lo[both])))
    res["within_video_non_transition"] = {"n_videos": len(diffs), "mean_diff_top_minus_bottom": float(np.mean(diffs)),
                                          "videos_worse": int(np.sum(np.array(diffs) < 0)), "p_perm": perm_test(diffs)}
    print("within-video, non-transition frames:", res["within_video_non_transition"], flush=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
