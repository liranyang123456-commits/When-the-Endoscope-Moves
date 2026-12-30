"""Hazard-noise analysis (Table VII) stratified by camera motion only (reviewer R1-M7, round 2).

Table VII bins frames by the median RAFT flow, which also contains tool motion: a tool entering the view
raises the flow exactly where the label changes. Here the same quantities (frame MSE sigma^2, per-class
hazard delta^2, flip rate, carried-forward error U, cross term C, exact one-step optimal gain a*) are
recomputed with three stratifiers, each split into five equal-count groups over the frames where it exists:

  total     median RAFT flow over 1 s (Table VII; sanity check)
  homog1s   mean displacement of the dense RAFT-RANSAC homography over 1 s (dominant-plane camera motion)
  chain25   1-s camera displacement from chained 25-Hz MAF-Track homographies on the Cholec80 sources
            (45 of 50 CholecT50 videos)

Same 25 single-encoder runs and validation-tuned constant EMA as scripts/prop3_exact.py. A video-bootstrap
95% CI is given for the Q5/Q1 ratios of sigma^2 and delta^2 and for the change in a* (ResNet-50 runs pooled
with the others per encoder).

Usage (local, CPU):
  python -I scripts/hazard_camera_strata.py <cholect50_root> <mirror_dir> <stageA_raft_dir> <logits_dir> <cholec80_rate_dir> <out_json>
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import load_maps, video_map  # noqa: E402
from motion_smoothing import A_GRID, ema  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402

NBOOT = 1000
ENCODERS = (("resnet50_15runs", "resnet50"), ("convnext_tiny_5runs", "convnext_tiny"), ("swin_t_5runs", "swin_t"))


def stats(P, Qp, Y, Yp):
    e, D = P - Y, Qp - Y
    S, U, C = (e ** 2).mean(), (D ** 2).mean(), (D * e).mean()
    d2 = ((Y - Yp) ** 2).mean()
    flip = (np.abs(Y - Yp).max(1) > 0).mean()
    return {"sigma2": float(S), "U": float(U), "C": float(C), "delta2": float(d2), "flip": float(flip),
            "a_star": float((U - C) / (U - 2 * C + S))}


def main():
    root, mirror, stageA, ld, rate_dir, out_json = (Path(a) for a in sys.argv[1:7])
    lab = load_frames(root, mirror, load_maps(root))
    video, frame, Yi = lab["video"], lab["frame"], lab["i"].astype(np.float64)
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}
    key_idx = {(v, int(f)): i for i, (v, f) in enumerate(zip(video, frame))}
    prev_idx = np.array([key_idx.get((v, int(f) - 1), -1) for v, f in zip(video, frame)])

    eg = pd.read_csv(stageA / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med", "d_mdisp"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame]))
    pick = lambda col: np.where(ix >= 0, eg[col].to_numpy(dtype=np.float64)[np.maximum(ix, 0)], np.nan)
    motion = {"total": pick("flow_med"), "homog1s": pick("d_mdisp"), "chain25": np.full(len(video), np.nan)}
    for f in sorted(rate_dir.glob("VID*.npz")):
        R = np.load(f)
        for k, c in zip(R["k"], R["cam25"]):
            i = key_idx.get((f.stem, int(k)))
            if i is not None:
                motion["chain25"][i] = float(c)

    # one pass over runs: test-frame scores, carried state, labels (independent of the stratifier)
    runs = {}
    for label, name in ENCODERS:
        acc = {k: [] for k in ("t", "P", "Qp")}
        for k in range(1, 6):
            _, vav, tev = split(k)
            va, te = np.isin(video, vav), np.isin(video, tev)
            for f in sorted(glob.glob(str(ld / f"logits_{name}_fold{k}_seed*.npz"))):
                z = np.load(f)
                P = 1.0 / (1.0 + np.exp(-z["i"].astype(np.float64)))
                a_opt = max((video_map(video[va], Yi[va], ema(P, np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                Q = ema(P, np.full(len(video), a_opt), seqs, tev)
                t_ix = np.where(te & (prev_idx >= 0))[0]
                acc["t"].append(t_ix); acc["P"].append(P[t_ix]); acc["Qp"].append(Q[prev_idx[t_ix]])
        runs[label] = {k: np.concatenate(v) for k, v in acc.items()}
        print(f"{label}: {len(acc['t'])} runs, {len(runs[label]['t'])} frame-run rows", flush=True)

    rng = np.random.default_rng(0)
    res = {"nboot": NBOOT, "stratifiers": {}}
    for sname, m in motion.items():
        ok = np.isfinite(m)
        edges = np.quantile(m[ok], [0.2, 0.4, 0.6, 0.8])
        qb = np.where(ok, np.searchsorted(edges, np.nan_to_num(m), side="right"), -1)
        spear = None
        if sname != "total":
            both = ok & np.isfinite(motion["total"])
            r1 = pd.Series(m[both]).rank().to_numpy(); r2 = pd.Series(motion["total"][both]).rank().to_numpy()
            spear = float(np.corrcoef(r1, r2)[0, 1])
        out = {"edges_px": edges.tolist(), "n_frames": int(ok.sum()), "n_videos": int(len(np.unique(video[ok]))),
               "spearman_with_total": spear, "encoders": {}}
        for label, R in runs.items():
            t = R["t"]; B = qb[t]; vids = video[t]
            Y, Yp = Yi[t], Yi[prev_idx[t]]
            rows = []
            for b in range(5):
                s = B == b
                r = stats(R["P"][s], R["Qp"][s], Y[s], Yp[s])
                r.update(quintile=b + 1, n=int(s.sum()), motion_med_px=float(np.median(m[t][s])))
                rows.append(r)
            # video bootstrap of Q5/Q1 ratios
            uv = np.unique(vids[B >= 0]); pos = {v: np.where(vids == v)[0] for v in uv}
            bs = {"sigma2": [], "delta2": [], "flip": [], "da": []}
            for _ in range(NBOOT):
                ii = np.concatenate([pos[v] for v in rng.choice(uv, len(uv))])
                Bb = B[ii]
                q1, q5 = ii[Bb == 0], ii[Bb == 4]
                s1 = stats(R["P"][q1], R["Qp"][q1], Y[q1], Yp[q1]); s5 = stats(R["P"][q5], R["Qp"][q5], Y[q5], Yp[q5])
                for key in ("sigma2", "delta2", "flip"):
                    bs[key].append(s5[key] / s1[key])
                bs["da"].append(s5["a_star"] - s1["a_star"])
            ci = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in bs.items()}
            q1, q5 = rows[0], rows[4]
            out["encoders"][label] = {"rows": rows, "ratio_q5_q1": {k: q5[k] / q1[k] for k in ("sigma2", "delta2", "flip", "U")},
                                      "delta_a_star": q5["a_star"] - q1["a_star"], "ci95": ci}
            print(f"[{sname}] {label}: sigma2 x{q5['sigma2']/q1['sigma2']:.2f} {np.round(ci['sigma2'],2)}  "
                  f"delta2 x{q5['delta2']/q1['delta2']:.2f} {np.round(ci['delta2'],2)}  flip x{q5['flip']/q1['flip']:.2f}  "
                  f"a* {q1['a_star']:.3f}->{q5['a_star']:.3f} (CI of change {np.round(ci['da'],3)})", flush=True)
        res["stratifiers"][sname] = out
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
