"""Model-class and noise-floor checks of the Stage-A coherence shares, with RAFT flow.

Same design as model_check.py (Farneback), with the flow replaced by RAFT-large
at the Stage-A work resolution (stageA_raft.work / raft_batch). On pairs sampled
across all videos (endoscope view, instrument in view) it reports the share of
flow-lattice points explained by a similarity (4 DOF), affine (6 DOF) and
homography (8 DOF) at 1/2/3 work-px (2/4/6 px at 480-px height). On near-static
pairs it reports the flow noise floor: a frame against itself and against an
independently noised copy of itself (Gaussian, sigma = 2 grey levels).

Usage: python model_check_raft.py <cholect50_root> <ego_metrics_raft.csv> <out_json> [n_pairs=2000]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stageA_raft as sa  # noqa: E402

TOL = (1.0, 2.0, 3.0)


def lattice_fits(fv, valid, s):
    rw = valid.shape[1]
    yy, xx = np.mgrid[sa.STEP // 2:sa.WORK_H:sa.STEP, sa.STEP // 2:rw:sa.STEP]
    ok = valid[yy.ravel(), xx.ravel()] > 0
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    vm = valid.astype(bool)
    r = {"mag_med": float(np.median(np.hypot(fv[..., 0], fv[..., 1])[vm]) / s), "n": int(len(p0))}
    if len(p0) < 20:
        return None
    for th in TOL:
        fits = {
            "sim": cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=th,
                                               maxIters=3000, confidence=0.995)[1],
            "aff": cv2.estimateAffine2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=th,
                                        maxIters=3000, confidence=0.995)[1],
            "hom": cv2.findHomography(p0, p1, cv2.RANSAC, th, maxIters=3000, confidence=0.995)[1],
        }
        for name, inl in fits.items():
            r[f"{name}@{th:g}"] = float(inl.mean()) if inl is not None else 0.0
    return r


def main():
    root, ego_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    ego = pd.read_csv(ego_csv)
    v2 = pd.read_csv("/data/egomotion/results/cholect50_stageA_v2/ego_metrics_v2.csv", usecols=["video", "frame", "n_inst"])
    ego = ego.merge(v2, on=["video", "frame"], how="left")
    real = ego[(ego.valid_frac > 0.3) & (ego.n_inst > 0)].sample(n, random_state=0)
    stat = ego[(ego.valid_frac > 0.3) & (ego.flow_med < 0.5)]
    stat = stat.sample(min(400, len(stat)), random_state=1)
    jobs = [(v, int(f), "real") for v, f in zip(real.video, real.frame)]
    jobs += [(v, int(f), "self") for v, f in zip(stat.video, stat.frame)]
    jobs += [(v, int(f), "self_noise") for v, f in zip(stat.video, stat.frame)]
    rows = []
    for j0 in range(0, len(jobs), 16):
        W, kinds = [], []
        for vid, f, kind in jobs[j0:j0 + 16]:
            # ego_metrics row "frame" f = 1-based index of the pair's second file (stageA_raft: frame = i + 1),
            # so the pair is files f-2 -> f-1, as in model_check.py
            cur = sa.read480(root / "data" / vid / f"{f - 1:06d}.png") if f >= 2 else None
            prev = sa.read480(root / "data" / vid / f"{f - 2:06d}.png") if f >= 2 else None
            if cur is None or prev is None or cur.shape != prev.shape:
                continue
            if kind != "real":
                prev = cur.copy()
                if kind == "self_noise":
                    rng = np.random.default_rng(f)
                    prev = np.clip(prev.astype(np.float32) + rng.normal(0, 2.0, prev.shape), 0, 255).astype(np.uint8)
                    cur = np.clip(cur.astype(np.float32) + rng.normal(0, 2.0, cur.shape), 0, 255).astype(np.uint8)
            W.append(sa.work(prev, cur))
            kinds.append(kind)
        if not W:
            continue
        fvs = [None] * len(W)
        for shp in {w[0].shape for w in W}:                 # RAFT batches need one frame size (1080p videos differ)
            ix = [k for k, w in enumerate(W) if w[0].shape == shp]
            for k, fv in zip(ix, sa.raft_batch([W[k][0] for k in ix], [W[k][1] for k in ix])):
                fvs[k] = fv
        for w, fv, kind in zip(W, fvs, kinds):
            if w[2].sum() < 200:
                continue
            r = lattice_fits(fv, w[2], w[3])
            if r is not None:
                rows.append(dict(r, kind=kind))
    d = pd.DataFrame(rows)
    res = {"n_pairs": int(len(ego)), "flow": "RAFT-large, 240-px work height"}
    for kind, g in d.groupby("kind"):
        v = {"n": int(len(g)), "mag_med": {f"p{p}": float(np.percentile(g.mag_med, p)) for p in (25, 50, 75, 90)}}
        for c in [c for c in g.columns if "@" in c]:
            v[c] = {"mean": float(g[c].mean()), "p50": float(g[c].median()), "p90": float(g[c].quantile(0.9))}
        v["share_hom2_ge_0.5"] = float((g["hom@2"] >= 0.5).mean())
        res[kind] = v
        print(kind, "n", v["n"], "mag_med", v["mag_med"], " ".join(f"{c}={v[c]['p50']:.3f}" for c in v if "@" in c),
              flush=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
