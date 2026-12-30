"""Model-class and noise-floor checks for the Stage-A v2 coherence shares.

If one global motion explained the view but a homography were too rigid, a
more flexible model class would raise the coherent share. On pairs sampled
across all videos (restricted to the endoscope view) this reports the share of
flow-lattice points explained by a fitted similarity (4 DOF), affine (6 DOF)
and homography (8 DOF) at three tolerances. On near-static pairs it reports
the flow noise floor: the frame against itself and against an independently
noised copy of itself (static scene, sensor-like noise).

Usage: python model_check.py <cholect50_root> <out_json> [n_pairs=2000] [workers=10]
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/egomotion/code/src")
from egomotion.ego_estimator import aperture_mask, resize_to_height  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 10
TOL = (1.0, 2.0, 3.0)                 # px at 240-px working height = 2/4/6 px at 480


def _load(vid, i):
    g = cv2.imread(str(ROOT / "data" / vid / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(resize_to_height(g), (427, 240), interpolation=cv2.INTER_AREA)


def one(args):
    vid, i, kind = args
    cv2.setNumThreads(1)
    a = _load(vid, i)
    b = _load(vid, i + 1) if kind == "real" else a.copy()
    va = aperture_mask(a)
    vb = aperture_mask(b) if kind == "real" else va
    valid = ((va > 0) & (vb > 0)).astype(np.uint8)
    if valid.sum() < 200:
        return None
    if kind == "self_noise":
        rng = np.random.default_rng(i)
        b = np.clip(b.astype(np.float32) + rng.normal(0, 2.0, b.shape), 0, 255).astype(np.uint8)
        a = np.clip(a.astype(np.float32) + rng.normal(0, 2.0, a.shape), 0, 255).astype(np.uint8)
    fv = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    mag = np.hypot(fv[..., 0], fv[..., 1])[valid.astype(bool)] * 2.0      # px at 480-px height
    yy, xx = np.mgrid[4:240:8, 4:427:8]
    ok = valid[yy.ravel(), xx.ravel()] > 0
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    r = {"mag_med": float(np.median(mag)), "n": int(len(p0))}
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


if __name__ == "__main__":
    ego = pd.read_csv(Path("/data/egomotion/results/cholect50_stageA_v2/ego_metrics_v2.csv"))
    real = ego[(ego.valid_frac > 0.3) & (ego.n_inst > 0)].sample(N, random_state=0)
    stat = ego[(ego.valid_frac > 0.3) & (ego.flow_med < 0.5)]
    stat = stat.sample(min(400, len(stat)), random_state=1)
    jobs = [(v, int(f) - 2, "real") for v, f in zip(real.video, real.frame)]
    jobs += [(v, int(f) - 2, "self") for v, f in zip(stat.video, stat.frame)]
    jobs += [(v, int(f) - 2, "self_noise") for v, f in zip(stat.video, stat.frame)]
    with Pool(WORKERS) as pool:
        res = [dict(r, kind=j[2]) for j, r in zip(jobs, pool.imap(one, jobs, chunksize=8))
               if r is not None]
    d = pd.DataFrame(res)
    out = {"n_static_pairs_in_stageA(flow_med<0.5)": int((ego.flow_med < 0.5).sum()),
           "n_pairs": int(len(ego))}
    for kind, g in d.groupby("kind"):
        v = {"n": int(len(g)), "mag_med": {f"p{p}": float(np.percentile(g.mag_med, p)) for p in (25, 50, 75, 90)}}
        for c in [c for c in g.columns if "@" in c]:
            v[c] = {"mean": float(g[c].mean()), "p50": float(g[c].median()),
                    "p90": float(g[c].quantile(0.9))}
        v["share_hom2_ge_0.5"] = float((g["hom@2"] >= 0.5).mean())
        out[kind] = v
        print(kind, "n", v["n"], "mag_med", v["mag_med"],
              " ".join(f"{c}={v[c]['p50']:.3f}" for c in v if "@" in c), flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)
