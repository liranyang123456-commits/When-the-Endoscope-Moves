"""Blur share of the instrument-AP loss in the most moving quintile, by mixture deconvolution.

Input: blur_equiv.csv (diag/blur_equiv.py): per-frame sharpness s0 of bottom- and top-motion-quintile frames,
relative sharpness rel = s0 / median s0 of the bottom-quintile frames of the same video, and, for bottom-quintile
frames, sharpness after a synthetic blur of length L (columns sL).

Model: a top-quintile frame is a bottom-quintile-like frame (content factor = its rel) blurred by L with
probability pi_L, L in {0, 1, 2, 3, 4, 6, 8, 12, 24}. The blurred relative sharpness of bottom frame i is
rel_i * sL_i / s0_i. pi is fitted by non-negative least squares on the empirical CDF of rel at 200 thresholds,
with sum(pi) = 1 as a heavily weighted row. The AP cost of blur is sum_L pi_L * cost(L), cost from the dose
response of sim_blur.json (every frame blurred at L). Bootstrap over videos (500 resamples) for an interval.

Assumption: moving frames have the content (texture) distribution of still frames of the same video. Content that
is less textured in moving frames is attributed to blur and inflates the estimate.

usage: blur_mixture.py <blur_equiv.csv> <sim_blur.json> [out.json]
"""
import json
import sys

import numpy as np
import pandas as pd

LV = (0, 1, 2, 3, 4, 6, 8, 12, 24)


def nnls(A, b, tol=1e-10, max_iter=500):
    """Lawson-Hanson non-negative least squares (numpy only)."""
    m, n = A.shape
    x = np.zeros(n)
    P = np.zeros(n, bool)
    w = A.T @ (b - A @ x)
    it = 0
    while (~P).any() and w[~P].max() > tol and it < max_iter:
        it += 1
        j = np.where(~P)[0][np.argmax(w[~P])]
        P[j] = True
        while True:
            z = np.zeros(n)
            z[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if (z[P] > tol).all():
                break
            neg = P & (z <= tol)
            alpha = np.min(x[neg] / (x[neg] - z[neg]))
            x = x + alpha * (z - x)
            P &= x > tol
        x = z
        w = A.T @ (b - A @ x)
    return x, float(np.linalg.norm(A @ x - b))


def fit(lo, hi, thr):
    cols = []
    for L in LV:
        r = lo.rel.to_numpy() * (1.0 if L == 0 else lo[f"s{L}"].to_numpy() / lo.s0.to_numpy())
        r = r[np.isfinite(r)]
        cols.append((r[:, None] <= thr[None, :]).mean(0))
    A = np.stack(cols, 1)
    b = (hi.rel.to_numpy()[:, None] <= thr[None, :]).mean(0)
    w = 50.0
    A2 = np.vstack([A, w * np.ones((1, len(LV)))])
    b2 = np.concatenate([b, [w]])
    pi, _ = nnls(A2, b2)
    resid = float(np.abs(A @ pi - b).max())
    return pi, resid


def main():
    t = pd.read_csv(sys.argv[1])
    sim = json.load(open(sys.argv[2]))
    folds = sorted(sim)
    levels = sorted(sim[folds[0]]["dose"], key=int)
    dose = np.array([[sim[f]["dose"][L]["i"] for L in levels] for f in folds]).mean(0) * 100
    Ls = np.array([int(L) for L in levels], float)
    cost = np.array([dose[0] - np.interp(L, Ls, dose) for L in LV])
    t = t[np.isfinite(t.rel)]
    lo_all, hi_all = t[t.q == 0], t[t.q == 4]
    thr = np.exp(np.linspace(np.log(0.03), np.log(3.0), 200))
    pi, resid = fit(lo_all, hi_all, thr)
    # null check: the bottom quintile against itself (split videos in halves) should give pi_0 close to 1
    vids = np.array(sorted(t.video.unique()))
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(500):
        vs = rng.choice(vids, len(vids), replace=True)
        lo = pd.concat([lo_all[lo_all.video == v] for v in vs])
        hi = pd.concat([hi_all[hi_all.video == v] for v in vs])
        p, _ = fit(lo, hi, thr)
        boot.append(float(p @ cost))
    half = rng.permutation(vids)
    a, b = half[: len(vids) // 2], half[len(vids) // 2:]
    p_null, _ = fit(lo_all[lo_all.video.isin(a)], lo_all[lo_all.video.isin(b)], thr)
    out = {"pi": dict(zip(map(str, LV), np.round(pi, 4).tolist())), "max_cdf_residual": round(resid, 4),
           "cost_per_level": dict(zip(map(str, LV), np.round(cost, 2).tolist())),
           "blur_cost_ap_points": round(float(pi @ cost), 2),
           "bootstrap_95": [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)],
           "share_blurred_ge1px": round(float(pi[1:].sum()), 3),
           "share_blurred_ge3px": round(float(pi[3:].sum()), 3),
           "null_low_vs_low": {"pi0": round(float(p_null[0]), 3), "cost": round(float(p_null @ cost), 2)}}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
