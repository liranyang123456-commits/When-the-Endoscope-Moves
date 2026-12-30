"""Proposition 3 without Assumption A (reviewer R1-M1).

The one-step error of q_t = (1-a) q_{t-1} + a p_t, with p_t = y_t + e_t, is
    q_t - y_t = (1-a) D_t + a e_t,   D_t = q_{t-1} - y_t,
so the exact one-step MSE is
    J(a) = (1-a)^2 U + 2a(1-a) C + a^2 S,
    U = E[D^2],  C = E[D e],  S = sigma^2 = E[e^2],
with the minimizer a* = (U - C) / (U - 2C + S)  (denominator = E[(q_{t-1}-p_t)^2] > 0).
Assumption A replaced U by V + delta^2 and C by 0. This script measures U, C, the
transition cross term K = E[(q_{t-1}-y_{t-1})(y_{t-1}-y_t)] (U = V + delta^2 + 2K, K <= 0
for q in [0,1], y in {0,1}), and both gains per RAFT motion quintile, for the same 25
single-encoder runs and the same validation-tuned constant EMA as Table VII.

Usage (local, CPU):
  python -I scripts/prop3_exact.py <cholect50_root> <mirror_dir> <stageA_raft_dir> <logits_dir> <out_json>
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


def main():
    root, mirror, stageA, ld, out_json = (Path(a) for a in sys.argv[1:6])
    lab = load_frames(root, mirror, load_maps(root))
    video, frame, Yi = lab["video"], lab["frame"], lab["i"].astype(np.float64)
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}
    key_idx = {(v, int(f)): i for i, (v, f) in enumerate(zip(video, frame))}
    prev_idx = np.array([key_idx.get((v, int(f) - 1), -1) for v, f in zip(video, frame)])

    eg = pd.read_csv(stageA / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame]))
    m = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    edges = np.array(json.loads((ld / "bins_raft.json").read_text())["edges"])
    qbin = np.where(np.isfinite(m), np.searchsorted(edges, np.nan_to_num(m), side="right"), -1)

    out = {}
    for label, name in (("resnet50_15runs", "resnet50"), ("convnext_tiny_5runs", "convnext_tiny"), ("swin_t_5runs", "swin_t")):
        acc = {k: [] for k in ("P", "Qp", "Y", "Yp", "B")}
        gains = []
        for k in range(1, 6):
            _, vav, tev = split(k)
            va, te = np.isin(video, vav), np.isin(video, tev)
            for f in sorted(glob.glob(str(ld / f"logits_{name}_fold{k}_seed*.npz"))):
                z = np.load(f)
                P = 1.0 / (1.0 + np.exp(-z["i"].astype(np.float64)))
                a_opt = max((video_map(video[va], Yi[va], ema(P, np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                gains.append(a_opt)
                Q = ema(P, np.full(len(video), a_opt), seqs, tev)
                t_ix = np.where(te & (prev_idx >= 0))[0]
                p_ix = prev_idx[t_ix]
                acc["P"].append(P[t_ix]); acc["Qp"].append(Q[p_ix]); acc["Y"].append(Yi[t_ix])
                acc["Yp"].append(Yi[p_ix]); acc["B"].append(qbin[t_ix])
        P, Qp, Y, Yp, B = (np.concatenate(acc[k]) for k in ("P", "Qp", "Y", "Yp", "B"))
        rows = []
        for b in range(5):
            s = B == b
            e, D = P[s] - Y[s], Qp[s] - Y[s]
            S, U, C = float((e ** 2).mean()), float((D ** 2).mean()), float((D * e).mean())
            V = float(((Qp[s] - Yp[s]) ** 2).mean())
            d2 = float(((Y[s] - Yp[s]) ** 2).mean())
            K = float(((Qp[s] - Yp[s]) * (Yp[s] - Y[s])).mean())
            a_A = (V + d2) / (V + d2 + S)
            a_x = (U - C) / (U - 2 * C + S)
            grid = np.linspace(0, 1, 1001)
            J = (1 - grid) ** 2 * U + 2 * grid * (1 - grid) * C + grid ** 2 * S
            rows.append({"quintile": b + 1, "n": int(s.sum()), "sigma2": S, "delta2": d2, "V": V, "K": K, "U": U, "C": C,
                         "a_star_assumptionA": a_A, "a_star_exact": a_x, "a_star_grid": float(grid[J.argmin()]),
                         "J_exact_at_a_star": float(J.min())})
        out[label] = {"constant_ema_gains": gains, "rows": rows}
        print(f"== {label}  (validation EMA gains {sorted(set(gains))})")
        for r in rows:
            print(f"Q{r['quintile']}: s2={r['sigma2']:.4f} d2={r['delta2']:.4f} V={r['V']:.4f} K={r['K']:+.4f} "
                  f"U={r['U']:.4f} C={r['C']:+.4f} a*A={r['a_star_assumptionA']:.3f} a*exact={r['a_star_exact']:.3f}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
