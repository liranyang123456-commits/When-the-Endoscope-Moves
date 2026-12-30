"""Findability of the still set on the P1-v2 evaluation grid (exact ground truth).

Everything in the identifiability argument depends on the still set R, so we
ask how findable it is, by IoU with the true still mask, per stillness ratio:
  trivial        every pixel declared still (IoU = still fraction by construction)
  learned        the stillness head of the trained StillNet variants
  oracle warp    |flow - (H_true(x) - x)| < tau     (camera warp known exactly)
  blind RANSAC   |flow - (H_ransac(x) - x)| < tau   (identity when its gate fails)
  learned warp   |flow - (H_learned(x) - x)| < tau  (the ego head of the same net)
Tau is a residual threshold in px at 320x240 (2 px = the "strictly static"
criterion of the real-data study, scaled).

Usage: python p1v2_stillmap.py <p1v2_dir> [tag]
Output: <p1v2_dir>/p1v2_stillmap<tag>.json, or p1v2_stillmap<tag>_raft.json with STILLMAP_FLOW=raft

Flow (env STILLMAP_FLOW): "farneback" (default, the v2 runs) or "raft" (RAFT-large, 12 updates, gray input, as in
stageA_raft.py). Farneback saturates near 20 px and cannot follow the camera on the RAFT-calibrated simulator v3
(diag/sim_flow_check.py: 0.18 of the true flow at 20-40 px), so v3 must use STILLMAP_FLOW=raft (2026-12-16).
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion import stillnet  # noqa: E402
from egomotion.stillnet import StillNet, off_to_pts, track  # noqa: E402

ALPHAS = (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.0)
TAUS = (1.0, 2.0, 3.0, 4.0)
NW = 10
HIMG, WIMG = stillnet.HIMG, stillnet.WIMG
CS = stillnet.CORNERS.astype(np.float32)
YY, XX = np.mgrid[0:HIMG, 0:WIMG].astype(np.float64)
_A = _B = _TRK = _OFF = _WARPS = None       # _WARPS: {name: (N,3,3) float64 or None rows}
_FLOW = None                                 # (N,H,W,2) float16 RAFT flows, precomputed before the worker pool
FLOW = os.environ.get("STILLMAP_FLOW", "farneback")
assert FLOW in ("farneback", "raft"), FLOW


def warp_disp(H):
    """Displacement field H(x) - x of a homography prev -> cur."""
    px = H[0, 0] * XX + H[0, 1] * YY + H[0, 2]
    py = H[1, 0] * XX + H[1, 1] * YY + H[1, 2]
    pz = H[2, 0] * XX + H[2, 1] * YY + H[2, 2]
    return px / pz - XX, py / pz - YY


def counts(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """[inter, union, n_pred, n_true] of a predicted and the true still mask."""
    return np.array([(pred & gt).sum(), (pred | gt).sum(), pred.sum(), gt.sum()], np.float64)


def residual_stats(flow, H, gt):
    dx, dy = warp_disp(H)
    res = np.hypot(flow[..., 0] - dx, flow[..., 1] - dy)
    return np.concatenate([counts(res < t, gt) for t in TAUS])


def blind_warp(g1, g2):
    """Classical sparse pipeline with its usual gate; None when it fails."""
    p0, p1 = track(g1, g2)
    if p0 is None or len(p0) < 8:
        return None
    H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if H is None or inl is None:
        return None
    return H if (int(inl.sum()) >= 20 and inl.sum() / len(p0) > 0.3) else None


def _one(i):
    g1 = cv2.cvtColor(_A[i], cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(_B[i], cv2.COLOR_RGB2GRAY)
    if _FLOW is None:
        flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    else:
        flow = _FLOW[i].astype(np.float32)
    gt = _TRK[i]
    Ho = cv2.getPerspectiveTransform(CS, off_to_pts(_OFF[i]).astype(np.float32)).astype(np.float64)
    Hb = blind_warp(g1, g2)
    cols = [residual_stats(flow, Ho, gt), residual_stats(flow, Hb if Hb is not None else np.eye(3), gt),
            np.array([float(Hb is not None)])]
    for name, W in _WARPS.items():
        H = W[i]
        cols.append(residual_stats(flow, H, gt) if H is not None else np.full(4 * len(TAUS), np.nan))
    return i, np.concatenate(cols)


def learned_nets(d: Path, tag: str):
    """Stillness masks and ego warps of every trained network."""
    dev = os.environ.get("STILLMAP_DEV", "cpu")          # "cuda" when the GPU is not shared
    masks, warps = {}, {}
    ck = d / "ckpt"
    if not ck.exists():
        return masks, warps
    torch.set_num_threads(max(1, NW))
    for f in sorted(ck.glob("*_s*.pt")):
        v, s = f.stem.rsplit("_s", 1)
        net = StillNet(mode=v).to(dev)
        net.load_state_dict(torch.load(f, map_location=dev))
        net.eval()
        M = np.zeros((len(_OFF), HIMG, WIMG), bool)
        W = np.zeros((len(_OFF), 3, 3), np.float64)
        with torch.no_grad():
            for i in range(0, len(_OFF), 32):
                x = np.concatenate([_A[i:i + 32], _B[i:i + 32]], 3).astype(np.float32) / 255.0
                m, p = net(torch.from_numpy(x.transpose(0, 3, 1, 2)).to(dev))
                M[i:i + 32] = m.cpu().numpy() > 0.5
                for k in range(len(p)):
                    W[i + k] = cv2.getPerspectiveTransform(CS, off_to_pts(p[k].cpu().numpy()).astype(np.float32))
        if v in ("full", "guided", "still"):
            masks[f.stem] = M
        if v != "still":
            warps[f.stem] = W
        print(f"  net {f.stem}: mask {'yes' if f.stem in masks else 'no '}, warp {'yes' if f.stem in warps else 'no '}",
              flush=True)
    return masks, warps


def agg(stat, idx):
    s = stat[idx]
    inter, union, pred, true = s.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = s[:, 0] / np.maximum(s[:, 1], 1)
    return {"iou": float(inter / max(union, 1.0)), "iou_pair_mean": float(per.mean()),
            "precision": float(inter / max(pred, 1.0)), "recall": float(inter / max(true, 1.0))}


def main(d: Path, tag: str = ""):
    global _A, _B, _TRK, _OFF, _WARPS, _FLOW
    g = np.load(d / f"grid{tag}.npz")
    _A, _B, _TRK, _OFF, META = g["A"], g["B"], g["TRACK"].astype(bool), g["OFF"], g["META"]
    N = len(_OFF)
    t0 = time.time()
    masks, _WARPS = learned_nets(d, tag)
    if FLOW == "raft":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from stageA_raft import raft_batch
        _FLOW = np.zeros((N, HIMG, WIMG, 2), np.float16)
        for i in range(0, N, 32):
            g1 = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in _A[i:i + 32]]
            g2 = [cv2.cvtColor(b, cv2.COLOR_RGB2GRAY) for b in _B[i:i + 32]]
            for k, f in enumerate(raft_batch(g1, g2)):
                _FLOW[i + k] = f.astype(np.float16)
        print(f"RAFT flows for {N} pairs ({time.time()-t0:.0f}s)", flush=True)
    nw, nt = len(_WARPS), len(TAUS)
    R = np.zeros((N, 2 * nt * 4 + 1 + nw * nt * 4))
    # the arrays are inherited by fork; without fork use threads (OpenCV and NumPy release the GIL)
    with (ThreadPool if os.name == "nt" else Pool)(NW) as pool:
        for i, row in pool.imap_unordered(_one, range(N), chunksize=16):
            R[i] = row
    print(f"residuals computed ({time.time()-t0:.0f}s)", flush=True)
    full = np.full((N, HIMG, WIMG), True)
    still = _TRK.sum((1, 2)).astype(np.float64)
    stats = {"trivial (all still)": np.stack([still, np.full(N, HIMG * WIMG, float), np.full(N, HIMG * WIMG, float), still], 1)}
    for j, name in enumerate(("oracle warp", "blind RANSAC")):
        for ti, t in enumerate(TAUS):
            k = (j * nt + ti) * 4
            stats[f"{name} @{t:g}px"] = R[:, k:k + 4]
    for w, wname in enumerate(_WARPS):
        for ti, t in enumerate(TAUS):
            k = 2 * nt * 4 + 1 + (w * nt + ti) * 4
            stats[f"learned warp {wname} @{t:g}px"] = R[:, k:k + 4]
    for mname, M in masks.items():
        stats[f"learned mask {mname}"] = np.stack([counts(M[i], _TRK[i]) for i in range(N)])
    blind_ok = R[:, 2 * nt * 4].astype(bool)
    res = {"n": int(N), "taus": list(TAUS), "blind_ok_rate": float(blind_ok.mean()), "by_alpha": {}}
    groups = [("all", np.arange(N))] + [(f"{ALPHAS[a]:g}", np.where(META[:, 0] == a)[0]) for a in range(len(ALPHAS))]
    for gname, idx in groups:
        res["by_alpha"][gname] = {"n": int(len(idx)), **{k: agg(v, idx) for k, v in stats.items()}}
    out = d / f"p1v2_stillmap{tag}{'_raft' if FLOW == 'raft' else ''}.json"
    res["flow"] = FLOW
    out.write_text(json.dumps(res, indent=1))

    # ---------------------------------------------------------------- report
    def row_of(idx):
        still_frac = float(_TRK[idx].mean())
        cells = [f"still {still_frac:.3f}"]
        for k in stats:
            cells.append(f"{agg(stats[k], idx)['iou']:.3f}")
        return still_frac, cells
    print(f"\n=== still-set findability{tag}: IoU with the true still mask (micro) ===")
    for gname, idx in groups:
        sf, cells = row_of(idx)
        print(f"alpha {gname:>4} (still frac {sf:.3f}): " + " | ".join(f"{c}" for c in cells[1:]))
    print("columns: " + " | ".join(stats.keys()))
    for gname in ("1", "0.4", "0.3", "0.2"):
        if gname in res["by_alpha"]:
            r = res["by_alpha"][gname]
            print(f"precision/recall at alpha={gname}: " + "  ".join(
                f"{k}: {v['precision']:.2f}/{v['recall']:.2f}" for k, v in r.items() if k.startswith(("oracle", "blind", "learned mask full_s0"))))
    print(f"wrote {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
