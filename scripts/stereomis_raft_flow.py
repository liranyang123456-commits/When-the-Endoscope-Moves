"""Chained-RAFT homographies for the StereoMIS 5-s trajectory benchmark (reviewer R1-M5).

The RAFT route is dense_homography_draws (ego_estimator) with the Farneback flow replaced by
RAFT-large (torchvision, 12 updates, fp16) at the same 240-px work resolution: same aperture
masks, 8-px lattice, RANSAC threshold 1 work px, N_DRAWS shuffled draws seeded by the first
frame index. Only the flow runs on the GPU; the rest runs locally, so the windows and frames are
exactly those of stereomis_trajectory.py.

  1. export <frames_dir>            (local)  work-res gray frames + aperture masks + the 20-Hz and
                                             1-s keyframe pairs of every window; checks on the first
                                             pairs of each sequence that the fit below, given
                                             Farneback flow, reproduces dense_homography_draws.
  2. flow <frames_dir> <flow_dir>   (GPU)    RAFT lattice flow for every pair (self-contained: only
                                             numpy, torch, torchvision; RAFT_WEIGHTS env = raft_large.pth)
  3. fit <frames_dir> <flow_dir> <H_dir>   (local)  H_<seq>.npz {pairs (P,2), H (P,N_DRAWS,3,3), NaN = rejected}

Then: python scripts/stereomis_trajectory.py <out_dir> --raft <H_dir>
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

WORK_H, STEP, THRESH = 240, 8, 1.0
FB = (0.5, 3, 21, 3, 5, 1.2, 0)


def lattice(rw):
    return np.mgrid[STEP // 2:WORK_H:STEP, STEP // 2:rw:STEP]


# ---------------------------------------------------------------- 1. export (local)
def _export_one(args):
    seq, out = args
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stereomis_trajectory as T
    from egomotion.ego_estimator import aperture_mask
    ctx = T.prepare_sequence(seq)
    if ctx is None:
        return seq, 0, 0, "no windows"
    fdict, windows = ctx["fdict"], ctx["windows"]
    pairs = set()
    for _, pts in windows:
        if not all(p in fdict for p in pts):
            continue
        n_steps = len(pts) - 1
        kf_idx = [0]
        while kf_idx[-1] < n_steps:
            kf_idx.append(min(n_steps, kf_idx[-1] + int(round(T.STEP_HZ))))
        kf = [pts[i] for i in kf_idx]
        pairs.update(zip(pts[:-1], pts[1:]))
        pairs.update(zip(kf[:-1], kf[1:]))
    pairs = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    idx = np.array(sorted(set(pairs.ravel().tolist())), dtype=np.int64)
    h, w = fdict[int(idx[0])].shape[:2]
    rw = int(round(w * WORK_H / h))
    work = np.stack([cv2.resize(fdict[int(i)], (rw, WORK_H), interpolation=cv2.INTER_AREA) for i in idx])
    valid = np.stack([cv2.resize(aperture_mask(fdict[int(i)]), (rw, WORK_H), interpolation=cv2.INTER_NEAREST) > 0
                      for i in idx])
    np.savez_compressed(out / f"frames_{seq}.npz", idx=idx, work=work, valid=valid, pairs=pairs,
                        hw=np.array([h, w]))
    # self-check: the lattice fit of stage 3 on Farneback flow == dense_homography_draws
    pos = {int(i): k for k, i in enumerate(idx)}
    worst = 0.0
    for u, v in pairs[:6]:
        a, b = work[pos[int(u)]], work[pos[int(v)]]
        fv = cv2.calcOpticalFlowFarneback(a, b, None, *FB)
        yy, xx = lattice(rw)
        mine = fit_pair(fv[yy, xx], valid[pos[int(u)]] & valid[pos[int(v)]], int(u), T.N_DRAWS, (h, w))
        ref = T.dense_draws(fdict[int(u)], fdict[int(v)], int(u))
        for m, r in zip(mine, ref):
            if (m is None) != (r is None):
                worst = np.inf
            elif m is not None:
                worst = max(worst, float(np.abs(m - r).max()))
    return seq, len(idx), len(pairs), f"selftest max|dH|={worst:.2e}"


def stage_export(out: Path):
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stereomis_trajectory as T
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=5) as ex:
        for seq, nf, npairs, note in ex.map(_export_one, [(s, out) for s in T.SEQS]):
            print(f"{seq:5s}: {nf} frames, {npairs} pairs, {note} [{time.time() - t0:.0f}s]", flush=True)


# ---------------------------------------------------------------- 2. flow (GPU server)
def stage_flow(fdir: Path, out: Path, bs: int = 16):
    import torch
    from torchvision.models.optical_flow import raft_large
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = raft_large(weights=None)
    m.load_state_dict(torch.load(os.environ.get("RAFT_WEIGHTS", "/data/egomotion/data/pretrained/raft_large.pth"),
                                 map_location="cpu"))
    m = m.to(dev).eval()
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(fdir.glob("frames_*.npz")):
        seq = f.stem[len("frames_"):]
        dst = out / f"flow_{seq}.npz"
        if dst.exists():
            print(f"{seq}: exists, skipped", flush=True)
            continue
        Z = np.load(f)
        idx, work, pairs = Z["idx"], Z["work"], Z["pairs"]
        pos = {int(i): k for k, i in enumerate(idx)}
        h, rw = work.shape[1:]
        H8, W8 = (h + 7) // 8 * 8, (rw + 7) // 8 * 8
        yy, xx = lattice(rw)
        res = np.zeros((len(pairs),) + yy.shape + (2,), np.float32)
        t0 = time.time()

        def t(ks):
            x = np.stack([np.pad(work[k], ((0, H8 - h), (0, W8 - rw)), mode="edge") for k in ks])
            x = torch.from_numpy(x).to(dev).float().div_(255.0).mul_(2).sub_(1)
            return x[:, None].expand(-1, 3, -1, -1).contiguous()
        with torch.no_grad():
            for s0 in range(0, len(pairs), bs):
                P = pairs[s0:s0 + bs]
                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    fl = m(t([pos[int(u)] for u, _ in P]), t([pos[int(v)] for _, v in P]), num_flow_updates=12)[-1]
                fl = fl.float().permute(0, 2, 3, 1).cpu().numpy()[:, :h, :rw]
                res[s0:s0 + len(P)] = fl[:, yy, xx]
        np.savez_compressed(dst, pairs=pairs, flow=res)
        print(f"{seq}: {len(pairs)} pairs in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 3. fit (local)
def fit_pair(flat, valid, seed, n_draws, hw):
    """dense_homography_draws after its flow call; flat = flow sampled on the lattice (work px)."""
    import cv2
    h, w = hw
    s = WORK_H / h
    rw = valid.shape[1]
    if valid.sum() < 200:
        return [None] * n_draws
    yy, xx = lattice(rw)
    ok = valid[yy.ravel(), xx.ravel()]
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + flat.reshape(-1, 2)[ok].astype(np.float64)
    if len(p0) < 20:
        return [None] * n_draws
    S = np.diag([1.0 / s, 1.0 / s, 1.0])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        o = rng.permutation(len(p0))
        H, _ = cv2.findHomography(p0[o], p1[o], cv2.RANSAC, THRESH, maxIters=3000, confidence=0.995)
        out.append(S @ H @ np.linalg.inv(S) if H is not None and np.isfinite(H).all() else None)
    return out


def _fit_one(args):
    seq, fdir, ldir, out = args
    import cv2
    cv2.setNumThreads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stereomis_trajectory as T
    F, L = np.load(fdir / f"frames_{seq}.npz"), np.load(ldir / f"flow_{seq}.npz")
    assert (F["pairs"] == L["pairs"]).all()
    pos = {int(i): k for k, i in enumerate(F["idx"])}
    valid, hw = F["valid"], tuple(int(x) for x in F["hw"])
    Hs = np.full((len(L["pairs"]), T.N_DRAWS, 3, 3), np.nan)
    for p, ((u, v), flat) in enumerate(zip(L["pairs"], L["flow"])):
        for k, H in enumerate(fit_pair(flat, valid[pos[int(u)]] & valid[pos[int(v)]], int(u), T.N_DRAWS, hw)):
            if H is not None:
                Hs[p, k] = H
    np.savez_compressed(out / f"H_{seq}.npz", pairs=L["pairs"], H=Hs)
    return seq, len(Hs), float(np.isfinite(Hs[:, :, 0, 0]).mean())


def stage_fit(fdir: Path, ldir: Path, out: Path):
    from concurrent.futures import ProcessPoolExecutor
    out.mkdir(parents=True, exist_ok=True)
    seqs = [f.stem[len("flow_"):] for f in sorted(ldir.glob("flow_*.npz"))]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for seq, n, acc in ex.map(_fit_one, [(s, fdir, ldir, out) for s in seqs]):
            print(f"{seq:5s}: {n} pairs, accepted draws {acc:.3f}", flush=True)


if __name__ == "__main__":
    cmd, a = sys.argv[1], [Path(x) for x in sys.argv[2:]]
    {"export": lambda: stage_export(a[0]), "flow": lambda: stage_flow(a[0], a[1]),
     "fit": lambda: stage_fit(a[0], a[1], a[2])}[cmd]()
