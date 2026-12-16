"""Does the Stage-A measurement depend on the optical-flow method?

Recomputes the dense-fit statistics of Sec. 3 (``dense_fit``: global
homography by RANSAC on a flow lattice inside the eroded aperture; coherent
shares c2/c4/c6, residual after the best warp, flow quantiles, static share)
with Farneback (the paper's method) and with RAFT-large (torchvision,
weights raft_large_C_T_SKHT_V2), on the SAME frame pairs.

Usage (server, GPU):
  python flow_check.py cholect50 <cholect50_root> <stageA_csv> <out_dir> [n_pairs=600] [seed=0]
  python flow_check.py frames <pairs_npz> <out_dir>
    pairs_npz: arrays a, b (N, H, W) uint8 grey frames at 480-px height and
    optional arrays named meta_* copied into the output (for StereoMIS pairs
    exported on the local machine).
Outputs <out_dir>/flowcheck_<tag>.csv with one row per pair and both methods.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion.ego_estimator import aperture_mask, resize_to_height  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)            # container cgroup has 11 cores; torch defaults to the host count
cv2.setNumThreads(4)
torch.backends.cudnn.benchmark = True
WORK_H, STEP = 240, 8
_RAFT = None


def raft():
    global _RAFT
    if _RAFT is None:
        from torchvision.models.optical_flow import raft_large
        m = raft_large(weights=None)
        m.load_state_dict(torch.load("/data/egomotion/data/pretrained/raft_large.pth", map_location="cpu"))
        _RAFT = m.to(DEV).eval()
    return _RAFT


@torch.no_grad()
def raft_flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return raft_flow_batch([a], [b])[0]


@torch.no_grad()
def raft_flow_batch(As, Bs, iters: int = 12) -> list:
    """RAFT flow a->b for a list of grey uint8 frames of one size (padded to multiples of 8)."""
    h, w = As[0].shape
    H8, W8 = (h + 7) // 8 * 8, (w + 7) // 8 * 8

    def t(xs):
        x = np.stack([np.pad(x, ((0, H8 - h), (0, W8 - w)), mode="edge") for x in xs])
        x = torch.from_numpy(x).to(DEV).float().div_(255.0).mul_(2).sub_(1)
        return x[:, None].expand(-1, 3, -1, -1).contiguous()
    with torch.autocast("cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
        fl = raft()(t(As), t(Bs), num_flow_updates=iters)[-1]
    fl = fl.float().permute(0, 2, 3, 1).cpu().numpy()
    return [f[:h, :w].astype(np.float32) for f in fl]


def farneback(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)


def stats(fv: np.ndarray, valid: np.ndarray, s: float) -> dict:
    """Same quantities and thresholds as ego_estimator.dense_fit (tight fit, 1 px at work res)."""
    mag = np.hypot(fv[..., 0], fv[..., 1]) / s
    vm = valid.astype(bool)
    out = {"flow_med": float(np.median(mag[vm])), "flow_p90": float(np.percentile(mag[vm], 90)),
           "static2": float((mag[vm] < 2.0).mean())}
    h, w = valid.shape
    yy, xx = np.mgrid[STEP // 2:h:STEP, STEP // 2:w:STEP]
    ok = valid[yy.ravel(), xx.ravel()] > 0
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    if len(p0) < 20:
        return {**out, "c2": np.nan, "c4": np.nan, "c6": np.nan, "res_med": np.nan, "disp": np.nan}
    Hs, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 1.0, maxIters=3000, confidence=0.995)
    if Hs is None:
        return {**out, "c2": np.nan, "c4": np.nan, "c6": np.nan, "res_med": np.nan, "disp": np.nan}
    pr = cv2.perspectiveTransform(p0[None], Hs)[0]
    # dense_fit compares (d * s) <= (t * s), i.e. the work-resolution distance against t work px;
    # t = 1, 2, 3 work px = 2, 4, 6 px at 480-px height (the paper's c2, c4, c6)
    dwork = np.linalg.norm(pr - p1, axis=1)
    for t, key in ((1.0, "c2"), (2.0, "c4"), (3.0, "c6")):
        out[key] = float((dwork <= t).mean())
    gy, gx = np.mgrid[0:h, 0:w]
    ph = np.stack([gx, gy, np.ones_like(gx)], -1).astype(np.float64) @ Hs.T
    wx, wy = ph[..., 0] / ph[..., 2], ph[..., 1] / ph[..., 2]
    res = np.hypot(fv[..., 0] - (wx - gx), fv[..., 1] - (wy - gy)) / s
    out["res_med"] = float(np.median(res[vm]))
    cs = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    out["disp"] = float(np.linalg.norm(cv2.perspectiveTransform(cs[None], Hs)[0] - cs, axis=1).mean() / s)
    return out


def prep(a480, b480):
    h, w = a480.shape
    s = WORK_H / h
    rw = int(round(w * s))
    a = cv2.resize(a480, (rw, WORK_H), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b480, (rw, WORK_H), interpolation=cv2.INTER_AREA)
    va = cv2.resize(aperture_mask(a480), (rw, WORK_H), interpolation=cv2.INTER_NEAREST)
    vb = cv2.resize(aperture_mask(b480), (rw, WORK_H), interpolation=cv2.INTER_NEAREST)
    valid = ((va > 0) & (vb > 0)).astype(np.uint8)
    return a, b, valid, s, rw


def compare_batch(pairs, bs: int = 8) -> list:
    """pairs: list of (a480, b480) of one shape. Farneback and RAFT at 240 px, RAFT at 480 px."""
    rows = [None] * len(pairs)
    for i0 in range(0, len(pairs), bs):
        chunk = pairs[i0:i0 + bs]
        P = [prep(a, b) for a, b in chunk]
        r240 = raft_flow_batch([p[0] for p in P], [p[1] for p in P])
        import os
        if os.environ.get("NO_RAFT480") == "1":          # RAFT-240 and RAFT-480 agree (Spearman 0.98 on CholecT50)
            r480 = [None] * len(chunk)
        else:
            r480 = raft_flow_batch([c[0] for c in chunk], [c[1] for c in chunk])
        for j, ((a, b, valid, s, rw), f240, f480) in enumerate(zip(P, r240, r480)):
            row = {"valid_frac": float(valid.mean())}
            if valid.sum() >= 200:
                flows = [("fb", farneback(a, b)), ("raft", f240)]
                if f480 is not None:
                    flows.append(("raft480", cv2.resize(f480, (rw, WORK_H), interpolation=cv2.INTER_AREA) * s))
                for name, fv in flows:
                    for k, v in stats(fv, valid, s).items():
                        row[f"{name}_{k}"] = v
            rows[i0 + j] = row
    return rows


def stage_cholect50(root: Path, stage_csv: Path, out: Path, n: int, seed: int):
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    eg = pd.read_csv(stage_csv, usecols=["video", "frame", "flow_med", "d_share2"])
    eg = eg[np.isfinite(eg["flow_med"])]
    pick = eg.sample(n=min(n, len(eg)), random_state=seed).sort_values(["video", "frame"])
    metas, pairs = [], []
    for r in pick.itertuples():
        fno = int(r.frame)                                   # 1-based annotation index of the CURRENT frame
        pa = root / "data" / r.video / f"{fno - 2:06d}.png"  # files are 0-based: prev = fno-2, cur = fno-1
        pb = root / "data" / r.video / f"{fno - 1:06d}.png"
        A, B = cv2.imread(str(pa), cv2.IMREAD_GRAYSCALE), cv2.imread(str(pb), cv2.IMREAD_GRAYSCALE)
        if A is None or B is None or A.shape != B.shape:
            continue
        metas.append({"video": r.video, "frame": fno, "stageA_flow_med": r.flow_med, "stageA_c4": r.d_share2})
        pairs.append((resize_to_height(A), resize_to_height(B)))
    rows = [None] * len(pairs)
    shapes = {}
    for i, (a, _) in enumerate(pairs):
        shapes.setdefault(a.shape, []).append(i)
    done = 0
    for shp, ix in shapes.items():
        for k0 in range(0, len(ix), 64):
            sub = ix[k0:k0 + 64]
            for i, row in zip(sub, compare_batch([pairs[i] for i in sub])):
                rows[i] = {**metas[i], **row}
            done += len(sub)
            print(f"{done}/{len(pairs)}", flush=True)
    write(out / "flowcheck_cholect50.csv", rows)


def stage_frames(npz: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(npz)
    meta = {k: z[k] for k in z.files if k.startswith("meta_")}
    A, B = z["a"], z["b"]                      # decompress once
    n = len(A)
    rows = []
    for k0 in range(0, n, 64):
        sub = list(range(k0, min(n, k0 + 64)))
        res = compare_batch([(A[i], B[i]) for i in sub])
        for i, row in zip(sub, res):
            m = {k[5:]: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in meta.items()}
            rows.append({**m, **row})
        print(f"{len(rows)}/{n}", flush=True)
    write(out / f"flowcheck_{npz.stem}.csv", rows)


def write(path: Path, rows: list):
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.split("_")[0] not in ("video", "frame", "seq", "a", "gap"), k))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cholect50":
        stage_cholect50(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
                        int(sys.argv[5]) if len(sys.argv) > 5 else 600, int(sys.argv[6]) if len(sys.argv) > 6 else 0)
    elif sys.argv[1] == "frames":
        stage_frames(Path(sys.argv[2]), Path(sys.argv[3]))
