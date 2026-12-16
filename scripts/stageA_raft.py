"""Stage A with RAFT flow on all consecutive CholecT50 pairs (+ RAFT motion features).

Why: Farneback flow at the 240-px work height (the v2 Stage A) saturates near
20 px; on 1-fps pairs it under-reports the motion of about half of all pairs
(flow_check.py: median 11 px vs 27 px with RAFT on 1,000 random pairs).

This mirrors egomotion.ego_estimator.dense_fit line by line (work height 240,
lattice step 8, tight RANSAC 1 work-px, loose 3 work-px, coherent shares at
1/2/3 work px = 2/4/6 px at 480-px height, residual after the tight warp, flow
quantiles, static share < 2 px), with the Farneback flow replaced by RAFT-large
(torchvision raft_large_C_T_SKHT_V2, 12 updates, fp16) at the same 240-px work
resolution. ``selftest`` checks that the mirror reproduces dense_fit exactly
when it is given Farneback flow.

Pairs: exactly those of diag_v2.py (consecutive contiguous files, equal shape
after resizing to 480-px height). Columns use the names of ego_metrics_v2.csv
(d_share1/2/3, d_disp, flow_med, ...), so every downstream script can be
pointed at the RAFT table by path.

Per pair it also stores motion descriptors (480-px-height px):
  raw16   pooled RAFT flow over the view (as probes_v2.pooled)
  comp16  pooled residual after removing the tight global warp
  grid84  6x6 grid mean flow (72) + magnitude histogram (8 bins, 0-80 px) + quantiles 50/75/90/95
  gridc84 the same for the residual

Usage:
  python stageA_raft.py selftest <cholect50_root>
  python stageA_raft.py run <cholect50_root> <out_dir> [VID01,VID02,...]
  python stageA_raft.py merge <out_dir> [v2_csv]   (v2_csv -> ego_metrics_raft_full.csv for stageA_v2_analysis.py)
"""
from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion.ego_estimator import (aperture_mask, corner_displacement, dense_fit,  # noqa: E402
                                     linear_part_magnitudes, mean_displacement, resize_to_height)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)
cv2.setNumThreads(2)
torch.backends.cudnn.benchmark = True
WORK_H, STEP, TIGHT, LOOSE = 240, 8, 1.0, 3.0
FB = (0.5, 3, 21, 3, 5, 1.2, 0)
WEIGHTS = "/data/egomotion/data/pretrained/raft_large.pth"
COLS = ["video", "frame", "valid_frac", "n_pts", "flow_med", "flow_p25", "flow_p90", "static_share",
        "d_ok", "d_inl", "d_share1", "d_share2", "d_share3", "d_disp", "d_mdisp", "d_rot", "d_zoom", "res_med",
        "L_ok", "L_inl", "L_disp", "L_mdisp", "L_rot", "L_zoom", "fail"]
_RAFT = None


def raft():
    global _RAFT
    if _RAFT is None:
        from torchvision.models.optical_flow import raft_large
        m = raft_large(weights=None)
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        _RAFT = m.to(DEV).eval()
    return _RAFT


@torch.no_grad()
def raft_batch(As, Bs, iters=12):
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


def work(prev480, cur480):
    """Exactly the preprocessing of dense_fit: work-res frames and the joint view mask."""
    h, w = prev480.shape[:2]
    s = WORK_H / h
    rw = int(round(w * s))
    a = cv2.resize(prev480, (rw, WORK_H), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur480, (rw, WORK_H), interpolation=cv2.INTER_AREA)
    va = cv2.resize(aperture_mask(prev480), (rw, WORK_H), interpolation=cv2.INTER_NEAREST)
    vb = cv2.resize(aperture_mask(cur480), (rw, WORK_H), interpolation=cv2.INTER_NEAREST)
    valid = ((va > 0) & (vb > 0)).astype(np.uint8)
    return a, b, valid, s, rw, (h, w)


def fit_from_flow(fv, valid, s, rw, hw):
    """dense_fit after its flow call, unchanged (returns v2 column names)."""
    h, w = hw
    nan = float("nan")
    out = {"valid_frac": float(valid.mean())}
    empty = {k: nan for k in COLS if k not in ("video", "frame", "valid_frac")}
    if valid.sum() < 200:
        return {**out, **empty, "n_pts": 0, "d_ok": 0, "L_ok": 0, "fail": "empty_view"}, None, None
    mag = np.hypot(fv[..., 0], fv[..., 1]) / s
    vm = valid.astype(bool)
    out["flow_med"] = float(np.median(mag[vm]))
    out["flow_p25"] = float(np.percentile(mag[vm], 25))
    out["flow_p90"] = float(np.percentile(mag[vm], 90))
    out["static_share"] = float((mag[vm] < 2.0).mean())
    yy, xx = np.mgrid[STEP // 2:WORK_H:STEP, STEP // 2:rw:STEP]
    ok = valid[yy.ravel(), xx.ravel()] > 0
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    out["n_pts"] = int(len(p0))
    gy, gx = np.mgrid[0:WORK_H, 0:rw]
    S = np.diag([1.0 / s, 1.0 / s, 1.0])

    def _fit(th):
        Hs, inl = cv2.findHomography(p0, p1, cv2.RANSAC, th, maxIters=3000, confidence=0.995)
        if Hs is None or inl is None or not np.isfinite(Hs).all():
            return None, np.zeros(len(p0), bool)
        return Hs, inl.ravel().astype(bool)

    keep_flow = {k: out[k] for k in ("flow_med", "flow_p25", "flow_p90", "static_share")}
    Hs, inl = _fit(TIGHT)
    if Hs is None or len(p0) < 20:
        return {**out, **empty, **keep_flow, "d_ok": 0, "L_ok": 0, "fail": "no_fit"}, None, None
    ph = np.stack([gx, gy, np.ones_like(gx)], -1).astype(np.float64) @ Hs.T
    wx, wy = ph[..., 0] / ph[..., 2], ph[..., 1] / ph[..., 2]
    pr = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1) + (np.stack(
        [wx, wy], -1) - np.stack([gx, gy], -1))[yy.ravel()[ok], xx.ravel()[ok]]
    d = np.linalg.norm(pr - p1, axis=1) * s
    for t, key in ((TIGHT, "d_share1"), (2.0, "d_share2"), (3.0, "d_share3")):
        out[key] = float((d <= t * s).mean())
    resid = np.stack([fv[..., 0] - (wx - gx), fv[..., 1] - (wy - gy)], -1).astype(np.float32)
    res = np.hypot(resid[..., 0], resid[..., 1]) / s
    out["res_med"] = float(np.median(res[vm]))
    H = S @ Hs @ np.linalg.inv(S)
    z, r = linear_part_magnitudes(H)
    out.update(d_ok=int(inl.mean() >= 0.5), d_inl=float(inl.mean()), d_disp=corner_displacement(H, (h, w)),
               d_mdisp=mean_displacement(H, (h, w)), d_zoom=z, d_rot=r, fail="")
    HL, inlL = _fit(LOOSE)
    if HL is not None and np.isfinite(HL).all():
        HLf = S @ HL @ np.linalg.inv(S)
        zl, rl = linear_part_magnitudes(HLf)
        out.update(L_ok=int(inlL.mean() >= 0.5), L_inl=float(inlL.mean()), L_disp=corner_displacement(HLf, (h, w)),
                   L_mdisp=mean_displacement(HLf, (h, w)), L_zoom=zl, L_rot=rl)
    else:
        out.update(L_ok=0, L_inl=0.0, L_disp=nan, L_mdisp=nan, L_zoom=nan, L_rot=nan)
    return out, resid, vm


def pooled(fx, fy):
    mag = np.hypot(fx, fy)
    ang = np.arctan2(fy, fx)
    hist = np.histogram(ang, bins=8, range=(-np.pi, np.pi))[0] / max(fx.size, 1)
    q = np.percentile(mag, [25, 50, 75, 95]) if fx.size else np.zeros(4)
    return np.concatenate([[fx.mean(), fy.mean(), mag.mean(), mag.std()], q, hist]).astype(np.float32)


def grid84(f, vm, s):
    """6x6 grid mean flow + magnitude histogram + quantiles, view pixels only, 480-px units."""
    h, w = vm.shape
    f = f / s
    out = []
    for i in range(6):
        for j in range(6):
            c = f[i * h // 6:(i + 1) * h // 6, j * w // 6:(j + 1) * w // 6]
            m = vm[i * h // 6:(i + 1) * h // 6, j * w // 6:(j + 1) * w // 6]
            out += [float(c[..., 0][m].mean()) if m.any() else 0.0, float(c[..., 1][m].mean()) if m.any() else 0.0]
    mag = np.hypot(f[..., 0], f[..., 1])[vm]
    hist = np.histogram(mag, bins=8, range=(0, 80))[0] / max(mag.size, 1)
    q = np.percentile(mag, [50, 75, 90, 95]) if mag.size else np.zeros(4)
    return np.concatenate([out, hist, q]).astype(np.float32)


def descriptors(fv, resid, vm, s):
    if resid is None:
        z = np.zeros(16, np.float32), np.zeros(16, np.float32), np.zeros(84, np.float32), np.zeros(84, np.float32)
        return z
    fx, fy = fv[..., 0][vm] / s, fv[..., 1][vm] / s
    rx, ry = resid[..., 0][vm] / s, resid[..., 1][vm] / s
    return pooled(fx, fy), pooled(rx, ry), grid84(fv, vm, s), grid84(resid, vm, s)


def pairs_of(root: Path, vid: str):
    files = sorted((root / "data" / vid).glob("*.png"))
    contiguous = [f.stem == f"{i:06d}" for i, f in enumerate(files)]
    return files, contiguous


def read480(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if g is None else resize_to_height(g)


def stage_selftest(root: Path, n=20):
    vids = sorted(p.name for p in (root / "data").glob("VID*"))[:4]
    worst = 0.0
    k = 0
    for v in vids:
        files, cont = pairs_of(root, v)
        for i in range(1, len(files), max(1, len(files) // 5)):
            if not (cont[i] and cont[i - 1]):
                continue
            a, b = read480(files[i - 1]), read480(files[i])
            if a is None or b is None or a.shape != b.shape:
                continue
            ref = dense_fit(a, b)
            A, B, valid, s, rw, hw = work(a, b)
            fv = cv2.calcOpticalFlowFarneback(A, B, None, *FB)
            mine, _, _ = fit_from_flow(fv, valid, s, rw, hw)
            pairs = (("flow_med", "flow_med"), ("static_share", "static_share"), ("share_1", "d_share1"),
                     ("share_2", "d_share2"), ("share_3", "d_share3"), ("res_med", "res_med"), ("disp", "d_disp"),
                     ("L_disp", "L_disp"), ("inlier_ratio", "d_inl"))
            for rk, mk in pairs:
                x, y = ref.get(rk, np.nan), mine.get(mk, np.nan)
                if np.isfinite(x) or np.isfinite(y):
                    worst = max(worst, abs(float(x) - float(y)))
            k += 1
            if k >= n:
                break
        if k >= n:
            break
    print(f"selftest: {k} pairs, worst abs difference to dense_fit {worst:.3g}")
    assert worst < 1e-6, "mirror does not reproduce dense_fit"


def stage_run(root: Path, out: Path, vids=None, bs: int = 16):
    (out / "parts").mkdir(parents=True, exist_ok=True)
    vids = vids or sorted(p.name for p in (root / "data").glob("VID*"))
    pool = ThreadPoolExecutor(6)
    raft()
    t_all = time.time()
    for v in vids:
        part = out / "parts" / f"{v}.csv"
        if part.exists():
            continue
        t0 = time.time()
        files, cont = pairs_of(root, v)
        frames = list(pool.map(lambda f: read480(f), files))
        idx = [i for i in range(1, len(files)) if cont[i] and cont[i - 1] and frames[i] is not None
               and frames[i - 1] is not None and frames[i].shape == frames[i - 1].shape]
        rows, R16, C16, G84, GC84 = [], [], [], [], []
        by_shape = {}
        for i in idx:
            by_shape.setdefault(frames[i].shape, []).append(i)
        results = {}
        for shp, ix in by_shape.items():
            for k0 in range(0, len(ix), bs):
                sub = ix[k0:k0 + bs]
                W = [work(frames[i - 1], frames[i]) for i in sub]
                flows = raft_batch([w_[0] for w_ in W], [w_[1] for w_ in W])
                for i, w_, fv in zip(sub, W, flows):
                    A, B, valid, s, rw, hw = w_
                    row, resid, vm = fit_from_flow(fv, valid, s, rw, hw)
                    results[i] = (row, descriptors(fv, resid, vm, s))
        for i in idx:
            row, (r16, c16, g84, gc84) = results[i]
            rows.append({"video": v, "frame": i + 1, **row})
            R16.append(r16); C16.append(c16); G84.append(g84); GC84.append(gc84)
        tmp = part.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=COLS)
            wr.writeheader()
            wr.writerows([{k: r.get(k, "") for k in COLS} for r in rows])
        np.savez_compressed(out / "parts" / f"{v}_feats.npz", video=np.array([v] * len(rows)),
                            frame=np.array([r["frame"] for r in rows]),
                            raw16=np.stack(R16) if R16 else np.zeros((0, 16), np.float32),
                            comp16=np.stack(C16) if C16 else np.zeros((0, 16), np.float32),
                            grid84=np.stack(G84) if G84 else np.zeros((0, 84), np.float32),
                            gridc84=np.stack(GC84) if GC84 else np.zeros((0, 84), np.float32))
        tmp.replace(part)
        print(f"{v}: {len(rows)} pairs, {time.time() - t0:.0f}s (total {time.time() - t_all:.0f}s)", flush=True)


def stage_merge(out: Path, v2_csv: Path | None = None):
    import pandas as pd
    parts = sorted((out / "parts").glob("VID*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(out / "ego_metrics_raft.csv", index=False)
    if v2_csv is not None:
        # v2 table (sparse LK pipeline, image quality, label counts unchanged) with every
        # column that derives from the dense flow replaced by its RAFT value
        v2 = pd.read_csv(v2_csv)
        flow_cols = [c for c in COLS if c not in ("video", "frame", "n_pts", "fail") and c in v2.columns]
        full = v2.drop(columns=flow_cols).merge(df[["video", "frame"] + flow_cols], on=["video", "frame"], how="left")
        assert len(full) == len(v2)
        full.to_csv(out / "ego_metrics_raft_full.csv", index=False)
        print(f"full table: {len(full)} pairs, replaced {flow_cols}")
    Z = [np.load(str(p).replace(".csv", "_feats.npz")) for p in parts]
    np.savez_compressed(out / "raft_feats.npz", **{k: np.concatenate([z[k] for z in Z]) for k in Z[0].files})
    print(f"merged {len(parts)} videos, {len(df)} pairs -> {out / 'ego_metrics_raft.csv'}")


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "selftest":
        stage_selftest(Path(sys.argv[2]))
    elif st == "run":
        stage_run(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split(",") if len(sys.argv) > 4 else None)
    elif st == "merge":
        stage_merge(Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
