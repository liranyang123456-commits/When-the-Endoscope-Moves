"""Gate-free alignment test on Cholec80 25-fps video: does chaining actually register the camera?

For every SUB-th labelled CholecT50 frame f (Cholec80 frame 25(k-1)), the 1 s before it
(frames f-25 .. f, 480-px gray) is registered at five step rates by chaining sparse
LK+RANSAC homographies (the MAF-Track estimator; a failed step is the identity):
  n_steps = 25, 12, 5, 2, 1  ->  25, ~12.5, 5, 2, 1 Hz  (n_steps = 1 is the 1-fps direct fit).
Accuracy proxy without ground truth: frame f-25 is warped into frame f by the chained H and the
photometric residual |I_f - warp(I_{f-25})| is taken over the overlap of both apertures at
240 px (median: robust to tools, which move under every H alike). The identity (no
compensation) is the control. As a gate control, each 25-Hz step also records whether the
identity itself would pass the same inlier gate on the same tracks.

Usage: python -I scripts/cholec80_align.py <video.mp4> <n_labels> <out.npz> [workers=8] [sub=8]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion.ego_estimator import (_fit_tracks, _track_points, aperture_mask,  # noqa: E402
                                     resize_to_height)

RATES = (25, 12, 5, 2, 1)
WORK = 0.5          # 480 -> 240 px for the residual
THR, MIN_INL, MIN_RATIO = 3.0, 20, 0.3   # gate of estimate_ego_motion


def fit(a, b):
    pts0, pts1 = _track_points(a, b, valid=aperture_mask(a))
    if pts0 is None:
        return None, False, False
    e = _fit_tracks(pts0, pts1, THR, MIN_INL)
    ok = bool(e.ok and e.H is not None and np.isfinite(e.H).all())
    d = np.linalg.norm(pts1 - pts0, axis=1) <= THR
    id_pass = bool(d.sum() >= MIN_INL and d.mean() > MIN_RATIO)
    return (e.H if ok else None), ok, id_pass


def residual(src, dst, H):
    S = np.diag([WORK, WORK, 1.0])
    Hw = S @ H @ np.linalg.inv(S)
    s = cv2.resize(src, None, fx=WORK, fy=WORK, interpolation=cv2.INTER_AREA)
    d = cv2.resize(dst, None, fx=WORK, fy=WORK, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(aperture_mask(src), None, fx=WORK, fy=WORK, interpolation=cv2.INTER_NEAREST)
    md = cv2.resize(aperture_mask(dst), None, fx=WORK, fy=WORK, interpolation=cv2.INTER_NEAREST)
    h, w = d.shape
    ws = cv2.warpPerspective(s.astype(np.float32), Hw, (w, h), flags=cv2.INTER_LINEAR)
    wm = cv2.warpPerspective(ms, Hw, (w, h), flags=cv2.INTER_NEAREST)
    v = (wm > 0) & (md > 0)
    if v.sum() < 0.2 * max(int((md > 0).sum()), 1):
        return np.nan, float(v.mean())
    r = np.abs(d.astype(np.float32) - ws)[v]
    return float(np.median(r)), float(v.mean())


def window(frames):
    out = {}
    I = np.eye(3)
    out["res_id"], _ = residual(frames[0], frames[-1], I)
    for n in RATES:
        pos = np.unique(np.round(np.linspace(0, 25, n + 1)).astype(int))
        Hc, oks, idp = np.eye(3), [], []
        for p, q in zip(pos[:-1], pos[1:]):
            H, ok, ip = fit(frames[p], frames[q])
            Hc = (H if ok else I) @ Hc
            Hc /= Hc[2, 2]
            oks.append(ok)
            idp.append(ip)
        out[f"res_{n}"], out[f"ov_{n}"] = residual(frames[0], frames[-1], Hc)
        out[f"ok_{n}"] = float(np.mean(oks))
        out[f"idpass_{n}"] = float(np.mean(idp))
        c = np.array([frames[0].shape[1] / 2, frames[0].shape[0] / 2, 1.0])
        qc = Hc @ c
        out[f"cam_{n}"] = float(np.hypot(qc[0] / qc[2] - c[0], qc[1] / qc[2] - c[1]))
    return out


def run_segment(args):
    path, ks = args
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path))
    first = 25 * (ks[0] - 1) - 25
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    need = {25 * (k - 1) for k in ks}
    buf, out, i, last = [], {}, pos, 25 * (ks[-1] - 1)
    while i <= last:
        ok, fr = cap.read()
        if not ok:
            break
        buf.append(cv2.cvtColor(resize_to_height(fr, 480), cv2.COLOR_BGR2GRAY))
        if len(buf) > 26:
            buf.pop(0)
        if i in need and len(buf) == 26:
            out[i // 25 + 1] = window(buf)
        i += 1
    cap.release()
    return pos == first, out


def main():
    path, n_lab, dst = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    sub = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    cap = cv2.VideoCapture(str(path))
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    ks = [k for k in range(2, n_lab + 1, sub) if 25 * (k - 1) < nfr]
    segs = [ks[j:j + 12] for j in range(0, len(ks), 12)]
    t0, res, seek_ok = time.time(), {}, True
    with ProcessPoolExecutor(workers) as ex:
        for sk, r in ex.map(run_segment, [(path, s) for s in segs]):
            seek_ok &= sk
            res.update(r)
    keys = sorted(res)
    cols = sorted(res[keys[0]]) if keys else []
    np.savez_compressed(dst, k=np.array(keys), seek_exact=seek_ok,
                        **{c: np.array([res[k][c] for k in keys]) for c in cols})
    r = {c: np.nanmedian([res[k][c] for k in keys]) for c in cols if c.startswith("res")}
    print(f"{path.stem}: {len(keys)} windows seek_exact={seek_ok} median residual "
          + " ".join(f"{c}={v:.2f}" for c, v in r.items()) + f" [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
