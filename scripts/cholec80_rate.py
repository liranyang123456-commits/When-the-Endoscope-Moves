"""Clinical video-rate test on Cholec80 25-fps source videos of CholecT50.

CholecT50 frame k (1-based label index) is Cholec80 frame 25*(k-1) (checked against the Cholec80
1-fps tool labels: 97.4% agreement at offset 0, lower at every other offset).

For every labelled frame f = 25*(k-1) with f >= 25, the 1 s before it is processed twice:
  1-fps route : one direct sparse LK+RANSAC fit f-25 -> f (as the 1-fps census), and the dense
                Farneback flow of that pair at the 240-px work height.
  25-Hz route : MAF-Track, 25 chained single-step sparse fits (a failed step is the identity),
                and the per-step Farneback flows, summed on a 6x6 grid.
Descriptors (240-px work px, 6x6 grid): mean displacement (72) + mean magnitude (36) per cell,
both raw and after removing the camera homography of the same route (per step for 25 Hz).

Usage: python -I scripts/cholec80_rate.py <video.mp4> <n_labels> <out.npz> [workers=8]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion.ego_estimator import aperture_mask, estimate_ego_motion, resize_to_height  # noqa: E402

WORK_H, G = 240, 6
FB = (0.5, 3, 15, 3, 5, 1.2, 0)


def homog_disp(H, h, w, s):
    """Displacement field (work px) of a 480-px homography H on the work grid."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    S = np.diag([1 / s, 1 / s, 1.0])
    Hw = np.linalg.inv(S) @ H @ S
    p = np.stack([xx, yy, np.ones_like(xx)], -1) @ Hw.T
    return np.stack([p[..., 0] / p[..., 2] - xx, p[..., 1] / p[..., 2] - yy], -1)


def pool(disp, valid):
    """6x6 cell means of displacement (2) and magnitude (1) over valid pixels -> 108-d."""
    h, w = valid.shape
    ys, xs = np.linspace(0, h, G + 1).astype(int), np.linspace(0, w, G + 1).astype(int)
    mag = np.hypot(disp[..., 0], disp[..., 1])
    d, m = np.zeros((G, G, 2)), np.zeros((G, G))
    for i in range(G):
        for j in range(G):
            v = valid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if v.sum() >= 10:
                d[i, j] = disp[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][v].mean(0)
                m[i, j] = mag[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][v].mean()
    return np.concatenate([d.ravel(), m.ravel()]).astype(np.float32)


def window_features(frames):
    """frames: 26 gray 480-px frames (f-25 .. f). Returns a dict of scalars and descriptors."""
    a0, a1 = frames[0], frames[-1]
    h480, w480 = a0.shape
    s = WORK_H / h480
    rw = int(round(w480 * s))
    work = [cv2.resize(f, (rw, WORK_H), interpolation=cv2.INTER_AREA) for f in frames]
    vmask = [cv2.resize(aperture_mask(f), (rw, WORK_H), interpolation=cv2.INTER_NEAREST) > 0 for f in frames]
    valid = vmask[0] & vmask[-1]
    # 1-fps route
    e1 = estimate_ego_motion(a0, a1, valid=aperture_mask(a0))
    fl1 = cv2.calcOpticalFlowFarneback(work[0], work[-1], None, *FB).astype(np.float64)
    H1 = e1.H if (e1.ok and e1.H is not None) else np.eye(3)
    raw1, comp1 = pool(fl1, valid), pool(fl1 - homog_disp(H1, WORK_H, rw, s), valid)
    # 25-Hz route
    acc_raw = np.zeros((WORK_H, rw, 2))
    acc_res = np.zeros((WORK_H, rw, 2))
    Hc, ok = np.eye(3), 0
    for t in range(25):
        e = estimate_ego_motion(frames[t], frames[t + 1], valid=aperture_mask(frames[t]))
        Ht = e.H if (e.ok and e.H is not None and np.isfinite(e.H).all()) else np.eye(3)
        ok += int(e.ok and e.H is not None and np.isfinite(e.H).all())
        Hc = Ht @ Hc
        Hc /= Hc[2, 2]
        fl = cv2.calcOpticalFlowFarneback(work[t], work[t + 1], None, *FB).astype(np.float64)
        acc_raw += fl
        acc_res += fl - homog_disp(Ht, WORK_H, rw, s)
    # chained vs direct camera displacement at the image centre (480 px)
    c = np.array([w480 / 2, h480 / 2, 1.0])

    def centre_disp(H):
        q = H @ c
        return float(np.hypot(q[0] / q[2] - c[0], q[1] / q[2] - c[1]))
    return dict(ok1=float(e1.ok), inl1=float(e1.inlier_ratio), ok25=ok / 25.0,
                cam1=centre_disp(H1), cam25=centre_disp(Hc),
                flow1_med=float(np.median(np.hypot(fl1[..., 0], fl1[..., 1])[valid]) / s) if valid.any() else np.nan,
                raw1=raw1, comp1=comp1, raw25=pool(acc_raw, valid), comp25=pool(acc_res, valid))


def run_segment(args):
    path, ks = args
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path))
    first = 25 * (ks[0] - 1) - 25
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    need = {25 * (k - 1) for k in ks}
    buf, out, i = [], {}, pos
    last = 25 * (ks[-1] - 1)
    while i <= last:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(resize_to_height(fr, 480), cv2.COLOR_BGR2GRAY)
        buf.append(g)
        if len(buf) > 26:
            buf.pop(0)
        if i in need and len(buf) == 26:
            out[i // 25 + 1] = window_features(buf)
        i += 1
    cap.release()
    return pos == first, out


def main():
    path, n_lab, dst = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    cap = cv2.VideoCapture(str(path))
    nfr, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    ks = [k for k in range(2, n_lab + 1) if 25 * (k - 1) < nfr]
    segs = [ks[j:j + 100] for j in range(0, len(ks), 100)]
    t0, res, seek_ok = time.time(), {}, True
    with ProcessPoolExecutor(workers) as ex:
        for n, (sk, r) in enumerate(ex.map(run_segment, [(path, s) for s in segs]), 1):
            seek_ok &= sk
            res.update(r)
            if n % 5 == 0 or n == len(segs):
                print(f"  {path.stem}: {n}/{len(segs)} segments, {len(res)} frames [{time.time() - t0:.0f}s]", flush=True)
    keys = sorted(res)
    sc = ["ok1", "inl1", "ok25", "cam1", "cam25", "flow1_med"]
    np.savez_compressed(dst, k=np.array(keys), fps=fps, n_frames=nfr, seek_exact=seek_ok,
                        **{c: np.array([res[k][c] for k in keys]) for c in sc},
                        **{c: np.stack([res[k][c] for k in keys]) for c in ("raw1", "comp1", "raw25", "comp25")})
    a = {c: float(np.nanmean([res[k][c] for k in keys])) for c in ("ok1", "ok25")}
    print(f"{path.stem}: fps={fps:.2f} frames={nfr} windows={len(keys)} seek_exact={seek_ok} "
          f"1-s fit accepted {a['ok1']:.3f}, 25-Hz steps accepted {a['ok25']:.3f} [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
