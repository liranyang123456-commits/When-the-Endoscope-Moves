"""Build the real-image assets of Fig. 1 from the StereoMIS clip that Fig. 3 plots.

Clip: P2_1, 5 s from frame 6971 (`results/stereomis/trajectory/best_clip.npz`).
The mosaic is an actual MAF-Track output: consecutive ~20-Hz frame pairs are
registered with the CPU estimator (`estimate_ego_motion`), the homographies are
chained, and each frame is warped into the first frame's coordinates. Annotated
tool pixels are left out of the mosaic so that only tissue is stitched.

Output: paper/figs/fig1_assets.npz (small, so the figure script needs no raw data)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import stereomis_gt as g  # noqa: E402
from egomotion.ego_estimator import aperture_mask, estimate_ego_motion  # noqa: E402

ROOT = HERE.parent
SEQ, START, WINDOW_S, STEP_HZ = "P2_1", 6971, 5.0, 20.0


def tool_mask(seq_dir: Path, idx: int):
    """Tool pixels (True) on the 480x600 grid from the nearest annotated frame.

    StereoMIS masks are drawn on the rectified left frame, so they are resized, not remapped.
    """
    for d in (0, 1, -1, 2, -2):
        p = seq_dir / "masks" / f"{idx + d:06d}l.png"
        if p.exists():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            return cv2.resize(m, (g.W480, g.H480), interpolation=cv2.INTER_NEAREST) == 0
    return None


def main():
    seq_dir = ROOT / "data/raw/stereomis_x/StereoMIS_0_0_1" / SEQ
    oc = json.loads((ROOT / f"results/stereomis/calib_{SEQ}.json").read_text())["official_convention"]
    rc = g.Rectifier(g.read_calib(seq_dir / "StereoCalibration.ini"), oc["left_half"] == "bottom")
    fps = float(np.load(ROOT / f"results/stereomis/gt1s/pairs_{SEQ}.npz")["fps"])
    step, end = max(1, int(round(fps / STEP_HZ))), START + int(round(WINDOW_S * fps))
    idx = list(range(START, end, step))
    if idx[-1] != end:
        idx.append(end)

    cap = cv2.VideoCapture(str(g.video_of(seq_dir)))
    frames, want = {}, set(idx)
    for i in range(end + 1):
        if not cap.grab():
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                frames[i] = rc.rect(rc.split(fr)[0], 0)
    cap.release()

    gray = {i: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for i, f in frames.items()}
    H = [np.eye(3)]                      # frame 0 -> frame k
    n_ok = 0
    for u, v in zip(idx[:-1], idx[1:]):
        est = estimate_ego_motion(gray[u], gray[v], valid=aperture_mask(gray[u]))
        good = est.ok and est.H is not None and np.isfinite(est.H).all()
        n_ok += good
        Hk = (est.H if good else np.eye(3)) @ H[-1]
        H.append(Hk / Hk[2, 2])
    print(f"{n_ok}/{len(idx) - 1} step warps valid, step {step} frames ({fps / step:.1f} Hz)")

    box = np.array([[0, 0], [g.W480, 0], [g.W480, g.H480], [0, g.H480]], np.float64)
    inv = [np.linalg.inv(h) for h in H]
    quads = np.stack([cv2.perspectiveTransform(box[None], h)[0] for h in inv])
    lo, hi = np.floor(quads.min((0, 1))), np.ceil(quads.max((0, 1)))
    W, Hh = (hi - lo).astype(int)
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    acc = np.zeros((Hh, W, 3), np.float32)
    wsum = np.zeros((Hh, W), np.float32)
    yy, xx = np.mgrid[0:g.H480, 0:g.W480]
    feather = np.minimum.reduce([xx, g.W480 - 1 - xx, yy, g.H480 - 1 - yy]).astype(np.float32)
    feather = np.clip(feather / 60.0, 0, 1) ** 2 + 1e-4
    for i, hinv in zip(idx, inv):
        w = feather * (aperture_mask(gray[i]) > 0)
        tm = tool_mask(seq_dir, i)
        if tm is not None:
            w = w * (cv2.dilate(tm.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
        M = T @ hinv
        ww = cv2.warpPerspective(w.astype(np.float32), M, (W, Hh))
        acc += cv2.warpPerspective(frames[i].astype(np.float32), M, (W, Hh)) * ww[..., None]
        wsum += ww
    mosaic = np.where(wsum[..., None] > 1e-3, acc / np.maximum(wsum, 1e-3)[..., None], 255)
    s = 900 / W
    mosaic = cv2.resize(mosaic.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    centre = np.array([[[g.W480 / 2, g.H480 / 2]]], np.float64)
    path = np.stack([cv2.perspectiveTransform(centre, h)[0, 0] for h in inv]) - lo

    keys = [int(np.argmin([abs(i - (START + s_ * fps)) for i in idx])) for s_ in range(6)]
    shots = np.stack([cv2.resize(frames[idx[k]], (400, 320), interpolation=cv2.INTER_AREA) for k in keys])
    masks = np.stack([cv2.resize((tool_mask(seq_dir, idx[k]) if tool_mask(seq_dir, idx[k]) is not None
                                  else np.zeros((g.H480, g.W480), bool)).astype(np.uint8), (400, 320),
                                 interpolation=cv2.INTER_NEAREST) for k in keys]).astype(bool)
    np.savez_compressed(
        ROOT / "paper/figs/fig1_assets.npz", mosaic=mosaic[..., ::-1], path=path * s,
        quads=(quads[keys] - lo) * s, shots=shots[..., ::-1], masks=masks,
        frames=np.array([idx[k] for k in keys]), fps=fps, valid=np.array([n_ok, len(idx) - 1]))
    print("mosaic", mosaic.shape, "scale", s, "path end", path[-1] - path[0])


if __name__ == "__main__":
    main()
