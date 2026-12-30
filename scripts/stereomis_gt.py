"""Camera ego-motion on real surgical video WITH kinematic ground truth (StereoMIS).

StereoMIS (Hayoz et al., IJCARS 2023; Zenodo 8154924, CC BY-NC-SA 4.0): da
Vinci Xi, in-vivo porcine, stereo HEVC video (left/right stacked vertically),
camera poses from the robot's forward kinematics (groundtruth.txt, TUM-style
``idx tx ty tz qx qy qz qw``), stereo calibration, instrument masks every
second frame (``masks/NNNNNNl.png``, 0 = instrument).

What this adds to the CholecT50 study: there, the still set R can only be
approximated by the share of the view that follows one global warp (the
coherent share c_tau). Here the camera motion is known, so for every pixel
with stereo depth the camera-induced flow F_cam is known, and
  * the TRUE still share alpha_tau = share of tissue pixels whose observed
    flow equals F_cam within tau (the quantity Sec. 3 could only bound),
  * every estimator of Sec. 5 can be scored against the true camera motion on
    real tissue (identity / sparse RANSAC / dense fit / tool-masked dense fit
    / RANSAC on the TRUE still set / best homography to F_cam itself),
at 480-px height (the CholecT50 operating height).

Validity of the kinematic ground truth (checked on P3, see PLAN_v3.md):
official convention = top half is the left view, poses camera-to-world, metres
(x1000 -> mm), no frame offset needed. Relative motion is accurate over short
gaps only: at 3 frames (1/20 s) the pose-predicted camera flow leaves a
median residual of 3.9 px against 12.5 px observed motion and beats "no
motion" on every moving pair; at 10 and 30 frames the residual grows to 14
and 25 px (forward-kinematic error accumulates, and isolated single-frame
pose spikes occur). The run stage therefore uses GAP_FRAMES=3 by default
and drops pairs whose pose steps contain a spike (per-frame > 1 deg or
> 2 mm) and pairs whose pose-predicted flow is not closer to the observed
flow than zero motion on the tissue (``pose_valid``); the CholecT50
magnitude regime is matched by stratifying pairs by true camera displacement
rather than by stretching the gap.

Stages:
  calib <seq_dir> <out_json>       which half is the left view (stereo test),
                                   pose convention / unit / frame offset
                                   (flow-consistency test), overlay images
  run   <seq_dir> <calib_json> <out_dir> [stride_s=0.5] [gap_frames=3]
                                   per-pair metrics CSV (+ 240-px pairs NPZ
                                   for the learned estimator, run on the GPU)
  interval <seq_dir> <out_dir> [stride_s=1.0] [gaps=1,3,10,30,60]
                                   pose-free Stage-A statistics (as on CholecT50)
                                   at frame gaps from 1/60 s to 1 s
  drift <seq_dir> <calib_json> <out_dir> [n_starts=300] [gaps=3,10,30,60]
                                   pose-predicted vs observed flow residual by gap
  summary <out_dir>                pooled tables, 60-s block bootstrap CIs
Only reads the dataset; writes into <out_dir>. Run with python -I.
"""
from __future__ import annotations

import configparser
import csv
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion.ego_estimator import aperture_mask, dense_fit, estimate_ego_motion  # noqa: E402

H480, W480 = 480, 600            # analysis resolution (CholecT50 operating height)
H240, W240 = 240, 300            # flow / fit resolution (as in Stage A dense_fit)
FB = dict(pyr_scale=0.5, levels=3, winsize=21, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


# ----------------------------------------------------------------- dataset io
def read_calib(path: Path):
    c = configparser.ConfigParser()
    c.read(path)
    cams = []
    for sec in ("StereoLeft", "StereoRight"):
        s = c[sec]
        K = np.array([[float(s["fc_x"]), 0, float(s["cc_x"])], [0, float(s["fc_y"]), float(s["cc_y"])], [0, 0, 1]])
        D = np.array([float(s[f"kc_{i}"]) for i in range(8)])
        R = np.array([float(s[f"R_{i}"]) for i in range(9)]).reshape(3, 3)
        T = np.array([float(s[f"T_{i}"]) for i in range(3)])
        cams.append((K, D, R, T, (int(s["res_x"]), int(s["res_y"]))))
    return cams


def quat_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_poses(path: Path):
    a = np.loadtxt(path)
    idx = a[:, 0].astype(int)
    T = np.zeros((len(a), 4, 4))
    T[:, 3, 3] = 1
    for i, r in enumerate(a):
        T[i, :3, :3] = quat_to_R(r[4:8])
        T[i, :3, 3] = r[1:4]
    return dict(zip(idx.tolist(), T))


def relative(Ta, Tb, conv: str, scale: float):
    """4x4 transform of points from camera-a to camera-b coordinates."""
    Ta, Tb = Ta.copy(), Tb.copy()
    Ta[:3, 3] *= scale
    Tb[:3, 3] *= scale
    if conv == "c2w":
        return np.linalg.inv(Tb) @ Ta
    return Tb @ np.linalg.inv(Ta)          # w2c


class Rectifier:
    def __init__(self, cams, swap: bool):
        (K1, D1, R, T, size), (K2, D2, _, _, _) = cams[0], cams[1]
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, cams[1][2], cams[1][3].reshape(3, 1),
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.R1 = R1
        self.size = size
        self.m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
        self.m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
        sx, sy = W480 / size[0], H480 / size[1]
        self.K480 = np.array([[P1[0, 0] * sx, 0, P1[0, 2] * sx], [0, P1[1, 1] * sy, P1[1, 2] * sy], [0, 0, 1]])
        self.baseline = float(abs(P2[0, 3] / P2[0, 0]))          # same unit as T (mm)
        self.swap = swap

    def split(self, frame):
        h = frame.shape[0] // 2
        top, bot = frame[:h], frame[h:]
        return (bot, top) if self.swap else (top, bot)            # (left, right)

    def rect(self, img, which: int, interp=cv2.INTER_LINEAR):
        m = self.m1 if which == 0 else self.m2
        r = cv2.remap(img, m[0], m[1], interp)
        return cv2.resize(r, (W480, H480), interpolation=cv2.INTER_AREA if interp != cv2.INTER_NEAREST else interp)


SGBM = None


def disparity(gl, gr):
    global SGBM
    if SGBM is None:
        SGBM = cv2.StereoSGBM_create(minDisparity=0, numDisparities=96, blockSize=5, P1=8 * 25, P2=32 * 25,
                                     disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                                     speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = SGBM.compute(gl, gr).astype(np.float32) / 16.0
    d[(d <= 0.5) | (d >= 95)] = np.nan
    return d


def camera_flow(depth480, M, K480, R1):
    """Camera-induced flow at 240-px resolution, in 480-px units, from depth (mm) on the 480 grid."""
    Rr = R1 @ M[:3, :3] @ R1.T
    tr = R1 @ M[:3, 3]
    ys, xs = np.mgrid[0:H480:2, 0:W480:2].astype(np.float64) + 0.5
    Z = depth480[0::2, 0::2].astype(np.float64)
    Kinv = np.linalg.inv(K480)
    p = np.stack([xs, ys, np.ones_like(xs)], -1) @ Kinv.T * Z[..., None]
    q = p @ Rr.T + tr
    uv = q @ K480.T
    u, v = uv[..., 0] / uv[..., 2], uv[..., 1] / uv[..., 2]
    return np.stack([u - xs, v - ys], -1)                       # (240, 300, 2), 480-px units


def homography_flow(H480, shape=(H240, W240)):
    """Flow (480-px units) on the 240 grid of a homography given in 480 coordinates."""
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    xs, ys = 2 * xs + 0.5, 2 * ys + 0.5
    p = np.stack([xs, ys, np.ones_like(xs)], -1) @ H480.T
    return np.stack([p[..., 0] / p[..., 2] - xs, p[..., 1] / p[..., 2] - ys], -1)


def fit_lattice(F, sel, thresh_px=2.0, step=4):
    """RANSAC homography (480 coords) to flow vectors on a lattice restricted to ``sel`` (240 grid)."""
    ys, xs = np.mgrid[step // 2:H240:step, step // 2:W240:step]
    ok = sel[ys, xs]
    if ok.sum() < 20:
        return None, 0.0
    p0 = np.stack([2 * xs[ok] + 0.5, 2 * ys[ok] + 0.5], 1).astype(np.float64)
    p1 = p0 + F[ys[ok], xs[ok]].astype(np.float64)
    H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, thresh_px, maxIters=3000, confidence=0.995)
    if H is None or not np.isfinite(H).all():
        return None, 0.0
    return H, float(inl.mean())


def lsq_homography(F, sel, step=2):
    ys, xs = np.mgrid[0:H240:step, 0:W240:step]
    ok = sel[ys, xs]
    if ok.sum() < 20:
        return None
    p0 = np.stack([2 * xs[ok] + 0.5, 2 * ys[ok] + 0.5], 1).astype(np.float64)
    p1 = p0 + F[ys[ok], xs[ok]].astype(np.float64)
    H, _ = cv2.findHomography(p0, p1, 0)
    return H


# ------------------------------------------------------------------ decoding
def grid_frames(video: Path, every: int, limit: int | None = None):
    cap = cv2.VideoCapture(str(video))
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % every == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            yield i, f
            if limit and i >= limit:
                break
        i += 1
    cap.release()


def video_of(seq: Path) -> Path:
    v = sorted(seq.glob("*.mp4"))
    if not v:
        raise FileNotFoundError(seq)
    return v[0]


def unsynced_frames(seq: str) -> list:
    """Frame ranges [first, end) whose released kinematics do not belong to the video (stereomis_sync_check.py)."""
    p = Path(__file__).resolve().parents[1] / "results/stereomis/sync_check.json"
    return json.loads(p.read_text())["unsynced"].get(seq, [])


def is_synced(seq: str, first: int, last: int) -> bool:
    """True if no frame of first..last lies in an unsynchronized range."""
    return all(last < f0 or first >= f1 for f0, f1 in unsynced_frames(seq))


def drop_unsynced(df):
    """Rows of a pair table (columns seq, a, gap) whose frames are synchronized."""
    bad = np.zeros(len(df), bool)
    for s in df["seq"].unique():
        for f0, f1 in unsynced_frames(s):
            bad |= ((df["seq"] == s) & (df["a"] < f1) & (df["a"] + df["gap"] >= f0)).to_numpy()
    return df[~bad]


def tool_mask(seq: Path, idx: int, rect: Rectifier):
    """Tissue mask (True = not instrument) on the 240 grid, from the nearest annotated frame.

    StereoMIS masks are drawn on the RECTIFIED left frame (the official
    preprocessing rectifies, then stores frames and masks side by side; P3
    masks are 1280x1024 0/1, P2 masks 640x512 0/255 RGB). They are therefore
    resized, not remapped (remapping rectifies them twice; verified by the
    saturation contrast of the masked region, best at zero shift).
    """
    for d in (0, 1, -1, 2, -2):
        p = seq / "masks" / f"{idx + d:06d}l.png"
        if p.exists():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            return cv2.resize(m, (W240, H240), interpolation=cv2.INTER_NEAREST) > 0
    return None


# ------------------------------------------------------------------- calib
def stage_calib(seq: Path, out: Path):
    cams = read_calib(seq / "StereoCalibration.ini")
    poses = read_poses(seq / "groundtruth.txt")
    cap = cv2.VideoCapture(str(video_of(seq)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    res = {"seq": seq.name, "fps": fps, "n_frames": n, "n_poses": len(poses)}
    # 1) which half is the left view: the correct assignment gives positive, dense disparities
    frames = [f for _, f in grid_frames(video_of(seq), max(1, n // 12))][:10]
    valid = {}
    for swap in (False, True):
        rc = Rectifier(cams, swap)
        v = []
        for f in frames:
            L, R = rc.split(f)
            gl = cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY)
            gr = cv2.cvtColor(rc.rect(R, 1), cv2.COLOR_BGR2GRAY)
            v.append(float(np.isfinite(disparity(gl, gr)).mean()))
        valid["bottom_is_left" if swap else "top_is_left"] = float(np.median(v))
    swap = valid["bottom_is_left"] > valid["top_is_left"]
    import os
    if os.environ.get("LEFT_HALF") in ("top", "bottom"):
        swap = os.environ["LEFT_HALF"] == "bottom"
    res["disparity_valid_share"] = valid
    res["left_half"] = "bottom" if swap else "top"
    rc = Rectifier(cams, swap)
    res["baseline_mm"] = rc.baseline
    # overlays of the instrument mask on both halves (visual check)
    chk = out.parent / f"check_{seq.name}"
    chk.mkdir(parents=True, exist_ok=True)
    mids = sorted(int(p.stem[:-1]) for p in (seq / "masks").glob("*l.png"))
    probe = mids[len(mids) // 2]
    cap = cv2.VideoCapture(str(video_of(seq)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, probe)
    ok, f = cap.read()
    cap.release()
    m = cv2.imread(str(seq / "masks" / f"{probe:06d}l.png"), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (W480, H480), interpolation=cv2.INTER_NEAREST) == 0
    h = f.shape[0] // 2
    for name, half in (("top", f[:h]), ("bottom", f[h:])):
        ov = rc.rect(half, 0 if name == ("bottom" if swap else "top") else 1)
        ov[m] = (0.45 * ov[m] + 0.55 * np.array([255, 255, 0])).astype(np.uint8)
        cv2.imwrite(str(chk / f"mask_on_{name}_{probe:06d}.jpg"), cv2.resize(ov, (640, 512)))
    # 2) pose convention / unit / frame offset by flow consistency on moving pairs
    gap = int(round(fps * 1.0))
    every = max(1, n // 400)
    cand = []
    for i in range(0, n - gap, every):
        if i in poses and i + gap in poses:
            M = relative(poses[i], poses[i + gap], "c2w", 1.0)
            ang = np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1)))
            cand.append((ang, i))
    cand = [i for a, i in sorted(cand, reverse=True)[:40] if a > 0.5]
    res["n_calib_pairs"] = len(cand)
    hyp = [(c, s, o) for c in ("c2w", "w2c") for s in (1.0, 1000.0) for o in (-2, -1, 0, 1, 2)]  # official: c2w, m->mm (x1000), top half = left
    err = {f"{c}|{s:g}|{o}": [] for c, s, o in hyp}
    need = set(cand) | {i + gap for i in cand}
    store = {}
    for i, f in grid_frames(video_of(seq), 1):
        if i in need:
            L, R = rc.split(f)
            store[i] = (cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY), cv2.cvtColor(rc.rect(R, 1), cv2.COLOR_BGR2GRAY))
        if i > max(need):
            break
    for i in cand:
        gl, gr = store[i]
        d = disparity(gl, gr)
        depth = rc.K480[0, 0] * rc.baseline / d
        a240 = cv2.resize(gl, (W240, H240), interpolation=cv2.INTER_AREA)
        b240 = cv2.resize(store[i + gap][0], (W240, H240), interpolation=cv2.INTER_AREA)
        Fobs = cv2.calcOpticalFlowFarneback(a240, b240, None, **FB) * 2.0
        tis = tool_mask(seq, i, rc)
        view = cv2.resize(aperture_mask(gl), (W240, H240), interpolation=cv2.INTER_NEAREST) > 0
        sel = view & np.isfinite(depth[0::2, 0::2]) & (tis if tis is not None else True)
        for c, s, o in hyp:
            if i + o not in poses or i + gap + o not in poses:
                continue
            Fc = camera_flow(depth, relative(poses[i + o], poses[i + gap + o], c, s), rc.K480, rc.R1)
            e = np.linalg.norm(Fobs - Fc, axis=-1)[sel]
            err[f"{c}|{s:g}|{o}"].append(float(np.median(e)))
    tab = {k: float(np.median(v)) for k, v in err.items() if v}
    ident = []
    for i in cand:
        a240 = cv2.resize(store[i][0], (W240, H240), interpolation=cv2.INTER_AREA)
        b240 = cv2.resize(store[i + gap][0], (W240, H240), interpolation=cv2.INTER_AREA)
        ident.append(float(np.median(np.linalg.norm(cv2.calcOpticalFlowFarneback(a240, b240, None, **FB) * 2.0, axis=-1))))
    best = min(tab, key=tab.get)
    c, s, o = best.split("|")
    res["official_convention"] = {"left_half": "top", "convention": "c2w", "trans_scale_to_mm": 1000.0,
                                  "source": "aimi-lab/robust-pose-estimator core/utils/trajectory.py read_freiburg; dataset/video_dataset.py _split_stereo_img"}
    res.update({"median_flow_residual_px_by_hypothesis": dict(sorted(tab.items(), key=lambda kv: kv[1])),
                "median_observed_flow_px": float(np.median(ident)),
                "convention": c, "trans_scale_to_mm": float(s), "frame_offset": int(o)})
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------------- run
FIELDS = ["seq", "a", "b", "gap", "pose_res_med", "pose_valid", "cam_med", "cam_mean", "obs_med", "n_px", "tool_share",
          "alpha2", "alpha4", "alpha6", "c2", "c4", "c6", "static2", "d_ok", "d_inl",
          "s_ok", "s_inl", "s_n", "e_id", "e_sparse", "e_dense", "e_dense_L", "e_toolmask",
          "e_still_id", "e_still_blind", "still_ok", "e_hfloor", "glitch"]


def stage_run(seq: Path, calib: dict, out: Path, stride_s: float, gap_frames: int):
    out.mkdir(parents=True, exist_ok=True)
    cams = read_calib(seq / "StereoCalibration.ini")
    poses = read_poses(seq / "groundtruth.txt")
    oc = calib["official_convention"]
    rc = Rectifier(cams, oc["left_half"] == "bottom")
    conv, scale, off = oc["convention"], oc["trans_scale_to_mm"], 0
    cap = cv2.VideoCapture(str(video_of(seq)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    every = max(1, int(round(fps * stride_s)))
    # per-frame pose steps, to flag kinematic glitches
    steps = {}
    keys = sorted(poses)
    for a, b in zip(keys[:-1], keys[1:]):
        M = relative(poses[a], poses[b], conv, scale)
        steps[b] = (np.linalg.norm(M[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))))
    rows, pairs240 = [], {"a": [], "b": [], "idx": [], "Fcam": [], "sel": []}
    # candidate starts: pose-predicted image motion over the gap (rotation term f*theta plus
    # translation term f*|t|/Z with Z = 140 mm, the P3 median depth) >= MIN_PX, no spike,
    # thinned to at most one start per ``every`` frames
    import os
    min_px = float(os.environ.get("SM_MIN_PX", 2.0))
    starts, last = set(), -10 ** 9
    f480 = rc.K480[0, 0]
    for a in keys:
        b = a + gap_frames
        if b not in poses or a - last < every:
            continue
        M = relative(poses[a], poses[b], conv, scale)
        th = np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))
        px = f480 * th + f480 * np.linalg.norm(M[:3, 3]) / 140.0
        spike = any(steps.get(j, (0, 0))[0] > 2.0 or steps.get(j, (0, 0))[1] > 1.0 for j in range(a + 1, b + 1))
        if px >= min_px and not spike:
            starts.add(a)
            last = a
    print(f"{seq.name}: {len(starts)} candidate pairs with predicted motion >= {min_px} px", flush=True)
    cap = cv2.VideoCapture(str(video_of(seq)))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pending = {}
    import os
    i_end = int(os.environ.get("SM_END", n_frames))
    i0 = int(os.environ.get("SM_START", 0))
    if i0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    for i in range(i0, min(n_frames, i_end)):
        ok = cap.grab()
        if not ok:
            break
        if i not in starts and (i - gap_frames) not in pending:
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        L, R = rc.split(f)
        gl = cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY)
        if i in starts:
            pending[i] = (gl, R)
        if (i - gap_frames) not in pending:
            continue
        ia, ib = i - gap_frames, i
        ga, Ra = pending.pop(ia)
        gb = gl
        if ia + off not in poses or ib + off not in poses:
            continue
        glitch = any(steps.get(j, (0, 0))[0] > 2.0 or steps.get(j, (0, 0))[1] > 1.0
                     for j in range(ia + off + 1, ib + off + 1))
        gr = cv2.cvtColor(rc.rect(Ra, 1), cv2.COLOR_BGR2GRAY)
        d = disparity(ga, gr)
        depth = rc.K480[0, 0] * rc.baseline / d
        Fc = camera_flow(depth, relative(poses[ia + off], poses[ib + off], conv, scale), rc.K480, rc.R1)
        a240 = cv2.resize(ga, (W240, H240), interpolation=cv2.INTER_AREA)
        b240 = cv2.resize(gb, (W240, H240), interpolation=cv2.INTER_AREA)
        Fo = cv2.calcOpticalFlowFarneback(a240, b240, None, **FB) * 2.0
        view = cv2.resize(aperture_mask(ga), (W240, H240), interpolation=cv2.INTER_NEAREST) > 0
        tis = tool_mask(seq, ia + off, rc)
        tis = np.ones_like(view) if tis is None else tis
        okd = np.isfinite(depth[0::2, 0::2]) & np.isfinite(Fc).all(-1)
        sel = view & tis & okd                                     # tissue with depth
        if sel.sum() < 500:
            continue
        cm = np.linalg.norm(Fc, axis=-1)
        r = {"seq": seq.name, "a": ia, "b": ib, "gap": gap_frames, "cam_med": float(np.median(cm[sel])),
             "cam_mean": float(cm[sel].mean()),
             "obs_med": float(np.median(np.linalg.norm(Fo, axis=-1)[view])),
             "n_px": int(sel.sum()), "tool_share": float(1 - tis[view].mean()), "glitch": int(glitch)}
        res = np.linalg.norm(Fo - Fc, axis=-1)
        r["pose_res_med"] = float(np.median(res[sel]))
        r["pose_valid"] = int((not glitch) and r["pose_res_med"] < float(np.median(np.linalg.norm(Fo, axis=-1)[sel])))
        for t in (2, 4, 6):
            r[f"alpha{t}"] = float((res[sel] <= t).mean())
        # Stage-A measurement exactly as on CholecT50 (480-px frames, own aperture mask)
        dfit = dense_fit(ga, gb)
        r["c2"], r["c4"], r["c6"] = dfit["share_1"], dfit["share_2"], dfit["share_3"]
        r["static2"] = dfit["static_share"]
        r["d_ok"], r["d_inl"] = int(dfit["ok"]), dfit["inlier_ratio"]

        def err(Hm):
            return float(np.linalg.norm(homography_flow(Hm) - Fc, axis=-1)[sel].mean())

        I3 = np.eye(3)
        r["e_id"] = err(I3)
        est = estimate_ego_motion(ga, gb, valid=aperture_mask(ga))
        r["s_ok"], r["s_inl"], r["s_n"] = int(est.ok), est.inlier_ratio, est.n_tracks
        Hs = est.H if (est.ok and est.H is not None) else I3          # gate fails -> no motion
        r["e_sparse"] = err(Hs)
        r["e_dense"] = err(dfit["H"]) if dfit["H"] is not None else r["e_id"]
        r["e_dense_L"] = err(dfit["L_H"]) if dfit.get("L_H") is not None else r["e_id"]
        Ht, _ = fit_lattice(Fo, view & tis, 2.0)
        r["e_toolmask"] = err(Ht) if Ht is not None else r["e_id"]
        # RANSAC on the TRUE still set (sparse features restricted to R4, same gate as blind)
        still = cv2.resize(((res <= 4) & sel).astype(np.uint8) * 255, (W480, H480), interpolation=cv2.INTER_NEAREST)
        est_r = estimate_ego_motion(ga, gb, valid=cv2.bitwise_and(still, aperture_mask(ga)))
        r["still_ok"] = int(est_r.ok and est_r.H is not None)
        r["e_still_id"] = err(est_r.H) if r["still_ok"] else r["e_id"]
        r["e_still_blind"] = err(est_r.H) if r["still_ok"] else r["e_sparse"]
        Hf = lsq_homography(Fc, sel)
        r["e_hfloor"] = err(Hf) if Hf is not None else np.nan
        rows.append(r)
        pairs240["a"].append(a240); pairs240["b"].append(b240); pairs240["idx"].append((ia, ib))
        pairs240["Fcam"].append(Fc.astype(np.float16)); pairs240["sel"].append(sel)
        if len(rows) % 50 == 0:
            print(f"{seq.name}: {len(rows)} pairs (frame {ib})", flush=True)
    cap.release()
    with open(out / f"pairs_{seq.name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / f"pairs240_{seq.name}.npz", a=np.stack(pairs240["a"]), b=np.stack(pairs240["b"]),
                        idx=np.array(pairs240["idx"]), Fcam=np.stack(pairs240["Fcam"]), sel=np.stack(pairs240["sel"]))
    print(f"{seq.name}: done, {len(rows)} pairs", flush=True)


# -------------------------------------------------------------- pose drift
DFIELDS = ["seq", "a", "gap", "obs_med", "cam_med", "pose_res_med", "spike"]


def stage_drift(seq: Path, calib: dict, out: Path, n_starts: int, gaps: tuple, seed: int = 0):
    """How far apart may two frames be before kinematic relative motion stops
    predicting the image motion? Random starts; for each gap, the median
    residual between observed flow and pose-predicted camera flow on tissue."""
    out.mkdir(parents=True, exist_ok=True)
    cams = read_calib(seq / "StereoCalibration.ini")
    poses = read_poses(seq / "groundtruth.txt")
    oc = calib["official_convention"]
    rc = Rectifier(cams, oc["left_half"] == "bottom")
    conv, scale = oc["convention"], oc["trans_scale_to_mm"]
    keys = sorted(poses)
    steps = {}
    for a, b in zip(keys[:-1], keys[1:]):
        M = relative(poses[a], poses[b], conv, scale)
        steps[b] = (np.linalg.norm(M[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))))
    G = max(gaps)
    rng = np.random.default_rng(seed)
    cand = [a for a in keys if all(a + g in poses for g in gaps)]
    starts = sorted(rng.choice(cand, min(n_starts, len(cand)), replace=False).tolist())
    need = {a: None for a in starts}
    for a in starts:
        for g in gaps:
            need[a + g] = None
    cap = cv2.VideoCapture(str(video_of(seq)))
    frames, rows = {}, []
    for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        if not cap.grab():
            break
        if i not in need:
            continue
        ok, f = cap.retrieve()
        L, R = rc.split(f)
        frames[i] = (cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY), R if i in starts else None)
        for a in [a for a in starts if a + G == i]:
            ga, Ra = frames[a]
            gr = cv2.cvtColor(rc.rect(Ra, 1), cv2.COLOR_BGR2GRAY)
            depth = rc.K480[0, 0] * rc.baseline / disparity(ga, gr)
            view = cv2.resize(aperture_mask(ga), (W240, H240), interpolation=cv2.INTER_NEAREST) > 0
            tis = tool_mask(seq, a, rc)
            tis = np.ones_like(view) if tis is None else tis
            sel = view & tis & np.isfinite(depth[0::2, 0::2])
            if sel.sum() < 2000:
                continue
            a240 = cv2.resize(ga, (W240, H240), interpolation=cv2.INTER_AREA)
            for g in gaps:
                b240 = cv2.resize(frames[a + g][0], (W240, H240), interpolation=cv2.INTER_AREA)
                Fo = cv2.calcOpticalFlowFarneback(a240, b240, None, **FB) * 2.0
                Fc = camera_flow(depth, relative(poses[a], poses[a + g], conv, scale), rc.K480, rc.R1)
                ok = sel & np.isfinite(Fc).all(-1)
                spike = any(steps.get(j, (0, 0))[0] > 2.0 or steps.get(j, (0, 0))[1] > 1.0 for j in range(a + 1, a + g + 1))
                rows.append({"seq": seq.name, "a": a, "gap": g,
                             "obs_med": float(np.median(np.linalg.norm(Fo, axis=-1)[ok])),
                             "cam_med": float(np.median(np.linalg.norm(Fc, axis=-1)[ok])),
                             "pose_res_med": float(np.median(np.linalg.norm(Fo - Fc, axis=-1)[ok])), "spike": int(spike)})
        for k in [k for k in frames if k < i - G]:
            del frames[k]
    cap.release()
    with open(out / f"drift_{seq.name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=DFIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{seq.name}: drift done, {len(rows)} rows from {len(starts)} starts", flush=True)


# ---------------------------------------------------------------- interval
IFIELDS = ["seq", "a", "gap", "dt_s", "flow_med", "flow_p90", "static2", "c2", "c4", "c6",
           "res_med", "d_disp", "valid_frac", "tool_share"]


def stage_interval(seq: Path, out: Path, stride_s: float, gaps: tuple):
    """Pose-free Stage-A statistics (the exact CholecT50 measurement: dense_fit on
    480-px grey frames, no instrument masking) at several frame gaps."""
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_of(seq)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    every = max(1, int(round(fps * stride_s)))
    G = max(gaps)
    offs = (0,) + tuple(gaps)
    buf, rows = {}, []
    for i in range(n):
        if not cap.grab():
            break
        if not any(i - g >= 0 and (i - g) % every == 0 for g in offs):
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        h = f.shape[0] // 2                      # official: top half = left view
        g480 = cv2.resize(cv2.cvtColor(f[:h], cv2.COLOR_BGR2GRAY), (W480, H480), interpolation=cv2.INTER_AREA)
        buf[i] = g480
        for g in gaps:
            a = i - g
            if a < 0 or a % every or a not in buf:
                continue
            d = dense_fit(buf[a], g480)
            m = None
            for dd in (0, 1, -1):
                pth = seq / "masks" / f"{a + dd:06d}l.png"
                if pth.exists():
                    m = cv2.imread(str(pth), cv2.IMREAD_GRAYSCALE)
                    break
            rows.append({"seq": seq.name, "a": a, "gap": g, "dt_s": g / fps,
                         "flow_med": d["flow_med"], "flow_p90": d["flow_p90"], "static2": d["static_share"],
                         "c2": d["share_1"], "c4": d["share_2"], "c6": d["share_3"], "res_med": d["res_med"],
                         "d_disp": d["disp"], "valid_frac": d["valid_frac"],
                         "tool_share": float((m == 0).mean()) if m is not None else np.nan})
        for k in [k for k in buf if k < i - G]:
            del buf[k]
        if i % 3000 == 0:
            print(f"{seq.name}: frame {i}/{n}, {len(rows)} rows", flush=True)
    cap.release()
    with open(out / f"interval_{seq.name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=IFIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{seq.name}: interval done, {len(rows)} rows", flush=True)


# ----------------------------------------------------------------- summary
EST = {"sparse RANSAC (own gate)": "e_sparse", "dense fit, tight": "e_dense", "dense fit, loose": "e_dense_L",
       "dense fit, instruments masked": "e_toolmask", "RANSAC on true still set, fallback none": "e_still_id",
       "RANSAC on true still set, fallback blind": "e_still_blind", "best homography to true camera flow": "e_hfloor"}


def _q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"median": float(np.median(x)), "p25": float(np.percentile(x, 25)), "p75": float(np.percentile(x, 75)), "n": int(len(x))}


def _spearman(a, b):
    import pandas as pd
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    m = a.notna() & b.notna()
    return float(np.corrcoef(a[m].rank(), b[m].rank())[0, 1]) if m.sum() > 3 else None


def _boot(df, fn, n=1000, block_frames=3600, seed=0):
    """Block bootstrap (blocks = 60 s of one sequence) 95% interval of fn(df)."""
    blocks = (df["seq"].astype(str) + ":" + (df["a"] // block_frames).astype(str)).to_numpy()
    ub = np.unique(blocks)
    groups = {b: np.where(blocks == b)[0] for b in ub}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ix = np.concatenate([groups[b] for b in rng.choice(ub, len(ub), replace=True)])
        vals.append(fn(df.iloc[ix]))
    vals = np.asarray(vals, float)
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def _summ_gt(P):
    out = {}
    for name, sub in (("all", P), ("pose_valid", P[P["pose_valid"] == 1])):
        if not len(sub):
            continue
        d = {"n_pairs": int(len(sub)), "sequences": sorted(sub["seq"].unique().tolist()),
             "cam_med_px": _q(sub["cam_med"]), "obs_med_px": _q(sub["obs_med"]),
             "pose_res_med_px": _q(sub["pose_res_med"]), "tool_share": _q(sub["tool_share"]), "static2": _q(sub["static2"])}
        for t in (2, 4, 6):
            d[f"alpha{t}"], d[f"c{t}"] = _q(sub[f"alpha{t}"]), _q(sub[f"c{t}"])
        for col in ("alpha4", "c4"):
            d[f"share_{col}_ge_0.5"] = float((sub[col] >= 0.5).mean())
            d[f"share_{col}_ge_0.5_ci"] = _boot(sub, lambda x, col=col: (x[col] >= 0.5).mean())
        d["proxy_validity"] = {"spearman_c4_alpha4": _spearman(sub["c4"], sub["alpha4"]),
                               "spearman_c2_alpha2": _spearman(sub["c2"], sub["alpha2"]),
                               "median_c4_minus_alpha4": float(np.nanmedian(sub["c4"] - sub["alpha4"])),
                               "median_c2_minus_alpha2": float(np.nanmedian(sub["c2"] - sub["alpha2"]))}
        d["skill_by_camera_px"] = {}
        edges = [2.0, 5.0, 10.0, 20.0, np.inf]
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = sub[(sub["cam_med"] >= lo) & (sub["cam_med"] < hi)]
            if len(b) < 5:
                continue
            e0 = b["e_id"].mean()
            row = {"n": int(len(b)), "identity_err_px": float(e0), "alpha4_median": float(b["alpha4"].median()),
                   "c4_median": float(b["c4"].median()), "sparse_gate_pass": float(b["s_ok"].mean()),
                   "true_still_gate_pass": float(b["still_ok"].mean())}
            for lab, col in EST.items():
                row[lab] = {"skill": float(1 - b[col].mean() / e0), "err_px": float(b[col].mean()),
                            "ci": _boot(b, lambda x, col=col: 1 - x[col].mean() / x["e_id"].mean(), n=500)}
            d["skill_by_camera_px"][f"{lo:g}-{hi:g}"] = row
        out[name] = d
    return out


def _summ_interval(I):
    out = {}
    for g, sub in I.groupby("gap"):
        sub = sub[np.isfinite(sub["c4"])]
        if not len(sub):
            continue
        d = {"dt_s": float(sub["dt_s"].iloc[0]), "n": int(len(sub)), "sequences": sorted(sub["seq"].unique().tolist()),
             "flow_med_px": _q(sub["flow_med"]), "c2": _q(sub["c2"]), "c4": _q(sub["c4"]), "c6": _q(sub["c6"]),
             "static2": _q(sub["static2"]), "res_med_px": _q(sub["res_med"]), "tool_share": _q(sub["tool_share"]),
             "share_c4_ge_0.5": float((sub["c4"] >= 0.5).mean()),
             "share_c4_ge_0.5_ci": _boot(sub, lambda x: (x["c4"] >= 0.5).mean()),
             "share_static_majority": float((sub["static2"] >= 0.5).mean())}
        d["c4_by_flow_px"] = {}
        edges = [0.0, 5.0, 10.0, 20.0, np.inf]
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = sub[(sub["flow_med"] >= lo) & (sub["flow_med"] < hi)]
            if len(b) >= 5:
                d["c4_by_flow_px"][f"{lo:g}-{hi:g}"] = {"n": int(len(b)), "c4_median": float(b["c4"].median()),
                                                        "share_c4_ge_0.5": float((b["c4"] >= 0.5).mean())}
        out[str(int(g))] = d
    return out


def stage_summary(out: Path):
    import pandas as pd
    res = {}
    gt = sorted(out.glob("pairs_*.csv"))
    if gt:
        res["ground_truth_pairs"] = _summ_gt(pd.concat([pd.read_csv(f) for f in gt], ignore_index=True))
    dr = sorted(out.glob("drift_*.csv"))
    if dr:
        D = pd.concat([pd.read_csv(f) for f in dr], ignore_index=True)
        D = D[(D["spike"] == 0) & (D["cam_med"] > 2)]
        res["pose_drift"] = {str(int(g)): {"n": int(len(d)), "sequences": sorted(d["seq"].unique().tolist()),
                                           "obs_med_px": _q(d["obs_med"]), "cam_med_px": _q(d["cam_med"]),
                                           "pose_res_med_px": _q(d["pose_res_med"]),
                                           "share_pose_closer_than_zero": float((d["pose_res_med"] < d["obs_med"]).mean()),
                                           "res_over_obs_median": float(np.median(d["pose_res_med"] / d["obs_med"]))}
                             for g, d in D.groupby("gap")}
    iv = sorted(out.glob("interval_*.csv"))
    if iv:
        res["interval"] = _summ_interval(pd.concat([pd.read_csv(f) for f in iv], ignore_index=True))
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:5000])


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "calib":
        stage_calib(Path(sys.argv[2]), Path(sys.argv[3]))
    elif st == "run":
        stage_run(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4]),
                  float(sys.argv[5]) if len(sys.argv) > 5 else 0.5, int(sys.argv[6]) if len(sys.argv) > 6 else 3)
    elif st == "interval":
        stage_interval(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 1.0,
                       tuple(int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "1,3,10,30,60").split(",")))
    elif st == "summary":
        stage_summary(Path(sys.argv[2]))
    elif st == "drift":
        stage_drift(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4]),
                    int(sys.argv[5]) if len(sys.argv) > 5 else 300,
                    tuple(int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "3,10,30,60").split(",")))
