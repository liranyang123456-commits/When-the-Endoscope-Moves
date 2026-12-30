"""Continuous Camera & Ego-Compensated Surgical Instrument Trajectory Recovery on StereoMIS.

Evaluates across all 10 time-aligned da Vinci Xi sequences (excluding P2_6, and the frame ranges
in which stereomis_sync_check.py finds that the released kinematics do not belong to the video):
  1. Continuous 5-second camera trajectory reconstruction (20 Hz):
     - Identity (zero motion)
     - 1-s direct sparse LK+RANSAC chained every 1 s
     - 1-s direct dense Farneback chained every 1 s
     - 20-Hz chained Farneback homographies
     - 20-Hz chained sparse LK+RANSAC homographies
     Scored against da Vinci forward-kinematics ground truth projected at scene depth
     (ATE = mean trajectory error over all 5-s timestamps, FDE = endpoint error at 5 s,
     and Trajectory Skill = 1 - ATE / ATE_identity).
  2. Ego-Motion-Compensated Surgical Instrument Trajectory Recovery:
     - Extracts binary instrument masks (`masks/*l.png`, every 2nd frame) to track
       instrument centroid & distal tip trajectory in camera coordinates u_inst(t).
     - Maps u_inst(t) into the stabilized reference tissue coordinate frame (t=0)
       via inverse cumulative homographies H_0<-t: raw (uncompensated), 1-s sparse,
       20-Hz chained sparse, and ground-truth da Vinci kinematics (oracle reference).
     - Reports Instrument Trajectory ATE (px) and Compensation Skill vs. raw.

Every RANSAC fit is repeated N_DRAWS times on shuffled correspondences and draw k of all
steps forms chain k, so each error is a mean over N_DRAWS independent chains. A single
OpenCV call is one arbitrary draw, and over 100 chained steps that draw alone moves the
data-set mean by a few tenths of a pixel (and changes with the OpenCV version).

Usage: python scripts/stereomis_trajectory.py [out_dir] [--raft <dir with H_<seq>.npz>]
Outputs (default out_dir results/stereomis/trajectory):
  results/stereomis/trajectory/summary.json
  results/stereomis/trajectory/sample_clips.npz (for high-res trajectory plotting)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import stereomis_gt as g  # noqa: E402
from egomotion.ego_estimator import aperture_mask, dense_homography_draws, ego_motion_draws  # noqa: E402

SEQS = ("P1", "P2_0", "P2_1", "P2_2", "P2_3", "P2_4", "P2_5", "P2_7", "P2_8", "P3")
WINDOW_S = 5.0
STEP_HZ = 20.0
STRIDE_S = 8.0
N_DRAWS = 20                     # independent RANSAC draws per fit; every reported error is their mean
MAX_TOOL_FRAC = 0.5
RAFT_DIR = None                  # set by --raft <dir>: adds chained-RAFT rows (H_<seq>.npz from stereomis_raft_flow.py)


def mask_centroid_and_tip(mask_path: Path, h480: int, w480: int):
    """Return (area_frac, centroid_xy, tip_xy) of the dominant surgical instrument at 480x600."""
    if not mask_path.exists():
        return 0.0, None, None
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return 0.0, None, None
    # StereoMIS convention: 0 = instrument; background is 255 in P1/P2 but 1 in P3, so test for zero
    inst = (m == 0).astype(np.uint8)
    if inst.mean() > MAX_TOOL_FRAC:  # whole-view masks mark frames with the scope inside the trocar
        return 0.0, None, None
    inst = cv2.resize(inst, (w480, h480), interpolation=cv2.INTER_NEAREST)
    # Exclude black borders if any
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inst, connectivity=8)
    if num_labels <= 1:
        return 0.0, None, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    area = int(areas[best - 1])
    if area < 350:  # ignore tiny speckles
        return 0.0, None, None
    cx, cy = centroids[best]
    ys, xs = np.where(labels == best)
    # Distal tip: point on instrument mask furthest from image border (deepest into operative field)
    border_dist = np.minimum(np.minimum(xs, w480 - 1 - xs), np.minimum(ys, h480 - 1 - ys))
    tip_idx = int(np.argmax(border_dist))
    tip = np.array([float(xs[tip_idx]), float(ys[tip_idx])], dtype=np.float64)
    cen = np.array([float(cx), float(cy)], dtype=np.float64)
    return float(area) / float(h480 * w480), cen, tip


def apply_H_pts(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """pts: (..., 2) -> mapped (..., 2)."""
    orig = pts.shape
    p = pts.reshape(-1, 2)
    ph = np.concatenate([p, np.ones((len(p), 1), dtype=np.float64)], axis=1)
    q = ph @ H.T
    w = np.where(np.abs(q[:, 2:3]) < 1e-8, 1e-8, q[:, 2:3])
    return (q[:, :2] / w).reshape(orig)


def gt_camera_homography(Ta, Tb, K480, R1, depth_med_mm: float, conv: str, scale: float) -> np.ndarray:
    """Approximate 2D camera homography prev->cur at median scene depth Z (fronto-parallel plane).
    Also returns exact 3D camera-induced flow at a given 2D point via back-projection at Z."""
    M = g.relative(Ta, Tb, conv, scale)  # camera_a -> camera_b in mm
    R = R1 @ M[:3, :3] @ R1.T
    t = R1 @ M[:3, 3]
    # Planar homography for plane Z = depth_med_mm (n = [0, 0, 1]^T, d = Z)
    H = K480 @ (R + np.outer(t, np.array([0.0, 0.0, 1.0])) / max(depth_med_mm, 15.0)) @ np.linalg.inv(K480)
    return H / H[2, 2]


def chain(H: np.ndarray, H_cum: np.ndarray) -> np.ndarray:
    P = H @ H_cum
    return P / P[2, 2]


def sparse_draws(prev, cur, seed):
    """(accepted homographies or None, one per RANSAC draw) of the sparse LK estimator."""
    return [e.H if e.ok and e.H is not None and np.isfinite(e.H).all() else None
            for e in ego_motion_draws(prev, cur, N_DRAWS, seed, valid=aperture_mask(prev))]


def dense_draws(prev, cur, seed):
    return dense_homography_draws(prev, cur, N_DRAWS, seed)


def chains(fdict, pts, estimator):
    """N_DRAWS cumulative homography lists over the frames ``pts`` and the mean step acceptance rate.
    A rejected step contributes the identity."""
    H = [[np.eye(3)] for _ in range(N_DRAWS)]
    ok = 0
    for u, v in zip(pts[:-1], pts[1:]):
        for k, Hk in enumerate(estimator(fdict[u], fdict[v], u)):
            ok += Hk is not None
            H[k].append(chain(np.eye(3) if Hk is None else Hk, H[k][-1]))
    return H, ok / max(1, N_DRAWS * (len(pts) - 1))


def prepare_sequence(seq_name: str):
    """The 5-s windows of one sequence, its decoded rectified gray frames and the GT context."""
    cv2.setNumThreads(1)
    base = Path(__file__).resolve().parents[1]
    deltas = json.loads((base / "results/stereomis/gt1s_aligned/deltas.json").read_text())
    dl = int(deltas[seq_name])
    seq_dir = base / "data/raw/stereomis_x/StereoMIS_0_0_1" / seq_name
    calib = json.loads((base / f"results/stereomis/calib_{seq_name}.json").read_text())
    oc = calib["official_convention"]
    rc = g.Rectifier(g.read_calib(seq_dir / "StereoCalibration.ini"), oc["left_half"] == "bottom")
    poses = g.read_poses(seq_dir / "groundtruth.txt")
    Z = np.load(base / f"results/stereomis/gt1s/pairs_{seq_name}.npz")
    fps = float(Z["fps"])
    K480, R1 = Z["K480"], Z["R1"]
    # Median stereo depth for this sequence (mm)
    d_vals = Z["D"][np.isfinite(Z["D"]) & (Z["D"] > 10.0) & (Z["D"] < 250.0)]
    z_med = float(np.median(d_vals)) if len(d_vals) > 0 else 75.0

    step_20 = max(1, int(round(fps / STEP_HZ)))
    step_1s = max(1, int(round(fps)))
    win_frames = int(round(WINDOW_S * fps))
    stride_frames = int(round(STRIDE_S * fps))
    max_pose_idx = max(poses.keys())

    # Enumerate candidate 5-s windows with smooth kinematics that belong to the video
    windows = []
    a = max(10, -dl + 10)
    while a + win_frames + dl + 2 < max_pose_idx:
        pts_20 = list(range(a, a + win_frames, step_20))
        if pts_20[-1] != a + win_frames:
            pts_20.append(a + win_frames)
        # Verify pose existence and absence of kinematic spikes
        ok_pose = g.is_synced(seq_name, a, a + win_frames)
        for j in range(len(pts_20) - 1 if ok_pose else 0):
            p0, p1 = pts_20[j] + dl, pts_20[j + 1] + dl
            if p0 not in poses or p1 not in poses:
                ok_pose = False; break
            M = g.relative(poses[p0], poses[p1], oc["convention"], oc["trans_scale_to_mm"])
            dt_mm = float(np.linalg.norm(M[:3, 3]))
            ang = float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
            if dt_mm > 15.0 or ang > 12.0:
                ok_pose = False; break
        if ok_pose:
            windows.append((a, pts_20))
        a += stride_frames
    if len(windows) > 18:
        idx_sub = np.linspace(0, len(windows) - 1, 18).astype(int)
        windows = [windows[i] for i in idx_sub]

    need_frames = sorted({f for _, pts in windows for f in pts})
    if not need_frames:
        return None

    # Decode required frames once sequentially
    cap = cv2.VideoCapture(str(g.video_of(seq_dir)))
    fdict = {}
    need_set = set(need_frames)
    max_f = need_frames[-1]
    for i in range(max_f + 1):
        if not cap.grab():
            break
        if i in need_set:
            ok, fr = cap.retrieve()
            if ok:
                L, _ = rc.split(fr)
                fdict[i] = cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY)
    cap.release()
    return dict(seq_dir=seq_dir, poses=poses, dl=dl, oc=oc, K480=K480, R1=R1, z_med=z_med, fps=fps,
                windows=windows, fdict=fdict)


def raft_estimator(seq_name: str):
    """Look-up estimator over chained-RAFT homography draws precomputed by stereomis_raft_flow.py,
    or None when RAFT_DIR is unset or has no file for this sequence."""
    if RAFT_DIR is None or not (RAFT_DIR / f"H_{seq_name}.npz").exists():
        return None
    Z = np.load(RAFT_DIR / f"H_{seq_name}.npz")
    look = {(int(u), int(v)): Hs for (u, v), Hs in zip(Z["pairs"], Z["H"])}
    return look


def chains_by_index(look, pts):
    """``chains`` over precomputed draws keyed by (frame u, frame v); NaN draws are rejected steps."""
    H = [[np.eye(3)] for _ in range(N_DRAWS)]
    ok = 0
    for u, v in zip(pts[:-1], pts[1:]):
        for k, Hk in enumerate(look[(u, v)]):
            good = np.isfinite(Hk).all()
            ok += good
            H[k].append(chain(Hk if good else np.eye(3), H[k][-1]))
    return H, ok / max(1, N_DRAWS * (len(pts) - 1))


def run_sequence(seq_name: str):
    ctx = prepare_sequence(seq_name)
    if ctx is None:
        return [], [], []
    seq_dir, poses, dl, oc, K480, R1, z_med, fps, windows, fdict = (ctx[k] for k in (
        "seq_dir", "poses", "dl", "oc", "K480", "R1", "z_med", "fps", "windows", "fdict"))
    look = raft_estimator(seq_name)

    # Probe grid in central interior (5x5 grid inside 20%..80% of 480x600)
    gx = np.linspace(g.W480 * 0.2, g.W480 * 0.8, 5)
    gy = np.linspace(g.H480 * 0.2, g.H480 * 0.8, 5)
    xx, yy = np.meshgrid(gx, gy)
    probe_pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    center_pt = np.array([[g.W480 * 0.5, g.H480 * 0.5]], dtype=np.float64)

    rows = []
    saved_clips, draw_rows = [], []
    mdir = seq_dir / "masks"

    for a0, pts_20 in windows:
        if not all(p in fdict for p in pts_20):
            continue
        n_steps = len(pts_20) - 1
        # 1. Compute 20-Hz step warps and 1-s direct warps; every RANSAC fit is drawn N_DRAWS times and
        #    draw k of every step forms chain k
        H_gt_cum = [np.eye(3)]
        for j in range(n_steps):
            Hgt = gt_camera_homography(poses[pts_20[j] + dl], poses[pts_20[j + 1] + dl], K480, R1, z_med,
                                       oc["convention"], oc["trans_scale_to_mm"])
            H_gt_cum.append(chain(Hgt, H_gt_cum[-1]))
        # 1-s direct keyframes (every ~1 s inside the 5-s window)
        kf_idx = [0]
        while kf_idx[-1] < n_steps:
            kf_idx.append(min(n_steps, kf_idx[-1] + int(round(STEP_HZ))))
        sp20, ok20 = chains(fdict, pts_20, sparse_draws)
        fb20, _ = chains(fdict, pts_20, dense_draws)
        kf = [pts_20[i] for i in kf_idx]
        sp1s, ok1s = chains(fdict, kf, sparse_draws)
        fb1s, _ = chains(fdict, kf, dense_draws)
        if look is not None:
            rf20, okrf = chains_by_index(look, pts_20)
            rf1s, _ = chains_by_index(look, [pts_20[i] for i in kf_idx])

        # Evaluate camera trajectory ATE / FDE on the 1-s keyframe timestamps (fair for both 1-s & 20-Hz)
        gt_kf = [H_gt_cum[i] for i in kf_idx]

        def cam_err(H_list):
            errs = [float(np.linalg.norm(apply_H_pts(Hh, probe_pts) - apply_H_pts(Hg, probe_pts), axis=1).mean())
                    for Hh, Hg in zip(H_list[1:], gt_kf[1:])]
            return float(np.mean(errs)), errs[-1]

        ate_id, fde_id = cam_err([np.eye(3)] * len(kf_idx))
        draws = []
        for k in range(N_DRAWS):
            d = {}
            methods = [("sp1s", sp1s[k]), ("fb1s", fb1s[k]), ("sp20", [sp20[k][i] for i in kf_idx]),
                       ("fb20", [fb20[k][i] for i in kf_idx])]
            if look is not None:
                methods += [("rf1s", rf1s[k]), ("rf20", [rf20[k][i] for i in kf_idx])]
            for name, Hs in methods:
                d[f"cam_ate_{name}"], d[f"cam_fde_{name}"] = cam_err(Hs)
            draws.append(d)
        # the draw closest to the mean camera error stands for the window in example plots
        m = np.mean([d["cam_ate_sp20"] for d in draws])
        k_typ = int(np.argmin([abs(d["cam_ate_sp20"] - m) for d in draws]))

        # 2. Surgical instrument trajectory stabilization (map camera-frame tip/centroid -> t=0 tissue frame)
        # Masks exist on odd frames (or nearest available +-1 frame)
        inst_t_idx, raw_cen, raw_tip = [], [], []
        for j, fnum in enumerate(pts_20):
            mp = mdir / f"{fnum:06d}l.png"
            if not mp.exists():
                mp = mdir / f"{fnum + 1:06d}l.png"
            if not mp.exists():
                mp = mdir / f"{max(0, fnum - 1):06d}l.png"
            af, cen, tip = mask_centroid_and_tip(mp, g.H480, g.W480)
            if cen is not None and af > 0.004:
                inst_t_idx.append(j)
                raw_cen.append(cen)
                raw_tip.append(tip)

        n_inst_pts = len(inst_t_idx)
        inst_raw_cen = inst_raw_tip = np.nan
        for d in draws:
            d.update(inst_ate_sp1s_cen=np.nan, inst_ate_sp20_cen=np.nan, inst_ate_fb20_cen=np.nan,
                     inst_ate_sp20_tip=np.nan)
        # Instrument trajectory at all 20-Hz steps, relative to the first visible instrument frame
        gt_cen_traj = sp20_cen_traj = raw_cen_traj = None
        if n_inst_pts >= 20:
            raw_c, raw_t = np.stack(raw_cen), np.stack(raw_tip)

            def to_tissue(H_list, pts, idx):
                """Camera-frame positions mapped into the tissue frame of t = 0, relative to the first one."""
                q = np.stack([apply_H_pts(np.linalg.inv(H_list[j]), pts[i:i + 1])[0] for i, j in enumerate(idx)])
                return q - q[0:1]

            def ate(x, y):
                return float(np.linalg.norm(x - y, axis=1).mean())

            raw_c_rel, raw_t_rel = raw_c - raw_c[0:1], raw_t - raw_t[0:1]
            gt_c_rel, gt_t_rel = to_tissue(H_gt_cum, raw_c, inst_t_idx), to_tissue(H_gt_cum, raw_t, inst_t_idx)
            inst_raw_cen, inst_raw_tip = ate(raw_c_rel, gt_c_rel), ate(raw_t_rel, gt_t_rel)
            for k, d in enumerate(draws):
                c20 = to_tissue(sp20[k], raw_c, inst_t_idx)
                d["inst_ate_sp20_cen"] = ate(c20, gt_c_rel)
                d["inst_ate_sp20_tip"] = ate(to_tissue(sp20[k], raw_t, inst_t_idx), gt_t_rel)
                d["inst_ate_fb20_cen"] = ate(to_tissue(fb20[k], raw_c, inst_t_idx), gt_c_rel)
                if look is not None:
                    d["inst_ate_rf20_cen"] = ate(to_tissue(rf20[k], raw_c, inst_t_idx), gt_c_rel)
                # 1-s direct sparse evaluated at matching keyframes
                kf_map = dict(zip(kf_idx, sp1s[k]))
                e = [float(np.linalg.norm(apply_H_pts(np.linalg.inv(kf_map[j]), raw_c[i:i + 1])[0] - raw_c[0]
                                          - gt_c_rel[i])) for i, j in enumerate(inst_t_idx) if j in kf_map]
                if len(e) >= 2:
                    d["inst_ate_sp1s_cen"] = float(np.mean(e))
                if k == k_typ:
                    sp20_cen_traj = c20
            gt_cen_traj, raw_cen_traj = gt_c_rel, raw_c_rel

        mean = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
        rows.append({
            "seq": seq_name, "start_frame": a0, "fps": fps, "n_steps": n_steps,
            "step_ok_20hz": ok20, "step_ok_1s": ok1s, **({"step_ok_raft20": okrf} if look is not None else {}),
            "cam_ate_id": ate_id, "cam_fde_id": fde_id,
            **{k: mean[k] for k in mean if k.startswith("cam_")},
            "n_inst_pts": n_inst_pts,
            "inst_ate_raw_cen": inst_raw_cen, "inst_ate_raw_tip": inst_raw_tip,
            **{k: mean[k] for k in mean if k.startswith("inst_")},
        })
        draw_rows.extend({"seq": seq_name, "start_frame": a0, "draw": k, **d} for k, d in enumerate(draws))

        # Keep high-motion example clips with strong instrument tracking for visualization
        if ate_id >= 40.0 and n_inst_pts >= 40 and gt_cen_traj is not None:
            cam_gt_xy = np.stack([apply_H_pts(H, center_pt)[0] - center_pt[0] for H in H_gt_cum])
            cam_sp20_xy = np.stack([apply_H_pts(H, center_pt)[0] - center_pt[0] for H in sp20[k_typ]])
            cam_sp1s_xy = np.stack([apply_H_pts(H, center_pt)[0] - center_pt[0] for H in sp1s[k_typ]])
            saved_clips.append({
                "seq": seq_name, "start_frame": a0, "ate_id": ate_id, "ate_sp20": draws[k_typ]["cam_ate_sp20"],
                "inst_ate_raw": inst_raw_cen, "inst_ate_sp20": draws[k_typ]["inst_ate_sp20_cen"],
                "cam_gt_xy": cam_gt_xy, "cam_sp20_xy": cam_sp20_xy, "cam_sp1s_xy": cam_sp1s_xy,
                "inst_gt_xy": gt_cen_traj, "inst_sp20_xy": sp20_cen_traj, "inst_raw_xy": raw_cen_traj,
                "inst_t_idx": np.array(inst_t_idx),
            })

    return rows, saved_clips, draw_rows


def _set_raft(d):
    global RAFT_DIR
    RAFT_DIR = d


def summarize(df: pd.DataFrame, col_id: str, cols: dict[str, str]):
    e0 = float(df[col_id].mean())
    out = {"n": int(len(df)), "baseline_err_px": e0}
    for name, c in cols.items():
        v = df[c].dropna()
        if len(v) == 0:
            continue
        err = float(v.mean())
        out[name] = {"err_px": err, "skill": float(1.0 - err / e0) if e0 > 0 else np.nan}
    return out


def main():
    t0 = time.time()
    base = Path(__file__).resolve().parents[1]
    all_rows, all_clips, all_draws = [], [], []
    global RAFT_DIR
    args = sys.argv[1:]
    if "--raft" in args:
        i = args.index("--raft")
        RAFT_DIR = Path(args[i + 1]).resolve()
        del args[i:i + 2]
    with ProcessPoolExecutor(max_workers=6, initializer=_set_raft, initargs=(RAFT_DIR,)) as ex:
        for seq_name, (r, cl, dr) in zip(SEQS, ex.map(run_sequence, SEQS)):
            print(f"{seq_name:5s}: {len(r):2d} 5-s windows ({len(cl)} high-motion clips) [{time.time()-t0:.1f}s]", flush=True)
            all_rows.extend(r)
            all_clips.extend(cl)
            all_draws.extend(dr)

    df = pd.DataFrame(all_rows)
    out_dir = Path(args[0]) if args else base / "results/stereomis/trajectory"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "windows_5s.csv", index=False)
    dd = pd.DataFrame(all_draws)
    dd.to_csv(out_dir / "windows_5s_draws.csv", index=False)

    cam_cols = {"sparse_1s": "cam_ate_sp1s", "fb_1s": "cam_ate_fb1s", "sparse_20hz": "cam_ate_sp20", "fb_20hz": "cam_ate_fb20"}
    cam_fde_cols = {"sparse_1s": "cam_fde_sp1s", "fb_1s": "cam_fde_fb1s", "sparse_20hz": "cam_fde_sp20", "fb_20hz": "cam_fde_fb20"}
    inst_cols = {"sparse_1s": "inst_ate_sp1s_cen", "sparse_20hz": "inst_ate_sp20_cen", "fb_20hz": "inst_ate_fb20_cen"}
    if "cam_ate_rf20" in df:
        cam_cols.update(raft_1s="cam_ate_rf1s", raft_20hz="cam_ate_rf20")
        cam_fde_cols.update(raft_1s="cam_fde_rf1s", raft_20hz="cam_fde_rf20")
        inst_cols.update(raft_20hz="inst_ate_rf20_cen")

    df_inst = df.dropna(subset=["inst_ate_raw_cen", "inst_ate_sp20_cen"])
    res = {
        "window_s": WINDOW_S,
        "opencv": cv2.__version__,
        "ransac_draws": N_DRAWS,
        # SD over draws of each data-set mean (px): the standard error of the tables is this / sqrt(N_DRAWS)
        "single_draw_sd_px": {c: float(dd.groupby("draw")[c].mean().std(ddof=1))
                              for c in dd.columns if c not in ("seq", "start_frame", "draw")},
        "n_windows": int(len(df)),
        "n_inst_windows": int(len(df_inst)),
        "step_ok_20hz_mean": float(df["step_ok_20hz"].mean()),
        "step_ok_1s_mean": float(df["step_ok_1s"].mean()),
        **({"step_ok_raft20_mean": float(df["step_ok_raft20"].mean())} if "step_ok_raft20" in df else {}),
        "camera_ate_all": summarize(df, "cam_ate_id", cam_cols),
        "camera_fde_all": summarize(df, "cam_fde_id", cam_fde_cols),
        "camera_ate_by_speed": {
            "calm_lt30px": summarize(df[df["cam_ate_id"] < 30.0], "cam_ate_id", cam_cols),
            "moderate_30_80px": summarize(df[(df["cam_ate_id"] >= 30.0) & (df["cam_ate_id"] < 80.0)], "cam_ate_id", cam_cols),
            "fast_ge80px": summarize(df[df["cam_ate_id"] >= 80.0], "cam_ate_id", cam_cols),
            "moving_ge30px": summarize(df[df["cam_ate_id"] >= 30.0], "cam_ate_id", cam_cols),
        },
        "instrument_traj_all": summarize(df_inst, "inst_ate_raw_cen", inst_cols),
        "instrument_traj_tip_all": summarize(df_inst, "inst_ate_raw_tip", {"sparse_20hz": "inst_ate_sp20_tip"}),
        "instrument_traj_by_speed": {
            "calm_lt30px": summarize(df_inst[df_inst["cam_ate_id"] < 30.0], "inst_ate_raw_cen", inst_cols),
            "moving_ge30px": summarize(df_inst[df_inst["cam_ate_id"] >= 30.0], "inst_ate_raw_cen", inst_cols),
            "fast_ge80px": summarize(df_inst[df_inst["cam_ate_id"] >= 80.0], "inst_ate_raw_cen", inst_cols),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1))

    # Save best representative clip for figure
    if all_clips:
        best = max(all_clips, key=lambda c: (c["inst_ate_raw"] - c["inst_ate_sp20"]) + 0.5 * (c["ate_id"] - c["ate_sp20"]))
        np.savez_compressed(
            out_dir / "best_clip.npz",
            seq=best["seq"], start_frame=best["start_frame"],
            ate_id=best["ate_id"], ate_sp20=best["ate_sp20"],
            inst_ate_raw=best["inst_ate_raw"], inst_ate_sp20=best["inst_ate_sp20"],
            cam_gt_xy=best["cam_gt_xy"], cam_sp20_xy=best["cam_sp20_xy"], cam_sp1s_xy=best["cam_sp1s_xy"],
            inst_gt_xy=best["inst_gt_xy"], inst_sp20_xy=best["inst_sp20_xy"], inst_raw_xy=best["inst_raw_xy"],
            inst_t_idx=best["inst_t_idx"],
        )
        print(f"Best clip: {best['seq']}@{best['start_frame']} cam ATE {best['ate_id']:.1f}->{best['ate_sp20']:.1f} px, inst ATE {best['inst_ate_raw']:.1f}->{best['inst_ate_sp20']:.1f} px")

    print("\n=== StereoMIS 5-s Continuous Trajectory Summary ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
