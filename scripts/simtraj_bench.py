"""SimTraj-Bench: Multi-frame Continuous Camera & Instrument Trajectory + Motion Pattern Benchmark.

Extends Simulator v3 (surg_sim.py) to 20-frame (5-second) continuous surgical video clips
across all 6 articulated instrument motion patterns (sweep, grasp_cycle, pull,
dissect_oscillate, insert, withdraw) and 3 camera motion regimes (calm L1, moderate L2,
fast L3) under realistic non-rigid background deformation.

Evaluates:
  1. Continuous camera trajectory ATE / FDE & Skill (Identity vs. 1-s direct sparse vs.
     video-rate chained sparse homographies).
  2. Ego-motion-compensated surgical instrument tip trajectory ATE & Stabilization Skill
     (raw camera-frame trajectory vs. 1-s compensated vs. chained-warp compensated vs. oracle).
  3. 6-class surgical instrument motion-pattern recognition accuracy from extracted tip
     trajectory kinematics (velocity, acceleration, path length, bounding box, curvature,
     radial extension) before vs. after camera ego-motion compensation, across camera
     policies (follows, independent, anti) to test both M1 and M2 in trajectory space.

Outputs:
  results/simtraj/summary.json
  results/simtraj/sample_clip.npz
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import zlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from egomotion import surg_sim as SS  # noqa: E402
from egomotion.ego_estimator import aperture_mask, apply_h, estimate_ego_motion  # noqa: E402

PATTERNS = ["sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw"]
N_FRAMES = 20
HIMG, WIMG = 240, 320


def load_textures(base: Path) -> list[np.ndarray]:
    """Load real laparoscopic tissue textures from available local frames."""
    tex = []
    for p in sorted((base / "data/smoke/data").rglob("*.png")):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is not None:
            tex.append(cv2.resize(im, (WIMG, HIMG), interpolation=cv2.INTER_AREA))
    if len(tex) < 8:
        # Also sample real endoscopic frames from StereoMIS if smoke has few
        for p in sorted((base / "data/raw").glob("stereomis*.jpg")):
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is not None:
                tex.append(cv2.resize(im, (WIMG, HIMG), interpolation=cv2.INTER_AREA))
    if not tex:
        rng = np.random.default_rng(0)
        for _ in range(12):
            t = rng.integers(80, 180, (HIMG, WIMG, 3), dtype=np.uint8)
            tex.append(cv2.GaussianBlur(t, (9, 9), 2.5))
    return tex


def extract_mask_tip_and_centroid(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return None, None
    cx, cy = float(xs.mean()), float(ys.mean())
    # Distal tip: point furthest from border
    h, w = mask.shape
    bd = np.minimum(np.minimum(xs, w - 1 - xs), np.minimum(ys, h - 1 - ys))
    ti = int(np.argmax(bd))
    return np.array([cx, cy], dtype=np.float64), np.array([float(xs[ti]), float(ys[ti])], dtype=np.float64)


def apply_H_pt(H: np.ndarray, pt: np.ndarray) -> np.ndarray:
    v = H @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    return v[:2] / (v[2] if abs(v[2]) > 1e-8 else 1e-8)


def traj_features(pts: np.ndarray) -> np.ndarray:
    """Kinematic trajectory descriptor (24-d) for 6-class instrument motion recognition."""
    # pts: (T, 2) relative trajectory
    p = pts - pts[0:1]
    v = np.diff(p, axis=0)                  # (T-1, 2)
    spd = np.linalg.norm(v, axis=1)         # (T-1,)
    a = np.diff(v, axis=0)                  # (T-2, 2)
    acc = np.linalg.norm(a, axis=1)
    # Dominant axis alignment, oscillation zero-crossings, net vs total path
    dx, dy = v[:, 0], v[:, 1]
    zc_x = float(((dx[:-1] * dx[1:]) < 0).mean())
    zc_y = float(((dy[:-1] * dy[1:]) < 0).mean())
    path_len = float(spd.sum())
    net_disp = float(np.linalg.norm(p[-1]))
    straightness = net_disp / (path_len + 1e-6)
    # Radial distance progression (captures insert vs withdraw)
    r = np.linalg.norm(pts - np.array([WIMG / 2.0, HIMG / 2.0]), axis=1)
    dr = np.diff(r)
    # Spectral energy (low vs high frequency oscillation)
    fft_x = np.abs(np.fft.rfft(p[:, 0]))
    fft_y = np.abs(np.fft.rfft(p[:, 1]))
    hi_ratio = float((fft_x[3:].sum() + fft_y[3:].sum()) / (fft_x[1:].sum() + fft_y[1:].sum() + 1e-6))
    return np.array([
        float(spd.mean()), float(spd.std()), float(np.median(spd)), float(np.percentile(spd, 90)),
        float(acc.mean()), float(acc.std()),
        float(p[:, 0].std()), float(p[:, 1].std()),
        float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])),
        float(p[-1, 0]), float(p[-1, 1]), net_disp, path_len, straightness,
        zc_x, zc_y, hi_ratio,
        float(dr.mean()), float(dr.std()), float(r[-1] - r[0]),
        float(dx.mean()), float(dy.mean()),
        float(np.corrcoef(p[:, 0], np.arange(len(p)))[0, 1]) if p[:, 0].std() > 1e-6 else 0.0,
    ], dtype=np.float64)


def ridge_classify(Xtr, ytr, Xte, yte, reg: float = 1.0) -> float:
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-6
    Atr = np.concatenate([(Xtr - mu) / sd, np.ones((len(Xtr), 1))], axis=1)
    Ate = np.concatenate([(Xte - mu) / sd, np.ones((len(Xte), 1))], axis=1)
    Y = np.eye(len(PATTERNS))[ytr]
    I = np.eye(Atr.shape[1]); I[-1, -1] = 0.0
    W = np.linalg.solve(Atr.T @ Atr + reg * I, Atr.T @ Y)
    pred = (Ate @ W).argmax(axis=1)
    return float((pred == yte).mean())


def run_clip(cfg: SS.SceneConfig, texture: np.ndarray):
    clip = SS.render_clip(cfg, texture)
    frames = clip["frames"]
    imasks = clip["instrument_masks"]
    ego_Hs = clip["ego_H"]  # ref -> frame i
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    # Relative camera homographies from frame 0 -> frame t
    H0_inv = np.linalg.inv(ego_Hs[0])
    H_gt = [(H @ H0_inv) / (H @ H0_inv)[2, 2] for H in ego_Hs]

    # Video-rate chained sparse homographies (step = 1)
    H_ch = [np.eye(3)]
    ok_ch = 0
    for t in range(N_FRAMES - 1):
        ap = aperture_mask(grays[t])
        est = estimate_ego_motion(grays[t], grays[t + 1], valid=ap)
        Hs = est.H if (est.ok and est.H is not None and np.isfinite(est.H).all()) else np.eye(3)
        if est.ok:
            ok_ch += 1
        Hc = Hs @ H_ch[-1]
        H_ch.append(Hc / Hc[2, 2])

    # Keyframe direct sparse homographies (every 4 frames = 1 s in surg_sim ts = i/4)
    kf = list(range(0, N_FRAMES, 4))
    if kf[-1] != N_FRAMES - 1:
        kf.append(N_FRAMES - 1)
    H_kf_map = {0: np.eye(3)}
    H_cur = np.eye(3)
    for j in range(len(kf) - 1):
        u, v = kf[j], kf[j + 1]
        ap = aperture_mask(grays[u])
        est = estimate_ego_motion(grays[u], grays[v], valid=ap)
        Hs = est.H if (est.ok and est.H is not None and np.isfinite(est.H).all()) else np.eye(3)
        H_cur = (Hs @ H_cur) / (Hs @ H_cur)[2, 2]
        H_kf_map[v] = H_cur

    # Camera trajectory ATE / FDE on interior 5x5 probe grid at keyframe timestamps
    gx = np.linspace(WIMG * 0.2, WIMG * 0.8, 5)
    gy = np.linspace(HIMG * 0.2, HIMG * 0.8, 5)
    xx, yy = np.meshgrid(gx, gy)
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    errs_id, errs_ch, errs_1s = [], [], []
    for t in kf[1:]:
        pg = apply_h(H_gt[t], grid)
        errs_id.append(float(np.linalg.norm(grid - pg, axis=1).mean()))
        errs_ch.append(float(np.linalg.norm(apply_h(H_ch[t], grid) - pg, axis=1).mean()))
        errs_1s.append(float(np.linalg.norm(apply_h(H_kf_map[t], grid) - pg, axis=1).mean()))

    # Instrument tip & centroid trajectories (camera frame vs compensated tissue frame)
    raw_c, gt_c, ch_c = [], [], []
    raw_t, gt_t, ch_t = [], [], []
    for t in range(N_FRAMES):
        c_pt, t_pt = extract_mask_tip_and_centroid(imasks[t])
        if c_pt is None:
            return None
        raw_c.append(c_pt); raw_t.append(t_pt)
        gt_c.append(apply_H_pt(np.linalg.inv(H_gt[t]), c_pt))
        gt_t.append(apply_H_pt(np.linalg.inv(H_gt[t]), t_pt))
        ch_c.append(apply_H_pt(np.linalg.inv(H_ch[t]), c_pt))
        ch_t.append(apply_H_pt(np.linalg.inv(H_ch[t]), t_pt))
    raw_c, gt_c, ch_c = np.stack(raw_c), np.stack(gt_c), np.stack(ch_c)
    raw_t, gt_t, ch_t = np.stack(raw_t), np.stack(gt_t), np.stack(ch_t)

    # Also 1-s compensated at keyframes
    kf_raw_c, kf_gt_c, kf_1s_c = [], [], []
    for t in kf:
        kf_raw_c.append(raw_c[t]); kf_gt_c.append(gt_c[t])
        kf_1s_c.append(apply_H_pt(np.linalg.inv(H_kf_map[t]), raw_c[t]))
    kf_raw_c, kf_gt_c, kf_1s_c = np.stack(kf_raw_c), np.stack(kf_gt_c), np.stack(kf_1s_c)

    # Relative to frame 0
    inst_ate_raw = float(np.linalg.norm((raw_c - raw_c[0:1]) - (gt_c - gt_c[0:1]), axis=1).mean())
    inst_ate_ch = float(np.linalg.norm((ch_c - ch_c[0:1]) - (gt_c - gt_c[0:1]), axis=1).mean())
    inst_ate_1s = float(np.linalg.norm((kf_1s_c - kf_1s_c[0:1]) - (kf_gt_c - kf_gt_c[0:1]), axis=1).mean())
    tip_ate_raw = float(np.linalg.norm((raw_t - raw_t[0:1]) - (gt_t - gt_t[0:1]), axis=1).mean())
    tip_ate_ch = float(np.linalg.norm((ch_t - ch_t[0:1]) - (gt_t - gt_t[0:1]), axis=1).mean())

    return {
        "cam_ate_id": float(np.mean(errs_id)),
        "cam_ate_ch": float(np.mean(errs_ch)),
        "cam_ate_1s": float(np.mean(errs_1s)),
        "cam_fde_id": float(errs_id[-1]),
        "cam_fde_ch": float(errs_ch[-1]),
        "cam_fde_1s": float(errs_1s[-1]),
        "step_ok": ok_ch / (N_FRAMES - 1),
        "inst_ate_raw": inst_ate_raw,
        "inst_ate_ch": inst_ate_ch,
        "inst_ate_1s": inst_ate_1s,
        "tip_ate_raw": tip_ate_raw,
        "tip_ate_ch": tip_ate_ch,
        "feat_raw": traj_features(raw_c),
        "feat_ch": traj_features(ch_c),
        "feat_gt": traj_features(gt_c),
        "raw_c": raw_c, "gt_c": gt_c, "ch_c": ch_c,
        "cam_gt_xy": np.stack([apply_H_pt(H, np.array([WIMG/2, HIMG/2])) - np.array([WIMG/2, HIMG/2]) for H in H_gt]),
        "cam_ch_xy": np.stack([apply_H_pt(H, np.array([WIMG/2, HIMG/2])) - np.array([WIMG/2, HIMG/2]) for H in H_ch]),
    }


def main():
    t0 = time.time()
    base = Path(__file__).resolve().parents[1]
    # Calibrate to RAFT CholecT50 statistics (scaled gently for 4-Hz clip steps)
    SS.MEDIAN_STEP_PX = 4.2
    SS.LEVEL_SCALE = {1: 0.55, 2: 1.0, 3: 1.85}
    SS.LOG_SIGMA = 0.45
    SS.JERK_P = 0.10
    textures = load_textures(base)
    print(f"Loaded {len(textures)} background textures for SimTraj-Bench", flush=True)

    # 1. Trajectory reconstruction benchmark across 3 camera speed levels (L1, L2, L3)
    traj_by_lvl = {}
    sample_saved = None
    for lvl in (1, 2, 3):
        recs = []
        for i in range(60):
            pat = PATTERNS[i % len(PATTERNS)]
            cfg = SS.SceneConfig(
                seed=1000 * lvl + i, n_frames=N_FRAMES, ego_level=lvl,
                static_ratio=0.5, deform=SS.DEFORMS[1 + (i % 3)],
                deform_mag=1.8, layout=SS.LAYOUTS[i % 4],
                instruments=[pat], img_size=(HIMG, WIMG),
                cam_policy="independent", still_jitter=0.5,
            )
            out = run_clip(cfg, textures[i % len(textures)])
            if out is not None:
                recs.append(out)
                if lvl == 2 and pat == "dissect_oscillate" and sample_saved is None and out["cam_ate_id"] > 18:
                    sample_saved = out
        e_id = float(np.mean([r["cam_ate_id"] for r in recs]))
        e_1s = float(np.mean([r["cam_ate_1s"] for r in recs]))
        e_ch = float(np.mean([r["cam_ate_ch"] for r in recs]))
        iraw = float(np.mean([r["inst_ate_raw"] for r in recs]))
        i1s = float(np.mean([r["inst_ate_1s"] for r in recs]))
        ich = float(np.mean([r["inst_ate_ch"] for r in recs]))
        traw = float(np.mean([r["tip_ate_raw"] for r in recs]))
        tch = float(np.mean([r["tip_ate_ch"] for r in recs]))
        traj_by_lvl[f"L{lvl}"] = {
            "n_clips": len(recs),
            "step_ok_rate": float(np.mean([r["step_ok"] for r in recs])),
            "cam_ate_id_px": e_id, "cam_ate_1s_px": e_1s, "cam_ate_chained_px": e_ch,
            "cam_skill_1s": 1.0 - e_1s / e_id, "cam_skill_chained": 1.0 - e_ch / e_id,
            "inst_ate_raw_px": iraw, "inst_ate_1s_px": i1s, "inst_ate_chained_px": ich,
            "inst_skill_1s": 1.0 - i1s / iraw, "inst_skill_chained": 1.0 - ich / iraw,
            "tip_ate_raw_px": traw, "tip_ate_chained_px": tch,
            "tip_skill_chained": 1.0 - tch / traw,
        }
        print(f"L{lvl} ({len(recs)} clips): cam ATE {e_id:.1f}->{e_ch:.1f} (1s {e_1s:.1f}), inst ATE {iraw:.1f}->{ich:.1f} (skill {1-ich/iraw:.2f})", flush=True)

    # 2. 6-class instrument motion-pattern recognition across camera policies (follows / indep / anti)
    pools = {}
    for pol, n_tr, n_te in (("follows", 180, 90), ("independent", 180, 90), ("anti", 0, 90)):
        for split_name, n_cnt, base_seed in (("train", n_tr, 10000), ("test", n_te, 20000)):
            if n_cnt == 0:
                continue
            Xr, Xc, Xg, Y = [], [], [], []
            for i in range(n_cnt):
                pid = i % len(PATTERNS)
                cfg = SS.SceneConfig(
                    seed=base_seed + zlib.crc32(pol.encode()) % 997 + i * 7, n_frames=N_FRAMES, ego_level=2,
                    static_ratio=0.55, deform=SS.DEFORMS[1 + (i % 3)], deform_mag=1.5,
                    layout=SS.LAYOUTS[i % 4], instruments=[PATTERNS[pid]],
                    img_size=(HIMG, WIMG), cam_policy=pol, policy_beta=0.9, still_jitter=0.5,
                )
                out = run_clip(cfg, textures[i % len(textures)])
                if out is not None:
                    Xr.append(out["feat_raw"]); Xc.append(out["feat_ch"]); Xg.append(out["feat_gt"]); Y.append(pid)
            pools[f"{pol}/{split_name}"] = {"raw": np.stack(Xr), "chained": np.stack(Xc), "oracle": np.stack(Xg), "y": np.array(Y)}
            print(f"Pool {pol}/{split_name}: {len(Y)} clips [{time.time()-t0:.1f}s]", flush=True)

    motion_rec = {}
    for tr_pol in ("follows", "independent"):
        motion_rec[tr_pol] = {}
        for feat_k in ("raw", "chained", "oracle"):
            motion_rec[tr_pol][feat_k] = {}
            for te_pol in ("independent", "follows", "anti"):
                acc = ridge_classify(pools[f"{tr_pol}/train"][feat_k], pools[f"{tr_pol}/train"]["y"],
                                     pools[f"{te_pol}/test"][feat_k], pools[f"{te_pol}/test"]["y"])
                motion_rec[tr_pol][feat_k][te_pol] = round(acc, 4)

    out_dir = base / "results/simtraj"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"n_frames": N_FRAMES, "patterns": PATTERNS, "trajectory_by_level": traj_by_lvl, "motion_recognition_acc": motion_rec}
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2))
    if sample_saved is not None:
        np.savez_compressed(
            out_dir / "sample_clip.npz",
            raw_c=sample_saved["raw_c"], gt_c=sample_saved["gt_c"], ch_c=sample_saved["ch_c"],
            cam_gt_xy=sample_saved["cam_gt_xy"], cam_ch_xy=sample_saved["cam_ch_xy"],
        )
    print("\n=== SimTraj-Bench Summary ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
