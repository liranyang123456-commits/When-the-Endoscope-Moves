"""SimTraj-Bench: camera and instrument trajectories in 20-frame simulated clips.

Renders 20-frame clips (4 frames per second of simulated time, 5 s) with Simulator v3
(surg_sim.py): six instrument motion patterns (sweep, grasp_cycle, pull,
dissect_oscillate, insert, withdraw), three camera speeds (L1-L3 below) and three
camera policies (follows, independent, anti), over a tissue background image.

Evaluates:
  1. Camera ATE / FDE and skill: identity, homographies fitted over 1-s gaps and
     composed, and homographies fitted between consecutive frames and chained.
  2. Instrument centroid / tip ATE before and after compensation.
  3. Six-class motion-pattern recognition from centroid kinematics (24-d descriptor,
     ridge classifier), raw vs. chained-compensated vs. oracle-compensated.

Backgrounds are real tissue: StereoMIS frames written by build_sim_textures.py. For
recognition, training and test backgrounds come from different subjects (P2 / P1+P3).
Every recognition number is the mean over --seeds independent train/test draws.
There is no fallback: a missing or empty texture directory is an error.

  python scripts/build_sim_textures.py data/sim_textures/toolfree
  python scripts/simtraj_bench.py --textures data/sim_textures/toolfree --out results/simtraj

Outputs: <out>/summary.json, <out>/sample_clip.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor
import zlib

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from egomotion import surg_sim as SS  # noqa: E402
from egomotion.ego_estimator import aperture_mask, apply_h, estimate_ego_motion  # noqa: E402

PATTERNS = ["sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw"]
N_FRAMES = 20
HIMG, WIMG = 240, 320


# Per-step displacement at L2 (px at 240-px height), level scales, lognormal sigma
# and probability of a jerky reframing step. Steps are 0.25 s apart.
MOTION = {"MEDIAN_STEP_PX": 4.2, "LEVEL_SCALE": {1: 0.55, 2: 1.0, 3: 1.85},
          "LOG_SIGMA": 0.45, "JERK_P": 0.10}
TEST_SUBJECTS = ("P1_", "P3_")     # StereoMIS subjects kept for recognition test clips


def load_textures(folder: Path) -> dict[str, list[np.ndarray]]:
    """Background images in ``folder``: all of them, and the subject-disjoint halves."""
    named = []
    for p in sorted(folder.rglob("*.png")):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is not None:
            named.append((p.name, cv2.resize(im, (WIMG, HIMG), interpolation=cv2.INTER_AREA)))
    if len(named) < 8:
        raise SystemExit(f"need at least 8 background images in {folder}; run build_sim_textures.py")
    te = [im for n, im in named if n.startswith(TEST_SUBJECTS)]
    tr = [im for n, im in named if not n.startswith(TEST_SUBJECTS)]
    if not te or not tr:              # pools without subject names (e.g. procedural)
        tr, te = [im for _, im in named[::2]], [im for _, im in named[1::2]]
    return {"all": [im for _, im in named], "train": tr, "test": te}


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


def _init():
    cv2.setNumThreads(1)
    for k, v in MOTION.items():
        setattr(SS, k, v)


def _job(args):
    cfg, texture = args
    return run_clip(cfg, texture)


def spread(textures: list, i: int, seed: int) -> np.ndarray:
    """Background of clip i; the stride visits all images of the pool."""
    return textures[(i * 7 + seed * 13) % len(textures)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", default=str(HERE.parent / "data/sim_textures/toolfree"))
    ap.add_argument("--out", default=str(HERE.parent / "results/simtraj"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rec-levels", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    tex = load_textures(Path(a.textures))
    print(f"{len(tex['all'])} backgrounds ({len(tex['train'])} train / {len(tex['test'])} test)", flush=True)
    pool = ProcessPoolExecutor(a.workers, initializer=_init)

    # 1. trajectories, 60 clips per level and seed
    traj_by_lvl, sample = {}, None
    for lvl in (1, 2, 3):
        jobs = []
        for s in range(a.seeds):
            for i in range(60):
                jobs.append((SS.SceneConfig(
                    seed=100000 * s + 1000 * lvl + i, n_frames=N_FRAMES, ego_level=lvl,
                    static_ratio=0.5, deform=SS.DEFORMS[1 + (i % 3)],
                    deform_mag=1.8, layout=SS.LAYOUTS[i % 4],
                    instruments=[PATTERNS[i % len(PATTERNS)]], img_size=(HIMG, WIMG),
                    cam_policy="independent", still_jitter=0.5), spread(tex["all"], i, s)))
        recs = [r for r in pool.map(_job, jobs, chunksize=4) if r is not None]
        if lvl == 2:
            sample = next((r for (c, _), r in zip(jobs, recs) if r["cam_ate_id"] > 18
                           and c.instruments[0] == "dissect_oscillate"), None) if len(recs) == len(jobs) else None
        m = {k: float(np.mean([r[k] for r in recs])) for k in
             ("step_ok", "cam_ate_id", "cam_ate_1s", "cam_ate_ch", "cam_fde_id", "cam_fde_1s", "cam_fde_ch",
              "inst_ate_raw", "inst_ate_1s", "inst_ate_ch", "tip_ate_raw", "tip_ate_ch")}
        traj_by_lvl[f"L{lvl}"] = {
            "n_clips": len(recs), "n_rendered": len(jobs), "step_ok_rate": m["step_ok"],
            "cam_ate_id_px": m["cam_ate_id"], "cam_ate_1s_px": m["cam_ate_1s"], "cam_ate_chained_px": m["cam_ate_ch"],
            "cam_fde_id_px": m["cam_fde_id"], "cam_fde_1s_px": m["cam_fde_1s"], "cam_fde_chained_px": m["cam_fde_ch"],
            "cam_skill_1s": 1 - m["cam_ate_1s"] / m["cam_ate_id"],
            "cam_skill_chained": 1 - m["cam_ate_ch"] / m["cam_ate_id"],
            "inst_ate_raw_px": m["inst_ate_raw"], "inst_ate_1s_px": m["inst_ate_1s"],
            "inst_ate_chained_px": m["inst_ate_ch"],
            "inst_skill_1s": 1 - m["inst_ate_1s"] / m["inst_ate_raw"],
            "inst_skill_chained": 1 - m["inst_ate_ch"] / m["inst_ate_raw"],
            "tip_ate_raw_px": m["tip_ate_raw"], "tip_ate_chained_px": m["tip_ate_ch"],
            "tip_skill_chained": 1 - m["tip_ate_ch"] / m["tip_ate_raw"],
        }
        print(f"L{lvl} ({len(recs)}/{len(jobs)} clips): cam {m['cam_ate_id']:.2f} -> 1s {m['cam_ate_1s']:.2f}, "
              f"chained {m['cam_ate_ch']:.2f}; tool {m['inst_ate_raw']:.2f} -> {m['inst_ate_ch']:.2f} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    # 2. six-class recognition across camera policies
    rec_by_lvl = {}
    for lvl in a.rec_levels:
        accs, n_clips = {}, {}
        for s in range(a.seeds):
            feats = {}
            for split, pols, n, base in (("train", ("follows", "independent"), 180, 10000),
                                         ("test", ("independent", "follows", "anti"), 90, 20000)):
                for pol in pols:
                    jobs = [(SS.SceneConfig(
                        seed=1000000 * s + base + zlib.crc32(pol.encode()) % 997 + i * 7, n_frames=N_FRAMES,
                        ego_level=lvl, static_ratio=0.55, deform=SS.DEFORMS[1 + (i % 3)], deform_mag=1.5,
                        layout=SS.LAYOUTS[i % 4], instruments=[PATTERNS[i % len(PATTERNS)]],
                        img_size=(HIMG, WIMG), cam_policy=pol, policy_beta=0.9, still_jitter=0.5),
                        spread(tex[split], i, s)) for i in range(n)]
                    out = [(i % len(PATTERNS), r) for i, r in enumerate(pool.map(_job, jobs, chunksize=4)) if r]
                    feats[split, pol] = {k: np.stack([r[f] for _, r in out]) for k, f in
                                         (("raw", "feat_raw"), ("chained", "feat_ch"), ("oracle", "feat_gt"))}
                    feats[split, pol]["y"] = np.array([y for y, _ in out])
                    n_clips.setdefault(f"{split}/{pol}", []).append(len(out))
            for tr in ("follows", "independent"):
                for k in ("raw", "chained", "oracle"):
                    for te in ("independent", "follows", "anti"):
                        A, B = feats["train", tr], feats["test", te]
                        accs.setdefault((tr, k, te), []).append(ridge_classify(A[k], A["y"], B[k], B["y"]))
        res = {tr: {k: {te: {"mean": round(float(np.mean(accs[tr, k, te])), 4),
                             "sd": round(float(np.std(accs[tr, k, te], ddof=1)), 4) if a.seeds > 1 else None,
                             "per_seed": [round(v, 4) for v in accs[tr, k, te]]}
                        for te in ("independent", "follows", "anti")}
                    for k in ("raw", "chained", "oracle")} for tr in ("follows", "independent")}
        rec_by_lvl[f"L{lvl}"] = {"accuracy": res, "n_clips_per_seed": n_clips}
        for k in ("raw", "chained", "oracle"):
            print(f"rec L{lvl} {k:8s}", {f"{tr[:3]}>{te[:3]}": res[tr][k][te]["mean"] for tr in res for te in res[tr][k]},
                  f"[{time.time() - t0:.0f}s]", flush=True)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_name = Path(a.textures).resolve()
    try:
        tex_name = tex_name.relative_to(HERE.parent)
    except ValueError:
        pass
    summary = {"n_frames": N_FRAMES, "frame_rate_hz": 4, "patterns": PATTERNS, "seeds": a.seeds,
               "textures": tex_name.as_posix(), "n_textures": {k: len(v) for k, v in tex.items()},
               "camera": {k.lower(): v for k, v in MOTION.items()},
               "trajectory_by_level": traj_by_lvl, "motion_recognition": rec_by_lvl}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if sample is not None:
        np.savez_compressed(out_dir / "sample_clip.npz",
                            **{k: sample[k] for k in ("raw_c", "gt_c", "ch_c", "cam_gt_xy", "cam_ch_xy")})
    print("wrote", out_dir / "summary.json", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
