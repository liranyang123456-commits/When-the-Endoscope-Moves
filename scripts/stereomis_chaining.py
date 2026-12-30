"""Test the video-rate chaining prescription on StereoMIS kinematic ground truth.

Questions answered across all 10 valid StereoMIS sequences (excluding P2_6):
  1. Does estimating camera homographies at video rate (~20 Hz, ~3-frame step)
     and chaining them over 1 s recover the 1-s kinematic camera flow better
     than fitting one warp directly across the 1-s pair?
  2. Why does chaining rescue sparse tracking at high camera speed (>=30 px/s)
     yet still fail at low camera speed (<30 px/s)? By matching pairs across
     frame spacings (1/20, 1/6, 0.5, 1 s) by true camera VELOCITY (px/s)
     rather than per-pair displacement (px), we separate correspondence
     breakdown from coherent tissue drift.

Outputs: results/stereomis/gt1s_aligned/chaining_summary.json
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import stereomis_gt as g  # noqa: E402
from egomotion.ego_estimator import aperture_mask, dense_homography_draws, ego_motion_draws  # noqa: E402

SEQS = ("P1", "P2_0", "P2_1", "P2_2", "P2_3", "P2_4", "P2_5", "P2_7", "P2_8", "P3")
DTS = (0.05, 1 / 6, 0.5, 1.0)
N_DRAWS = 20                     # independent RANSAC draws per fit (see stereomis_trajectory.py)


def _boot(df: pd.DataFrame, fn, n: int = 500, block_s: float = 60.0, seed: int = 0):
    blocks = (df["seq"].astype(str) + ":" + (df["a"] / df["fps"] // block_s).astype(int).astype(str)).to_numpy()
    ub = np.unique(blocks)
    groups = {b: np.where(blocks == b)[0] for b in ub}
    rng = np.random.default_rng(seed)
    vals = [fn(df.iloc[np.concatenate([groups[b] for b in rng.choice(ub, len(ub), replace=True)])]) for _ in range(n)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def run_sequence(seq_name: str) -> list[dict]:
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
    starts = Z["a"]
    gaps = Z["gaps"]
    fps = float(Z["fps"])
    K480, R1 = Z["K480"], Z["R1"]
    D, VIEW, TIS, HASMASK = Z["D"], Z["VIEW"], Z["TIS"], Z["HASMASK"]
    G = int(gaps[-1])
    step = int(gaps[0])

    al = pd.read_csv(base / f"results/stereomis/gt1s_aligned/aligned_{seq_name}.csv")
    al1 = al[al["gap"] == G].set_index("a")

    sub_chains = []
    need = set()
    valid_indices = []
    for idx, a in enumerate(starts):
        a = int(a)
        if (not HASMASK[idx] or a not in al1.index or (a + dl) not in poses or (a + G + dl) not in poses
                or not g.is_synced(seq_name, a, a + G)):
            sub_chains.append([])
            continue
        pts = list(range(a, a + G, step))
        if pts[-1] != a + G:
            pts.append(a + G)
        sub_chains.append(pts)
        need.update(pts)
        valid_indices.append(idx)

    if not need:
        return []

    cap = cv2.VideoCapture(str(g.video_of(seq_dir)))
    fdict = {}
    max_f = max(need)
    for i in range(max_f + 1):
        if not cap.grab():
            break
        if i in need:
            ok, f = cap.retrieve()
            if ok:
                L, _ = rc.split(f)
                fdict[i] = cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY)
    cap.release()

    edges = {(pts[j], pts[j + 1]) for pts in sub_chains if pts for j in range(len(pts) - 1)}
    I = np.eye(3)
    H_sp, ok_sp, H_fb = {}, {}, {}
    for u, v in edges:
        if u in fdict and v in fdict:
            est = ego_motion_draws(fdict[u], fdict[v], N_DRAWS, u, valid=aperture_mask(fdict[u]))
            good = [e.ok and e.H is not None and np.isfinite(e.H).all() for e in est]
            H_sp[(u, v)] = [e.H if ok else I for e, ok in zip(est, good)]
            ok_sp[(u, v)] = float(np.mean(good))
            H_fb[(u, v)] = [I if H is None else H for H in dense_homography_draws(fdict[u], fdict[v], N_DRAWS, u)]

    out_rows = []
    for idx in valid_indices:
        a = int(starts[idx])
        pts = sub_chains[idx]
        if not all(p in fdict for p in pts):
            continue
        d480 = np.full((g.H480, g.W480), np.nan)
        d480[0::2, 0::2] = D[idx].astype(np.float64)
        M1s = g.relative(poses[a + dl], poses[a + G + dl], oc["convention"], oc["trans_scale_to_mm"])
        Fc = g.camera_flow(d480, M1s, K480, R1)
        sel = VIEW[idx] & TIS[idx] & np.isfinite(D[idx]) & np.isfinite(Fc).all(-1)
        if int(sel.sum()) < 500:
            continue
        e_id = float(np.linalg.norm(Fc, axis=-1)[sel].mean())
        steps = [(pts[j], pts[j + 1]) for j in range(len(pts) - 1)]
        steps_accepted = sum(ok_sp.get(e, 0) for e in steps)

        def chain_err(H, k):
            Hc = I
            for e in steps:
                Hc = H[e][k] @ Hc if e in H else Hc
            return float(np.linalg.norm(g.homography_flow(Hc / Hc[2, 2]) - Fc, axis=-1)[sel].mean())

        d_sp = [chain_err(H_sp, k) for k in range(N_DRAWS)]
        d_fb = [chain_err(H_fb, k) for k in range(N_DRAWS)]
        e_chain_sp, e_chain_fb = float(np.mean(d_sp)), float(np.mean(d_fb))
        r1 = al1.loc[a]
        if isinstance(r1, pd.DataFrame):
            r1 = r1.iloc[0]
        out_rows.append({
            "seq": seq_name,
            "a": a,
            "fps": fps,
            "n_steps": len(pts) - 1,
            "step_accept_rate": steps_accepted / max(1, len(pts) - 1),
            "w": float(r1["w"]),
            "cam_med": float(r1["cam_med"]),
            "flow_med": float(r1["flow_med"]),
            "e_id": e_id,
            "e_sparse_1s": float(r1["e_sparse"]),
            "s_ok_1s": int(r1["s_ok"]),
            "e_raft_1s": float(r1["e_dense"]),
            "e_fb_1s": float(r1["e_fb_dense"]),
            "e_chain_sparse_20hz": e_chain_sp,
            "e_chain_fb_20hz": e_chain_fb,
            "e_hfloor": float(r1["e_hfloor"]),
            **{f"sp_draw{k}": x for k, x in enumerate(d_sp)},
        })
    return out_rows


def summarize_skills(df: pd.DataFrame, cols: dict[str, str]) -> dict:
    e0 = df["e_id"].mean()
    out = {"n": int(len(df)), "identity_err_px": float(e0),
           "sparse_1s_pass": float(df["s_ok_1s"].mean()),
           "chain_20hz_step_pass": float(df["step_accept_rate"].mean())}
    for name, col in cols.items():
        out[name] = {
            "skill": float(1.0 - df[col].mean() / e0),
            "err_px": float(df[col].mean()),
            "ci": _boot(df, lambda x, c=col: 1.0 - x[c].mean() / x["e_id"].mean(), n=500),
        }
    return out


def velocity_analysis(base: Path) -> dict:
    dfs = [pd.read_csv(f) for f in sorted((base / "results/stereomis/gt1s_aligned").glob("aligned_*.csv"))]
    P = pd.concat(dfs, ignore_index=True)
    P = g.drop_unsynced(P[(P["n_px"] >= 500) & (P["has_mask"] == 1) & (P["seq"] != "P2_6")]).copy()
    P["dt"] = P["dt_s"].map(lambda x: min(DTS, key=lambda d: abs(d - x)))
    P["fps"] = P["gap"] / P["dt_s"]
    P["cam_vel"] = P["cam_med"] / P["dt_s"]
    out = {"camera_still_velocity": {}, "by_velocity_band": {}}
    for dt, sub in P[P["cam_med"] < 2].groupby("dt"):
        out["camera_still_velocity"][f"{dt:.3f}s"] = {
            "n": int(len(sub)),
            "flow_med_px": float(sub["flow_med"].median()),
            "vel_med_px_per_s": float((sub["flow_med"] / sub["dt_s"]).median()),
            "c4_med": float(sub["c4"].median()),
        }
    for vlo, vhi in [(5, 30), (30, 80), (80, 250)]:
        bkey = f"{vlo}-{vhi}"
        out["by_velocity_band"][bkey] = {}
        for dt in DTS:
            b = P[(P["dt"] == dt) & (P["cam_vel"] >= vlo) & (P["cam_vel"] < vhi) & (P["cam_med"] >= 0.5)]
            if len(b) >= 10:
                e0 = b["e_id"].mean()
                out["by_velocity_band"][bkey][f"{dt:.3f}s"] = {
                    "n": int(len(b)),
                    "cam_disp_med_px": float(b["cam_med"].median()),
                    "dense_raft_skill": float(1.0 - b["e_dense"].mean() / e0),
                    "sparse_ransac_skill": float(1.0 - b["e_sparse"].mean() / e0),
                    "sparse_gate_pass": float(b["s_ok"].mean()),
                }
    return out


def main():
    t0 = time.time()
    base = Path(__file__).resolve().parents[1]
    rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for seq_name, r in zip(SEQS, ex.map(run_sequence, SEQS)):
            print(f"{seq_name}: {len(r)} valid 1-s chains ({time.time() - t0:.1f}s)", flush=True)
            rows.extend(r)
    df = pd.DataFrame(rows)
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "results/stereomis/gt1s_aligned"
    out_dir.mkdir(parents=True, exist_ok=True)
    draw_cols = [c for c in df if c.startswith("sp_draw")]
    df.drop(columns=draw_cols).to_csv(out_dir / "chaining_1s.csv", index=False)

    cols = {
        "sparse_1s_direct": "e_sparse_1s",
        "sparse_20hz_chained": "e_chain_sparse_20hz",
        "farneback_1s_direct": "e_fb_1s",
        "farneback_20hz_chained": "e_chain_fb_20hz",
        "raft_1s_direct": "e_raft_1s",
        "homography_floor": "e_hfloor",
    }
    res = {
        "n_pairs": int(len(df)),
        "opencv": cv2.__version__,
        "ransac_draws": N_DRAWS,
        # SD over draws of the data-set mean error of the 20-Hz sparse chain (px)
        "single_draw_sd_px": float(df[draw_cols].mean().std(ddof=1)),
        "sequences": sorted(df["seq"].unique().tolist()),
        "camera_moving_ge2px": summarize_skills(df[df["cam_med"] >= 2], cols),
        "camera_fast_ge30px": summarize_skills(df[df["cam_med"] >= 30], cols),
        "by_true_camera_px": {},
        "by_observed_raft_px": {},
        "velocity_matched": velocity_analysis(base),
    }
    for lo, hi in [(2, 10), (10, 30), (30, 80), (80, 9999)]:
        b = df[(df["cam_med"] >= lo) & (df["cam_med"] < hi)]
        if len(b) >= 10:
            res["by_true_camera_px"][f"{lo}-{hi if hi < 9999 else 'inf'}"] = summarize_skills(b, cols)
    for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 50), (50, 80), (80, 9999)]:
        b = df[(df["flow_med"] >= lo) & (df["flow_med"] < hi)]
        if len(b) >= 10:
            res["by_observed_raft_px"][f"{lo}-{hi if hi < 9999 else 'inf'}"] = summarize_skills(b, cols)

    out_json = out_dir / "chaining_summary.json"
    out_json.write_text(json.dumps(res, indent=1))
    print(f"\nWrote {out_json} in {time.time() - t0:.1f}s")
    for band_type in ("by_true_camera_px", "by_observed_raft_px"):
        print(f"\n=== {band_type} ===")
        for k, v in res[band_type].items():
            print(f"{k:8s} (n={v['n']:3d}): 1s-sparse={v['sparse_1s_direct']['skill']:+.2f} | "
                  f"20Hz-sparse-chain={v['sparse_20hz_chained']['skill']:+.2f} | "
                  f"20Hz-FB-chain={v['farneback_20hz_chained']['skill']:+.2f} | "
                  f"1s-RAFT={v['raft_1s_direct']['skill']:+.2f}")


if __name__ == "__main__":
    main()
