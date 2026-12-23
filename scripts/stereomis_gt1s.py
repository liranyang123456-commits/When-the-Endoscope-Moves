"""StereoMIS camera ground truth at the CholecT50 frame spacing (1 s), scored with RAFT.

Why: stereomis_gt.py scores the true still share and the estimators with
Farneback flow at a 3-frame gap (about 1/20 s). CholecT50 frames are 1 s
apart, and at the 240-px work height Farneback saturates near 20 px
(flow_check.py: on StereoMIS pairs 1 s apart it reports about 11 px where the
kinematics and RAFT give about 80 px). This script repeats the measurement at
0.05, 0.17, 0.5 and 1 s with RAFT-large at the Stage-A work resolution
(stageA_raft.py), on start frames stratified by kinematic camera motion
(the camera is still in about three quarters of random 1-s windows).

Stages
  export <seq_dir> <calib_json> <out_npz> [n_starts=100]
      local, CPU. Starts on a 0.5-s grid whose pose steps contain no spike
      (per frame > 1 deg or > 2 mm, or a missing pose) up to the longest gap,
      stratified into bands of pose-predicted displacement at 1 s; inverse
      inclusion probabilities are kept as weights. Per start: rectified
      480x600 grey left frames at 0 and at every gap, stereo depth (mm) of
      the start frame on the 240 grid, view and tissue masks, and the
      relative camera transforms.
  score <npz> <out_csv>
      server, GPU. RAFT-240 flow and the Stage-A dense fit on it; the true
      still share alpha_tau (tissue pixels with depth whose flow equals the
      camera flow within tau px); precision and recall of the coherent set
      against the true still set; the mean endpoint error of each estimator
      against the camera flow; the same for Farneback (the v2 measurement).
  summary <csv_dir> <out_json>
      local. Tables by gap and by camera-motion band, natural-frequency
      weighting, 60-s block bootstrap intervals.

All pixel quantities are in 480-px-height units. Only reads the dataset.
Run with python -I.
"""
from __future__ import annotations

import csv
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

DTS = (0.05, 1 / 6, 0.5, 1.0)              # gaps in seconds; frames = round(fps * dt)
GRID_S = 0.5                                # start-frame grid
BANDS = (0.0, 2.0, 10.0, 30.0, 80.0, np.inf)  # pose-predicted displacement at 1 s (px)
Z_REF_MM = 140.0                            # depth for the prediction only (P3 median)


def _rot_deg(M):
    return float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1))))


# -------------------------------------------------------------------- export
def stage_export(seq: Path, calib: dict, out: Path, n_starts: int):
    import stereomis_gt as g
    from egomotion.ego_estimator import aperture_mask
    cv2.setNumThreads(4)
    oc = calib["official_convention"]
    rc = g.Rectifier(g.read_calib(seq / "StereoCalibration.ini"), oc["left_half"] == "bottom")
    conv, scale = oc["convention"], oc["trans_scale_to_mm"]
    poses = g.read_poses(seq / "groundtruth.txt")
    cap = cv2.VideoCapture(str(g.video_of(seq)))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    import os
    n_frames = min(n_frames, int(os.environ.get("GT1S_LIMIT", n_frames)))   # smoke tests only
    gaps = tuple(max(1, int(round(fps * dt))) for dt in DTS)
    G = max(gaps)
    keys = sorted(poses)
    steps = {}
    for a, b in zip(keys[:-1], keys[1:]):
        M = g.relative(poses[a], poses[b], conv, scale)
        steps[b] = (float(np.linalg.norm(M[:3, 3])), _rot_deg(M))
    grid = max(1, int(round(fps * GRID_S)))
    f480 = rc.K480[0, 0]
    cand, px = [], []
    for a in keys:
        if a % grid or a + G >= n_frames or not all(a + gg in poses for gg in gaps):
            continue
        if any(j not in steps or steps[j][0] > 2.0 or steps[j][1] > 1.0 for j in range(a + 1, a + G + 1)):
            continue
        M = g.relative(poses[a], poses[a + G], conv, scale)
        cand.append(a)
        px.append(f480 * np.radians(_rot_deg(M)) + f480 * float(np.linalg.norm(M[:3, 3])) / Z_REF_MM)
    cand, px = np.array(cand), np.array(px)
    band = np.digitize(px, BANDS[1:-1])
    rng = np.random.default_rng(zlib.crc32(seq.name.encode()))
    pick, weight = [], []
    order = sorted(range(len(BANDS) - 1), key=lambda b: int((band == b).sum()))
    budget, left = n_starts, len(order)
    for b in order:                                   # smallest bands first, leftover goes to the rest
        idx = np.where(band == b)[0]
        take = min(budget // left, len(idx))
        if take:
            pick += rng.choice(idx, take, replace=False).tolist()
            weight += [len(idx) / take] * take
        budget -= take
        left -= 1
    o = np.argsort(cand[pick])
    pick, weight = np.array(pick)[o], np.array(weight)[o]
    starts = cand[pick]
    print(f"{seq.name}: fps {fps:.2f}, gaps {gaps}, {len(cand)} candidate starts, band sizes "
          f"{np.bincount(band, minlength=len(BANDS) - 1).tolist()}, picked {len(starts)}", flush=True)
    start_set = set(starts.tolist())
    need = start_set | {int(a) + gg for a in starts for gg in gaps}
    by_end = {}
    for k, a in enumerate(starts):
        by_end.setdefault(int(a) + G, []).append(k)
    rec = {k: None for k in range(len(starts))}
    frames = {}
    for i in range(n_frames):
        if not cap.grab():
            break
        if i not in need:
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        L, R = rc.split(f)
        frames[i] = (cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY), R if i in start_set else None)
        for k in by_end.get(i, []):
            a = int(starts[k])
            ga, Ra = frames[a]
            gr = cv2.cvtColor(rc.rect(Ra, 1), cv2.COLOR_BGR2GRAY)
            depth = rc.K480[0, 0] * rc.baseline / g.disparity(ga, gr)
            view = cv2.resize(aperture_mask(ga), (g.W240, g.H240), interpolation=cv2.INTER_NEAREST) > 0
            tis = g.tool_mask(seq, a, rc)
            rec[k] = dict(A=ga, B=np.stack([frames[a + gg][0] for gg in gaps]),
                          D=depth[0::2, 0::2].astype(np.float16), VIEW=view,
                          TIS=np.ones_like(view) if tis is None else tis, HASMASK=tis is not None,
                          M=np.stack([g.relative(poses[a], poses[a + gg], conv, scale) for gg in gaps]),
                          max_step_mm=max(steps[j][0] for j in range(a + 1, a + G + 1)),
                          max_step_deg=max(steps[j][1] for j in range(a + 1, a + G + 1)))
        for kk in [kk for kk in frames if kk < i - G]:
            del frames[kk]
    cap.release()
    keep = [k for k in range(len(starts)) if rec[k] is not None]
    if len(keep) < len(starts):
        print(f"{seq.name}: {len(starts) - len(keep)} starts lost (video shorter than poses?)", flush=True)
    st = {key: np.stack([rec[k][key] for k in keep]) for key in ("A", "B", "D", "VIEW", "TIS", "M")}
    np.savez_compressed(out, **st, HASMASK=np.array([rec[k]["HASMASK"] for k in keep]),
                        max_step_mm=np.array([rec[k]["max_step_mm"] for k in keep]),
                        max_step_deg=np.array([rec[k]["max_step_deg"] for k in keep]),
                        a=starts[keep], band=band[pick][keep], w=weight[keep], px_pred=px[pick][keep],
                        gaps=np.array(gaps), fps=np.array(fps), K480=rc.K480, R1=rc.R1, seq=np.array(seq.name))
    print(f"{seq.name}: wrote {out} ({len(keep)} starts x {len(gaps)} gaps)", flush=True)


# --------------------------------------------------------------------- score
SFIELDS = ["seq", "a", "gap", "dt_s", "band", "w", "px_pred", "has_mask", "max_step_mm", "max_step_deg",
           "valid_frac", "flow_med", "static2", "c2", "c4", "c6", "c4_chk", "d_ok", "d_inl", "d_disp", "res_med",
           "n_px", "tool_share", "cam_med", "cam_mean", "obs_med", "pose_res_med", "pose_valid", "kin_scale",
           "alpha2", "alpha4", "alpha6", "alpha_rel", "alpha4_scaled", "c4_tissue", "coh_prec4", "coh_rec4",
           "e_id", "e_dense", "e_dense_L", "e_toolmask", "e_still_dense", "e_hfloor",
           "s_ok", "s_inl", "e_sparse", "still_ok", "e_still_sparse",
           "fb_flow_med", "fb_c4", "fb_alpha4", "fb_pose_res_med", "e_fb_dense"]


def lattice_homographies(fv, valid, s, rw, sa):
    """The tight and loose RANSAC fits of stageA_raft.fit_from_flow (same lattice, thresholds and
    OpenCV RANSAC, which is deterministic), returned in 480 coordinates, plus the lattice c4."""
    yy, xx = np.mgrid[sa.STEP // 2:sa.WORK_H:sa.STEP, sa.STEP // 2:rw:sa.STEP]
    ok = valid[yy.ravel(), xx.ravel()] > 0
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    if len(p0) < 20:
        return None, None, np.nan
    S = np.diag([1.0 / s, 1.0 / s, 1.0])
    out = []
    for th in (sa.TIGHT, sa.LOOSE):
        H, _ = cv2.findHomography(p0, p1, cv2.RANSAC, th, maxIters=3000, confidence=0.995)
        out.append(None if H is None or not np.isfinite(H).all() else H)
    c4 = np.nan
    if out[0] is not None:
        q = np.c_[p0, np.ones(len(p0))] @ out[0].T
        c4 = float((np.linalg.norm(q[:, :2] / q[:, 2:] - p1, axis=1) <= 2.0).mean())
    return [None if H is None else S @ H @ np.linalg.inv(S) for H in out] + [c4]


def stage_score(npz: Path, out_csv: Path, bs: int = 8, workers: int = 4):
    from concurrent.futures import ThreadPoolExecutor
    import stageA_raft as sa
    import stereomis_gt as g
    from egomotion.ego_estimator import aperture_mask, dense_fit, estimate_ego_motion
    Z = np.load(npz)
    A, B, D, VIEW, TIS, MM = (Z[k] for k in ("A", "B", "D", "VIEW", "TIS", "M"))
    gaps, fps, K480, R1, seq = Z["gaps"], float(Z["fps"]), Z["K480"], Z["R1"], str(Z["seq"])
    meta = {k: Z[k] for k in ("a", "band", "w", "px_pred", "HASMASK", "max_step_mm", "max_step_deg")}
    I3 = np.eye(3)
    import os
    if os.environ.get("DELTA_JSON"):          # time-aligned kinematics: pose of frame f read at f + delta
        dl = int(json.loads(Path(os.environ["DELTA_JSON"]).read_text())[seq])
        kin = Path(os.environ["KIN_DIR"])
        oc = json.loads((kin / f"calib_{seq}.json").read_text())["official_convention"]
        poses = g.read_poses(kin / f"gt_{seq}.txt")
        MM = MM.copy()
        for i, a in enumerate(meta["a"]):
            for gi, gg in enumerate(gaps):
                if int(a) + dl in poses and int(a) + int(gg) + dl in poses:
                    MM[i, gi] = g.relative(poses[int(a) + dl], poses[int(a) + int(gg) + dl], oc["convention"],
                                           oc["trans_scale_to_mm"])
                else:
                    MM[i, gi] = np.nan
        print(f"{seq}: kinematics shifted by {dl} frames", flush=True)

    def one(i, gi, wk, fv):
        a240, b240, valid, s, rw, hw = wk
        a480, b480 = A[i], B[i, gi]
        gg = int(gaps[gi])
        r = dict.fromkeys(SFIELDS, np.nan)
        r.update(seq=seq, a=int(meta["a"][i]), gap=gg, dt_s=gg / fps, band=int(meta["band"][i]),
                 w=float(meta["w"][i]), px_pred=float(meta["px_pred"][i]), has_mask=int(meta["HASMASK"][i]),
                 max_step_mm=float(meta["max_step_mm"][i]), max_step_deg=float(meta["max_step_deg"][i]))
        o, _, _ = sa.fit_from_flow(fv, valid, s, rw, hw)
        r.update(valid_frac=o["valid_frac"], flow_med=o["flow_med"], static2=o["static_share"], c2=o["d_share1"],
                 c4=o["d_share2"], c6=o["d_share3"], d_ok=o["d_ok"], d_inl=o["d_inl"], d_disp=o["d_disp"],
                 res_med=o["res_med"])
        Fo = fv / s
        d480 = np.full((g.H480, g.W480), np.nan)
        d480[0::2, 0::2] = D[i].astype(np.float64)
        Fc = g.camera_flow(d480, MM[i, gi], K480, R1)
        view, tis = VIEW[i], TIS[i]
        sel = view & tis & np.isfinite(D[i]) & np.isfinite(Fc).all(-1)
        r["n_px"], r["tool_share"] = int(sel.sum()), float(1 - tis[view].mean())
        if r["n_px"] < 500:
            return r
        cm, om = np.linalg.norm(Fc, axis=-1), np.linalg.norm(Fo, axis=-1)
        res = np.linalg.norm(Fo - Fc, axis=-1)
        r.update(cam_med=float(np.median(cm[sel])), cam_mean=float(cm[sel].mean()), obs_med=float(np.median(om[sel])),
                 pose_res_med=float(np.median(res[sel])))
        r["pose_valid"] = int(r["pose_res_med"] < r["obs_med"])
        for t in (2, 4, 6):
            r[f"alpha{t}"] = float((res[sel] <= t).mean())
        r["alpha_rel"] = float((res[sel] <= np.maximum(4.0, 0.1 * cm[sel])).mean())
        den = float((Fc[sel] ** 2).sum())
        k = float((Fo[sel] * Fc[sel]).sum() / den) if den > 1e-9 else 1.0
        r["kin_scale"] = k
        r["alpha4_scaled"] = float((np.linalg.norm(Fo - k * Fc, axis=-1)[sel] <= 4).mean())

        def err(H):
            return float(np.linalg.norm(g.homography_flow(H) - Fc, axis=-1)[sel].mean())

        r["e_id"] = err(I3)
        Ht, Hl, r["c4_chk"] = lattice_homographies(fv, valid, s, rw, sa)
        r["e_dense"] = err(Ht) if Ht is not None else r["e_id"]
        r["e_dense_L"] = err(Hl) if Hl is not None else r["e_id"]
        still4 = (res <= 4) & sel
        if Ht is not None:
            coh4 = np.linalg.norm(Fo - g.homography_flow(Ht), axis=-1) <= 4
            r["c4_tissue"] = float(coh4[sel].mean())
            r["coh_prec4"] = float(still4[coh4 & sel].mean()) if (coh4 & sel).any() else np.nan
            r["coh_rec4"] = float(coh4[still4].mean()) if still4.any() else np.nan
        Hm, _ = g.fit_lattice(Fo, view & tis, 2.0)
        r["e_toolmask"] = err(Hm) if Hm is not None else r["e_id"]
        Hs, _ = g.fit_lattice(Fo, still4, 2.0)
        r["e_still_dense"] = err(Hs) if Hs is not None else r["e_id"]
        Hf = g.lsq_homography(Fc, sel)
        r["e_hfloor"] = err(Hf) if Hf is not None else np.nan
        ap = aperture_mask(a480)
        est = estimate_ego_motion(a480, b480, valid=ap)
        r["s_ok"], r["s_inl"] = int(est.ok), est.inlier_ratio
        r["e_sparse"] = err(est.H) if (est.ok and est.H is not None) else r["e_id"]
        st480 = cv2.resize(still4.astype(np.uint8) * 255, (g.W480, g.H480), interpolation=cv2.INTER_NEAREST)
        est_r = estimate_ego_motion(a480, b480, valid=cv2.bitwise_and(st480, ap))
        r["still_ok"] = int(est_r.ok and est_r.H is not None)
        r["e_still_sparse"] = err(est_r.H) if r["still_ok"] else r["e_id"]
        fb = dense_fit(a480, b480)
        r["fb_flow_med"], r["fb_c4"] = fb.get("flow_med", np.nan), fb.get("share_2", np.nan)
        r["e_fb_dense"] = err(fb["H"]) if fb.get("H") is not None else r["e_id"]
        Ffb = cv2.calcOpticalFlowFarneback(a240, b240, None, **g.FB) * 2.0
        rfb = np.linalg.norm(Ffb - Fc, axis=-1)[sel]
        r["fb_alpha4"], r["fb_pose_res_med"] = float((rfb <= 4).mean()), float(np.median(rfb))
        return r

    jobs = [(i, gi) for gi in range(len(gaps)) for i in range(len(A))]
    rows, futs = [], []
    with ThreadPoolExecutor(workers) as ex:
        for j0 in range(0, len(jobs), bs):
            chunk = jobs[j0:j0 + bs]
            W = [sa.work(A[i], B[i, gi]) for i, gi in chunk]
            fvs = sa.raft_batch([w[0] for w in W], [w[1] for w in W])
            futs += [ex.submit(one, i, gi, w, fv) for (i, gi), w, fv in zip(chunk, W, fvs)]
            while len(futs) > 64:
                rows.append(futs.pop(0).result())
        rows += [f.result() for f in futs]
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=SFIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"{seq}: scored {len(rows)} pairs -> {out_csv}", flush=True)


# -------------------------------------------------------------------- offset
OFIELDS = ["seq", "a", "gap", "delta", "cam_med", "obs_med", "pose_res_med", "alpha4", "n_px"]


def stage_offset(npz: Path, gt_txt: Path, calib: dict, out_csv: Path, max_delta: int = 4, bs: int = 8):
    """Time alignment of the kinematics: pose residual against RAFT flow when the
    pose of video frame f is read at kinematic index f + delta."""
    import stageA_raft as sa
    import stereomis_gt as g
    Z = np.load(npz)
    A, B, D, VIEW, TIS = (Z[k] for k in ("A", "B", "D", "VIEW", "TIS"))
    gaps, K480, R1, seq, starts = Z["gaps"], Z["K480"], Z["R1"], str(Z["seq"]), Z["a"]
    oc = calib["official_convention"]
    poses = g.read_poses(gt_txt)
    rows = []
    jobs = [(i, gi) for gi in range(len(gaps)) for i in range(len(A))]
    for j0 in range(0, len(jobs), bs):
        chunk = jobs[j0:j0 + bs]
        W = [sa.work(A[i], B[i, gi]) for i, gi in chunk]
        fvs = sa.raft_batch([w[0] for w in W], [w[1] for w in W])
        for (i, gi), w, fv in zip(chunk, W, fvs):
            Fo = fv / w[3]
            a, gg = int(starts[i]), int(gaps[gi])
            d480 = np.full((g.H480, g.W480), np.nan)
            d480[0::2, 0::2] = D[i].astype(np.float64)
            base = VIEW[i] & TIS[i] & np.isfinite(D[i])
            om = np.linalg.norm(Fo, axis=-1)
            for dl in range(-max_delta, max_delta + 1):
                if a + dl not in poses or a + gg + dl not in poses:
                    continue
                Fc = g.camera_flow(d480, g.relative(poses[a + dl], poses[a + gg + dl], oc["convention"],
                                                    oc["trans_scale_to_mm"]), K480, R1)
                sel = base & np.isfinite(Fc).all(-1)
                if sel.sum() < 500:
                    continue
                res = np.linalg.norm(Fo - Fc, axis=-1)[sel]
                rows.append({"seq": seq, "a": a, "gap": gg, "delta": dl,
                             "cam_med": float(np.median(np.linalg.norm(Fc, axis=-1)[sel])),
                             "obs_med": float(np.median(om[sel])), "pose_res_med": float(np.median(res)),
                             "alpha4": float((res <= 4).mean()), "n_px": int(sel.sum())})
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=OFIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"{seq}: offset rows {len(rows)} -> {out_csv}", flush=True)


# ------------------------------------------------------------------- summary
EST = {"dense fit (Stage A), tight": "e_dense", "dense fit, loose": "e_dense_L",
       "dense fit, instruments masked": "e_toolmask", "sparse RANSAC (own gate)": "e_sparse",
       "dense fit on the true still set": "e_still_dense", "sparse RANSAC on the true still set": "e_still_sparse",
       "best homography to the camera flow": "e_hfloor", "dense fit on Farneback flow (v2)": "e_fb_dense"}


def _wq(x, w, q=0.5):
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = np.isfinite(x) & np.isfinite(w)
    if not m.any():
        return np.nan
    o = np.argsort(x[m])
    cw = np.cumsum(w[m][o])
    return float(x[m][o][np.searchsorted(cw, q * cw[-1])])


def _q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"median": float(np.median(x)), "p25": float(np.percentile(x, 25)),
            "p75": float(np.percentile(x, 75)), "n": int(len(x))}


def _spearman(a, b):
    import pandas as pd
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    m = a.notna() & b.notna()
    return float(np.corrcoef(a[m].rank(), b[m].rank())[0, 1]) if m.sum() > 3 else None


def _boot(df, fn, n=1000, block_s=60.0, seed=0):
    """Block bootstrap (blocks = 60 s of one sequence) 95% interval of fn(df)."""
    blocks = (df["seq"].astype(str) + ":" + (df["a"] / (df["gap"] / df["dt_s"]) // block_s).astype(int).astype(str)).to_numpy()
    ub = np.unique(blocks)
    groups = {b: np.where(blocks == b)[0] for b in ub}
    rng = np.random.default_rng(seed)
    vals = [fn(df.iloc[np.concatenate([groups[b] for b in rng.choice(ub, len(ub), replace=True)])]) for _ in range(n)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def _block(sub, boot_n):
    d = {"n_pairs": int(len(sub)), "sequences": sorted(sub["seq"].unique().tolist())}
    for c in ("cam_med", "obs_med", "flow_med", "fb_flow_med", "pose_res_med", "tool_share",
              "alpha2", "alpha4", "alpha6", "alpha_rel", "alpha4_scaled", "fb_alpha4",
              "c2", "c4", "c6", "fb_c4", "c4_tissue", "coh_prec4", "coh_rec4", "static2", "res_med"):
        d[c] = _q(sub[c])
    mv = sub[sub["cam_med"] >= 5]                       # ratios are noise when the camera is still
    d["kin_scale_camera_moving"] = _q(mv["kin_scale"])
    d["pose_res_over_cam_camera_moving"] = _q(mv["pose_res_med"] / mv["cam_med"])
    d["share_pose_valid"] = float(sub["pose_valid"].mean())
    d["c4_check_max_abs_diff"] = float(np.nanmax(np.abs(sub["c4"] - sub["c4_chk"])))
    for col in ("alpha4", "c4", "fb_c4", "fb_alpha4"):
        d[f"share_{col}_ge_0.5"] = float((sub[col] >= 0.5).mean())
    d["share_alpha4_ge_0.5_ci"] = _boot(sub, lambda x: (x["alpha4"] >= 0.5).mean(), n=boot_n)
    d["weighted_natural_frequency"] = {c: _wq(sub[c], sub["w"]) for c in ("cam_med", "alpha4", "c4", "fb_c4", "flow_med")}
    d["proxy_validity"] = {"spearman_c4_alpha4": _spearman(sub["c4"], sub["alpha4"]),
                           "spearman_fb_c4_alpha4": _spearman(sub["fb_c4"], sub["alpha4"]),
                           "spearman_c4_tissue_alpha4": _spearman(sub["c4_tissue"], sub["alpha4"]),
                           "median_c4_minus_alpha4": float(np.nanmedian(sub["c4"] - sub["alpha4"])),
                           "median_fb_c4_minus_alpha4": float(np.nanmedian(sub["fb_c4"] - sub["alpha4"]))}
    mov = sub[sub["cam_med"] >= 2]
    if len(mov) >= 5:
        e0 = mov["e_id"].mean()
        sk = {"n": int(len(mov)), "identity_err_px": float(e0), "sparse_gate_pass": float(mov["s_ok"].mean()),
              "true_still_gate_pass": float(mov["still_ok"].mean())}
        for lab, col in EST.items():
            sk[lab] = {"skill": float(1 - mov[col].mean() / e0), "err_px": float(mov[col].mean()),
                       "median_ratio_to_identity": float(np.nanmedian(mov[col] / mov["e_id"])),
                       "share_worse_than_identity": float((mov[col] > mov["e_id"]).mean()),
                       "ci": _boot(mov, lambda x, col=col: 1 - x[col].mean() / x["e_id"].mean(), n=boot_n)}
        d["skill_camera_moving"] = sk
    return d


def stage_summary(csv_dir: Path, out_json: Path):
    import os
    import pandas as pd
    from stereomis_gt import drop_unsynced
    P = pd.concat([pd.read_csv(f) for f in sorted(csv_dir.glob(os.environ.get("CSV_GLOB", "gt1s_*.csv")))],
                  ignore_index=True)
    excl = [s for s in os.environ.get("EXCLUDE", "").split(",") if s]
    P = P[(P["n_px"] >= 500) & (P["has_mask"] == 1) & ~P["seq"].isin(excl)]
    P = drop_unsynced(P).copy()                           # kinematics that do not belong to the video
    P["dt"] = P["dt_s"].map(lambda x: min(DTS, key=lambda d: abs(d - x)))
    res = {"n_rows": int(len(P)), "sequences": sorted(P["seq"].unique().tolist()), "excluded": excl, "by_gap": {}}
    for dt, sub in P.groupby("dt"):
        key = f"{dt:.3f}s"
        d = {"all": _block(sub, 500), "pose_valid": _block(sub[sub["pose_valid"] == 1], 500)}
        st = sub[sub["cam_med"] < 2]                      # camera still per kinematics: all motion is the scene's
        d["camera_still"] = {"n": int(len(st)), "flow_med": _q(st["flow_med"]), "fb_flow_med": _q(st["fb_flow_med"]),
                             "c4": _q(st["c4"]), "share_c4_ge_0.5": float((st["c4"] >= 0.5).mean()),
                             "static2": _q(st["static2"]),
                             "flow_med_ci": _boot(st, lambda x: x["flow_med"].median(), n=500)}
        mv = sub[sub["cam_med"] >= 10]                    # magnitude check of RAFT against the kinematics
        d["magnitude_camera_ge10"] = {"n": int(len(mv)), "ratio_flow_to_cam": _q(mv["flow_med"] / mv["cam_med"]),
                                      "ratio_fb_flow_to_cam": _q(mv["fb_flow_med"] / mv["cam_med"]),
                                      "spearman_flow_cam": _spearman(mv["flow_med"], mv["cam_med"]),
                                      "spearman_fb_flow_cam": _spearman(mv["fb_flow_med"], mv["cam_med"]),
                                      "pose_res_over_cam": _q(mv["pose_res_med"] / mv["cam_med"])}
        d["by_camera_px"] = {}
        for lo, hi in zip((0, 2, 10, 30, 80), (2, 10, 30, 80, np.inf)):
            b = sub[(sub["cam_med"] >= lo) & (sub["cam_med"] < hi)]
            if len(b) >= 10:
                d["by_camera_px"][f"{lo:g}-{hi:g}"] = _block(b, 200)
        # by OBSERVED (pose-free) RAFT motion, the only stratifier available on CholecT50; the sample is
        # stratified by camera motion, so shares and skills are also given with natural-frequency weights w
        d["by_raft_flow_px"] = {}
        for lo, hi in zip((0, 10, 20, 30, 50, 80), (10, 20, 30, 50, 80, np.inf)):
            b = sub[(sub["flow_med"] >= lo) & (sub["flow_med"] < hi)]
            if len(b) < 10:
                continue
            w = b["w"].to_numpy()
            row = {"n": int(len(b)), "natural_share": float(w.sum() / sub["w"].sum()),
                   "alpha4": _q(b["alpha4"]), "c4": _q(b["c4"]), "fb_c4": _q(b["fb_c4"]), "cam_med": _q(b["cam_med"]),
                   "cam_med_weighted": _wq(b["cam_med"], w),
                   "camera_still_share": float((b["cam_med"] < 2).mean()),
                   "camera_still_share_weighted": float(w[(b["cam_med"] < 2).to_numpy()].sum() / w.sum()),
                   "share_c4_ge_0.5": float((b["c4"] >= 0.5).mean()), "skill": {}}
            for lab, col in EST.items():
                e, e0 = b[col].to_numpy(), b["e_id"].to_numpy()
                row["skill"][lab] = {"skill": float(1 - e.mean() / e0.mean()),
                                     "skill_weighted": float(1 - (w * e).sum() / (w * e0).sum()),
                                     "share_worse_than_identity": float((e > e0).mean()),
                                     "ci": _boot(b, lambda x, col=col: 1 - x[col].mean() / x["e_id"].mean(), n=200)}
            d["by_raft_flow_px"][f"{lo:g}-{hi:g}"] = row
        res["by_gap"][key] = d
    out_json.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {"n": v["all"]["n_pairs"], "alpha4": v["all"]["alpha4"], "c4": v["all"]["c4"],
                          "rho": v["all"]["proxy_validity"]["spearman_c4_alpha4"]} for k, v in res["by_gap"].items()},
                     indent=1))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "export":
        stage_export(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4]),
                     int(sys.argv[5]) if len(sys.argv) > 5 else 100)
    elif st == "score":
        stage_score(Path(sys.argv[2]), Path(sys.argv[3]))
    elif st == "summary":
        stage_summary(Path(sys.argv[2]), Path(sys.argv[3]))
    elif st == "offset":
        import os
        stage_offset(Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text()), Path(sys.argv[5]),
                     max_delta=int(os.environ.get("OFFSET_MAX", 4)))
    else:
        raise SystemExit(__doc__)
