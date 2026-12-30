"""Stage A v2: per-pair camera-motion diagnostics on ALL consecutive CholecT50 pairs.

v1 kept only pairs whose sparse LK+RANSAC fit passed an inlier gate (38% of
pairs), summarised motion by a scalar that mixes the translation measured at
the image origin with the inlier residual, and ignored the endoscope aperture
(whose black surround has zero flow and whose rim is perfectly static in the
image). v2 restricts everything to the eroded endoscope view and records, for
every consecutive annotated pair:
  sparse : LK+RANSAC homography -> ok flag, inlier ratio, #tracks, mean corner
           displacement of the fitted H
  dense  : Farneback flow -> RANSAC homography on a flow lattice -> share of
           the view coherent with ONE global motion at 2/4/6 px (480-px height
           units), the fitted displacement, total-flow quantiles, the strictly
           static share (<2 px) and the median residual after compensation;
           ``L_`` keys: a loose (3 px at 240-px height) dominant-motion fit
  quality: brightness, black fraction, Laplacian variance, usable-view share
All displacements are in px at 480-px image height (HD videos are downscaled).

Usage: python diag_v2.py <cholect50_root> <out_dir> [workers]
Output: <out>/ego_<VID>.csv per video, merged <out>/ego_metrics_v2.csv
"""
from __future__ import annotations

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/data/egomotion/code/src")
from egomotion.ego_estimator import (aperture_mask, corner_displacement,  # noqa: E402
                                     dense_fit, estimate_ego_motion,
                                     linear_part_magnitudes, mean_displacement,
                                     resize_to_height)
from egomotion.labels import load_labels  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 60
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = ["video", "frame", "n_triplets", "n_verbs", "n_inst", "h", "w",
          "valid_frac", "mean", "std", "black_frac", "lap_var",
          "s_ok", "s_inl", "s_n", "s_disp", "s_mdisp", "s_rot", "s_zoom",
          "d_ok", "d_inl", "d_share1", "d_share2", "d_share3", "d_disp", "d_mdisp",
          "d_rot", "d_zoom", "res_med", "static_share",
          "flow_med", "flow_p25", "flow_p90",
          "L_ok", "L_inl", "L_disp", "L_mdisp", "L_rot", "L_zoom"]


def _nan(v) -> float:
    return float(v) if v is not None and np.isfinite(v) else np.nan


def pair_metrics(prev: np.ndarray, cur: np.ndarray) -> dict:
    valid = aperture_mask(prev)
    est = estimate_ego_motion(prev, cur, valid=valid)
    d = dense_fit(prev, cur)
    r = {"valid_frac": float(valid.mean()),
         "s_ok": int(est.ok), "s_inl": _nan(est.inlier_ratio), "s_n": int(est.n_tracks),
         "s_disp": np.nan, "s_mdisp": np.nan, "s_rot": np.nan, "s_zoom": np.nan,
         "d_ok": int(d["ok"]), "d_inl": _nan(d["inlier_ratio"]),
         "d_share1": _nan(d["share_1"]), "d_share2": _nan(d["share_2"]),
         "d_share3": _nan(d["share_3"]), "d_disp": _nan(d["disp"]),
         "d_mdisp": _nan(d["mean_disp"]), "d_rot": _nan(d["rot"]),
         "d_zoom": _nan(d["zoom"]), "res_med": _nan(d["res_med"]),
         "static_share": _nan(d["static_share"]),
         "flow_med": d["flow_med"], "flow_p25": d["flow_p25"], "flow_p90": d["flow_p90"],
         "L_ok": int(d["L_ok"]), "L_inl": _nan(d["L_inlier_ratio"]),
         "L_disp": _nan(d["L_disp"]), "L_mdisp": _nan(d["L_mean_disp"]),
         "L_rot": _nan(d["L_rot"]), "L_zoom": _nan(d["L_zoom"])}
    if est.H is not None:
        r["s_disp"] = corner_displacement(est.H, cur.shape)
        r["s_mdisp"] = mean_displacement(est.H, cur.shape)
        z, rot = linear_part_magnitudes(est.H)
        r["s_rot"], r["s_zoom"] = rot, z
    half = cv2.resize(cur, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    r["mean"] = float(half.mean())
    r["std"] = float(half.std())
    r["black_frac"] = float((half < 12).mean())
    r["lap_var"] = float(cv2.Laplacian(half, cv2.CV_32F).var())
    return r


def process_chunk(args) -> tuple[str, int, int]:
    """Pairs of one video whose current-file index is c mod nparts (chunking
    keeps long / HD videos from dominating the wall time)."""
    vid, c, nparts = args
    cv2.setNumThreads(1)
    files = sorted((ROOT / "data" / vid).glob("*.png"))
    lab = {fl.frame_idx: len(fl.triplet_ids)
           for fl in load_labels(ROOT / "triplet" / f"{vid}.txt")}
    vlab = {fl.frame_idx: len(fl.triplet_ids)
            for fl in load_labels(ROOT / "verb" / f"{vid}.txt")}
    ilab = {fl.frame_idx: len(fl.triplet_ids)
            for fl in load_labels(ROOT / "instrument" / f"{vid}.txt")}
    rows = []
    prev, prev_contig = None, False
    for i, f in enumerate(files):
        contiguous = f.stem == f"{i:06d}"
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) if contiguous else None
        if g is not None:
            g = resize_to_height(g)
        if contiguous and prev_contig and prev is not None and g is not None \
                and prev.shape == g.shape and i % nparts == c:
            fno = i + 1
            r = pair_metrics(prev, g)
            r.update(video=vid, frame=fno, n_triplets=lab.get(fno, 0),
                     n_verbs=vlab.get(fno, 0), n_inst=ilab.get(fno, 0),
                     h=g.shape[0], w=g.shape[1])
            rows.append(r)
        prev, prev_contig = g, contiguous
    with open(OUT / f"ego_{vid}_part{c}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return vid, c, len(rows)


if __name__ == "__main__":
    NP = 3
    vids = sorted(p.stem for p in (ROOT / "triplet").glob("VID*.txt"))
    jobs = [(v, c, NP) for v in vids for c in range(NP)
            if not (OUT / f"ego_{v}_part{c}.csv").exists()]
    print(f"{len(vids)} videos, {len(jobs)} chunks to do, {WORKERS} workers", flush=True)
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, (vid, c, n) in enumerate(pool.imap_unordered(process_chunk, jobs), 1):
            print(f"[{i}/{len(jobs)}] {vid}/{c}: {n} pairs ({time.time()-t0:.0f}s)", flush=True)
    with open(OUT / "ego_metrics_v2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for vid in vids:
            for c in range(NP):
                with open(OUT / f"ego_{vid}_part{c}.csv") as fr:
                    w.writerows(csv.DictReader(fr))
    print(f"merged -> {OUT}/ego_metrics_v2.csv ({time.time()-t0:.0f}s)", flush=True)
