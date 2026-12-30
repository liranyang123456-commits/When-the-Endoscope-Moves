"""Compute pooled dense-flow features + ego metrics for consecutive frame pairs.

Runs over ALL videos with triplet labels (skips ones already done).
Outputs:
  <stageA>/ego_<VID>.csv            (same schema as diag_parallel)
  <mirror>/flow_features.npz        X[N,84], video[N], frame[N] (1-based)

Usage: python flow_features.py <cholect50_root> <mirror_dir> <stageA_dir> [workers]
"""
from __future__ import annotations

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(sys.argv[1])
MIRROR = Path(sys.argv[2])
STAGE_A = Path(sys.argv[3])
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 48

sys.path.insert(0, "/data/egomotion/code/src")
from egomotion.ego_estimator import estimate_ego_motion  # noqa: E402
from egomotion.labels import load_labels  # noqa: E402

GRID = 6
HIST_BINS = 8


def flow_features(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """84-d pooled Farneback flow descriptor on 240p grayscale."""
    h, w = 240, 320
    p = cv2.resize(prev_gray, (w, h), interpolation=cv2.INTER_AREA)
    c = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    fv = cv2.calcOpticalFlowFarneback(p, c, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.linalg.norm(fv, axis=2)
    feats = []
    gs = h // GRID, w // GRID
    for i in range(GRID):
        for j in range(GRID):
            cell = fv[i * gs[0]:(i + 1) * gs[0], j * gs[1]:(j + 1) * gs[1]]
            feats += [float(np.mean(cell[..., 0])), float(np.mean(cell[..., 1]))]
    hist, _ = np.histogram(mag, bins=HIST_BINS, range=(0, 10), density=False)
    feats += (hist / max(hist.sum(), 1)).tolist()
    feats += [float(np.percentile(mag, q)) for q in (50, 75, 90, 95)]
    return np.array(feats, dtype=np.float32)


def process_video(vid: str):
    ego_path = STAGE_A / f"ego_{vid}.csv"
    files = sorted((ROOT / "data" / vid).glob("*.png"))
    labels = {fl.frame_idx: fl for fl in load_labels(ROOT / "triplet" / f"{vid}.txt")}
    grays = []
    for f in files:
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        grays.append(g)
    rows, X, frs = [], [], []
    for i in range(1, len(grays)):
        if grays[i] is None or grays[i - 1] is None:
            continue
        if files[i].stem != f"{i:06d}":
            continue
        fno = i + 1
        est = estimate_ego_motion(grays[i - 1], grays[i])
        rows.append({
            "video": vid, "frame": fno,
            "ego_tx": est.translation_px, "ego_zoom": est.zoom_log,
            "ego_rot": est.rotation_deg, "inlier_ratio": est.inlier_ratio,
            "n_tracks": est.n_tracks, "ok": int(est.ok),
            "n_triplets": len(labels[fno].triplet_ids) if fno in labels else 0,
            "n_verbs": 0,
        })
        X.append(flow_features(grays[i - 1], grays[i]))
        frs.append(fno)
    if not ego_path.exists() and rows:
        with open(ego_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return vid, np.array(X), np.array(frs)


if __name__ == "__main__":
    vids = sorted(p.stem for p in (ROOT / "triplet").glob("VID*.txt"))
    todo = [v for v in vids if not (STAGE_A / f"ego_{v}.csv").exists()]
    print(f"videos total={len(vids)} todo={len(todo)}", flush=True)
    t0 = time.time()
    Xs, vss, frs = [], [], []
    with Pool(WORKERS) as pool:
        for i, (vid, X, fr) in enumerate(pool.imap_unordered(process_video, vids), 1):
            if len(X):
                Xs.append(X)
                vss += [vid] * len(X)
                frs.append(fr)
            print(f"[{i}/{len(vids)}] {vid} +{len(X)} pairs ({time.time()-t0:.0f}s)", flush=True)
    X = np.concatenate(Xs)
    np.savez_compressed(MIRROR / "flow_features.npz", X=X,
                        video=np.array(vss), frame=np.concatenate(frs))
    print(f"saved flow features: {X.shape} -> {MIRROR/'flow_features.npz'}", flush=True)
