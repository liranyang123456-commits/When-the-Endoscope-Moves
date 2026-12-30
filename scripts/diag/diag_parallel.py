"""Stage-A diagnostic on real CholecT50: parallel per-video ego-motion metrics.

Usage: python3 diag_parallel.py <cholect50_root> <out_dir> [n_workers]
Outputs: <out>/ego_<VID>.csv per video, then merged ego_metrics.csv + summary.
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
from egomotion.ego_estimator import estimate_ego_motion  # noqa: E402
from egomotion.labels import load_labels  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 32
OUT.mkdir(parents=True, exist_ok=True)


def process_video(vid: str) -> str:
    csv_path = OUT / f"ego_{vid}.csv"
    if csv_path.exists():
        return vid
    try:
        return _process_video_inner(vid, csv_path)
    except Exception as e:  # noqa: BLE001 — log and continue with other videos
        print(f"[ERROR] {vid}: {e}", flush=True)
        return vid


def _process_video_inner(vid: str, csv_path: Path) -> str:
    files = sorted((ROOT / "data" / vid).glob("*.png"))
    labels = {fl.frame_idx: fl for fl in load_labels(ROOT / "triplet" / f"{vid}.txt")}
    verb_files = ROOT / "verb" / f"{vid}.txt"
    verbs = {fl.frame_idx: fl.triplet_ids for fl in load_labels(verb_files)} if verb_files.exists() else {}
    grays = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
    rows = []
    for i in range(1, len(grays)):
        if grays[i] is None or grays[i - 1] is None:
            continue
        if files[i].stem != f"{i:06d}":  # gap in frames (blacked-out removed)
            continue
        est = estimate_ego_motion(grays[i - 1], grays[i])
        fno = i + 1
        rows.append({
            "video": vid, "frame": fno,
            "ego_tx": est.translation_px, "ego_zoom": est.zoom_log,
            "ego_rot": est.rotation_deg, "inlier_ratio": est.inlier_ratio,
            "n_tracks": est.n_tracks, "ok": int(est.ok),
            "n_triplets": len(labels[fno].triplet_ids) if fno in labels else 0,
            "n_verbs": len(verbs.get(fno, [])),
        })
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                           ["video", "frame"])
        w.writeheader()
        w.writerows(rows)
    return vid


if __name__ == "__main__":
    vids = sorted(p.stem for p in (ROOT / "triplet").glob("VID*.txt"))
    print(f"{len(vids)} videos, {WORKERS} workers", flush=True)
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, vid in enumerate(pool.imap_unordered(process_video, vids), 1):
            print(f"[{i}/{len(vids)}] {vid} ({time.time()-t0:.0f}s)", flush=True)
    # merge
    all_rows = []
    for csv_path in sorted(OUT.glob("ego_VID*.csv")):
        with open(csv_path) as fh:
            all_rows.extend(csv.DictReader(fh))
    with open(OUT / "ego_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    # summary
    tx = np.array([float(r["ego_tx"]) for r in all_rows if r["ok"] == "1"])
    okr = np.mean([int(r["ok"]) for r in all_rows])
    print(f"\nmerged {len(all_rows)} frame-pairs -> {OUT/'ego_metrics.csv'}")
    print(f"ok-ratio: {okr:.3f}")
    print("ego_tx percentiles (px):",
          {p: round(float(np.percentile(tx, p)), 2) for p in (5, 25, 50, 75, 90, 95, 99)})
