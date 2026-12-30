"""Diagnostic experiment entry point.

Stage A (now, offline): per-frame ego-motion estimation + AP-by-bin on any
  frame-folder dataset with CholecT-style label files (or the synthetic smoke set).
Stage B (once a trained model exists): plug `--scores <logits.npz>` in and the same
  script produces the paper's first figure (verb AP vs ego-motion bin).

Usage:
  python scripts/diag/run_diagnostic.py --root data/smoke --out results/smoke
  python scripts/diag/run_diagnostic.py --root data/raw/cholect50 --out results/cholect50 \
         --scores results/model_logits.npz --component verb
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))

from egomotion.binning import binned_ap_table, multilabel_ap  # noqa: E402
from egomotion.ego_estimator import estimate_ego_motion, residual_motion_on_region  # noqa: E402
from egomotion.labels import load_labels  # noqa: E402


def ego_metrics_for_video(frames_dir: pathlib.Path, max_frames: int) -> list[dict]:
    files = sorted(frames_dir.glob("*.png"))
    files = files[:max_frames]
    grays = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
    grays = [g for g in grays if g is not None]
    out = []
    for i in range(1, len(grays)):
        est = estimate_ego_motion(grays[i - 1], grays[i])
        out.append({"frame": i + 1,  # label files are 1-based
                    "ego_tx": est.translation_px,
                    "ego_zoom": est.zoom_log,
                    "ego_rot": est.rotation_deg,
                    "inlier_ratio": est.inlier_ratio,
                    "n_tracks": est.n_tracks,
                    "ok": est.ok})
    return out


def scores_from_labels(rows: list[dict], n_classes: int) -> np.ndarray:
    """Fallback 'scores' when no model is available yet: oracle labels + noise.

    Only for plumbing verification of the binning code path — NOT for science.
    """
    rng = np.random.default_rng(0)
    ys, ss = [], []
    for r in rows:
        y = np.zeros(n_classes, dtype=int)
        for tid in r["triplet_ids"]:
            y[tid - 1] = 1
        ys.append(y)
        ss.append(y.astype(float) * 0.7 + rng.uniform(0, 0.3, n_classes))
    return np.stack(ys), np.stack(ss)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--max-frames", type=int, default=10_000)
    ap.add_argument("--n-bins", type=int, default=5)
    ap.add_argument("--scores", type=pathlib.Path, default=None,
                    help="optional npz with y_true/scores arrays (N x C)")
    ap.add_argument("--component", choices=["triplet", "verb", "instrument"],
                    default="triplet")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    label_files = sorted(p for p in args.root.glob("VID*.txt"))
    if not label_files:
        label_files = sorted(p for p in args.root.glob("*.txt"))
    if not label_files:
        sys.exit(f"no label files under {args.root}")

    all_rows: list[dict] = []
    per_video: list[dict] = []
    for lf in label_files:
        vid = lf.stem
        frames_dir = args.root / "data" / vid
        if not frames_dir.is_dir():
            print(f"[skip] {vid}: no frame dir")
            continue
        labels = load_labels(lf)
        metrics = ego_metrics_for_video(frames_dir, args.max_frames)
        label_by_frame = {fl.frame_idx: fl for fl in labels}
        kept = 0
        for m in metrics:
            fl = label_by_frame.get(m["frame"])
            if fl is None or not m["ok"]:
                continue
            m["video"] = vid
            m["triplet_ids"] = fl.triplet_ids
            all_rows.append(m)
            kept += 1
        if metrics:
            ego = np.array([m["ego_tx"] for m in metrics])
            ok = np.array([m["ok"] for m in metrics])
            per_video.append({"video": vid, "n_pairs": len(metrics),
                              "ok_ratio": float(ok.mean()),
                              "ego_med": float(np.nanmedian(ego))})
            print(f"{vid}: pairs={len(metrics)} ok={ok.mean():.2f} "
                  f"ego|tx| median={np.nanmedian(ego):.2f}px")

    if not all_rows:
        sys.exit("no usable frames (all ego estimates failed?)")

    # persist raw per-frame metrics
    cols = ["video", "frame", "ego_tx", "ego_zoom", "ego_rot",
            "inlier_ratio", "n_tracks", "triplet_ids"]
    with open(args.out / "ego_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            r2 = dict(r)
            r2["triplet_ids"] = " ".join(map(str, r["triplet_ids"]))
            w.writerow({c: r2[c] for c in cols})
    with open(args.out / "per_video.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["video", "n_pairs", "ok_ratio", "ego_med"])
        w.writeheader()
        w.writerows(per_video)

    # optional AP-by-bin (needs model scores; falls back to oracle-noise plumbing)
    if args.scores and args.scores.exists():
        z = np.load(args.scores)
        y_true, scores = z["y_true"], z["scores"]
    else:
        print("[note] no --scores given; using oracle+noise scores to exercise "
              "the binning path (plumbing only).")
        y_true, scores = scores_from_labels([r for r in all_rows], n_classes=2)

    n = min(len(all_rows), len(y_true))
    ego = np.array([r["ego_tx"] for r in all_rows][:n])
    rows = binned_ap_table(y_true[:n], scores[:n], ego, n_bins=args.n_bins)
    print(f"\nAP by ego-motion bin ({args.component}):")
    print(f"{'bin':>4} {'count':>7} {'ego[px]':>14} {'AP':>8}")
    for r in rows:
        lo = f"{r['ego_lo']:.2f}" if np.isfinite(r["ego_lo"]) else "-"
        hi = f"{r['ego_hi']:.2f}" if np.isfinite(r["ego_hi"]) else "-"
        ap_s = f"{r['ap']:.4f}" if np.isfinite(r["ap"]) else "-"
        print(f"{r['bin']:>4} {r['count']:>7} {lo + '-' + hi:>14} {ap_s:>8}")
    overall = multilabel_ap(y_true[:n], scores[:n])
    print(f"overall AP = {overall:.4f}")
    with open(args.out / "binned_ap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["bin", "count", "ego_lo", "ego_hi", "ap"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}/ego_metrics.csv, per_video.csv, binned_ap.csv")


if __name__ == "__main__":
    main()
