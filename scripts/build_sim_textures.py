"""Instrument-free tissue background pools for the simulator studies, sampled from StereoMIS.

Rule (fixed before any benchmark run on these pools), applied to every sequence:
  1. split the sequence into n_keep equal time segments and take the 5 evenly
     spaced frames of each segment that carry a released instrument mask;
  2. rectify the left view, because the masks are drawn on the rectified view;
  3. grow the instrument mask by 2% of the image width and find the largest 4:3
     window, at any position, without a single grown-mask pixel and without
     undefined rectification border (ties: the window closest to the centre);
  4. keep, in each segment, the frame with the largest window (ties: closest to
     the segment centre) and write it as a 320x240 PNG named <sequence>_<frame>.png.
     A segment without a window of at least 320x240 px gives its place to the
     next-best frame of the other segments.
Masks: 0 = instrument in both released encodings (0/1 in P3, 0/255 elsewhere).

  python scripts/build_sim_textures.py [out_dir=data/sim_textures/toolfree] [n_keep=12] [n_keep_P1_P3=n_keep]

SimTraj-Bench (E4) uses the defaults. The identifiability grid and the policy
study (E3) use a larger pool, data/sim_textures/toolfree_e3 (n_keep=48 per P2
sequence, 96 from each of P1 and P3). Training (P2) and evaluation (P1, P3)
subjects stay disjoint. index.json lists the window of every image.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import stereomis_gt as g  # noqa: E402

SEQS = ("P1", "P2_0", "P2_1", "P2_2", "P2_3", "P2_4", "P2_5", "P2_7", "P2_8", "P3")
CAND_PER_KEEP = 5                # candidates per kept frame
GROW = 0.02                      # mask growth, share of the image width
W, H = 320, 240


def largest_window(bad: np.ndarray, step: int):
    """(x0, y0, w, h) of the largest 4:3 window without a True pixel in ``bad``; None if below 320x240."""
    hh, ww = bad.shape
    I = cv2.integral(bad.astype(np.uint8))
    for w in range(min(ww, hh * 4 // 3) // (4 * step) * (4 * step), W - 1, -4 * step):
        h = w * 3 // 4
        xs, ys = np.arange(0, ww - w + 1, step), np.arange(0, hh - h + 1, step)
        s = I[np.ix_(ys + h, xs + w)] - I[np.ix_(ys, xs + w)] - I[np.ix_(ys + h, xs)] + I[np.ix_(ys, xs)]
        yy, xx = np.where(s == 0)
        if len(xx):
            d = (xs[xx] + w / 2 - ww / 2) ** 2 + (ys[yy] + h / 2 - hh / 2) ** 2
            k = int(np.argmin(d))
            return int(xs[xx[k]]), int(ys[yy[k]]), w, h
    return None


def build_sequence(job) -> list:
    name, quota, out = job
    cv2.setNumThreads(1)
    seq = ROOT / "data/raw/stereomis_x/StereoMIS_0_0_1" / name
    rect = g.Rectifier(g.read_calib(seq / "StereoCalibration.ini"), swap=False)
    mw, mh = rect.size
    inside = cv2.remap(np.full((mh, mw), 255, np.uint8), rect.m1[0], rect.m1[1], cv2.INTER_LINEAR) == 255
    cap = cv2.VideoCapture(str(g.video_of(seq)))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    have = np.array(sorted(int(p.stem[:-1]) for p in (seq / "masks").glob("*l.png")))
    have = have[(have >= 0.02 * n) & (have <= 0.98 * n)]
    r = max(1, round(GROW * mw))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    edges = np.linspace(have[0], have[-1] + 1, quota + 1)
    best, spare = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        seg = have[(have >= lo) & (have < hi)]
        if not len(seg):
            continue
        wins = []
        for idx in np.unique(seg[np.linspace(0, len(seg) - 1, CAND_PER_KEEP + 2)[1:-1].round().astype(int)]):
            m = cv2.imread(str(seq / "masks" / f"{idx:06d}l.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            tool = (m == 0).astype(np.uint8)
            if tool.shape != (mh, mw):
                tool = cv2.resize(tool, (mw, mh), interpolation=cv2.INTER_NEAREST)
            w = largest_window((cv2.dilate(tool, kernel) > 0) | ~inside, step=mw // 320)
            if w is not None:
                wins.append((-w[2], abs(idx - (lo + hi) / 2), int(idx), w, float(tool.mean())))
        wins.sort()
        best += wins[:1]
        spare += wins[1:]
    best += sorted(spare)[:quota - len(best)]
    keep = {i: (w, f) for _, _, i, w, f in best}
    index = []
    for i in range(max(keep) + 1):
        if not cap.grab():
            break
        if i not in keep:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            continue
        left = cv2.remap(fr[: fr.shape[0] // 2], rect.m1[0], rect.m1[1], cv2.INTER_LINEAR)
        (x0, y0, w, h), frac = keep[i]
        cv2.imwrite(str(out / f"{name}_{i:06d}.png"),
                    cv2.resize(left[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_AREA))
        index.append({"sequence": name, "frame": i, "window": [x0, y0, w, h], "image_size": [mw, mh],
                      "tool_fraction_full_frame": round(frac, 4), "tool_pixels_in_window": 0})
    cap.release()
    ws = [d["window"][2] / mw for d in index]
    print(f"{name}: {n} frames, kept {len(index)}, window width {min(ws):.2f}-{max(ws):.2f} "
          f"(median {np.median(ws):.2f}) of the image", flush=True)
    return index


def main():
    argv = sys.argv
    out = Path(argv[1]) if len(argv) > 1 else ROOT / "data/sim_textures/toolfree"
    n_keep = int(argv[2]) if len(argv) > 2 else 12
    n_eval = int(argv[3]) if len(argv) > 3 else n_keep
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.png")):
        raise SystemExit(f"{out} already holds images; use an empty directory")
    jobs = [(s, n_keep if s.startswith("P2") else n_eval, out) for s in SEQS]
    with ProcessPoolExecutor(4) as ex:
        index = [d for part in ex.map(build_sequence, jobs) for d in part]
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
