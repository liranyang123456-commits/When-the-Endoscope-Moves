"""CPU latency of one MAF-Track step (aperture mask + Shi-Tomasi + pyramidal LK + RANSAC + gate).

Decodes N+1 consecutive frames of a 25-fps video starting at a given frame, converts them to
480-px gray (as in all MAF-Track runs), and times estimate_ego_motion per step on one thread
(cv2.setNumThreads(1)), after 20 warm-up steps. Decoding and resizing are not timed.

Usage: python -I scripts/maftrack_cpu_timing.py <video.mp4> <start_frame> <n_steps> <out.json>
"""
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion.ego_estimator import aperture_mask, estimate_ego_motion, resize_to_height  # noqa: E402


def main():
    path, start, n, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    while len(frames) < n + 21:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(resize_to_height(fr, 480), cv2.COLOR_BGR2GRAY))
    cap.release()
    ts, oks = [], []
    for i in range(len(frames) - 1):
        t0 = time.perf_counter()
        e = estimate_ego_motion(frames[i], frames[i + 1], valid=aperture_mask(frames[i]))
        dt = time.perf_counter() - t0
        if i >= 20:
            ts.append(dt * 1000)
            oks.append(bool(e.ok))
    ts = np.array(ts)
    res = {"video": path.stem, "start": start, "n_steps": int(ts.size), "frame_shape": list(frames[0].shape),
           "threads": 1, "cpu": platform.processor(), "machine": platform.machine(),
           "opencv": cv2.__version__, "ms_median": float(np.median(ts)), "ms_mean": float(ts.mean()),
           "ms_p90": float(np.percentile(ts, 90)), "steps_per_s_median": float(1000 / np.median(ts)),
           "accepted": float(np.mean(oks))}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
