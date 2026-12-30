"""Do the released StereoMIS kinematics belong to the video? Checked block by block, without any motion estimator.

For every 0.1-s step whose kinematic camera motion moves the image centre by 5-120 px, the earlier frame is warped by
the kinematic homography (median scene depth) and compared with the later frame. If the kinematics describe this video,
the warp lowers the photometric error (mean absolute difference of band-passed grey images) relative to no warp. A 30-s
block fails when it has at least 20 such steps and the median relative reduction over them is negative.

    python scripts/stereomis_sync_check.py [out.json]
Writes results/stereomis/sync_check.json: every judged block, and "unsynced" = {sequence: [[first frame, end frame), ...]},
which stereomis_gt.is_synced() applies in all StereoMIS analyses. (P2_6 as a whole was already excluded: its kinematics
match the optical flow at no clock offset.)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import stereomis_gt as g  # noqa: E402
from stereomis_trajectory import apply_H_pts, gt_camera_homography  # noqa: E402

SEQS = ("P1", "P2_0", "P2_1", "P2_2", "P2_3", "P2_4", "P2_5", "P2_6", "P2_7", "P2_8", "P3")
STEP_S, BLOCK_S = 0.1, 30.0
MOTION_PX, MIN_STEPS = (5.0, 120.0), 20


def band_pass(G: np.ndarray) -> np.ndarray:
    f = cv2.GaussianBlur(G.astype(np.float32), (0, 0), 3)
    return f - cv2.GaussianBlur(f, (0, 0), 20)


def run(seq: str) -> tuple[str, float, list[tuple[int, float]]]:
    """(sequence, fps, [(first frame, relative reduction of the photometric error)] over the judged steps)."""
    cv2.setNumThreads(1)
    base = HERE.parent
    dl = int(json.loads((base / "results/stereomis/gt1s_aligned/deltas.json").read_text())[seq])
    d = base / "data/raw/stereomis_x/StereoMIS_0_0_1" / seq
    oc = json.loads((base / f"results/stereomis/calib_{seq}.json").read_text())["official_convention"]
    rc = g.Rectifier(g.read_calib(d / "StereoCalibration.ini"), oc["left_half"] == "bottom")
    poses = g.read_poses(d / "groundtruth.txt")
    Z = np.load(base / f"results/stereomis/gt1s/pairs_{seq}.npz")
    fps = float(Z["fps"])
    z = Z["D"][np.isfinite(Z["D"]) & (Z["D"] > 10) & (Z["D"] < 250)]
    z = float(np.median(z)) if len(z) else 75.0
    st, centre = max(1, round(fps * STEP_S)), np.array([[g.W480 / 2, g.H480 / 2]])
    cap, i, prev, out = cv2.VideoCapture(str(g.video_of(d))), 0, None, []
    while cap.grab():
        if i % st == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            G = cv2.cvtColor(rc.rect(rc.split(f)[0], 0), cv2.COLOR_BGR2GRAY)
            cur = (band_pass(G), cv2.erode((G > 8).astype(np.uint8), np.ones((25, 25), np.uint8)))
            a = i - st
            if prev is not None and a + dl in poses and i + dl in poses:
                H = gt_camera_homography(poses[a + dl], poses[i + dl], Z["K480"], Z["R1"], z, oc["convention"],
                                         oc["trans_scale_to_mm"])
                if MOTION_PX[0] <= np.linalg.norm(apply_H_pts(H, centre) - centre) < MOTION_PX[1]:
                    size = G.shape[::-1]
                    m = (cv2.warpPerspective(prev[1], H, size, flags=cv2.INTER_NEAREST) & prev[1] & cur[1]) > 0
                    if m.mean() > 0.2:
                        e = np.abs(cv2.warpPerspective(prev[0], H, size) - cur[0])[m].mean()
                        out.append((a, float(1 - e / np.abs(prev[0] - cur[0])[m].mean())))
            prev = cur
        i += 1
    return seq, fps, out


def main(path: Path) -> None:
    blocks, unsynced = [], {}
    with ProcessPoolExecutor(6) as ex:
        for seq, fps, r in ex.map(run, SEQS):
            b = np.array([int(a / fps // BLOCK_S) for a, _ in r])
            v = np.array([x for _, x in r])
            for k in np.unique(b):
                f0, f1 = (int(round(j * BLOCK_S * fps)) for j in (k, k + 1))
                n, med = int((b == k).sum()), float(np.median(v[b == k]))
                fail = n >= MIN_STEPS and med < 0
                blocks.append({"seq": seq, "frames": [f0, f1], "n_steps": n, "median_error_reduction": med,
                               "share_improved": float((v[b == k] > 0).mean()), "judged": n >= MIN_STEPS, "fails": fail})
                if fail:
                    u = unsynced.setdefault(seq, [])
                    if u and u[-1][1] == f0:
                        u[-1][1] = f1
                    else:
                        u.append([f0, f1])
            print(seq, f"{len(r)} steps", unsynced.get(seq, "all judged blocks pass"), flush=True)
    path.write_text(json.dumps({"step_s": STEP_S, "block_s": BLOCK_S, "motion_px": MOTION_PX, "min_steps": MIN_STEPS,
                                "opencv": cv2.__version__, "unsynced": unsynced, "blocks": blocks}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results/stereomis/sync_check.json")
