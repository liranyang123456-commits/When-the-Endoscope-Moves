"""Export StereoMIS left-view frame pairs (480-px height, grey) for the RAFT check.

For random starts and several frame gaps, writes a, b (N, 480, 600) uint8 and
meta_* arrays: seq, start frame, gap, and the median kinematic camera
displacement over the tissue (pose-predicted flow from stereo depth), so that
pose drift and the spacing dependence can be re-measured with a different
optical-flow method on exactly these pairs.

Usage: python -I stereomis_export_pairs.py <out_npz> [n_starts_per_seq=80] [gaps=3,10,30,60]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stereomis_gt as g  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data/raw/stereomis_x/StereoMIS_0_0_1"
RES = ROOT / "results/stereomis"


def main():
    out = Path(sys.argv[1])
    n_starts = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    gaps = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "3,10,30,60").split(","))
    G = max(gaps)
    A, B, M = [], [], {"seq": [], "a": [], "gap": [], "kin_cam_med": [], "spike": []}
    for cal in sorted(RES.glob("calib_*.json")):
        s = cal.stem[len("calib_"):]
        d = SEQ / s
        if not (d / "groundtruth.txt").exists() or not any(d.glob("*.mp4")):
            continue
        oc = json.loads(cal.read_text())["official_convention"]
        rc = g.Rectifier(g.read_calib(d / "StereoCalibration.ini"), oc["left_half"] == "bottom")
        poses = g.read_poses(d / "groundtruth.txt")
        keys = sorted(poses)
        steps = {}
        for a, b in zip(keys[:-1], keys[1:]):
            T = g.relative(poses[a], poses[b], oc["convention"], oc["trans_scale_to_mm"])
            steps[b] = (np.linalg.norm(T[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
        rng = np.random.default_rng(abs(hash(s)) % (2 ** 32))
        cand = [a for a in keys if a + G in poses]
        starts = sorted(rng.choice(cand, min(n_starts, len(cand)), replace=False).tolist())
        need = set(starts) | {a + gg for a in starts for gg in gaps}
        cap = cv2.VideoCapture(str(g.video_of(d)))
        frames = {}
        for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
            if not cap.grab():
                break
            if i not in need:
                continue
            ok, f = cap.retrieve()
            L, R = rc.split(f)
            frames[i] = (cv2.cvtColor(rc.rect(L, 0), cv2.COLOR_BGR2GRAY), R if i in starts else None)
            for a in [a for a in starts if a + G == i]:
                ga, Ra = frames[a]
                gr = cv2.cvtColor(rc.rect(Ra, 1), cv2.COLOR_BGR2GRAY)
                depth = rc.K480[0, 0] * rc.baseline / g.disparity(ga, gr)
                view = cv2.resize(g.aperture_mask(ga), (g.W240, g.H240), interpolation=cv2.INTER_NEAREST) > 0
                tis = g.tool_mask(d, a, rc)
                tis = np.ones_like(view) if tis is None else tis
                sel = view & tis & np.isfinite(depth[0::2, 0::2])
                for gg in gaps:
                    Fc = g.camera_flow(depth, g.relative(poses[a], poses[a + gg], oc["convention"], oc["trans_scale_to_mm"]),
                                       rc.K480, rc.R1)
                    ok2 = sel & np.isfinite(Fc).all(-1)
                    A.append(ga); B.append(frames[a + gg][0])
                    M["seq"].append(s); M["a"].append(a); M["gap"].append(gg)
                    M["kin_cam_med"].append(float(np.median(np.linalg.norm(Fc, axis=-1)[ok2])) if ok2.sum() > 500 else np.nan)
                    M["spike"].append(int(any(steps.get(j, (0, 0))[0] > 2.0 or steps.get(j, (0, 0))[1] > 1.0
                                              for j in range(a + 1, a + gg + 1))))
            for k in [k for k in frames if k < i - G]:
                del frames[k]
        cap.release()
        print(f"{s}: {len(starts)} starts", flush=True)
    np.savez_compressed(out, a=np.stack(A), b=np.stack(B), **{f"meta_{k}": np.array(v) for k, v in M.items()})
    print(f"wrote {out}: {len(A)} pairs", flush=True)


if __name__ == "__main__":
    main()
