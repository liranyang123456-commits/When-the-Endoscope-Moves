"""Does dense flow follow the camera on the simulator grids? Farneback vs RAFT against the exact camera warp.

On still pixels (exact ground truth) the true flow is H(x) - x. For a sample of grid pairs we report the median
end-point error of each flow there and the ratio of the median flow magnitude to the median true magnitude.
Farneback uses the parameters of p2v2.py / p1v2_stillmap.py; RAFT is the Stage A model (gray input, 12 updates).

usage: sim_flow_check.py <grid.npz> [n=300] [more grid.npz ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/data/egomotion/code/src")
from stageA_raft import raft_batch  # noqa: E402
from egomotion.stillnet import CORNERS, off_to_pts  # noqa: E402

FB = (0.5, 3, 15, 3, 5, 1.2, 0)
CS = CORNERS.astype(np.float32)


def check(path, n):
    g = np.load(path)
    A, B, OFF, TRK = g["A"], g["B"], g["OFF"], g["TRACK"].astype(bool)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(OFF), min(n, len(OFF)), replace=False))
    h, w = A.shape[1:3]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rows = []
    for s in range(0, len(idx), 32):
        ii = idx[s:s + 32]
        g1 = [cv2.cvtColor(A[i], cv2.COLOR_RGB2GRAY) for i in ii]
        g2 = [cv2.cvtColor(B[i], cv2.COLOR_RGB2GRAY) for i in ii]
        fr = raft_batch(g1, g2)
        for k, i in enumerate(ii):
            m = TRK[i]
            if m.sum() < 200:
                continue
            H = cv2.getPerspectiveTransform(CS, off_to_pts(OFF[i]).astype(np.float32)).astype(np.float64)
            pz = H[2, 0] * xx + H[2, 1] * yy + H[2, 2]
            tx = (H[0, 0] * xx + H[0, 1] * yy + H[0, 2]) / pz - xx
            ty = (H[1, 0] * xx + H[1, 1] * yy + H[1, 2]) / pz - yy
            tmag = np.hypot(tx, ty)[m]
            ff = cv2.calcOpticalFlowFarneback(g1[k], g2[k], None, *FB)
            r = {"true": np.median(tmag)}
            for name, f in (("fb", ff), ("raft", fr[k])):
                r[name + "_epe"] = np.median(np.hypot(f[..., 0] - tx, f[..., 1] - ty)[m])
                r[name + "_ratio"] = np.median(np.hypot(f[..., 0], f[..., 1])[m]) / max(r["true"], 1e-6)
            rows.append(r)
    t = np.array([[r[k] for k in ("true", "fb_epe", "fb_ratio", "raft_epe", "raft_ratio")] for r in rows])
    print(f"{path}: n={len(t)} true median {np.median(t[:, 0]):.1f} px | Farneback EPE {np.median(t[:, 1]):.1f} px, "
          f"magnitude ratio {np.median(t[:, 2]):.2f} | RAFT EPE {np.median(t[:, 3]):.2f} px, ratio {np.median(t[:, 4]):.2f}")
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 1e9)):
        sel = (t[:, 0] >= lo) & (t[:, 0] < hi)
        if sel.sum():
            print(f"   true {lo:g}-{hi:g} px (n={sel.sum()}): Farneback EPE {np.median(t[sel, 1]):.1f} ratio "
                  f"{np.median(t[sel, 2]):.2f} | RAFT EPE {np.median(t[sel, 3]):.2f} ratio {np.median(t[sel, 4]):.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    n = 300
    paths = []
    for a in args:
        if a.isdigit():
            n = int(a)
        else:
            paths.append(a)
    for p in paths:
        check(p, n)
