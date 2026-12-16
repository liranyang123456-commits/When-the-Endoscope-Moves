"""Tier-1 camera-motion injection with ground truth by construction.

Given frames, apply a known smooth camera trajectory (homography per frame):
the injected transform IS the ego-motion ground truth. Used for
  (a) equivariance/invariance training signal,
  (b) robustness curves (AP vs injected motion magnitude),
  (c) validating the ego-motion estimator itself.

Depth-aware translation (parallax) is a planned upgrade; the homography
version already covers rotation / zoom / small-translation regimes and is
the standard practice (cf. Huber et al., MICCAI 2023, synthetic camera
motion supervision).
"""

from __future__ import annotations

import cv2
import numpy as np


def _motion_to_homography(tx: float, ty: float, log_zoom: float,
                          rot_deg: float, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    cx, cy = w / 2.0, h / 2.0
    z = np.exp(log_zoom)
    th = np.radians(rot_deg)
    c, s = np.cos(th), np.sin(th)
    # camera appears to move opposite to the scene warp
    K = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=float)
    A = z * np.array([[c, -s], [s, c]])
    Hl = np.eye(3)
    Hl[:2, :2] = A
    Hl[:2, 2] = [tx, ty]
    return K @ Hl @ np.linalg.inv(K)


def inject_sequence(frames: list[np.ndarray],
                    max_tx: float, max_ty: float, max_log_zoom: float,
                    max_rot_deg: float, seed: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Apply a smooth random camera trajectory to a frame sequence.

    Returns (warped_frames, gt_homographies) where gt[i] maps original
    frame i coordinates to warped frame i coordinates.
    """
    rng = np.random.default_rng(seed)
    n = len(frames)
    # smooth trajectories via cumulative low-frequency noise
    def smooth_path(scale: float) -> np.ndarray:
        steps = rng.normal(0, scale, n)
        path = np.cumsum(steps)
        path -= np.linspace(path[0], path[-1], n)  # roughly return to start
        return path

    txs, tys = smooth_path(max_tx / np.sqrt(n)), smooth_path(max_ty / np.sqrt(n))
    zooms = smooth_path(max_log_zoom / np.sqrt(n))
    rots = smooth_path(max_rot_deg / np.sqrt(n))

    out, gts = [], []
    for i, f in enumerate(frames):
        H = _motion_to_homography(txs[i], tys[i], zooms[i], rots[i], f.shape[:2])
        h, w = f.shape[:2]
        warped = cv2.warpPerspective(f, H, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT101)
        out.append(warped)
        gts.append(H)
    return out, gts


def homography_magnitude(H: np.ndarray, shape: tuple[int, int]) -> dict:
    """Interpretable magnitudes of a homography (same metrics as EgoMotionEstimate)."""
    a, b, c, d = H[0, 0], H[0, 1], H[1, 0], H[1, 1]
    det = a * d - b * c
    h, w = shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
    ch = np.hstack([corners, np.ones((4, 1))])
    warped = (H @ ch.T).T
    warped = warped[:, :2] / warped[:, 2:3]
    return {
        "translation_px": float(np.median(np.linalg.norm(warped - corners, axis=1))),
        "zoom_log": 0.5 * float(np.log(max(abs(det), 1e-9))),
        "rotation_deg": float(np.degrees(np.arctan2(c - b, a + d))),
    }
