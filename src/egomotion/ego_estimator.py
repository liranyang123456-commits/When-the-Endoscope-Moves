"""Frame-to-frame camera ego-motion estimation for endoscopic video.

Approach (Tier-0, no learned components):
  1. track sparse corner features between consecutive frames (pyramidal LK)
  2. robust homography fit (RANSAC) on tissue (non-instrument) correspondences
     -- for the diagnostic stage we fit on ALL tracks first; an instrument-mask
        gate slots in at the `mask` argument.
  3. decompose H into interpretable ego-motion magnitudes:
        - mean translation (px)          : how much the view slid
        - log-scale (zoom)               : log sqrt(area ratio)
        - rotation angle (deg)
  4. quality flags: inlier ratio + track count, so downstream binning can
     discard unreliable estimates (low texture, blur, smoke).

The residual (total flow minus H-warped flow) on instrument pixels is the
"camera-compensated instrument motion" used by the diagnostic analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EgoMotionEstimate:
    ok: bool
    translation_px: float      # mean |flow| of inliers after removing zoom/rot
    zoom_log: float            # log sqrt(det A), A = linear part of H
    rotation_deg: float        # rotation angle of linear part
    inlier_ratio: float
    n_tracks: int
    H: np.ndarray | None = None  # fitted homography (prev->cur), if any


def _track_points(prev_gray: np.ndarray, gray: np.ndarray,
                  max_corners: int = 800, quality: float = 0.01, min_dist: int = 12,
                  valid: np.ndarray | None = None):
    if prev_gray.shape != gray.shape:  # mixed-resolution frames in some videos
        gray = cv2.resize(gray, (prev_gray.shape[1], prev_gray.shape[0]),
                          interpolation=cv2.INTER_AREA)
    pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners,
                                   qualityLevel=quality, minDistance=min_dist,
                                   blockSize=7, mask=valid)
    if pts0 is None or len(pts0) < 8:
        return None, None
    pts1, st, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts0, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    good = st.ravel() == 1
    if good.sum() < 8:  # LK may drop most tracks on blank/blurred frames
        return None, None
    return pts0[good].reshape(-1, 2), pts1[good].reshape(-1, 2)


def estimate_ego_motion(prev_gray: np.ndarray, gray: np.ndarray,
                        mask: np.ndarray | None = None,
                        ransac_thresh: float = 3.0,
                        min_inliers: int = 20,
                        valid: np.ndarray | None = None) -> EgoMotionEstimate:
    """Estimate ego-motion between two grayscale frames.

    mask (uint8, same shape): 255 = ignore region (e.g. instrument pixels).
    valid (uint8, same shape): 255 = region allowed to provide features (e.g.
    the endoscope view without its static rim; see :func:`aperture_mask`).
    """
    pts0, pts1 = _track_points(prev_gray, gray, valid=valid)
    if pts0 is None:
        return EgoMotionEstimate(False, np.nan, np.nan, np.nan, 0.0, 0, None)

    if mask is not None:
        keep = mask[pts0[:, 1].astype(int), pts0[:, 0].astype(int)] == 0
        pts0, pts1 = pts0[keep], pts1[keep]
        if len(pts0) < min_inliers:
            return EgoMotionEstimate(False, np.nan, np.nan, np.nan, 0.0, len(pts0), None)

    return _fit_tracks(pts0, pts1, ransac_thresh, min_inliers)


def ego_motion_draws(prev_gray: np.ndarray, gray: np.ndarray, n_draws: int, seed: int,
                     valid: np.ndarray | None = None, ransac_thresh: float = 3.0,
                     min_inliers: int = 20) -> list[EgoMotionEstimate]:
    """``n_draws`` independent RANSAC draws of :func:`estimate_ego_motion` on the same tracks.

    OpenCV seeds its RANSAC with a constant, so one call is one fixed draw, and that
    draw changes with the OpenCV version and with sub-pixel changes of the tracks.
    Shuffling the correspondences gives independent draws of the same estimator.
    """
    pts0, pts1 = _track_points(prev_gray, gray, valid=valid)
    if pts0 is None:
        return [EgoMotionEstimate(False, np.nan, np.nan, np.nan, 0.0, 0, None)] * n_draws
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        o = rng.permutation(len(pts0))
        out.append(_fit_tracks(pts0[o], pts1[o], ransac_thresh, min_inliers))
    return out


def _fit_tracks(pts0: np.ndarray, pts1: np.ndarray, ransac_thresh: float,
                min_inliers: int) -> EgoMotionEstimate:
    H, inl = cv2.findHomography(pts0, pts1, cv2.RANSAC, ransac_thresh)
    n = len(pts0)
    if H is None or inl is None:
        return EgoMotionEstimate(False, np.nan, np.nan, np.nan, 0.0, n, None)
    inlier_ratio = float(inl.ravel().mean())
    if inl.sum() < min_inliers:
        return EgoMotionEstimate(False, np.nan, np.nan, np.nan, inlier_ratio, n, None)

    # decompose the linear part A = [[a,b],[c,d]]
    a, b, c, d = H[0, 0], H[0, 1], H[1, 0], H[1, 1]
    det = a * d - b * c
    zoom_log = 0.5 * float(np.log(max(abs(det), 1e-9)))
    rotation_deg = float(np.degrees(np.arctan2(c - b, a + d)))

    # translation magnitude: mean inlier displacement after zoom/rot removal
    p0 = pts0[inl.ravel() == 1]
    p1 = pts1[inl.ravel() == 1]
    p0_h = np.hstack([p0, np.ones((len(p0), 1))])
    warped = (H @ p0_h.T).T
    warped = warped[:, :2] / warped[:, 2:3]
    disp = np.linalg.norm(p1 - warped, axis=1)
    translation_px = float(np.median(disp)) + float(np.linalg.norm(H[:, 2][:2]) * 0.5)

    ok = inlier_ratio > 0.3
    return EgoMotionEstimate(ok, translation_px, zoom_log, rotation_deg,
                             inlier_ratio, n, H)


def residual_motion_on_region(prev_gray: np.ndarray, gray: np.ndarray,
                              region_mask: np.ndarray,
                              H: np.ndarray | None) -> float:
    """Median residual flow magnitude inside `region_mask` after H compensation.

    This is the 'camera-compensated instrument motion' proxy for diagnostics:
    track dense-enough points inside the region, warp by H, measure leftover.
    """
    pts0, pts1 = _track_points(prev_gray, gray, max_corners=4000,
                               quality=0.005, min_dist=6)
    if pts0 is None or len(pts0) < 5:
        return np.nan
    inside = region_mask[pts0[:, 1].astype(int), pts0[:, 0].astype(int)] > 0
    pts0, pts1 = pts0[inside], pts1[inside]
    if len(pts0) < 5:
        return np.nan
    if H is not None:
        p0_h = np.hstack([pts0, np.ones((len(pts0), 1))])
        warped = (H @ p0_h.T).T
        warped = warped[:, :2] / warped[:, 2:3]
    else:
        warped = pts0
    return float(np.median(np.linalg.norm(pts1 - warped, axis=1)))


# ---------------------------------------------------------------------------
# v2 additions: displacement-based magnitudes and a dense dominant-motion fit.
# `translation_px` above mixes the translation measured at the image ORIGIN
# (which leaks rotation) with the inlier residual; the functions below report
# plain image displacement instead, and the dense fit returns a value for
# every pair (the sparse gate rejects ~60% of 1-fps pairs).
# ---------------------------------------------------------------------------

def image_corners(shape) -> np.ndarray:
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]


def corner_displacement(H: np.ndarray, shape) -> float:
    """Mean displacement (px) of the four image corners under H (prev -> cur)."""
    cs = image_corners(shape)
    return float(np.linalg.norm(apply_h(H, cs) - cs, axis=1).mean())


def mean_displacement(H: np.ndarray, shape, grid: int = 9) -> float:
    """Mean displacement (px) over a grid x grid lattice under H (prev -> cur)."""
    h, w = shape[:2]
    yy, xx = np.meshgrid(np.linspace(0, h - 1, grid), np.linspace(0, w - 1, grid),
                         indexing="ij")
    p = np.stack([xx.ravel(), yy.ravel()], 1)
    return float(np.linalg.norm(apply_h(H, p) - p, axis=1).mean())


def linear_part_magnitudes(H: np.ndarray) -> tuple[float, float]:
    """(log-scale, rotation deg) of the linear part of H."""
    a, b, c, d = H[0, 0], H[0, 1], H[1, 0], H[1, 1]
    det = a * d - b * c
    return (0.5 * float(np.log(max(abs(det), 1e-9))),
            float(np.degrees(np.arctan2(c - b, a + d))))


def resize_to_height(img: np.ndarray, th: int = 480) -> np.ndarray:
    h, w = img.shape[:2]
    if h == th:
        return img
    interp = cv2.INTER_AREA if h > th else cv2.INTER_LINEAR
    return cv2.resize(img, (int(round(w * th / h)), th), interpolation=interp)


def aperture_mask(gray: np.ndarray) -> np.ndarray:
    """uint8 mask (255 = usable) of the endoscope view.

    The circular field of view is fixed in the image: its black surround has
    zero flow and its rim provides perfectly static corners, both of which
    would masquerade as still tissue. Erode so the rim is excluded too.
    """
    m = (cv2.blur(gray, (15, 15)) > 18).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    return cv2.erode(m, k)


def dense_fit(prev_gray: np.ndarray, gray: np.ndarray, work_h: int = 240,
              step: int = 8, ransac_thresh: float = 1.0,
              loose_thresh: float = 3.0) -> dict:
    """Dominant-motion (camera) fit from dense Farneback flow.

    Frames are resized to `work_h`; a homography is fitted with RANSAC to the
    flow vectors on a regular lattice restricted to the endoscope view, so
    every pair yields a fit and an inlier share. Two fits are returned: a
    tight one (``ransac_thresh``, the *coherent* set) and a loose one
    (``loose_thresh``, the *dominant* set). H is in the input resolution
    (prev -> cur). Also returns total-flow quantiles and the median residual
    flow after removing the tight camera warp, all in input-resolution px.
    Keys without a prefix belong to the tight fit, keys starting with ``L_``
    to the loose fit.
    """
    h, w = prev_gray.shape[:2]
    s = work_h / h
    rw = int(round(w * s))
    a = cv2.resize(prev_gray, (rw, work_h), interpolation=cv2.INTER_AREA)
    b = cv2.resize(gray, (rw, work_h), interpolation=cv2.INTER_AREA)
    va = cv2.resize(aperture_mask(prev_gray), (rw, work_h), interpolation=cv2.INTER_NEAREST)
    vb = cv2.resize(aperture_mask(gray), (rw, work_h), interpolation=cv2.INTER_NEAREST)
    valid = ((va > 0) & (vb > 0)).astype(np.uint8)
    out = {"valid_frac": float(valid.mean())}
    fit_keys = ("inlier_ratio", "disp", "mean_disp", "res_med", "zoom", "rot",
                "share_1", "share_2", "share_3", "L_inlier_ratio", "L_disp", "L_zoom",
                "L_rot", "L_mean_disp")
    flow_keys = ("flow_med", "flow_p25", "flow_p90", "static_share")

    def fail(reason: str) -> dict:
        d = dict(out)
        d.update(H=None, L_H=None, ok=False, L_ok=False, n_pts=int(out.get("n_pts", 0)),
                 fail=reason)
        d.update({k: np.nan for k in fit_keys + (flow_keys if reason == "empty_view" else ())})
        return d

    if valid.sum() < 200:                 # blank / out-of-view frame
        return fail("empty_view")
    fv = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    mag = np.hypot(fv[..., 0], fv[..., 1]) / s
    vm = valid.astype(bool)
    out["flow_med"] = float(np.median(mag[vm]))
    out["flow_p25"] = float(np.percentile(mag[vm], 25))
    out["flow_p90"] = float(np.percentile(mag[vm], 90))
    out["static_share"] = float((mag[vm] < 2.0).mean())     # < 2 px at input res
    yy, xx = np.mgrid[step // 2:work_h:step, step // 2:rw:step]
    ok = valid[yy.ravel(), xx.ravel()] > 0
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    out["n_pts"] = int(len(p0))
    gy, gx = np.mgrid[0:work_h, 0:rw]
    S = np.diag([1.0 / s, 1.0 / s, 1.0])

    def _fit(th):
        Hs, inl = cv2.findHomography(p0, p1, cv2.RANSAC, th, maxIters=3000,
                                     confidence=0.995)
        if Hs is None or inl is None or not np.isfinite(Hs).all():
            return None, np.zeros(len(p0), bool)
        return Hs, inl.ravel().astype(bool)

    Hs, inl = _fit(ransac_thresh)
    if Hs is None or len(p0) < 20:
        return fail("no_fit")
    ph = np.stack([gx, gy, np.ones_like(gx)], -1).astype(np.float64) @ Hs.T
    wx, wy = ph[..., 0] / ph[..., 2], ph[..., 1] / ph[..., 2]
    # coherence: share of lattice points within t half-res px of the tight fit
    pr = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1) + (np.stack(
        [wx, wy], -1) - np.stack([gx, gy], -1))[yy.ravel()[ok], xx.ravel()[ok]]
    d = np.linalg.norm(pr - p1, axis=1) * s
    for t, key in ((ransac_thresh, "share_1"), (2.0, "share_2"), (3.0, "share_3")):
        out[key] = float((d <= t * s).mean())
    res = np.hypot(fv[..., 0] - (wx - gx), fv[..., 1] - (wy - gy)) / s
    out["res_med"] = float(np.median(res[vm]))
    H = S @ Hs @ np.linalg.inv(S)
    z, r = linear_part_magnitudes(H)
    out.update(H=H, ok=bool(inl.mean() >= 0.5), inlier_ratio=float(inl.mean()),
               disp=corner_displacement(H, (h, w)), mean_disp=mean_displacement(H, (h, w)),
               zoom=z, rot=r)
    HL, inlL = _fit(loose_thresh)
    if HL is not None and np.isfinite(HL).all():
        HL_full = S @ HL @ np.linalg.inv(S)
        zl, rl = linear_part_magnitudes(HL_full)
        out.update(L_H=HL_full, L_ok=bool(inlL.mean() >= 0.5), L_inlier_ratio=float(inlL.mean()),
                   L_disp=corner_displacement(HL_full, (h, w)),
                   L_mean_disp=mean_displacement(HL_full, (h, w)), L_zoom=zl, L_rot=rl)
    else:
        out.update(L_H=None, L_ok=False, L_inlier_ratio=0.0, L_disp=np.nan,
                   L_mean_disp=np.nan, L_zoom=np.nan, L_rot=np.nan)
    return out


def dense_homography_draws(prev_gray: np.ndarray, gray: np.ndarray, n_draws: int, seed: int,
                           work_h: int = 240, step: int = 8,
                           ransac_thresh: float = 1.0) -> list[np.ndarray | None]:
    """``n_draws`` independent RANSAC draws of the tight :func:`dense_fit` homography
    (same flow, lattice and thresholds; see :func:`ego_motion_draws`)."""
    h, w = prev_gray.shape[:2]
    s = work_h / h
    rw = int(round(w * s))
    a = cv2.resize(prev_gray, (rw, work_h), interpolation=cv2.INTER_AREA)
    b = cv2.resize(gray, (rw, work_h), interpolation=cv2.INTER_AREA)
    va = cv2.resize(aperture_mask(prev_gray), (rw, work_h), interpolation=cv2.INTER_NEAREST)
    vb = cv2.resize(aperture_mask(gray), (rw, work_h), interpolation=cv2.INTER_NEAREST)
    valid = (va > 0) & (vb > 0)
    if valid.sum() < 200:
        return [None] * n_draws
    fv = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    yy, xx = np.mgrid[step // 2:work_h:step, step // 2:rw:step]
    ok = valid[yy.ravel(), xx.ravel()]
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + fv[yy.ravel()[ok], xx.ravel()[ok]].astype(np.float64)
    if len(p0) < 20:
        return [None] * n_draws
    S = np.diag([1.0 / s, 1.0 / s, 1.0])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        o = rng.permutation(len(p0))
        H, _ = cv2.findHomography(p0[o], p1[o], cv2.RANSAC, ransac_thresh, maxIters=3000,
                                  confidence=0.995)
        out.append(S @ H @ np.linalg.inv(S) if H is not None and np.isfinite(H).all() else None)
    return out
