"""S1 layered surgical scene simulator with exact per-pixel motion GT.

Layers (back-to-front): background tissue (a real endoscopic frame, see build_sim_textures.py),
articulated instruments. Camera ego-motion is exact per layer (in-plane
components are homography-exact; the near instrument layer receives 1.4x
translation parallax, default none). Scene motion (deformation, instrument
animation) is exact by construction.

GT per frame: still mask R(x) (pixels whose apparent motion is purely
camera-induced), ego homography, instrument mask, verb label.

Camera model (v2): the per-STEP displacement between consecutive frames is the
calibrated quantity (median = ``MEDIAN_STEP_PX`` at level 2, scaled by
``LEVEL_SCALE``); headings follow a random walk with occasional jerky
reframing, and rotation / zoom grow proportionally to the step. v1 drew the
drift phase afresh for every frame, which made the motion between consecutive
frames ~5x smaller than the calibration claimed.

Still set (v3.1, 2026-12-23): the deformation is now gated and sampled in tissue
coordinates, like the GT mask. Before, it was gated by the unwarped rigid mask in
frame coordinates, so after camera motion part of the "still" pixels deformed.

Usage (library): from surg_sim import SceneConfig, render_clip
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np

VERB_BANK = {  # A2 pattern -> verb id (align with real dict later)
    "static": 0, "sweep": 1, "grasp_cycle": 2, "pull": 3,
    "dissect_oscillate": 4, "insert": 5, "withdraw": 6,
}
LAYOUTS = ("central", "annular", "scattered", "band")
DEFORMS = ("none", "breathing", "pulsation", "bulge")

# ---- A1 camera calibration (module-level so experiments can override) -------
MEDIAN_STEP_PX = 4.5        # median per-step displacement at L2, px at 240x320
LEVEL_SCALE = {1: 0.3, 2: 1.0, 3: 2.0, 4: 3.5}   # x MEDIAN_STEP_PX
LOG_SIGMA = 0.45            # step magnitude ~ lognormal(median 1, sigma)
JERK_P = 0.15               # prob. of a jerky reframing step (x2..x3.5)
ROT_PER_PX = 0.02           # rotation (deg) per px of step
LOGZ_PER_PX = 0.0015        # log-zoom per px of step


def apply_calibration(path) -> dict:
    """Load Stage-A v2 statistics and recalibrate the camera levels."""
    global MEDIAN_STEP_PX, LEVEL_SCALE, ROT_PER_PX, LOGZ_PER_PX, LOG_SIGMA
    calib = json.load(open(path))
    MEDIAN_STEP_PX = calib["median_step_px_sim"]
    LEVEL_SCALE = {int(k): v for k, v in calib["level_scale"].items()}
    ROT_PER_PX = calib.get("rot_deg_per_px", ROT_PER_PX)
    LOGZ_PER_PX = calib.get("logz_per_px", LOGZ_PER_PX)
    LOG_SIGMA = calib.get("log_sigma", LOG_SIGMA)
    return calib


@dataclass
class SceneConfig:
    seed: int = 0
    n_frames: int = 8
    # A1 camera
    ego_level: int = 0              # 0=static, 1..4 increasing magnitude
    # A3 static ratio
    static_ratio: float = 1.0       # fraction of background truly rigid
    # A4 deformation
    deform: str = "none"
    deform_mag: float = 2.0         # px
    # A5 layout of the RIGID region
    layout: str = "scattered"
    # A2 instruments: list of pattern names
    instruments: list = field(default_factory=lambda: ["sweep"])
    img_size: tuple = (240, 320)    # (h, w)
    # A6 camera policy: how camera speed couples to instrument activity
    cam_policy: str = "independent"   # independent | follows | anti
    policy_beta: float = 0.8
    # camera translation multiplier of the instrument layer (1.0 = instruments
    # lie on the tissue plane, so H is their exact camera warp too)
    inst_parallax: float = 1.0
    # RMS amplitude (px) of a smooth residual motion of the rigid tissue: real
    # tissue is only approximately still (coherent within a tolerance), the
    # rigid set is exactly still when this is 0
    still_jitter: float = 0.0
    # real instrument crops (unused by the paper experiments)
    use_real_crops: bool = False
    crop_dir: str = ""


def _smooth_noise(h: int, w: int, rng, sigma: int = 24) -> np.ndarray:
    n = (max(2, h // sigma), max(2, w // sigma))
    small = rng.standard_normal(n).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def rigid_region_mask(cfg: SceneConfig, rng) -> np.ndarray:
    """Boolean mask of ABSOLUTELY rigid background pixels (the GT R set)."""
    h, w = cfg.img_size
    if cfg.static_ratio <= 0:
        return np.zeros((h, w), bool)
    if cfg.static_ratio >= 1:
        return np.ones((h, w), bool)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fieldn = _smooth_noise(h, w, rng)
    if cfg.layout == "central":
        d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        score = d + 0.3 * fieldn                     # rigid in the center
    elif cfg.layout == "annular":
        d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        score = -np.abs(d - 0.7) + 0.3 * fieldn      # rigid ring
    elif cfg.layout == "band":
        score = -np.abs(yy - h / 2) / h + 0.15 * fieldn
    else:  # scattered
        score = fieldn
    thr = np.quantile(score, 1.0 - cfg.static_ratio)
    return score >= thr


def draw_deform_fields(cfg: SceneConfig, rng, h: int, w: int) -> dict:
    """Spatial patterns of the deformation, fixed for the whole clip."""
    if cfg.deform == "breathing":
        return {"n1": _smooth_noise(h, w, rng, 48), "n2": _smooth_noise(h, w, rng, 48)}
    if cfg.deform == "pulsation":
        return {"base": _smooth_noise(h, w, rng, 24)}
    return {}      # bulge: analytic radial field, no pattern


def deformation_field(cfg: SceneConfig, fields: dict, t: float, h: int, w: int,
                      instruments_xy=None) -> np.ndarray:
    """Scene-motion displacement (px) for NON-rigid background at time t."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = np.zeros((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    m = cfg.deform_mag
    if cfg.deform == "breathing":
        s = np.sin(2 * np.pi * 0.25 * t)
        dx += m * s * 0.6 * fields["n1"]
        dy += m * s * fields["n2"]
    elif cfg.deform == "pulsation":
        ph = 2 * np.pi * 1.2 * t
        dx += m * 0.5 * np.sin(ph) * fields["base"]
        dy += m * 0.5 * np.cos(ph) * fields["base"]
    elif cfg.deform == "bulge" and instruments_xy is not None:
        cx, cy = instruments_xy
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) + 1e-3
        r = np.exp(-(d / (0.25 * h)) ** 2) * m * np.sin(2 * np.pi * 0.5 * t)
        dx += r * (xx - cx) / d
        dy += r * (yy - cy) / d
    return np.stack([dx, dy], axis=2)


def instrument_activity(ins: "Instrument", t: float, h: int, w: int) -> float:
    """Normalized instantaneous speed of the instrument anchor (0..1)."""
    dt = 0.25
    if t < dt:
        return 0.0
    p0 = ins.pose(t - dt, h, w)
    p1 = ins.pose(t, h, w)
    d = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
    return float(np.clip(d / (0.05 * w), 0.0, 1.0))


def similitude(tx: float, ty: float, rot_deg: float, logz: float, size) -> np.ndarray:
    """Rotation+zoom about the image centre plus translation, as a homography."""
    h, w = size
    K = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]], float)
    z, th = np.exp(logz), np.radians(rot_deg)
    c, s = np.cos(th), np.sin(th)
    G = np.eye(3)
    G[:2, :2] = z * np.array([[c, -s], [s, c]])
    G[:2, 2] = [tx, ty]
    return K @ G @ np.linalg.inv(K)


def camera_trajectory(cfg: SceneConfig, rng, size, activities: list[float]) -> np.ndarray:
    """Per-frame ego homographies H_i (reference -> frame i), i.e. H_0 is the
    reference frame. The relative camera motion between frames i-1 and i is
    H_i @ H_{i-1}^-1; its median magnitude is the calibrated per-step value.
    A6 policy scales the step by the instrument activity at that step.
    """
    base = (LEVEL_SCALE[cfg.ego_level] * MEDIAN_STEP_PX) if cfg.ego_level > 0 else 0.0
    heading = rng.uniform(0, 2 * np.pi)
    H = np.eye(3)
    Hs = []
    for act in activities:
        m = 0.0
        if base > 0:
            scale = 1.0
            if cfg.cam_policy == "follows":
                scale = 1.0 + cfg.policy_beta * act
            elif cfg.cam_policy == "anti":
                scale = max(1.0 - cfg.policy_beta * act * 0.8, 0.15)
            m = base * scale * float(np.exp(rng.normal(0.0, LOG_SIGMA)))
            heading += rng.normal(0.0, np.radians(45))
            if rng.random() < JERK_P:
                m *= rng.uniform(2.0, 3.5)
                heading = rng.uniform(0, 2 * np.pi)
        G = similitude(m * np.cos(heading), m * np.sin(heading),
                       np.sign(rng.random() - 0.5) * ROT_PER_PX * m,
                       np.sign(rng.random() - 0.5) * LOGZ_PER_PX * m, size)
        H = G @ H
        Hs.append(H)
    return np.stack(Hs)


def ego_homography(cfg: SceneConfig, rng, t: float, activity: float = 0.0) -> np.ndarray:
    """Single camera step at time ``t`` (kept for callers that do not need a
    trajectory; equivalent to one increment of :func:`camera_trajectory`)."""
    return camera_trajectory(cfg, rng, cfg.img_size, [activity])[0]


class Instrument:
    """Procedural articulated instrument: shaft + jaws."""

    crop_cache: list = []          # [(rgb, alpha)] loaded lazily

    def __init__(self, pattern: str, rng, h: int, w: int,
                 use_real_crops: bool = False, crop_dir: str = ""):
        self.pattern = pattern
        self.cx = w * (0.3 + 0.4 * rng.random())
        self.cy = h * (0.35 + 0.3 * rng.random())
        self.angle = rng.uniform(-0.6, 0.6)
        self.len = rng.uniform(0.35, 0.55) * w
        self.phase = rng.uniform(0, 2 * np.pi)
        self.use_real_crops = use_real_crops
        self.crop_dir = crop_dir
        self.crop_idx = int(rng.integers(0, max(len(self._crops()), 1)))

    def _crops(self):
        if self.use_real_crops and not Instrument.crop_cache and self.crop_dir:
            from pathlib import Path
            for p in sorted(Path(self.crop_dir).glob("crop_*.png")):
                if p.name.endswith("_a.png"):
                    continue
                a_path = p.with_name(p.stem + "_a.png")
                if not a_path.exists():
                    continue
                rgb = cv2.imread(str(p), cv2.IMREAD_COLOR)
                alpha = cv2.imread(str(a_path), cv2.IMREAD_GRAYSCALE)
                if rgb is not None and alpha is not None and rgb.shape[:2] == alpha.shape:
                    Instrument.crop_cache.append((rgb, alpha))
        return Instrument.crop_cache

    def pose(self, t: float, h: int, w: int):
        p, ph = self.pattern, self.phase
        cx, cy, a = self.cx, self.cy, self.angle
        jaw = 0.3
        if p == "sweep":
            cx += 0.12 * w * np.sin(2 * np.pi * 0.25 * t + ph)
        elif p == "grasp_cycle":
            jaw = 0.5 + 0.45 * np.sin(2 * np.pi * 0.5 * t + ph)
        elif p == "pull":
            cx += 0.08 * w * min(1.0, t / 2.0)
            jaw = 0.1
        elif p == "dissect_oscillate":
            cx += 0.05 * w * np.sin(2 * np.pi * 1.0 * t + ph)
            cy += 0.03 * h * np.cos(2 * np.pi * 1.0 * t)
            jaw = 0.2 + 0.2 * np.sin(2 * np.pi * 2.0 * t)
        elif p == "insert":
            self.len_scale = min(1.0, 0.3 + 0.1 * t)
            jaw = 0.4
        elif p == "withdraw":
            self.len_scale = max(0.2, 1.0 - 0.1 * t)
            jaw = 0.4
        return cx, cy, a, getattr(self, "len_scale", 1.0), jaw

    def draw(self, t: float, h: int, w: int):
        cx, cy, a, ls, jaw = self.pose(t, h, w)
        canvas = np.zeros((h, w), np.uint8)
        L = self.len * ls
        dx, dy = np.cos(a), np.sin(a)
        p_tip = (cx + dx * L / 2, cy + dy * L / 2)
        p_base = (cx - dx * L / 2, cy - dy * L / 2)
        cv2.line(canvas, tuple(map(int, p_base)), tuple(map(int, p_tip)),
                 255, thickness=max(4, int(0.035 * h)))
        # jaws at tip
        for s in (-1, 1):
            ja = a + s * jaw
            jx = p_tip[0] + np.cos(ja) * 0.12 * L
            jy = p_tip[1] + np.sin(ja) * 0.12 * L
            cv2.line(canvas, tuple(map(int, p_tip)), (int(jx), int(jy)),
                     255, thickness=max(3, int(0.02 * h)))
        return canvas > 0, (cx, cy)

    def paste(self, t: float, canvas_bgr: np.ndarray, frame_shape,
              pos=None, extra_rot: float = 0.0):
        """Paste a real crop at the pose; return (mask, (cx, cy)). Unused by
        the paper experiments (kept from the abandoned crop-harvesting route)."""
        crops = self._crops()
        h, w = frame_shape[:2]
        cx, cy, a, ls, jaw = self.pose(t, h, w)
        if pos is not None:
            cx, cy = pos
        a = a + extra_rot
        rgb, alpha = crops[self.crop_idx % len(crops)]
        ch, cw = rgb.shape[:2]
        target_w = int(max(48, self.len * ls))
        target_h = int(ch * target_w / max(cw, 1))
        if target_h >= h or target_w >= w:
            return None, (cx, cy)
        rgb_s = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        a_s = cv2.resize(alpha, (target_w, target_h), interpolation=cv2.INTER_AREA)
        M = cv2.getRotationMatrix2D((target_w / 2, target_h / 2), np.degrees(-a), 1.0)
        pad = int(0.4 * max(target_w, target_h))
        rgb_r = cv2.warpAffine(rgb_s, M, (target_w + 2 * pad, target_h + 2 * pad))
        a_r = cv2.warpAffine(a_s, M, (target_w + 2 * pad, target_h + 2 * pad))
        th, tw = a_r.shape
        y0 = int(cy - th / 2)
        x0 = int(cx - tw / 2)
        y1, x1 = y0 + th, x0 + tw
        sy0, sx0 = max(0, -y0), max(0, -x0)
        y0c, x0c = max(0, y0), max(0, x0)
        y1c, x1c = min(h, y1), min(w, x1)
        if y1c <= y0c or x1c <= x0c:
            return None, (cx, cy)
        roi = canvas_bgr[y0c:y1c, x0c:x1c]
        cr = rgb_r[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
        ar = (a_r[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)].astype(np.float32) / 255.0)
        ar = ar[..., None]
        canvas_bgr[y0c:y1c, x0c:x1c] = (cr * ar + roi * (1 - ar)).astype(np.uint8)
        mask = np.zeros((h, w), bool)
        mask[y0c:y1c, x0c:x1c] = (a_r[sy0:sy0 + (y1c - y0c),
                                       sx0:sx0 + (x1c - x0c)] > 128)
        return mask, (cx, cy)


def render_clip(cfg: SceneConfig, texture: np.ndarray):
    """Render a clip. Returns dict with frames and exact GT.

    texture: real frame (h, w) or (h, w, 3) uint8 — used as background tissue.
    """
    rng = np.random.default_rng(cfg.seed)
    h, w = cfg.img_size
    texture = cv2.resize(texture, (w, h), interpolation=cv2.INTER_AREA)
    rigid = rigid_region_mask(cfg, rng)             # GT static set (background)
    instruments = [Instrument(p, rng, h, w, cfg.use_real_crops, cfg.crop_dir)
                   for p in cfg.instruments]
    ts = [i / 4.0 for i in range(cfg.n_frames)]      # "seconds"
    acts = [instrument_activity(instruments[0], t, h, w) if instruments else 0.0
            for t in ts]
    ego_Hs = camera_trajectory(cfg, rng, (h, w), acts)
    fields = draw_deform_fields(cfg, rng, h, w)

    frames, static_masks, inst_masks, verbs = [], [], [], []
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ones = np.ones((h, w), np.float32)
    for i in range(cfg.n_frames):
        t = ts[i]
        H = ego_Hs[i]
        # scene motion: deformation on the NON-rigid part of background
        inst_xy = (instruments[0].cx, instruments[0].cy) if instruments else None
        # Reference (tissue) coordinates of every frame pixel. The deformation and
        # the rigid set are attached to the tissue, so both are read at H^-1 x;
        # gating the deformation by rigid(x) instead would let pixels labelled
        # still in the GT mask below deform.
        Hinv = np.linalg.inv(H).astype(np.float32)
        pix = np.stack([xx, yy, ones], -1).astype(np.float32) @ Hinv.T
        ref_x, ref_y = pix[..., 0] / pix[..., 2], pix[..., 1] / pix[..., 2]
        smask = cv2.remap(rigid.astype(np.float32), ref_x, ref_y,
                          cv2.INTER_NEAREST, borderValue=0.0)
        dfield = deformation_field(cfg, fields, t, h, w, inst_xy)
        dfield = cv2.remap(dfield, ref_x, ref_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT101)
        scene_disp = dfield * (1.0 - smask)[..., None]
        if cfg.still_jitter > 0:
            jit = cfg.still_jitter * np.stack([_smooth_noise(h, w, rng, 12),
                                               _smooth_noise(h, w, rng, 12)], -1)
            scene_disp = scene_disp + jit * smask[..., None]
        # apply camera + scene motion by inverse mapping (reference -> frame)
        map_x = (ref_x - scene_disp[..., 0]).astype(np.float32)
        map_y = (ref_y - scene_disp[..., 1]).astype(np.float32)
        frame = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT101)
        # instruments drawn on top (camera warp scaled by inst_parallax)
        imask = np.zeros((h, w), bool)
        for ins in instruments:
            if cfg.use_real_crops:
                Hp = H.copy()
                Hp[0, 2] *= cfg.inst_parallax
                Hp[1, 2] *= cfg.inst_parallax
                pc = Hp @ np.array([ins.cx, ins.cy, 1.0])
                pos = (float(pc[0] / pc[2]), float(pc[1] / pc[2]))
                rot = float(np.degrees(np.arctan2(H[1, 0] - H[0, 1],
                                                  H[0, 0] + H[1, 1])))
                m, _ = ins.paste(t, frame, (h, w), pos=pos, extra_rot=rot)
                if m is None:
                    continue
                imask |= m
                smask = np.where(m, 0.0, smask)
                continue
            m, _ = ins.draw(t, h, w)
            Hp = H.copy()
            Hp[0, 2] *= cfg.inst_parallax
            Hp[1, 2] *= cfg.inst_parallax
            minv = np.linalg.inv(Hp)
            pb = np.stack([xx, yy, ones], -1) @ minv.T
            back_x = (pb[..., 0] / pb[..., 2]).astype(np.float32)
            back_y = (pb[..., 1] / pb[..., 2]).astype(np.float32)
            m_at_ref = cv2.remap(m.astype(np.float32), back_x, back_y,
                                 cv2.INTER_NEAREST, borderValue=0.0) > 0.5
            frame[m_at_ref] = tuple(int(c * 0.55 + 130 * 0.45)
                                    for c in (110, 118, 128))
            imask |= m_at_ref
            smask = np.where(m_at_ref, 0.0, smask)
        frames.append(frame)
        static_masks.append(smask > 0.5)
        inst_masks.append(imask)
        verbs.append(VERB_BANK[cfg.instruments[0]] if cfg.instruments else 0)
    return {
        "frames": np.stack(frames),
        "static_masks": np.stack(static_masks),
        "instrument_masks": np.stack(inst_masks),
        "ego_H": ego_Hs,
        "verb": np.array(verbs),
        "config": cfg,
    }
