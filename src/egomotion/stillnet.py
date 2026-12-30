"""Learned stillness / ego-motion network and simulated-pair sampling (P1 v2).

The network takes a RGB frame pair (6 x H x W) and predicts
  - a per-pixel stillness map in PREVIOUS-frame coordinates: a pixel is
    labelled still iff it lies on rigid tissue and its camera-mapped position
    in the current frame is not covered by an instrument (i.e. it is a valid
    camera-only correspondence);
  - the relative camera warp prev -> cur as the normalised offsets of the four
    image corners (well-conditioned: the identity warp is the all-zero target).

v1 regressed absolute corner coordinates (0..W, 0..H), which made the ego head
start ~100 px from its target and never converge.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from egomotion.ego_estimator import _track_points, apply_h
from egomotion import surg_sim as SS
from egomotion.surg_sim import DEFORMS, LAYOUTS, SceneConfig, render_clip

HIMG, WIMG = 240, 320
PATTERNS = ["sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw"]
CORNERS = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float32)
TEXTURES: list[np.ndarray] = []      # real CholecT50 frames (BGR, 240x320 uint8)


TRAIN_SUBJECTS, EVAL_SUBJECTS = ("P2",), ("P1", "P3")      # flat StereoMIS pools, split by subject


def worker_state() -> dict:
    """Everything a rendering worker needs. Linux workers inherit it by fork;
    spawned workers (Windows) have to receive it through ``set_worker_state``."""
    return {"textures": TEXTURES, "calib": {k: getattr(SS, k) for k in (
        "MEDIAN_STEP_PX", "LEVEL_SCALE", "ROT_PER_PX", "LOGZ_PER_PX", "LOG_SIGMA")}}


def set_worker_state(state: dict) -> None:
    global TEXTURES
    TEXTURES = state["textures"]
    for k, v in state["calib"].items():
        setattr(SS, k, v)
    cv2.setNumThreads(1)


def frame_files(root) -> list[Path]:
    files: list[Path] = []
    for vd in sorted(Path(root, "data").glob("VID*")):
        files += sorted(vd.glob("*.png"))
    return files


def load_textures(root, n: int = 384, part: str = "train") -> int:
    """Fill the module-level TEXTURES pool. ``part`` selects a disjoint part of
    the real frames so that evaluation textures are never trained on: halves of
    the CholecT50 frame list, or disjoint subjects of a flat StereoMIS folder
    written by scripts/build_sim_textures.py (``<sequence>_<frame>.png``)."""
    global TEXTURES
    if (Path(root) / "index.json").exists():
        keep = TRAIN_SUBJECTS if part == "train" else EVAL_SUBJECTS
        pool = [f for f in sorted(Path(root).glob("*.png")) if f.name.split("_")[0] in keep]
    else:
        files = frame_files(root)
        half = len(files) // 2
        pool = files[:half] if part == "train" else files[half:]
    if not pool:
        raise FileNotFoundError(f"no {part} textures under {root}")
    TEXTURES = []
    for i in np.linspace(0, len(pool) - 1, min(n, len(pool))).astype(int):
        t = cv2.imread(str(pool[i]), cv2.IMREAD_COLOR)
        if t is not None:
            TEXTURES.append(cv2.resize(t, (WIMG, HIMG), interpolation=cv2.INTER_AREA))
    return len(TEXTURES)


def level_step_px(level: int) -> float:
    return SS.LEVEL_SCALE[level] * SS.MEDIAN_STEP_PX if level > 0 else 0.0


def random_config(rng) -> SceneConfig:
    lvl = int(rng.integers(1, 5))
    return SceneConfig(
        seed=int(rng.integers(0, 2**31)), n_frames=2, ego_level=lvl,
        static_ratio=float(rng.uniform(0.0, 1.0)),
        deform=DEFORMS[int(rng.integers(1, len(DEFORMS)))],
        deform_mag=float(rng.uniform(0.2, 1.5)) * level_step_px(lvl),
        layout=LAYOUTS[int(rng.integers(0, len(LAYOUTS)))],
        instruments=[PATTERNS[int(rng.integers(0, len(PATTERNS)))]],
        img_size=(HIMG, WIMG))


def render_pair(cfg: SceneConfig, texture: np.ndarray):
    """Render a 2-frame clip -> (x, still, track, off, disp).

    x     (6,H,W) float32 RGB pair
    still (H,W) float32 stillness target in previous-frame coordinates
    track (H,W) bool oracle mask of valid camera-only correspondences
    off   (8,) float32 normalised corner offsets of the relative warp
    disp  true mean corner displacement (px)
    """
    clip = render_clip(cfg, texture)
    a = cv2.cvtColor(clip["frames"][0], cv2.COLOR_BGR2RGB)
    b = cv2.cvtColor(clip["frames"][1], cv2.COLOR_BGR2RGB)
    G = clip["ego_H"][1] @ np.linalg.inv(clip["ego_H"][0])       # prev -> cur
    gt = apply_h(G, CORNERS).astype(np.float32)
    off = ((gt - CORNERS) / np.array([WIMG, HIMG], np.float32)).ravel()
    yy, xx = np.mgrid[0:HIMG, 0:WIMG].astype(np.float32)
    ph = np.stack([xx, yy, np.ones_like(xx)], -1) @ G.astype(np.float32).T
    s1_at = cv2.remap(clip["static_masks"][1].astype(np.float32),
                      ph[..., 0] / ph[..., 2], ph[..., 1] / ph[..., 2],
                      cv2.INTER_NEAREST, borderValue=0) > 0.5
    track = clip["static_masks"][0] & s1_at
    x = np.concatenate([a, b], 2).astype(np.float32) / 255.0
    disp = float(np.linalg.norm(gt - CORNERS, axis=1).mean())
    return x.transpose(2, 0, 1), track.astype(np.float32), track, off, disp


class SimPairDataset(torch.utils.data.Dataset):
    """On-the-fly simulated pairs, deterministic in (seed, epoch, index)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, seed, 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        x, still, _track, off, disp = render_pair(
            random_config(rng), TEXTURES[int(rng.integers(0, len(TEXTURES)))])
        return (torch.from_numpy(x), torch.from_numpy(still), torch.from_numpy(off),
                torch.tensor(disp, dtype=torch.float32))


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
                                 nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
                                 nn.GroupNorm(8, cout), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class StillNet(nn.Module):
    """UNet-ish: shared encoder, stillness decoder + ego head.

    mode:
      full    stillness head + ego head on globally pooled encoder features
      guided  stillness head + ego head on STILLNESS-WEIGHTED pooled features
              (the camera warp is read off the pixels the net believes still)
      ego     ego head only            (ablation: no stillness supervision)
      still   stillness head only      (used to gate the geometric estimator)
    All modes share one parameter set so checkpoints are interchangeable.
    """

    def __init__(self, cin: int = 6, mode: str = "full"):
        super().__init__()
        self.mode = mode
        self.e1 = Block(cin, 32); self.e2 = Block(32, 64); self.e3 = Block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.d2 = Block(128 + 64, 64); self.d1 = Block(64 + 32, 32)
        self.mask_head = nn.Conv2d(32, 1, 1)
        self.ego_head = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8))

    def encoder(self, x):
        s1 = self.e1(x); s2 = self.e2(self.pool(s1)); s3 = self.e3(self.pool(s2))
        return s1, s2, s3

    def forward(self, x):
        s1, s2, s3 = self.encoder(x)
        u2 = self.d2(torch.cat([F.interpolate(s3, scale_factor=2, mode="bilinear",
                                              align_corners=False), s2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear",
                                              align_corners=False), s1], 1))
        m = torch.sigmoid(self.mask_head(u1))[:, 0]                 # (B,H,W)
        if self.mode == "guided":
            w = F.adaptive_avg_pool2d(m[:, None], s3.shape[-2:])
            w = w / (w.sum((2, 3), keepdim=True) + 1e-6)
            f = (s3 * w).sum((2, 3))
        else:
            f = s3.mean((2, 3))
        return m, self.ego_head(f)


def off_to_pts(off: np.ndarray) -> np.ndarray:
    """(8,) normalised offsets -> (4,2) corner points; (N,8) -> (N,4,2)."""
    off = np.asarray(off, np.float32)
    return CORNERS + off.reshape(-1, 4, 2) * np.array([WIMG, HIMG], np.float32)


def ego_err_px(off_pred: np.ndarray, off_gt: np.ndarray) -> np.ndarray:
    """Mean corner displacement error (px) per sample; inputs (N,8)."""
    p, g = off_to_pts(off_pred), off_to_pts(off_gt)
    return np.linalg.norm(p - g, axis=2).mean(1)


def mask_iou(pred: np.ndarray, target: np.ndarray, thr: float = 0.5) -> np.ndarray:
    p, t = pred > thr, target > 0.5
    inter = (p & t).sum((1, 2))
    union = (p | t).sum((1, 2))
    return inter / np.maximum(union, 1)


# ---- geometric baseline on the same pairs -----------------------------------

def track(g1: np.ndarray, g2: np.ndarray):
    """Sparse LK tracks with the SAME detector settings as the real-data study."""
    return _track_points(g1, g2)


def fit_tracked(pts0, pts1, keep: np.ndarray | None, gt: np.ndarray,
                thresh: float = 3.0, min_inliers: int = 20) -> dict:
    """RANSAC homography on tracks whose SOURCE pixel passes ``keep`` (bool).

    Returns ok (same gate as the real-data study: >=20 inliers and inlier
    ratio >0.3), the corner error (px, NaN when not ok), #points, inlier ratio.
    """
    if pts0 is None:
        return dict(ok=False, err=np.nan, n=0, inl=0.0)
    p0, p1 = pts0, pts1
    if keep is not None:
        k = keep[p0[:, 1].astype(int), p0[:, 0].astype(int)]
        p0, p1 = p0[k], p1[k]
    n = len(p0)
    if n < 8:
        return dict(ok=False, err=np.nan, n=n, inl=0.0)
    H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, thresh)
    if H is None or inl is None:
        return dict(ok=False, err=np.nan, n=n, inl=0.0)
    ni = int(inl.sum())
    ratio = ni / n
    if ni < min_inliers or ratio <= 0.3:
        return dict(ok=False, err=np.nan, n=n, inl=ratio)
    pe = apply_h(H, CORNERS.astype(np.float64))
    return dict(ok=True, err=float(np.linalg.norm(pe - gt, axis=1).mean()), n=n, inl=ratio)
