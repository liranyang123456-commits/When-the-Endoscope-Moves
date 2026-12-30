"""Smoke test for the S1 simulator + P0 identifiability curve.

1. renders sample clips across configs, saves PNG strips for visual check
2. runs the ego estimator on rendered pairs across static ratio alpha and
   ego level, reports ego-translation error vs alpha (the identifiability
   curve — GT available because we injected the camera motion).

Usage: python sim_smoke_p0.py <cholect50_root> <out_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/data/egomotion/code/src")
from egomotion.ego_estimator import estimate_ego_motion  # noqa: E402
from egomotion.surg_sim import SceneConfig, render_clip  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

# texture pool: real CholecT50 frames
tex_files = sorted((ROOT / "data" / "VID01").glob("*.png"))[:24]
textures = [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in tex_files]
textures = [t for t in textures if t is not None]
print(f"texture pool: {len(textures)} real frames")

# ---- visual smoke strips
cfgs = [
    SceneConfig(seed=1, ego_level=0, static_ratio=1.0, deform="none",
                instruments=["sweep"]),
    SceneConfig(seed=2, ego_level=3, static_ratio=1.0, deform="none",
                instruments=["grasp_cycle"]),
    SceneConfig(seed=3, ego_level=3, static_ratio=0.3, deform="breathing",
                deform_mag=4.0, instruments=["dissect_oscillate"]),
    SceneConfig(seed=4, ego_level=4, static_ratio=0.1, deform="bulge",
                deform_mag=6.0, layout="scattered", instruments=["pull"]),
]
for cfg in cfgs:
    out = render_clip(cfg, textures[cfg.seed % len(textures)])
    strip = np.concatenate(out["frames"][::2][:4], axis=1)
    cv2.imwrite(str(OUT / f"strip_s{cfg.seed}_e{cfg.ego_level}_a{cfg.static_ratio}.png"), strip)
    print(f"seed{cfg.seed}: static%={out['static_masks'].mean()*100:.0f} "
          f"instr%={out['instrument_masks'].mean()*100:.1f}")

# ---- P0 identifiability curve: ego estimation error vs alpha
print("\n=== identifiability: H-to-H error (mean corner px) vs static ratio ===")
print("    (deform_mag scales with ego level: 50% of ego displacement)")
print(f"{'alpha':>6} " + " ".join(f"L{l}" for l in range(1, 5)))
rows = {}
for alpha in (1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1, 0.0):
    cells = []
    for lvl in (1, 2, 3, 4):
        errs = []
        for seed in range(8):
            cfg = SceneConfig(seed=seed, n_frames=6, ego_level=lvl,
                              static_ratio=alpha, deform="breathing",
                              deform_mag=2.0 * lvl, layout="scattered",
                              instruments=["sweep"])
            clip = render_clip(cfg, textures[seed % len(textures)])
            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in clip["frames"]]
            for i in range(1, len(grays)):
                est = estimate_ego_motion(grays[i - 1], grays[i])
                # estimator fits prev->cur: compare against relative GT
                # H_i @ H_{i-1}^-1 (both are ref->frame warps).
                Hrel = clip["ego_H"][i] @ np.linalg.inv(clip["ego_H"][i - 1])
                if est.ok and est.H is not None:
                    h, w = grays[i].shape
                    cs = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
                    ch = np.hstack([cs, np.ones((4, 1))])
                    pe = (ch @ est.H.astype(np.float64).T)
                    pe = pe[:, :2] / pe[:, 2:3]
                    pg = (ch @ Hrel.astype(np.float64).T)
                    pg = pg[:, :2] / pg[:, 2:3]
                    if np.linalg.norm(pg - cs, axis=1).mean() > 0.5:
                        errs.append(float(np.linalg.norm(pe - pg, axis=1).mean()))
        cells.append(np.mean(errs) if errs else float("nan"))
    rows[alpha] = cells
    print(f"{alpha:>6} " + " ".join(f"{c:5.1f}" for c in cells))

import json
(OUT / "identifiability.json").write_text(json.dumps(
    {"alphas": list(rows), "curves": {str(k): [None if np.isnan(x) else float(x)
                                               for x in v] for k, v in rows.items()}}, indent=1))
print(f"\nwrote {OUT}/identifiability.json + visual strips")
