"""Paired chained-RAFT vs MAF-Track (sparse 20 Hz) comparison on the StereoMIS 5-s windows.

Differences are per window (RAFT minus MAF-Track, px); the 95% CI resamples whole sequences
(4,000 draws, seed 0), because windows of one sequence are not independent.
Usage: python scripts/stereomis_raft_compare.py [trajectory_raft_dir]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results/stereomis/trajectory_raft"
d = pd.read_csv(d_dir / "windows_5s.csv")
rng = np.random.default_rng(0)
out = {}
for name, sub, a, b in (("camera_ate_all", d, "cam_ate_rf20", "cam_ate_sp20"),
                        ("camera_ate_moving_ge30px", d[d.cam_ate_id >= 30], "cam_ate_rf20", "cam_ate_sp20"),
                        ("raft_1s_minus_sparse20_camera_ate_all", d, "cam_ate_rf1s", "cam_ate_sp20"),
                        ("instrument_centroid_all", d, "inst_ate_rf20_cen", "inst_ate_sp20_cen")):
    x = sub[["seq", a, b]].dropna()
    diff, seqs = (x[a] - x[b]).to_numpy(), x["seq"].to_numpy()
    us = np.unique(seqs)
    bs = [np.concatenate([diff[seqs == s] for s in rng.choice(us, len(us))]).mean() for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out[name] = {"n": int(len(x)), "n_seq": int(len(us)), "mean_diff_px": float(diff.mean()),
                 "ci95_seq_boot": [float(lo), float(hi)]}
(d_dir / "paired.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
