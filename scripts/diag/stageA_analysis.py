"""Stage-A analysis: ego-motion statistics on real CholecT50.

Reads ego_metrics.csv (from diag_parallel.py) + verb/triplet labels,
produces the paper-motivation numbers:
  1. global ego-motion magnitude distribution
  2. per-video heterogeneity (camera-handling style variance)
  3. ego-motion vs verb/triplet presence (does action co-occur with camera moves?)
  4. per-verb ego-motion profile

Usage: python3 stageA_analysis.py <cholect50_root> <results_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
RES = Path(sys.argv[2])
df = pd.read_csv(RES / "ego_metrics.csv")
df = df[df["ok"] == 1].copy()
print(f"usable frame-pairs: {len(df)} / videos: {df['video'].nunique()}")

ego = df["ego_tx"].to_numpy()
print("\n=== 1. global ego-motion |tx| (px, between 1fps frames) ===")
print({p: round(float(np.percentile(ego, p)), 1) for p in (5, 25, 50, 75, 90, 95, 99)})
print(f"frames with ego > 20px: {(ego > 20).mean()*100:.1f}%  | > 50px: {(ego > 50).mean()*100:.1f}%")

print("\n=== 2. per-video heterogeneity ===")
pv = df.groupby("video")["ego_tx"].median().sort_values()
print(f"lowest 5 videos (median px): {dict(pv.head(5).round(1))}")
print(f"highest 5 videos:            {dict(pv.tail(5).round(1))}")
print(f"between-video variance share: "
      f"{df.groupby('video')['ego_tx'].median().var() / df['ego_tx'].var()*100:.1f}% "
      f"(of total variance)")

print("\n=== 3. ego-motion vs action presence ===")
act = df[df["n_triplets"] > 0]["ego_tx"]
noact = df[df["n_triplets"] == 0]["ego_tx"]
print(f"frames WITH triplets:   n={len(act)}, median={act.median():.1f}px, p90={act.quantile(.9):.1f}")
print(f"frames WITHOUT triplets: n={len(noact)}, median={noact.median():.1f}px, p90={noact.quantile(.9):.1f}")

print("\n=== 4. per-verb ego-motion profile (top verbs by frequency) ===")
verb_dict = {}
for line in (ROOT / "dict" / "verb.txt").read_text().splitlines():
    i, name = line.split(maxsplit=1)
    verb_dict[int(i)] = name
rows = []
for vid in df["video"].unique():
    vlab = {}
    lf = ROOT / "verb" / f"{vid}.txt"
    if not lf.exists():
        continue
    for line in lf.read_text().splitlines():
        parts = [int(x) for x in line.split()]
        vlab[parts[0]] = parts[1:]
    sub = df[df["video"] == vid]
    for _, r in sub.iterrows():
        for v in vlab.get(r["frame"], []):
            rows.append((verb_dict.get(v, str(v)), r["ego_tx"]))
vd = pd.DataFrame(rows, columns=["verb", "ego"])
agg = vd.groupby("verb")["ego"].agg(["count", "median", lambda s: s.quantile(.9)])
agg.columns = ["n", "median_px", "p90_px"]
print(agg.sort_values("n", ascending=False).round(1).to_string())
agg.to_csv(RES / "per_verb_ego.csv")
df.to_csv(RES / "ego_metrics_ok.csv", index=False)
print(f"\nwrote {RES}/per_verb_ego.csv, ego_metrics_ok.csv")
