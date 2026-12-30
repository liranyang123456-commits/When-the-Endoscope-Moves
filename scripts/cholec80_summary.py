"""Summarize the Cholec80 25-fps rate test: 1-s direct fit vs 25-Hz chained steps.

Reads every VID*.npz written by cholec80_rate.py and reports, pooled over windows and per video,
the acceptance of the single 1-s homography fit (ok1) and of the 25 chained 1/25-s steps (ok25),
overall and by the 1-s camera displacement at the image centre estimated by the 25-Hz chain
(cam25, px at 480-px height; the 1-s Farneback median saturates on these pairs and is not used).
CIs are 95% percentile bootstrap over videos (2000 draws, seed 0).

Usage: python -I scripts/cholec80_summary.py <rate_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

BINS = [(0, 10), (10, 30), (30, np.inf)]


def boot(per_video, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(per_video))
    vals = [stat([per_video[i] for i in rng.choice(idx, len(idx))]) for _ in range(n)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def pooled(vs, key, sel=None):
    num = sum(float((v[key] if sel is None else v[key][sel(v)]).sum()) for v in vs)
    den = sum(int((v[key] if sel is None else v[key][sel(v)]).size) for v in vs)
    return num / den if den else float("nan")


def main():
    rate_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    vids = []
    for p in sorted(rate_dir.glob("VID*.npz")):
        d = np.load(p)
        vids.append(dict(name=p.stem, fps=float(d["fps"]), seek=bool(d["seek_exact"]),
                         ok1=d["ok1"], ok25=d["ok25"], full25=(d["ok25"] >= 1.0).astype(float),
                         flow=d["cam25"]))
    res = {"n_videos": len(vids), "n_windows": int(sum(v["ok1"].size for v in vids)),
           "all_25fps": all(abs(v["fps"] - 25) < 1e-6 for v in vids), "all_seek_exact": all(v["seek"] for v in vids)}

    def block(sel=None):
        r = {}
        for key in ("ok1", "ok25", "full25"):
            r[key] = pooled(vids, key, sel)
            r[key + "_ci"] = boot(vids, lambda vs, k=key: pooled(vs, k, sel))
        r["diff_ok25_minus_ok1_ci"] = boot(vids, lambda vs: pooled(vs, "ok25", sel) - pooled(vs, "ok1", sel))
        r["n_windows"] = int(sum((v["ok1"] if sel is None else v["ok1"][sel(v)]).size for v in vids))
        return r

    res["overall"] = block()
    res["by_cam25_px480"] = {}
    for lo, hi in BINS:
        res["by_cam25_px480"][f"{lo}-{hi}"] = block(lambda v, lo=lo, hi=hi: (v["flow"] >= lo) & (v["flow"] < hi))
    pv1 = [float(v["ok1"].mean()) for v in vids]
    pv25 = [float(v["ok25"].mean()) for v in vids]
    res["per_video_ok1_range"] = [min(pv1), max(pv1)]
    res["per_video_ok25_range"] = [min(pv25), max(pv25)]
    res["videos_ok25_gt_ok1"] = int(sum(b > a for a, b in zip(pv1, pv25)))
    res["per_video"] = {v["name"]: {"windows": int(v["ok1"].size), "ok1": a, "ok25": b} for v, a, b in zip(vids, pv1, pv25)}
    out.write_text(json.dumps(res, indent=1))
    o = res["overall"]
    print(f"{res['n_videos']} videos, {res['n_windows']} windows, 25 fps={res['all_25fps']}, seek_exact={res['all_seek_exact']}")
    print(f"overall: 1-s fit {o['ok1']:.3f} {o['ok1_ci']}, 25-Hz steps {o['ok25']:.3f} {o['ok25_ci']}, "
          f"all 25 steps {o['full25']:.3f}, diff CI {o['diff_ok25_minus_ok1_ci']}")
    for b, r in res["by_cam25_px480"].items():
        print(f"cam {b:>9} px (n={r['n_windows']}): 1-s {r['ok1']:.3f}  25-Hz {r['ok25']:.3f}  all-25 {r['full25']:.3f}")
    print(f"per-video 1-s {res['per_video_ok1_range']}, 25-Hz {res['per_video_ok25_range']}, "
          f"25-Hz > 1-s in {res['videos_ok25_gt_ok1']}/{res['n_videos']} videos")


if __name__ == "__main__":
    main()
