"""Video-bootstrap CIs for the Cholec80 motion probe: AP gain of each motion arm over scores alone.

Reads <probe>.scores.npz from cholec80_probe.py. For each fold the test videos are resampled with
replacement (2000 draws, seed 0, stratified by fold); the video-wise AP (ivtmetrics convention,
eval_official.video_map) of each arm and of A0 is computed on the same resample, and the gain is
averaged over the folds. Reports the mean gain and its 95% percentile interval.

Usage: python -I scripts/cholec80_probe_ci.py <probe.json> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import classwise  # noqa: E402

N, SEED = 2000, 0


def per_video(video, Y, S):
    vids = np.unique(video)
    return vids, np.stack([classwise(Y[video == v], S[video == v]) for v in vids])


def vmap(P):
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(np.nanmean(P, 0)))


def main():
    probe, out = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads(probe.read_text())
    Z = np.load(probe.with_suffix(".scores.npz"))
    folds = sorted(int(f) for f in meta["folds"])
    arms = [a for a in meta["arms"] if a != "A0_scores"]
    rng = np.random.default_rng(SEED)
    draws = {f: None for f in folds}
    res = {"folds": folds, "n_draws": N, "tasks": {}}
    for task, yk in (("instrument", "Yi"), ("verb", "Yv")):
        P = {}
        for f in folds:
            v, Y = Z[f"f{f}_video"], Z[f"f{f}_{yk}"]
            for a in ["A0_scores"] + arms:
                P[f, a] = per_video(v, Y, Z[f"f{f}_{a}_{task}"])[1]
            if draws[f] is None:
                nv = P[f, "A0_scores"].shape[0]
                draws[f] = rng.integers(0, nv, size=(N, nv))
        res["tasks"][task] = {}
        for a in arms:
            point = np.mean([vmap(P[f, a]) - vmap(P[f, "A0_scores"]) for f in folds])
            boot = np.array([np.mean([vmap(P[f, a][draws[f][b]]) - vmap(P[f, "A0_scores"][draws[f][b]])
                                      for f in folds]) for b in range(N)])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            res["tasks"][task][a] = {"gain_pp": point * 100, "ci95_pp": [lo * 100, hi * 100]}
            print(f"{task:10s} {a:22s} gain {point * 100:+.2f} pp  95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}]")
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
