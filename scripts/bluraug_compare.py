"""Pre-specified comparison (PLAN_v3.md 4.10): blur-augmented R50 (results/official_rn50_blur, seed 0) against the
baseline R50 seed 0 (results/official_rn50), official folds, video-wise AP.

  1. test instrument AP per fold, paired difference (t-test over folds, folds better);
  2. instrument AP and ROC-AUC by RAFT motion quintile (pooled test predictions of the five folds), and the
     within-video difference most - least moving quintile (sign-flip test over videos);
  3. robustness under simulated blur: dose levels of sim_motion_blur.py (if sim_blur_aug.json is given).
Reading rule (written before the run): blur is an actionable cause if augmentation raises the most moving quintile
without lowering overall instrument AP; if not, the real loss is mainly not blur.

usage: bluraug_compare.py <cholect50_root> <ego_metrics_raft.csv> <bins_raft.json> <base_dir> <aug_dir> <out_json>
       [sim_blur_base.json sim_blur_aug.json]
"""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import classwise, load_maps, video_map  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402


def auc_binary(y, s):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mean_auc(Y, S):
    return float(np.nanmean([auc_binary(Y[:, c], S[:, c]) for c in range(Y.shape[1])]))


def t_p(d):
    d = np.asarray(d, float)
    n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        return float("nan")
    t = d.mean() / (d.std(ddof=1) / sqrt(n))
    # two-sided p from Student t with n-1 df (numerical integration, no scipy on the server)
    x = np.linspace(0, abs(t), 20001)
    nu = n - 1
    from math import gamma, pi
    c = gamma((nu + 1) / 2) / (sqrt(nu * pi) * gamma(nu / 2))
    pdf = c * (1 + x ** 2 / nu) ** (-(nu + 1) / 2)
    area = float(((pdf[1:] + pdf[:-1]) / 2 * np.diff(x)).sum())
    return float(max(0.0, 1 - 2 * area))


def perm_p(d, n=20000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float(((np.abs((flips * d).mean(1)) >= abs(d.mean())).sum() + 1) / (n + 1))


def test_scores(d, k, lab, key):
    z = np.load(d / f"logits_resnet50_fold{k}_seed0.npz")
    te = np.isin(z["video"].astype(str), split(k)[2])
    v, f = z["video"].astype(str)[te], z["frame"].astype(int)[te]
    ix = np.array([key[(a, int(b))] for a, b in zip(v, f)])
    return ix, 1 / (1 + np.exp(-z["i"][te].astype(np.float32)))


def main():
    root, ego_csv, bins, base, aug, out = (Path(a) for a in sys.argv[1:7])
    lab = load_frames(root, Path("/data/egomotion/data/raw/cholect50_hf"), load_maps(root))
    video, frame, Yi = lab["video"], lab["frame"], lab["i"]
    key = {(v, int(f)): i for i, (v, f) in enumerate(zip(video, frame))}
    edges = np.array(json.loads(bins.read_text())["edges"])
    eg = pd.read_csv(ego_csv, usecols=["video", "frame", "flow_med"]).set_index(["video", "frame"])["flow_med"]
    fm = eg.reindex(pd.MultiIndex.from_arrays([video, frame])).to_numpy()
    q = np.where(np.isfinite(fm), np.searchsorted(edges, np.nan_to_num(fm, nan=-1), side="right"), -1)
    res = {"per_fold": {}, "by_quintile": {}, "within_video": {}}
    pooled = {"base": [], "aug": []}
    for k in range(1, 6):
        row = {}
        for name, d in (("base", base), ("aug", aug)):
            ix, S = test_scores(d, k, lab, key)
            row[name] = video_map(video[ix], Yi[ix], S)
            pooled[name].append((ix, S))
        res["per_fold"][k] = row
    diff = [res["per_fold"][k]["aug"] - res["per_fold"][k]["base"] for k in range(1, 6)]
    res["overall"] = {"base": float(np.mean([res["per_fold"][k]["base"] for k in range(1, 6)])),
                      "aug": float(np.mean([res["per_fold"][k]["aug"] for k in range(1, 6)])),
                      "diff": float(np.mean(diff)), "p_t": t_p(diff), "folds_better": int(sum(x > 0 for x in diff))}
    for name in ("base", "aug"):
        ix = np.concatenate([a for a, _ in pooled[name]])
        S = np.concatenate([s for _, s in pooled[name]])
        rows = []
        for b in range(5):
            m = q[ix] == b
            rows.append({"ap_videowise": video_map(video[ix][m], Yi[ix][m], S[m]),
                         "ap_pooled": float(np.nanmean(classwise(Yi[ix][m], S[m]))),
                         "auc": mean_auc(Yi[ix][m], S[m]), "n": int(m.sum())})
        res["by_quintile"][name] = rows
        wv = []
        for v in np.unique(video[ix]):
            mv = video[ix] == v
            lo, hi = mv & (q[ix] == 0), mv & (q[ix] == 4)
            if lo.sum() >= 20 and hi.sum() >= 20:
                wv.append(mean_auc(Yi[ix][hi], S[hi]) - mean_auc(Yi[ix][lo], S[lo]))
        wv = np.array(wv)
        res["within_video"][name] = {"mean_auc_diff_top_minus_bottom": float(np.nanmean(wv)),
                                     "videos_worse": int(np.sum(wv < 0)), "n": int(np.isfinite(wv).sum()),
                                     "p_perm": perm_p(wv)}
    top = [res["by_quintile"][n][4]["ap_videowise"] for n in ("base", "aug")]
    res["reading"] = {"top_quintile_ap_gain": top[1] - top[0], "overall_ap_gain": res["overall"]["diff"],
                      "blur_actionable": bool(top[1] - top[0] > 0 and res["overall"]["diff"] >= 0)}
    if len(sys.argv) > 8:
        sb, sa = json.load(open(sys.argv[7])), json.load(open(sys.argv[8]))
        fo = sorted(set(sb) & set(sa))
        res["sim_blur_dose"] = {L: {"base": float(np.mean([sb[f]["dose"][L]["i"] for f in fo])),
                                    "aug": float(np.mean([sa[f]["dose"][L]["i"] for f in fo]))}
                                for L in sorted(sb[fo[0]]["dose"], key=int)}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
