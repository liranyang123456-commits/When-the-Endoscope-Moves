"""Re-score saved test logits under the CholecT50 benchmark metric.

Published CholecT50 k-fold numbers (Nwoye & Padoy, arXiv:2204.05235; the
``ivtmetrics`` package) are *video-wise* AP: per class, AP is computed inside
each test video, averaged over the videos in which the class occurs, then
averaged over classes (``Recognition.compute_video_AP``). Instrument / verb /
target scores are obtained by max-pooling the 100 triplet scores over the
triplets sharing that component (``Disentangle.extract``).

This repo's audit and baselines report *global* AP over the pooled test fold
(``audit_e2e.ap_per_class``) on component heads. This script computes both on
the same predictions so that the two are never mixed in a comparison table.

Usage:
  python eval_official.py <cholect50_root> <logits_glob> <out.json> [head|trip]
    head : component scores from the dedicated heads (logit columns 0:10 verb,
           10:16 instrument), triplet from 16:116   (layout of rn50_baseline.py)
    trip : component scores derived from the triplet head via ivt maps
Reads only label files and .npz logits; no GPU.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np


def load_maps(root: Path) -> np.ndarray:
    """Return (100, 4) int array: triplet -> (instrument, verb, target), 0-based."""
    inst = {n: i for i, n in (l.split() for l in (root / "dict/instrument.txt").read_text().split("\n") if l.strip())}
    verb = {n: i for i, n in (l.split() for l in (root / "dict/verb.txt").read_text().split("\n") if l.strip())}
    targ = {n: i for i, n in (l.split() for l in (root / "dict/target.txt").read_text().split("\n") if l.strip())}
    rows = []
    for l in (root / "dict/triplet.txt").read_text().split("\n"):
        if not l.strip():
            continue
        tid, name = l.split()
        a, b, c = name.split(",")
        rows.append((int(tid) - 1, int(inst[a]) - 1, int(verb[b]) - 1, int(targ[c]) - 1))
    m = np.array(sorted(rows), np.int64)
    assert len(m) == 100 and (m[:, 0] == np.arange(100)).all()
    return m


def read_multihot(path: Path, n: int) -> dict[int, np.ndarray]:
    out = {}
    for l in path.read_text().split("\n"):
        p = l.split()
        if not p:
            continue
        v = np.zeros(n, np.float32)
        ids = [int(x) for x in p[1:]]
        if ids:
            v[np.asarray(ids) - 1] = 1.0
        out[int(p[0])] = v
    return out


def ap_binary(t: np.ndarray, s: np.ndarray) -> float:
    """Average precision, identical to sklearn.average_precision_score for one class."""
    if t.sum() == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    t, s = t[order], s[order]
    # step-wise precision at each distinct threshold (sklearn semantics on ties)
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(t)[distinct]
    fp = (distinct + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / t.sum()
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def classwise(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.array([ap_binary(Y[:, c], S[:, c]) for c in range(Y.shape[1])])


def component(Ytrip_or_scores: np.ndarray, maps: np.ndarray, col: int, n: int) -> np.ndarray:
    out = np.zeros((len(Ytrip_or_scores), n), np.float32)
    for c in range(n):
        out[:, c] = Ytrip_or_scores[:, maps[:, col] == c].max(1)
    return out


def video_map(video: np.ndarray, Y: np.ndarray, S: np.ndarray, drop: list[int] | None = None) -> float:
    """ivtmetrics ``compute_video_AP``: per-video classwise AP, nan-mean over videos, then over classes."""
    per_vid = np.stack([classwise(Y[video == v], S[video == v]) for v in np.unique(video)])
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        vw = np.nanmean(per_vid, 0)
    if drop:
        vw = np.delete(vw, drop)
    return float(np.nanmean(vw))


def score(video: np.ndarray, Y: dict, S: dict) -> dict:
    res = {}
    for t in Y:
        g = classwise(Y[t], S[t])
        per_vid = np.stack([classwise(Y[t][video == v], S[t][video == v]) for v in np.unique(video)])
        with np.errstate(all="ignore"):
            vw = np.nanmean(per_vid, 0)
        res[t] = {"global_mAP": float(np.nanmean(g)), "video_mAP": float(np.nanmean(vw))}
        if t == "ivt":   # ivtmetrics ignore_null drops the 6 null triplets (last six ids in its ordering)
            res[t]["video_mAP_no_null"] = float(np.nanmean(np.delete(vw, NULL_TRIP)))
    return res


NULL_TRIP: list[int] = []


def main():
    root, pattern, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "head"
    maps = load_maps(root)
    names = [l.split()[1] for l in (root / "dict/triplet.txt").read_text().split("\n") if l.strip()]
    NULL_TRIP.extend(i for i, n in enumerate(names) if n.endswith("null_verb,null_target"))
    labels = {}
    files = sorted(glob.glob(pattern))
    per_file = {}
    for f in files:
        z = np.load(f)
        vid, fr, lg = z["video"], z["frame"].astype(int), z["logits"].astype(np.float32)
        for v in np.unique(vid):
            if v not in labels:
                labels[v] = read_multihot(root / "triplet" / f"{v}.txt", 100)
        Yt = np.stack([labels[v][f_] for v, f_ in zip(vid, fr)])
        P = 1.0 / (1.0 + np.exp(-lg))
        St = P[:, 16:116]
        if mode == "head":
            Sv, Si = P[:, 0:10], P[:, 10:16]
        else:
            Sv, Si = component(St, maps, 2, 10), component(St, maps, 1, 6)
        Y = {"i": component(Yt, maps, 1, 6), "v": component(Yt, maps, 2, 10), "ivt": Yt}
        S = {"i": Si, "v": Sv, "ivt": St}
        per_file[Path(f).name] = score(vid, Y, S)
    agg = {}
    for t in ("i", "v", "ivt"):
        for k in per_file[next(iter(per_file))][t]:
            vals = np.array([r[t][k] for r in per_file.values()])
            agg[f"{t}/{k}"] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    res = {"mode": mode, "n_files": len(files), "aggregate": agg, "per_file": per_file}
    out.write_text(json.dumps(res, indent=1))
    for k, v in agg.items():
        print(f"{k:28s} {100*v['mean']:6.2f} +- {100*v['sd']:.2f}")


if __name__ == "__main__":
    main()
