"""Causal temporal smoothing of single-frame instrument scores, with and without camera-motion weighting.

Pre-specified 2026-12-16 00:20, before running (PLAN_v3.md 4.9). Observation that motivates it: the
single-frame R50 is less accurate on frames whose camera moves a lot (instrument AUC 0.974 -> 0.941
from the least to the most moving RAFT-motion quintile; 47/50 videos within-video). If camera motion
marks unreliable frames, a causal smoother should trust such frames less and lean on the past.

Per official fold and backbone seed (logits of rn50_official.py, epoch selected on validation):
  S0  single frame:            q_t = p_t
  S1  causal EMA:              q_t = (1 - a) q_{t-1} + a p_t
  S2  motion-weighted EMA:     a_t = a / (1 + (m_t / m0)^2), m_t = RAFT median motion of the pair (t-1, t)
  S3  control, S2 with m_t permuted within each video (same distribution, no frame link)
a, m0 are tuned per fold on the 5 validation videos (video-wise instrument mAP), never on test.
Primary contrast S2 - S1 on instrument video-wise mAP (5 folds, paired t; 50 test videos, sign-flip
permutation); S2 - S3 shows whether the frame-specific motion matters. Secondary: verbs, targets,
and the gains by RAFT-motion quintile.

Usage: python motion_smoothing.py <cholect50_root> <official_rn50_dir> <ego_metrics_raft.csv> <bins_raft.json> <out_json>
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import classwise, load_maps, video_map  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402

A_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
M0_GRID = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 135.0, 200.0)
COMPS = ("i", "v", "t")
SHUF_SEED = 12345


def ema(P, a_t, seqs, vids):
    Q = np.empty_like(P)
    for v in vids:
        ix = seqs[v]
        q = P[ix[0]].astype(np.float64)
        Q[ix[0]] = q
        for j in ix[1:]:
            a = a_t[j]
            q = (1.0 - a) * q + a * P[j]
            Q[j] = q
    return Q


def weights(m, a, m0):
    w = np.ones_like(m)
    ok = np.isfinite(m)
    w[ok] = 1.0 / (1.0 + (m[ok] / m0) ** 2)
    return a * w


def vmap(video, Y, S, sel):
    return video_map(video[sel], Y[sel], S[sel])


def per_video_ap(video, Y, S, vids):
    return {v: float(np.nanmean(classwise(Y[video == v], S[video == v]))) for v in vids}


def perm_test(d, n=20000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float(((np.abs((flips * d).mean(1)) >= obs).sum() + 1) / (n + 1))


def paired_t(a, b):
    from audit_e2e import t_p
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n < 2:
        return {"diff": float(d.mean()), "n": n}
    se = d.std(ddof=1) / np.sqrt(n)
    t = d.mean() / se if se > 0 else np.inf
    p = float(t_p(float(t), n - 1)) if np.isfinite(t) else 0.0
    return {"diff": float(d.mean()), "sd": float(d.std(ddof=1)), "t": float(t), "p": p, "wins": int((d > 0).sum()), "n": n}


def main():
    root, od, ego_csv, bins_json, out = (Path(a) for a in sys.argv[1:6])
    fi = np.load(od / "frame_index.npz")
    video, frame = fi["video"].astype(str), fi["frame"].astype(int)
    lab = load_frames(root, Path("/data/egomotion/data/raw/cholect50_hf"), load_maps(root))
    assert (lab["video"] == video).all() and (lab["frame"] == frame).all()
    eg = pd.read_csv(ego_csv, usecols=["video", "frame", "flow_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame]))
    m = np.full(len(video), np.nan)
    m[ix >= 0] = eg["flow_med"].to_numpy()[ix[ix >= 0]]
    seqs = {}
    for v in np.unique(video):
        j = np.where(video == v)[0]
        seqs[v] = j[np.argsort(frame[j])]
    rng = np.random.default_rng(SHUF_SEED)
    m_sh = m.copy()
    for v, j in seqs.items():
        m_sh[j] = m[j[rng.permutation(len(j))]]
    edges = np.array(json.loads(bins_json.read_text())["edges"])
    qbin = np.where(np.isfinite(m), np.searchsorted(edges, np.nan_to_num(m), side="right"), -1)
    print(f"motion known for {np.isfinite(m).mean():.3f} of frames; quintile edges {edges.round(1).tolist()}", flush=True)
    res = {"pre_specified": "PLAN_v3.md 4.9", "a_grid": A_GRID, "m0_grid": M0_GRID, "folds": {}}
    fold_scores = {s: {c: [] for c in COMPS} for s in ("S0", "S1", "S2", "S3")}
    vid_scores = {s: {c: {} for c in COMPS} for s in fold_scores}
    bin_curves = {s: {c: [] for c in COMPS} for s in fold_scores}
    for k in range(1, 6):
        files = sorted(glob.glob(str(od / f"logits_{__import__('os').environ.get('BACKBONE', 'resnet50')}_fold{k}_seed*.npz")))
        import os
        if os.environ.get("SEEDS"):                       # e.g. SEEDS=0: match the temporal runs (backbone seed 0)
            keep = {f"seed{x}" for x in os.environ["SEEDS"].split(",")}
            files = [f for f in files if Path(f).stem.split("_")[-1] in keep]
        if not files:
            continue
        trv, vav, tev = split(k)
        va, te = np.isin(video, vav), np.isin(video, tev)
        per_seed = {s: {c: [] for c in COMPS} for s in fold_scores}
        per_seed_vid = {s: {c: [] for c in COMPS} for s in fold_scores}
        per_seed_bins = {s: {c: [] for c in COMPS} for s in fold_scores}
        res["folds"][k] = {"seeds": [Path(f).stem.split("_")[-1] for f in files], "tuned": []}
        for f in files:
            z = np.load(f)
            P = {c: 1.0 / (1.0 + np.exp(-z[c].astype(np.float64))) for c in COMPS}
            # tune on validation videos, instrument mAP only (the primary task)
            best1 = max(((vmap(video, lab["i"], ema(P["i"], np.full(len(video), a), seqs, vav), va), a) for a in A_GRID))
            grid2 = [(vmap(video, lab["i"], ema(P["i"], weights(m, a, m0), seqs, vav), va), a, m0)
                     for a in A_GRID for m0 in M0_GRID]
            grid3 = [(vmap(video, lab["i"], ema(P["i"], weights(m_sh, a, m0), seqs, vav), va), a, m0)
                     for a in A_GRID for m0 in M0_GRID]
            best2, best3 = max(grid2), max(grid3)
            res["folds"][k]["tuned"].append({"file": Path(f).name, "S1_a": best1[1], "S1_val": best1[0],
                                             "S2_a": best2[1], "S2_m0": best2[2], "S2_val": best2[0],
                                             "S3_a": best3[1], "S3_m0": best3[2], "S3_val": best3[0]})
            cfg = {"S0": np.ones(len(video)), "S1": np.full(len(video), best1[1]),
                   "S2": weights(m, best2[1], best2[2]), "S3": weights(m_sh, best3[1], best3[2])}
            for s, a_t in cfg.items():
                for c in COMPS:
                    Q = P[c] if s == "S0" else ema(P[c], a_t, seqs, tev)
                    per_seed[s][c].append(vmap(video, lab[c], Q, te))
                    per_seed_vid[s][c].append(per_video_ap(video, lab[c], Q, tev))
                    per_seed_bins[s][c].append([float(np.nanmean(classwise(lab[c][te & (qbin == b)], Q[te & (qbin == b)])))
                                                for b in range(5)])
            print(f"fold{k} {Path(f).stem}: val S1 a={best1[1]} ({best1[0]:.4f}) | S2 a={best2[1]} m0={best2[2]} "
                  f"({best2[0]:.4f}) | S3 a={best3[1]} m0={best3[2]} ({best3[0]:.4f}) | test i: "
                  + " ".join(f"{s} {per_seed[s]['i'][-1]:.4f}" for s in cfg), flush=True)
        for s in fold_scores:
            for c in COMPS:
                fold_scores[s][c].append(float(np.mean(per_seed[s][c])))
                for v in tev:
                    vid_scores[s][c][v] = float(np.mean([d[v] for d in per_seed_vid[s][c]]))
                bin_curves[s][c].append(np.mean(per_seed_bins[s][c], 0).tolist())
    res["fold_mean"] = {s: {c: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else None,
                                "per_fold": x} for c, x in d.items()} for s, d in fold_scores.items()}
    res["by_motion_quintile"] = {s: {c: np.mean(x, 0).tolist() for c, x in d.items()} for s, d in bin_curves.items()}
    res["contrasts"] = {}
    for name, (a, b) in {"S1_vs_S0": ("S1", "S0"), "S2_vs_S1": ("S2", "S1"), "S2_vs_S3": ("S2", "S3"),
                         "S3_vs_S1": ("S3", "S1")}.items():
        res["contrasts"][name] = {}
        for c in COMPS:
            vids = sorted(vid_scores[a][c])
            dv = np.array([vid_scores[a][c][v] - vid_scores[b][c][v] for v in vids])
            gb = np.array(bin_curves[a][c]) - np.array(bin_curves[b][c])
            res["contrasts"][name][c] = {"fold": paired_t(fold_scores[a][c], fold_scores[b][c]),
                                         "video": {"diff": float(dv.mean()), "wins": int((dv > 0).sum()),
                                                   "n_videos": len(dv), "p_perm": perm_test(dv)},
                                         "gain_by_quintile": gb.mean(0).tolist()}
    out.write_text(json.dumps(res, indent=1))
    for name, d in res["contrasts"].items():
        r = d["i"]
        print(f"{name} [i]: fold diff {r['fold']['diff']*100:+.2f} (p {r['fold'].get('p', float('nan')):.3g}, "
              f"wins {r['fold'].get('wins')}/{r['fold']['n']}) | video diff {r['video']['diff']*100:+.2f} "
              f"(wins {r['video']['wins']}/{r['video']['n_videos']}, p {r['video']['p_perm']:.3g}) | by quintile "
              + " ".join(f"{x*100:+.2f}" for x in r["gain_by_quintile"]), flush=True)
    print({s: round(d["i"]["mean"] * 100, 2) for s, d in res["fold_mean"].items()}, flush=True)


if __name__ == "__main__":
    main()
