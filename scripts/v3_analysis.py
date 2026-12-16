"""Aggregate the v3 (official-protocol) experiments into one JSON for the paper.

  backbone : results/official_rn50/runs.json   (rn50_official.py)
  temporal : results/temporal_v3/results.json  (temporal_fusion.py)
  bins     : AP by quintile of per-pair apparent motion (Stage-A v2 flow_med)
             and of the dense-fit camera displacement (d_disp), for the
             single-frame model and every temporal variant (global AP inside
             each bin, per fold; mean over seeds, then mean +- sd over folds)

Paired statistics (pre-specified contrasts, CONTRASTS below): per fold, the
seed-mean of a variant minus the seed-mean of its matched control; t-test over
the 5 folds (primary). Secondary: the same difference per test video (50
videos, video-wise mAP inside each video), sign-flip permutation test.
Chance level: AP of a constant score (= class prevalence), video-wise.
M1 trend test: per fold, the contrast's within-bin verb-AP difference across
the 5 motion quintiles; slope over the quintile index, t-test of the 5 slopes.

Usage: python v3_analysis.py <cholect50_root> <out.json>
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_e2e import t_p  # noqa: E402
from eval_official import classwise  # noqa: E402
from rn50_official import NC, load_frames  # noqa: E402

BASE = Path("/data/egomotion")
import os
OFF = Path(os.environ.get("OFF_DIR", str(BASE / "results/official_rn50")))
TMP = Path(os.environ.get("TMP_DIR", str(BASE / "results/temporal_v3")))
BB = os.environ.get("BACKBONE", "resnet50")


def msd(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "n": int(len(x))}


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n < 2:
        return {"diff": float(d.mean()), "n": n}
    se = d.std(ddof=1) / np.sqrt(n)
    t = d.mean() / se if se > 0 else np.inf
    return {"diff": float(d.mean()), "ci95": float(2.776 * se) if n == 5 else None,
            "p": t_p(float(t), n - 1), "wins": int((d > 0).sum()), "n": n}


CONTRASTS = {   # name: (variant, matched control)
    "temporal_gain": ("app", "single_frame"),
    "geom_comp_vs_raw16": ("app+comp", "app+raw16"),
    "learned_comp_vs_raw16": ("app+comppred", "app+raw16"),
    "raw16_vs_app": ("app+raw16", "app"),
    "flow84_vs_app": ("app+flow84", "app"),
    "cam_vs_shuffled": ("app+cam", "app+cam_shuf"),
    "ego_vs_shuffled": ("app+ego", "app+ego_shuf"),
    "ego_on_top_of_flow84": ("app+flow84+ego", "app+flow84"),
    "compgrid_vs_grid": ("app+compgrid", "app+flow84"),
    # pre-specified 2026-12-15 23:30 (see temporal_fusion.GATE_PX), RAFT run only
    "gated_comp_vs_raw16": ("app+gated", "app+raw16"),
    "gated_comp_vs_comp": ("app+gated", "app+comp"),
    # criterion 3 of the framing rule (PLAN_v3.md 4.8): a compensated stream must also beat appearance alone
    "comp_vs_app": ("app+comp", "app"),
    "compgrid_vs_app": ("app+compgrid", "app"),
    "gated_vs_app": ("app+gated", "app"),
    # FiLM motion gate (pre-specified 2026-12-16, PLAN_v3.md 4.9)
    "gate_vs_gate_shuf": ("app+gate", "app+gate_shuf"),
    "gate_vs_app": ("app+gate", "app"),
    # post hoc controls (2026-12-16 01:05)
    "raw16_vs_shuffled": ("app+raw16", "app+raw16_shuf"),
    "comp_vs_shuffled": ("app+comp", "app+comp_shuf"),
    "compgrid_vs_shuffled": ("app+compgrid", "app+compgrid_shuf"),
}


# prediction files store the variant with '+' replaced by '_'
VN_FROM_FILE = {a.replace("+", "_"): a for pair in CONTRASTS.values() for a in pair}


def perm_test(d, n=20000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.abs((flips * d).mean(1)) >= obs - 1e-12).mean())


def backbone(res: dict) -> dict:
    runs = json.loads((OFF / "runs.json").read_text())
    by = {}
    for key, r in runs.items():
        bb, fold, seed = key.split("/")
        by.setdefault(bb, {}).setdefault(fold, []).append(r["test_selected"])
    out = {}
    for bb, folds in by.items():
        mets = folds[next(iter(folds))][0].keys()
        fm = {m: [np.mean([x[m] for x in v]) for v in folds.values()] for m in mets}
        out[bb] = {"n_folds": len(folds), "seeds_per_fold": [len(v) for v in folds.values()],
                   **{m: msd(fm[m]) for m in mets}}
    res["backbone"] = out


def temporal(res: dict):
    R = json.loads((TMP / "results.json").read_text())
    folds = sorted(R)
    variants = sorted({k.split("/")[0] for f in folds for k in R[f] if k != "single_frame"})
    per = {}
    for vn in variants:
        per[vn] = {c: [] for c in NC}
        for f in folds:
            ss = [v["test"] for k, v in R[f].items() if k.startswith(vn + "/")]
            for c in NC:
                per[vn][c].append(np.mean([s[c] for s in ss]) if ss else np.nan)
    per["single_frame"] = {c: [R[f]["single_frame"][c] for f in folds] for c in NC}
    res["temporal"] = {vn: {c: msd(v[c]) for c in NC} for vn, v in per.items()}
    res["temporal_paired_vs_app"] = {vn: {c: paired(per[vn][c], per["app"][c]) for c in NC}
                                     for vn in per if vn != "app"}
    res["contrasts_fold"] = {name: {c: paired(per[a][c], per[b][c]) for c in NC}
                             for name, (a, b) in CONTRASTS.items() if a in per and b in per}
    return per


def per_video(res: dict, root: Path):
    """Secondary analysis: per test video mAP (seed mean), paired over the 50 videos."""
    from eval_official import load_maps
    from rn50_official import split
    lab = load_frames(root, BASE / "data/raw/cholect50_hf", load_maps(root))
    video = lab["video"]
    files = sorted(glob.glob(str(TMP / "pred_fold*_seed*.npz")))
    acc = {}                                   # variant -> video -> comp -> [per-seed mAP]
    for f in files:
        name = Path(f).stem[len("pred_"):]
        fold, rest = name.split("_", 1)
        vn = rest.rsplit("_seed", 1)[0]
        vn = VN_FROM_FILE.get(vn, vn)
        z = np.load(f)
        idx = z["idx"]
        for v in np.unique(video[idx]):
            m = video[idx] == v
            for c in ("i", "v", "ivt"):
                ap = float(np.nanmean(classwise(lab[c][idx][m], z[c][m].astype(np.float32))))
                acc.setdefault(vn, {}).setdefault(v, {}).setdefault(c, []).append(ap)
    # single frame (seed 0 backbone) and chance level
    for f in sorted(glob.glob(str(OFF / f"logits_{BB}_fold*_seed0.npz"))):
        k = int(Path(f).stem.split("_fold")[1].split("_")[0])
        z = np.load(f)
        tem = np.where(np.isin(video, split(k)[2]))[0]
        for v in np.unique(video[tem]):
            ix = tem[video[tem] == v]
            for c in ("i", "v", "ivt"):
                P = 1 / (1 + np.exp(-z[c][ix].astype(np.float32)))
                acc.setdefault("single_frame", {}).setdefault(v, {}).setdefault(c, []).append(
                    float(np.nanmean(classwise(lab[c][ix], P))))
                acc.setdefault("chance", {}).setdefault(v, {}).setdefault(c, []).append(
                    float(np.nanmean(classwise(lab[c][ix], np.zeros_like(P)))))
    tab = {vn: {c: {v: np.mean(d[c]) for v, d in vids.items()} for c in ("i", "v", "ivt")} for vn, vids in acc.items()}
    res["video_level"] = {vn: {c: msd(list(t[c].values())) for c in t} for vn, t in tab.items()}
    out = {}
    for name, (a, b) in CONTRASTS.items():
        if a not in tab or b not in tab:
            continue
        out[name] = {}
        for c in ("i", "v", "ivt"):
            vids = sorted(set(tab[a][c]) & set(tab[b][c]))
            d = np.array([tab[a][c][v] - tab[b][c][v] for v in vids])
            out[name][c] = {"diff": float(d.mean()), "n_videos": len(d), "wins": int((d > 0).sum()),
                            "p_perm": perm_test(d)}
    res["contrasts_video"] = out


def trend(res: dict):
    """M1 test: does a contrast's gain grow with motion? (slope over quintiles, per fold)"""
    out = {}
    for col, b in res.get("bins", {}).items():
        curves = b["curves"]
        out[col] = {}
        for name, (a, c) in CONTRASTS.items():
            for met in ("v", "i"):
                k = f"_per_fold_{met}"
                if a not in curves or c not in curves or k not in curves[a] or k not in curves[c]:
                    continue
                A, C = np.array(curves[a][k]), np.array(curves[c][k])
                if A.shape != C.shape:
                    continue
                gains = A - C                                    # folds x 5 bins
                slopes = np.array([np.polyfit(np.arange(5), g, 1)[0] for g in gains])
                key = name if met == "v" else f"{name}[i]"
                out[col][key] = {"gain_by_bin": gains.mean(0).tolist(), "slope": paired(slopes, np.zeros_like(slopes))}
    res["m1_trend"] = out


def bins(res: dict, root: Path):
    lab = load_frames(root, BASE / "data/raw/cholect50_hf", __import__("eval_official").load_maps(root))
    video, frame = lab["video"], lab["frame"]
    eg = pd.read_csv(Path(os.environ.get("EGO_TABLE", str(BASE / "results/cholect50_stageA_v2/ego_metrics_v2.csv"))),
                     usecols=["video", "frame", "flow_med", "d_disp"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video.astype(str), frame.astype(int)]))
    out = {}
    for col in ("flow_med", "d_disp"):
        x = np.full(len(video), np.nan)
        x[ix >= 0] = eg[col].to_numpy()[ix[ix >= 0]]
        ok = np.isfinite(x)
        edges = np.quantile(x[ok], [0.2, 0.4, 0.6, 0.8])
        b = np.full(len(video), -1)
        b[ok] = np.searchsorted(edges, x[ok], side="right")
        curves = {}
        files = sorted(glob.glob(str(TMP / "pred_fold*_seed*.npz")))
        groups = {}
        for f in files:
            name = Path(f).stem[len("pred_"):]
            fold, rest = name.split("_", 1)
            vn = rest.rsplit("_seed", 1)[0]
            vn = VN_FROM_FILE.get(vn, vn)
            groups.setdefault(vn, {}).setdefault(fold, []).append(f)
        # single-frame logits of the backbone, seed 0
        for f in sorted(glob.glob(str(OFF / f"logits_{BB}_fold*_seed0.npz"))):
            fold = "fold" + Path(f).stem.split("_fold")[1].split("_")[0]
            groups.setdefault("single_frame", {}).setdefault(fold, []).append(f)
        from rn50_official import split
        for vn, fd in groups.items():
            per_fold = {c: [] for c in ("i", "v", "ivt")}
            for fold, fl in sorted(fd.items()):
                k = int(fold[4:])
                tem = np.isin(video, split(k)[2])
                per_seed = {c: [] for c in per_fold}
                for f in fl:
                    z = np.load(f)
                    if vn == "single_frame":
                        idx = np.where(tem)[0]
                        P = {c: 1 / (1 + np.exp(-z[c][idx].astype(np.float32))) for c in per_fold}
                    else:
                        idx = z["idx"]
                        P = {c: z[c].astype(np.float32) for c in per_fold}
                    for c in per_fold:
                        per_seed[c].append([float(np.nanmean(classwise(lab[c][idx][b[idx] == q], P[c][b[idx] == q])))
                                            for q in range(5)])
                for c in per_fold:
                    per_fold[c].append(np.mean(per_seed[c], 0))
            curves[vn] = {c: {"mean": np.mean(v, 0).tolist(), "sd": np.std(v, 0, ddof=1).tolist() if len(v) > 1 else None,
                              "n_folds": len(v)} for c, v in per_fold.items()}
            curves[vn]["_per_fold_v"] = [list(map(float, r)) for r in per_fold["v"]]
            curves[vn]["_per_fold_i"] = [list(map(float, r)) for r in per_fold["i"]]
        out[col] = {"edges": edges.tolist(), "curves": curves}
    res["bins"] = out


def main():
    root, outp = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    backbone(res)
    if (TMP / "results.json").exists():
        temporal(res)
        bins(res, root)
        trend(res)
        per_video(res, root)
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in res if k != "bins"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
