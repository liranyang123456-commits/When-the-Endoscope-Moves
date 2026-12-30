"""Camera part or scene part? Instrument errors against the two components of the RAFT motion of a pair.

For the pair ending on each frame (RAFT Stage A): d_disp = corner displacement of the fitted global warp (the
camera part, when the camera dominates; Sec. stereomis), res_med = median residual flow after removing that
warp (instrument and tissue motion, parallax). Single-frame ResNet-50, official protocol, test predictions of all
folds and seeds. Reports instrument ROC-AUC by quintile of each component, and on the 3x3 grid of their tertiles,
plus the within-video top-vs-bottom-quintile test for each component.

Usage: python m1_decompose.py <cholect50_root> <mirror> <stageA_raft_dir> <official_rn50_dir> <out_json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_e2e import load_items  # noqa: E402
from m1_confound import auc_per_class, perm_test  # noqa: E402
from rn50_official import split  # noqa: E402


def within_video(V, Y, S, q):
    diffs = []
    for v in np.unique(V):
        mv = V == v
        lo, hi = mv & (q == 0), mv & (q == q.max())
        if lo.sum() < 50 or hi.sum() < 50:
            continue
        a, b = auc_per_class(Y[lo], S[lo]), auc_per_class(Y[hi], S[hi])
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any():
            diffs.append(float(np.mean(b[ok] - a[ok])))
    return {"n_videos": len(diffs), "mean_diff_top_minus_bottom": float(np.mean(diffs)),
            "videos_worse": int(np.sum(np.array(diffs) < 0)), "p_perm": perm_test(diffs)}


def main():
    root, mirror, stageA, od, out = (Path(a) for a in sys.argv[1:6])
    runs = json.loads((od / "runs.json").read_text())
    items = load_items(root, mirror)
    lab = {(v, int(f)): i for i, (v, f) in enumerate(zip(items["video"], items["frame"]))}
    Yall = np.asarray(items["Yi"])
    ego = pd.read_csv(stageA / "ego_metrics_raft.csv").set_index(["video", "frame"])
    L, V, F = [], [], []
    for k in runs:
        f = od / f"logits_{k.replace('/', '_')}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        te = np.isin(z["video"].astype(str), split(int(k.split("fold")[1].split("/")[0]))[2])
        L.append(z["i"][te].astype(np.float32)); V.append(z["video"].astype(str)[te]); F.append(z["frame"].astype(int)[te])
    S, V, F = np.concatenate(L), np.concatenate(V), np.concatenate(F)
    ix = ego.index.get_indexer(pd.MultiIndex.from_arrays([V, F]))
    get = lambda c: np.where(ix >= 0, ego[c].to_numpy()[np.maximum(ix, 0)], np.nan)
    fm, dd, rm = get("flow_med"), get("d_disp"), get("res_med")
    li = np.array([lab.get((v, f), -1) for v, f in zip(V, F)])
    ok = np.isfinite(fm) & np.isfinite(dd) & np.isfinite(rm) & (li >= 0)
    S, V, fm, dd, rm, Y = S[ok], V[ok], fm[ok], dd[ok], rm[ok], Yall[li[ok]]
    res = {"n": int(len(S)), "spearman_ddisp_res": float(pd.Series(dd).rank().corr(pd.Series(rm).rank())),
           "spearman_ddisp_flow": float(pd.Series(dd).rank().corr(pd.Series(fm).rank())),
           "spearman_res_flow": float(pd.Series(rm).rank().corr(pd.Series(fm).rank()))}
    print({k: round(v, 3) for k, v in res.items() if k != "n"}, flush=True)
    for name, x in (("flow_med", fm), ("d_disp", dd), ("res_med", rm)):
        e = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
        q = np.searchsorted(e, x, side="right")
        aucs = [float(np.nanmean(auc_per_class(Y[q == b], S[q == b]))) for b in range(5)]
        res[name] = {"edges": e.tolist(), "auc_by_quintile": aucs, "within_video": within_video(V, Y, S, q)}
        print(f"{name:9s} edges {np.round(e, 1).tolist()} AUC {np.round(aucs, 3).tolist()} within {res[name]['within_video']}",
              flush=True)
    t1, t2 = np.quantile(dd, [1 / 3, 2 / 3]), np.quantile(rm, [1 / 3, 2 / 3])
    a, b = np.searchsorted(t1, dd, side="right"), np.searchsorted(t2, rm, side="right")
    grid = [[float(np.nanmean(auc_per_class(Y[(a == i) & (b == j)], S[(a == i) & (b == j)]))) for j in range(3)]
            for i in range(3)]
    cnt = [[int(((a == i) & (b == j)).sum()) for j in range(3)] for i in range(3)]
    res["grid_ddisp_rows_res_cols"] = {"auc": grid, "n": cnt, "ddisp_tertiles": t1.tolist(), "res_tertiles": t2.tolist()}
    print("AUC grid (rows: warp displacement tertile low->high; cols: residual tertile low->high)")
    for i in range(3):
        print("  ", [round(x, 3) for x in grid[i]], cnt[i])
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
