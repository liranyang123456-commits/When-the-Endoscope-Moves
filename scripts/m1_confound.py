"""Does recognition degrade with camera motion, or with what co-occurs with it? (M1 with RAFT bins)

With RAFT motion quintiles the literature-spec ResNet-50 loses verb AP from the least to the most
moving quintile (results/rn50_448/bins_raft.json). Pooled AP inside a bin also moves with the
bin's label composition (fast camera motion often happens with no instrument in view), so this
script separates the two.

Per RAFT-motion quintile (edges of bins_raft.json), pooled over the 15 test runs (3 seeds x 5 folds):
  ap        mean per-class AP (as rn50_baseline.stage_bins)
  chance    mean per-class prevalence (AP of a random ranking)
  auc       mean per-class ROC-AUC: independent of class prevalence
  ap_inst / auc_inst   the same on frames with at least one instrument
  composition: share of frames with an instrument, share with only the null verb
  sharpness: variance of the Laplacian of the 240-px grey frame inside the endoscope view
  c4: coherent share (one global warp), RAFT Stage A
Two-way tables: AUC by motion quintile inside sharpness tertiles, and inside c4 halves.
Within-video test: per video, verb AUC of the top minus the bottom motion quintile (classes with
positives in both), sign-flip permutation test over videos.

Usage: python m1_confound.py <cholect50_root> <mirror> <stageA_raft_dir> <rn50_448_dir> <out_json>
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data/egomotion/code/src")
from audit_e2e import ap_per_class, load_items  # noqa: E402
from egomotion.ego_estimator import aperture_mask  # noqa: E402

SL = {"verb": slice(0, 10), "inst": slice(10, 16), "trip": slice(16, 116)}
MIN_POS = 20


def auc_per_class(y, s):
    out = np.full(y.shape[1], np.nan)
    for c in range(y.shape[1]):
        t = y[:, c] > 0
        npos, nneg = int(t.sum()), int((~t).sum())
        if npos < MIN_POS or nneg < MIN_POS:
            continue
        r = np.empty(len(t))
        r[np.argsort(s[:, c], kind="mergesort")] = np.arange(1, len(t) + 1)
        out[c] = (r[t].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    return out


def summarize(Y, S, m):
    res = {"n": int(m.sum())}
    for t in SL:
        y, s = Y[t][m], S[t][m]
        if not len(y):
            continue
        keep = y.sum(0) >= MIN_POS
        ap = ap_per_class(y[:, keep], s[:, keep])[1] if keep.any() else np.array([np.nan])
        res[t] = {"ap": float(np.nanmean(ap)), "chance": float(y[:, keep].mean(0).mean()) if keep.any() else None,
                  "auc": float(np.nanmean(auc_per_class(y, s))), "n_classes": int(keep.sum())}
    return res


def sharpness(frames, idx_rows, workers=8):
    cv2.setNumThreads(1)

    def one(r):
        g = cv2.cvtColor(np.asarray(frames[r]), cv2.COLOR_RGB2GRAY)
        m = aperture_mask(g) > 0
        if m.sum() < 500:
            return np.nan
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return float(lap[m].var())
    with ThreadPoolExecutor(workers) as ex:
        return np.array(list(ex.map(one, idx_rows, chunksize=256)))


def perm_test(d, n=20000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float(((np.abs((flips * d).mean(1)) >= obs).sum() + 1) / (n + 1))


def main():
    root, mirror, stageA, rdir, out = (Path(a) for a in sys.argv[1:6])
    runs = json.loads((rdir / "runs.json").read_text())
    items = load_items(root, mirror)
    lab = {(v, int(f)): i for i, (v, f) in enumerate(zip(items["video"], items["frame"]))}
    ego = pd.read_csv(stageA / "ego_metrics_raft.csv").set_index(["video", "frame"])
    edges = np.array(json.loads((rdir / "bins_raft.json").read_text())["edges"])
    L, V, F = [], [], []
    for k in runs:
        f = rdir / f"logits_{k.replace('/', '_')}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "logits" in z.files:                       # rn50_baseline.py (v2 runs): verb | inst | trip, test frames
            lg, vv, ff = z["logits"].astype(np.float32), z["video"].astype(str), z["frame"].astype(int)
        else:                                         # rn50_official.py: all frames; keep this fold's test videos
            from rn50_official import split
            te = np.isin(z["video"].astype(str), split(int(k.split("fold")[1].split("/")[0]))[2])
            lg = np.concatenate([z[c][te].astype(np.float32) for c in ("v", "i", "ivt")], 1)
            vv, ff = z["video"].astype(str)[te], z["frame"].astype(int)[te]
        L.append(lg); V.append(vv); F.append(ff)
    L, V, F = np.concatenate(L), np.concatenate(V), np.concatenate(F)
    ix = ego.index.get_indexer(pd.MultiIndex.from_arrays([V, F]))
    fm = np.where(ix >= 0, ego["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    c4 = np.where(ix >= 0, ego["d_share2"].to_numpy()[np.maximum(ix, 0)], np.nan)
    li = np.array([lab.get((v, f), -1) for v, f in zip(V, F)])
    ok = np.isfinite(fm) & (li >= 0)
    L, V, F, fm, c4, li = L[ok], V[ok], F[ok], fm[ok], c4[ok], li[ok]
    Y = {"verb": np.asarray(items["Yv"])[li], "inst": np.asarray(items["Yi"])[li], "trip": np.asarray(items["Yt"])[li]}
    S = {t: L[:, sl] for t, sl in SL.items()}
    q = np.searchsorted(edges, fm, side="right")
    print(f"predictions {len(L)} ({len(runs)} runs listed), quintile sizes {np.bincount(q).tolist()}", flush=True)
    # sharpness of the classified (current) frame: frames240 row of file index frame-1
    fi = pd.read_csv(mirror / "frames240.index.csv")
    rowmap = {(v, int(f)): int(r) for v, f, r in zip(fi["video"], fi["file_idx"], fi["row"])}
    uniq = sorted(set(zip(V.tolist(), F.tolist())))
    rows = np.array([rowmap.get((v, f - 1), -1) for v, f in uniq])
    frames = np.load(mirror / "frames240.npy", mmap_mode="r")
    sh_u = np.full(len(uniq), np.nan)
    good = rows >= 0
    sh_u[good] = sharpness(frames, rows[good].tolist())
    shmap = dict(zip(uniq, sh_u))
    sh = np.array([shmap[(v, f)] for v, f in zip(V.tolist(), F.tolist())])
    print(f"sharpness computed for {np.isfinite(sh_u).mean():.3f} of frames", flush=True)
    has_inst = Y["inst"].sum(1) > 0
    null_only = (Y["verb"][:, 9] > 0) & (Y["verb"][:, :9].sum(1) == 0)
    no_verb = Y["verb"].sum(1) == 0
    res = {"n": int(len(L)), "edges": edges.tolist(), "by_quintile": []}
    for b in range(5):
        m = q == b
        d = summarize(Y, S, m)
        di = summarize(Y, S, m & has_inst)
        d.update(ap_inst={t: di[t]["ap"] for t in SL if t in di}, auc_inst={t: di[t]["auc"] for t in SL if t in di},
                 share_instrument=float(has_inst[m].mean()), share_null_verb_only=float(null_only[m].mean()),
                 share_no_verb=float(no_verb[m].mean()), flow_med=float(np.median(fm[m])),
                 sharpness_median=float(np.nanmedian(sh[m])), c4_median=float(np.nanmedian(c4[m])))
        res["by_quintile"].append(d)
        print(f"Q{b + 1}: flow {d['flow_med']:.1f} | verb AP {d['verb']['ap']:.3f} chance {d['verb']['chance']:.3f} "
              f"AUC {d['verb']['auc']:.3f} | inst AP {d['inst']['ap']:.3f} AUC {d['inst']['auc']:.3f} | "
              f"inst-present verb AUC {d['auc_inst']['verb']:.3f} | share inst {d['share_instrument']:.2f} "
              f"null-only {d['share_null_verb_only']:.2f} | sharp {d['sharpness_median']:.0f} c4 {d['c4_median']:.2f}",
              flush=True)
    # two-way: motion quintile x sharpness tertile, motion quintile x c4 half
    st = np.nanquantile(sh, [1 / 3, 2 / 3])
    sb = np.where(np.isfinite(sh), np.searchsorted(st, sh, side="right"), -1)
    res["sharpness_tertile_edges"] = st.tolist()
    res["auc_by_quintile_within_sharpness"] = {
        t: [[summarize(Y, S, (q == b) & (sb == k)).get(t, {}).get("auc") for b in range(5)] for k in range(3)]
        for t in ("verb", "inst")}
    res["auc_by_sharpness_within_quintile"] = {
        t: [[summarize(Y, S, (q == b) & (sb == k)).get(t, {}).get("auc") for k in range(3)] for b in range(5)]
        for t in ("verb", "inst")}
    cmed = float(np.nanmedian(c4))
    ch = np.where(np.isfinite(c4), (c4 >= cmed).astype(int), -1)
    res["c4_median_split"] = cmed
    res["auc_by_quintile_within_c4_half"] = {
        t: [[summarize(Y, S, (q == b) & (ch == k)).get(t, {}).get("auc") for b in range(5)] for k in range(2)]
        for t in ("verb", "inst")}
    for t in ("verb", "inst"):
        print(t, "AUC by motion quintile within sharpness tertiles (low->high sharpness):",
              [[None if x is None else round(x, 3) for x in r] for r in res["auc_by_quintile_within_sharpness"][t]])
        print(t, "AUC by motion quintile within c4 halves (incoherent, coherent):",
              [[None if x is None else round(x, 3) for x in r] for r in res["auc_by_quintile_within_c4_half"][t]])
    # within video: top vs bottom motion quintile
    wv = {}
    for t in ("verb", "inst"):
        diffs = []
        for v in np.unique(V):
            mv = V == v
            lo, hi = mv & (q == 0), mv & (q == 4)
            if lo.sum() < 50 or hi.sum() < 50:
                continue
            a_lo, a_hi = auc_per_class(Y[t][lo], S[t][lo]), auc_per_class(Y[t][hi], S[t][hi])
            both = np.isfinite(a_lo) & np.isfinite(a_hi)
            if both.any():
                diffs.append(float(np.mean(a_hi[both] - a_lo[both])))
        wv[t] = {"n_videos": len(diffs), "mean_diff_top_minus_bottom": float(np.mean(diffs)) if diffs else None,
                 "videos_worse": int(np.sum(np.array(diffs) < 0)), "p_perm": perm_test(diffs) if diffs else None}
        print(t, "within-video AUC top-bottom quintile:", wv[t], flush=True)
    res["within_video"] = wv
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
