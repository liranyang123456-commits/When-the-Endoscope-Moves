"""Stage A v2 analysis: pervasiveness, global-motion coherence, heterogeneity,
failure modes. Also writes calib.json (camera levels for the simulator).

Usage: python stageA_v2_analysis.py <cholect50_root> <stageA_v2_dir>
Writes <dir>/stageA_v2.json and <dir>/calib.json; prints a report.
All displacements in px at 480-px image height.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, D = Path(sys.argv[1]), Path(sys.argv[2])
import os
df = pd.read_csv(D / os.environ.get("EGO_CSV", "ego_metrics_v2.csv"))   # EGO_CSV=ego_metrics_raft_full.csv for RAFT
PS = (5, 25, 50, 75, 90, 95, 99)
H_REF = 480.0


def fin(x) -> np.ndarray:
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def qs(x) -> dict:
    x = fin(x)
    if len(x) == 0:
        return {"n": 0}
    out = {f"p{p}": float(np.percentile(x, p)) for p in PS}
    out.update(mean=float(x.mean()), n=int(len(x)))
    return out


def fracs(x, ts) -> dict:
    x = fin(x)
    return {f"gt_{t}": float((x > t).mean()) if len(x) else np.nan for t in ts}


groups = {v: g.index.to_numpy() for v, g in df.groupby("video")}
VIDS = np.array(list(groups))
ALL = df.index.to_numpy()


def boot(stat, B: int = 1000) -> list[float]:
    """Cluster (video) bootstrap 95% CI of stat(df_subset)."""
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[v] for v in rng.choice(VIDS, len(VIDS))])
        vals.append(stat(df.loc[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def icc1(x: np.ndarray, grp: np.ndarray) -> float:
    """One-way random-effects ICC(1): between-video share of the variance.

    Non-finite values are dropped first. (Until 2026-12-15 they were kept: one
    NaN made the grand mean NaN, pandas' sum then skipped every term of the
    between-group sum of squares, and the function returned -1/(n0-1)
    whatever the data; the reported "ICC ~ 0" was that artefact.)
    """
    x = np.log1p(np.clip(np.asarray(x, float), 0, 200))
    m = np.isfinite(x)
    x, grp = x[m], np.asarray(grp)[m]
    df_ = pd.DataFrame({"x": x, "g": grp})
    gs = df_.groupby("g")["x"]
    k, n = gs.ngroups, len(df_)
    n0 = (n - (gs.size() ** 2).sum() / n) / (k - 1)
    msb = (gs.size() * (gs.mean() - x.mean()) ** 2).sum() / (k - 1)
    msw = ((df_["x"] - gs.transform("mean")) ** 2).sum() / (n - k)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


res: dict = {"n_pairs": int(len(df)), "n_videos": int(df.video.nunique())}
has_view = df.valid_frac > 0.05
inst = df.n_inst > 0

# ---- coverage -----------------------------------------------------------------
res["coverage"] = {
    "pairs_with_usable_view": float(has_view.mean()),
    "sparse_ok": float((df.s_ok == 1).mean()),
    "sparse_fail_few_tracks(<20)": float(((df.s_ok == 0) & (df.s_n < 20)).mean()),
    "sparse_fail_low_inlier": float(((df.s_ok == 0) & (df.s_n >= 20)).mean()),
    "dense_tight_support(>=0.5)": float((df.d_inl >= 0.5).mean()),
    "dense_loose_support(>=0.5)": float((df.L_inl >= 0.5).mean()),
    "frames_with_instrument": float(inst.mean()),
    "black_frac>0.4": float((df.black_frac > 0.4).mean()),
}

# ---- how much does the image move ---------------------------------------------
fm = df.flow_med[has_view]
res["motion"] = {
    "flow_med_all": qs(fm), "flow_p90_all": qs(df.flow_p90[has_view]),
    "flow_med_gt": {**fracs(fm, (10, 20, 50)), "ci_gt_20": boot(lambda d: (d.flow_med > 20).mean())},
    "flow_med_with_instrument": qs(df.flow_med[has_view & inst]),
    "flow_med_without_instrument": qs(df.flow_med[has_view & ~inst]),
    "ci_median_flow_med": boot(lambda d: d.flow_med.median()),
}

# ---- is there ONE global camera motion? ---------------------------------------
sh = df.d_share2[has_view]
res["coherence"] = {
    "share_within_2px": qs(df.d_share1[has_view]),
    "share_within_4px": qs(sh), "share_within_6px": qs(df.d_share3[has_view]),
    "share4_ge_0.5": float((sh >= 0.5).mean()), "share4_ge_0.3": float((sh >= 0.3).mean()),
    "share4_ge_0.8": float((sh >= 0.8).mean()),
    "ci_share4_ge_0.5": boot(lambda d: (d.d_share2[d.valid_frac > 0.05] >= 0.5).mean()),
    "ci_median_share4": boot(lambda d: d.d_share2[d.valid_frac > 0.05].median()),
    "static_share(<2px)": qs(df.static_share[has_view]),
    "static_ge_0.5": float((df.static_share[has_view] >= 0.5).mean()),
    "static_ge_0.8": float((df.static_share[has_view] >= 0.8).mean()),
    "residual_med_after_comp": qs(df.res_med[has_view]),
    "by_instrument": {
        "share4_with_instrument": qs(df.d_share2[has_view & inst]),
        "share4_without_instrument": qs(df.d_share2[has_view & ~inst]),
        "share4_ge_0.5_with_instrument": float((df.d_share2[has_view & inst] >= 0.5).mean()),
    },
}

# ---- what the classical sparse pipeline reports --------------------------------
sup_s = df.s_ok == 1
res["sparse"] = {
    "corner_disp_when_ok": qs(df.s_disp[sup_s]),
    "mean_disp_when_ok": qs(df.s_mdisp[sup_s]),
    "inlier_ratio_all": qs(df.s_inl[df.s_n >= 20]),
    "n_tracks": qs(df.s_n),
    "disp_gt_20_when_ok": float((df.s_disp[sup_s] > 20).mean()),
}
supL = df.L_inl >= 0.5
res["dominant_fit"] = {
    "inlier_share_when_supported": qs(df.L_inl[supL]),
    "mean_disp_when_supported": qs(df.L_mdisp[supL]),
    "disp_gt": {**fracs(df.L_mdisp[supL], (10, 20, 50)),
                "ci_gt_20": boot(lambda d: (d.L_mdisp[d.L_inl >= 0.5] > 20).mean())},
}

# ---- heterogeneity across videos ----------------------------------------------
res["heterogeneity"] = {
    "per_video_median_flow_med": qs(df[has_view].groupby("video").flow_med.median()),
    "per_video_median_share4": qs(df[has_view].groupby("video").d_share2.median()),
    "icc_flow_med": icc1(df.flow_med[has_view].to_numpy(), df.video[has_view].to_numpy()),
    "icc_share4": icc1(df.d_share2[has_view].to_numpy(), df.video[has_view].to_numpy()),
    "icc_log_share4": icc1(np.exp(df.d_share2[has_view].to_numpy()) - 1,
                           df.video[has_view].to_numpy()),
}

# ---- camera motion vs action ---------------------------------------------------
act = df.n_triplets > 0
res["action"] = {
    "flow_med_with_triplet": qs(df.flow_med[has_view & act]),
    "flow_med_without_triplet": qs(df.flow_med[has_view & ~act]),
    "share4_with_triplet": qs(df.d_share2[has_view & act]),
    "share4_without_triplet": qs(df.d_share2[has_view & ~act]),
}
verbs = [l.split(maxsplit=1)[1] for l in (ROOT / "dict" / "verb.txt").read_text().splitlines()]
rows = []
for vid, g in df[has_view].groupby("video"):
    lf = ROOT / "verb" / f"{vid}.txt"
    if not lf.exists():
        continue
    ids = {}
    for line in lf.read_text().splitlines():
        parts = [int(x) for x in line.split()]
        ids[parts[0]] = parts[1:]
    vv = g.frame.map(lambda f: ids.get(f, []))
    for i, vlist in zip(g.index, vv):
        for v in vlist:
            rows.append((verbs[v - 1], g.at[i, "flow_med"], g.at[i, "d_share2"]))
vd = pd.DataFrame(rows, columns=["verb", "flow_med", "share4"])
agg = vd.groupby("verb").agg(n=("flow_med", "size"), flow_med=("flow_med", "median"),
                             share4=("share4", "median"))
res["per_verb"] = json.loads(agg.round(3).to_json(orient="index"))

# ---- calibration for the simulator ---------------------------------------------
cal = df[has_view & inst & np.isfinite(df.flow_med)]
med = float(cal.flow_med.median())
q = {p: float(np.percentile(cal.flow_med, p)) for p in (25, 75, 90, 99)}
sig = float(np.clip(np.log(q[75] / q[25]) / (2 * 0.6745), 0.2, 1.0))
sup_t = df[(df.d_inl >= 0.5) & (df.d_mdisp > 2)]
rot_pp = float((sup_t.d_rot.abs() * sup_t.d_mdisp).sum() / (sup_t.d_mdisp ** 2).sum()) if len(sup_t) else 0.02
z_pp = float((sup_t.d_zoom.abs() * sup_t.d_mdisp).sum() / (sup_t.d_mdisp ** 2).sum()) if len(sup_t) else 0.0015
calib = {
    "median_step_px_sim": med * 240 / H_REF,
    "level_scale": {"1": q[25] / med, "2": 1.0, "3": q[90] / med, "4": q[99] / med},
    "log_sigma": sig,
    "rot_deg_per_px": rot_pp, "logz_per_px": z_pp,
    "source": "per-pair median apparent motion (dense flow, endoscope view) on frames "
              "with an instrument in view; px converted to 240-px image height",
    "real_share4_quantiles": qs(df.d_share2[has_view & inst]),
}
(D / "calib.json").write_text(json.dumps(calib, indent=1))
res["calibration"] = calib

(D / "stageA_v2.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
