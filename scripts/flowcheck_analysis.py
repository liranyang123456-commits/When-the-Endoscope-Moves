"""Summarise the Farneback-vs-RAFT check (flow_check.py outputs).

Usage: python flowcheck_analysis.py <flowcheck_dir> <out_json>
  CholecT50 (flowcheck_cholect50.csv): the Table-1 statistics under each flow
    method on the same random pairs, method agreement, and how well the
    Farneback motion quintiles (used for every motion-stratified analysis)
    sort pairs by RAFT motion.
  StereoMIS (flowcheck_stereomis_pairs.csv): per frame gap, each method's
    median flow against the kinematic camera displacement, and c4 per method.
Methods: fb (Farneback at 240-px work height, the paper's), raft (RAFT-large at
240 px), raft480 (RAFT-large at 480 px, downsampled to the 240 lattice).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M = ("fb", "raft", "raft480")


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"median": float(np.median(x)), "p25": float(np.percentile(x, 25)), "p75": float(np.percentile(x, 75)),
            "p90": float(np.percentile(x, 90)), "p99": float(np.percentile(x, 99)), "n": int(len(x))} if len(x) else None


def rho(a, b):
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    m = a.notna() & b.notna()
    return float(np.corrcoef(a[m].rank(), b[m].rank())[0, 1]) if m.sum() > 5 else None


def table1(d: pd.DataFrame, m: str) -> dict:
    f = d[f"{m}_flow_med"]
    return {"flow_med": q(f), "share_flow_gt20": float((f > 20).mean()),
            "c4": q(d[f"{m}_c4"]), "share_c4_ge_0.5": float((d[f"{m}_c4"] >= 0.5).mean()),
            "share_c4_ge_0.8": float((d[f"{m}_c4"] >= 0.8).mean()),
            "c2": q(d[f"{m}_c2"]), "share_c2_ge_0.5": float((d[f"{m}_c2"] >= 0.5).mean()), "c6": q(d[f"{m}_c6"]),
            "static2": q(d[f"{m}_static2"]), "share_static_majority": float((d[f"{m}_static2"] >= 0.5).mean()),
            "res_med": q(d[f"{m}_res_med"]), "fit_corner_disp": q(d[f"{m}_disp"])}


def cholect(d: pd.DataFrame) -> dict:
    d = d[np.isfinite(d["fb_flow_med"]) & np.isfinite(d["raft_flow_med"])]
    out = {"n_pairs": int(len(d)), "videos": int(d["video"].nunique()),
           "sanity_fb_equals_stageA": {"median_abs_diff_flow": float(np.median(np.abs(d["fb_flow_med"] - d["stageA_flow_med"]))),
                                       "median_abs_diff_c4": float(np.median(np.abs(d["fb_c4"] - d["stageA_c4"])))},
           "table1": {m: table1(d, m) for m in M}}
    r = d["raft_flow_med"] / d["fb_flow_med"].clip(lower=1e-3)
    out["agreement"] = {"spearman_flow_fb_raft": rho(d["fb_flow_med"], d["raft_flow_med"]),
                        "spearman_flow_raft_raft480": rho(d["raft_flow_med"], d["raft480_flow_med"]),
                        "ratio_raft_over_fb": q(r), "share_raft_gt_2x_fb": float((r > 2).mean()),
                        "share_raft_lt_half_fb": float((r < 0.5).mean()),
                        "spearman_c4_fb_raft": rho(d["fb_c4"], d["raft_c4"]),
                        "median_c4_raft_minus_fb": float(np.median(d["raft_c4"] - d["fb_c4"]))}
    # do Farneback motion quintiles sort pairs by (RAFT) motion?
    eq = np.quantile(d["stageA_flow_med"], [0.2, 0.4, 0.6, 0.8])
    b_fb = np.searchsorted(eq, d["stageA_flow_med"], side="right")
    er = np.quantile(d["raft_flow_med"], [0.2, 0.4, 0.6, 0.8])
    b_r = np.searchsorted(er, d["raft_flow_med"], side="right")
    conf = pd.crosstab(b_fb, b_r).reindex(index=range(5), columns=range(5), fill_value=0)
    out["quintiles"] = {"raft_median_flow_by_fb_quintile": [float(d["raft_flow_med"][b_fb == k].median()) for k in range(5)],
                        "fb_median_flow_by_fb_quintile": [float(d["fb_flow_med"][b_fb == k].median()) for k in range(5)],
                        "same_quintile_share": float((b_fb == b_r).mean()), "confusion_fb_rows_raft_cols": conf.values.tolist()}
    # where does Farneback fail? by RAFT motion band
    bands = {}
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 80), (80, 1e9)):
        b = d[(d["raft_flow_med"] >= lo) & (d["raft_flow_med"] < hi)]
        if len(b):
            bands[f"{lo:g}-{hi:g}"] = {"n": int(len(b)), "share": float(len(b) / len(d)),
                                       "fb_flow_med": float(b["fb_flow_med"].median()), "raft_flow_med": float(b["raft_flow_med"].median()),
                                       "fb_c4": float(b["fb_c4"].median()), "raft_c4": float(b["raft_c4"].median())}
    out["by_raft_motion"] = bands
    return out


def stereomis(d: pd.DataFrame) -> dict:
    out = {}
    d = d[d["spike"] == 0]
    for g, s in d.groupby("gap"):
        s = s[np.isfinite(s["kin_cam_med"])]
        row = {"n": int(len(s)), "kin_cam_med": q(s["kin_cam_med"])}
        for m in [m for m in M if f"{m}_flow_med" in s.columns]:
            row[m] = {"flow_med": q(s[f"{m}_flow_med"]), "spearman_with_kinematic": rho(s[f"{m}_flow_med"], s["kin_cam_med"]),
                      "median_ratio_to_kinematic": float(np.median(s[f"{m}_flow_med"] / s["kin_cam_med"].clip(lower=0.5))),
                      "c4": q(s[f"{m}_c4"]), "share_c4_ge_0.5": float((s[f"{m}_c4"] >= 0.5).mean())}
        mv = s[s["kin_cam_med"] >= 7]
        row["moving_ge7px"] = {"n": int(len(mv)), **{m: {"c4": float(mv[f"{m}_c4"].median()) if len(mv) else None,
                                                          "flow_med": float(mv[f"{m}_flow_med"].median()) if len(mv) else None}
                                                      for m in M if f"{m}_flow_med" in mv.columns}}
        out[str(int(g))] = row
    return out


def main():
    fdir, outp = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    if (fdir / "flowcheck_cholect50.csv").exists():
        res["cholect50"] = cholect(pd.read_csv(fdir / "flowcheck_cholect50.csv"))
    if (fdir / "flowcheck_stereomis_pairs.csv").exists():
        res["stereomis"] = stereomis(pd.read_csv(fdir / "flowcheck_stereomis_pairs.csv"))
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:8000])


if __name__ == "__main__":
    main()
