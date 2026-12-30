"""Offline analysis of the P1-v2 per-pair evaluation arrays.

p1v2.py scores every geometric estimator with fallback to the IDENTITY warp
when its quality gate fails. That penalises an estimator not for being wrong
but for being unavailable, which matters for the oracle-stillness fit: it is
the most accurate estimator wherever it succeeds, and it succeeds less and
less often as the still set shrinks. This script makes the fallbacks explicit:

  ->identity   error = fit error where the gate passes, identity error elsewhere
  ->blind      error = fit error where the gate passes, blind-RANSAC error
               (itself with identity fallback) elsewhere

and adds what the online report lacks: cluster-bootstrap 95% CIs over base
configurations (one cluster = the four renderings of one configuration) and
paired differences between estimators on the same pairs.

Usage: python p1_v2_analysis.py <p1v2_eval.npz> [tag]
Output: <same dir>/p1v2_analysis<tag>.json and a printed report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ALPHAS = (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.0)
LEVELS = (1, 2, 3, 4)
LAYOUTS = ("central", "annular", "scattered", "band")
DEFORMS = ("breathing", "pulsation", "bulge")
N_RENDER = 4                      # renderings (seeds) per base configuration
N_BOOT = 4000


def fb(err, ok, disp):
    """Error with identity fallback."""
    return np.where(ok, np.nan_to_num(err, nan=0.0), disp)


def hybrid(err_a, ok_a, err_b, ok_b, disp):
    """Error of estimator a where its gate passes, else of estimator b (with
    identity fallback): stillness is used only where it has enough support."""
    return np.where(ok_a, np.nan_to_num(err_a, nan=0.0), fb(err_b, ok_b, disp))


def cluster_sums(v, idx):
    c = idx // N_RENDER
    order = np.argsort(c, kind="stable")
    c, idx = c[order], idx[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    return np.add.reduceat(v[idx], starts)


def contrast(num, den, idx, n_boot=N_BOOT, seed=0):
    """sum(num)/sum(den) over the pairs idx, with a cluster-bootstrap 95% CI."""
    a, b = cluster_sums(num, idx), cluster_sums(den, idx)
    pick = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    s = a[pick].sum(1) / np.maximum(b[pick].sum(1), 1e-9)
    return [float(a.sum() / b.sum()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def skill_ci(e, disp, idx):
    v, lo, hi = contrast(e, disp, idx)
    return [1.0 - hi, 1.0 - v, 1.0 - lo]          # [lo, value, hi]


def diff_ci(e_a, e_b, disp, idx):
    """CI of skill(a) - skill(b) on the same pairs."""
    v, lo, hi = contrast(e_a - e_b, disp, idx)
    return [-v, -hi, -lo]                          # [value, lo, hi]


def summarise(e, ok, idx, disp):
    """Skill (identity fallback convention), gate pass rate, error on accepted fits."""
    d = disp[idx]
    r = {"skill": float(1.0 - e[idx].mean() / d.mean())}
    if ok is None:
        r["err_ok"] = float(e[idx].mean())
    else:
        acc = ok[idx]
        r["ok_rate"] = float(acc.mean())
        r["err_ok"] = float(np.mean(e[idx][acc])) if acc.any() else None
    return r


def main(path: Path, tag: str = ""):
    z = np.load(path)
    META, DISP = z["META"], z["DISP"].astype(np.float64)
    N = len(DISP)
    names = [k[:-5] for k in z.files if k.endswith("__err")]
    err = {k: np.nan_to_num(z[k + "__err"].astype(np.float64), nan=0.0) for k in names}
    ok = {k: (z[k + "__ok"].astype(bool) if k + "__ok" in z.files else None) for k in names}
    raw = {k: (err[k], ok[k]) for k in names}
    all_ok = np.ones(N, bool)
    # fallback variants of the geometric estimators
    est = {"blind RANSAC": (fb(err["ransac_blind"], ok["ransac_blind"], DISP), ok["ransac_blind"])}
    for k in sorted(names):
        if not k.startswith("ransac_") or k == "ransac_blind":
            continue
        lab = k.replace("ransac_", "")
        lab = "oracle R" if lab == "oracle" else lab
        est[lab + " -> identity"] = (fb(err[k], ok[k], DISP), ok[k])
        est[lab + " -> blind"] = (hybrid(err[k], ok[k], err["ransac_blind"], ok["ransac_blind"], DISP), all_ok)
    for k in sorted(names):
        if k.startswith("learned_") and "seedstd" not in k and not k.endswith("_still"):
            est["learned " + k.replace("learned_", "")] = (err[k], None)
    ref = [n_ for n_ in est if n_.startswith(("blind RANSAC", "oracle R", "gate_full_s0 -> identity",
                                               "gate_full_s0 -> blind", "learned ego", "learned full", "learned guided"))]
    res = {"n": int(N), "by_alpha": {}, "overall": {}}
    groups = [("overall", np.arange(N))] + [(f"{ALPHAS[a]:g}", np.where(META[:, 0] == a)[0]) for a in range(len(ALPHAS))]
    for gname, idx in groups:
        row = {"n": int(len(idx)), "true_disp": float(DISP[idx].mean()), "est": {}}
        for name, (e, o) in est.items():
            if name in ref:
                row["est"][name] = summarise(e, o, idx, DISP)
        for name in ("blind RANSAC", "oracle R -> blind", "learned ego", "learned full"):
            if name in row["est"]:
                row["est"][name]["skill_ci"] = skill_ci(est[name][0], DISP, idx)
        for a, b in (("learned ego", "blind RANSAC"), ("oracle R -> blind", "blind RANSAC"),
                     ("learned ego", "oracle R -> blind"), ("oracle R -> identity", "blind RANSAC")):
            key = f"{a}  MINUS  {b}"
            row["est"][key] = {"skill_diff": diff_ci(est[a][0], est[b][0], DISP, idx)}
        if gname == "overall":
            res["overall"] = row
        else:
            res["by_alpha"][gname] = row
    # secondary axes: skill of the three reference estimators
    axes = {"level": (1, LEVELS), "deform": (3, DEFORMS), "layout": (4, LAYOUTS)}
    res["by_axis"] = {}
    for aname, (col, vals) in axes.items():
        res["by_axis"][aname] = {}
        for v, lab in (list(zip(vals, vals)) if aname == "level" else list(enumerate(vals))):
            idx = np.where(META[:, col] == v)[0]
            res["by_axis"][aname][str(lab)] = {"true_disp": float(DISP[idx].mean()), **{
                n_: float(1 - est[n_][0][idx].mean() / DISP[idx].mean())
                for n_ in ("blind RANSAC", "oracle R -> blind", "learned ego")}}
    # where the oracle-stillness fit fails
    sf = z["STILLFRAC"]
    fails = ~ok["ransac_oracle"]
    of = {"n_fail": int(fails.sum()),
          "still_frac_fail": float(sf[fails].mean()) if fails.any() else None,
          "still_frac_ok": float(sf[~fails].mean()) if (~fails).any() else None}
    for a in (2, 3, 4, 5):
        m = META[:, 0] == a
        of[f"alpha{ALPHAS[a]:g}_ok_by_layout"] = {LAYOUTS[l]: float(ok["ransac_oracle"][m & (META[:, 4] == l)].mean())
                                                 for l in range(4)}
    res["oracle_fail"] = of
    out = path.with_name(f"p1v2_analysis{tag}.json")
    out.write_text(json.dumps(res, indent=1))

    # ---------------------------------------------------------------- report
    print(f"\n=== P1 v2 identifiability{tag}: skill = 1 - err/err_identity, n = {N} ===")
    show = ["blind RANSAC", "oracle R -> identity", "oracle R -> blind", "gate_full_s0 -> identity",
            "gate_full_s0 -> blind", "learned ego", "learned full", "learned guided"]
    print(f"{'alpha':>6} {'true':>5} | " + " | ".join(f"{s[:24]:>24}" for s in show))
    for g, row in list(res["by_alpha"].items()) + [("all", res["overall"])]:
        cells = []
        for s in show:
            e = row["est"].get(s)
            if e is None:
                cells.append(f"{'-':>24}")
                continue
            err_ok = f"{e['err_ok']:.1f}px" if e.get("err_ok") is not None else "  -  "
            cells.append((f"{e['skill']:.3f} ok{e['ok_rate']:.2f} {err_ok}" if "ok_rate" in e
                          else f"{e['skill']:.3f} all {err_ok}").rjust(24))
        print(f"{g:>6} {row['true_disp']:5.1f} | " + " | ".join(cells))
    print("\n95% cluster-bootstrap CIs of the skill, and paired skill differences [lo, hi]:")
    for g, row in res["by_alpha"].items():
        parts = [f"{s.split(' ->')[0][:12]}:{row['est'][s]['skill_ci'][1]:.3f}[{row['est'][s]['skill_ci'][0]:.3f},{row['est'][s]['skill_ci'][2]:.3f}]"
                 for s in ("blind RANSAC", "oracle R -> blind", "learned ego")]
        for k, v in row["est"].items():
            if "MINUS" in k:
                d = v["skill_diff"]
                parts.append(f"{k.replace('  MINUS  ', '-')}:{d[0]:+.3f}[{d[1]:+.3f},{d[2]:+.3f}]")
        print(f"  a={g:>4}: " + " | ".join(parts))
    for aname, d in res["by_axis"].items():
        print(f"skill by {aname}: " + "  ".join(f"{k}: blind {v['blind RANSAC']:.3f} oracle->blind {v['oracle R -> blind']:.3f} learned {v['learned ego']:.3f} (true {v['true_disp']:.1f})" for k, v in d.items()))
    print("oracle pass rate by layout:", json.dumps({k: v for k, v in of.items() if k.endswith("by_layout")}))
    print("oracle failures:", json.dumps(of))
    print(f"wrote {out}")


if __name__ == "__main__":
    p = Path(sys.argv[1])
    main(p, sys.argv[2] if len(sys.argv) > 2 else "")
