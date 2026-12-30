"""Summarize cholec80_align.py: photometric registration of 1-s windows at five step rates.

Per rate n (25, 12, 5, 2, 1 steps per second; n = 1 is the direct 1-s fit) and pooled over windows:
  ratio    median of res_n / res_id (residual after the chained warp over residual with no warp)
  beats_id share of windows with res_n < res_id
  beats_1  share of windows with res_n < res_1 (chained vs. direct 1-s fit)
  ok       share of accepted steps; idpass: share of steps on which the identity passes the same gate.
Strata: tertiles of res_id (how much the image changes in 1 s without any warp; independent of
every estimator). 95% CIs: percentile bootstrap over videos (2000 draws, seed 0).

Usage: python -I scripts/cholec80_align_summary.py <align_dir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

RATES = (25, 12, 5, 2, 1)


def stats(V, sel=None):
    def cat(k):
        return np.concatenate([v[k] if sel is None else v[k][sel(v)] for v in V])
    rid, r1 = cat("res_id"), cat("res_1")
    out = {"n": int(np.isfinite(rid).sum())}
    for n in RATES:
        r = cat(f"res_{n}")
        m = np.isfinite(r) & np.isfinite(rid) & np.isfinite(r1) & (rid > 0)
        out[n] = {"ratio": float(np.median(r[m] / rid[m])), "beats_id": float(np.mean(r[m] < rid[m])),
                  "beats_1": float(np.mean(r[m] < r1[m])), "ok": float(np.nanmean(cat(f"ok_{n}"))),
                  "idpass": float(np.nanmean(cat(f"idpass_{n}"))) if f"idpass_{n}" in V[0] else None}
    return out


def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    V = [dict(np.load(p), name=p.stem) for p in sorted(d.glob("VID*.npz"))]
    allr = np.concatenate([v["res_id"] for v in V])
    q = np.nanpercentile(allr, [100 / 3, 200 / 3])
    res = {"n_videos": len(V), "all_seek_exact": all(bool(v["seek_exact"]) for v in V),
           "tertiles_res_id": q.tolist(), "overall": stats(V)}
    bins = {"low": (-np.inf, q[0]), "mid": (q[0], q[1]), "high": (q[1], np.inf)}
    res["by_res_id"] = {b: stats(V, lambda v, lo=lo, hi=hi: (v["res_id"] >= lo) & (v["res_id"] < hi))
                        for b, (lo, hi) in bins.items()}
    rng = np.random.default_rng(0)
    idx = np.arange(len(V))
    keys = [("overall", None)] + [(b, lambda v, lo=lo, hi=hi: (v["res_id"] >= lo) & (v["res_id"] < hi))
                                  for b, (lo, hi) in bins.items()]
    ci = {k: {n: {"ratio": [], "beats_1": []} for n in RATES} for k, _ in keys}
    for _ in range(int(__import__("os").environ.get("NBOOT", 2000))):
        Vb = [V[i] for i in rng.choice(idx, len(idx))]
        for k, sel in keys:
            s = stats(Vb, sel)
            for n in RATES:
                ci[k][n]["ratio"].append(s[n]["ratio"])
                ci[k][n]["beats_1"].append(s[n]["beats_1"])
    res["ci95"] = {k: {n: {m: np.percentile(x, [2.5, 97.5]).tolist() for m, x in c.items()} for n, c in cc.items()}
                   for k, cc in ci.items()}
    per = {v["name"]: float(np.nanmedian(v["res_25"] / v["res_id"]) < np.nanmedian(v["res_1"] / v["res_id"])) for v in V}
    res["videos_25_better_than_1"] = int(sum(per.values()))
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"{res['n_videos']} videos, {res['overall']['n']} windows, seek_exact={res['all_seek_exact']}, "
          f"res_id tertiles {np.round(q, 2).tolist()}")
    for k in ["overall", "low", "mid", "high"]:
        s = res["overall"] if k == "overall" else res["by_res_id"][k]
        print(f"[{k}] n={s['n']}")
        for n in RATES:
            c = res["ci95"][k][n]
            print(f"  {n:>2} steps/s: ratio {s[n]['ratio']:.3f} {np.round(c['ratio'], 3).tolist()}  "
                  f"beats id {s[n]['beats_id']:.3f}  beats 1-s {s[n]['beats_1']:.3f} {np.round(c['beats_1'], 3).tolist()}  "
                  f"ok {s[n]['ok']:.3f}  id-pass {s[n]['idpass'] if s[n]['idpass'] is None else format(s[n]['idpass'], '.3f')}")
    print(f"videos where 25-Hz median ratio < 1-s: {res['videos_25_better_than_1']}/{res['n_videos']}")


if __name__ == "__main__":
    main()
