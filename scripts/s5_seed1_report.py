"""Seed-1 replicate of the Base variants (2026-12-29).

Reads the per-fold results of scripts/s4_eval.py for seed 0 (results/s4/s4_eval.json, the paper's runs) and for the
independent seed-1 runs of ConvNeXt-B and Swin-B (S4_BASE_SEED=1, results/s5_seed1_eval/eval_seed1_f{k}.json), and
writes results/s5_seed1_eval/seed1_report.json with
  - means over the 5 official folds for MAF-B (NEW) and MAF-XL (MIX3), T50/T45, online/offline, 6 APs;
  - the better variant per value, its difference to the best prior 5-fold mean, and the lead count out of 24;
  - one-sided one-sample t tests of the fold values of instrument AP against the best prior mean;
  - seed-1 minus seed-0 differences.
The tables of the paper stay on seed 0; seed 1 is reported as a replicate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/s5_seed1_eval"
HEADS = ("i", "v", "t", "iv", "it", "ivt")
FOLDS = ("1", "2", "3", "4", "5")
# best published 5-fold mean per metric, official folds; offline compares with the best prior of either mode
# (identical to PRIOR in scripts/s5_report.py)
PRIOR = {("t50", "online"): [95.3, 70.9, 53.1, 46.4, 48.2, 40.3], ("t50", "offline"): [95.3, 70.9, 53.1, 46.4, 48.2, 40.3],
         ("t45", "online"): [95.7, 73.6, 51.7, 46.3, 47.4, 40.9], ("t45", "offline"): [95.7, 74.0, 52.9, 49.2, 49.6, 43.4]}


def load(seed: str) -> dict:
    if seed == "0":
        return json.loads((ROOT / "results/s4/s4_eval.json").read_text())
    res = {}
    for k in FOLDS:
        res.update(json.loads((D / f"eval_seed{seed}_f{k}.json").read_text()))
    return res


def fold_vals(R, st, mode, ds, h):
    return np.array([100 * R[k][st][mode][ds][h] for k in FOLDS])


def main():
    R = {s: load(s) for s in ("0", "1")}
    out = {"means": {}, "best": {}, "tests_i": {}, "diff_s1_s0": {}}
    lead = {s: 0 for s in R}
    lead_b = {s: 0 for s in R}
    trails = {s: [] for s in R}
    for (ds, mode), prior in PRIOR.items():
        for s in R:
            m = {st: [round(float(fold_vals(R[s], st, mode, ds, h).mean()), 1) for h in HEADS] for st in ("NEW", "MIX3")}
            for st in m:
                out["means"][f"{s}_{ds}_{mode}_{st}"] = m[st]
            best = [max(a, b) for a, b in zip(m["NEW"], m["MIX3"])]
            out["best"][f"{s}_{ds}_{mode}"] = {"value": best, "gap": [round(b - p, 1) for b, p in zip(best, prior)]}
            for j, h in enumerate(HEADS):
                lead[s] += best[j] > prior[j]
                lead_b[s] += m["NEW"][j] > prior[j]
                if best[j] <= prior[j]:
                    trails[s].append(f"{ds}_{mode}_{h}")
        for st in ("NEW", "MIX3"):
            for s in R:
                fv = fold_vals(R[s], st, mode, ds, "i")
                out["tests_i"][f"{s}_{ds}_{mode}_{st}"] = {
                    "mean": round(float(fv.mean()), 2), "prior": prior[0],
                    "p": round(float(stats.ttest_1samp(fv, prior[0], alternative="greater").pvalue), 3),
                    "folds_above": int((fv > prior[0]).sum())}
            d = {h: float((fold_vals(R["1"], st, mode, ds, h) - fold_vals(R["0"], st, mode, ds, h)).mean()) for h in HEADS}
            out["diff_s1_s0"][f"{ds}_{mode}_{st}"] = {h: round(v, 2) for h, v in d.items()}
    out["lead"], out["lead_maf_b"], out["trails"] = lead, lead_b, trails
    di = [v["i"] for v in out["diff_s1_s0"].values()]
    dt = [v["ivt"] for v in out["diff_s1_s0"].values()]
    out["range_diff_i"] = [round(min(di), 1), round(max(di), 1)]
    out["range_diff_ivt"] = [round(min(dt), 1), round(max(dt), 1)]
    (D / "seed1_report.json").write_text(json.dumps(out, indent=1))

    print("lead out of 24:", lead, " MAF-B alone:", lead_b, " trails:", trails)
    print("seed1 - seed0, instrument AP range:", out["range_diff_i"], " triplet AP range:", out["range_diff_ivt"])
    for (ds, mode) in PRIOR:
        b = out["best"][f"1_{ds}_{mode}"]
        print(f"seed1 best {ds} {mode:7s}: " + " ".join(f"{v:.1f} ({g:+.1f})" for v, g in zip(b["value"], b["gap"])))
    for k, t in out["tests_i"].items():
        if k.startswith("1_") or k.startswith("0_"):
            print(f"  I test {k:22s} mean {t['mean']:.2f} p={t['p']:.3f} folds {t['folds_above']}/5")


if __name__ == "__main__":
    main()
