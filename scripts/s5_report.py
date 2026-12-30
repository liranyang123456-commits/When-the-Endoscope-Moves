"""S5 report (2026-12-26): merge s5_robustness.py outputs and add the analyses that need only saved results.

  A. Fold-level tests of the headline values: one-sample t test of the 5 fold values against each published
     mean, and the paired gain over M5 (per-video AP matrices from s5_robustness.py are kept for other uses).
  B. Epoch-selection sensitivity of the Base encoders (results/s5/runs_*.json, per-epoch val/test history):
     single-frame test AP under the rule used (mean val AP), the Tiny-encoder rule (val verb AP), val instrument
     AP, the last epoch, and the test-oracle epoch for reference.
  C. Folds 2-5 only (the epoch rule was fixed on Fold 1 after seeing its test results).
  D. E9 ablation ladder and filter comparison on Base encoders (s5_f*_ladder.json, s5_f*_filters.json).
  E. Equal-backbone comparison with prior Swin-B methods (parsed from the paper's Table X).
Writes results/s5/s5_summary.json and prints a readable report.  Usage: python scripts/s5_report.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT / "results/s5"
S4 = json.loads((ROOT / "results/s4/s4_eval.json").read_text())
# Leak-free CholecT45: Base encoders retrained on the official CholecT45 folds (S4_SETS=NEW only). The Tiny/ResNet
# streams of MIX3/OLD were trained on CholecT50 folds that overlap CholecT45 validation videos, so on t45 only the
# NEW (MAF-B) stream is valid, and no leak-free M5 (OLD) baseline exists for the paired gain.
S4_T45 = json.loads((ROOT / "results/s4/s4_eval_t45.json").read_text())


def src_of(ds):
    return S4_T45 if ds == "t45" else S4


def sets_of(ds):
    return ("NEW",) if ds == "t45" else ("NEW", "MIX3")
HEADS = ("i", "v", "t", "iv", "it", "ivt")
FOLDS = ["1", "2", "3", "4", "5"]
NAME = {"NEW": "MAF-B", "MIX3": "MAF-XL", "OLD": "MAF-Full (M5)"}
# best published value per metric, official folds (Tables IX/X; RDV-split and Challenge rows excluded);
# offline compares with the best prior of either mode, as in the paper
PRIOR = {("t50", "online"): [95.3, 70.9, 53.1, 46.4, 48.2, 40.3], ("t50", "offline"): [95.3, 70.9, 53.1, 46.4, 48.2, 40.3],
         ("t45", "online"): [95.7, 73.6, 51.7, 46.3, 47.4, 40.9], ("t45", "offline"): [95.7, 74.0, 52.9, 49.2, 49.6, 43.4]}
out: dict = {}


def fold_vals(st, mode, ds, h):
    return np.array([100 * src_of(ds)[k][st][mode][ds][h] for k in FOLDS])


def part_a():
    """Fold-level tests only. A video bootstrap of ivtmetrics AP is biased upward here (classes absent from a
    resample drop out of the class mean, and those are mostly rare, low-AP classes), so it is not used."""
    res = {}
    print("\nA. 5-fold mean vs best published mean (one-sided one-sample t, n=5) and paired gain over M5 (two-sided t)")
    for ds in ("t50", "t45"):
        for mode in ("online", "offline"):
            for st in sets_of(ds):
                for j, h in enumerate(HEADS):
                    fv = fold_vals(st, mode, ds, h)
                    prior = PRIOR[ds, mode][j]
                    r = {"mean": float(fv.mean()), "sd": float(fv.std(ddof=1)), "prior": prior,
                         "p_vs_prior": float(stats.ttest_1samp(fv, prior, alternative="greater").pvalue),
                         "folds_above_prior": int((fv > prior).sum())}
                    if ds == "t50":  # no leak-free M5 baseline on the CholecT45 folds
                        fo = fold_vals("OLD", mode, ds, h)
                        r.update(gain_vs_m5=float((fv - fo).mean()), p_vs_m5=float(stats.ttest_rel(fv, fo).pvalue),
                                 folds_above_m5=int((fv > fo).sum()))
                    res[f"{ds}_{mode}_{st}_{h}"] = r
                    if h in ("i", "ivt"):
                        m5 = f"| vs M5 {r['gain_vs_m5']:+.1f}, p={r['p_vs_m5']:.3f}, {r['folds_above_m5']}/5" if ds == "t50" else "| (no leak-free M5 on t45)"
                        print(f"  {ds} {mode:7s} {NAME[st]:7s} {h:3s} {r['mean']:.1f}±{r['sd']:.1f} | prior {prior}: "
                              f"p={r['p_vs_prior']:.3f}, {r['folds_above_prior']}/5 folds above {m5}")
    out["A_tests"] = res


def part_b():
    res = {}
    print("\nB. Epoch-selection rule vs single-frame TEST AP of each Base encoder (mean over 5 folds, %)")
    for tag in ("cnxb", "swinb"):
        runs = json.loads((S5 / f"runs_{tag}.json").read_text())
        rules = {"mean val AP (used)": lambda h: max(range(len(h)), key=lambda e: h[e]["val"]["mean"]),
                 "val verb AP (Tiny rule)": lambda h: max(range(len(h)), key=lambda e: h[e]["val"]["v"]),
                 "val instrument AP": lambda h: max(range(len(h)), key=lambda e: h[e]["val"]["i"]),
                 "last epoch": lambda h: len(h) - 1,
                 "test oracle (mean)": lambda h: max(range(len(h)), key=lambda e: h[e]["test"]["mean"])}
        rr = {}
        for rn, fn in rules.items():
            eps, vals = [], {c: [] for c in ("i", "v", "t", "ivt")}
            for key in sorted(runs):
                h = runs[key]["hist"]
                e = fn(h)
                eps.append(h[e]["epoch"])
                for c in vals:
                    vals[c].append(100 * h[e]["test"][c])
            rr[rn] = {"epochs": eps, **{c: float(np.mean(v)) for c, v in vals.items()}}
            print(f"  {tag:5s} {rn:24s} epochs {eps}  I {rr[rn]['i']:.2f}  V {rr[rn]['v']:.2f}  T {rr[rn]['t']:.2f}  IVT {rr[rn]['ivt']:.2f}")
        used = [runs[k]["selected_epoch"] for k in sorted(runs)]
        assert used == rr["mean val AP (used)"]["epochs"], (used, rr["mean val AP (used)"]["epochs"])
        res[tag] = rr
    out["B_epoch_rule"] = res


def part_c():
    res = {}
    print("\nC. Folds 2-5 only (mean over 4 folds) vs best prior 5-fold mean")
    for ds in ("t50", "t45"):
        for mode in ("online", "offline"):
            best = {h: max(np.mean([100 * src_of(ds)[k][st][mode][ds][h] for k in FOLDS[1:]]) for st in sets_of(ds)) for h in HEADS}
            d = [round(best[h] - PRIOR[ds, mode][j], 1) for j, h in enumerate(HEADS)]
            res[f"{ds}_{mode}"] = {"best_maf": best, "margin": d}
            print(f"  {ds} {mode:7s} " + " ".join(f"{h.upper()} {best[h]:.1f} ({x:+.1f})" for h, x in zip(HEADS, d)))
    n = sum(x > 0 for r in res.values() for x in r["margin"])
    print(f"  leads on {n} of 24 values")
    out["C_folds_2_5"] = res


def part_d():
    lad = [S5 / f"s5_f{k}_ladder.json" for k in FOLDS]
    fil = [S5 / f"s5_f{k}_filters.json" for k in FOLDS]
    if not all(p.exists() for p in lad + fil):
        print("\n[D] ladder/filters not finished")
        return
    L = [json.loads(p.read_text()) for p in lad]
    F = [json.loads(p.read_text()) for p in fil]
    res = {"ladder": {}, "filters": {}}
    print("\nD1. Ablation ladder on Base encoders, CholecT50 (mean over folds; I V T IV IT IVT)")
    for mode in ("online", "offline"):
        for row in L[0][mode]:
            m = {h: 100 * np.mean([x[mode][row]["t50"][h] for x in L]) for h in HEADS}
            m45 = {h: 100 * np.mean([x[mode][row]["t45"][h] for x in L]) for h in HEADS}
            res["ladder"][f"{mode}_{row}"] = {"t50": m, "t45": m45}
            print(f"  {mode:7s} {row:20s} " + " ".join(f"{m[h]:5.1f}" for h in HEADS))
    print("\nD2. Filters on the uniform Base stream, CholecT50 (I V T IVT | Q5 instrument AP: all, transition, stationary)")
    for row in F[0]["filters"]:
        g = lambda key: 100 * np.mean([x["filters"][row][key] for x in F])
        m = {c: 100 * np.mean([x["filters"][row]["t50"][c] for x in F]) for c in ("i", "v", "t", "ivt")}
        res["filters"][row] = {**m, "q5_all": g("q5_all"), "q5_trans": g("q5_trans"), "q5_stat": g("q5_stat")}
        print(f"  {row:22s} " + " ".join(f"{m[c]:5.1f}" for c in m) + f" | {g('q5_all'):5.1f} {g('q5_trans'):5.1f} {g('q5_stat'):5.1f}")
    out["D_base_ablation"] = res


def part_e():
    src = os.environ.get("SOTA_TEX")  # LaTeX file with the CholecT45 comparison table (tab:sota_t45)
    if not src or not (ROOT / src).exists():
        print("\nE. skipped: set SOTA_TEX to the file holding the CholecT45 comparison table")
        return
    tex = (ROOT / src).read_text(encoding="utf-8")
    i = tex.index("\\label{tab:sota_t45}")
    body = tex[i:tex.index("\\bottomrule", i)]
    rows = []
    for line in body.split("\\\\"):
        c = [x.strip() for x in line.split("&")]
        if len(c) >= 10 and "MAF" not in c[0] and re.search(r"Swin-B", c[1]) and "+L" not in c[1] and "Ens" not in c[3]:
            name = re.sub(r"~?\\cite\{[^}]*\}|\\smash\{\$[^$]*\$\}|[{}$]", "", c[0]).strip()
            vals = [float(m.group()) if (m := re.search(r"\d+\.\d", re.sub(r"\\sd\{[^}]*\}", "", x))) else None for x in c[4:10]]
            rows.append((name, c[1], c[3], vals))
    print("\nE. CholecT45, single Swin-B methods (ensembles of Swin-B+L excluded) vs MAF-B (two Base encoders), same mode class")
    res = []
    for name, bb, mode, v in rows:
        md = "online" if mode.startswith("On") else "offline"
        ours = [100 * np.mean([S4_T45[k]["NEW"][md]["t45"][h] for k in FOLDS]) for h in HEADS]
        d = [None if a is None else round(b - a, 1) for a, b in zip(v, ours)]
        res.append({"method": name, "backbone": bb, "mode": mode, "prior": v, "maf_b": ours, "diff": d})
        print(f"  {name:22s} {bb:14s} {mode:14s} " + " ".join("  -- " if x is None else f"{x:+5.1f}" for x in d))
    out["E_equal_backbone_t45"] = res


if __name__ == "__main__":
    for f in (part_b, part_c, part_e, part_a, part_d):
        f()
    (S5 / "s5_summary.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {S5 / 's5_summary.json'}")
    sys.exit(0)
