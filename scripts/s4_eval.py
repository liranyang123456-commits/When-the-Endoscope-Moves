"""S4 (2026-12-25): official 5-fold evaluation of the new Base backbones inside the paper's own pipeline.

Same code path as run_p1_2_unified_m3_ablation.py (simplex score fusion tuned with the EMA / bi-EMA gain on the
5 validation videos of each fold, then unified hCal for IVT; 6 ivtmetrics video-wise APs on the test fold),
applied to three stream sets so that old and new are compared under identical tuning:
  MIX3 = [uniform OLD, ConvNeXt-B, Swin-B] (3-way simplex, fewer weights to tune on 5 val videos)
  OLD  = M5 of the paper: ResNet-50 (3-seed mean), ConvNeXt-T, Swin-T            (results/logits_archive)
  NEW  = ConvNeXt-B + Swin-B (IN-22k, S0-A recipe, official_v6.py)               (results/s4_logits)
  ALL  = the five streams above
Only folds whose new logits exist are evaluated.  Usage: python scripts/s4_eval.py [out_json]
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_p1_2_unified_m3_ablation import apply_unified_hcal, load_ctx, tune_simplex_filter  # noqa: E402
from fusion_multibackbone import simplex_grid_2, simplex_grid_3  # noqa: E402
from fusion_reviewer_ablation import COMPS, eval_6, pool_pairs, sig  # noqa: E402
from rn50_official import split  # noqa: E402

NEW = ROOT / "results/s4_logits"
S1 = ROOT / "results/s5_seed1_logits"
T45 = ROOT / "results/s6_t45_logits"     # Base encoders retrained on the official CholecT45 folds (SPLIT=t45)
REL = ROOT / "results/s7_rel_logits"     # Base encoders with the relational head (HEAD=rel), CholecT50 folds
# S4_BASE_SEED selects the Base logits: "0" (default, the paper's runs), "1" (the seed-1 replicate), or
# "avg" (mean of both seeds: mean logits for the logit path, mean probabilities for the probability path,
# as for the 3 ResNet-50 seeds), "t45" (CholecT45-fold retrain; requires SPLIT=t45 and S4_SETS=NEW), or
# "rel" (relational head).  Unset = the original behavior.
BASE_SEED = os.environ.get("S4_BASE_SEED", "0")
_S1NAME = {"convnext_base": "timm-convnext_base", "swin_base": "timm-swin_base_patch4_window7_224"}


def base_files(arch_name: str, k: int) -> list[Path]:
    f0 = NEW / f"logits_{arch_name}_fold{k}_seed0.npz"
    f1 = S1 / f"logits_s1_{_S1NAME[arch_name]}_fold{k}_seed1.npz"
    f45 = T45 / f"logits_t45_{_S1NAME[arch_name]}_fold{k}_seed0.npz"
    fr = REL / f"logits_rel_{_S1NAME[arch_name]}_fold{k}_seed0.npz"
    return {"0": [f0], "1": [f1], "avg": [f0, f1], "t45": [f45], "rel": [fr]}[BASE_SEED]


def simplex_grid(n: int, step: float = 0.25):
    k = int(round(1 / step))
    pts = {tuple(round(c * step, 4) for c in comb) for comb in itertools.product(range(k + 1), repeat=n)
           if sum(comb) == k}
    pts.add(tuple([round(1 / n, 4)] * n))
    return sorted(pts)


def streams(arch: Path, k: int, video, frame):
    def load(f):
        z = np.load(f)
        assert (z["video"] == video).all() and (z["frame"] == frame).all(), f
        return {c: z[c].astype(np.float64) for c in COMPS}
    zr = [load(arch / f"logits_resnet50_fold{k}_seed{s}.npz") for s in (0, 1, 2)]
    Lr = {c: np.mean([z[c] for z in zr], 0) for c in COMPS}
    Pr = {c: np.mean([sig(z[c]) for z in zr], 0) for c in COMPS}
    L = {"r50x3": Lr, "cnxT": load(arch / f"logits_convnext_tiny_fold{k}_seed0.npz"),
         "swinT": load(arch / f"logits_swin_t_fold{k}_seed0.npz")}
    Pover = {"r50x3": Pr}
    for n, a in (("cnxB", "convnext_base"), ("swinB", "swin_base")):
        zs = [load(f) for f in base_files(a, k)]
        L[n] = {c: np.mean([z[c] for z in zs], 0) for c in COMPS}
        if len(zs) > 1:
            Pover[n] = {c: np.mean([sig(z[c]) for z in zs], 0) for c in COMPS}
    P = {n: Pover.get(n, {c: sig(l[c]) for c in COMPS}) for n, l in L.items()}
    old = ("r50x3", "cnxT", "swinT")                          # the paper's M5 as one uniformly fused stream
    P["oldmix"] = {c: np.mean([P[n][c] for n in old], 0) for c in COMPS}
    L["oldmix"] = {c: np.mean([L[n][c] for n in old], 0) for c in COMPS}
    return L, P


def main():
    out_json = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/s4/s4_eval.json"
    t0 = time.perf_counter()
    arch, ctx = load_ctx()
    video, lab, lab6, is_t45, seqs, qbin, m_flow, step_chg, maps = ctx["base"]
    t_to_iv, t_to_it, n_iv, n_it, _ = ctx["maps"]
    folds = [k for k in range(1, 6) if all(f.exists() for a in ("convnext_base", "swin_base")
                                            for f in base_files(a, k))]
    if os.environ.get("S4_FOLDS"):  # e.g. S4_FOLDS=3 to run folds in parallel processes with separate out_json files
        folds = [k for k in folds if str(k) in os.environ["S4_FOLDS"].split(",")]
    sets = {"OLD": (["r50x3", "cnxT", "swinT"], simplex_grid_3()),
            "NEW": (["cnxB", "swinB"], simplex_grid_2()),
            "ALL": (["r50x3", "cnxT", "swinT", "cnxB", "swinB"], simplex_grid(5, 0.25)),
            "MIX3": (["oldmix", "cnxB", "swinB"], simplex_grid_3())}
    if os.environ.get("S4_SETS"):  # one process per (fold, set); merge the JSON files afterwards
        sets = {n: sets[n] for n in os.environ["S4_SETS"].split(",")}
    t45 = os.environ.get("SPLIT", "t50").lower() == "t45"
    if t45 or BASE_SEED == "t45":
        # The Tiny/ResNet streams were trained on CholecT50 folds, whose training lists contain some CholecT45
        # validation videos (e.g. VID74 in fold 1), so under the CholecT45 split only the retrained Base pair
        # (NEW) is leak-free; the two switches must also agree.
        assert t45 and BASE_SEED == "t45" and list(sets) == ["NEW"], "use SPLIT=t45 S4_BASE_SEED=t45 S4_SETS=NEW"
    res = json.loads(out_json.read_text()) if out_json.exists() else {}
    for k in folds:
        todo = [n for n in sets if "val" not in res.get(str(k), {}).get(n, {}).get("online", {})]
        if not todo:
            print(f"fold {k}: cached", flush=True)
            continue
        trv, vav, tev = split(k)
        te, va = np.isin(video, tev), np.isin(video, vav)
        val_slices = [np.where(video == v)[0] for v in vav]
        L, P = streams(arch, k, video, lab["frame"])
        fr = res.get(str(k), {})
        for name, (keys, grid) in sets.items():
            if name not in todo:
                continue
            Pl, Ll = [P[n] for n in keys], [L[n] for n in keys]
            out = {}
            for mode in ("online", "offline"):
                Qp = tune_simplex_filter(Pl, mode, lab, video, val_slices, seqs, vav, tev, grid)
                Ql = tune_simplex_filter(Ll, mode, lab, video, val_slices, seqs, vav, tev, grid, is_logit=True)
                s_ivt, prm = apply_unified_hcal(Qp, Ql["ivt"], trv, vav, video, val_slices, lab, maps)
                p6 = {"i": Qp["i"], "v": Qp["v"], "t": Qp["t"], "iv": pool_pairs(s_ivt, t_to_iv, n_iv),
                      "it": pool_pairs(s_ivt, t_to_it, n_it), "ivt": s_ivt}
                out[mode] = {"t50": eval_6(video, te, lab6, p6), "t45": eval_6(video, te, lab6, p6, extra=is_t45),
                             "val": eval_6(video, va, lab6, p6), "hcal": prm}
            single = tune_simplex_filter(Pl, "single", lab, video, val_slices, seqs, vav, tev, grid)
            p6s = {**{x: single[x] for x in COMPS}, "iv": pool_pairs(single["ivt"], t_to_iv, n_iv),
                   "it": pool_pairs(single["ivt"], t_to_it, n_it)}
            out["single"] = {"t50": eval_6(video, te, lab6, p6s)}
            fr[name] = out
            f = lambda d: " ".join(f"{100*d[c]:.1f}" for c in ("i", "v", "t", "iv", "it", "ivt"))
            print(f"fold {k} {name:3s} single {f(out['single']['t50'])} | online {f(out['online']['t50'])} | "
                  f"offline {f(out['offline']['t50'])}  ({time.perf_counter()-t0:.0f}s)", flush=True)
            res[str(k)] = fr  # saved after every set, so an interrupted run loses at most one set
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(res, indent=1))
    if os.environ.get("S4_SETS"):
        return
    done = sorted(res, key=int)
    print(f"\nmean over folds {done} (T50 / T45; I V T IV IT IVT):")
    for name in sets:
        for mode in ("online", "offline"):
            for ds in ("t50", "t45"):
                m = {c: 100 * np.mean([res[k][name][mode][ds][c] for k in done]) for c in ("i", "v", "t", "iv", "it", "ivt")}
                print(f"  {name:3s} {mode:7s} {ds}: " + " ".join(f"{m[c]:.1f}" for c in m))
    # VALSEL: per task group, the stream set with the higher VALIDATION AP of that fold (test never used).
    # Groups: i, v, t, and the triplet group {iv, it, ivt} chosen by validation ivt (they share the hCal scores).
    groups = {"i": ("i",), "v": ("v",), "t": ("t",), "ivt": ("iv", "it", "ivt")}
    for cands in (("NEW", "MIX3"), ("OLD", "NEW", "ALL", "MIX3")):
        tag = "VALSEL[" + "/".join(cands) + "]"
        for mode in ("online", "offline"):
            picks = {k: {g: max(cands, key=lambda n: res[k][n][mode]["val"][g]) for g in groups} for k in done}
            for ds in ("t50", "t45"):
                m = {c: 100 * np.mean([res[k][picks[k][g]][mode][ds][c] for k in done]) for g, cs in groups.items()
                     for c in cs}
                m = {c: m[c] for c in ("i", "v", "t", "iv", "it", "ivt")}
                print(f"  {tag} {mode:7s} {ds}: " + " ".join(f"{m[c]:.1f}" for c in m))
            print(f"    picks {mode}: {picks}")


if __name__ == "__main__":
    main()
