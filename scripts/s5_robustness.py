"""S5 (2026-12-26): robustness analyses for the Base-encoder variants, on the cached logits (CPU only, no retraining).

Answers three reviewer questions about MAF-B (NEW = ConvNeXt-B + Swin-B) and MAF-XL (MIX3):
  group "pv_SET"  per-video, per-class AP of the final MAF predictions (OLD = M5, NEW, MIX3; online and offline),
                  so that 95% CIs can be bootstrapped over test videos (s5_report.py);
  group "ladder"  the E9 ablation ladder on Base encoders: each encoder alone, +filter, uniform vs simplex fusion,
                  filter without hCal, full pipeline;
  group "filters" the E9 filter comparison on the Base stream: constant, motion-discounted and hazard-boosted
                  causal EMA, bi-EMA, with instrument AP on fast (Q5) stationary and transition frames.
All parameters are chosen on the 5 validation videos of each fold, exactly as in s4_eval.py.

Usage: python scripts/s5_robustness.py <fold> <group> [out_dir=results/s5]
One process per (fold, group); s5_report.py merges the JSON files.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_official import classwise, video_map  # noqa: E402
from fusion_multibackbone import bi_ema, simplex_grid_2, simplex_grid_3  # noqa: E402
from fusion_reviewer_ablation import COMPS, eval_6, pool_pairs, sig  # noqa: E402
from motion_smoothing import A_GRID, ema  # noqa: E402
from rn50_official import split  # noqa: E402
from run_p1_2_unified_m3_ablation import apply_unified_hcal, load_ctx, tune_simplex_filter  # noqa: E402
from s4_eval import streams  # noqa: E402

HEADS = ("i", "v", "t", "iv", "it", "ivt")


def main(k: int, group: str, out_dir: Path) -> None:
    t0 = time.perf_counter()
    arch, ctx = load_ctx()
    video, lab, lab6, is_t45, seqs, qbin, m_flow, step_chg, maps = ctx["base"]
    t_to_iv, t_to_it, n_iv, n_it, _ = ctx["maps"]
    trv, vav, tev = split(k)
    te, va = np.isin(video, tev), np.isin(video, vav)
    val_slices = [np.where(video == v)[0] for v in vav]
    L, P = streams(arch, k, video, lab["frame"])

    def six(Q, ivt=None):
        s = Q["ivt"] if ivt is None else ivt
        return {"i": Q["i"], "v": Q["v"], "t": Q["t"], "iv": pool_pairs(s, t_to_iv, n_iv),
                "it": pool_pairs(s, t_to_it, n_it), "ivt": s}

    def score(p6):
        return {"t50": eval_6(video, te, lab6, p6), "t45": eval_6(video, te, lab6, p6, extra=is_t45)}

    def maf(keys, grid, mode, hcal=True):
        Pl, Ll = [P[n] for n in keys], [L[n] for n in keys]
        Qp = tune_simplex_filter(Pl, mode, lab, video, val_slices, seqs, vav, tev, grid)
        if not hcal:
            return six(Qp)
        Ql = tune_simplex_filter(Ll, mode, lab, video, val_slices, seqs, vav, tev, grid, is_logit=True)
        s_ivt, _ = apply_unified_hcal(Qp, Ql["ivt"], trv, vav, video, val_slices, lab, maps)
        return six(Qp, s_ivt)

    out = {"fold": k, "group": group}
    sets = {"OLD": (["r50x3", "cnxT", "swinT"], simplex_grid_3()), "NEW": (["cnxB", "swinB"], simplex_grid_2()),
            "MIX3": (["oldmix", "cnxB", "swinB"], simplex_grid_3())}
    if group.startswith("pv_"):                      # pv_OLD, pv_NEW, pv_MIX3: one stream set per process
        vids = [v for v in tev]
        arrs = {"videos": np.array(vids), "is_t45": np.array([bool(is_t45[video == v][0]) for v in vids])}
        for name, (keys, grid) in ((group[3:], sets[group[3:]]),):
            for mode in ("online", "offline"):
                p6 = maf(keys, grid, mode)
                for h in HEADS:
                    arrs[f"{name}_{mode}_{h}"] = np.stack([classwise(lab6[h][video == v], p6[h][video == v]) for v in vids])
                out[f"{name}_{mode}"] = score(p6)          # must equal results/s4/s4_eval.json
                print(f"fold {k} pv {name} {mode} ({time.perf_counter() - t0:.0f}s)", flush=True)
        np.savez_compressed(out_dir / f"pv_f{k}_{group[3:]}.npz", **arrs)
    elif group == "ladder":
        for mode, filt in (("online", "online"), ("offline", "offline")):
            r = {}
            for n in ("cnxB", "swinB"):
                r[f"{n}_single"] = score(six(tune_simplex_filter([P[n]], "single", lab, video, val_slices, seqs, vav, tev, [(1.0,)])))
                r[f"{n}_filter"] = score(six(tune_simplex_filter([P[n]], filt, lab, video, val_slices, seqs, vav, tev, [(1.0,)])))
            r["uniform_single"] = score(six({c: 0.5 * (P["cnxB"][c] + P["swinB"][c]) for c in COMPS}))
            r["simplex_single"] = score(maf(["cnxB", "swinB"], simplex_grid_2(), "single", hcal=False))
            r["simplex_filter"] = score(maf(["cnxB", "swinB"], simplex_grid_2(), filt, hcal=False))
            r["simplex_filter_hcal"] = score(maf(["cnxB", "swinB"], simplex_grid_2(), filt))
            out[mode] = r
            print(f"fold {k} ladder {mode} ({time.perf_counter() - t0:.0f}s)", flush=True)
    elif group == "filters":
        base = {c: 0.5 * (P["cnxB"][c] + P["swinB"][c]) for c in COMPS}   # uniform Base stream, as M5 in E9
        m_fin = np.isfinite(m_flow)
        q5 = te & (qbin == 4)
        res = {}

        def ev(name, Q):
            res[name] = {"t50": {c: video_map(video[te], lab[c][te], Q[c][te]) for c in COMPS},
                         "q5_all": float(np.nanmean(classwise(lab["i"][q5], Q["i"][q5]))),
                         "q5_trans": float(np.nanmean(classwise(lab["i"][q5 & step_chg], Q["i"][q5 & step_chg]))),
                         "q5_stat": float(np.nanmean(classwise(lab["i"][q5 & ~step_chg], Q["i"][q5 & ~step_chg])))}

        def vscore(c, Q):
            return video_map(video[va], lab[c][va], Q[va])

        ev("single_frame", base)
        Qc, Qd, Qh, Qb, a1 = {}, {}, {}, {}, {}
        for c in COMPS:
            a1[c] = max((vscore(c, ema(base[c], np.full(len(video), a), seqs, vav)), a) for a in A_GRID)[1]
            Qc[c] = ema(base[c], np.full(len(video), a1[c]), seqs, vav + tev)
            best = (-1.0, None)
            for a in (0.15, 0.2, 0.3, 0.4, 0.5):
                for m0 in (20.0, 30.0, 45.0, 60.0, 90.0, 135.0, 200.0):
                    at = np.full(len(video), a)
                    at[m_fin] = a / (1.0 + (m_flow[m_fin] / m0) ** 2)
                    best = max(best, (vscore(c, ema(base[c], at, seqs, vav)), (a, m0)), key=lambda x: x[0])
            a, m0 = best[1]
            at = np.full(len(video), a)
            at[m_fin] = a / (1.0 + (m_flow[m_fin] / m0) ** 2)
            Qd[c] = ema(base[c], at, seqs, vav + tev)
            best = (-1.0, None)
            for a in (0.15, 0.2, 0.3, 0.4):
                for beta in (0.0, 0.1, 0.2, 0.35, 0.5):
                    for m0 in (30.0, 45.0, 60.0):
                        at = np.full(len(video), a)
                        at[m_fin] = np.minimum(1.0, a + beta * (m_flow[m_fin] / m0) ** 2 / (1.0 + (m_flow[m_fin] / m0) ** 2))
                        best = max(best, (vscore(c, ema(base[c], at, seqs, vav)), (a, beta, m0)), key=lambda x: x[0])
            a, beta, m0 = best[1]
            at = np.full(len(video), a)
            at[m_fin] = np.minimum(1.0, a + beta * (m_flow[m_fin] / m0) ** 2 / (1.0 + (m_flow[m_fin] / m0) ** 2))
            Qh[c] = ema(base[c], at, seqs, vav + tev)
            ab = max((vscore(c, bi_ema(base[c], a, seqs, vav)), a) for a in A_GRID)[1]
            Qb[c] = bi_ema(base[c], ab, seqs, vav + tev)
        ev("causal_ema", Qc)
        ev("motion_discounted_ema", Qd)
        ev("hazard_boosted_ema", Qh)
        ev("bi_ema_offline", Qb)
        out["filters"] = res
        print(f"fold {k} filters ({time.perf_counter() - t0:.0f}s)", flush=True)
    else:
        raise SystemExit(f"unknown group {group}")
    (out_dir / f"s5_f{k}_{group}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    od = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results/s5"
    od.mkdir(parents=True, exist_ok=True)
    main(int(sys.argv[1]), sys.argv[2], od)
