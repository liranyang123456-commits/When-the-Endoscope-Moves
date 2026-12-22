"""Unified leak-free P1-2 ablation runner on archived 25 official logits.

Runs on Windows/Linux without fork() by iterating folds 1..5 sequentially,
reading directly from results/logits_archive/ and data/offline_kit/.
Eliminates the historical discrepancy between subsets (Q_logit_ivt=None)
and fusion_operators (simplex_prob with Q_logit_ivt) by applying the exact
same hCal grid (zeta, g0, omega_I, omega_V, omega_T) to every variant and
running the full operator / filter / Q5 calibration / gain-sensitivity suite
on BOTH the M3 budget (1x R50 seed 0 + CNX-T + Swin-T) and M5 budget
(3x R50 + CNX-T + Swin-T), plus unified M2 (CNX-T + Swin-T).

Outputs: results/fusion_and_hazard/unified_m3_m5_ablation.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_official import classwise, load_maps, video_map  # noqa: E402
from fusion_multibackbone import bi_ema, simplex_grid_2, simplex_grid_3  # noqa: E402
from fusion_reviewer_ablation import (  # noqa: E402
    CHOLECT45_EXCL,
    COMPS,
    brier_and_ece,
    build_pair_maps,
    causal_boxcar,
    causal_median,
    entropy_weighted_fusion,
    eval_6,
    fast_vmap_sliced,
    fit_temp_val,
    pool_pairs,
    rank_average_fusion,
    sig,
    sym_boxcar,
    sym_gaussian,
)
from motion_smoothing import A_GRID, ema, paired_t  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402


def fast_vmap_quiet(val_y, val_pos, pred_list) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fast_vmap_sliced(val_y, val_pos, pred_list)


def tune_simplex_filter(X_list, mode, lab, video, val_slices, seqs, vav, tev, grid, is_logit=False):
    out = {}
    for c in COMPS:
        val_y = [lab[c][sl] for sl in val_slices]
        val_pos = [np.where(yv.sum(0) > 0)[0] for yv in val_y]
        ac = (None,) if mode == "single" else A_GRID
        best_sc, best_cfg = -1.0, None
        for a_ in ac:
            if mode == "single":
                st = [[X[c][sl] for sl in val_slices] for X in X_list]
            elif mode == "online":
                st = [[ema(X[c], np.full(len(video), a_), seqs, vav)[sl] for sl in val_slices] for X in X_list]
            else:
                st = [[bi_ema(X[c], a_, seqs, vav)[sl] for sl in val_slices] for X in X_list]
            for ws in grid:
                pv = []
                for i in range(len(vav)):
                    mix = sum(w * st[j][i] for j, w in enumerate(ws))
                    pv.append(sig(mix) if is_logit else mix)
                sc = fast_vmap_quiet(val_y, val_pos, pv)
                if sc > best_sc:
                    best_sc, best_cfg = sc, (ws, a_)
        ws, a_opt = best_cfg
        Xmix = sum(w * X[c] for w, X in zip(ws, X_list))
        if mode == "single":
            out[c] = sig(Xmix) if is_logit else Xmix
        elif mode == "online":
            Xf = ema(Xmix, np.full(len(video), a_opt), seqs, vav + tev)
            out[c] = sig(Xf) if is_logit else Xf
        else:
            Xf = bi_ema(Xmix, a_opt, seqs, vav + tev)
            out[c] = sig(Xf) if is_logit else Xf
    return out


def apply_unified_hcal(Q_dict, Q_logit_ivt, trv, vav, video, val_slices, lab, maps):
    eps = 1e-6
    tr_cnt = lab["ivt"][np.isin(video, trv)].sum(0)
    prior_boost = np.where(tr_cnt > 0, 1.0, 0.5).astype(np.float64)
    qI = np.clip(Q_dict["i"][:, maps[:, 1]], eps, 1.0)
    qV = np.clip(Q_dict["v"][:, maps[:, 2]], eps, 1.0)
    qT = np.clip(Q_dict["t"][:, maps[:, 3]], eps, 1.0)
    qIVT_p = np.clip(Q_dict["ivt"], eps, 1.0)
    qIVT_l = qIVT_p if Q_logit_ivt is None else np.clip(Q_logit_ivt, eps, 1.0)
    val_y = [lab["ivt"][sl] for sl in val_slices]
    val_pos = [np.where(yv.sum(0) > 0)[0] for yv in val_y]
    li_v = [np.log(qI[sl]) for sl in val_slices]
    lv_v = [np.log(qV[sl]) for sl in val_slices]
    lt_v = [np.log(qT[sl]) for sl in val_slices]
    best_sc, best_p = -1.0, None
    zetas = (1.0,) if Q_logit_ivt is None else (0.0, 0.25, 0.5, 0.75, 1.0)
    for zeta in zetas:
        base = zeta * qIVT_p + (1.0 - zeta) * qIVT_l
        b_v = [np.log(np.clip(base[sl], eps, 1.0)) for sl in val_slices]
        for g0 in (0.5, 0.65, 0.8, 1.0):
            for wi, wv, wt in [(0.33, 0.33, 0.34), (0.5, 0.25, 0.25), (0.2, 0.4, 0.4), (0.4, 0.3, 0.3)]:
                pv = [
                    np.exp(g0 * b_v[i] + (1.0 - g0) * (wi * li_v[i] + wv * lv_v[i] + wt * lt_v[i])) * prior_boost
                    for i in range(len(vav))
                ]
                sc = fast_vmap_quiet(val_y, val_pos, pv)
                if sc > best_sc:
                    best_sc, best_p = sc, (zeta, g0, wi, wv, wt)
    zeta, g0, wi, wv, wt = best_p
    base = zeta * qIVT_p + (1.0 - zeta) * qIVT_l
    return (
        np.exp(g0 * np.log(np.clip(base, eps, 1.0)) + (1.0 - g0) * (wi * np.log(qI) + wv * np.log(qV) + wt * np.log(qT))) * prior_boost,
        {"zeta": zeta, "g0": g0, "w_i": wi, "w_v": wv, "w_t": wt},
    )


def run_budget_suite(L_list, P_list, label, k, ctx):
    video, lab, lab6, is_t45, seqs, qbin, m_flow, step_chg, maps = ctx["base"]
    t_to_iv, t_to_it, n_iv, n_it, g3 = ctx["maps"]
    trv, vav, tev = split(k)
    va, te = np.isin(video, vav), np.isin(video, tev)
    val_slices = [np.where(video == v)[0] for v in vav]
    te_ix = np.where(te)[0]
    m_fin = np.isfinite(m_flow)

    def mk6(Q, ivt_ov=None):
        s_ivt = Q["ivt"] if ivt_ov is None else ivt_ov
        return {
            "i": Q["i"], "v": Q["v"], "t": Q["t"],
            "iv": pool_pairs(s_ivt, t_to_iv, n_iv),
            "it": pool_pairs(s_ivt, t_to_it, n_it),
            "ivt": s_ivt,
        }

    # Simplex prob & logit streams (unified hCal WITH Q_logit_ivt)
    P_base = tune_simplex_filter(P_list, "single", lab, video, val_slices, seqs, vav, tev, g3)
    Q_on = tune_simplex_filter(P_list, "online", lab, video, val_slices, seqs, vav, tev, g3)
    Q_off = tune_simplex_filter(P_list, "offline", lab, video, val_slices, seqs, vav, tev, g3)
    Q_lon = tune_simplex_filter(L_list, "online", lab, video, val_slices, seqs, vav, tev, g3, is_logit=True)
    Q_loff = tune_simplex_filter(L_list, "offline", lab, video, val_slices, seqs, vav, tev, g3, is_logit=True)

    # Multi-scale bi-EMA on the tuned single-frame stream P_base
    Q_sbox, Q_gaus, Q_bi, Q_msbi = {}, {}, {}, {}
    for c in COMPS:
        w_opt = max((video_map(video[va], lab[c][va], sym_boxcar(P_base[c], w, seqs, vav)[va]), w) for w in (3, 5, 7, 9, 13, 17))[1]
        Q_sbox[c] = sym_boxcar(P_base[c], w_opt, seqs, vav + tev)
        sg_opt = max((video_map(video[va], lab[c][va], sym_gaussian(P_base[c], sg, seqs, vav)[va]), sg) for sg in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0))[1]
        Q_gaus[c] = sym_gaussian(P_base[c], sg_opt, seqs, vav + tev)
        a_bi = max((video_map(video[va], lab[c][va], bi_ema(P_base[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
        Q_bi[c] = bi_ema(P_base[c], a_bi, seqs, vav + tev)
        bi_cache = {a_: bi_ema(P_base[c], a_, seqs, vav) for a_ in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7)}
        best_sc, best_ms = -1.0, (a_bi, a_bi, 1.0)
        for a1 in (0.05, 0.1, 0.2):
            for a2 in (0.35, 0.5, 0.7):
                for l1 in (0.25, 0.5, 0.75):
                    mix = l1 * bi_cache[a1][va] + (1.0 - l1) * bi_cache[a2][va]
                    sc = video_map(video[va], lab[c][va], mix)
                    if sc > best_sc:
                        best_sc, best_ms = sc, (a1, a2, l1)
        a1, a2, l1 = best_ms
        Q_msbi[c] = l1 * bi_ema(P_base[c], a1, seqs, vav + tev) + (1.0 - l1) * bi_ema(P_base[c], a2, seqs, vav + tev)

    # Causal filters on P_base
    Q_cbox, Q_cmed, Q_s1, Q_s2m_v, Q_s2m_30, Q_s2p_v, Q_s2p_f = {}, {}, {}, {}, {}, {}, {}
    for c in COMPS:
        w_opt = max((video_map(video[va], lab[c][va], causal_boxcar(P_base[c], w, seqs, vav)[va]), w) for w in (3, 5, 7, 9, 13))[1]
        Q_cbox[c] = causal_boxcar(P_base[c], w_opt, seqs, vav + tev)
        w_m = max((video_map(video[va], lab[c][va], causal_median(P_base[c], w, seqs, vav)[va]), w) for w in (3, 5, 7, 9))[1]
        Q_cmed[c] = causal_median(P_base[c], w_m, seqs, vav + tev)
        a_s1 = max((video_map(video[va], lab[c][va], ema(P_base[c], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
        Q_s1[c] = ema(P_base[c], np.full(len(video), a_s1), seqs, vav + tev)

        best_sc, best_p = -1.0, (a_s1, 200.0)
        for a_ in (0.15, 0.2, 0.3, 0.4, 0.5):
            for m0 in (20.0, 30.0, 45.0, 60.0, 90.0, 135.0, 200.0):
                at = np.full(len(video), a_)
                at[m_fin] = a_ / (1.0 + (m_flow[m_fin] / m0) ** 2)
                sc = video_map(video[va], lab[c][va], ema(P_base[c], at, seqs, vav)[va])
                if sc > best_sc:
                    best_sc, best_p = sc, (a_, m0)
        a_, m0 = best_p
        at = np.full(len(video), a_)
        at[m_fin] = a_ / (1.0 + (m_flow[m_fin] / m0) ** 2)
        Q_s2m_v[c] = ema(P_base[c], at, seqs, vav + tev)
        at30 = np.full(len(video), a_s1)
        at30[m_fin] = a_s1 / (1.0 + (m_flow[m_fin] / 30.0) ** 2)
        Q_s2m_30[c] = ema(P_base[c], at30, seqs, vav + tev)

        best_sc, best_p = -1.0, (a_s1, 0.0, 45.0)
        for a_ in (0.15, 0.2, 0.3, 0.4):
            for beta in (0.0, 0.1, 0.2, 0.35, 0.5):
                for m0 in (30.0, 45.0, 60.0):
                    at = np.full(len(video), a_)
                    at[m_fin] = np.minimum(1.0, a_ + beta * ((m_flow[m_fin] / m0) ** 2) / (1.0 + (m_flow[m_fin] / m0) ** 2))
                    sc = video_map(video[va], lab[c][va], ema(P_base[c], at, seqs, vav)[va])
                    if sc > best_sc:
                        best_sc, best_p = sc, (a_, beta, m0)
        a_, beta, m0 = best_p
        at = np.full(len(video), a_)
        at[m_fin] = np.minimum(1.0, a_ + beta * ((m_flow[m_fin] / m0) ** 2) / (1.0 + (m_flow[m_fin] / m0) ** 2))
        Q_s2p_v[c] = ema(P_base[c], at, seqs, vav + tev)
        atf = np.full(len(video), a_s1)
        atf[m_fin] = np.minimum(1.0, a_s1 + 0.25 * ((m_flow[m_fin] / 45.0) ** 2) / (1.0 + (m_flow[m_fin] / 45.0) ** 2))
        Q_s2p_f[c] = ema(P_base[c], atf, seqs, vav + tev)

    filt_50, q5_all, q5_tr, q5_st = {}, {}, {}, {}
    q5m = te & (qbin == 4)
    for fname, Q in (
        ("single_frame", P_base), ("causal_boxcar", Q_cbox), ("causal_median", Q_cmed),
        ("causal_ema_S1", Q_s1), ("motion_disc_S2minus_val", Q_s2m_v), ("motion_disc_S2minus_m30", Q_s2m_30),
        ("prop3_hazard_boost_S2plus_val", Q_s2p_v), ("prop3_hazard_boost_S2plus_fix", Q_s2p_f),
        ("offline_sym_boxcar", Q_sbox), ("offline_gaussian", Q_gaus),
        ("offline_bi_ema", Q_bi), ("offline_multiscale_bi_ema", Q_msbi),
    ):
        filt_50[fname] = {c: video_map(video[te], lab[c][te], Q[c][te]) for c in COMPS}
        q5_all[fname] = float(np.nanmean(classwise(lab["i"][q5m], Q["i"][q5m])))
        q5_tr[fname] = float(np.nanmean(classwise(lab["i"][q5m & step_chg], Q["i"][q5m & step_chg])))
        q5_st[fname] = float(np.nanmean(classwise(lab["i"][q5m & (~step_chg)], Q["i"][q5m & (~step_chg)])))

    # Unified hCal evaluations (both prob-only and prob+logit consistent!)
    hcal_50, hcal_45, hcal_params = {}, {}, {}
    for tag, Qd, Ql in (
        ("simplex_online_prob_only", Q_on, None),
        ("simplex_online_unified", Q_on, Q_lon["ivt"]),
        ("simplex_offline_prob_only", Q_off, None),
        ("simplex_offline_unified", Q_off, Q_loff["ivt"]),
        ("simplex_logit_offline", Q_loff, None),
        ("multiscale_bi_ema_unified", Q_msbi, Q_loff["ivt"]),
    ):
        s_ivt, prm = apply_unified_hcal(Qd, Ql, trv, vav, video, val_slices, lab, maps)
        p6 = mk6(Qd, s_ivt)
        hcal_50[tag] = eval_6(video, te, lab6, p6)
        hcal_45[tag] = eval_6(video, te, lab6, p6, extra=is_t45)
        hcal_params[tag] = prm

    # Fusion operators (offline) under identical budget
    P_unif = {c: sum(P[c] for P in P_list) / len(P_list) for c in COMPS}
    L_unif = {c: sig(sum(L[c] for L in L_list) / len(L_list)) for c in COMPS}
    P_max = {c: np.maximum(np.maximum(P_list[0][c], P_list[1][c]), P_list[2][c]) for c in COMPS}
    P_ent = {c: entropy_weighted_fusion([P[c] for P in P_list]) for c in COMPS}
    P_rank = {c: rank_average_fusion([P[c] for P in P_list], seqs, vav + tev) for c in COMPS}
    P_tcal = {}
    for c in COMPS:
        temps = [fit_temp_val(L[c][va], lab[c][va]) for L in L_list]
        P_tcal[c] = sum(sig(L[c] / T) for L, T in zip(L_list, temps)) / len(L_list)

    ops_50, ops_45 = {}, {}
    for op_name, P_op in (
        ("uniform_prob", P_unif), ("logit_geom_pool", L_unif),
        ("temp_calibrated", P_tcal), ("entropy_weighted", P_ent),
        ("max_pooling", P_max), ("rank_average", P_rank),
    ):
        Q = {}
        for c in COMPS:
            a_opt = max((video_map(video[va], lab[c][va], bi_ema(P_op[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            Q[c] = bi_ema(P_op[c], a_opt, seqs, vav + tev)
        s_ivt, _ = apply_unified_hcal(Q, None, trv, vav, video, val_slices, lab, maps)
        p6 = mk6(Q, s_ivt)
        ops_50[op_name] = eval_6(video, te, lab6, p6)
        ops_45[op_name] = eval_6(video, te, lab6, p6, extra=is_t45)
    ops_50["simplex_prob_unified"] = hcal_50["simplex_offline_unified"]
    ops_45["simplex_prob_unified"] = hcal_45["simplex_offline_unified"]
    ops_50["simplex_logit"] = hcal_50["simplex_logit_offline"]
    ops_45["simplex_logit"] = hcal_45["simplex_logit_offline"]

    # Sensitivity sweep on uniform stream of this budget
    sens = {sk: {} for sk in ("on_i", "off_i", "on_v", "off_v")}
    for a_ in A_GRID:
        sens["on_i"][str(a_)] = video_map(video[te], lab["i"][te], ema(P_unif["i"], np.full(len(video), a_), seqs, tev)[te])
        sens["off_i"][str(a_)] = video_map(video[te], lab["i"][te], bi_ema(P_unif["i"], a_, seqs, tev)[te])
        sens["on_v"][str(a_)] = video_map(video[te], lab["v"][te], ema(P_unif["v"], np.full(len(video), a_), seqs, tev)[te])
        sens["off_v"][str(a_)] = video_map(video[te], lab["v"][te], bi_ema(P_unif["v"], a_, seqs, tev)[te])

    # Q5 instrument AP of final streams
    q5_i = {
        "single": float(np.nanmean(classwise(lab["i"][q5m], P_base["i"][q5m]))),
        "online": float(np.nanmean(classwise(lab["i"][q5m], Q_on["i"][q5m]))),
        "offline": float(np.nanmean(classwise(lab["i"][q5m], Q_off["i"][q5m]))),
        "ms_offline": float(np.nanmean(classwise(lab["i"][q5m], Q_msbi["i"][q5m]))),
    }
    return {
        "hcal_50": hcal_50, "hcal_45": hcal_45, "hcal_params": hcal_params,
        "ops_50": ops_50, "ops_45": ops_45,
        "filt_50": filt_50, "q5_all": q5_all, "q5_tr": q5_tr, "q5_st": q5_st,
        "sens": sens, "q5_i": q5_i,
        "calib_i": {"1f": P_base["i"][te_ix].astype(np.float32), "on": Q_on["i"][te_ix].astype(np.float32), "off": Q_off["i"][te_ix].astype(np.float32)},
        "calib_v": {"1f": P_base["v"][te_ix].astype(np.float32), "on": Q_on["v"][te_ix].astype(np.float32), "off": Q_off["v"][te_ix].astype(np.float32)},
    }


def load_ctx():
    kit = ROOT / "data/offline_kit"
    arch = ROOT / "results/logits_archive"
    c50_root = kit / "data/cholect50"
    mirror = kit / "mirror"
    stageA_csv = kit / "results/cholect50_stageA_raft/ego_metrics_raft.csv"

    maps = load_maps(c50_root)
    iv_pairs, it_pairs, t_to_iv, t_to_it = build_pair_maps(maps)
    lab = load_frames(c50_root, mirror, maps)
    video, frame = lab["video"], lab["frame"]
    lab6 = {
        "i": lab["i"], "v": lab["v"], "t": lab["t"], "ivt": lab["ivt"],
        "iv": pool_pairs(lab["ivt"], t_to_iv, len(iv_pairs)),
        "it": pool_pairs(lab["ivt"], t_to_it, len(it_pairs)),
    }
    is_t45 = np.array([v not in CHOLECT45_EXCL for v in video])
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}

    eg = pd.read_csv(stageA_csv, usecols=["video", "frame", "flow_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame])
    )
    m_flow = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    edges = np.array(json.loads((arch / "bins_raft.json").read_text())["edges"])
    qbin = np.where(np.isfinite(m_flow), np.searchsorted(edges, np.nan_to_num(m_flow), side="right"), -1)

    key_idx = {(v, int(f)): i for i, (v, f) in enumerate(zip(video, frame))}
    prev_idx = np.array([key_idx.get((v, int(f) - 1), -1) for v, f in zip(video, frame)])
    has_prev = prev_idx >= 0
    step_chg = np.zeros(len(video), dtype=bool)
    step_chg[has_prev] = (lab["i"][has_prev] != lab["i"][prev_idx[has_prev]]).any(axis=1)

    return arch, {
        "base": (video, lab, lab6, is_t45, seqs, qbin, m_flow, step_chg, maps),
        "maps": (t_to_iv, t_to_it, len(iv_pairs), len(it_pairs), simplex_grid_3()),
    }


def run_one_worker(k: int, bud: str, tmp_dir: Path):
    tk = time.perf_counter()
    arch, ctx = load_ctx()
    video, lab, lab6, is_t45, seqs, qbin, m_flow, step_chg, maps = ctx["base"]
    t_to_iv, t_to_it, n_iv, n_it, _ = ctx["maps"]
    trv, vav, tev = split(k)
    val_slices = [np.where(video == v)[0] for v in vav]
    te_m = np.isin(video, tev)

    zc = np.load(arch / f"logits_convnext_tiny_fold{k}_seed0.npz")
    zs = np.load(arch / f"logits_swin_t_fold{k}_seed0.npz")
    Lc = {c: zc[c].astype(np.float64) for c in COMPS}
    Pc = {c: sig(Lc[c]) for c in COMPS}
    Ls = {c: zs[c].astype(np.float64) for c in COMPS}
    Ps = {c: sig(Ls[c]) for c in COMPS}

    tmp_dir.mkdir(parents=True, exist_ok=True)
    if bud == "M2":
        g2 = simplex_grid_2()
        Q2_on = tune_simplex_filter([Pc, Ps], "online", lab, video, val_slices, seqs, vav, tev, g2)
        Q2_off = tune_simplex_filter([Pc, Ps], "offline", lab, video, val_slices, seqs, vav, tev, g2)
        Q2_lon = tune_simplex_filter([Lc, Ls], "online", lab, video, val_slices, seqs, vav, tev, g2, is_logit=True)
        Q2_loff = tune_simplex_filter([Lc, Ls], "offline", lab, video, val_slices, seqs, vav, tev, g2, is_logit=True)
        m2_50, m2_45 = {}, {}
        for tag, Qd, Ql in (
            ("online_prob_only", Q2_on, None), ("online_unified", Q2_on, Q2_lon["ivt"]),
            ("offline_prob_only", Q2_off, None), ("offline_unified", Q2_off, Q2_loff["ivt"]),
        ):
            s_ivt, _ = apply_unified_hcal(Qd, Ql, trv, vav, video, val_slices, lab, maps)
            p6 = {
                "i": Qd["i"], "v": Qd["v"], "t": Qd["t"],
                "iv": pool_pairs(s_ivt, t_to_iv, n_iv),
                "it": pool_pairs(s_ivt, t_to_it, n_it),
                "ivt": s_ivt,
            }
            m2_50[tag] = eval_6(video, te_m, lab6, p6)
            m2_45[tag] = eval_6(video, te_m, lab6, p6, extra=is_t45)
        out_obj = {"hcal_50": m2_50, "hcal_45": m2_45}
        (tmp_dir / f"{bud}_fold{k}.json").write_text(json.dumps(out_obj), encoding="utf-8")
    else:
        if bud == "M3":
            zr0 = np.load(arch / f"logits_resnet50_fold{k}_seed0.npz")
            Lr = {c: zr0[c].astype(np.float64) for c in COMPS}
            Pr = {c: sig(Lr[c]) for c in COMPS}
        else:
            zr = [np.load(arch / f"logits_resnet50_fold{k}_seed{s}.npz") for s in (0, 1, 2)]
            Lr = {c: np.mean([z[c].astype(np.float64) for z in zr], 0) for c in COMPS}
            Pr = {c: np.mean([sig(z[c].astype(np.float64)) for z in zr], 0) for c in COMPS}
        fd = run_budget_suite([Lr, Lc, Ls], [Pr, Pc, Ps], bud, k, ctx)
        ci = fd.pop("calib_i")
        cv = fd.pop("calib_v")
        np.savez_compressed(
            tmp_dir / f"{bud}_fold{k}_calib.npz",
            i_1f=ci["1f"], i_on=ci["on"], i_off=ci["off"],
            v_1f=cv["1f"], v_on=cv["on"], v_off=cv["off"],
        )
        (tmp_dir / f"{bud}_fold{k}.json").write_text(json.dumps(fd), encoding="utf-8")
    print(f"[worker {bud} fold {k}/5] done in {time.perf_counter()-tk:.1f}s", flush=True)


def aggregate_all(tmp_dir: Path, out_json: Path, t0: float):
    _, ctx = load_ctx()
    video, lab, lab6, is_t45, _, qbin, _, _, _ = ctx["base"]
    per_fold = {"M2": [], "M3": [], "M5": []}
    te_indices = []
    for k in range(1, 6):
        _, _, tev = split(k)
        te_indices.append(np.where(np.isin(video, tev))[0])
        per_fold["M2"].append(json.loads((tmp_dir / f"M2_fold{k}.json").read_text(encoding="utf-8")))
        for bud in ("M3", "M5"):
            fd = json.loads((tmp_dir / f"{bud}_fold{k}.json").read_text(encoding="utf-8"))
            cz = np.load(tmp_dir / f"{bud}_fold{k}_calib.npz")
            fd["calib_i"] = {"1f": cz["i_1f"], "on": cz["i_on"], "off": cz["i_off"]}
            fd["calib_v"] = {"1f": cz["v_1f"], "on": cz["v_on"], "off": cz["v_off"]}
            per_fold[bud].append(fd)

    def agg_nested(fd_list, key_name, subkeys):
        out = {}
        for name in fd_list[0][key_name]:
            out[name] = {}
            for sk in subkeys:
                vals = [f[key_name][name][sk] for f in fd_list]
                out[name][sk] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "per_fold": vals}
        return out

    def agg_scalar(fd_list, key_name):
        out = {}
        for name in fd_list[0][key_name]:
            vals = [f[key_name][name] for f in fd_list]
            out[name] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "per_fold": vals}
        return out

    idx_all = np.concatenate(te_indices)
    Yi_all, Yv_all, Qb_all = lab["i"][idx_all], lab["v"][idx_all], qbin[idx_all]
    res = {
        "meta": {
            "n_frames_t50": int(len(video)),
            "n_frames_t45": int(is_t45.sum()),
            "source_archive": "results/logits_archive (25 verified .npz files)",
            "hcal_grid": "zeta in {0,0.25,0.5,0.75,1}, g0 in {0.5,0.65,0.8,1}, 4 omega triples",
        },
        "M2": {
            "cholect50": agg_nested(per_fold["M2"], "hcal_50", lab6.keys()),
            "cholect45": agg_nested(per_fold["M2"], "hcal_45", lab6.keys()),
        },
    }
    for bud in ("M3", "M5"):
        fl = per_fold[bud]
        calib = {"instrument": {}, "verb": {}}
        for task, Yt, ckey in (("instrument", Yi_all, "calib_i"), ("verb", Yv_all, "calib_v")):
            for mk in ("1f", "on", "off"):
                Pcat = np.concatenate([f[ckey][mk] for f in fl])
                calib[task][mk] = {}
                for tag, mask in (("all", Qb_all >= 0), ("Q1", Qb_all == 0), ("Q5", Qb_all == 4)):
                    br, ece = brier_and_ece(Yt[mask], Pcat[mask])
                    calib[task][mk][tag] = {"brier": br, "ece": ece}
        sens = {
            sk: {str(a_): {"mean": float(np.mean([f["sens"][sk][str(a_)] for f in fl])), "sd": float(np.std([f["sens"][sk][str(a_)] for f in fl], ddof=1))} for a_ in A_GRID}
            for sk in ("on_i", "off_i", "on_v", "off_v")
        }
        res[bud] = {
            "cholect50": agg_nested(fl, "hcal_50", lab6.keys()),
            "cholect45": agg_nested(fl, "hcal_45", lab6.keys()),
            "ops_cholect50": agg_nested(fl, "ops_50", lab6.keys()),
            "ops_cholect45": agg_nested(fl, "ops_45", lab6.keys()),
            "temporal_filters_cholect50": agg_nested(fl, "filt_50", COMPS),
            "temporal_filters_q5_all": agg_scalar(fl, "q5_all"),
            "temporal_filters_q5_trans": agg_scalar(fl, "q5_tr"),
            "temporal_filters_q5_stat": agg_scalar(fl, "q5_st"),
            "q5_i": agg_scalar(fl, "q5_i"),
            "calibration_brier_ece": calib,
            "gain_sensitivity": sens,
            "hcal_params": [f["hcal_params"] for f in fl],
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n[DONE] Unified M2/M3/M5 ablation written to {out_json} in {time.perf_counter()-t0:.1f}s", flush=True)
    for bud in ("M2", "M3", "M5"):
        print(f"\n=== {bud} CholecT50 ===")
        for k2, v2 in res[bud]["cholect50"].items():
            print(f"  {k2:28s}: " + " ".join(f"{m.upper()}={v2[m]['mean']*100:5.2f}±{v2[m]['sd']*100:4.2f}" for m in ("i","v","t","iv","it","ivt")))
        print(f"=== {bud} CholecT45 ===")
        for k2, v2 in res[bud]["cholect45"].items():
            print(f"  {k2:28s}: " + " ".join(f"{m.upper()}={v2[m]['mean']*100:5.2f}±{v2[m]['sd']*100:4.2f}" for m in ("i","v","t","iv","it","ivt")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("FOLD", "BUDGET"))
    ap.add_argument("--tmp-dir", default=str(ROOT / "results/fusion_and_hazard/_tmp_p1_2"))
    ap.add_argument("--max-procs", type=int, default=12)
    args = ap.parse_args()
    t0 = time.perf_counter()
    tmp_dir = Path(args.tmp_dir)
    out_json = ROOT / "results/fusion_and_hazard/unified_m3_m5_ablation.json"

    if args.worker:
        run_one_worker(int(args.worker[0]), args.worker[1], tmp_dir)
        return

    tmp_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(k, bud) for bud in ("M3", "M5", "M2") for k in range(1, 6)]
    pending = []
    for k, bud in tasks:
        done_f = tmp_dir / f"{bud}_fold{k}.json"
        calib_f = tmp_dir / f"{bud}_fold{k}_calib.npz"
        if done_f.exists() and (bud == "M2" or calib_f.exists()):
            continue
        pending.append((k, bud))
    print(f"Launching {len(pending)} workers (max_procs={args.max_procs})...", flush=True)
    active = []
    while pending or active:
        while pending and len(active) < args.max_procs:
            k, bud = pending.pop(0)
            p = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(k), bud, "--tmp-dir", str(tmp_dir)])
            active.append(((k, bud), p))
        still = []
        for item, p in active:
            rc = p.poll()
            if rc is None:
                still.append((item, p))
            elif rc != 0:
                raise RuntimeError(f"Worker {item} failed with exit code {rc}")
        active = still
        if active:
            time.sleep(2.0)
    aggregate_all(tmp_dir, out_json, t0)


if __name__ == "__main__":
    main()
