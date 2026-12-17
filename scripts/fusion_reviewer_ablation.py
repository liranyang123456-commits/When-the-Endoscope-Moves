"""Reviewer-Grade Information Fusion Ablation, Calibration & Sensitivity Suite.

Runs strictly leak-free under the official 5-fold CV protocol on CholecT50 & CholecT45
using the saved 5-fold logits of ResNet-50 (3 seeds), ConvNeXt-T, and Swin-T:
  1. Equal-budget (M=3) homogeneous (3x R50) vs. heterogeneous (1x R50 + 1x CNX + 1x Swin)
     and full 7-subset backbone ablation.
  2. Information fusion operator comparison (Uniform, Simplex Prob., Logit/Geom.,
     Temperature-Calibrated, Entropy-Weighted, Max/Rank) on 3-backbone streams.
  3. Temporal filter family ablation (Boxcar, Median, Gaussian, Causal EMA S1,
     Motion-Discounted S2-, Prop.3 Hazard-Boosted S2+, Zero-Phase bi-EMA,
     Multi-Scale bi-EMA, plus 2-Stage MS-TCN / TeCNO-style neural baseline on GPU).
  4. Calibration reliability audit (Brier score & 15-bin ECE across All / Q1 / Q5).
  5. EMA / bi-EMA gain sensitivity sweep across a in [0.05, 1.0].

Outputs: results/fusion_and_hazard/reviewer_ablation.json
"""
from __future__ import annotations

import glob
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import ap_binary, classwise, load_maps, video_map  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402
from motion_smoothing import A_GRID, ema, paired_t, perm_test  # noqa: E402
from fusion_multibackbone import bi_ema, simplex_grid_2, simplex_grid_3  # noqa: E402

COMPS = ("i", "v", "t", "ivt")
NC = {"i": 6, "v": 10, "t": 15, "ivt": 100}
CHOLECT45_EXCL = {"VID92", "VID96", "VID103", "VID110", "VID111"}
G = {}


def sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def build_pair_maps(maps: np.ndarray):
    iv_pairs = sorted({(int(r[1]), int(r[2])) for r in maps})
    it_pairs = sorted({(int(r[1]), int(r[3])) for r in maps})
    iv_idx = {p: i for i, p in enumerate(iv_pairs)}
    it_idx = {p: i for i, p in enumerate(it_pairs)}
    t_to_iv = np.array([iv_idx[(int(r[1]), int(r[2]))] for r in maps], dtype=np.int64)
    t_to_it = np.array([it_idx[(int(r[1]), int(r[3]))] for r in maps], dtype=np.int64)
    return iv_pairs, it_pairs, t_to_iv, t_to_it


def pool_pairs(arr_ivt: np.ndarray, t_to_pair: np.ndarray, n_pairs: int) -> np.ndarray:
    out = np.zeros((len(arr_ivt), n_pairs), dtype=np.float32)
    for p in range(n_pairs):
        out[:, p] = arr_ivt[:, t_to_pair == p].max(axis=1)
    return out


def fast_vmap_sliced(val_y, val_pos, pred_list) -> float:
    n_c = val_y[0].shape[1]
    per_v = np.full((len(val_y), n_c), np.nan, dtype=np.float64)
    for vi in range(len(val_y)):
        yv, sv = val_y[vi], pred_list[vi]
        for j in val_pos[vi]:
            per_v[vi, j] = ap_binary(yv[:, j], sv[:, j])
    with np.errstate(all="ignore"):
        return float(np.nanmean(np.nanmean(per_v, axis=0)))


def eval_6(video, sel, lab6, pred6, extra=None):
    m = sel if extra is None else (sel & extra)
    return {k: video_map(video[m], lab6[k][m], pred6[k][m]) for k in ("i", "v", "t", "iv", "it", "ivt")}


def causal_boxcar(P: np.ndarray, w: int, seqs: dict, vids) -> np.ndarray:
    out = P.copy()
    for v in vids:
        ix = seqs[v]
        arr = P[ix]
        cs = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(arr, axis=0)])
        t_idx = np.arange(len(ix))
        starts = np.maximum(0, t_idx - w + 1)
        counts = (t_idx - starts + 1)[:, None]
        out[ix] = (cs[t_idx + 1] - cs[starts]) / counts
    return out


def sym_boxcar(P: np.ndarray, w: int, seqs: dict, vids) -> np.ndarray:
    out = P.copy()
    rad = w // 2
    for v in vids:
        ix = seqs[v]
        arr = P[ix]
        n = len(ix)
        cs = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(arr, axis=0)])
        t_idx = np.arange(n)
        s = np.maximum(0, t_idx - rad)
        e = np.minimum(n, t_idx + rad + 1)
        out[ix] = (cs[e] - cs[s]) / (e - s)[:, None]
    return out


def causal_median(P: np.ndarray, w: int, seqs: dict, vids) -> np.ndarray:
    out = P.copy()
    for v in vids:
        ix = seqs[v]
        arr = P[ix]
        n = len(ix)
        res = np.empty_like(arr)
        for t in range(n):
            s = max(0, t - w + 1)
            res[t] = np.median(arr[s:t + 1], axis=0)
        out[ix] = res
    return out


def sym_gaussian(P: np.ndarray, sigma: float, seqs: dict, vids) -> np.ndarray:
    rad = max(1, int(round(3.0 * sigma)))
    ks = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (ks / sigma) ** 2)
    ker /= ker.sum()
    out = P.copy()
    for v in vids:
        ix = seqs[v]
        arr = P[ix]
        pad = np.pad(arr, ((rad, rad), (0, 0)), mode="edge")
        res = np.zeros_like(arr)
        for offset, weight in enumerate(ker):
            res += weight * pad[offset:offset + len(ix)]
        out[ix] = res
    return out


def fit_temp_val(L_val: np.ndarray, Y_val: np.ndarray) -> float:
    best_nll, best_T = 1e18, 1.0
    for T in (0.5, 0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0):
        p = np.clip(sig(L_val / T), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(Y_val * np.log(p) + (1.0 - Y_val) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_T = nll, T
    return best_T


def entropy_weighted_fusion(P_list: list[np.ndarray]) -> np.ndarray:
    # Weight each model inversely to its binary predictive entropy (higher confidence -> higher weight)
    eps = 1e-6
    ws = []
    for P in P_list:
        pc = np.clip(P, eps, 1.0 - eps)
        H = -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc)) / np.log(2.0)
        ws.append(np.clip(1.0 - H, 0.05, 1.0))
    wsum = sum(ws)
    return sum(w * P for w, P in zip(ws, P_list)) / wsum


def rank_average_fusion(P_list: list[np.ndarray], seqs: dict, vids) -> np.ndarray:
    # Per-video percentile rank fusion
    out = np.zeros_like(P_list[0])
    for v in vids:
        ix = seqs[v]
        n = len(ix)
        acc = np.zeros((n, P_list[0].shape[1]), dtype=np.float64)
        for P in P_list:
            arr = P[ix]
            order = np.argsort(arr, axis=0)
            ranks = np.empty_like(arr)
            rgrid = np.linspace(0.0, 1.0, n)[:, None]
            np.put_along_axis(ranks, order, np.broadcast_to(rgrid, arr.shape), axis=0)
            acc += ranks
        out[ix] = acc / len(P_list)
    return out


def brier_and_ece(Y: np.ndarray, P: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    y = Y.ravel().astype(np.float64)
    p = np.clip(P.ravel().astype(np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            m = (p >= edges[b]) & (p < edges[b + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return brier, float(ece)


def run_fold_cpu(k: int) -> dict:
    video, lab, lab6, is_t45 = G["video"], G["lab"], G["lab6"], G["is_t45"]
    seqs, qbin, m_flow, step_chg = G["seqs"], G["qbin"], G["m_flow"], G["step_chg"]
    maps, t_to_iv, t_to_it, n_iv, n_it = G["maps"], G["t_to_iv"], G["t_to_it"], G["n_iv"], G["n_it"]
    rn_dir, cn_dir, sw_dir, g2, g3 = G["rn_dir"], G["cn_dir"], G["sw_dir"], G["g2"], G["g3"]

    trv, vav, tev = split(k)
    va, te = np.isin(video, vav), np.isin(video, tev)
    val_slices = [np.where(video == v)[0] for v in vav]
    te_ix = np.where(te)[0]

    zr = [np.load(f) for f in sorted(glob.glob(str(rn_dir / f"logits_resnet50_fold{k}_seed*.npz")))]
    zc = np.load(cn_dir / f"logits_convnext_tiny_fold{k}_seed0.npz")
    zs = np.load(sw_dir / f"logits_swin_t_fold{k}_seed0.npz")

    Lr_s0 = {c: zr[0][c].astype(np.float64) for c in COMPS}
    Pr_s0 = {c: sig(Lr_s0[c]) for c in COMPS}
    Lr_3s = {c: np.mean([z[c].astype(np.float64) for z in zr], 0) for c in COMPS}
    Pr_3s = {c: np.mean([sig(z[c].astype(np.float64)) for z in zr], 0) for c in COMPS}
    Lc = {c: zc[c].astype(np.float64) for c in COMPS}
    Pc = {c: sig(Lc[c]) for c in COMPS}
    Ls = {c: zs[c].astype(np.float64) for c in COMPS}
    Ps = {c: sig(Ls[c]) for c in COMPS}

    def mk6(Q, ivt_ov=None):
        s_ivt = Q["ivt"] if ivt_ov is None else ivt_ov
        return {
            "i": Q["i"], "v": Q["v"], "t": Q["t"],
            "iv": pool_pairs(s_ivt, t_to_iv, n_iv),
            "it": pool_pairs(s_ivt, t_to_it, n_it),
            "ivt": s_ivt,
        }

    def tune_k(P_list, mode):
        out = {}
        grid = g2 if len(P_list) == 2 else (g3 if len(P_list) == 3 else [(1.0,)])
        for c in COMPS:
            val_y = [lab[c][sl] for sl in val_slices]
            val_pos = [np.where(yv.sum(0) > 0)[0] for yv in val_y]
            ac = (None,) if mode == "single" else A_GRID
            best_sc, best_cfg = -1.0, None
            for a_ in ac:
                if mode == "single":
                    st = [[P[c][sl] for sl in val_slices] for P in P_list]
                elif mode == "online":
                    st = [[ema(P[c], np.full(len(video), a_), seqs, vav)[sl] for sl in val_slices] for P in P_list]
                else:
                    st = [[bi_ema(P[c], a_, seqs, vav)[sl] for sl in val_slices] for P in P_list]
                for ws in grid:
                    pv = [sum(w * st[j][i] for j, w in enumerate(ws)) for i in range(len(vav))]
                    sc = fast_vmap_sliced(val_y, val_pos, pv)
                    if sc > best_sc:
                        best_sc, best_cfg = sc, (ws, a_)
            ws, a_opt = best_cfg
            X = sum(w * P[c] for w, P in zip(ws, P_list))
            if mode == "single":
                out[c] = X
            elif mode == "online":
                out[c] = ema(X, np.full(len(video), a_opt), seqs, vav + tev)
            else:
                out[c] = bi_ema(X, a_opt, seqs, vav + tev)
        return out

    def apply_hcal(Q_dict, Q_logit_ivt=None):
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
        lams = (1.0,) if Q_logit_ivt is None else (0.0, 0.25, 0.5, 0.75, 1.0)
        for lam in lams:
            base = lam * qIVT_p + (1.0 - lam) * qIVT_l
            b_v = [np.log(np.clip(base[sl], eps, 1.0)) for sl in val_slices]
            for g0 in (0.5, 0.65, 0.8, 1.0):
                for wi, wv, wt in [(0.33, 0.33, 0.34), (0.5, 0.25, 0.25), (0.2, 0.4, 0.4), (0.4, 0.3, 0.3)]:
                    pv = [np.exp(g0 * b_v[i] + (1.0 - g0) * (wi * li_v[i] + wv * lv_v[i] + wt * lt_v[i])) * prior_boost for i in range(len(vav))]
                    sc = fast_vmap_sliced(val_y, val_pos, pv)
                    if sc > best_sc:
                        best_sc, best_p = sc, (lam, g0, wi, wv, wt)
        lam, g0, wi, wv, wt = best_p
        base = lam * qIVT_p + (1.0 - lam) * qIVT_l
        return np.exp(g0 * np.log(np.clip(base, eps, 1.0)) + (1.0 - g0) * (wi * np.log(qI) + wv * np.log(qV) + wt * np.log(qT))) * prior_boost

    # -----------------------------------------------------------------
    # 1. Equal-Budget (M=3) & Complete 7-Subset Backbone Ablation
    # -----------------------------------------------------------------
    subset_specs = {
        "r50_1seed": [Pr_s0],
        "r50_3seed_homog_M3": [Pr_3s],
        "cnx_1seed": [Pc],
        "swin_1seed": [Ps],
        "pair_r50_cnx": [Pr_s0, Pc],
        "pair_r50_swin": [Pr_s0, Ps],
        "pair_cnx_swin": [Pc, Ps],
        "hetero_M3_1each": [Pr_s0, Pc, Ps],
        "full_M5_3r50_cnx_swin": [Pr_3s, Pc, Ps],
    }
    subsets_50, subsets_45, subsets_q5 = {}, {}, {}
    for name, plist in subset_specs.items():
        for mode in ("online", "offline"):
            Q = tune_k(plist, mode)
            S_h = apply_hcal(Q)
            p6 = mk6(Q, S_h)
            tag = f"{name}__{mode}"
            subsets_50[tag] = eval_6(video, te, lab6, p6)
            subsets_45[tag] = eval_6(video, te, lab6, p6, extra=is_t45)
            subsets_q5[tag] = float(np.nanmean(classwise(lab["i"][te & (qbin == 4)], p6["i"][te & (qbin == 4)])))

    # Keep full 3-BB streams for downstream operator & filter tests
    Q3_on = tune_k([Pr_3s, Pc, Ps], "online")
    Q3_off = tune_k([Pr_3s, Pc, Ps], "offline")

    # -----------------------------------------------------------------
    # 2. Information Fusion Operator Ablation (on M=3 distinct families)
    # -----------------------------------------------------------------
    # Base single-frame probability/logit sets: (Pr_3s, Pc, Ps)
    P_unif = {c: (Pr_3s[c] + Pc[c] + Ps[c]) / 3.0 for c in COMPS}
    L_unif = {c: sig((Lr_3s[c] + Lc[c] + Ls[c]) / 3.0) for c in COMPS}
    P_max = {c: np.maximum(np.maximum(Pr_3s[c], Pc[c]), Ps[c]) for c in COMPS}
    P_ent = {c: entropy_weighted_fusion([Pr_3s[c], Pc[c], Ps[c]]) for c in COMPS}
    P_rank = {c: rank_average_fusion([Pr_3s[c], Pc[c], Ps[c]], seqs, vav + tev) for c in COMPS}
    # Temperature-calibrated probability fusion (temps fitted strictly on val)
    P_tcal = {}
    for c in COMPS:
        Tr = fit_temp_val(Lr_3s[c][va], lab[c][va])
        Tc = fit_temp_val(Lc[c][va], lab[c][va])
        Ts = fit_temp_val(Ls[c][va], lab[c][va])
        P_tcal[c] = (sig(Lr_3s[c] / Tr) + sig(Lc[c] / Tc) + sig(Ls[c] / Ts)) / 3.0

    op_50, op_45 = {}, {}
    for op_name, P_op in (
        ("uniform_prob", P_unif),
        ("logit_geom_pool", L_unif),
        ("temp_calibrated", P_tcal),
        ("entropy_weighted", P_ent),
        ("max_pooling", P_max),
        ("rank_average", P_rank),
    ):
        for mode in ("single", "online", "offline"):
            Q = {}
            for c in COMPS:
                if mode == "single":
                    Q[c] = P_op[c]
                elif mode == "online":
                    a_opt = max((video_map(video[va], lab[c][va], ema(P_op[c], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                    Q[c] = ema(P_op[c], np.full(len(video), a_opt), seqs, vav + tev)
                else:
                    a_opt = max((video_map(video[va], lab[c][va], bi_ema(P_op[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                    Q[c] = bi_ema(P_op[c], a_opt, seqs, vav + tev)
            S_h = apply_hcal(Q)
            p6 = mk6(Q, S_h)
            op_50[f"{op_name}__{mode}"] = eval_6(video, te, lab6, p6)
            op_45[f"{op_name}__{mode}"] = eval_6(video, te, lab6, p6, extra=is_t45)

    # Also add val-tuned simplex prob and val-tuned simplex logit
    Q3_lon = {c: sig(tune_k([Lr_3s, Lc, Ls], "online")[c]) for c in COMPS}
    Q3_loff = {c: sig(tune_k([Lr_3s, Lc, Ls], "offline")[c]) for c in COMPS}
    for tag, Qd, Ql in (
        ("simplex_prob__online", Q3_on, Q3_lon["ivt"]),
        ("simplex_prob__offline", Q3_off, Q3_loff["ivt"]),
        ("simplex_logit__online", Q3_lon, None),
        ("simplex_logit__offline", Q3_loff, None),
    ):
        p6 = mk6(Qd, apply_hcal(Qd, Ql))
        op_50[tag] = eval_6(video, te, lab6, p6)
        op_45[tag] = eval_6(video, te, lab6, p6, extra=is_t45)

    # -----------------------------------------------------------------
    # 3. Temporal Filter Family & Prop. 3 Hazard-Boosted Gain (on 3-BB)
    # -----------------------------------------------------------------
    # Use uniform 3-BB base (or val-tuned single-frame 3-BB base) for clean filter comparison
    P3_base = tune_k([Pr_3s, Pc, Ps], "single")
    filt_50, filt_q5_all, filt_q5_trans, filt_q5_stat = {}, {}, {}, {}
    m_fin = np.isfinite(m_flow)

    def eval_filt(fname, Q):
        filt_50[fname] = {c: video_map(video[te], lab[c][te], Q[c][te]) for c in COMPS}
        q5m = te & (qbin == 4)
        filt_q5_all[fname] = float(np.nanmean(classwise(lab["i"][q5m], Q["i"][q5m])))
        filt_q5_trans[fname] = float(np.nanmean(classwise(lab["i"][q5m & step_chg], Q["i"][q5m & step_chg])))
        filt_q5_stat[fname] = float(np.nanmean(classwise(lab["i"][q5m & (~step_chg)], Q["i"][q5m & (~step_chg)])))

    eval_filt("single_frame", P3_base)

    # Causal boxcar
    Q_cbox = {}
    for c in COMPS:
        w_opt = max((video_map(video[va], lab[c][va], causal_boxcar(P3_base[c], w, seqs, vav)[va]), w) for w in (3, 5, 7, 9, 13))[1]
        Q_cbox[c] = causal_boxcar(P3_base[c], w_opt, seqs, vav + tev)
    eval_filt("causal_boxcar", Q_cbox)

    # Causal median
    Q_cmed = {}
    for c in COMPS:
        w_opt = max((video_map(video[va], lab[c][va], causal_median(P3_base[c], w, seqs, vav)[va]), w) for w in (3, 5, 7, 9))[1]
        Q_cmed[c] = causal_median(P3_base[c], w_opt, seqs, vav + tev)
    eval_filt("causal_median", Q_cmed)

    # Constant causal EMA S1
    Q_s1 = {}
    a_s1 = {}
    for c in COMPS:
        a_opt = max((video_map(video[va], lab[c][va], ema(P3_base[c], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
        a_s1[c] = a_opt
        Q_s1[c] = ema(P3_base[c], np.full(len(video), a_opt), seqs, vav + tev)
    eval_filt("causal_ema_S1", Q_s1)

    # Motion-discounted EMA S2- (val-tuned & forced m0=30)
    Q_s2m, Q_s2m30 = {}, {}
    for c in COMPS:
        best_sc, best_p = -1.0, (a_s1[c], 200.0)
        for a_ in (0.15, 0.2, 0.3, 0.4, 0.5):
            for m0 in (20.0, 30.0, 45.0, 60.0, 90.0, 135.0, 200.0):
                at = np.full(len(video), a_)
                at[m_fin] = a_ / (1.0 + (m_flow[m_fin] / m0) ** 2)
                sc = video_map(video[va], lab[c][va], ema(P3_base[c], at, seqs, vav)[va])
                if sc > best_sc:
                    best_sc, best_p = sc, (a_, m0)
        a_, m0 = best_p
        at = np.full(len(video), a_)
        at[m_fin] = a_ / (1.0 + (m_flow[m_fin] / m0) ** 2)
        Q_s2m[c] = ema(P3_base[c], at, seqs, vav + tev)
        at30 = np.full(len(video), a_s1[c])
        at30[m_fin] = a_s1[c] / (1.0 + (m_flow[m_fin] / 30.0) ** 2)
        Q_s2m30[c] = ema(P3_base[c], at30, seqs, vav + tev)
    eval_filt("motion_disc_S2minus_val", Q_s2m)
    eval_filt("motion_disc_S2minus_m30", Q_s2m30)

    # Proposition 3 Hazard-Boosted Causal EMA S2+: gain INCREASES with motion!
    Q_s2p, Q_s2p_fixed = {}, {}
    for c in COMPS:
        best_sc, best_p = -1.0, (a_s1[c], 0.0, 45.0)
        for a_ in (0.15, 0.2, 0.3, 0.4):
            for beta in (0.0, 0.1, 0.2, 0.35, 0.5):
                for m0 in (30.0, 45.0, 60.0):
                    at = np.full(len(video), a_)
                    at[m_fin] = np.minimum(1.0, a_ + beta * ((m_flow[m_fin] / m0) ** 2) / (1.0 + (m_flow[m_fin] / m0) ** 2))
                    sc = video_map(video[va], lab[c][va], ema(P3_base[c], at, seqs, vav)[va])
                    if sc > best_sc:
                        best_sc, best_p = sc, (a_, beta, m0)
        a_, beta, m0 = best_p
        at = np.full(len(video), a_)
        at[m_fin] = np.minimum(1.0, a_ + beta * ((m_flow[m_fin] / m0) ** 2) / (1.0 + (m_flow[m_fin] / m0) ** 2))
        Q_s2p[c] = ema(P3_base[c], at, seqs, vav + tev)
        # Fixed Prop-3 boost (+0.25 at high motion, m0=45px) for direct Q5 transition contrast
        atf = np.full(len(video), a_s1[c])
        atf[m_fin] = np.minimum(1.0, a_s1[c] + 0.25 * ((m_flow[m_fin] / 45.0) ** 2) / (1.0 + (m_flow[m_fin] / 45.0) ** 2))
        Q_s2p_fixed[c] = ema(P3_base[c], atf, seqs, vav + tev)
    eval_filt("prop3_hazard_boost_S2plus_val", Q_s2p)
    eval_filt("prop3_hazard_boost_S2plus_fix", Q_s2p_fixed)

    # Offline symmetric filters: boxcar, Gaussian, bi-EMA, Multi-Scale bi-EMA
    Q_sbox, Q_gaus, Q_bi, Q_msbi = {}, {}, {}, {}
    for c in COMPS:
        w_opt = max((video_map(video[va], lab[c][va], sym_boxcar(P3_base[c], w, seqs, vav)[va]), w) for w in (3, 5, 7, 9, 13, 17))[1]
        Q_sbox[c] = sym_boxcar(P3_base[c], w_opt, seqs, vav + tev)
        sg_opt = max((video_map(video[va], lab[c][va], sym_gaussian(P3_base[c], sg, seqs, vav)[va]), sg) for sg in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0))[1]
        Q_gaus[c] = sym_gaussian(P3_base[c], sg_opt, seqs, vav + tev)
        a_bi = max((video_map(video[va], lab[c][va], bi_ema(P3_base[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
        Q_bi[c] = bi_ema(P3_base[c], a_bi, seqs, vav + tev)
        # Multi-scale bi-EMA: blend slow (long context) + fast (sharp transitions)
        bi_cache = {a_: bi_ema(P3_base[c], a_, seqs, vav) for a_ in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7)}
        best_sc, best_ms = -1.0, (a_bi, a_bi, 1.0)
        for a1 in (0.05, 0.1, 0.2):
            for a2 in (0.35, 0.5, 0.7):
                for l1 in (0.25, 0.5, 0.75):
                    mix = l1 * bi_cache[a1][va] + (1.0 - l1) * bi_cache[a2][va]
                    sc = video_map(video[va], lab[c][va], mix)
                    if sc > best_sc:
                        best_sc, best_ms = sc, (a1, a2, l1)
        a1, a2, l1 = best_ms
        Q_msbi[c] = l1 * bi_ema(P3_base[c], a1, seqs, vav + tev) + (1.0 - l1) * bi_ema(P3_base[c], a2, seqs, vav + tev)
    eval_filt("offline_sym_boxcar", Q_sbox)
    eval_filt("offline_gaussian", Q_gaus)
    eval_filt("offline_bi_ema", Q_bi)
    eval_filt("offline_multiscale_bi_ema", Q_msbi)

    # Also evaluate 6-metric hCal on multi-scale bi-EMA
    ms_hcal = mk6(Q_msbi, apply_hcal(Q_msbi, Q3_loff["ivt"]))
    ms_50 = eval_6(video, te, lab6, ms_hcal)
    ms_45 = eval_6(video, te, lab6, ms_hcal, extra=is_t45)

    # -----------------------------------------------------------------
    # 4. Sensitivity Sweep over Gain a (single-backbone & 3-BB)
    # -----------------------------------------------------------------
    sens_on_i, sens_off_i, sens_on_v, sens_off_v = {}, {}, {}, {}
    for a_ in A_GRID:
        q_on_i = ema(P_unif["i"], np.full(len(video), a_), seqs, tev)
        q_off_i = bi_ema(P_unif["i"], a_, seqs, tev)
        q_on_v = ema(P_unif["v"], np.full(len(video), a_), seqs, tev)
        q_off_v = bi_ema(P_unif["v"], a_, seqs, tev)
        sens_on_i[str(a_)] = video_map(video[te], lab["i"][te], q_on_i[te])
        sens_off_i[str(a_)] = video_map(video[te], lab["i"][te], q_off_i[te])
        sens_on_v[str(a_)] = video_map(video[te], lab["v"][te], q_on_v[te])
        sens_off_v[str(a_)] = video_map(video[te], lab["v"][te], q_off_v[te])

    return {
        "k": k,
        "subsets_50": subsets_50, "subsets_45": subsets_45, "subsets_q5": subsets_q5,
        "op_50": op_50, "op_45": op_45,
        "filt_50": filt_50, "filt_q5_all": filt_q5_all, "filt_q5_trans": filt_q5_trans, "filt_q5_stat": filt_q5_stat,
        "ms_50": ms_50, "ms_45": ms_45,
        "sens": {"on_i": sens_on_i, "off_i": sens_off_i, "on_v": sens_on_v, "off_v": sens_off_v},
        "te_ix": te_ix,
        "calib_i": {
            "r50_s0": Pr_s0["i"][te_ix].astype(np.float32),
            "cnx_s0": Pc["i"][te_ix].astype(np.float32),
            "swin_s0": Ps["i"][te_ix].astype(np.float32),
            "f3_s0": P3_base["i"][te_ix].astype(np.float32),
            "f3_on": Q3_on["i"][te_ix].astype(np.float32),
            "f3_off": Q3_off["i"][te_ix].astype(np.float32),
        },
        "calib_v": {
            "r50_s0": Pr_s0["v"][te_ix].astype(np.float32),
            "cnx_s0": Pc["v"][te_ix].astype(np.float32),
            "swin_s0": Ps["v"][te_ix].astype(np.float32),
            "f3_s0": P3_base["v"][te_ix].astype(np.float32),
            "f3_on": Q3_on["v"][te_ix].astype(np.float32),
            "f3_off": Q3_off["v"][te_ix].astype(np.float32),
        },
    }


class MSTCNStage(nn.Module):
    """TeCNO-style dilated residual temporal convolution stage (causal or acausal)."""
    def __init__(self, in_c: int, hid_c: int, out_c: int, causal: bool = True, n_layers: int = 6):
        super().__init__()
        self.causal = causal
        self.in_conv = nn.Conv1d(in_c, hid_c, 1)
        self.layers = nn.ModuleList()
        self.dils = []
        for i in range(n_layers):
            dil = 2 ** i
            self.dils.append(dil)
            self.layers.append(nn.ModuleDict({
                "dil": nn.Conv1d(hid_c, hid_c, 3, dilation=dil, padding=0),
                "pw": nn.Conv1d(hid_c, hid_c, 1),
                "drop": nn.Dropout(0.3),
            }))
        self.out_conv = nn.Conv1d(hid_c, out_c, 1)

    def forward(self, x):
        # x: (B, C, T)
        h = self.in_conv(x)
        for lyr, dil in zip(self.layers, self.dils):
            if self.causal:
                hp = F.pad(h, (2 * dil, 0))
            else:
                hp = F.pad(h, (dil, dil))
            z = F.gelu(lyr["dil"](hp))
            z = lyr["drop"](lyr["pw"](z))
            h = h + z
        return self.out_conv(h)


class TwoStageMSTCN(nn.Module):
    def __init__(self, in_dim: int = 393, hid: int = 128, causal: bool = True):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.s1 = MSTCNStage(in_dim, hid, 131, causal=causal, n_layers=6)
        self.s2 = MSTCNStage(131, hid, 131, causal=causal, n_layers=6)

    def forward(self, x3, train_aug: bool = False):
        # x3: (B, T, 3, 131)
        x = x3
        if train_aug:
            x = x + torch.randn_like(x) * 0.85
            if torch.rand(1).item() < 0.35:
                dk = int(torch.randint(0, 3, (1,)).item())
                mask = torch.ones(1, 1, 3, 1, device=x.device)
                mask[:, :, dk, :] = 0.0
                x = x * mask * 1.5
        B, T, _, _ = x.shape
        xn = self.in_norm(x.reshape(B, T, 393)).transpose(1, 2)
        o1 = self.s1(xn)
        o2 = self.s2(torch.sigmoid(o1))
        return o1.transpose(1, 2), o2.transpose(1, 2)


def run_mstcn_gpu(root, mirror, rn_dir, cn_dir, sw_dir, lab, lab6, is_t45, seqs, t_to_iv, t_to_it, n_iv, n_it):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    video = lab["video"]
    out_50 = {k: {m: [] for m in lab6} for k in ("mstcn_causal", "mstcn_offline")}
    out_45 = {k: {m: [] for m in lab6} for k in ("mstcn_causal", "mstcn_offline")}
    Y_all = np.concatenate([lab[c] for c in COMPS], axis=1).astype(np.float32)
    Y_gpu = torch.from_numpy(Y_all).to(dev)

    for fold in range(1, 6):
        trv, vav, tev = split(fold)
        va_m, te_m = np.isin(video, vav), np.isin(video, tev)
        zr = [np.load(f) for f in sorted(glob.glob(str(rn_dir / f"logits_resnet50_fold{fold}_seed*.npz")))]
        zc = np.load(cn_dir / f"logits_convnext_tiny_fold{fold}_seed0.npz")
        zs = np.load(sw_dir / f"logits_swin_t_fold{fold}_seed0.npz")
        Lr = np.concatenate([np.mean([z[c].astype(np.float32) for z in zr], 0) for c in COMPS], axis=1)
        Lc = np.concatenate([zc[c].astype(np.float32) for c in COMPS], axis=1)
        Ls = np.concatenate([zs[c].astype(np.float32) for c in COMPS], axis=1)
        X_gpu = torch.from_numpy(np.stack([Lr, Lc, Ls], axis=1)).to(dev)

        for tag, is_causal in (("mstcn_causal", True), ("mstcn_offline", False)):
            torch.manual_seed(fold * 17 + (0 if is_causal else 1))
            rng = np.random.default_rng(fold * 17 + (0 if is_causal else 1))
            model = TwoStageMSTCN(393, 128, causal=is_causal).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
            best_val, best_st = -1.0, None
            crop = 384

            def infer(vids):
                model.eval()
                P = np.zeros((len(video), 131), np.float32)
                with torch.no_grad():
                    for v in vids:
                        ix = seqs[v]
                        _, o2 = model(X_gpu[ix].unsqueeze(0), train_aug=False)
                        P[ix] = torch.sigmoid(o2[0]).cpu().numpy()
                model.train()
                return P

            for ep in range(25):
                model.train()
                for _ in range(18):
                    vs = rng.choice(trv, 8)
                    bix = []
                    for v in vs:
                        ix = seqs[v]
                        st = int(rng.integers(0, max(1, len(ix) - crop)))
                        sl = ix[st:st + crop]
                        if len(sl) < crop:
                            sl = np.pad(sl, (0, crop - len(sl)), mode="edge")
                        bix.append(sl)
                    bix_t = torch.from_numpy(np.stack(bix)).to(dev)
                    o1, o2 = model(X_gpu[bix_t], train_aug=True)
                    yb = Y_gpu[bix_t]
                    loss = F.binary_cross_entropy_with_logits(o2, yb) + 0.5 * F.binary_cross_entropy_with_logits(o1, yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                if ep >= 5 and (ep % 4 == 0 or ep == 24):
                    Pv = infer(vav)
                    sc = 0.5 * video_map(video[va_m], lab["i"][va_m], Pv[va_m, :6]) + 0.5 * video_map(video[va_m], lab["ivt"][va_m], Pv[va_m, 31:])
                    if sc > best_val:
                        best_val = sc
                        best_st = {k2: v2.detach().cpu().clone() for k2, v2 in model.state_dict().items()}
            model.load_state_dict({k2: v2.to(dev) for k2, v2 in best_st.items()})
            Pte = infer(tev)
            pred6 = {
                "i": Pte[:, :6], "v": Pte[:, 6:16], "t": Pte[:, 16:31],
                "iv": pool_pairs(Pte[:, 31:], t_to_iv, n_iv),
                "it": pool_pairs(Pte[:, 31:], t_to_it, n_it),
                "ivt": Pte[:, 31:],
            }
            m50 = eval_6(video, te_m, lab6, pred6)
            m45 = eval_6(video, te_m, lab6, pred6, extra=is_t45)
            for k2 in lab6:
                out_50[tag][k2].append(m50[k2])
                out_45[tag][k2].append(m45[k2])
    agg = lambda fd: {mn: {k2: {"mean": float(np.mean(fd[mn][k2])), "sd": float(np.std(fd[mn][k2], ddof=1)), "per_fold": fd[mn][k2]} for k2 in lab6} for mn in fd}
    return {"cholect50": agg(out_50), "cholect45": agg(out_45)}


def main():
    t0 = time.perf_counter()
    root, mirror, stageA, rn_dir, cn_dir, sw_dir, out_json = (Path(a) for a in sys.argv[1:8])
    maps = load_maps(root)
    iv_pairs, it_pairs, t_to_iv, t_to_it = build_pair_maps(maps)
    lab = load_frames(root, mirror, maps)
    video, frame = lab["video"], lab["frame"]
    lab6 = {
        "i": lab["i"], "v": lab["v"], "t": lab["t"], "ivt": lab["ivt"],
        "iv": pool_pairs(lab["ivt"], t_to_iv, len(iv_pairs)),
        "it": pool_pairs(lab["ivt"], t_to_it, len(it_pairs)),
    }
    is_t45 = np.array([v not in CHOLECT45_EXCL for v in video])
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}

    eg = pd.read_csv(stageA / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame])
    )
    m_flow = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    edges = np.array(json.loads((cn_dir / "bins_raft.json").read_text())["edges"])
    qbin = np.where(np.isfinite(m_flow), np.searchsorted(edges, np.nan_to_num(m_flow), side="right"), -1)

    key_idx = {(v, int(f)): i for i, (v, f) in enumerate(zip(video, frame))}
    prev_idx = np.array([key_idx.get((v, int(f) - 1), -1) for v, f in zip(video, frame)])
    has_prev = prev_idx >= 0
    step_chg = np.zeros(len(video), dtype=bool)
    step_chg[has_prev] = (lab["i"][has_prev] != lab["i"][prev_idx[has_prev]]).any(axis=1)

    # Run GPU TeCNO / 2-Stage MS-TCN baseline BEFORE forking
    print("Running GPU 2-Stage MS-TCN (TeCNO-style) baseline...", flush=True)
    mstcn_res = run_mstcn_gpu(root, mirror, rn_dir, cn_dir, sw_dir, lab, lab6, is_t45, seqs, t_to_iv, t_to_it, len(iv_pairs), len(it_pairs))
    print(f"MS-TCN done in {time.perf_counter()-t0:.1f}s", flush=True)

    G.update(dict(
        video=video, lab=lab, lab6=lab6, is_t45=is_t45, seqs=seqs, qbin=qbin,
        m_flow=m_flow, step_chg=step_chg, maps=maps,
        t_to_iv=t_to_iv, t_to_it=t_to_it, n_iv=len(iv_pairs), n_it=len(it_pairs),
        rn_dir=rn_dir, cn_dir=cn_dir, sw_dir=sw_dir,
        g2=simplex_grid_2(), g3=simplex_grid_3(),
    ))

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=5) as pool:
        folds = pool.map(run_fold_cpu, [1, 2, 3, 4, 5])
    folds.sort(key=lambda d: d["k"])

    def agg_nested(key_name, subkeys):
        out = {}
        for name in folds[0][key_name]:
            out[name] = {}
            for sk in subkeys:
                vals = [f[key_name][name][sk] for f in folds]
                out[name][sk] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "per_fold": vals}
        return out

    def agg_scalar(key_name):
        out = {}
        for name in folds[0][key_name]:
            vals = [f[key_name][name] for f in folds]
            out[name] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "per_fold": vals}
        return out

    # Calibration (Brier & ECE) over concatenated test predictions
    idx_all = np.concatenate([f["te_ix"] for f in folds])
    Yi_all, Yv_all, Qb_all = lab["i"][idx_all], lab["v"][idx_all], qbin[idx_all]
    calib_summary = {"instrument": {}, "verb": {}}
    for task, Yt, ckey in (("instrument", Yi_all, "calib_i"), ("verb", Yv_all, "calib_v")):
        for mk in ("r50_s0", "cnx_s0", "swin_s0", "f3_s0", "f3_on", "f3_off"):
            Pcat = np.concatenate([f[ckey][mk] for f in folds])
            calib_summary[task][mk] = {}
            for tag, mask in (("all", Qb_all >= 0), ("Q1", Qb_all == 0), ("Q5", Qb_all == 4)):
                br, ece = brier_and_ece(Yt[mask], Pcat[mask])
                calib_summary[task][mk][tag] = {"brier": br, "ece": ece}

    # Sensitivity curve
    sens_summary = {}
    for sk in ("on_i", "off_i", "on_v", "off_v"):
        sens_summary[sk] = {
            str(a_): {"mean": float(np.mean([f["sens"][sk][str(a_)] for f in folds])),
                      "sd": float(np.std([f["sens"][sk][str(a_)] for f in folds], ddof=1))}
            for a_ in A_GRID
        }

    # Direct paired t-test: M=3 hetero vs M=3 homo (3-seed R50)
    m3_het_on = [f["subsets_50"]["hetero_M3_1each__online"]["i"] for f in folds]
    m3_hom_on = [f["subsets_50"]["r50_3seed_homog_M3__online"]["i"] for f in folds]
    m3_het_off = [f["subsets_50"]["hetero_M3_1each__offline"]["i"] for f in folds]
    m3_hom_off = [f["subsets_50"]["r50_3seed_homog_M3__offline"]["i"] for f in folds]
    m3_het_on_v = [f["subsets_50"]["hetero_M3_1each__online"]["v"] for f in folds]
    m3_hom_on_v = [f["subsets_50"]["r50_3seed_homog_M3__online"]["v"] for f in folds]

    res = {
        "subsets_cholect50": agg_nested("subsets_50", lab6.keys()),
        "subsets_cholect45": agg_nested("subsets_45", lab6.keys()),
        "subsets_q5_i": agg_scalar("subsets_q5"),
        "equal_budget_M3_tests": {
            "online_i": paired_t(m3_het_on, m3_hom_on),
            "offline_i": paired_t(m3_het_off, m3_hom_off),
            "online_v": paired_t(m3_het_on_v, m3_hom_on_v),
        },
        "fusion_operators_cholect50": agg_nested("op_50", lab6.keys()),
        "fusion_operators_cholect45": agg_nested("op_45", lab6.keys()),
        "temporal_filters_cholect50": agg_nested("filt_50", COMPS),
        "temporal_filters_q5_all": agg_scalar("filt_q5_all"),
        "temporal_filters_q5_trans": agg_scalar("filt_q5_trans"),
        "temporal_filters_q5_stat": agg_scalar("filt_q5_stat"),
        "multiscale_bi_ema_hcal": {
            "cholect50": {k2: {"mean": float(np.mean([f["ms_50"][k2] for f in folds])), "sd": float(np.std([f["ms_50"][k2] for f in folds], ddof=1))} for k2 in lab6},
            "cholect45": {k2: {"mean": float(np.mean([f["ms_45"][k2] for f in folds])), "sd": float(np.std([f["ms_45"][k2] for f in folds], ddof=1))} for k2 in lab6},
        },
        "mstcn_tecno_baseline": mstcn_res,
        "calibration_brier_ece": calib_summary,
        "gain_sensitivity": sens_summary,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print(f"\nALL REVIEWER ABLATIONS DONE in {time.perf_counter()-t0:.1f}s -> {out_json}")
    print("\n=== Equal-Budget M=3 & 7-Subset (CholecT50 Online / Offline) ===")
    for k_sub, v_sub in res["subsets_cholect50"].items():
        print(f"{k_sub:30s}: I={v_sub['i']['mean']*100:5.2f} V={v_sub['v']['mean']*100:5.2f} T={v_sub['t']['mean']*100:5.2f} IVT={v_sub['ivt']['mean']*100:5.2f} Q5_I={res['subsets_q5_i'][k_sub]['mean']*100:5.2f}")
    print("\n=== Temporal Filters (CholecT50 I / V / IVT + Q5 Trans / Stat) ===")
    for fk, fv in res["temporal_filters_cholect50"].items():
        print(f"{fk:32s}: I={fv['i']['mean']*100:5.2f} V={fv['v']['mean']*100:5.2f} IVT={fv['ivt']['mean']*100:5.2f} | Q5_all={res['temporal_filters_q5_all'][fk]['mean']*100:5.2f} trans={res['temporal_filters_q5_trans'][fk]['mean']*100:5.2f} stat={res['temporal_filters_q5_stat'][fk]['mean']*100:5.2f}")
    print("\n=== Fusion Operators (CholecT50 Offline) ===")
    for ok, ov in res["fusion_operators_cholect50"].items():
        if ok.endswith("offline"):
            print(f"{ok:32s}: I={ov['i']['mean']*100:5.2f} V={ov['v']['mean']*100:5.2f} T={ov['t']['mean']*100:5.2f} IVT={ov['ivt']['mean']*100:5.2f}")
    print("\n=== MS-TCN (TeCNO-style) ===")
    for mk, mv in mstcn_res["cholect50"].items():
        print(f"T50 {mk:16s}: I={mv['i']['mean']*100:5.2f} V={mv['v']['mean']*100:5.2f} IVT={mv['ivt']['mean']*100:5.2f}")
    for mk, mv in mstcn_res["cholect45"].items():
        print(f"T45 {mk:16s}: I={mv['i']['mean']*100:5.2f} V={mv['v']['mean']*100:5.2f} IVT={mv['ivt']['mean']*100:5.2f}")
    print("\n=== Multi-Scale bi-EMA + hCal ===")
    for ds in ("cholect50", "cholect45"):
        s = res["multiscale_bi_ema_hcal"][ds]
        print(f"{ds:10s}: " + " ".join(f"{c.upper()}={s[c]['mean']*100:5.2f}" for c in ("i", "v", "t", "iv", "it", "ivt")))
    print("\n=== Calibration (Instrument Brier / ECE) ===")
    for mk, mv in calib_summary["instrument"].items():
        print(f"{mk:10s}: All Brier={mv['all']['brier']:.4f} ECE={mv['all']['ece']:.4f} | Q5 Brier={mv['Q5']['brier']:.4f} ECE={mv['Q5']['ece']:.4f}")


if __name__ == "__main__":
    main()
