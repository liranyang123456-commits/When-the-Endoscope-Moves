"""Fast, exact, leak-free 5-fold action (Verb), pairwise (IV/IT), triplet (IVT),
CholecT45, architecture-complementarity, and A100 latency benchmark.
Parallelizes the 5 folds across CPU cores using fork multiprocessing.
Outputs: results/fusion_and_hazard/action_triplet_full.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import ap_binary, classwise, load_maps, video_map  # noqa: E402
from m1_confound import auc_per_class  # noqa: E402
from motion_smoothing import A_GRID, ema  # noqa: E402
from fusion_multibackbone import bi_ema, simplex_grid_3  # noqa: E402
from rn50_official import Net, load_frames, split  # noqa: E402

CHOLECT45_EXCL = {"VID92", "VID96", "VID103", "VID110", "VID111"}
COMPS = ("i", "v", "t", "ivt")
METHODS = [
    "r50_single", "r50_ema", "r50_3seed_ema", "r50_3seed_bi_ema",
    "swin_single", "swin_ema", "swin_bi_ema",
    "convnext_single", "convnext_ema", "convnext_bi_ema",
    "fused3_single", "fused3_online_ema", "fused3_online_cons",
    "fused3_offline_bi_ema", "fused3_offline_cons",
    "fused3_online_hcal", "fused3_offline_hcal",
]

# Shared read-only globals initialized before fork
G = {}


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


def sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fast_vmap_sliced(val_y, val_pos, pred_list) -> float:
    """Exact ivtmetrics video-wise AP on pre-sliced validation videos."""
    n_c = val_y[0].shape[1]
    per_v = np.full((len(val_y), n_c), np.nan, dtype=np.float64)
    for vi in range(len(val_y)):
        yv = val_y[vi]
        sv = pred_list[vi]
        for j in val_pos[vi]:
            per_v[vi, j] = ap_binary(yv[:, j], sv[:, j])
    with np.errstate(all="ignore"):
        return float(np.nanmean(np.nanmean(per_v, axis=0)))


def eval_6metrics(video, sel, lab6, pred6, extra_mask=None):
    m = sel if extra_mask is None else (sel & extra_mask)
    return {k: video_map(video[m], lab6[k][m], pred6[k][m]) for k in ("i", "v", "t", "iv", "it", "ivt")}


def run_fold(k: int) -> dict:
    t0 = time.perf_counter()
    video, lab, lab6, is_t45, seqs, qbin = G["video"], G["lab"], G["lab6"], G["is_t45"], G["seqs"], G["qbin"]
    maps, t_to_iv, t_to_it, n_iv, n_it = G["maps"], G["t_to_iv"], G["t_to_it"], G["n_iv"], G["n_it"]
    rn_dir, cn_dir, sw_dir, g3 = G["rn_dir"], G["cn_dir"], G["sw_dir"], G["g3"]

    trv, vav, tev = split(k)
    tr, va, te = np.isin(video, trv), np.isin(video, vav), np.isin(video, tev)
    val_slices = [np.where(video == v)[0] for v in vav]

    zr = [np.load(f) for f in sorted(glob.glob(str(rn_dir / f"logits_resnet50_fold{k}_seed*.npz")))]
    zc = np.load(cn_dir / f"logits_convnext_tiny_fold{k}_seed0.npz")
    zs = np.load(sw_dir / f"logits_swin_t_fold{k}_seed0.npz")

    Lr_seeds = [{c: z[c].astype(np.float64) for c in COMPS} for z in zr]
    Pr_seeds = [{c: sig(L[c]) for c in COMPS} for L in Lr_seeds]
    Lr_ens = {c: np.mean([L[c] for L in Lr_seeds], 0) for c in COMPS}
    Pr_ens = {c: np.mean([P[c] for P in Pr_seeds], 0) for c in COMPS}
    Lc = {c: zc[c].astype(np.float64) for c in COMPS}
    Pc = {c: sig(Lc[c]) for c in COMPS}
    Ls = {c: zs[c].astype(np.float64) for c in COMPS}
    Ps = {c: sig(Ls[c]) for c in COMPS}

    def make_pred6(Q_dict, ivt_override=None):
        S_ivt = Q_dict["ivt"] if ivt_override is None else ivt_override
        return {
            "i": Q_dict["i"], "v": Q_dict["v"], "t": Q_dict["t"],
            "iv": pool_pairs(S_ivt, t_to_iv, n_iv),
            "it": pool_pairs(S_ivt, t_to_it, n_it),
            "ivt": S_ivt,
        }

    def tune_3bb(P_list, mode, comps=COMPS):
        out_full = {}
        for c in comps:
            val_y = [lab[c][sl] for sl in val_slices]
            val_pos = [np.where(yv.sum(0) > 0)[0] for yv in val_y]
            if mode == "single":
                pre = {None: [[P[c][sl] for sl in val_slices] for P in P_list]}
                ac = (None,)
            elif mode == "online":
                pre = {a_: [[ema(P[c], np.full(len(video), a_), seqs, vav)[sl] for sl in val_slices] for P in P_list] for a_ in A_GRID}
                ac = A_GRID
            else:
                pre = {a_: [[bi_ema(P[c], a_, seqs, vav)[sl] for sl in val_slices] for P in P_list] for a_ in A_GRID}
                ac = A_GRID
            best_s, best_cfg = -1.0, None
            for a_ in ac:
                st = pre[a_]
                for ws in g3:
                    preds_v = [ws[0] * st[0][i] + ws[1] * st[1][i] + ws[2] * st[2][i] for i in range(len(vav))]
                    sc = fast_vmap_sliced(val_y, val_pos, preds_v)
                    if sc > best_s:
                        best_s, best_cfg = sc, (ws, a_)
            ws, a_opt = best_cfg
            X = ws[0] * P_list[0][c] + ws[1] * P_list[1][c] + ws[2] * P_list[2][c]
            if mode == "single":
                out_full[c] = X
            elif mode == "online":
                out_full[c] = ema(X, np.full(len(video), a_opt), seqs, vav + tev)
            else:
                out_full[c] = bi_ema(X, a_opt, seqs, vav + tev)
        return out_full

    def tune_hier_cal(Q_dict, Q_logit_dict):
        eps = 1e-6
        tr_cnt = lab["ivt"][tr].sum(0)
        prior_boost = np.where(tr_cnt > 0, 1.0, 0.5).astype(np.float64)
        qI = np.clip(Q_dict["i"][:, maps[:, 1]], eps, 1.0)
        qV = np.clip(Q_dict["v"][:, maps[:, 2]], eps, 1.0)
        qT = np.clip(Q_dict["t"][:, maps[:, 3]], eps, 1.0)
        qIVT_p = np.clip(Q_dict["ivt"], eps, 1.0)
        qIVT_l = np.clip(Q_logit_dict["ivt"], eps, 1.0)
        val_y = [lab["ivt"][sl] for sl in val_slices]
        val_pos = [np.where(yv.sum(0) > 0)[0] for yv in val_y]
        li_v = [np.log(qI[sl]) for sl in val_slices]
        lv_v = [np.log(qV[sl]) for sl in val_slices]
        lt_v = [np.log(qT[sl]) for sl in val_slices]
        best_sc, best_p = -1.0, None
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            base = lam * qIVT_p + (1.0 - lam) * qIVT_l
            b_v = [np.log(np.clip(base[sl], eps, 1.0)) for sl in val_slices]
            for g0 in (0.5, 0.65, 0.8, 1.0):
                for wi, wv, wt in [(0.33, 0.33, 0.34), (0.5, 0.25, 0.25), (0.2, 0.4, 0.4), (0.4, 0.3, 0.3)]:
                    preds_v = [np.exp(g0 * b_v[i] + (1.0 - g0) * (wi * li_v[i] + wv * lv_v[i] + wt * lt_v[i])) * prior_boost for i in range(len(vav))]
                    sc = fast_vmap_sliced(val_y, val_pos, preds_v)
                    if sc > best_sc:
                        best_sc, best_p = sc, (lam, g0, wi, wv, wt)
        lam, g0, wi, wv, wt = best_p
        base = lam * qIVT_p + (1.0 - lam) * qIVT_l
        S = np.exp(g0 * np.log(np.clip(base, eps, 1.0)) + (1.0 - g0) * (wi * np.log(qI) + wv * np.log(qV) + wt * np.log(qT))) * prior_boost
        return S, best_p

    m50_out, m45_out, qv_out, qivt_out = {}, {}, {}, {}

    def rec(mn, pred6):
        m50_out[mn] = eval_6metrics(video, te, lab6, pred6)
        m45_out[mn] = eval_6metrics(video, te, lab6, pred6, extra_mask=is_t45)
        qv_out[mn] = [float(np.nanmean(classwise(lab["v"][te & (qbin == b)], pred6["v"][te & (qbin == b)]))) for b in range(5)]
        qivt_out[mn] = [float(np.nanmean(classwise(lab["ivt"][te & (qbin == b)], pred6["ivt"][te & (qbin == b)]))) for b in range(5)]

    # R50 single & EMA (mean over 3 seeds)
    for mn_tag, is_ema in (("r50_single", False), ("r50_ema", True)):
        s50, s45, qv_s, qivt_s = {k2: [] for k2 in lab6}, {k2: [] for k2 in lab6}, [], []
        for P in Pr_seeds:
            if is_ema:
                a1 = max((video_map(video[va], lab["i"][va], ema(P["i"], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                Q = {c: ema(P[c], np.full(len(video), a1), seqs, tev) for c in COMPS}
            else:
                Q = P
            p6 = make_pred6(Q)
            r50 = eval_6metrics(video, te, lab6, p6)
            r45 = eval_6metrics(video, te, lab6, p6, extra_mask=is_t45)
            for k2 in lab6:
                s50[k2].append(r50[k2]); s45[k2].append(r45[k2])
            qv_s.append([float(np.nanmean(classwise(lab["v"][te & (qbin == b)], p6["v"][te & (qbin == b)]))) for b in range(5)])
            qivt_s.append([float(np.nanmean(classwise(lab["ivt"][te & (qbin == b)], p6["ivt"][te & (qbin == b)]))) for b in range(5)])
        m50_out[mn_tag] = {k2: float(np.mean(s50[k2])) for k2 in lab6}
        m45_out[mn_tag] = {k2: float(np.mean(s45[k2])) for k2 in lab6}
        qv_out[mn_tag] = np.mean(qv_s, 0).tolist()
        qivt_out[mn_tag] = np.mean(qivt_s, 0).tolist()

    # Single-backbone EMA & bi-EMA
    for tag, P in (("r50_3seed", Pr_ens), ("swin", Ps), ("convnext", Pc)):
        if tag != "r50_3seed":
            rec(f"{tag}_single", make_pred6(P))
        Q_on, Q_off = {}, {}
        for c in COMPS:
            a_on = max((video_map(video[va], lab[c][va], ema(P[c], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            Q_on[c] = ema(P[c], np.full(len(video), a_on), seqs, tev)
            a_off = max((video_map(video[va], lab[c][va], bi_ema(P[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            Q_off[c] = bi_ema(P[c], a_off, seqs, tev)
        rec(f"{tag}_ema", make_pred6(Q_on))
        rec(f"{tag}_bi_ema", make_pred6(Q_off))

    # 3-backbone fusions
    f3_s = tune_3bb([Pr_ens, Pc, Ps], "single")
    f3_on = tune_3bb([Pr_ens, Pc, Ps], "online")
    f3_off = tune_3bb([Pr_ens, Pc, Ps], "offline")
    f3_lon = {"ivt": sig(tune_3bb([Lr_ens, Lc, Ls], "online", comps=("ivt",))["ivt"])}
    f3_loff = {"ivt": sig(tune_3bb([Lr_ens, Lc, Ls], "offline", comps=("ivt",))["ivt"])}

    def apply_cons(Qd):
        prior = Qd["i"][:, maps[:, 1]] * Qd["v"][:, maps[:, 2]] * Qd["t"][:, maps[:, 3]]
        val_y = [lab["ivt"][sl] for sl in val_slices]
        val_pos = [np.where(yv.sum(0) > 0)[0] for yv in val_y]
        best_sc, g_opt = -1.0, 1.0
        for g in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            preds_v = [(Qd["ivt"][sl] ** g) * (np.clip(prior[sl], 1e-6, 1.0) ** (1.0 - g)) for sl in val_slices]
            sc = fast_vmap_sliced(val_y, val_pos, preds_v)
            if sc > best_sc:
                best_sc, g_opt = sc, g
        return (Qd["ivt"] ** g_opt) * (np.clip(prior, 1e-6, 1.0) ** (1.0 - g_opt))

    S_on_cons = apply_cons(f3_on)
    S_off_cons = apply_cons(f3_off)
    S_on_hcal, _ = tune_hier_cal(f3_on, f3_lon)
    S_off_hcal, _ = tune_hier_cal(f3_off, f3_loff)

    rec("fused3_single", make_pred6(f3_s))
    rec("fused3_online_ema", make_pred6(f3_on))
    rec("fused3_online_cons", make_pred6(f3_on, S_on_cons))
    rec("fused3_offline_bi_ema", make_pred6(f3_off))
    rec("fused3_offline_cons", make_pred6(f3_off, S_off_cons))
    rec("fused3_online_hcal", make_pred6(f3_on, S_on_hcal))
    rec("fused3_offline_hcal", make_pred6(f3_off, S_off_hcal))

    te_ix = np.where(te)[0]
    print(f"Fold {k} done in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "k": k,
        "m50": m50_out, "m45": m45_out, "qv": qv_out, "qivt": qivt_out,
        "te_ix": te_ix,
        "pv": {
            "r50_s0": Pr_ens["v"][te_ix].astype(np.float32),
            "cnx_s0": Pc["v"][te_ix].astype(np.float32),
            "swn_s0": Ps["v"][te_ix].astype(np.float32),
            "f3_on": f3_on["v"][te_ix].astype(np.float32),
            "f3_off": f3_off["v"][te_ix].astype(np.float32),
        },
        "pi": {
            "r50_s0": Pr_ens["i"][te_ix].astype(np.float32),
            "cnx_s0": Pc["i"][te_ix].astype(np.float32),
            "swn_s0": Ps["i"][te_ix].astype(np.float32),
            "f3_on": f3_on["i"][te_ix].astype(np.float32),
            "f3_off": f3_off["i"][te_ix].astype(np.float32),
        },
    }


def benchmark_latency():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for bb in ("resnet50", "convnext_tiny", "swin_t"):
        net = Net(bb, None).to(dev).eval()
        n_params = sum(p.numel() for p in net.parameters())
        x = torch.randn(1, 3, 448, 448, device=dev)
        xb = torch.randn(32, 3, 448, 448, device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            for _ in range(10):
                _ = net(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                _ = net(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_bs1 = (time.perf_counter() - t0) / 100.0 * 1000.0
            for _ in range(5):
                _ = net(xb)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(25):
                _ = net(xb)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_bs32 = (time.perf_counter() - t0) / (25.0 * 32.0) * 1000.0
        out[bb] = {
            "params_M": round(n_params / 1e6, 2),
            "latency_bs1_ms": round(t_bs1, 2),
            "fps_bs1": round(1000.0 / t_bs1, 1),
            "latency_bs32_ms": round(t_bs32, 2),
            "fps_bs32": round(1000.0 / t_bs32, 1),
        }
        del net
        if dev == "cuda":
            torch.cuda.empty_cache()
    return out


def main():
    t_start = time.perf_counter()
    root, mirror, stageA, rn_dir, cn_dir, sw_dir, out_json = (Path(a) for a in sys.argv[1:8])
    maps = load_maps(root)
    verb_names = [l.split()[1] for l in (root / "dict/verb.txt").read_text().splitlines() if l.strip()]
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
    m = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    edges = np.array(json.loads((cn_dir / "bins_raft.json").read_text())["edges"])
    qbin = np.where(np.isfinite(m), np.searchsorted(edges, np.nan_to_num(m), side="right"), -1)

    # Run GPU latency benchmark BEFORE forking to keep CUDA clean
    lat = benchmark_latency()
    print("Latency done:", lat, flush=True)

    G.update(dict(
        video=video, lab=lab, lab6=lab6, is_t45=is_t45, seqs=seqs, qbin=qbin,
        maps=maps, t_to_iv=t_to_iv, t_to_it=t_to_it, n_iv=len(iv_pairs), n_it=len(it_pairs),
        rn_dir=rn_dir, cn_dir=cn_dir, sw_dir=sw_dir, g3=simplex_grid_3(),
    ))

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=5) as pool:
        fold_outs = pool.map(run_fold, [1, 2, 3, 4, 5])
    fold_outs.sort(key=lambda d: d["k"])

    fold_t50 = {mn: {k: [fo["m50"][mn][k] for fo in fold_outs] for k in lab6} for mn in METHODS}
    fold_t45 = {mn: {k: [fo["m45"][mn][k] for fo in fold_outs] for k in lab6} for mn in METHODS}
    quint_v = {mn: np.mean([fo["qv"][mn] for fo in fold_outs], 0).tolist() for mn in METHODS}
    quint_ivt = {mn: np.mean([fo["qivt"][mn] for fo in fold_outs], 0).tolist() for mn in METHODS}

    idx_all = np.concatenate([fo["te_ix"] for fo in fold_outs])
    Yv_all, Yi_all, Qb_all = lab["v"][idx_all], lab["i"][idx_all], qbin[idx_all]
    pv_cat = {mk: np.concatenate([fo["pv"][mk] for fo in fold_outs]) for mk in ("r50_s0", "cnx_s0", "swn_s0", "f3_on", "f3_off")}
    pi_cat = {mk: np.concatenate([fo["pi"][mk] for fo in fold_outs]) for mk in ("r50_s0", "cnx_s0", "swn_s0", "f3_on", "f3_off")}

    per_verb = {}
    for vi, vn in enumerate(verb_names):
        q1, q5 = (Qb_all == 0), (Qb_all == 4)
        per_verb[vn] = {
            "prev_q1": float(Yv_all[q1, vi].mean()),
            "prev_q5": float(Yv_all[q5, vi].mean()),
            "n_pos_all": int(Yv_all[:, vi].sum()),
        }
        for mk in ("r50_s0", "cnx_s0", "swn_s0", "f3_on", "f3_off"):
            per_verb[vn][mk] = {
                "ap_all": float(classwise(Yv_all[:, vi:vi+1], pv_cat[mk][:, vi:vi+1])[0]),
                "ap_q1": float(classwise(Yv_all[q1, vi:vi+1], pv_cat[mk][q1, vi:vi+1])[0]),
                "ap_q5": float(classwise(Yv_all[q5, vi:vi+1], pv_cat[mk][q5, vi:vi+1])[0]),
                "auc_q1": float(auc_per_class(Yv_all[q1, vi:vi+1], pv_cat[mk][q1, vi:vi+1])[0]),
                "auc_q5": float(auc_per_class(Yv_all[q5, vi:vi+1], pv_cat[mk][q5, vi:vi+1])[0]),
            }

    comp_stats = {}
    for tag, mask in (("all", Qb_all >= 0), ("Q1", Qb_all == 0), ("Q5", Qb_all == 4)):
        e_r = ((pi_cat["r50_s0"][mask] >= 0.5) != (Yi_all[mask] >= 0.5))
        e_c = ((pi_cat["cnx_s0"][mask] >= 0.5) != (Yi_all[mask] >= 0.5))
        e_s = ((pi_cat["swn_s0"][mask] >= 0.5) != (Yi_all[mask] >= 0.5))
        any_err = e_r | e_c | e_s
        all_err = e_r & e_c & e_s
        rr = (pi_cat["r50_s0"][mask] - Yi_all[mask]).ravel()
        rc = (pi_cat["cnx_s0"][mask] - Yi_all[mask]).ravel()
        rs = (pi_cat["swn_s0"][mask] - Yi_all[mask]).ravel()
        comp_stats[tag] = {
            "err_rate_r50": float(e_r.mean()),
            "err_rate_cnx": float(e_c.mean()),
            "err_rate_swn": float(e_s.mean()),
            "any_err_rate": float(any_err.mean()),
            "shared_all3_err_frac_of_any": float(all_err.sum() / max(1, any_err.sum())),
            "unique_error_correctable_by_majority": float(((e_r.astype(int) + e_c.astype(int) + e_s.astype(int)) == 1).sum() / max(1, any_err.sum())),
            "resid_corr_r50_cnx": float(np.corrcoef(rr, rc)[0, 1]),
            "resid_corr_r50_swn": float(np.corrcoef(rr, rs)[0, 1]),
            "resid_corr_cnx_swn": float(np.corrcoef(rc, rs)[0, 1]),
        }

    def agg(fd):
        return {
            mn: {k: {"mean": float(np.mean(fd[mn][k])), "sd": float(np.std(fd[mn][k], ddof=1)), "per_fold": fd[mn][k]} for k in lab6}
            for mn in METHODS
        }

    res = {
        "n_iv_classes": len(iv_pairs),
        "n_it_classes": len(it_pairs),
        "cholect50_6metrics": agg(fold_t50),
        "cholect45_6metrics": agg(fold_t45),
        "verb_ap_by_quintile": quint_v,
        "triplet_ap_by_quintile": quint_ivt,
        "per_verb_q1_q5": per_verb,
        "architecture_complementarity": comp_stats,
        "latency_benchmark": lat,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print(f"\nTotal time: {time.perf_counter()-t_start:.1f}s")
    print("\n=== CholecT50 6-Metric Summary (%) ===")
    for mn in METHODS:
        s = res["cholect50_6metrics"][mn]
        print(f"{mn:24s}: " + " ".join(f"{k.upper()}={s[k]['mean']*100:5.2f}" for k in ("i", "v", "t", "iv", "it", "ivt")))
    print("\n=== CholecT45 6-Metric Summary (%) ===")
    for mn in ("r50_ema", "swin_ema", "convnext_ema", "fused3_online_cons", "fused3_offline_cons", "fused3_online_hcal", "fused3_offline_hcal"):
        s = res["cholect45_6metrics"][mn]
        print(f"{mn:24s}: " + " ".join(f"{k.upper()}={s[k]['mean']*100:5.2f}" for k in ("i", "v", "t", "iv", "it", "ivt")))


if __name__ == "__main__":
    main()
