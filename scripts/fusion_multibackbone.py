"""Comprehensive leak-free multi-backbone temporal fusion and Proposition 3 verification.

Supports 2 backbones (ResNet-50 3-seed + ConvNeXt-T) or 3 backbones (+ Swin-T)
automatically whenever `swin_dir` contains all 5 official fold logits.

Outputs:
  1. Empirical verification of Proposition 3 across RAFT motion quintiles Q1..Q5:
     - observation squared error sigma^2(m) = E[(p_t - y_t)^2 | Q]
     - state-transition squared innovation delta^2(m) = E[(y_t - y_{t-1})^2 | Q]
     - prior filtering MSE V(m) = E[(q_{t-1} - y_{t-1})^2 | Q]
     - theoretical optimal gain a*(m) = (V + delta^2) / (V + delta^2 + sigma^2)
     - Q5 stationary vs. transition breakdown under S0, S1, and forced S2 (m0=30 px)
  2. Leak-free official 5-fold video-wise AP (I, V, T, IVT) for:
     - Each single backbone (single-frame, online causal EMA, offline zero-phase bi-EMA)
     - Cross-architecture fusion (2-backbone and 3-backbone if available):
       * single-frame score fusion
       * online causal probability-space EMA (shared & per-task validation-tuned)
       * online causal logit-space EMA
       * offline zero-phase bidirectional EMA (bi-EMA)
       * hierarchical component-triplet factorized consistency (online & offline)
  3. Full statistical contrasts (exact Student-t df=4 with 95% CI, fold wins,
     50-video sign-flip permutation p-value, and per-quintile Q1..Q5 curves).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import classwise, load_maps, video_map  # noqa: E402
from m1_confound import auc_per_class  # noqa: E402
from motion_smoothing import A_GRID, ema, paired_t, per_video_ap, perm_test, weights  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402

COMPS = ("i", "v", "t", "ivt")
T_CRIT_DF4 = 2.7764451051977987  # exact two-sided 95% t-critical for df=4


def bi_ema(P: np.ndarray, a_val: float, seqs: dict, vids) -> np.ndarray:
    """Zero-phase bidirectional exponential moving average (offline whole-video)."""
    out = P.copy()
    for v in vids:
        ix = seqs[v]
        arr = P[ix]
        fwd = np.empty_like(arr)
        bwd = np.empty_like(arr)
        fwd[0] = arr[0]
        for t in range(1, len(ix)):
            fwd[t] = (1.0 - a_val) * fwd[t - 1] + a_val * arr[t]
        bwd[-1] = arr[-1]
        for t in range(len(ix) - 2, -1, -1):
            bwd[t] = (1.0 - a_val) * bwd[t + 1] + a_val * arr[t]
        out[ix] = 0.5 * (fwd + bwd)
    return out


def simplex_grid_2():
    return [(1.0 - w, w) for w in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)]


def simplex_grid_3():
    pts = set()
    steps = (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0)
    for w1 in steps:
        for w2 in steps:
            w3 = round(1.0 - w1 - w2, 4)
            if -1e-6 <= w3 <= 1.0 + 1e-6:
                pts.add((round(w1, 4), round(w2, 4), round(max(0.0, w3), 4)))
    pts.add((round(1 / 3, 4), round(1 / 3, 4), round(1 - 2 * round(1 / 3, 4), 4)))
    return sorted(pts)


def paired_stats(a_folds, b_folds, vid_a, vid_b):
    ft = paired_t(a_folds, b_folds)
    se = ft["sd"] / np.sqrt(ft["n"])
    ft["ci95_half"] = float(T_CRIT_DF4 * se)
    vids = sorted(vid_a)
    dv = np.array([vid_a[v] - vid_b[v] for v in vids])
    return {
        "fold": ft,
        "video": {
            "diff": float(dv.mean()),
            "wins": int((dv > 0).sum()),
            "n_videos": int(len(dv)),
            "p_perm": float(perm_test(dv)),
        },
    }


def main():
    root, mirror, stageA, rn_dir, cn_dir = (Path(a) for a in sys.argv[1:6])
    sw_dir = Path(sys.argv[6]) if len(sys.argv) > 7 else None
    out_json = Path(sys.argv[7] if len(sys.argv) > 7 else sys.argv[6])

    has_swin = (
        sw_dir is not None
        and sw_dir.exists()
        and all((sw_dir / f"logits_swin_t_fold{k}_seed0.npz").exists() for k in range(1, 6))
    )
    print(f"Backbones active: R50 (3 seeds) + ConvNeXt-T + Swin-T={has_swin}", flush=True)

    maps = load_maps(root)
    lab = load_frames(root, mirror, maps)
    video, frame, Yi = lab["video"], lab["frame"], lab["i"]
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}

    # Transition arrays
    key_idx = {(v, int(f)): i for i, (v, f) in enumerate(zip(video, frame))}
    prev_idx = np.array([key_idx.get((v, int(f) - 1), -1) for v, f in zip(video, frame)])
    has_prev = prev_idx >= 0
    step_change = np.zeros(len(video), dtype=bool)
    step_sq_diff = np.full(len(video), np.nan, dtype=np.float64)
    step_change[has_prev] = (Yi[has_prev] != Yi[prev_idx[has_prev]]).any(axis=1)
    step_sq_diff[has_prev] = ((Yi[has_prev] - Yi[prev_idx[has_prev]]) ** 2).mean(axis=1)

    pm1_change = np.array([
        any(key_idx.get((v, int(f) + d)) is not None and (Yi[key_idx[(v, int(f) + d)]] != y).any() for d in (-1, 1))
        for v, f, y in zip(video, frame, Yi)
    ])

    eg = pd.read_csv(stageA / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame])
    )
    m = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    bins_file = cn_dir / "bins_raft.json"
    if not bins_file.exists():
        bins_file = rn_dir / "bins_raft.json"
    edges = np.array(json.loads(bins_file.read_text())["edges"])
    qbin = np.where(np.isfinite(m), np.searchsorted(edges, np.nan_to_num(m), side="right"), -1)

    # -------------------------------------------------------------------------
    # 1. Empirical Proposition 3 verification (variance, hazard, optimal gain)
    # -------------------------------------------------------------------------
    bb_specs = [
        ("resnet50_15runs", rn_dir, "resnet50"),
        ("convnext_tiny_5runs", cn_dir, "convnext_tiny"),
    ]
    if has_swin:
        bb_specs.append(("swin_t_5runs", sw_dir, "swin_t"))

    prop3_by_backbone = {}
    q5_tradeoff = {}
    for bb_label, od, bb_name in bb_specs:
        P0, Q1, Q1_prev, Q2f, Yt, Yprev, Hprev, St, Qb = [], [], [], [], [], [], [], [], []
        for k in range(1, 6):
            _, vav, tev = split(k)
            va, te = np.isin(video, vav), np.isin(video, tev)
            for f in sorted(glob.glob(str(od / f"logits_{bb_name}_fold{k}_seed*.npz"))):
                z = np.load(f)
                P = 1.0 / (1.0 + np.exp(-z["i"].astype(np.float64)))
                a_opt = max((video_map(video[va], Yi[va], ema(P, np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                s1 = ema(P, np.full(len(video), a_opt), seqs, tev)
                s2f = ema(P, weights(m, a_opt, 30.0), seqs, tev)
                te_ix = np.where(te)[0]
                p_ix = prev_idx[te_ix]
                ok_p = p_ix >= 0
                P0.append(P[te_ix])
                Q1.append(s1[te_ix])
                qp = np.full_like(s1[te_ix], np.nan)
                yp = np.full_like(Yi[te_ix], np.nan, dtype=np.float64)
                qp[ok_p] = s1[p_ix[ok_p]]
                yp[ok_p] = Yi[p_ix[ok_p]]
                Q1_prev.append(qp)
                Yprev.append(yp)
                Hprev.append(ok_p)
                Q2f.append(s2f[te_ix])
                Yt.append(Yi[te_ix])
                St.append(step_change[te_ix])
                Qb.append(qbin[te_ix])
        P0, Q1, Q1_prev, Q2f, Yt, Yprev, Hprev, St, Qb = map(np.concatenate, (P0, Q1, Q1_prev, Q2f, Yt, Yprev, Hprev, St, Qb))

        rows = []
        for b in range(5):
            mb = (Qb == b) & Hprev
            sigma2 = float(((P0[mb] - Yt[mb]) ** 2).mean())
            delta2 = float(((Yt[mb] - Yprev[mb]) ** 2).mean())
            v_prev = float(((Q1_prev[mb] - Yprev[mb]) ** 2).mean())
            a_star = float((v_prev + delta2) / (v_prev + delta2 + sigma2))
            rows.append({
                "quintile": b + 1,
                "sigma2_obs_mse": sigma2,
                "delta2_trans_mse": delta2,
                "V_prev_mse": v_prev,
                "a_star_opt_gain": a_star,
                "step_any_transition_rate": float(St[Qb == b].mean()),
            })
        prop3_by_backbone[bb_label] = rows

        sub_res = {}
        for sname, mask in [("Q5_all", Qb == 4), ("Q5_stationary", (Qb == 4) & (~St)), ("Q5_transition", (Qb == 4) & St)]:
            sub_res[sname] = {
                "n": int(mask.sum()),
                "ap_single": float(np.nanmean(classwise(Yt[mask], P0[mask]))),
                "ap_ema": float(np.nanmean(classwise(Yt[mask], Q1[mask]))),
                "ap_motion_downweighted_30px": float(np.nanmean(classwise(Yt[mask], Q2f[mask]))),
                "auc_single": float(np.nanmean(auc_per_class(Yt[mask], P0[mask]))),
                "auc_ema": float(np.nanmean(auc_per_class(Yt[mask], Q1[mask]))),
                "auc_motion_downweighted_30px": float(np.nanmean(auc_per_class(Yt[mask], Q2f[mask]))),
            }
        q5_tradeoff[bb_label] = sub_res

    hazard_by_quintile = []
    for b in range(5):
        mb = qbin == b
        hazard_by_quintile.append({
            "quintile": b + 1,
            "n_frames": int(mb.sum()),
            "flow_med_px": float(np.nanmedian(m[mb])),
            "step_transition_rate": float(step_change[mb].mean()),
            "step_classwise_delta2": float(np.nanmean(step_sq_diff[mb])),
            "window_pm1s_transition_rate": float(pm1_change[mb].mean()),
            "instrument_present_rate": float((Yi[mb].sum(1) > 0).mean()),
        })

    # -------------------------------------------------------------------------
    # 2. Multi-backbone online & offline fusion (strictly leak-free per fold)
    # -------------------------------------------------------------------------
    methods = [
        "r50_single", "r50_ema", "r50_3seed_ema", "r50_3seed_bi_ema",
        "convnext_single", "convnext_ema", "convnext_bi_ema",
        "fused2_single", "fused2_online_ema", "fused2_online_shared", "fused2_logit_online_ema", "fused2_online_cons",
        "fused2_offline_bi_ema", "fused2_offline_shared", "fused2_logit_offline_bi_ema", "fused2_offline_cons",
    ]
    if has_swin:
        methods += [
            "swin_single", "swin_ema", "swin_bi_ema",
            "fused3_single", "fused3_online_ema", "fused3_online_shared", "fused3_logit_online_ema", "fused3_online_cons",
            "fused3_offline_bi_ema", "fused3_offline_shared", "fused3_logit_offline_bi_ema", "fused3_offline_cons",
        ]

    fold_ap = {mn: {c: [] for c in COMPS} for mn in methods}
    vid_ap = {mn: {c: {} for c in COMPS} for mn in methods}
    quint_i = {mn: [] for mn in methods}
    tuned = {}

    def record(mn, c, pred_full, te, tev):
        fold_ap[mn][c].append(video_map(video[te], lab[c][te], pred_full[te]))
        vid_ap[mn][c].update(per_video_ap(video, lab[c], pred_full, tev))
        if c == "i":
            quint_i[mn].append([float(np.nanmean(classwise(Yi[te & (qbin == b)], pred_full[te & (qbin == b)]))) for b in range(5)])

    def tune_and_apply_fusion(P_list, grid, mode, va, te, vav, tev, is_logit=False, shared_on_inst=False):
        """Tune mixing weights + smoothing strictly on validation videos.
        Uses exact linearity of EMA / bi-EMA to precompute per-backbone filtered streams.
        """
        out_full = {}
        chosen = {}
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))
        comps_to_tune = ("i",) if shared_on_inst else COMPS

        pre_va = {}
        for c in comps_to_tune:
            if mode == "single":
                pre_va[c] = {None: [P[c][va] for P in P_list]}
            elif mode == "online":
                pre_va[c] = {a_: [ema(P[c], np.full(len(video), a_), seqs, vav)[va] for P in P_list] for a_ in A_GRID}
            else:
                pre_va[c] = {a_: [bi_ema(P[c], a_, seqs, vav)[va] for P in P_list] for a_ in A_GRID}

        for c in comps_to_tune:
            best_val, best_cfg = -1.0, None
            a_choices = (None,) if mode == "single" else A_GRID
            y_va = lab[c][va]
            v_va = video[va]
            for a_ in a_choices:
                streams_va = pre_va[c][a_]
                for ws in grid:
                    X_va = sum(w * S for w, S in zip(ws, streams_va))
                    Q_va = sig(X_va) if is_logit else X_va
                    sc = video_map(v_va, y_va, Q_va)
                    if sc > best_val:
                        best_val, best_cfg = sc, (ws, a_)
            chosen[c] = {"w": list(best_cfg[0]), "a": best_cfg[1]}

        if shared_on_inst:
            for c in COMPS:
                chosen[c] = dict(chosen["i"])

        for c in COMPS:
            ws, a_opt = chosen[c]["w"], chosen[c]["a"]
            Xmix = sum(w * P[c] for w, P in zip(ws, P_list))
            if mode == "single":
                Q = sig(Xmix) if is_logit else Xmix
            elif mode == "online":
                Xf = ema(Xmix, np.full(len(video), a_opt), seqs, vav + tev)
                Q = sig(Xf) if is_logit else Xf
            else:
                Xf = bi_ema(Xmix, a_opt, seqs, vav + tev)
                Q = sig(Xf) if is_logit else Xf
            out_full[c] = Q
        return out_full, chosen

    def apply_consistency(Q_dict, va, te):
        prior = Q_dict["i"][:, maps[:, 1]] * Q_dict["v"][:, maps[:, 2]] * Q_dict["t"][:, maps[:, 3]]
        _, g_opt = max(
            (video_map(video[va], lab["ivt"][va], (Q_dict["ivt"][va] ** g) * (np.clip(prior[va], 1e-6, 1.0) ** (1.0 - g))), g)
            for g in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
        )
        S_ivt = (Q_dict["ivt"] ** g_opt) * (np.clip(prior, 1e-6, 1.0) ** (1.0 - g_opt))
        out = dict(Q_dict)
        out["ivt"] = S_ivt
        return out, g_opt

    g2 = simplex_grid_2()
    g3 = simplex_grid_3()

    for k in range(1, 6):
        _, vav, tev = split(k)
        va, te = np.isin(video, vav), np.isin(video, tev)
        zr = [np.load(f) for f in sorted(glob.glob(str(rn_dir / f"logits_resnet50_fold{k}_seed*.npz")))]
        zc = np.load(cn_dir / f"logits_convnext_tiny_fold{k}_seed0.npz")
        Lr_seeds = [{c: z[c].astype(np.float64) for c in COMPS} for z in zr]
        Pr_seeds = [{c: 1.0 / (1.0 + np.exp(-L[c])) for c in COMPS} for L in Lr_seeds]
        Lr_ens = {c: np.mean([L[c] for L in Lr_seeds], 0) for c in COMPS}
        Pr_ens = {c: np.mean([P[c] for P in Pr_seeds], 0) for c in COMPS}
        Lc = {c: zc[c].astype(np.float64) for c in COMPS}
        Pc = {c: 1.0 / (1.0 + np.exp(-Lc[c])) for c in COMPS}

        # R50 single & single+EMA (mean over 3 seeds)
        for c in COMPS:
            fold_ap["r50_single"][c].append(float(np.mean([video_map(video[te], lab[c][te], P[c][te]) for P in Pr_seeds])))
            for v in tev:
                vid_ap["r50_single"][c][v] = float(np.mean([per_video_ap(video, lab[c], P[c], [v])[v] for P in Pr_seeds]))
        quint_i["r50_single"].append(np.mean([
            [float(np.nanmean(classwise(Yi[te & (qbin == b)], P["i"][te & (qbin == b)]))) for b in range(5)]
            for P in Pr_seeds
        ], 0).tolist())

        r_se_ap, r_se_vid, r_se_q = {c: [] for c in COMPS}, {c: [] for c in COMPS}, []
        for P in Pr_seeds:
            a1 = max((video_map(video[va], Yi[va], ema(P["i"], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            for c in COMPS:
                Qc = ema(P[c], np.full(len(video), a1), seqs, tev)
                r_se_ap[c].append(video_map(video[te], lab[c][te], Qc[te]))
                r_se_vid[c].append(per_video_ap(video, lab[c], Qc, tev))
                if c == "i":
                    r_se_q.append([float(np.nanmean(classwise(Yi[te & (qbin == b)], Qc[te & (qbin == b)]))) for b in range(5)])
        for c in COMPS:
            fold_ap["r50_ema"][c].append(float(np.mean(r_se_ap[c])))
            for v in tev:
                vid_ap["r50_ema"][c][v] = float(np.mean([d[v] for d in r_se_vid[c]]))
        quint_i["r50_ema"].append(np.mean(r_se_q, 0).tolist())

        # R50 3-seed EMA & bi-EMA
        for c in COMPS:
            a_on = max((video_map(video[va], lab[c][va], ema(Pr_ens[c], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            record("r50_3seed_ema", c, ema(Pr_ens[c], np.full(len(video), a_on), seqs, tev), te, tev)
            a_off = max((video_map(video[va], lab[c][va], bi_ema(Pr_ens[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            record("r50_3seed_bi_ema", c, bi_ema(Pr_ens[c], a_off, seqs, tev), te, tev)

        # ConvNeXt-T single, EMA, bi-EMA
        for c in COMPS:
            record("convnext_single", c, Pc[c], te, tev)
            a_on = max((video_map(video[va], lab[c][va], ema(Pc[c], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            record("convnext_ema", c, ema(Pc[c], np.full(len(video), a_on), seqs, tev), te, tev)
            a_off = max((video_map(video[va], lab[c][va], bi_ema(Pc[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
            record("convnext_bi_ema", c, bi_ema(Pc[c], a_off, seqs, tev), te, tev)

        # 2-backbone fusion (R50 + ConvNeXt-T)
        f2_s, c2_s = tune_and_apply_fusion([Pr_ens, Pc], g2, "single", va, te, vav, tev)
        f2_on, c2_on = tune_and_apply_fusion([Pr_ens, Pc], g2, "online", va, te, vav, tev)
        f2_ons, _ = tune_and_apply_fusion([Pr_ens, Pc], g2, "online", va, te, vav, tev, shared_on_inst=True)
        f2_lon, c2_lon = tune_and_apply_fusion([Lr_ens, Lc], g2, "online", va, te, vav, tev, is_logit=True)
        f2_on_c, g2_on = apply_consistency(f2_on, va, te)
        f2_off, c2_off = tune_and_apply_fusion([Pr_ens, Pc], g2, "offline", va, te, vav, tev)
        f2_offs, _ = tune_and_apply_fusion([Pr_ens, Pc], g2, "offline", va, te, vav, tev, shared_on_inst=True)
        f2_loff, c2_loff = tune_and_apply_fusion([Lr_ens, Lc], g2, "offline", va, te, vav, tev, is_logit=True)
        f2_off_c, g2_off = apply_consistency(f2_off, va, te)
        for c in COMPS:
            record("fused2_single", c, f2_s[c], te, tev)
            record("fused2_online_ema", c, f2_on[c], te, tev)
            record("fused2_online_shared", c, f2_ons[c], te, tev)
            record("fused2_logit_online_ema", c, f2_lon[c], te, tev)
            record("fused2_online_cons", c, f2_on_c[c], te, tev)
            record("fused2_offline_bi_ema", c, f2_off[c], te, tev)
            record("fused2_offline_shared", c, f2_offs[c], te, tev)
            record("fused2_logit_offline_bi_ema", c, f2_loff[c], te, tev)
            record("fused2_offline_cons", c, f2_off_c[c], te, tev)
        tuned[f"fold{k}"] = {"f2_single": c2_s, "f2_online": c2_on, "f2_logit_online": c2_lon, "f2_offline": c2_off, "f2_logit_offline": c2_loff, "g2_on": g2_on, "g2_off": g2_off}

        if has_swin:
            zs = np.load(sw_dir / f"logits_swin_t_fold{k}_seed0.npz")
            Ls = {c: zs[c].astype(np.float64) for c in COMPS}
            Ps = {c: 1.0 / (1.0 + np.exp(-Ls[c])) for c in COMPS}
            for c in COMPS:
                record("swin_single", c, Ps[c], te, tev)
                a_on = max((video_map(video[va], lab[c][va], ema(Ps[c], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                record("swin_ema", c, ema(Ps[c], np.full(len(video), a_on), seqs, tev), te, tev)
                a_off = max((video_map(video[va], lab[c][va], bi_ema(Ps[c], a_, seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                record("swin_bi_ema", c, bi_ema(Ps[c], a_off, seqs, tev), te, tev)
            f3_s, c3_s = tune_and_apply_fusion([Pr_ens, Pc, Ps], g3, "single", va, te, vav, tev)
            f3_on, c3_on = tune_and_apply_fusion([Pr_ens, Pc, Ps], g3, "online", va, te, vav, tev)
            f3_ons, _ = tune_and_apply_fusion([Pr_ens, Pc, Ps], g3, "online", va, te, vav, tev, shared_on_inst=True)
            f3_lon, c3_lon = tune_and_apply_fusion([Lr_ens, Lc, Ls], g3, "online", va, te, vav, tev, is_logit=True)
            f3_on_c, g3_on = apply_consistency(f3_on, va, te)
            f3_off, c3_off = tune_and_apply_fusion([Pr_ens, Pc, Ps], g3, "offline", va, te, vav, tev)
            f3_offs, _ = tune_and_apply_fusion([Pr_ens, Pc, Ps], g3, "offline", va, te, vav, tev, shared_on_inst=True)
            f3_loff, c3_loff = tune_and_apply_fusion([Lr_ens, Lc, Ls], g3, "offline", va, te, vav, tev, is_logit=True)
            f3_off_c, g3_off = apply_consistency(f3_off, va, te)
            for c in COMPS:
                record("fused3_single", c, f3_s[c], te, tev)
                record("fused3_online_ema", c, f3_on[c], te, tev)
                record("fused3_online_shared", c, f3_ons[c], te, tev)
                record("fused3_logit_online_ema", c, f3_lon[c], te, tev)
                record("fused3_online_cons", c, f3_on_c[c], te, tev)
                record("fused3_offline_bi_ema", c, f3_off[c], te, tev)
                record("fused3_offline_shared", c, f3_offs[c], te, tev)
                record("fused3_logit_offline_bi_ema", c, f3_loff[c], te, tev)
                record("fused3_offline_cons", c, f3_off_c[c], te, tev)
            tuned[f"fold{k}"].update({"f3_single": c3_s, "f3_online": c3_on, "f3_logit_online": c3_lon, "f3_offline": c3_off, "f3_logit_offline": c3_loff, "g3_on": g3_on, "g3_off": g3_off})

    summary = {
        mn: {
            c: {"mean": float(np.mean(fold_ap[mn][c])), "sd": float(np.std(fold_ap[mn][c], ddof=1)), "per_fold": fold_ap[mn][c]}
            for c in COMPS
        }
        for mn in methods
    }
    quintiles = {mn: np.mean(quint_i[mn], 0).tolist() for mn in methods}

    contrast_pairs = [
        ("r50_ema_vs_single", "r50_ema", "r50_single", "i"),
        ("convnext_ema_vs_single", "convnext_ema", "convnext_single", "i"),
        ("fused2_online_vs_r50_3seed_ema", "fused2_online_ema", "r50_3seed_ema", "i"),
        ("fused2_online_vs_convnext_ema", "fused2_online_ema", "convnext_ema", "i"),
        ("fused2_offline_vs_online", "fused2_offline_bi_ema", "fused2_online_ema", "i"),
        ("fused2_offline_vs_convnext_bi", "fused2_offline_bi_ema", "convnext_bi_ema", "i"),
        ("fused2_online_cons_vs_ema_ivt", "fused2_online_cons", "fused2_online_ema", "ivt"),
        ("fused2_offline_cons_vs_bi_ivt", "fused2_offline_cons", "fused2_offline_bi_ema", "ivt"),
    ]
    if has_swin:
        contrast_pairs += [
            ("swin_ema_vs_single", "swin_ema", "swin_single", "i"),
            ("fused3_online_vs_r50_3seed_ema", "fused3_online_ema", "r50_3seed_ema", "i"),
            ("fused3_online_vs_swin_ema", "fused3_online_ema", "swin_ema", "i"),
            ("fused3_online_vs_convnext_ema", "fused3_online_ema", "convnext_ema", "i"),
            ("fused3_online_vs_fused2_online", "fused3_online_ema", "fused2_online_ema", "i"),
            ("fused3_offline_vs_fused2_offline", "fused3_offline_bi_ema", "fused2_offline_bi_ema", "i"),
            ("fused3_offline_vs_convnext_bi", "fused3_offline_bi_ema", "convnext_bi_ema", "i"),
            ("fused3_offline_vs_online_i", "fused3_offline_bi_ema", "fused3_online_ema", "i"),
            ("fused3_online_cons_vs_ema_ivt", "fused3_online_cons", "fused3_online_ema", "ivt"),
            ("fused3_offline_cons_vs_bi_ivt", "fused3_offline_cons", "fused3_offline_bi_ema", "ivt"),
        ]

    contrasts = {
        cname: paired_stats(fold_ap[ma][c], fold_ap[mb][c], vid_ap[ma][c], vid_ap[mb][c])
        for cname, ma, mb, c in contrast_pairs
    }

    res = {
        "has_swin": has_swin,
        "hazard_by_motion_quintile": hazard_by_quintile,
        "prop3_empirical": prop3_by_backbone,
        "q5_corruption_transition_tradeoff": q5_tradeoff,
        "fusion_summary": summary,
        "instrument_ap_by_quintile": quintiles,
        "tuned_params": tuned,
        "contrasts": contrasts,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))

    print("\n=== Proposition 3 Empirical Quantities (sigma^2, delta^2, V, a*) ===")
    for bbn, rows in prop3_by_backbone.items():
        print(f"-- {bbn} --")
        for r in rows:
            print(f"  Q{r['quintile']}: sigma2={r['sigma2_obs_mse']:.4f}  delta2={r['delta2_trans_mse']:.4f}  "
                  f"V={r['V_prev_mse']:.4f}  a*={r['a_star_opt_gain']:.3f}  step_trans={r['step_any_transition_rate']*100:.2f}%")

    print("\n=== Multi-Backbone Fusion Summary (Official 5-Fold Video-Wise AP %) ===")
    for mn in methods:
        s = summary[mn]
        print(f"{mn:24s}: " + "  ".join(f"{c}={s[c]['mean']*100:5.2f}+-{s[c]['sd']*100:4.2f}" for c in COMPS) + f"  | Q5_I={quintiles[mn][4]*100:5.2f}")

    print("\n=== Key Paired Contrasts ===")
    for ck, cv in contrasts.items():
        f, v = cv["fold"], cv["video"]
        print(f"{ck:35s}: fold {f['diff']*100:+.2f} +- {f['ci95_half']*100:.2f} ({f['wins']}/5, t={f['t']:.2f}, p={f['p']:.4g}) | "
              f"video {v['diff']*100:+.2f} ({v['wins']}/{v['n_videos']}, p={v['p_perm']:.4g})")


if __name__ == "__main__":
    main()
