"""Mechanistic & fusion analysis for real CholecT50 recognition (run on server).

Computes and exports two pre-specified analyses to JSON:
  1. Corruption-Transition Hazard Trade-off:
     Across RAFT motion quintiles, quantifies both observation degradation
     (single-frame AP / ROC-AUC fall) and state-transition hazard
     P(y_t != y_{t-1}) (instrument set changes from previous annotated second),
     plus performance of S0 (single frame), S1 (causal EMA) and S2 (forced
     motion-discounted EMA, m0=30 px) on stationary vs transition frames in Q5.
     Explains why motion-discounted filtering fails on both ResNet-50 and ConvNeXt-T.
  2. Leak-Free Multi-Backbone + Causal Temporal Score Fusion:
     Combines ResNet-50 (3 seeds) and ConvNeXt-T (seed 0) under the official
     5-fold protocol, tuning the cross-backbone mixing weight w and causal
     smoothing constant a strictly on the 5 validation videos of each fold
     (both probability-space and logit-space filtering), reporting video-wise
     AP for I, V, T, IVT, paired fold t-tests, 50-video sign-flip permutation
     tests, and per-quintile instrument AP curves.

Usage (server):
  python fusion_and_hazard.py <cholect50_root> <mirror_dir> <stageA_raft_dir> <rn50_dir> <convnext_dir> <out_json>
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
W_GRID = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)


def main():
    root, mirror, stageA, rn_dir, cn_dir, out_json = (Path(a) for a in sys.argv[1:7])
    lab = load_frames(root, mirror, load_maps(root))
    video, frame, Yi = lab["video"], lab["frame"], lab["i"]
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}

    # 1. State-transition indicators
    key_y = {(v, int(f)): Yi[i] for i, (v, f) in enumerate(zip(video, frame))}
    step_change = np.array([
        key_y.get((v, int(f) - 1)) is not None and (key_y[(v, int(f) - 1)] != y).any()
        for v, f, y in zip(video, frame, Yi)
    ])
    pm1_change = np.array([
        any(key_y.get((v, int(f) + d)) is not None and (key_y[(v, int(f) + d)] != y).any() for d in (-1, 1))
        for v, f, y in zip(video, frame, Yi)
    ])

    eg = pd.read_csv(stageA / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame])
    )
    m = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    edges = np.array(json.loads((rn_dir / "bins_raft.json").read_text())["edges"])
    qbin = np.where(np.isfinite(m), np.searchsorted(edges, np.nan_to_num(m), side="right"), -1)

    hazard_by_quintile = []
    for b in range(5):
        mb = qbin == b
        hazard_by_quintile.append({
            "quintile": b + 1,
            "n_frames": int(mb.sum()),
            "flow_med_px": float(np.nanmedian(m[mb])),
            "step_transition_rate": float(step_change[mb].mean()),
            "window_pm1s_transition_rate": float(pm1_change[mb].mean()),
            "instrument_present_rate": float((Yi[mb].sum(1) > 0).mean()),
        })

    # Stationary vs state-change decomposition in Q5 for R50 and ConvNeXt
    tradeoff = {}
    for bb_label, od, bb_name in [("resnet50_15runs", rn_dir, "resnet50"), ("convnext_tiny_5runs", cn_dir, "convnext_tiny")]:
        P0, Q1, Q2_forced, Yt, St, Qb = [], [], [], [], [], []
        for k in range(1, 6):
            _, vav, tev = split(k)
            va, te = np.isin(video, vav), np.isin(video, tev)
            for f in sorted(glob.glob(str(od / f"logits_{bb_name}_fold{k}_seed*.npz"))):
                z = np.load(f)
                P = 1.0 / (1.0 + np.exp(-z["i"].astype(np.float64)))
                a_opt = max((video_map(video[va], Yi[va], ema(P, np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
                s1 = ema(P, np.full(len(video), a_opt), seqs, tev)
                s2f = ema(P, weights(m, a_opt, 30.0), seqs, tev)
                P0.append(P[te]); Q1.append(s1[te]); Q2_forced.append(s2f[te])
                Yt.append(Yi[te]); St.append(step_change[te]); Qb.append(qbin[te])
        P0, Q1, Q2_forced, Yt, St, Qb = map(np.concatenate, (P0, Q1, Q2_forced, Yt, St, Qb))
        sub_res = {}
        for sname, mask in [("Q5_all", Qb == 4), ("Q5_stationary", (Qb == 4) & (~St)), ("Q5_transition", (Qb == 4) & St)]:
            sub_res[sname] = {
                "n": int(mask.sum()),
                "ap_single": float(np.nanmean(classwise(Yt[mask], P0[mask]))),
                "ap_ema": float(np.nanmean(classwise(Yt[mask], Q1[mask]))),
                "ap_motion_downweighted_30px": float(np.nanmean(classwise(Yt[mask], Q2_forced[mask]))),
                "auc_single": float(np.nanmean(auc_per_class(Yt[mask], P0[mask]))),
                "auc_ema": float(np.nanmean(auc_per_class(Yt[mask], Q1[mask]))),
                "auc_motion_downweighted_30px": float(np.nanmean(auc_per_class(Yt[mask], Q2_forced[mask]))),
            }
        tradeoff[bb_label] = sub_res

    # 2. Multi-backbone + causal temporal fusion (strictly validation-selected)
    methods = (
        "r50_single", "r50_ema", "r50_3seed_ema",
        "convnext_single", "convnext_ema",
        "fused_single", "fused_prob_ema", "fused_logit_ema",
    )
    fold_ap = {m_name: {c: [] for c in COMPS} for m_name in methods}
    vid_ap = {m_name: {c: {} for c in COMPS} for m_name in methods}
    quint_i = {m_name: [] for m_name in methods}
    tuned_params = {}

    for k in range(1, 6):
        _, vav, tev = split(k)
        va, te = np.isin(video, vav), np.isin(video, tev)
        r_files = sorted(glob.glob(str(rn_dir / f"logits_resnet50_fold{k}_seed*.npz")))
        zr = [np.load(f) for f in r_files]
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

        r_se_ap = {c: [] for c in COMPS}
        r_se_vid = {c: [] for c in COMPS}
        r_se_q = []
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

        # R50 3-seed ensemble + EMA
        a_re = max((video_map(video[va], Yi[va], ema(Pr_ens["i"], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
        for c in COMPS:
            Qc = ema(Pr_ens[c], np.full(len(video), a_re), seqs, tev)
            fold_ap["r50_3seed_ema"][c].append(video_map(video[te], lab[c][te], Qc[te]))
            vid_ap["r50_3seed_ema"][c].update(per_video_ap(video, lab[c], Qc, tev))
            if c == "i":
                quint_i["r50_3seed_ema"].append([float(np.nanmean(classwise(Yi[te & (qbin == b)], Qc[te & (qbin == b)]))) for b in range(5)])

        # ConvNeXt single & EMA
        a_cn = max((video_map(video[va], Yi[va], ema(Pc["i"], np.full(len(video), a_), seqs, vav)[va]), a_) for a_ in A_GRID)[1]
        for c in COMPS:
            fold_ap["convnext_single"][c].append(video_map(video[te], lab[c][te], Pc[c][te]))
            vid_ap["convnext_single"][c].update(per_video_ap(video, lab[c], Pc[c], tev))
            Qc = ema(Pc[c], np.full(len(video), a_cn), seqs, tev)
            fold_ap["convnext_ema"][c].append(video_map(video[te], lab[c][te], Qc[te]))
            vid_ap["convnext_ema"][c].update(per_video_ap(video, lab[c], Qc, tev))
            if c == "i":
                quint_i["convnext_single"].append([float(np.nanmean(classwise(Yi[te & (qbin == b)], Pc["i"][te & (qbin == b)]))) for b in range(5)])
                quint_i["convnext_ema"].append([float(np.nanmean(classwise(Yi[te & (qbin == b)], Qc[te & (qbin == b)]))) for b in range(5)])

        # Cross-backbone single-frame fusion: tune w (ConvNeXt weight) on validation instrument AP
        w_sf = max((video_map(video[va], Yi[va], ((1 - w) * Pr_ens["i"] + w * Pc["i"])[va]), w) for w in W_GRID)[1]
        # Jointly tune (w, a) on validation instrument AP for probability EMA and logit EMA
        _, w_pe, a_pe = max(
            (video_map(video[va], Yi[va], ema((1 - w) * Pr_ens["i"] + w * Pc["i"], np.full(len(video), a_), seqs, vav)[va]), w, a_)
            for w in W_GRID for a_ in A_GRID
        )
        _, w_le, a_le = max(
            (video_map(video[va], Yi[va], (1.0 / (1.0 + np.exp(-ema((1 - w) * Lr_ens["i"] + w * Lc["i"], np.full(len(video), a_), seqs, vav))))[va]), w, a_)
            for w in W_GRID for a_ in A_GRID
        )
        tuned_params[f"fold{k}"] = {"w_single": w_sf, "prob_ema": [w_pe, a_pe], "logit_ema": [w_le, a_le]}

        for c in COMPS:
            Psf = (1 - w_sf) * Pr_ens[c] + w_sf * Pc[c]
            fold_ap["fused_single"][c].append(video_map(video[te], lab[c][te], Psf[te]))
            vid_ap["fused_single"][c].update(per_video_ap(video, lab[c], Psf, tev))

            Qpe = ema((1 - w_pe) * Pr_ens[c] + w_pe * Pc[c], np.full(len(video), a_pe), seqs, tev)
            fold_ap["fused_prob_ema"][c].append(video_map(video[te], lab[c][te], Qpe[te]))
            vid_ap["fused_prob_ema"][c].update(per_video_ap(video, lab[c], Qpe, tev))

            Qle = 1.0 / (1.0 + np.exp(-ema((1 - w_le) * Lr_ens[c] + w_le * Lc[c], np.full(len(video), a_le), seqs, tev)))
            fold_ap["fused_logit_ema"][c].append(video_map(video[te], lab[c][te], Qle[te]))
            vid_ap["fused_logit_ema"][c].update(per_video_ap(video, lab[c], Qle, tev))

            if c == "i":
                quint_i["fused_single"].append([float(np.nanmean(classwise(Yi[te & (qbin == b)], Psf[te & (qbin == b)]))) for b in range(5)])
                quint_i["fused_prob_ema"].append([float(np.nanmean(classwise(Yi[te & (qbin == b)], Qpe[te & (qbin == b)]))) for b in range(5)])
                quint_i["fused_logit_ema"].append([float(np.nanmean(classwise(Yi[te & (qbin == b)], Qle[te & (qbin == b)]))) for b in range(5)])

    summary_table = {
        m_name: {
            c: {"mean": float(np.mean(fold_ap[m_name][c])), "sd": float(np.std(fold_ap[m_name][c], ddof=1)), "per_fold": fold_ap[m_name][c]}
            for c in COMPS
        }
        for m_name in methods
    }
    quintile_curves = {m_name: np.mean(quint_i[m_name], 0).tolist() for m_name in methods}

    contrasts = {}
    for cname, (ma, mb) in [
        ("convnext_ema_vs_single", ("convnext_ema", "convnext_single")),
        ("fused_logit_ema_vs_convnext_ema", ("fused_logit_ema", "convnext_ema")),
        ("fused_logit_ema_vs_r50_3seed_ema", ("fused_logit_ema", "r50_3seed_ema")),
        ("fused_prob_ema_vs_convnext_ema", ("fused_prob_ema", "convnext_ema")),
    ]:
        vids = sorted(vid_ap[ma]["i"])
        dv = np.array([vid_ap[ma]["i"][v] - vid_ap[mb]["i"][v] for v in vids])
        contrasts[cname] = {
            "fold_i": paired_t(fold_ap[ma]["i"], fold_ap[mb]["i"]),
            "video_i": {"diff": float(dv.mean()), "wins": int((dv > 0).sum()), "n_videos": len(dv), "p_perm": perm_test(dv)},
        }

    res = {
        "hazard_by_motion_quintile": hazard_by_quintile,
        "q5_corruption_transition_tradeoff": tradeoff,
        "fusion_summary": summary_table,
        "instrument_ap_by_quintile": quintile_curves,
        "tuned_params": tuned_params,
        "contrasts": contrasts,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print("=== Hazard by motion quintile ===")
    for h in hazard_by_quintile:
        print(f"Q{h['quintile']} (flow {h['flow_med_px']:.1f} px): step_change={h['step_transition_rate']*100:.2f}%, pm1s={h['window_pm1s_transition_rate']*100:.2f}%")
    print("\n=== Fusion summary (video-wise AP %) ===")
    for m_name in methods:
        s = summary_table[m_name]
        print(f"{m_name:18s}: " + "  ".join(f"{c}={s[c]['mean']*100:.2f}+-{s[c]['sd']*100:.2f}" for c in COMPS))
    print("\n=== Contrasts (instrument AP) ===")
    for cname, cval in contrasts.items():
        f, v = cval["fold_i"], cval["video_i"]
        print(f"{cname:34s}: fold {f['diff']*100:+.2f} (wins {f['wins']}/5, p={f['p']:.4f}) | video {v['diff']*100:+.2f} (wins {v['wins']}/50, p={v['p_perm']:.4g})")


if __name__ == "__main__":
    main()
