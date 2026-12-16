"""Comprehensive audit of every empirical metric reported in the manuscript."""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def load(rel: str):
    return json.loads((R / rel).read_text(encoding="utf-8"))


def main():
    # 1. Stage A RAFT (E1)
    sa = load("cholect50_stageA_raft/stageA_v2.json")
    mc = load("cholect50_stageA_raft/model_check_raft.json")
    print("=== E1: CholecT50 Stage A RAFT ===")
    print("keys:", list(sa.keys()))
    print("motion keys:", list(sa["motion"].keys()))
    print("coherence keys:", list(sa["coherence"].keys()))
    print("sparse keys:", list(sa["sparse"].keys()))
    print("flow_med p50/p75/p90/p99:",
          round(sa["motion"]["flow_med_all"]["p50"], 2),
          round(sa["motion"]["flow_med_all"]["p75"], 1),
          round(sa["motion"]["flow_med_all"]["p90"], 1),
          round(sa["motion"]["flow_med_all"]["p99"], 1))
    for k in sa["motion"]:
        if "ci" in k or "instrument" in k or "gt" in k:
            print(f"  motion.{k}:", sa["motion"][k])
    for k in sa["coherence"]:
        if any(x in k for x in ("share4", "static", "res", "ci")):
            print(f"  coherence.{k}:", sa["coherence"][k])
    print("  model_check real:", {k: round(v["p50"], 3) for k, v in mc["real"].items() if isinstance(v, dict) and "p50" in v})

    # 2. StereoMIS (E2)
    sm = load("stereomis/gt1s_aligned/chaining_summary.json")
    print("\n=== E2: StereoMIS Chaining & Velocity ===")
    for k in ("camera_moving_ge2px", "camera_fast_ge30px"):
        g = sm[k]
        print(f"  {k} (n={g['n']}): 1s_sp={g['sparse_1s_direct']['skill']:.3f} (pass {g['sparse_1s_pass']*100:.1f}%), "
              f"20Hz_sp={g['sparse_20hz_chained']['skill']:.3f} {tuple(round(x,3) for x in g['sparse_20hz_chained']['ci'])} "
              f"(step_pass {g['chain_20hz_step_pass']*100:.1f}%), "
              f"20Hz_fb={g['farneback_20hz_chained']['skill']:.3f}, "
              f"1s_raft={g['raft_1s_direct']['skill']:.3f}, hfloor={g['homography_floor']['skill']:.3f}")
    print("  Camera still velocity:", {k: (round(v["flow_med_px"], 2), round(v["vel_med_px_per_s"], 2), round(v["c4_med"], 2))
                                       for k, v in sm["velocity_matched"]["camera_still_velocity"].items()})

    # 3. Simulator v3 (E3, E4)
    p1 = load("p1v3/p1v2_analysis.json")
    p1j1 = load("p1v3/p1v2_analysis_j1.json")
    p1j2 = load("p1v3/p1v2_analysis_j2.json")
    print("\n=== E3: Simulator v3 Identifiability ===")
    for tag, d in [("rigid", p1), ("1px", p1j1), ("2px", p1j2)]:
        ov = d["overall"]["est"]
        print(f"  {tag:6s}: blind={ov['blind RANSAC']['skill']:.3f}, oracle->blind={ov['oracle R -> blind']['skill']:.3f}, "
              f"oracle->id={ov['oracle R -> identity']['skill']:.3f} (pass {ov['oracle R -> identity']['ok_rate']*100:.1f}%), "
              f"learned={ov['learned ego']['skill']:.3f}")

    p2 = load("p2v3_raft/p2v2_results.json")
    print("\n=== E4: Policy Shift v3 RAFT ===")
    for k, v in p2["acc"].items():
        if k.startswith("follows|") or k.startswith("independent|"):
            print(f"  {k:28s}:", {tk.split("/")[0]: round(tv["mean"], 3) for tk, tv in v.items()})

    # 4. E5/E6/E7/E8/E9
    r50_m1 = load("official_rn50/m1_confound_raft_15runs.json")
    cnx_m1 = load("official_convnext/m1_confound_raft.json")
    swn_m1 = load("official_swin/m1_confound_raft.json")
    print("\n=== E5/E9: Motion Quintiles (Pooled AP / AUC) ===")
    for name, d in [("ResNet-50 (15 runs)", r50_m1), ("ConvNeXt-T (5 folds)", cnx_m1), ("Swin-T (5 folds)", swn_m1)]:
        aps = [round(q["inst"]["ap"] * 100, 1) for q in d["by_quintile"]]
        aucs = [round(q["inst"]["auc"], 3) for q in d["by_quintile"]]
        wv = d["within_video"]["inst"]
        print(f"  {name:22s}: AP={aps}, AUC={aucs}, within_vid={wv['videos_worse']}/{wv['n_videos']} (d={wv['mean_diff_top_minus_bottom']:.4f}, p={wv['p_perm']:.2e})")

    fh = load("fusion_and_hazard/multibackbone_summary.json")
    print("\n=== E8/E9: Multi-Backbone Fusion & Hazard Summary ===")
    for mname, mv in fh["fusion_summary"].items():
        print(f"  {mname:28s}: I={mv['i']['mean']*100:.2f}+-{mv['i']['sd']*100:.2f}  "
              f"V={mv['v']['mean']*100:.2f}+-{mv['v']['sd']*100:.2f}  "
              f"T={mv['t']['mean']*100:.2f}+-{mv['t']['sd']*100:.2f}  "
              f"IVT={mv['ivt']['mean']*100:.2f}+-{mv['ivt']['sd']*100:.2f}")
    print("  Contrasts:")
    for ck, cv in fh["contrasts"].items():
        f, v = cv["fold"], cv["video"]
        print(f"    {ck:34s}: fold {f['diff']*100:+.2f} +- {f['ci95_half']*100:.2f} ({f['wins']}/5, t={f['t']:.2f}, p={f['p']:.4g}) | "
              f"video {v['diff']*100:+.2f} ({v['wins']}/{v['n_videos']}, p={v['p_perm']:.4g})")

    au = load("audit/summary.json")
    print("\n=== E7: End-to-End Audit ===")
    for k in ("rn18", "rn18b", "rn18c", "rn18aug", "rn18aug0", "unet"):
        if k in au:
            ti = au[k]["tasks"]["sel/inst"]
            tv = au[k]["tasks"]["sel/verb"]
            tt = au[k]["tasks"]["sel/trip"]
            print(f"  {k:10s}: I={ti['route_mean']:.3f} (ctrl {ti['ctrl_mean']:.3f}, d={ti['gap_mean']:+.3f}, p={ti['gap_p']:.4f}) | "
                  f"V={tv['route_mean']:.3f} (d={tv['gap_mean']:+.3f}) | T={tt['route_mean']:.3f}")


if __name__ == "__main__":
    main()
