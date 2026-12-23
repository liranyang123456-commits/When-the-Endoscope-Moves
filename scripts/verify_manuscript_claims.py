"""Automated 1:1 verification of manuscript numbers, citations, formatting, and AI-trace checks.

Checks every key number in paper/main.tex directly against released JSON artifacts under results/.
Exit code 0 if all assertions pass.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
BIB = (ROOT / "paper/refs.bib").read_text(encoding="utf-8")
R = ROOT / "results"


def load(rel: str):
    return json.loads((R / rel).read_text(encoding="utf-8"))


def check(name: str, ok: bool, detail: str = ""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" -> {detail}" if detail else ""))
    return ok


def main() -> int:
    all_ok = True

    # 1. Citations & bibliography symmetry
    bkeys = set(re.findall(r"@\w+\{([^,]+),", BIB))
    ckeys = set(k.strip() for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", TEX) for k in m.split(","))
    all_ok &= check("No missing BibTeX keys", len(ckeys - bkeys) == 0, f"missing={sorted(ckeys - bkeys)}")
    all_ok &= check("No uncited BibTeX entries", len(bkeys - ckeys) == 0, f"uncited={sorted(bkeys - ckeys)}")
    all_ok &= check("All 57 verified BibTeX references retained",
                    len(bkeys) >= 57,
                    f"total_bib={len(bkeys)}")

    # 2. Abstract, Highlights, AI-trace & prose hygiene
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", TEX, re.S)
    abs_txt = abs_m.group(1) if abs_m else ""
    all_ok &= check("Abstract contains zero LaTeX math ($)", abs_txt.count("$") == 0, f"count={abs_txt.count('$')}")
    all_ok &= check("Abstract word count <= 250 (ESWA limit)", len(abs_txt.split()) <= 250, f"words={len(abs_txt.split())}")

    hl_path = ROOT / "paper/highlights.txt"
    if hl_path.exists():
        hl_items = [l.lstrip("- ").strip() for l in hl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        hl_m = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", TEX, re.S)
        hl_items = [re.sub(r"\\[%&]", "%", s.strip()) for s in re.findall(r"\\item\s+(.*)", hl_m.group(1))] if hl_m else []
    hl_lens = [len(re.sub(r"--", "-", s)) for s in hl_items]
    all_ok &= check("Highlights: 3-5 items, each <= 85 chars",
                    3 <= len(hl_items) <= 5 and all(n <= 85 for n in hl_lens),
                    f"n={len(hl_items)}, lens={hl_lens}")

    all_ok &= check("Elsevier elsarticle 5p twocolumn authoryear template",
                    "\\documentclass[5p,times,twocolumn,authoryear]{elsarticle}" in TEX)
    all_ok &= check("Target journal set to Expert Systems with Applications",
                    "\\journal{Expert Systems with Applications}" in TEX)
    all_ok &= check("Author-year bibliography style (elsarticle-harv)",
                    "\\bibliographystyle{elsarticle-harv}" in TEX)
    all_ok &= check("ESWA Generative AI declaration present",
                    "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process" in TEX)
    all_ok &= check("No vertical rules in tabular specs",
                    len(re.findall(r"\\begin\{tabular\}\{[^}]*\|[^}]*\}", TEX)) == 0)
    all_ok &= check("No redundant Appendix~\\ref{app:...} double prefix",
                    len(re.findall(r"Appendix~\\ref\{app:", TEX)) == 0)
    tex_norm = re.sub(r"\s+", " ", TEX)
    grants = ["62402163", "VRLAB2023C03", "2022BS076", "2022BS075", "2024TXTD18", "Young Backbone Cultivation Program"]
    missing_g = [g for g in grants if g not in tex_norm]
    all_ok &= check("All six funding items present", len(missing_g) == 0, f"missing={missing_g}")
    authors_req = ["Ranyang Li", "Nan Wei", "Zhipeng Lin", "Xiaodong Guo", "Wufeng Liu", "Chao Fan"]
    all_ok &= check("All six authors present with zero placeholders",
                    all(a in TEX for a in authors_req) and "Author One" not in TEX and "Author Two" not in TEX)
    eads = re.findall(r"\\ead\{([^}]+)\}", TEX)
    all_ok &= check("Only corresponding author Ranyang Li has email address",
                    eads == ["lry@haut.edu.cn"], f"eads={eads}")
    all_ok &= check("E2 CholecT50 band shares exact (75.5%, 56.7%, 24.6%)",
                    all(s in TEX for s in ("75.5\\%", "56.7\\%", "24.6\\%")))

    prose_em = [i + 1 for i, l in enumerate(TEX.splitlines()) if "---" in l and not l.lstrip().startswith("%")]
    all_ok &= check("Zero prose em-dashes (---)", len(prose_em) == 0, f"lines={prose_em}")

    banned = [
        "pre-specified", "earlier iteration", "weak baseline", "We measure it",
        "decision rule", "reading rule", "TODO", "FIXME", "delve", "tapestry",
        "testament", "it is worth noting", "it should be noted", "needless to say",
        "shed light", "pave the way",
    ]
    bad_hits = {w: len(re.findall(w, TEX, re.I)) for w in banned if re.findall(w, TEX, re.I)}
    all_ok &= check("Zero AI/diary trace phrases", len(bad_hits) == 0, f"hits={bad_hits}")
    all_ok &= check("GitHub URL present in manuscript",
                    "https://github.com/liranyang123456-commits/When-the-Endoscope-Moves" in TEX)

    # 3. Core numerical verification against JSONs
    sa = load("cholect50_stageA_raft/stageA_v2.json")
    sm = load("stereomis/gt1s_aligned/chaining_summary.json")
    p1 = load("p1v3/p1v2_analysis.json")
    p1j1 = load("p1v3/p1v2_analysis_j1.json")
    p1j2 = load("p1v3/p1v2_analysis_j2.json")
    r50_m1 = load("official_rn50/m1_confound_raft_15runs.json")
    cnx_m1 = load("official_convnext/m1_confound_raft.json")
    swn_m1 = load("official_swin/m1_confound_raft.json")
    mb = load("fusion_and_hazard/multibackbone_summary.json")
    sm_tr = load("stereomis/trajectory/summary.json")
    sim_tr = load("simtraj/summary_v1_synthetic.json")  # this manuscript reports the v1 synthetic-texture run
    atf = load("fusion_and_hazard/action_triplet_full.json")
    trs = load("fusion_and_hazard/temporal_relational_sota.json")
    rab = load("fusion_and_hazard/reviewer_ablation.json")

    checks = [
        ("E1 median motion 25.7 px", f"{sa['motion']['flow_med_all']['p50']:.1f}" == "25.7" and "25.7" in TEX),
        ("E1 c4>=0.5 share 38.1%", f"{sa['coherence']['share4_ge_0.5']*100:.1f}" == "38.1" and "38.1" in TEX),
        ("E2 20-Hz fast skill 0.766", f"{sm['camera_fast_ge30px']['sparse_20hz_chained']['skill']:.3f}" == "0.766" and "0.766" in TEX),
        ("E2 1-s direct sparse skill 0.052", f"{sm['camera_fast_ge30px']['sparse_1s_direct']['skill']:.3f}" == "0.052" and "0.052" in TEX),
        ("E3 rigid learned ego 0.487", f"{p1['overall']['est']['learned ego']['skill']:.3f}" == "0.487" and "0.487" in TEX),
        ("E3 2px jitter blind RANSAC 0.31", f"{p1j2['overall']['est']['blind RANSAC']['skill']:.2f}" == "0.31" and "0.31" in TEX),
        ("E5 R50 Q1->Q5 pooled AP 0.893->0.793",
         f"{r50_m1['by_quintile'][0]['inst']['ap']:.3f}" == "0.893"
         and f"{r50_m1['by_quintile'][4]['inst']['ap']:.3f}" == "0.793"
         and "0.893" in TEX and "0.793" in TEX),
        ("E5 R50 within-video 47/50", r50_m1["within_video"]["inst"]["videos_worse"] == 47 and "47 of 50" in TEX),
        ("E5/E9 Swin-T Q1->Q5 pooled AP 0.935->0.840",
         f"{swn_m1['by_quintile'][0]['inst']['ap']:.3f}" == "0.935"
         and f"{swn_m1['by_quintile'][4]['inst']['ap']:.3f}" == "0.840"
         and "0.935" in TEX and "0.840" in TEX),
        ("E5/E9 Swin-T within-video 45/49", swn_m1["within_video"]["inst"]["videos_worse"] == 45 and "45 of 49" in TEX),
        ("E8 Prop.3 R50 Q1/Q5 a* 0.511/0.599",
         f"{mb['prop3_empirical']['resnet50_15runs'][0]['a_star_opt_gain']:.3f}" == "0.511"
         and f"{mb['prop3_empirical']['resnet50_15runs'][4]['a_star_opt_gain']:.3f}" == "0.599"
         and "0.511" in TEX and "0.599" in TEX),
        ("E8 Prop.3 CNX Q1/Q5 a* 0.523/0.615",
         f"{mb['prop3_empirical']['convnext_tiny_5runs'][0]['a_star_opt_gain']:.3f}" == "0.523"
         and f"{mb['prop3_empirical']['convnext_tiny_5runs'][4]['a_star_opt_gain']:.3f}" == "0.615"
         and "0.523" in TEX and "0.615" in TEX),
        ("E8 Prop.3 Swin Q1/Q5 a* 0.515/0.611",
         f"{mb['prop3_empirical']['swin_t_5runs'][0]['a_star_opt_gain']:.3f}" == "0.515"
         and f"{mb['prop3_empirical']['swin_t_5runs'][4]['a_star_opt_gain']:.3f}" == "0.611"
         and "0.515" in TEX and "0.611" in TEX),
        ("E9 Swin-T single 91.81%", f"{mb['fusion_summary']['swin_single']['i']['mean']*100:.2f}" == "91.81" and "91.81" in TEX),
        ("E9 Swin-T online EMA 94.34%", f"{mb['fusion_summary']['swin_ema']['i']['mean']*100:.2f}" == "94.34" and "94.34" in TEX),
        ("E9 ConvNeXt-T single 92.36%", f"{mb['fusion_summary']['convnext_single']['i']['mean']*100:.2f}" == "92.36" and "92.36" in TEX),
        ("E9 ConvNeXt-T online EMA 94.73%", f"{mb['fusion_summary']['convnext_ema']['i']['mean']*100:.2f}" == "94.73" and "94.73" in TEX),
        ("E9 ConvNeXt-T offline bi-EMA verb 71.24%", f"{mb['fusion_summary']['convnext_bi_ema']['v']['mean']*100:.2f}" == "71.24" and "71.24" in TEX),
        ("E9 2-Backbone online 94.92%", f"{mb['fusion_summary']['fused2_online_ema']['i']['mean']*100:.2f}" == "94.92" and "94.92" in TEX),
        ("E9 3-Backbone online 95.21%", f"{mb['fusion_summary']['fused3_online_ema']['i']['mean']*100:.2f}" == "95.21" and "95.21" in TEX),
        ("E9 3-Backbone online verb 70.65%", f"{mb['fusion_summary']['fused3_online_ema']['v']['mean']*100:.2f}" == "70.65" and "70.65" in TEX),
        ("E9 3-Backbone offline bi-EMA 95.93%", f"{mb['fusion_summary']['fused3_offline_bi_ema']['i']['mean']*100:.2f}" == "95.93" and "95.93" in TEX),
        ("E9 3-Backbone offline bi-EMA verb 71.87%", f"{mb['fusion_summary']['fused3_offline_bi_ema']['v']['mean']*100:.2f}" == "71.87" and "71.87" in TEX),
        ("E9 3-Backbone offline logit target 53.78%", f"{mb['fusion_summary']['fused3_logit_offline_bi_ema']['t']['mean']*100:.2f}" == "53.78" and "53.78" in TEX),
        ("E9 3-Backbone offline hCal T50 triplet 39.61%", f"{atf['cholect50_6metrics']['fused3_offline_hcal']['ivt']['mean']*100:.2f}" == "39.61" and "39.61" in TEX),
        ("E9 3-Backbone offline RTAD T50 instr 96.00%", f"{trs['cholect50_6metrics']['blend_offline']['i']['mean']*100:.2f}" == "96.00" and "96.00" in TEX),
        ("E9 3-Backbone offline RTAD T50 verb 72.07%", f"{trs['cholect50_6metrics']['blend_offline']['v']['mean']*100:.2f}" == "72.07" and "72.07" in TEX),
        ("E9 CholecT45 offline hCal triplet 40.97%", f"{atf['cholect45_6metrics']['fused3_offline_hcal']['ivt']['mean']*100:.2f}" == "40.97" and "40.97" in TEX),
        ("E9 CholecT45 offline RTAD instr 96.55%", f"{trs['cholect45_6metrics']['blend_offline']['i']['mean']*100:.2f}" == "96.55" and "96.55" in TEX),
        ("E9 CholecT45 offline hCal IT 48.77%", f"{atf['cholect45_6metrics']['fused3_offline_hcal']['it']['mean']*100:.2f}" == "48.77" and "48.77" in TEX),
        ("E2 StereoMIS 5-s cam ATE 41.64 px (skill 0.601)",
         f"{sm_tr['camera_ate_all']['sparse_20hz']['err_px']:.2f}" == "41.64"
         and f"{sm_tr['camera_ate_all']['sparse_20hz']['skill']:.3f}" == "0.601"
         and "41.64" in TEX and "0.601" in TEX),
        ("E2 StereoMIS 5-s inst ATE 51.14 px (skill 0.313)",
         f"{sm_tr['instrument_traj_all']['sparse_20hz']['err_px']:.2f}" == "51.14"
         and f"{sm_tr['instrument_traj_all']['sparse_20hz']['skill']:.3f}" == "0.313"
         and "51.14" in TEX and "0.313" in TEX),
        ("E4 SimTraj-Bench L3 cam/inst ATE 2.71/1.82 px",
         f"{sim_tr['trajectory_by_level']['L3']['cam_ate_chained_px']:.2f}" == "2.71"
         and f"{sim_tr['trajectory_by_level']['L3']['inst_ate_chained_px']:.2f}" == "1.82"
         and "2.71" in TEX and "1.82" in TEX),
        ("E4 SimTraj-Bench 6-class chained 86.7%",
         f"{sim_tr['motion_recognition_acc']['follows']['chained']['follows']*100:.1f}" == "86.7" and "86.7" in TEX),
        ("Includes Simulator showcase figure (fig_simulator_showcase.pdf)",
         "figs/fig_simulator_showcase.pdf" in TEX and (ROOT / "paper/figs/fig_simulator_showcase.pdf").exists()),
        ("Includes 6-action visual gallery figure (fig_action_gallery.pdf)",
         "figs/fig_action_gallery.pdf" in TEX and (ROOT / "paper/figs/fig_action_gallery.pdf").exists()),
        ("Includes 4-panel reviewer ablation figure (fig_ablation.pdf)",
         "figs/fig_ablation.pdf" in TEX and (ROOT / "paper/figs/fig_ablation.pdf").exists()),
        ("E9 Equal-budget M=3 het vs hom online p=0.0083",
         f"{rab['equal_budget_M3_tests']['online_i']['p']:.4f}" == "0.0083" and "0.0083" in TEX),
        ("E9 Prop.3 S2+ Q5 transition 81.86%",
         f"{rab['temporal_filters_q5_trans']['prop3_hazard_boost_S2plus_fix']['mean']*100:.2f}" == "81.86" and "81.86" in TEX),
        ("E9 Multi-scale bi-EMA T50/T45 instr 96.05%/96.59%",
         f"{rab['multiscale_bi_ema_hcal']['cholect50']['i']['mean']*100:.2f}" == "96.05"
         and f"{rab['multiscale_bi_ema_hcal']['cholect45']['i']['mean']*100:.2f}" == "96.59"
         and "96.05" in TEX and "96.59" in TEX),
        ("E9 CNX+Swin T50/T45 triplet 40.38%/41.73%",
         f"{rab['subsets_cholect50']['pair_cnx_swin__offline']['ivt']['mean']*100:.2f}" == "40.38"
         and f"{rab['subsets_cholect45']['pair_cnx_swin__offline']['ivt']['mean']*100:.2f}" == "41.73"
         and "40.38" in TEX and "41.73" in TEX),
        ("E9 Q5 verb ECE 0.0051",
         f"{rab['calibration_brier_ece']['verb']['f3_off']['Q5']['ece']:.4f}" == "0.0051" and "0.0051" in TEX),
    ]
    for label, ok in checks:
        all_ok &= check(label, ok)

    # 4. Rendered PDF layout & float-placement check (if pymupdf installed)
    try:
        import pymupdf
        pdf_candidates = [ROOT / "paper/main_ESWA.pdf", ROOT / "paper/main.pdf"]
        pdf_path = next((p for p in pdf_candidates if p.exists()), None)
        if pdf_path is not None:
            doc = pymupdf.open(str(pdf_path))
            pages = [p.get_text("text") for p in doc]
            full_pdf = "\n".join(pages)
            ref_page = next((i for i, t in enumerate(pages, 1) if re.search(r"^References$", t, re.M)), len(pages))
            fig_pages = {m.group(1): i for i, t in enumerate(pages, 1)
                         for m in re.finditer(r"^Figure\s+((?:[A-Z]\.)?\d+):", t, re.M)}
            all_ok &= check(f"PDF ({pdf_path.name}) <= 40 pages", len(doc) <= 40, f"pages={len(doc)}")
            all_ok &= check("PDF zero 'Appendix Appendix' double prefix", "Appendix Appendix" not in full_pdf)
            all_ok &= check("PDF zero unresolved '??' references", "??" not in full_pdf)
            all_ok &= check("PDF all 16 figures placed before References",
                            len(fig_pages) == 16 and all(p < ref_page for p in fig_pages.values()),
                            f"fig_pages={dict(sorted(fig_pages.items()))}, ref_page={ref_page}")
            pdf_norm = re.sub(r"\s+", " ", full_pdf)
            grant_ids = ["62402163", "VRLAB2023C03", "2022BS076", "2022BS075", "2024TXTD18"]
            all_ok &= check("PDF all funding grant IDs & programs intact without hyphen break",
                            all(g in full_pdf for g in grant_ids) and "Young Backbone Cultivation Program" in pdf_norm)
    except ImportError:
        pass

    print("\nOVERALL:", "ALL CHECKS PASSED" if all_ok else "FAILURES DETECTED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
