"""Automated check of the TCSVT manuscript (paper/tcsvt) against the released JSON results.

Every numeric check formats a value from results/ into the snippet the manuscript should contain and searches the
whitespace-normalised LaTeX for it, so a changed result or a changed sentence both fail. Table rows are compared cell
by cell. Also checks citations, cross-references, page count and hygiene. Exit code 0 if everything passes.

    python -I scripts/verify_tcsvt_claims.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper" / "tcsvt"
R = ROOT / "results"
SECS = ["main_tcsvt", "sec1_intro", "sec2_method", "sec3_exp_setup", "sec4_exp_p12", "sec5_exp_p3"]
norm = lambda s: re.sub(r"\s+", " ", s)
MAIN = norm("\n".join((P / f"{s}.tex").read_text(encoding="utf-8") for s in SECS))
SUPP = norm((P / "supplementary_tcsvt.tex").read_text(encoding="utf-8"))
results: list[bool] = []


def load(rel: str):
    return json.loads((R / rel).read_text(encoding="utf-8"))


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(bool(ok))
    if not ok or detail:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -> {detail}" if detail else ""))
    return bool(ok)


def says(name: str, snippet: str, where: str = MAIN) -> bool:
    ok = norm(snippet) in where
    return check(name, ok, "" if ok else f"expected text: {snippet!r}")


def signed(v: float, n: int) -> str:
    return f"{v:+.{n}f}"


def row(label: str, after: str, where: str = MAIN) -> list[str]:
    """Cells of the first table row starting with `label` after the marker `after` (formatting removed)."""
    i = where.index(after)
    j = where.index(label, i)
    cells = where[j:where.index("\\\\", j)].split("&")
    out = []
    for c in cells:
        c = re.sub(r"\\sd\{([\d.]+)\}", r"±\1", c)
        c = re.sub(r"\\(textbf|texttt|emph)\{([^{}]*)\}", r"\2", c)
        out.append(c.replace("$", "").replace("{", "").replace("}", "").strip())
    return out


def table_cells(name: str, got: list[str], want: list[str]) -> bool:
    return check(name, got == want, "" if got == want else f"tex={got} json={want}")


def ap(d: dict, keys=("i", "v", "t", "iv", "it", "ivt"), sd=True, n=1) -> list[str]:
    return [f"{d[k]['mean']*100:.{n}f}" + (f"±{d[k]['sd']*100:.1f}" if sd else "") for k in keys]


S4 = None


def s4_ap(st: str, mode: str, ds: str) -> dict:
    """5-fold mean and sample SD of one Base-encoder stream set (results/s4/s4_eval.json, scripts/s4_eval.py)."""
    import numpy as np
    global S4
    S4 = S4 or load("s4/s4_eval.json")
    tag = "t50" if ds in ("cholect50", "t50") else "t45"
    out = {}
    for c in ("i", "v", "t", "iv", "it", "ivt"):
        x = np.array([S4[k][st][mode][tag][c] for k in sorted(S4, key=int)])
        out[c] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "folds": x}
    return out


def main() -> int:
    # ---------------------------------------------------------------- citations, references, hygiene
    for t, bib in ((MAIN, "refs_tcsvt.bib"), (SUPP, "refs_supp.bib")):
        bkeys = set(re.findall(r"@\w+\{([^,\s]+),", (P / bib).read_text(encoding="utf-8"))) - {"IEEEexample:BSTcontrol"}
        ckeys = {k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", t) for k in g.split(",")}
        check(f"Citations all defined ({bib})", not ckeys - bkeys, f"missing={sorted(ckeys - bkeys)}")
        check(f"No uncited bibliography entry ({bib})", not bkeys - ckeys, f"uncited={sorted(bkeys - ckeys)}")
    for name, t in (("main", MAIN), ("supplement", SUPP)):
        labels = re.findall(r"\\label\{([^}]+)\}", t)
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", t))
        check(f"Labels unique ({name})", len(labels) == len(set(labels)))
        check(f"References resolve ({name})", not refs - set(labels), f"missing={sorted(refs - set(labels))}")
        bad = [w for w in ("TODO", "FIXME", "XXX", "delve", "tapestry", "it is worth noting") if w.lower() in t.lower()]
        check(f"No placeholder or filler phrase ({name})", not bad, f"hits={bad}")
        figs = re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", t)
        missing = [f for f in figs if not (ROOT / "paper" / "figs" / f).exists()]
        check(f"Figure files exist ({name})", not missing, f"n={len(figs)} missing={missing}")
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", MAIN, re.S).group(1)
    check("Abstract 150-250 words", 150 <= len(abstract.split()) <= 250, f"words={len(abstract.split())}")
    for w in ("all six online metrics", "state-of-the-art on all", "20-Hz SimTraj", "synthetic textured"):
        check(f"Retracted wording absent: {w!r}", w not in MAIN and w not in SUPP)

    # ---------------------------------------------------------------- E1 census
    sa = load("cholect50_stageA_raft/stageA_v2.json")
    m, c = sa["motion"], sa["coherence"]
    says("E1 pairs", f"{m['flow_med_all']['n']:,}".replace(",", "{,}"))
    says("E1 median and CI", f"{m['flow_med_all']['p50']:.1f} [24.5--27.0]~px")
    says("E1 percentiles", f"{m['flow_med_all']['p75']:.1f} / {m['flow_med_all']['p90']:.1f} / {m['flow_med_all']['p99']:.0f}~px")
    says("E1 share >20 px", f"{m['flow_med_gt']['gt_20']*100:.1f}\\% [56.9--61.2]")
    says("E1 tool present/absent", f"{m['flow_med_with_instrument']['p50']:.1f} / {m['flow_med_without_instrument']['p50']:.1f}~px")
    says("E1 c4", f"{c['share_within_4px']['p50']:.2f} [{c['share_within_4px']['p25']:.2f}--{c['share_within_4px']['p75']:.2f}] "
         f"({c['share_within_2px']['p50']:.2f} / {c['share_within_6px']['p50']:.2f})")
    says("E1 coherent majority", f"{c['share4_ge_0.5']*100:.1f}\\% [36.1--40.2]")
    says("E1 sparse pass/reject", f"{sa['coverage']['sparse_ok']*100:.1f}\\% / {(1-sa['coverage']['sparse_ok'])*100:.1f}\\%")
    says("E2 share below 50 px", f"{(1-m['flow_med_gt']['gt_50'])*100:.1f}\\% of CholecT50")

    # ---------------------------------------------------------------- E2 StereoMIS
    sm = load("stereomis/gt1s_aligned/chaining_summary.json")
    f, g = f_fast, _ = sm["camera_fast_ge30px"], sm["camera_moving_ge2px"]
    sk = lambda d, k, n=3: f"{d[k]['skill']:.{n}f}"
    says("E2 step acceptance", f"from {g['sparse_1s_pass']*100:.1f}\\% to {g['chain_20hz_step_pass']*100:.1f}\\%")
    says("E2 fast skill", f"rises from {sk(f,'sparse_1s_direct')} to {sk(f,'sparse_20hz_chained')}, slightly above RAFT on a GPU ({sk(f,'raft_1s_direct')})")
    b = sm["by_true_camera_px"]
    says("E2 slow chaining", f"${b['2-10']['sparse_20hz_chained']['skill']:.2f}$ (2--10~px) and "
         f"{b['10-30']['sparse_20hz_chained']['skill']:.2f} (10--30~px)", SUPP)
    co = load("stereomis/clock_offset.json")
    says("E2 clock offset", f"in {co['n_offset_minus3']}/{co['moving_sequences']} moving sequences; on the same {co['n_pairs']:,}".replace(",", "{,}")
         + f" moving pairs, correcting it lowers the median kinematic residual from {co['median_ratio_delta0']:.2f} to {co['median_ratio_aligned']:.2f}", SUPP)
    tr = load("stereomis/trajectory/summary.json")
    for label, key, dense in (("Camera ATE, all", "camera_ate_all", 1), ("Camera FDE, all", "camera_fde_all", 1),
                              ("Camera ATE, moving", ("camera_ate_by_speed", "moving_ge30px"), 1),
                              ("Camera ATE, fast", ("camera_ate_by_speed", "fast_ge80px"), 1),
                              ("Instrument centroid, all", "instrument_traj_all", 1),
                              ("Instrument centroid, moving", ("instrument_traj_by_speed", "moving_ge30px"), 1),
                              ("Instrument distal tip, all", "instrument_traj_tip_all", 0)):
        d = tr[key] if isinstance(key, str) else tr[key[0]][key[1]]
        cell = lambda k: f"{d[k]['err_px']:.2f} ({signed(d[k]['skill'], 3)})" if k in d else "--"
        want = [f"{d['baseline_err_px']:.2f}", cell("sparse_1s") if dense else "--", cell("sparse_20hz"),
                cell("fb_20hz") if dense else "--"]
        table_cells(f"Table V {label}", row(label, "\\label{tab:traj}")[1:5], want)
    a = tr["camera_ate_all"]["sparse_20hz"]["skill"]
    says("Abstract camera ATE", f"camera and tool trajectory errors by {a*100:.1f}\\% and "
         f"{tr['instrument_traj_all']['sparse_20hz']['skill']*100:.1f}--"
         f"{tr['instrument_traj_by_speed']['moving_ge30px']['sparse_20hz']['skill']*100:.1f}\\%")
    s20 = lambda d: d["sparse_20hz"]
    cam, tool, spd = tr["camera_ate_all"], tr["instrument_traj_all"], tr["camera_ate_by_speed"]
    pc = lambda d: f"{s20(d)['skill']*100:.1f}\\%"
    lo, hi = pc(tool), pc(tr["instrument_traj_by_speed"]["moving_ge30px"])
    says("E2 path errors", f"lowers the camera path error by {pc(cam)} ({pc(spd['moving_ge30px'])} in moving windows), the tool centroid error by "
         f"{lo} ({hi} in moving windows), and the tool tip error by {pc(tr['instrument_traj_tip_all'])}")
    cc, ct = spd["calm_lt30px"], tr["instrument_traj_by_speed"]["calm_lt30px"]
    says("E2 calm windows", f"from {cc['baseline_err_px']:.2f} to {s20(cc)['err_px']:.2f}~px for the camera and from "
         f"{ct['baseline_err_px']:.2f} to {s20(ct)['err_px']:.2f}~px for the tool")
    for name in ("Intro", "Conclusion"):
        says(f"{name} path errors", f"trajectory errors by {pc(cam)} and {lo[:-2]}--{hi}" if name == "Intro" else f"path error by {pc(cam)}")
    says("Table I windows", f"{tr['n_windows']} 5-s windows ({tr['n_inst_windows']} with tools)")
    for f, txt in (("README.md", "**{}–{}**"), ("docs/cover_letter_tcsvt.md", "−{} (−{} in moving windows)"),
                   ("submission/content.py", "-{} to -{} tool ATE")):
        want = txt.format(lo.replace("\\", ""), hi.replace("\\", ""))
        check(f"Tool ATE in {f}", want in (ROOT / f).read_text(encoding="utf-8"), want)
    # Supplement: clock-sync test of the released kinematics, and the size of the RANSAC sampling noise
    syn = load("stereomis/sync_check.json")
    jb = [b for b in syn["blocks"] if b["judged"]]
    p26 = [b for b in jb if b["seq"] == "P2_6"]
    kept = [b for b in jb if b["seq"] != "P2_6" and not b["fails"]]
    says("Supp. sync P2_6", f"\\texttt{{P2\\_6}} fails in {sum(b['fails'] for b in p26)} of {len(p26)} blocks", SUPP)
    failed = [b for b in jb if b["seq"] != "P2_6" and b["fails"]]
    check("Supp. sync only the start of P2_7 fails", {b["seq"] for b in failed} == {"P2_7"} and syn["unsynced"]["P2_7"] == [[0, 3333]])
    red = [100 * b["median_error_reduction"] for b in kept]
    says("Supp. sync blocks kept", f"The {len(kept)} remaining blocks pass, with median error reductions of {min(red):.0f}--{max(red):.0f}\\%", SUPP)
    rd = lambda p: list(csv.DictReader(open(R / p, newline="", encoding="utf-8")))
    win, pairs = rd("stereomis/trajectory/windows_5s.csv"), rd("stereomis/gt1s_aligned/chaining_1s.csv")
    out = lambda r, k: r["seq"] == "P2_7" and int(float(r[k])) < 3333
    check("No StereoMIS window or chain in the unsynchronized part", not any(out(r, "start_frame") for r in win)
          and not any(out(r, "a") for r in pairs) and len(win) == tr["n_windows"])
    says("Main 1-s chains", f"{len(pairs)} 20-Hz 1-s chains")
    sd = tr["single_draw_sd_px"]
    says("Supp. single-draw SD", f"mean 5-s camera ATE by {sd['cam_ate_sp20']:.2f}\\,px and the mean tool centroid ATE by {sd['inst_ate_sp20_cen']:.2f}\\,px (SD)", SUPP)
    cv = load("stereomis/opencv_agreement.json")
    t5 = cv["trajectory_5s"]
    def rng_span(key, field="err_px", nd=2):
        vs = [t5[key][v][field] for v in cv["versions"]]
        return f"{max(vs) - min(vs):.{nd}f}", f"{min(vs):.{nd}f}--{max(vs):.{nd}f}"
    sp_a, rg_a = rng_span("camera_ate_all")
    sp_s, rg_s = rng_span("camera_ate_all", "skill", 3)
    sp_f, rg_f = rng_span("camera_fde_all")
    sp_i, rg_i = rng_span("instrument_traj_all")
    sp_t, rg_t = rng_span("instrument_traj_tip_all")
    says("Supp. OpenCV 5-s agreement",
         f"within {sp_a}\\,px for camera ATE ({rg_a}\\,px; skill {rg_s}), "
         f"{sp_f}\\,px for camera FDE ({rg_f}\\,px), {sp_i}\\,px for tool centroid ATE "
         f"({rg_i}\\,px), and {sp_t}\\,px for distal-tip ATE ({rg_t}\\,px)", SUPP)
    c1 = cv["chaining_1s"]
    fsk = [c1["camera_fast_ge30px"][v]["sparse_20hz_chained_skill"] for v in cv["versions"]]
    msk = [c1["camera_moving_ge2px"][v]["sparse_20hz_chained_skill"] for v in cv["versions"]]
    says("Supp. OpenCV 1-s sparse",
         f"(fast $\\ge$30\\,px: {min(fsk):.3f}--{max(fsk):.3f}; moving $\\ge$2\\,px: {min(msk):.3f}--{max(msk):.3f})", SUPP)
    ou = c1["note_ungated_dense_outlier"]
    wo = ou["skills_without_outlier"]
    check("Supp. OpenCV dense matches without P2_0@2522",
          len({round(wo[v]["fast_ge30px"]["farneback_20hz_chained_skill"], 4) for v in cv["versions"]}) == 1
          and len({round(wo[v]["moving_ge2px"]["farneback_20hz_chained_skill"], 4) for v in cv["versions"]}) == 1)
    says("Supp. OpenCV dense outlier",
         f"(\\texttt{{P2\\_0@2522}}: {ou['e_chain_fb_20hz_px']['5.1.0']:.1f}\\,px in 5.1.0 vs.\\ "
         f"1{{,}}187.6\\,px in 4.10/4.12)", SUPP)
    check("Supp. OpenCV cross-version span < 0.5 px",
          max(float(sp_a), float(sp_f), float(sp_i), float(sp_t)) < 0.5)
    src = (ROOT / "scripts/stereomis_trajectory.py").read_text(encoding="utf-8")
    check("StereoMIS masks read as 0 = instrument", "(m == 0)" in src and "m < 128" not in src)

    # ---------------------------------------------------------------- E3 still-set sweep (Simulator v3, exact mask)
    e3 = {t: load(f"p1v5/p1v2_analysis{t}.json") for t in ("", "_j1", "_j2", "_p05", "_p20")}
    est = {t: d["overall"]["est"] for t, d in e3.items()}
    ba = e3[""]["by_alpha"]
    B, O, OI, L = "blind RANSAC", "oracle R -> blind", "oracle R -> identity", "learned ego"
    dif = lambda t: est[t]["oracle R -> blind  MINUS  blind RANSAC"]["skill_diff"]
    sk = lambda a, k: ba[a]["est"][k]["skill"]
    okr = lambda a, k: 100 * ba[a]["est"][k]["ok_rate"]
    says("E3 pairs", f"{e3['']['n']:,}".replace(",", "{,}") + " pairs with unseen backgrounds")
    says("E3 blind skill range", f"falls from {sk('1', B):.2f} to {sk('0', B):.2f}")
    says("E3 oracle gain", f"({est[''][O]['skill']:.3f} vs.~{est[''][B]['skill']:.3f} overall, 95\\% CI of the gain {dif('')[1]:.3f}--{dif('')[2]:.3f})")
    says("E3 oracle pass rates", ", ".join(f"{okr(a, OI):.0f}\\%" for a in ("0.4", "0.2", "0.1")) + f", and {okr('0', OI):.0f}\\% of pairs")
    says("E3 rejected at alpha 0 vs CholecT50", f"rejects only {100 - okr('0', B):.0f}\\% of fits, against {(1 - sa['coverage']['sparse_ok']) * 100:.1f}\\% on CholecT50")
    says("E3 jitter skill", f"lowers blind skill to {est['_j1'][B]['skill']:.3f} and {est['_j2'][B]['skill']:.3f}")
    check("E3 jitter cancels the oracle gain, parallax does not", max(dif("_j1")[0], dif("_j2")[0]) < 0.015 and min(dif("_p05")[0], dif("_p20")[0]) > 0.03)
    says("E3 StillNet overall", f"({est[''][L]['skill']:.3f} overall)")
    check("E3 StillNet below blind RANSAC at every alpha", all(sk(a, L) < sk(a, B) for a in ba))
    sm = load("p1v5/p1v2_stillmap_raft.json")["by_alpha"]["0.3"]
    iou = lambda pre: max(v["iou"] for k, v in sm.items() if isinstance(v, dict) and k.startswith(pre))
    says("E3 stillness IoU", f"{iou('blind RANSAC'):.3f} blind, {iou('learned mask'):.3f} learned, {iou('trivial'):.3f} trivial", SUPP)
    sub = load("p1v5/p1v2_by_subject.json")
    pair = lambda k: "/".join(f"{sub[s]['skill'][k][1]:.3f}" for s in ("P1", "P3"))
    says("S-I split by subject", f"RANSAC {pair(B)}, still-set fit with blind fallback {pair(O)}, StillNet {pair(L)}", SUPP)

    # ---------------------------------------------------------------- E4 camera-policy shift, Route R1
    pol = load("p2v5_raft/p2v2_results.json")
    acc = lambda v, t: pol["acc"][f"follows|{v}"][f"{t}/test"]["mean"]
    says("M2 shortcut", f"scores {acc('raw', 'follows'):.3f} under the training policy and {acc('raw', 'anti'):.3f} under the opposite one")
    tw = [acc("comp_oracle", t) for t in ("independent", "follows", "anti")]
    says("M2 true warp", f"it scores {min(tw):.3f}--{max(tw):.3f} under all policies")
    g = acc("comp_oracle", "anti") - acc("raw", "anti")
    share = {v: 100 * (acc(v, "anti") - acc("raw", "anti")) / g for v in ("comp_ransac", "comp_pred")}
    sg = lambda x: f"{x:.0f}" if x >= 0 else f"$-${-x:.0f}"
    says("M2 recovery", f"Blind RANSAC recovers {share['comp_ransac']:.0f}\\% of this gain and StillNet none of it ({sg(share['comp_pred'])}\\%)")
    says("Table VI R1", f"RANSAC/StillNet keep {share['comp_ransac']:.0f}/{sg(share['comp_pred'])}\\% of true-warp gain")
    itr, ite = pol["pools"]["independent/train"], pol["pools"]["independent/test"]
    says("S-I StillNet generalization", f"rises from {itr['ego_err_pred_px']:.1f}\\,px on training backgrounds to {ite['ego_err_pred_px']:.1f}\\,px on held-out", SUPP)
    says("S-I RANSAC generalization", f"({itr['ego_err_ransac_px']:.1f} and {ite['ego_err_ransac_px']:.1f}\\,px; mean displacement {itr['true_disp']:.1f} and {ite['true_disp']:.1f}\\,px)", SUPP)
    i = SUPP.index("\\label{tab:policy}")
    body = SUPP[i:SUPP.index("\\bottomrule", i)]
    for tr in ("follows", "independent"):
        for v, ek in (("raw", None), ("comp_pred", "ego_err_pred_px"), ("comp_ransac", "ego_err_ransac_px"), ("comp_oracle", None)):
            a = pol["acc"][f"{tr}|{v}"]
            cell = [f"{a[f'{t}/test']['mean']:.3f}" for t in ("independent", "follows", "anti")]
            flat = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", body)
            pat = r"[^&]*& ".join(re.escape(x) for x in cell)
            hit = re.search((re.escape(f"({pol['pools'][f'{tr}/test'][ek]:.1f}\\,px) & ") if ek else "") + pat, flat)
            check(f"Table S2 {tr} {v}", hit is not None, "" if hit else f"json={cell}")
    i = SUPP.index("\\label{tab:ident}")
    rows_ = [[c.strip() for c in ln.split("&")][2:] for ln in SUPP[i:SUPP.index("\\bottomrule", i)].split("\\\\") if re.search(r"& (Blind|Oracle|\\quad pass|StillNet)", ln)]
    fmt = lambda x: f"{x:.2f}".removeprefix("0")
    want = [[fmt(e3[t]["by_alpha"][a]["est"][k][f]) for a in ("1", "0.8", "0.6", "0.4", "0.3", "0.2", "0.1", "0")]
            for t in ("", "_j1", "_j2") for k, f in ((B, "skill"), (O, "skill"), (OI, "ok_rate"), (L, "skill"))]
    check("Table S10 cells", rows_ == want, "" if rows_ == want else f"tex={rows_} json={want}")

    # ---------------------------------------------------------------- R2 / R4 linear probes (Table S-probes, Table VI)
    pr = load("probes_v5/probes_raft.json")["table"]
    pm = lambda k, t="inst": pr[k][t]["mean"]
    i = SUPP.index("\\label{tab:probes}")
    body = SUPP[i:SUPP.index("\\bottomrule", i)]
    for k in ("clip", "flow84", "clip+flow84", "clip+raw16", "clip+comp_dense16", "clip+flow84comp", "clip+gated16",
              "clip+flow84rel", "clip+unet128", "clip+rand128", "unet128", "rand128"):
        cell = " & ".join(f"{pm(k, t):.4f}" for t in ("inst", "verb", "trip"))
        check(f"Table S-probes {k}", cell in body, cell)
    says("Table VI R2", f"{pm('clip+unet128'):.4f} vs.~{pm('clip+rand128'):.4f} random ctrl")
    fw = sum(a > b for a, b in zip(pr["clip+unet128"]["inst"]["folds"], pr["clip+rand128"]["inst"]["folds"]))
    says("Table VI R2 folds", f"random ctrl ({fw}/5 folds)")
    r4 = max(abs(pm(a, t) - pm(b, t)) for a, b in (("clip+comp_dense16", "clip+raw16"), ("clip+gated16", "clip+raw16"),
             ("clip+flow84comp", "clip+flow84"), ("clip+flow84rel", "clip+flow84"), ("clip+comp_dense16", "clip"),
             ("clip+gated16", "clip"), ("clip+flow84comp", "clip"), ("clip+flow84rel", "clip")) for t in ("inst", "verb", "trip"))
    check("Table VI R4 |delta| <= 0.005", r4 <= 0.005, f"{r4:.4f}")

    # ---------------------------------------------------------------- R3 U-Net init (3 seeds x 5 folds per arm)
    ua = load("audit_v5/summary.json")["unet"]
    ri = ua["tasks"]["sel/inst"]
    check("R3 has 3 seeds per arm and fold", all(len(x) == 3 for x in ua["selected_epochs"].values()))
    pv = lambda p: f"{p:.2f}".lstrip("0") if p >= 0.01 else "{<}.01"
    sg = lambda x: f"{x:+.3f}".replace("+", "$+$").replace("-", "$-$")
    says("Table VI R3", f"{ri['route_mean']:.3f} vs.~{ri['ctrl_mean']:.3f} ({sg(ri['gap_mean'])}, $p={pv(ri['gap_p'])}$, {ri['folds_route_better']}/5)")
    check("R3 fails the acceptance criterion", not (ri["gap_p"] < 0.05 and ri["folds_route_better"] >= 4 and ri["gap_mean"] > 0))

    # ---------------------------------------------------------------- E4 SimTraj-Bench
    st = load("simtraj/summary.json")
    for lv in ("L1", "L2", "L3"):
        d = st["trajectory_by_level"][lv]
        got = row(f"${lv}$ cam / inst / tip", "\\multirow{3}{*}{SimTraj-Bench")
        check(f"Table V {lv} clip count", f"n={d['n_clips']})" in got[0], "" if f"n={d['n_clips']})" in got[0] else got[0])
        check(f"Table V {lv} ATE", got[1] == f"{d['cam_ate_id_px']:.2f} / {d['inst_ate_raw_px']:.2f} / {d['tip_ate_raw_px']:.2f}"
              and got[2].startswith(f"{d['cam_ate_1s_px']:.2f} / {d['inst_ate_1s_px']:.2f} / --")
              and got[3].startswith(f"{d['cam_ate_chained_px']:.2f} / {d['inst_ate_chained_px']:.2f} / {d['tip_ate_chained_px']:.2f}"),
              str(got[1:4]))
    vals = {k: [v["mean"] for lv in st["motion_recognition"].values() for p in lv["accuracy"].values() for v in p[k].values()]
            for k in ("raw", "chained", "oracle") if all(k in p for lv in st["motion_recognition"].values() for p in lv["accuracy"].values())}
    rng = lambda k: f"{min(vals[k])*100:.1f}--{max(vals[k])*100:.1f}\\%"
    n6 = MAIN.count(f"{rng('raw')} to {rng('chained')}")
    check("6-class accuracy in abstract, introduction, and E4", n6 == 3, f"n={n6}")

    # ---------------------------------------------------------------- E5 / E6
    r50, cnx, swn = (load(p) for p in ("official_rn50/m1_confound_raft_15runs.json", "official_convnext/m1_confound_raft.json",
                                       "official_swin/m1_confound_raft.json"))
    q = lambda d, i: d["by_quintile"][i]["inst"]["ap"]
    says("E5 R50 Q1/Q5", f"{(q(r50,0)-q(r50,4))*100:.1f}~pp for ResNet-50 ({q(r50,0):.3f} to {q(r50,4):.3f})")
    says("E5 CNX/Swin Q1/Q5", f"{(q(cnx,0)-q(cnx,4))*100:.1f}~pp for ConvNeXt-T ({q(cnx,0):.3f} to {q(cnx,4):.3f}), and "
         f"{(q(swn,0)-q(swn,4))*100:.1f}~pp for Swin-T ({q(swn,0):.3f} to {q(swn,4):.3f})")
    wv = r50["within_video"]["inst"]
    says("E5 within-video", f"within {wv['videos_worse']} of 50 videos (mean difference ${wv['mean_diff_top_minus_bottom']:.3f}$")
    bb = load("sim_blur/blur_budget.json")
    says("E6 dose", f"from {bb['dose_i']['0']:.1f}\\% to {bb['dose_i']['24']:.1f}\\%")
    says("E6 sharpness/blur", f"keep {bb['within_video_sharpness_ratio']*100:.1f}\\% of the median sharpness of calm frames")
    says("E6 equivalent blur", f"equivalent of {bb['equivalent_blur_px']:.2f}~px of blur")
    bm = load("sim_blur/blur_mixture.json")
    cost, (blo, bhi) = bm["blur_cost_ap_points"], bm["bootstrap_95"]
    says("E6 blur budget", f"blur accounts for {cost:.1f}~pp (CI {blo:.1f}--{bhi:.1f}) of the 10.0-pp loss, about {cost / 10:.0%}".replace("%", "\\%"))
    label = f"= {bb['equivalent_blur_px']:.2f} px ({cost:.1f} AP, CI {blo:.1f}\u2013{bhi:.1f})"
    check("E6 blur budget in video", label in (ROOT / "submission/gen_clips_part2.py").read_text(encoding="utf-8"), label)

    # ---------------------------------------------------------------- E8 / E9
    mb = load("fusion_and_hazard/multibackbone_summary.json")
    pe = [mb["prop3_empirical"][k] for k in ("resnet50_15runs", "convnext_tiny_5runs", "swin_t_5runs")]
    for i in range(5):
        want = [f"{pe[0][i]['step_any_transition_rate']*100:.2f}", f"{pe[0][i]['delta2_trans_mse']:.4f}"]
        for e in pe:
            want += [f"{e[i]['sigma2_obs_mse']:.4f}", f"{e[i]['V_prev_mse']:.4f}", f"{e[i]['a_star_opt_gain']:.3f}"]
        table_cells(f"Table VII Q{i+1}", row(f"Q{i+1} (", "\\label{tab:prop3}")[2:], want)
    rat = lambda k, e=pe[0]: e[4][k] / e[0][k]
    says("Hazard ratio", f"transition hazard grows ${rat('delta2_trans_mse'):.2f}\\times$")
    says("Flip ratio", f"rises ${rat('step_any_transition_rate'):.2f}\\times$")
    nr = [rat("sigma2_obs_mse", e) for e in pe]
    says("Noise ratios", f"only {min(nr):.2f}--{max(nr):.2f}$\\times$")
    fs = mb["fusion_summary"]
    pc = lambda k, t="i": f"{fs[k][t]['mean']*100:.2f}"
    says("E8 R50 EMA", f"({pc('r50_single')} to {pc('r50_ema')}\\%")
    says("E8 CNX EMA", f"(to {pc('convnext_ema')}\\%)")
    says("E8 Swin EMA", f"(to {pc('swin_ema')}\\%)")
    rab = load("fusion_and_hazard/reviewer_ablation.json")
    t = rab["equal_budget_M3_tests"]
    says("E9 equal-budget tests", f"{t['online_i']['diff']*100:.2f}~pp in online instrument AP ($p={t['online_i']['p']:.4f}$), "
         f"{t['offline_i']['diff']*100:.2f}~pp in offline instrument AP ($p={t['offline_i']['p']:.4f}$), and "
         f"{t['online_v']['diff']*100:.2f}~pp in online verb AP ($p={t['online_v']['p']:.4f}$)")
    un = load("fusion_and_hazard/unified_m3_m5_ablation.json")
    sub, sq = rab["subsets_cholect50"], rab["subsets_q5_i"]
    for lab, key in (("ResNet-50 (1 seed)", "r50_1seed"), ("3\\times ResNet-50", "r50_3seed_homog_M3"), ("ConvNeXt-T (1 seed)", "cnx_1seed"),
                     ("Swin-T (1 seed)", "swin_1seed"), ("MAF-Lite (", "pair_cnx_swin"), ("MAF (\\texttt{M3}", "hetero_M3_1each"),
                     ("MAF-Full (\\texttt{M5})", "full_M5_3r50_cnx_swin")):
        lab_tex = lab.replace("3\\times ResNet-50", "3$\\times$ResNet-50")
        d = dict(sub[key + "__offline"])
        if key.startswith("full_M5"):  # the default row uses the unified per-family weighting (IVT 39.61 vs. 39.58)
            d = un["M5"]["cholect50"]["simplex_offline_unified"]
        want = ap(d, ("i", "v", "t", "ivt"), sd=False, n=2) + [f"{sq[key + '__offline']['mean']*100:.2f}"]
        table_cells(f"Table VIII {lab}", row(lab_tex, "\\label{tab:ablation_main}")[2:7], want)
    m5 = un["M5"]
    for lab, key in (("Single-frame fused", "single_frame"), ("Motion-disc.\\ EMA", "motion_disc_S2minus_m30"), ("Causal median", "causal_median"),
                     ("Causal boxcar", "causal_boxcar"), ("Causal EMA (Ours)", "causal_ema_S1"), ("Hazard boost", "prop3_hazard_boost_S2plus_fix"),
                     ("Offline Gaussian", "offline_gaussian"), ("bi-EMA (Ours)", "offline_bi_ema")):
        d = m5["temporal_filters_cholect50"][key]
        want = ap(d, ("i", "v"), sd=False, n=2) + [f"{m5['temporal_filters_q5_' + s][key]['mean']*100:.2f}" for s in ("all", "trans", "stat")]
        table_cells(f"Table VIII filter {lab}", row(lab, "\\label{tab:ablation_main}")[2:7], want)
    for lab, key in (("Uniform probability", "uniform_prob"), ("Geometric logit pool", "logit_geom_pool"), ("Temperature-calibrated", "temp_calibrated"),
                     ("Max pooling", "max_pooling"), ("Rank averaging", "rank_average"), ("Simplex weights", "simplex_prob_unified")):
        table_cells(f"Table VIII operator {lab}", row(lab, "\\emph{Fusion operators")[2:6],
                    ap(m5["ops_cholect50"][key], ("i", "v", "t", "ivt"), sd=False, n=2))
    cal = m5["calibration_brier_ece"]
    says("Q5 verb ECE", f"0.0298 for ResNet-50 to {cal['verb']['off']['Q5']['ece']:.4f}")
    gs = m5["gain_sensitivity"]["off_i"]
    band = [gs[k]["mean"] * 100 for k in gs if 0.2 <= float(k) <= 0.5]
    says("Gain range", f"AP varies by {max(band) - min(band):.1f}~pp for $a\\in[0.20,0.50]$")

    trs, atf = load("fusion_and_hazard/temporal_relational_sota.json"), load("fusion_and_hazard/action_triplet_full.json")
    leads: list[float] = []
    for ds, lab_t, ncol in (("cholect50", "tab:sota", 11), ("cholect45", "tab:sota_t45", 10)):
        six, u2, u3, u5 = trs[f"{ds}_6metrics"], un["M2"][ds], un["M3"][ds], un["M5"][ds]
        rows = {"\\textbf{MAF-Lite Online}": u2["online_prob_only"], "\\textbf{MAF-Full Online}": atf[f"{ds}_6metrics"]["fused3_online_hcal"],
                "\\textbf{MAF-Lite Offline}": u2["offline_prob_only"], "\\textbf{MAF-Full Offline}": atf[f"{ds}_6metrics"]["fused3_offline_hcal"],
                "\\textbf{MAF-Full MS}": rab["multiscale_bi_ema_hcal"][ds]}
        rows.update({f"\\textbf{{{n} {m.capitalize()}}}": s4_ap(st, m, ds) for n, st in (("MAF-B", "NEW"), ("MAF-XL", "MIX3"))
                     for m in ("online", "offline")})
        for lab, d in rows.items():
            table_cells(f"Table {'IX' if ds == 'cholect50' else 'X'} {lab[8:-1]}", row(lab, f"\\label{{{lab_t}}}")[4:10], ap(d))
        # rows moved to Supplementary Table S11
        moved = {"\\textbf{MAF Online}": u3["simplex_online_prob_only"], "\\textbf{MAF-Full On.+RTAD}": six["blend_online"],
                 "\\textbf{MAF Offline}": u3["simplex_offline_prob_only"], "\\textbf{MAF-Full Off.+RTAD}": six["blend_offline"]}
        mark = "\\label{tab:sota_more}" if ds == "cholect50" else "CholecT45 & \\textbf{MAF Online}"
        for lab, d in moved.items():
            table_cells(f"Table S11 {ds} {lab[8:-1]}", row(lab, mark, SUPP)[4:10], ap(d))
        # Table S9 (decoders and MAF variants) and the headline lead over the best decoder of the same mode
        iv = lambda d: d["ivt"]["mean"] * 100
        on = max(iv(six["causal_gru"]), iv(six["rtad_causal"]))
        off = max(iv(six[k]) for k in ("bigru", "bi_transformer", "rtad_offline"))
        f5 = atf[f"{ds}_6metrics"]
        leads += [iv(d) - on for d in (u2["online_prob_only"], u3["simplex_online_prob_only"], f5["fused3_online_hcal"])]
        leads += [iv(d) - off for d in (u2["offline_prob_only"], u3["simplex_offline_prob_only"], f5["fused3_offline_hcal"])]
        mv = lambda n, m, mode: f"\\textbf{{{n} (\\texttt{{{m}}})}} & {mode}"
        s9 = [("Causal GRU (2-layer)", six["causal_gru"]), ("BiGRU (2-layer)", six["bigru"]), ("Bi-Transformer (2-layer", six["bi_transformer"]),
              ("RTAD (standalone) & Online", six["rtad_causal"]), ("RTAD (standalone) & Offline", six["rtad_offline"]),
              (mv("MAF-Full", "M5", "Online"), f5["fused3_online_hcal"]), (mv("MAF-Full", "M5", "Offline"), f5["fused3_offline_hcal"]),
              (mv("MAF-Lite", "M2", "Online"), u2["online_prob_only"]), (mv("MAF-Lite", "M2", "Offline"), u2["offline_prob_only"]),
              (mv("MAF", "M3", "Online"), u3["simplex_online_prob_only"]), (mv("MAF", "M3", "Offline"), u3["simplex_offline_prob_only"]),
              (mv("MAF-Full + RTAD", "M5+R", "Online"), six["blend_online"]), (mv("MAF-Full + RTAD", "M5+R", "Offline"), six["blend_offline"]),
              (mv("MAF-Full MS", "M5s", "Offline"), rab["multiscale_bi_ema_hcal"][ds])]
        for lab, d in s9:
            k = SUPP.index(lab, SUPP.index("\\label{tab:neural_eff}"))
            nums = re.findall(r"\d+\.\d+", SUPP[SUPP.index("&", k):SUPP.index("\\\\", k)])
            got = nums[0 if ds == "cholect50" else 8:][:8]
            want = [f"{d[m][q] * 100:.2f}" for m in ("i", "v", "it", "ivt") for q in ("mean", "sd")]
            table_cells(f"Table S9 {lab[:44]} {ds}", got, want)
    rngs = f"by {min(leads):.1f}--{max(leads):.1f}~pp in triplet AP"
    check("Lead over the best decoder of the same mode (introduction, E9)", MAIN.count(rngs) == 2, f"{rngs}: n={MAIN.count(rngs)}")

    # headline counts: best MAF variant vs. best prior method, parsed from the two tables themselves
    cols = ["I", "V", "T", "IV", "IT", "IVT"]
    gaps = {"online": {}, "offline": {}}
    best_prior: dict = {}
    best_ours: dict = {}
    for tag, lab_t in (("T50", "tab:sota"), ("T45", "tab:sota_t45")):
        i = MAIN.index(f"\\label{{{lab_t}}}")
        best: dict = {}
        for line in MAIN[i:MAIN.index("\\bottomrule", i)].split("\\\\"):
            cells = line.split("&")
            if len(cells) < 10 or "(logit)" in cells[0] or any(w in cells[3] for w in ("Mode", "split", "Challenge")):
                continue
            mode = "online" if cells[3].strip().startswith("On") else "offline"  # "Seq." (whole sequence) counts as offline
            who = "ours" if any(w in cells[0] for w in ("MAF", "EMA", "15 runs")) else "prior"
            for k, name in enumerate(cols):
                v = [float(x) for x in re.findall(r"\d+\.\d+", re.sub(r"\\sd\{[^}]*\}", "", cells[4 + k]))]
                best[who, mode, name] = max(v + [best.get((who, mode, name), 0.0)])
        for name in cols:
            best_ours[tag, "online", name], best_ours[tag, "offline", name] = best["ours", "online", name], best["ours", "offline", name]
            best_prior[tag, "online", name] = best["prior", "online", name]
            best_prior[tag, "offline", name] = max(best["prior", "online", name], best["prior", "offline", name])
            gaps["online"][tag, name] = round(best["ours", "online", name] - best["prior", "online", name], 1)
            gaps["offline"][tag, name] = round(best["ours", "offline", name] - max(best["prior", "online", name], best["prior", "offline", name]), 1)
        # bold = best value within each MAF block (ties at the printed precision)
        for blk in ("On", "Off"):
            bl = [ln.split("&") for ln in MAIN[i:MAIN.index("\\bottomrule", i)].split("\\\\")
                  if re.search(r"\\textbf\{MAF", ln) and ln.split("&")[3].strip().startswith(blk)]
            for k, name in enumerate(cols):
                v = [float(re.search(r"\d+\.\d", c[4 + k]).group()) for c in bl]
                bold = ["\\textbf" in c[4 + k] for c in bl]
                check(f"Bold in {lab_t} {blk} {name}", bold == [x == max(v) for x in v], "" if bold == [x == max(v) for x in v] else str(v))
    neg = {k: sorted(-x for x in g.values() if x < 0) for k, g in gaps.items()}
    check("Online: MAF trails only T on CholecT50, by 0.6 pp", [k for k, x in gaps["online"].items() if x < 0] == [("T50", "T")]
          and neg["online"] == [0.6], str(gaps["online"]))
    check("Offline: MAF leads on all 12 values", not neg["offline"], str(gaps["offline"]))
    n_lead = sum(x > 0 for g in gaps.values() for x in g.values())
    says("Abstract: leads on 23 of 24", f"it leads on {n_lead} of 24 tabulated APs")
    check("Intro, conclusion: 23 of 24", MAIN.count(f"leads on {n_lead} of 24 tabulated values") == 2)
    says("E10 trailing value", f"MAF trails only in $\\mathrm{{AP}}_T$ on CholecT50 ({best_ours['T50', 'online', 'T']:.1f}\\% vs.~{best_prior['T50', 'online', 'T']:.1f}\\%)")
    says("Discussion: trails on one of 24", f"MAF trails the best tabulated prior on one of 24 values, online target AP on CholecT50, by {neg['online'][0]}~pp")
    # headline instrument and triplet values: best MAF row per dataset and mode
    top = {}
    for tag, lab_t in (("T50", "tab:sota"), ("T45", "tab:sota_t45")):
        for st, mode in (("MIX3", "online"), ("MIX3", "offline"), ("NEW", "online"), ("NEW", "offline")):
            top[tag, st, mode] = s4_ap(st, mode, tag.lower())
    f1 = lambda d, c: f"{d[c]['mean'] * 100:.1f}"
    hi = {m: f"({f1(top['T50', 'MIX3', m], 'i')}\\%/{f1(top['T45', 'MIX3', m], 'i')}\\%)" for m in ("online", "offline")}
    check("Headline instrument AP in abstract, intro, conclusion", all(MAIN.count(hi[m]) == 3 for m in hi), str(hi))
    says("Abstract online triplet AP", f"online triplet AP ({f1(top['T50', 'NEW', 'online'], 'ivt')}\\%/{f1(top['T45', 'NEW', 'online'], 'ivt')}\\%)")
    # error reductions against the best prior instrument AP
    red = lambda tag, m: round(100 * (1 - (100 - best_ours[tag, m, "I"]) / (100 - best_prior[tag, m, "I"])))
    r_on, r_off = [red(t, "online") for t in ("T50", "T45")], [red(t, "offline") for t in ("T50", "T45")]
    says("E10 online error reduction", f"is thus {r_on[0]}\\% and {r_on[1]}\\% lower")
    says("E10 offline error reduction", f"({r_off[0]}\\% and {r_off[1]}\\% less error)")
    # MAF-B alone against the best prior
    nb = sum(round(float(f1(top[tag, "NEW", m], c.lower())) - best_prior[tag, m, c], 1) > 0
             for tag in ("T50", "T45") for m in ("online", "offline") for c in cols)
    says("MAF-B alone leads on 22 of 24", f"MAF-B alone leads on {nb} of the 24 values")
    # paired tests against M5 (same pipeline, s4_eval.py OLD = the paper's M5)
    from scipy import stats
    pv, up, gi, sig = [], True, [], 0
    for st in ("NEW", "MIX3"):
        for tag in ("t50", "t45"):
            for m in ("online", "offline"):
                a_, o_ = s4_ap(st, m, tag), s4_ap("OLD", m, tag)
                pv.append(stats.ttest_rel(a_["ivt"]["folds"], o_["ivt"]["folds"]).pvalue)
                up &= bool((a_["ivt"]["folds"] > o_["ivt"]["folds"]).all())
                gi.append(100 * (a_["i"]["mean"] - o_["i"]["mean"]))
                sig += stats.ttest_rel(a_["i"]["folds"], o_["i"]["folds"]).pvalue < 0.05
    check("Base variants raise triplet AP on every fold in all 8 comparisons", up)
    p_hi = int(max(pv) * 1000 + 1) / 1000
    says("Triplet p bound", f"($p<{p_hi:.3f}$, paired $t$ test)")
    says("Instrument gains vs M5", f"their instrument gains of {min(gi):.1f}--{max(gi):.1f}~pp are significant in {['zero','one','two','three','four'][sig]}, all online")
    import numpy as np
    nw, old = s4_ap("NEW", "online", "t50"), s4_ap("OLD", "online", "t50")
    sg = lambda st: {c: 100 * float(np.mean([S4[k][st]["single"]["t50"][c] for k in S4])) for c in ("i", "ivt")}
    sn, so = sg("NEW"), sg("OLD")
    says("Flow-free stages on Base and Tiny encoders",
         f"rise by {100 * nw['i']['mean'] - sn['i']:.1f} and {100 * nw['ivt']['mean'] - sn['ivt']:.1f}~pp (\\texttt{{M5}}: "
         f"{100 * old['i']['mean'] - so['i']:.1f} and {100 * old['ivt']['mean'] - so['ivt']:.1f}~pp)")
    m2 = un["M2"]["cholect50"]["online_prob_only"]
    d_i = round(float(f1(nw, "i")) - round(m2["i"]["mean"] * 100, 1), 1)
    d_t = round(float(f1(nw, "ivt")) - round(m2["ivt"]["mean"] * 100, 1), 1)
    says("MAF-B over MAF-Lite", f"MAF-B adds {d_i}~pp instrument AP and {d_t}~pp triplet AP to MAF-Lite")
    # Table III: parameters and speed from one benchmark session (channels-last, bf16, batch 1)
    bl = load("s4/bench_latency_cl.json")
    enc = {"R": "resnet50", "C": "convnext_tiny", "S": "swin_t", "CB": "timm:convnext_base", "SB": "timm:swin_base_patch4_window7_224"}
    var = {"M2": "C S", "M3": "R C S", "M5": "R R R C S", "M2B": "CB SB", "M7": "R R R C S CB SB"}
    fps = {v: 1000 / sum(bl[enc[e]]["lat_ms_med"] for e in es.split()) for v, es in var.items()}
    for v, es in var.items():
        prm = sum(bl[enc[e]]["params_M"] for e in es.split())
        cells = row(f"(\\texttt{{{v}}})", "\\label{tab:ours_guide}")
        table_cells(f"Table III {v}", cells[2:4], [f"{prm:.1f}M", f"{fps[v]:.1f}"])
    says("Intro speeds", f"\\textbf{{MAF-Lite}} (two encoders, {fps['M2']:.1f}~FPS), \\textbf{{MAF}} (three, {fps['M3']:.1f}~FPS), and "
         f"\\textbf{{MAF-Full}} (five checkpoints, {fps['M5']:.1f}~FPS), and two with Base encoders, \\textbf{{MAF-B}} ({fps['M2B']:.1f}~FPS) and "
         f"\\textbf{{MAF-XL}} ({fps['M7']:.1f}~FPS)")
    says("Abstract speed range", f"at {fps['M7']:.1f}--{fps['M2B']:.1f} frames/s")
    # cover letter: every SOTA margin and the trajectory rows must match the tables and JSON files
    letter = (ROOT / "docs/cover_letter_tcsvt.md").read_text(encoding="utf-8").replace("\u2212", "-")
    line = lambda start: next(ln for ln in letter.splitlines() if ln.startswith("| " + start))
    for mode in ("online", "offline"):
        for tag, ds in (("T50", "CholecT50"), ("T45", "CholecT45")):
            check(f"Cover letter I {ds} {mode}", f"{gaps[mode][tag, 'I']:+.1f} points" in line(f"Instrument AP, {ds}, {mode}"))
        want = f"{gaps[mode]['T50', 'IVT']:+.1f} / {gaps[mode]['T45', 'IVT']:+.1f} points"
        check(f"Cover letter IVT {mode}", want in line(f"Triplet AP, CholecT50 / CholecT45, {mode}"), want)
    for start, d in (("5-s camera path", cam), ("5-s tool path", tool)):
        check(f"Cover letter {start}", f"{d['baseline_err_px']:.2f} px" in line(start) and f"{s20(d)['err_px']:.2f} px" in line(start)
              and f"-{s20(d)['skill'] * 100:.1f}%" in line(start))
    lite_ok, lite_gap = True, []
    for m, mode in (("online_prob_only", "online"), ("offline_prob_only", "offline")):
        for d, tag in (("cholect50", "T50"), ("cholect45", "T45")):
            lite_ok &= round(un["M2"][d][m]["i"]["mean"] * 100, 1) >= best_prior[tag, mode, "I"]
            if mode == "online":
                lite_gap.append(round(best_prior[tag, mode, "IVT"] - round(un["M2"][d][m]["ivt"]["mean"] * 100, 1), 1))
    check("MAF-Lite at or above the best prior instrument AP in all four cases", lite_ok)
    says("MAF-Lite online triplet gap", f"trails in online triplet AP by {min(lite_gap)}--{max(lite_gap)}~pp")
    for st, m, rng in (("errors", "online", r_on), ("errors", "offline", r_off)):
        for tag, ds in (("T50", "CholecT50"), ("T45", "CholecT45")):
            check(f"Cover letter error reduction {ds} {m}", f"({rng[0 if tag == 'T50' else 1]}% less error)" in line(f"Instrument AP, {ds}, {m}"))
    check("Cover letter 23 of 24", f"{n_lead} of 24 lead" in letter)
    check("Cover letter speeds", f"{fps['M2B']:.1f} frames per second" in letter and f"{fps['M7']:.1f} frames per second" in letter
          and f"{fps['M5']:.1f}–{fps['M2']:.1f} frames per second" in letter)

    # ---------------------------------------------------------------- Supplementary Sec. S-IV (Base robustness, S5)
    s5 = load("s5/s5_summary.json")
    n21 = sum(x > 0 for r in s5["C_folds_2_5"].values() for x in r["margin"])
    says("Folds 2-5: leads on N of 24 (main)", f"on Folds~2--5 alone, MAF leads on {n21} of 24 values")
    says("Folds 2-5: leads on N of 24 (supp.)", f"still leads the best prior 5-fold mean on {n21} of 24 values", SUPP)
    lad, fil = s5["D_base_ladder"] if "D_base_ladder" in s5 else s5["D_base_ablation"]["ladder"], s5["D_base_ablation"]["filters"]
    g1 = lad["online_simplex_filter"]["t50"]["ivt"] - lad["online_swinB_filter"]["t50"]["ivt"]
    g2 = lad["online_simplex_filter_hcal"]["t50"]["ivt"] - lad["online_simplex_filter"]["t50"]["ivt"]
    says("Ladder gains (supp.)", f"Simplex fusion adds {g1:.1f}~pp and \\texttt{{hCal}} another {g2:.1f}~pp", SUPP)
    says("Filter Q5 transition (supp.)", f"({fil['motion_discounted_ema']['q5_trans']:.1f}\\% vs.~{fil['causal_ema']['q5_trans']:.1f}\\%", SUPP)
    sig = sorted(k for k, r in s5["A_tests"].items() if k.endswith("_i") and r["p_vs_prior"] < 0.05)
    check("Instrument AP significant vs prior only for MAF-XL T50 on/off and MAF-B T50 off",
          sig == ["t50_offline_MIX3_i", "t50_offline_NEW_i", "t50_online_MIX3_i"], str(sig))
    check("Triplet gain over M5 significant in all eight cases",
          all(r["p_vs_m5"] < 0.05 for k, r in s5["A_tests"].items() if k.endswith("_ivt")))
    eq = [x for r in s5["E_equal_backbone_t45"] for x in r["diff"] if x is not None]
    says("Equal-backbone range (supp.)", f"on every reported metric, by {min(eq):.1f}--{max(eq):.1f}~pp", SUPP)
    check("Equal-backbone: MAF-B above every Swin-B method", min(eq) > 0)

    # ---------------------------------------------------------------- compiled PDFs
    try:
        import pymupdf
    except ImportError:
        print("[SKIP] PDF checks: pymupdf is not installed")
    else:
        for name, limit in (("main_tcsvt.pdf", 14), ("supplementary_tcsvt.pdf", 13)):
            doc = pymupdf.open(str(P / name))
            text = "\n".join(p.get_text("text") for p in doc)
            check(f"{name} pages <= {limit}", len(doc) <= limit, f"pages={len(doc)}")
            check(f"{name} has no unresolved reference", "??" not in text and "[?]" not in text)

    n_bad = results.count(False)
    print(f"\nOVERALL: {len(results) - n_bad}/{len(results)} checks passed")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
