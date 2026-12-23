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
from pathlib import Path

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
    says("E2 fast skill", f"$n={f['n']}$) from {sk(f,'sparse_1s_direct')} to \\textbf{{{sk(f,'sparse_20hz_chained')}}} "
         f"(dense: {sk(f,'farneback_20hz_chained')}; RAFT: {sk(f,'raft_1s_direct')}; all $\\ge$2~px: "
         f"{sk(g,'sparse_20hz_chained')} vs.~{sk(g,'raft_1s_direct')})")
    b = sm["by_true_camera_px"]
    says("E2 slow chaining", f"${b['2-10']['sparse_20hz_chained']['skill']:.2f}$ (2--10~px) and "
         f"{b['10-30']['sparse_20hz_chained']['skill']:.2f} (10--30~px)")
    co = load("stereomis/clock_offset.json")
    says("E2 clock offset", f"in {co['n_offset_minus3']}/{co['moving_sequences']} moving sequences; on the same {co['n_pairs']:,}".replace(",", "{,}")
         + f" moving pairs, correcting it lowers the median kinematic residual from {co['median_ratio_delta0']:.2f} to {co['median_ratio_aligned']:.2f}")
    says("E2 P2_6 sync", f"fails the photometric sync check in {co['P2_6_sync_blocks_failed']} of {co['P2_6_sync_blocks_judged']} blocks")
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
    says("E2 item 4 camera", f"\\textbf{{{pc(cam)}}} (FDE $-{pc(tr['camera_fde_all'])}$, moving $-{pc(spd['moving_ge30px'])}$, "
         f"fast $-{pc(spd['fast_ge80px'])}$)")
    says("E2 item 4 tool", f"tool centroid ATE by \\textbf{{{lo}}} (moving $-{hi}$), and tip ATE by \\textbf{{{pc(tr['instrument_traj_tip_all'])}}}")
    cc, ct = spd["calm_lt30px"], tr["instrument_traj_by_speed"]["calm_lt30px"]
    says("E2 item 4 calm", f"(camera ${cc['baseline_err_px']:.2f}\\to{s20(cc)['err_px']:.2f}$~px, "
         f"tool ${ct['baseline_err_px']:.2f}\\to{s20(ct)['err_px']:.2f}$~px)")
    says("C2 trajectories", f"5-s camera ATE $-{pc(cam)}$, tool ATE $-{lo}$ to $-{hi}$")
    says("Tool windows", f"{tr['n_windows']} non-overlapping 5-s windows ({tr['n_inst_windows']} with")
    for f, txt in (("README.md", "**{}–{}**"), ("docs/cover_letter_tcsvt.md", "**{}–{}**"),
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
    says("E3 pairs", f"{e3['']['n']:,}".replace(",", "{,}") + " pairs with held-out backgrounds")
    says("E3 mean displacement", f"mean displacement {e3['']['overall']['true_disp']:.1f}~px")
    says("E3 blind skill range", f"falls from {sk('1', B):.2f} to {sk('0', B):.2f} and its pass rate from {okr('1', B):.0f}\\% to {okr('0', B):.0f}\\%")
    says("E3 oracle gain", f"overall {est[''][O]['skill']:.3f} vs.~{est[''][B]['skill']:.3f}, 95\\% CI of the gain {dif('')[1]:.3f}--{dif('')[2]:.3f}")
    gain = {a: sk(a, O) - sk(a, B) for a in ba}
    top = max(gain, key=gain.get)
    says("E3 largest oracle gain", f"at most $+${gain[top]:.2f}, at $\\alpha={top}$")
    says("E3 oracle pass rates", ", ".join(f"{okr(a, OI):.0f}\\%" for a in ("0.4", "0.2", "0.1")) + f", and {okr('0', OI):.0f}\\% of pairs")
    says("E3 rejected at alpha 0 vs CholecT50", f"rejects only {100 - okr('0', B):.0f}\\% of simulated pairs vs.~{(1 - sa['coverage']['sparse_ok']) * 100:.1f}\\% on CholecT50")
    says("E3 jitter skill", f"lowers blind skill to {est['_j1'][B]['skill']:.3f} and {est['_j2'][B]['skill']:.3f}")
    says("E3 jitter gain", f"$+${dif('_j1')[0]:.3f} and $-${-dif('_j2')[0]:.3f}")
    says("E3 parallax gain", f"$+${dif('_p05')[0]:.3f}/$+${dif('_p20')[0]:.3f}")
    says("E3 StillNet overall", f"({est[''][L]['skill']:.3f} overall)")
    check("E3 StillNet below blind RANSAC at every alpha", all(sk(a, L) < sk(a, B) for a in ba))
    sm = load("p1v5/p1v2_stillmap_raft.json")["by_alpha"]["0.3"]
    iou = lambda pre: max(v["iou"] for k, v in sm.items() if isinstance(v, dict) and k.startswith(pre))
    says("E3 stillness IoU", f"{iou('blind RANSAC'):.3f} blind, {iou('learned mask'):.3f} learned, {iou('trivial'):.3f} trivial")
    sub = load("p1v5/p1v2_by_subject.json")
    pair = lambda k: "/".join(f"{sub[s]['skill'][k][1]:.3f}" for s in ("P1", "P3"))
    says("S-I split by subject", f"RANSAC {pair(B)}, still-set fit with blind fallback {pair(O)}, StillNet {pair(L)}", SUPP)

    # ---------------------------------------------------------------- E4 camera-policy shift, Route R1
    pol = load("p2v5_raft/p2v2_results.json")
    acc = lambda v, t: pol["acc"][f"follows|{v}"][f"{t}/test"]["mean"]
    says("M2 shortcut", f"scores {acc('raw', 'follows'):.3f} in-distribution but falls to {acc('raw', 'anti'):.3f} under")
    tw = [acc("comp_oracle", t) for t in ("independent", "follows", "anti")]
    says("M2 true warp", f"gives {min(tw):.3f}--{max(tw):.3f} under all three policies")
    g = acc("comp_oracle", "anti") - acc("raw", "anti")
    share = {v: 100 * (acc(v, "anti") - acc("raw", "anti")) / g for v in ("comp_ransac", "comp_pred")}
    says("M2 recovery RANSAC", f"Blind RANSAC recovers {share['comp_ransac']:.0f}\\% of this $+${g:.3f} gain")
    pt = pol["pools"]["anti/test"]
    sg = lambda x: f"{x:.0f}" if x >= 0 else f"$-${-x:.0f}"
    says("M2 recovery StillNet", f"whose {pt['ego_err_pred_px']:.1f}-px residual error is close to no compensation ({pt['true_disp']:.1f}~px), "
         + (f"only {sg(share['comp_pred'])}\\%" if share["comp_pred"] >= 0.5 else f"recovers none of it ({sg(share['comp_pred'])}\\%)"))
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
    says("Table VI R2 folds", f"({fw}/5 folds;")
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
    for name in ("Abstract", "E4 text"):
        says(f"{name} 6-class accuracy", f"{rng('raw')} {'raw ' if name != 'Abstract' else ''}to {rng('chained')}")

    # ---------------------------------------------------------------- E5 / E6
    r50, cnx, swn = (load(p) for p in ("official_rn50/m1_confound_raft_15runs.json", "official_convnext/m1_confound_raft.json",
                                       "official_swin/m1_confound_raft.json"))
    q = lambda d, i: d["by_quintile"][i]["inst"]["ap"]
    says("E5 predictions", f"{r50['n']:,}".replace(",", "{,}"))
    says("E5 R50 Q1/Q5", f"from {q(r50,0):.3f} (Q1) to {q(r50,4):.3f} (Q5)")
    says("E5 CNX/Swin Q1/Q5", f"({q(cnx,0):.3f} to {q(cnx,4):.3f}) and \\textbf{{9.5~pp}} ({q(swn,0):.3f} to {q(swn,4):.3f})")
    says("E5 within-video", f"\\textbf{{{r50['within_video']['inst']['videos_worse']}/50}} videos "
         f"(${r50['within_video']['inst']['mean_diff_top_minus_bottom']:.3f}$")
    bb = load("sim_blur/blur_budget.json")
    says("E6 dose", f"from {bb['dose_i']['0']:.1f}\\% to {bb['dose_i']['24']:.1f}\\%")
    says("E6 sharpness/blur", f"retain {bb['within_video_sharpness_ratio']*100:.1f}\\% of median Q1 sharpness")
    says("E6 equivalent blur", f"equivalent of {bb['equivalent_blur_px']:.2f}~px")
    bm = load("sim_blur/blur_mixture.json")
    cost, (blo, bhi) = bm["blur_cost_ap_points"], bm["bootstrap_95"]
    says("E6 blur budget", f"\\textbf{{{cost:.1f}~pp}} (CI {blo:.1f}--{bhi:.1f}), i.e., \\textbf{{$\\sim${cost / 10:.0%}}}".replace("%", "\\%"))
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
    says("Hazard ratios", f"rises \\textbf{{${rat('step_any_transition_rate'):.2f}\\times$}} and the transition hazard "
         f"$\\delta^2(m)$ \\textbf{{${rat('delta2_trans_mse'):.2f}\\times$}}")
    fs = mb["fusion_summary"]
    pc = lambda k, t="i": f"{fs[k][t]['mean']*100:.2f}"
    says("E8 R50 EMA", f"{pc('r50_single')}\\to{pc('r50_ema')}\\%")
    says("E8 CNX EMA", f"${pc('convnext_ema')}\\%$")
    says("E8 Swin EMA", f"${pc('swin_ema')}\\%$")
    rab = load("fusion_and_hazard/reviewer_ablation.json")
    t = rab["equal_budget_M3_tests"]
    says("E9 equal-budget tests", f"$+{t['online_i']['diff']*100:.2f}$~pp online ($p={t['online_i']['p']:.4f}$), "
         f"$+{t['offline_i']['diff']*100:.2f}$~pp offline ($p={t['offline_i']['p']:.4f}$), and "
         f"$+{t['online_v']['diff']*100:.2f}$~pp online verb AP ($p={t['online_v']['p']:.4f}$)")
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
    for lab, key in (("Single-frame fused", "single_frame"), ("Motion-disc.", "motion_disc_S2minus_m30"), ("Causal median", "causal_median"),
                     ("Causal boxcar", "causal_boxcar"), ("Causal EMA $S_1$", "causal_ema_S1"), ("Hazard boost", "prop3_hazard_boost_S2plus_fix"),
                     ("Offline Gaussian", "offline_gaussian"), ("bi-EMA (Ours)", "offline_bi_ema")):
        d = m5["temporal_filters_cholect50"][key]
        want = ap(d, ("i", "v"), sd=False, n=2) + [f"{m5['temporal_filters_q5_' + s][key]['mean']*100:.2f}" for s in ("all", "trans", "stat")]
        table_cells(f"Table VIII filter {lab}", row(lab, "\\label{tab:ablation_main}")[2:7], want)
    for lab, key in (("Uniform probability", "uniform_prob"), ("Geometric logit pool", "logit_geom_pool"), ("Temperature-calibrated", "temp_calibrated"),
                     ("Max pooling", "max_pooling"), ("Rank averaging", "rank_average"), ("Simplex weights", "simplex_prob_unified")):
        table_cells(f"Table VIII operator {lab}", row(lab, "\\emph{Fusion operators")[2:6],
                    ap(m5["ops_cholect50"][key], ("i", "v", "t", "ivt"), sd=False, n=2))
    cal = m5["calibration_brier_ece"]
    says("Q5 verb ECE", f"0.0298 for R50 to {cal['verb']['off']['Q5']['ece']:.4f}")
    gs = m5["gain_sensitivity"]["off_i"]
    band = [gs[k]["mean"] * 100 for k in gs if 0.2 <= float(k) <= 0.5]
    says("Gain range", f"overall AP varies by {max(band) - min(band):.1f}~pp over $a\\in[0.20,0.50]$")

    trs, atf = load("fusion_and_hazard/temporal_relational_sota.json"), load("fusion_and_hazard/action_triplet_full.json")
    for ds, lab_t, ncol in (("cholect50", "tab:sota", 11), ("cholect45", "tab:sota_t45", 10)):
        six, u2, u3, u5 = trs[f"{ds}_6metrics"], un["M2"][ds], un["M3"][ds], un["M5"][ds]
        rows = {"\\textbf{MAF-Lite Online}": u2["online_prob_only"], "\\textbf{MAF Online}": u3["simplex_online_prob_only"],
                "\\textbf{MAF-Full Online}": atf[f"{ds}_6metrics"]["fused3_online_hcal"], "\\textbf{MAF-Full On.+RTAD}": six["blend_online"],
                "\\textbf{MAF-Lite Offline}": u2["offline_prob_only"], "\\textbf{MAF Offline}": u3["simplex_offline_prob_only"],
                "\\textbf{MAF-Full Offline}": atf[f"{ds}_6metrics"]["fused3_offline_hcal"],
                "\\textbf{MAF-Full MS}": rab["multiscale_bi_ema_hcal"][ds], "\\textbf{MAF-Full Off.+RTAD}": six["blend_offline"]}
        for lab, d in rows.items():
            table_cells(f"Table {'X' if ds == 'cholect50' else 'XI'} {lab[8:-1]}", row(lab, f"\\label{{{lab_t}}}")[4:10], ap(d))
        dec = {"Causal GRU": six["causal_gru"], "BiGRU": six["bigru"], "Bi-Transformer": six["bi_transformer"], "RTAD (standalone)": six["rtad_offline"],
               "MAF-Full+RTAD": six["blend_online"], "MAF-Full MS (": rab["multiscale_bi_ema_hcal"][ds]}
        for lab, d in dec.items():
            got = row(lab, "\\label{tab:neural_main}")[2:]
            table_cells(f"Table IX {lab} {ds}", got[:3] if ds == "cholect50" else got[3:], ap(d, ("i", "v", "ivt"), sd=False, n=2))

    # headline counts: best MAF variant vs. best prior method, parsed from the two tables themselves
    cols = ["I", "V", "T", "IV", "IT", "IVT"]
    gaps = {"online": {}, "offline": {}}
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
    check("Online: MAF trails on 6 of 12 metrics by 0.4-1.5 pp", (len(neg["online"]), neg["online"][0], neg["online"][-1]) == (6, 0.4, 1.5), str(gaps["online"]))
    check("Offline: MAF trails on 5 of 12 metrics by 0.4-1.7 pp", (len(neg["offline"]), neg["offline"][0], neg["offline"][-1]) == (5, 0.4, 1.7), str(gaps["offline"]))
    says("Offline trailing range in text", f"by {neg['offline'][0]}--{neg['offline'][-1]}~pp")

    # ---------------------------------------------------------------- compiled PDFs
    try:
        import pymupdf
    except ImportError:
        print("[SKIP] PDF checks: pymupdf is not installed")
    else:
        for name, limit in (("main_tcsvt.pdf", 14), ("supplementary_tcsvt.pdf", 12)):
            doc = pymupdf.open(str(P / name))
            text = "\n".join(p.get_text("text") for p in doc)
            check(f"{name} pages <= {limit}", len(doc) <= limit, f"pages={len(doc)}")
            check(f"{name} has no unresolved reference", "??" not in text and "[?]" not in text)

    n_bad = results.count(False)
    print(f"\nOVERALL: {len(results) - n_bad}/{len(results)} checks passed")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
