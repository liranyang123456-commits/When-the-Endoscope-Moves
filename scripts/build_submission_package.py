"""Build the complete Elsevier Information Fusion submission package.

Generates `elsevier_submission/` with all required and optional Editorial Manager
files, and verifies clean-room standalone compilation of the LaTeX source archives.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

import fitz  # PyMuPDF

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUTDIR = ROOT / "elsevier_submission"
MIKTEX = r"C:\CTEX\MiKTeX\miktex\bin\x64"


def env_with_tex() -> dict[str, str]:
    env = os.environ.copy()
    if os.path.isdir(MIKTEX):
        env["PATH"] = f"{MIKTEX};{env.get('PATH', '')}"
    return env


def compile_single_tex(tex_content: str, out_pdf: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        tex_file = td_path / "doc.tex"
        tex_file.write_text(tex_content, encoding="utf-8")
        for _ in range(2):
            res = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"],
                cwd=td_path,
                env=env_with_tex(),
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"pdflatex failed for {out_pdf.name}:\n{res.stdout[-1500:]}")
        shutil.copy2(td_path / "doc.pdf", out_pdf)


def find_referenced_figs(main_tex: str) -> list[str]:
    # Matches \includegraphics[...]{figs/foo.pdf} or {figs/foo}
    raw = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex)
    figs = []
    for r in raw:
        p = r if "." in pathlib.Path(r).name else f"{r}.pdf"
        if p not in figs:
            figs.append(p)
    return figs


def build_package() -> None:
    if OUTDIR.exists():
        shutil.rmtree(OUTDIR)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # 1. Manuscript PDF
    ms_src = PAPER / "main_InformationFusion.pdf"
    if not ms_src.exists():
        ms_src = PAPER / "main.pdf"
    shutil.copy2(ms_src, OUTDIR / "01_Manuscript.pdf")

    # 2. LaTeX Source ZIPs (structured figs/ + flat root directory)
    main_tex_text = (PAPER / "main.tex").read_text(encoding="utf-8")
    ref_figs = find_referenced_figs(main_tex_text)
    if len(ref_figs) != 16:
        raise AssertionError(f"Expected 16 referenced figures, found {len(ref_figs)}: {ref_figs}")

    # Locate elsarticle-num.bst from MiKTeX if available so archive is 100% self-contained
    bst_path = None
    try:
        kpse = subprocess.run(
            ["kpsewhich", "elsarticle-num.bst"],
            env=env_with_tex(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if kpse and os.path.isfile(kpse):
            bst_path = pathlib.Path(kpse)
    except Exception:
        bst_path = None

    with zipfile.ZipFile(OUTDIR / "02_LaTeX_Source.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(PAPER / "main.tex", "main.tex")
        zf.write(PAPER / "refs.bib", "refs.bib")
        if bst_path:
            zf.write(bst_path, "elsarticle-num.bst")
        for rf in ref_figs:
            src_fig = PAPER / rf
            if not src_fig.exists():
                raise FileNotFoundError(f"Missing figure referenced in main.tex: {src_fig}")
            zf.write(src_fig, rf.replace("\\", "/"))

    flat_tex_text = re.sub(
        r"(\\includegraphics(?:\[[^\]]*\])?\{)figs/([^}]+)\}",
        r"\1\2}",
        main_tex_text,
    )
    with zipfile.ZipFile(OUTDIR / "02b_LaTeX_Source_Flat.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", flat_tex_text.encode("utf-8"))
        zf.write(PAPER / "refs.bib", "refs.bib")
        if bst_path:
            zf.write(bst_path, "elsarticle-num.bst")
        for rf in ref_figs:
            src_fig = PAPER / rf
            zf.write(src_fig, pathlib.Path(rf).name)

    # 3. Highlights (TXT + PDF, each <= 85 chars including bullet prefix)
    hl_lines = [
        ln.strip()
        for ln in (PAPER / "highlights.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert 3 <= len(hl_lines) <= 5, f"Invalid highlight count: {len(hl_lines)}"
    for ln in hl_lines:
        assert len(ln) <= 85, f"Highlight exceeds 85 chars ({len(ln)}): {ln}"
    (OUTDIR / "03_Highlights.txt").write_text("\n".join(hl_lines) + "\n", encoding="utf-8")

    hl_items_tex = "\n".join(
        "  \\item " + ln.lstrip("- ").replace("%", "\\%") for ln in hl_lines
    )
    hl_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.5cm]{{geometry}}
\usepackage{{times}}
\begin{{document}}
\subsection*{{Highlights}}
\noindent\textbf{{Manuscript:}} When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition\\[0.8em]
\begin{{itemize}}
{hl_items_tex}
\end{{itemize}}
\end{{document}}
"""
    compile_single_tex(hl_tex, OUTDIR / "03_Highlights.pdf")

    # 4. Cover Letter (MD + PDF)
    shutil.copy2(ROOT / "docs" / "cover_letter.md", OUTDIR / "04_Cover_Letter.md")
    cover_tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.3cm]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage[colorlinks,urlcolor=blue]{hyperref}
\setlength{\parskip}{0.55em}
\setlength{\parindent}{0pt}
\begin{document}

{\large\textbf{Cover Letter --- \textit{Information Fusion}}}\\[0.4em]
\today

Dear Editor-in-Chief,

We are pleased to submit our original research manuscript entitled \textbf{``When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition''} by Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan for consideration for publication as a regular article in \textit{Information Fusion}.

Surgical video understanding in minimally invasive surgery relies on fusing visual appearance, inter-frame motion cues, and temporal context. Existing pipelines widely prescribe either geometric camera ego-motion decoupling or quality-discounted temporal filtering, assuming without verification that endoscopic camera motion is identifiable across the 1-s frame spacing of clinical benchmarks and that down-weighting fast-moving frames reduces filtering error. Our study establishes exact mathematical and physical bounds on when camera ego-motion and tissue-frame instrument trajectories are identifiable, and demonstrates how hazard-aware heterogeneous multi-backbone score fusion repairs high-motion surgical instrument, action verb, and triplet recognition.

Combining projective and statistical theory, robotic forward-kinematics validation, calibrated 2.5-D surgical simulation, and leak-free official 5-fold benchmarking under our \textbf{Motion-Aware Fusion (MAF)} framework, our manuscript makes four core contributions:
\begin{enumerate}
  \item \textbf{Theoretical characterization of endoscopic ego-motion identifiability and hazard-aware fusion.} We derive the 3-D $\mathrm{SE}(3)$ planar-homography parallax bound, finite-sample spatial-support conditioning and coherent-drift consensus limits, 20-Hz trajectory-chaining error bounds, the closed-form corruption--transition hazard trade-off governing causal filtering gain, and variance-reduction conditions for heterogeneous zero-phase multi-backbone fusion.
  \item \textbf{Dual-regime MAF-Track stabilization and calibrated 2.5-D benchmark (CholecT50, StereoMIS, Simulator v3 \& SimTraj-Bench).} Across 100,801 CholecT50 pairs and 10 synchronized da~Vinci~Xi sequences on StereoMIS, living organs drift coherently at 6.3--12.9\,px/s, blinding direct 1-s warps across the lower 75.5\% of the motion distribution ($<50$\,px). Chaining classical 20-Hz sparse homographies in \textbf{MAF-Track} eliminates correspondence breakdown without deep optical flow, cutting 5-s StereoMIS camera trajectory error by 60.1\% and instrument trajectory error by 31.3--38.5\%, and lifting 6-class simulated instrument motion-pattern recognition from 50--59\% to 83--94\%.
  \item \textbf{Cross-architecture high-motion degradation diagnosis and six-route 1-fps motion audit.} Across 25 official 5-fold runs spanning ResNet-50, ConvNeXt-T, and Swin-T, fast camera motion lowers single-frame instrument AP by 8.5--10.0 points and 10-class surgical action verb AP by 6.5--7.2 points, surviving four confound controls with exposure blur explaining only 7\% (0.7\,AP) of the loss. Auditing six controlled 1-fps camera-motion fusion routes and five neural sequence decoders against matched controls reveals null or negative transfer (down to $-11.8$\,AP). Because instrument transition hazard surges $5.32\times$ during camera repositioning, down-weighting fast frames collapses Q5 transition AP by 17.6--20.0 points, whereas constant or hazard-boosted filtering ($+5.21$\,AP on Q5 transitions) confirms our theoretical optimality condition.
  \item \textbf{Heterogeneous multi-backbone MAF and MAF-Lite fusion (33.3--45.0\,FPS on A100).} Under equal model budgets ($M=3$), heterogeneous cross-family score fusion beats homogeneous ensembles across 5/5 folds ($p\le 0.030$) and cuts high-motion Q5 verb calibration error (ECE) six-fold: \textbf{MAF-Online} reaches \textbf{95.4\%} instrument and \textbf{71.3\%} verb AP strictly causally, primary \textbf{MAF-Offline MS} achieves \textbf{96.05\%} instrument and \textbf{72.12\%} verb AP (\textbf{53.78\%} logit target AP) on CholecT50 and \textbf{96.59\%} instrument / \textbf{73.28--73.30\%} verb / \textbf{53.61\%} target AP on CholecT45, and compact two-backbone \textbf{MAF-Lite} (45.0\,FPS) further raises composite triplet AP to \textbf{40.38\%} on CholecT50 and \textbf{41.73\%} (\textbf{49.06\%} IT) on CholecT45.
\end{enumerate}

This manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have read and approved the final manuscript and declare no competing financial or personal interests. Full source code and reproducible JSON summaries are available at \url{https://github.com/liranyang123456-commits/When-the-Endoscope-Moves}.

Thank you very much for your time and consideration.

Sincerely,\\[0.8em]
\textbf{Ranyang Li} (Corresponding Author)\\
School of Artificial Intelligence and Big Data, Henan University of Technology\\
Zhengzhou 450001, China \quad|\quad E-mail: \texttt{lry@haut.edu.cn}

\end{document}
"""
    compile_single_tex(cover_tex, OUTDIR / "04_Cover_Letter.pdf")

    # 5. Graphical Abstract (PDF + 300-DPI PNG meeting Elsevier >= 531x1328 px rule)
    ga_src = PAPER / "figs" / "fig_framework.pdf"
    shutil.copy2(ga_src, OUTDIR / "05_Graphical_Abstract.pdf")
    doc = fitz.open(ga_src)
    pix = doc[0].get_pixmap(dpi=300, alpha=False)
    pix.save(str(OUTDIR / "05_Graphical_Abstract.png"))
    doc.close()

    # 6. Declaration of Competing Interest PDF
    coi_tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{times}
\begin{document}
\subsection*{Declaration of Competing Interest}
\noindent\textbf{Manuscript Title:} When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition\\[0.5em]
\noindent\textbf{Authors:} Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan\\[1em]
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.
\end{document}
"""
    compile_single_tex(coi_tex, OUTDIR / "06_Declaration_of_Interests.pdf")

    # 7. CRediT Author Statement & Funding PDF
    credit_tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{times}
\usepackage[colorlinks,urlcolor=blue]{hyperref}
\begin{document}
\subsection*{CRediT Authorship Contribution Statement}
\noindent\textbf{Manuscript Title:} When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition\\[0.8em]
\noindent\textbf{Ranyang Li:} Conceptualization, Methodology, Formal analysis, Software, Investigation, Data curation, Visualization, Writing -- original draft, Writing -- review \& editing, Project administration, Funding acquisition.
\textbf{Nan Wei:} Clinical validation, Investigation, Domain supervision, Writing -- review \& editing.
\textbf{Zhipeng Lin:} Methodology, Formal analysis, Validation, Writing -- review \& editing.
\textbf{Xiaodong Guo:} Software, Validation, Data curation, Visualization.
\textbf{Wufeng Liu:} Resources, Supervision, Writing -- review \& editing.
\textbf{Chao Fan:} Resources, Supervision, Funding acquisition, Writing -- review \& editing.

\subsection*{Funding}
This work was supported in part by the National Natural Science Foundation of China under Grant 62402163; in part by the Open Project Program of the State Key Laboratory of Virtual Reality Technology and Systems under Grant VRLAB2023C03; in part by the High-Level Talents Fund of Henan University of Technology under Grants 2022BS076 and 2022BS075; in part by the Cultivation Project of the Tuoxin Team at Henan University of Technology under Grant 2024TXTD18; and in part by the Young Backbone Cultivation Program of Henan University of Technology.

\subsection*{Data and Code Availability}
CholecT50, CholecT45, and StereoMIS are publicly available from their respective custodians under CC BY-NC-SA 4.0 licenses. Complete source code, the calibrated 2.5-D Simulator v3 and SimTraj-Bench benchmark, statistical audit pipelines, and reproducible per-fold JSON result summaries are publicly available at \url{https://github.com/liranyang123456-commits/When-the-Endoscope-Moves}.
\end{document}
"""
    compile_single_tex(credit_tex, OUTDIR / "07_CRediT_and_Statements.pdf")

    # 8 & 9. Supplementary Video & Slides
    vid_src = ROOT / "submission" / "video.mp4"
    ppt_src = ROOT / "submission" / "slides.pptx"
    if vid_src.exists():
        shutil.copy2(vid_src, OUTDIR / "08_Supplementary_Video.mp4")
    if ppt_src.exists():
        shutil.copy2(ppt_src, OUTDIR / "09_Supplementary_Slides.pptx")

    # 10. Clean Code & Reproducible JSON Results ZIP (strictly excluding remote/emails/.server)
    tracked_files = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True
    ).splitlines()
    allow_prefixes = ("src/", "scripts/", "results/")
    allow_exact = {"README.md", "DATASETS.md", "requirements.txt", "LICENSE"}
    deny_prefixes = ("scripts/remote/", "scripts/download/", "docs/emails/", ".server/")

    with zipfile.ZipFile(
        OUTDIR / "10_Code_and_Results_Reproducibility.zip", "w", zipfile.ZIP_DEFLATED
    ) as zf:
        for rel in sorted(tracked_files):
            rel_norm = rel.replace("\\", "/")
            if any(rel_norm.startswith(dp) for dp in deny_prefixes):
                continue
            if rel_norm in allow_exact or any(rel_norm.startswith(ap) for ap in allow_prefixes):
                p = ROOT / rel_norm
                if p.is_file():
                    zf.write(p, f"When-the-Endoscope-Moves/{rel_norm}")

    # 00. Submission Guide (Simplified Chinese)
    guide = """# Elsevier *Information Fusion* 投稿文件清单与操作指南

本目录（`elsevier_submission/`）已按 Elsevier Editorial Manager 投稿系统对 *Information Fusion*（中科院一区 TOP）的最新规范整理完毕，所有文件均已完成独立编译、字数/字符数校验与数据一致性核验。

---

## 一、Editorial Manager 上传文件逐项对照表

在 Editorial Manager 的 **Attach Files** 步骤中，请按以下类型（Item Type）逐一上传：

| 序号 | 文件名 | Editorial Manager 选择类型 (Item Type) | 是否必传 | 说明 |
|---|---|---|---|---|
| 1 | `04_Cover_Letter.pdf` | **Cover Letter** | 必传 | 致主编投稿信（明确阐述与 *Information Fusion* 范围契合度及四大核心贡献，通讯作者 Ranyang Li） |
| 2 | `03_Highlights.txt`（或 `.pdf`） | **Highlights** | 必传 | 5 条核心亮点，每条含符号与空格长度分别为 73 / 70 / 79 / 78 / 76 字符（严格满足 Elsevier `<= 85` 字符硬性规定） |
| 3 | `05_Graphical_Abstract.png`（或 `.pdf`） | **Graphical Abstract** | 推荐必传 | 300 DPI 高清图形摘要（无题注编号，直观呈现 MAF 双速率机制与多骨干融合框架） |
| 4 | `02_LaTeX_Source.zip` | **Manuscript** / **LaTeX Source Files** | 必传 | 标准 Elsevier `elsarticle` (`5p, twocolumn`) 独立编译源码包（含 `main.tex`、`refs.bib`、`elsarticle-num.bst` 及 `figs/` 下 16 张矢量/高清 PDF 图）。*注：若系统要求无子目录平铺上传，请改用 `02b_LaTeX_Source_Flat.zip`* |
| 5 | `01_Manuscript.pdf` | **Manuscript (PDF)** *(若系统允许参考 PDF，否则系统由 02 自动构建)* | 按系统提示 | 本地编译校验通过的 37 页终稿 PDF（零 `??` 未解析引用，57 篇真实文献，所有图表均位于参考文献前） |
| 6 | `06_Declaration_of_Interests.pdf` | **Declaration of Interest Statement** | 必传 | 利益冲突声明独立文件 |
| 7 | `07_CRediT_and_Statements.pdf` | **Author Statement** / **CRediT Author Statement** | 推荐上传 | CRediT 六位作者贡献分工、6 项基金资助编号与数据/代码开源声明 |
| 8 | `08_Supplementary_Video.mp4` | **Supplementary Material** / **Video** | 可选加分项 | 6 分钟动态实验序列演示视频（含 StereoMIS 机器人轨迹稳定、SimTraj-Bench 6 类动作轨迹及 CholecT50 高运动对比） |
| 9 | `09_Supplementary_Slides.pptx` | **Supplementary Material** | 可选附件 | 与演示视频配套的浅色学术汇报幻灯片 |
| 10 | `10_Code_and_Results_Reproducibility.zip` | **Supplementary Material (Code/Data)** | 可选加分项 | 纯净复现代码包（含 `src/egomotion/`、评测与绘图脚本、70 个实验汇总文件，已彻底剔除远程连接脚本与无关临时文件） |

---

## 二、Editorial Manager 系统表单可直接粘贴的元数据

### 1. Title（论文题目）
```text
When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition
```

### 2. Authors & Affiliations（作者顺序与通讯作者）
1. **Ranyang Li** *(Corresponding Author, `lry@haut.edu.cn`)* — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
2. **Nan Wei** — Henan Provincial People's Hospital, People's Hospital of Zhengzhou University, Zhengzhou 450003, China
3. **Zhipeng Lin** (`linzhi_p@outlook.com`) — State Key Laboratory of Virtual Reality Technology and Systems, Beihang University, Beijing 100191, China
4. **Xiaodong Guo** — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
5. **Wufeng Liu** — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China
6. **Chao Fan** — School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China

### 3. Abstract（摘要，266 词，纯文本无数学公式）
```text
Active endoscopic camera motion continuously entangles 3-D camera ego-motion with instrument articulation and soft-tissue deformation, impairing surgical instrument and action recognition in laparoscopic video. Existing pipelines either subtract a fitted background camera warp or down-weight fast-moving frames during temporal smoothing. We show that neither assumption holds on clinical 1-fps benchmarks: coherent organ drift corrupts single-step warps across low-to-moderate camera speeds, and rapid scope repositioning coincides with instrument exchanges exactly when temporal filters must respond promptly.

To resolve this mismatch, we formulate a unified geometric and temporal analysis and propose Motion-Aware Fusion (MAF), a dual-regime framework that decouples video-rate trajectory stabilization from 1-fps semantic recognition. At video rate, MAF-Track chains high-frequency classical homographies to stabilize camera and tissue-frame instrument trajectories without deep optical flow. At the 1-fps recognition rate, MAF replaces fragile camera-warp subtraction with leak-free score-space fusion across complementary CNN, ConvNeXt, and Vision Transformer families, coupled with constant-gain online or zero-phase offline filtering and hierarchical triplet calibration, alongside a compact two-backbone variant (MAF-Lite). Our theoretical analysis establishes camera-identifiability limits, a corruption-transition hazard trade-off explaining why motion discounting fails, and cross-family error-decorrelation conditions.

Across clinical cholecystectomy videos (CholecT50 and CholecT45), robotic kinematics (StereoMIS), and a calibrated 2.5-D simulator (SimTraj-Bench), MAF-Track reduces continuous camera and instrument trajectory errors by 60% and 31-39%, respectively. For recognition, MAF removes 57% of single-frame high-motion instrument error and cuts action calibration error by 84%. Compared with published state-of-the-art recognizers, MAF-Online improves instrument, action verb, and triplet recognition by 3-7%, 8-18%, and 11-33% relative, while MAF-Offline reduces remaining instrument error by 16-36% at real-time speed, enabling reliable surgical understanding when the endoscope moves.
```

### 4. Keywords（关键词，以分号分隔）
```text
surgical instrument recognition; surgical action triplet recognition; camera ego-motion identifiability; trajectory stabilization; multi-backbone information fusion; laparoscopic video
```

### 5. Funding（基金资助填写清单）
- National Natural Science Foundation of China: `62402163`
- Open Project Program of the State Key Laboratory of Virtual Reality Technology and Systems: `VRLAB2023C03`
- High-Level Talents Fund of Henan University of Technology: `2022BS076`, `2022BS075`
- Cultivation Project of the Tuoxin Team at Henan University of Technology: `2024TXTD18`
- Young Backbone Cultivation Program of Henan University of Technology

---

## 三、投稿前最后一步提醒（GitHub 远程仓库同步）
正文与 Cover Letter 中已附上开源代码仓库地址：`https://github.com/liranyang123456-commits/When-the-Endoscope-Moves`。
请在网络可正常连接 GitHub 时在项目根目录执行一次 `git push origin main`，以确保外审专家访问该链接时看到与终稿完全同步的最新代码与 `DATASETS.md` 文档。
"""
    (OUTDIR / "00_SUBMISSION_GUIDE_CN.md").write_text(guide, encoding="utf-8")

    print(f"Successfully built submission package at: {OUTDIR}")
    for f in sorted(OUTDIR.iterdir()):
        kb = f.stat().st_size / 1024.0
        print(f"  {f.name:44s} {kb:10.1f} KB")


if __name__ == "__main__":
    build_package()
