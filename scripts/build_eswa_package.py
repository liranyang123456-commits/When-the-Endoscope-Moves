"""Build the complete Expert Systems with Applications (ESWA) submission package.

Compliant with the official ESWA Guide for Authors (double-anonymized peer review,
APA/author-year references via elsarticle-harv, <=250-word abstract, 1-7 keywords,
3-5 highlights <=85 chars, separate Title Page, separate figures, mandatory
competing-interest / funding / data / generative-AI declarations).
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUTDIR = ROOT / "eswa_submission"
MIKTEX = r"C:\CTEX\MiKTeX\miktex\bin\x64"

TITLE = (
    "When the Endoscope Moves: Dual-Regime Motion-Aware Fusion for Surgical "
    "Instrument and Action Recognition"
)
AUTHORS_TP = [
    ("Ranyang Li", "a,*", "Corresponding author"),
    ("Nan Wei", "b", ""),
    ("Zhipeng Lin", "c", ""),
    ("Xiaodong Guo", "a", ""),
    ("Wufeng Liu", "a", ""),
    ("Chao Fan", "a", ""),
]
AFFILIATIONS = [
    ("a", "School of Artificial Intelligence and Big Data, Henan University of Technology, Zhengzhou 450001, China"),
    ("b", "Henan Provincial People's Hospital, People's Hospital of Zhengzhou University, Zhengzhou 450003, China"),
    ("c", "State Key Laboratory of Virtual Reality Technology and Systems, Beihang University, Beijing 100191, China"),
]
CORRESPONDING_POSTAL = (
    "Ranyang Li, School of Artificial Intelligence and Big Data, "
    "Henan University of Technology, No. 100 Lianhua Street, High-Tech Zone, "
    "Zhengzhou 450001, Henan, China."
)
CORRESPONDING_EMAIL = "lry@haut.edu.cn"
KEYWORDS = (
    "surgical instrument recognition; surgical action triplet recognition; "
    "camera ego-motion identifiability; trajectory stabilization; "
    "multi-backbone information fusion; laparoscopic video"
)
REPO_URL = "https://github.com/liranyang123456-commits/When-the-Endoscope-Moves"

# Verbatim match with paper/new/06_discussion_appendix.tex
CREDIT_ITEMS = [
    ("Ranyang Li", "Conceptualization, Methodology, Software, Formal analysis, Investigation, Visualization, Writing -- original draft, Project administration, Funding acquisition."),
    ("Nan Wei", "Investigation, Validation, Data curation, Resources, Writing -- review & editing."),
    ("Zhipeng Lin", "Methodology, Formal analysis, Validation, Writing -- review & editing, Funding acquisition."),
    ("Xiaodong Guo", "Software, Validation, Data curation, Visualization."),
    ("Wufeng Liu", "Investigation, Formal analysis, Resources, Writing -- review & editing."),
    ("Chao Fan", "Supervision, Resources, Validation, Writing -- review & editing."),
]
FUNDING_TEXT = (
    "This work was supported in part by the National Natural Science Foundation of "
    "China under Grant 62402163; in part by the Open Project Program of the State "
    "Key Laboratory of Virtual Reality Technology and Systems under Grant "
    "VRLAB2023C03; in part by the High-Level Talents Fund of Henan University of "
    "Technology under Grants 2022BS076 and 2022BS075; in part by the Cultivation "
    "Project of the Tuoxin Team at Henan University of Technology under Grant "
    "2024TXTD18; and in part by the Young Backbone Cultivation Program of Henan "
    "University of Technology. The funding sponsors had no role in study design, "
    "data collection, analysis, interpretation, manuscript writing, or the decision "
    "to submit the article for publication."
)
DATA_TEXT_IDENTIFIED = (
    "The calibrated surgical motion simulator, measurement and MAF/MAF-Track "
    "scripts, statistical audit pipelines, and JSON result summaries reproducing "
    "every table and figure in this manuscript are publicly available at "
    f"{REPO_URL} (anonymized in the blind review manuscript and publicly released "
    "upon acceptance). CholecT50, CholecT45, and StereoMIS are publicly available "
    "from their respective custodians under CC BY-NC-SA 4.0."
)
COI_TEXT = (
    "The authors declare that they have no known competing financial interests "
    "or personal relationships that could have appeared to influence the work "
    "reported in this paper."
)
GENAI_TITLE = (
    "Declaration of generative AI and AI-assisted technologies in the "
    "manuscript preparation process"
)
GENAI_TEXT = (
    "During the preparation of this work the authors used generative AI tools for "
    "language polishing, grammar checking, and assistance with experimental "
    "scripting and verification workflows. After using these tools, the authors "
    "reviewed and edited the content as needed and take full responsibility for "
    "the content of the published article."
)
BLIND_FORBIDDEN = [
    "Ranyang", "Nan Wei", "Zhipeng", "Xiaodong", "Wufeng", "Chao Fan",
    "Henan", "Beihang", "Zhengzhou", "haut.edu", "liranyang",
    "62402163", "VRLAB2023C03", "2022BS076", "2022BS075", "2024TXTD18",
    "Young Backbone", "Tuoxin",
]


def env_with_tex() -> dict[str, str]:
    env = os.environ.copy()
    if os.path.isdir(MIKTEX):
        env["PATH"] = f"{MIKTEX};{env.get('PATH', '')}"
    return env


def tex_esc(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def plain_text_keep_md(s: str) -> str:
    s = re.sub(r"\$\\mathrm\{AP\}_\{?([A-Za-z]+)\}?\$", r"AP_\1", s)
    s = s.replace(r"$p \le 0.030$", "p <= 0.030")
    s = s.replace(r"$\ge 20$", ">= 20")
    s = s.replace(r"$\mathrm{SE}(3)$", "SE(3)")
    s = s.replace(r"$v_{\mathrm{cam}} > v_{\mathrm{tis}}$", "v_cam > v_tis")
    s = re.sub(r"\$([0-9.]+)\$", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    assert "$" not in s and "\\" not in s, f"Unconverted LaTeX in DOCX text: {s}"
    return s


def md_to_tex(s: str) -> str:
    """Convert inline markdown and Unicode symbols inside cover_letter.md to LaTeX."""
    math_spans: list[str] = []

    def _stash_math(m: re.Match) -> str:
        math_spans.append(m.group(0))
        return f"@@MATH{len(math_spans) - 1}@@"

    p = re.sub(r"\$[^$]+\$", _stash_math, s)
    p = re.sub(r"\*\*(.+?)\*\*", lambda m: r"\textbf{" + m.group(1) + "}", p)
    p = re.sub(r"\*(.+?)\*", lambda m: r"\textit{" + m.group(1) + "}", p)
    p = re.sub(r"`([^`]+)`", lambda m: r"\texttt{" + m.group(1) + "}", p)
    p = p.replace("%", r"\%").replace("&", r"\&")
    p = p.replace("×", r"$\times$").replace("−", r"$-$")
    p = p.replace("≥", r"$\ge$").replace("≤", r"$\le$")
    p = p.replace("–", "--").replace("—", "---")
    p = p.replace("#", r"\#").replace("_", r"\_")
    for idx, m_str in enumerate(math_spans):
        p = p.replace(f"@@MATH{idx}@@", m_str)
    assert "**" not in p, f"Unconverted Markdown bold in LaTeX: {p}"
    return p


def compile_single_tex(tex_content: str, out_pdf: pathlib.Path) -> None:
    if "\t" in tex_content:
        raise ValueError(f"Unexpected literal TAB in LaTeX source for {out_pdf.name}")
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        (td_path / "doc.tex").write_text(tex_content, encoding="utf-8")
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


def compile_manuscript_with_bib(tex_content: str, ref_figs: list[str], out_pdf: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        (td_path / "main.tex").write_text(tex_content, encoding="utf-8")
        shutil.copy2(PAPER / "refs.bib", td_path / "refs.bib")
        for rf in ref_figs:
            dst = td_path / rf
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PAPER / rf, dst)
        cmds = [
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ["bibtex", "main"],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ]
        for cmd in cmds:
            res = subprocess.run(
                cmd, cwd=td_path, env=env_with_tex(), capture_output=True, text=True
            )
            if res.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)} failed:\n{res.stdout[-1500:]}\n{res.stderr[-500:]}")
        shutil.copy2(td_path / "main.pdf", out_pdf)


def new_docx() -> Document:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    style.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
    style.paragraph_format.space_after = Pt(5)
    style.paragraph_format.line_spacing = 1.15
    return doc


def add_rich_runs(paragraph, text: str, base_size: float = 10.5) -> None:
    """Render **bold** and *italic* segments cleanly in python-docx."""
    cleaned = plain_text_keep_md(text)
    assert "`" not in cleaned, f"Stray backtick in DOCX text: {cleaned}"
    tokens = re.split(r"(\*\*.*?\*\*|\*.*?\*)", cleaned)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(tok[1:-1])
            r.italic = True
        else:
            r = paragraph.add_run(tok)
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size)


def extract_abstract() -> str:
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m:
        raise RuntimeError("Abstract not found in paper/main.tex")
    raw = m.group(1).strip()
    raw = raw.replace(r"\%", "%").replace("--", "-")
    txt = re.sub(r"[ \t]+", " ", raw)
    wc = len(txt.split())
    assert wc <= 250, f"Abstract exceeds ESWA 250-word limit ({wc} words)"
    assert "$" not in txt, "Abstract must contain zero LaTeX math ($)"
    return txt


def find_referenced_figs(main_tex: str) -> list[str]:
    raw = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex)
    figs = []
    for r in raw:
        p = r if "." in pathlib.Path(r).name else f"{r}.pdf"
        if p not in figs:
            figs.append(p)
    return figs


def anonymize_manuscript_tex(main_tex: str) -> str:
    """Produce a strictly double-anonymized LaTeX manuscript for ESWA review."""
    anon = main_tex

    # 1. Strip author, ead, cortext, affiliation blocks between \title{...} and \begin{abstract}
    anon, n1 = re.subn(
        r"(\\title\{[^}]+\}\s*).*?(\\begin\{abstract\})",
        r"\1\n\\author{Anonymous Authors}\n\n\2",
        anon,
        count=1,
        flags=re.S,
    )
    assert n1 == 1, "Failed to anonymize frontmatter authors"

    # 2. Replace repository URLs with release-upon-acceptance double-blind wording
    anon = anon.replace(
        f"Fixed random seeds,\nsource code, and JSON result artifacts are publicly released at\n\\url{{{REPO_URL}}}.",
        "Fixed random seeds, source code, and JSON result artifacts will be\npublicly released upon acceptance (repository URL anonymized for\ndouble-blind review).",
    )
    anon = anon.replace(
        f"every table and figure in this manuscript are publicly available at\n\\url{{{REPO_URL}}}.",
        "every table and figure in this manuscript will be made publicly\navailable upon acceptance (repository URL anonymized for double-blind\nreview).",
    )
    anon = anon.replace(REPO_URL, "[Anonymized repository URL; released upon acceptance]")

    # 3. Remove CRediT authorship contribution statement (identifying names) from blind manuscript
    anon, n2 = re.subn(
        r"\\section\*\{CRediT authorship contribution statement\}.*?(?=\\section\*\{Declaration of competing interest\})",
        "",
        anon,
        count=1,
        flags=re.S,
    )
    assert n2 == 1, "Failed to remove CRediT section from anonymized manuscript"

    # 4. Remove Acknowledgments / funding grant block (per ESWA: Title Page only)
    anon, n3 = re.subn(
        r"\\section\*\{Acknowledgments\}.*?(?=%==============================================================================\s*\\FloatBarrier\s*\\appendix)",
        "",
        anon,
        count=1,
        flags=re.S,
    )
    assert n3 == 1, "Failed to remove Acknowledgments section from anonymized manuscript"

    # Verify zero forbidden identifiers remain in anonymized TeX
    for tok in BLIND_FORBIDDEN:
        if re.search(re.escape(tok), anon, re.I):
            raise AssertionError(f"Identifying token leaked into anonymized TeX: {tok}")
    return anon


def build_cover_letter_tex(md_text: str) -> str:
    """Render docs/cover_letter.md into a crisp single-page LaTeX letter."""
    lines = [ln.rstrip() for ln in md_text.splitlines()]
    body_tex: list[str] = []
    in_list = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("# Cover Letter"):
            continue
        if not s:
            if in_list:
                body_tex.append(r"\end{itemize}")
                in_list = False
            continue
        if s.startswith("- "):
            if not in_list:
                body_tex.append(r"\begin{itemize}[leftmargin=1.3em,itemsep=0.18em,topsep=0.12em,parsep=0pt]")
                in_list = True
            body_tex.append("  \\item " + md_to_tex(s[2:].strip()))
            continue
        if in_list:
            body_tex.append(r"\end{itemize}")
            in_list = False
        if REPO_URL in s:
            pre, post = s.split(REPO_URL, 1)
            body_tex.append(md_to_tex(pre) + rf"\url{{{REPO_URL}}}" + md_to_tex(post) + "\n")
        elif s.startswith(f"E-mail: {CORRESPONDING_EMAIL}"):
            body_tex.append(r"E-mail: \texttt{lry@haut.edu.cn}" + "\n")
        elif s.startswith("**Ranyang Li**"):
            body_tex.append(md_to_tex(s) + r"\\[-0.2em]")
        elif s.startswith("School of Artificial Intelligence"):
            body_tex.append(md_to_tex(s) + r"\\[-0.2em]")
        elif s.startswith("Henan University of Technology,"):
            body_tex.append(md_to_tex(s) + r"\\[-0.2em]")
        else:
            body_tex.append(md_to_tex(s) + "\n")
    if in_list:
        body_tex.append(r"\end{itemize}")

    joined = "\n".join(body_tex)
    tex = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage[top=1.65cm,bottom=1.65cm,left=1.9cm,right=1.9cm]{{geometry}}
\usepackage{{mathptmx}}
\usepackage{{amsmath,amssymb}}
\usepackage{{enumitem}}
\usepackage{{xurl}}
\usepackage[colorlinks,urlcolor=blue]{{hyperref}}
\setlength{{\parskip}}{{0.40em}}
\setlength{{\parindent}}{{0pt}}
\pagestyle{{empty}}
\begin{{document}}

{{\large\textbf{{Cover Letter --- \textit{{Expert Systems with Applications}}}}}}\hfill\today\par\vspace{{0.35em}}
\hrule
\vspace{{0.55em}}

{joined}
\end{{document}}
"""
    assert "\t" not in tex, "Literal TAB found in Cover Letter TeX"
    assert r"\texttt{lry@haut.edu.cn}" in tex, "Missing \texttt email in Cover Letter TeX"
    return tex


def build_cover_letter_docx(md_text: str, out_path: pathlib.Path) -> None:
    doc = new_docx()
    p_hdr = doc.add_paragraph()
    r1 = p_hdr.add_run("Cover Letter — ")
    r1.bold = True
    r1.font.size = Pt(12.5)
    r2 = p_hdr.add_run("Expert Systems with Applications")
    r2.bold = True
    r2.italic = True
    r2.font.size = Pt(12.5)
    p_hdr.paragraph_format.space_after = Pt(6)

    for ln in md_text.splitlines():
        s = ln.strip()
        if not s or s.startswith("# Cover Letter"):
            continue
        if s.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.08
            add_rich_runs(p, s[2:].strip(), base_size=9.5)
        elif s in ("Sincerely,",) or s.startswith("**Ranyang Li**") or s.startswith("School of Artificial Intelligence") or s.startswith("Henan University of Technology,") or s.startswith("E-mail:"):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(1.0)
            p.paragraph_format.line_spacing = 1.08
            add_rich_runs(p, s, base_size=9.5)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4.0)
            p.paragraph_format.line_spacing = 1.08
            add_rich_runs(p, s, base_size=9.5)
    doc.save(out_path)


def build_highlights_files(hl_lines: list[str]) -> None:
    (OUTDIR / "03_Highlights.txt").write_text("\n".join(hl_lines) + "\n", encoding="utf-8")
    hl_items_tex = "\n".join(
        "  \\item " + ln.lstrip("- ").replace("%", r"\%") for ln in hl_lines
    )
    hl_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=2.5cm]{{geometry}}
\usepackage{{mathptmx}}
\pagestyle{{empty}}
\begin{{document}}
\subsection*{{Highlights}}
\noindent\textbf{{Target Journal:}} \textit{{Expert Systems with Applications}}\\[0.3em]
\noindent\textbf{{Manuscript:}} {TITLE}\\[0.8em]
\begin{{itemize}}
{hl_items_tex}
\end{{itemize}}
\end{{document}}
"""
    compile_single_tex(hl_tex, OUTDIR / "03_Highlights.pdf")

    doc = new_docx()
    h = doc.add_paragraph()
    rh = h.add_run("Highlights")
    rh.bold = True
    rh.font.size = Pt(13)
    p_meta = doc.add_paragraph()
    add_rich_runs(p_meta, f"**Manuscript:** {TITLE}", base_size=10.5)
    p_meta.paragraph_format.space_after = Pt(8)
    for ln in hl_lines:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(ln.lstrip("- ").strip())
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
    doc.save(OUTDIR / "03_Highlights.docx")


def build_statements_files() -> None:
    # Declaration of Competing Interest (PDF + DOCX)
    coi_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=2.5cm]{{geometry}}
\usepackage{{mathptmx}}
\pagestyle{{empty}}
\begin{{document}}
\subsection*{{Declaration of Competing Interest}}
\noindent\textbf{{Target Journal:}} \textit{{Expert Systems with Applications}}\\[0.3em]
\noindent\textbf{{Manuscript Title:}} {TITLE}\\[0.3em]
\noindent\textbf{{Authors:}} Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan\\[1.0em]
{COI_TEXT}
\end{{document}}
"""
    compile_single_tex(coi_tex, OUTDIR / "05_Declaration_of_Interests.pdf")
    doc_coi = new_docx()
    p = doc_coi.add_paragraph()
    r = p.add_run("Declaration of Competing Interest")
    r.bold = True
    r.font.size = Pt(13)
    add_rich_runs(doc_coi.add_paragraph(), f"**Manuscript Title:** {TITLE}")
    add_rich_runs(doc_coi.add_paragraph(), "**Authors:** Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan")
    doc_coi.add_paragraph(COI_TEXT)
    doc_coi.save(OUTDIR / "05_Declaration_of_Interests.docx")

    # CRediT Authorship Contribution Statement, Funding, Data & Generative AI Statements
    credit_tex_body = "\n".join(
        rf"\textbf{{{name}:}} {tex_esc(roles)}" for name, roles in CREDIT_ITEMS
    )
    credit_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=2.5cm]{{geometry}}
\usepackage{{mathptmx}}
\usepackage{{xurl}}
\usepackage[colorlinks,urlcolor=blue]{{hyperref}}
\pagestyle{{empty}}
\setlength{{\parskip}}{{0.45em}}
\setlength{{\parindent}}{{0pt}}
\begin{{document}}
\subsection*{{CRediT Authorship Contribution Statement}}
\textbf{{Target Journal:}} \textit{{Expert Systems with Applications}}\\
\textbf{{Manuscript Title:}} {TITLE}

{credit_tex_body}

\subsection*{{Funding Sources and Role of Sponsors}}
{FUNDING_TEXT}

\subsection*{{Data and Code Availability}}
The calibrated surgical motion simulator, measurement and MAF/MAF-Track scripts, statistical audit pipelines, and JSON result summaries reproducing every table and figure in this manuscript are publicly available at \url{{{REPO_URL}}} (anonymized during double-blind review and publicly released upon acceptance). CholecT50, CholecT45, and StereoMIS are publicly available from their respective custodians under CC BY-NC-SA 4.0.

\subsection*{{{GENAI_TITLE}}}
{GENAI_TEXT}
\end{{document}}
"""
    compile_single_tex(credit_tex, OUTDIR / "06_CRediT_and_Statements.pdf")

    doc_cr = new_docx()
    p = doc_cr.add_paragraph()
    r = p.add_run("CRediT Authorship Contribution Statement")
    r.bold = True
    r.font.size = Pt(13)
    add_rich_runs(doc_cr.add_paragraph(), f"**Manuscript Title:** {TITLE}")
    for name, roles in CREDIT_ITEMS:
        add_rich_runs(doc_cr.add_paragraph(), f"**{name}:** {roles}")
    for sec_title, sec_body in [
        ("Funding Sources and Role of Sponsors", FUNDING_TEXT),
        ("Data and Code Availability", DATA_TEXT_IDENTIFIED),
        (GENAI_TITLE, GENAI_TEXT),
    ]:
        ps = doc_cr.add_paragraph()
        rs = ps.add_run(sec_title)
        rs.bold = True
        rs.font.size = Pt(12)
        doc_cr.add_paragraph(sec_body)
    doc_cr.save(OUTDIR / "06_CRediT_and_Statements.docx")


def build_title_page_files(abstract: str) -> None:
    """Build mandatory separate Title Page (DOCX + PDF) per ESWA double-anonymized policy."""
    doc = new_docx()
    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = pt.add_run(TITLE)
    rt.bold = True
    rt.font.size = Pt(14)
    pt.paragraph_format.space_after = Pt(8)

    pa = doc.add_paragraph()
    pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for idx, (name, sup, _) in enumerate(AUTHORS_TP):
        if idx > 0:
            r_sep = pa.add_run(", ")
            r_sep.font.name = "Times New Roman"
            r_sep.font.size = Pt(11)
        rn = pa.add_run(name)
        rn.bold = True
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(11)
        rs = pa.add_run(sup)
        rs.font.superscript = True
        rs.font.name = "Times New Roman"
        rs.font.size = Pt(9)

    p_aff_h = doc.add_paragraph()
    r = p_aff_h.add_run("Affiliations")
    r.bold = True
    r.font.size = Pt(11.5)
    for code, aff in AFFILIATIONS:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2.5)
        rc = p.add_run(code)
        rc.font.superscript = True
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(9)
        ra = p.add_run(" " + aff)
        ra.font.name = "Times New Roman"
        ra.font.size = Pt(10)

    p_cor = doc.add_paragraph()
    add_rich_runs(
        p_cor,
        f"*Corresponding author: {CORRESPONDING_POSTAL} E-mail: {CORRESPONDING_EMAIL}",
        base_size=9.5,
    )

    for sec_title, sec_body in [
        ("Abstract", abstract),
        ("Keywords", KEYWORDS),
        ("Acknowledgments and Funding Sources", FUNDING_TEXT),
        ("Declaration of Competing Interest", COI_TEXT),
        ("Data and Code Availability", DATA_TEXT_IDENTIFIED),
        (GENAI_TITLE, GENAI_TEXT),
    ]:
        ph = doc.add_paragraph()
        rh = ph.add_run(sec_title)
        rh.bold = True
        rh.font.size = Pt(11.5)
        doc.add_paragraph(sec_body)

    p_cr = doc.add_paragraph()
    rc = p_cr.add_run("CRediT Authorship Contribution Statement")
    rc.bold = True
    rc.font.size = Pt(11.5)
    for name, roles in CREDIT_ITEMS:
        add_rich_runs(doc.add_paragraph(), f"**{name}:** {roles}", base_size=10)

    doc.save(OUTDIR / "01b_Title_Page.docx")

    # Matching PDF version of the separate Title Page
    authors_tex = ", ".join(rf"{name}$^{{{sup}}}$" for name, sup, _ in AUTHORS_TP)
    affs_tex = "\n".join(rf"$^{{{code}}}$ {tex_esc(aff)}\\" for code, aff in AFFILIATIONS)
    credit_tex = "\n".join(rf"\textbf{{{name}:}} {tex_esc(roles)}" for name, roles in CREDIT_ITEMS)
    tp_tex = rf"""\documentclass[10.5pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage[top=1.8cm,bottom=1.8cm,left=2.0cm,right=2.0cm]{{geometry}}
\usepackage{{mathptmx}}
\usepackage{{xurl}}
\usepackage[colorlinks,urlcolor=blue]{{hyperref}}
\setlength{{\parskip}}{{0.38em}}
\setlength{{\parindent}}{{0pt}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{center}}
{{\Large\textbf{{{TITLE}}}}}\\[0.6em]
{{\normalsize\textbf{{{authors_tex}}}}}
\end{{center}}
\vspace{{0.2em}}
{affs_tex}

\noindent $^{{*}}$\textbf{{Corresponding author:}} {tex_esc(CORRESPONDING_POSTAL)} E-mail: \texttt{{{CORRESPONDING_EMAIL}}}.

\subsection*{{Abstract}}
{tex_esc(abstract)}

\noindent\textbf{{Keywords:}} {tex_esc(KEYWORDS)}

\subsection*{{Acknowledgments and Funding Sources}}
{tex_esc(FUNDING_TEXT)}

\subsection*{{CRediT Authorship Contribution Statement}}
{credit_tex}

\subsection*{{Declaration of Competing Interest}}
{tex_esc(COI_TEXT)}

\subsection*{{Data and Code Availability}}
The calibrated surgical motion simulator, measurement and MAF/MAF-Track scripts, statistical audit pipelines, and JSON result summaries reproducing every table and figure in this manuscript are publicly available at \url{{{REPO_URL}}} (anonymized during double-blind review and publicly released upon acceptance). CholecT50, CholecT45, and StereoMIS are publicly available from their respective custodians under CC BY-NC-SA 4.0.

\subsection*{{{GENAI_TITLE}}}
{tex_esc(GENAI_TEXT)}
\end{{document}}
"""
    compile_single_tex(tp_tex, OUTDIR / "01b_Title_Page.pdf")


def write_submission_guide_cn(fig_map: list[tuple[str, str]], abstract_words: int) -> None:
    fig_lines = "\n".join(f"  - `{dst}` ← `{src}`" for dst, src in fig_map)
    guide = f"""# Expert Systems with Applications (ESWA) 投稿文件与上传指南

依据 ScienceDirect 官方 *Guide for Authors*（页面更新日期：2026-12-09；投稿系统：`https://www.editorialmanager.com/eswa/Default.aspx`）整理生成。

## 一、核心官方硬性要求核对

1. **双盲审稿（Double anonymized review）**：Title Page 与匿名正文必须作为独立文件上传；匿名正文、LaTeX 源码及补充材料中均不得出现作者姓名、单位、邮箱、致谢、基金编号或含作者用户名的代码仓库链接。
2. **摘要与关键词**：摘要严格 ≤ 250 词（当前 **{abstract_words} 词**，无 LaTeX 公式）；关键词 1–7 个（当前 **6 个**，不含 `and`/`of` 连接词）。
3. **参考文献格式**：著者-年制（APA 7 / `elsarticle-harv`，已全稿切换为 `authoryear` 与 `\\citep`/`\\citet`，参考文献按作者字母序排列并保留 DOI）。
4. **Highlights（鼓励提交）**：单独可编辑文件，3–5 条，每条 ≤ 85 字符（当前 5 条，76–78 字符）。
5. **强制声明**：
   - *Declaration of Competing Interest*：系统内 Elsevier Declarations Tool 生成 `.docx` 上传（无冲突选 *I have nothing to declare*），本包亦附 `05_Declaration_of_Interests.docx` 备用。
   - *Funding sources*：已置于 Title Page 并注明资助方未介入研究设计、数据分析、撰写或投稿决策。
   - *Data Statement*（Option C）：已声明代码与基准将在录用后公开（双盲阶段匿名打码）。
   - *Declaration of generative AI use*：已按官方指定标题与句式置于参考文献之前。
6. **图表与附录**：无表格竖线，美式英语统一（`gray`），指数写法 `\\exp(-z)`，附录编号 `A/B/C`（`Table B.1`、`Table C.1`、`Figure C.1`），全部 16 幅高分辨率矢量图已按序独立导出至 `figures/` 目录。

## 二、Editorial Manager 上传对应表

| Editorial Manager 文件项 | 推荐上传文件 | 备注 |
|---|---|---|
| **Title Page (with Author Details)**（必填） | `01b_Title_Page.docx`（或 `.pdf`） | 含全部作者、单位、通讯作者邮编地址与唯一邮箱 `lry@haut.edu.cn`、致谢、基金、CRediT、COI、数据与 AI 声明 |
| **Manuscript (without Author Details)**（必填） | `01_Manuscript_Anonymized.pdf` + `02b_LaTeX_Source_Anonymized_Flat.zip`（或解压后上传 `.tex`/`.bib`/`.bst`/图） | 已通过自动去身份化扫描，零作者/单位/邮箱/基金/用户名泄露；代码链接标注录用后公开 |
| **Figures**（独立图件） | `figures/Figure_1.pdf` – `Figure_15.pdf`、`figures/Figure_C1.pdf` | 16 幅矢量 PDF，可直接用于审稿与排版 |
| **Highlights**（鼓励） | `03_Highlights.docx`（或 `.txt`） | 5 条，均 ≤ 80 字符 |
| **Cover Letter**（可选但建议） | `04_Cover_Letter.pdf`（或 `.docx`） | 单页常规学术信，突出 C1–C4 创新点及相对 2022–2026 SOTA 的定量提升 |
| **Declaration of Interest Statement**（必填） | 优先使用系统在线 Declarations Tool 生成；备用 `05_Declaration_of_Interests.docx` | 无利益冲突声明 |
| **CRediT Author Statement**（鼓励） | `06_CRediT_and_Statements.docx` | 已与 Title Page 一致 |
| **Supplementary Material（可选）** | `08_Code_and_Results_Anonymized.zip` | 已剔除所有含作者/单位/基金号的文件，可安全在双盲阶段上传 |
| **Supplementary Video（可选）** | `09_Supplementary_Video_anonymized.mp4`（由 `python submission/make_supp_video_blind.py` 生成，约 6 分钟，1080p H.264，无声） | 匿名版：无作者/单位/邮箱/URL；正文 Section 1 末尾已引用 Video S1 |
| **系统表单字段（Title/Abstract/Keywords）** | `07_Title_Abstract_Keywords.txt` | 纯文本直接复制粘贴 |

> **重要提醒（双盲合规）**：
> - `camera_ready_reference/Manuscript_Identified_Reference.pdf` 为包含完整作者与基金信息的内部核对版 / 录用后参考稿，**切勿在初审双盲阶段上传**。
> - 仓库 `submission/` 目录下原有的 `slides.pptx` / `video.mp4` 包含作者姓名、单位与 GitHub 链接，**切勿在初审双盲阶段作为补充材料上传**。

## 三、独立导出图件清单（`figures/`）

{fig_lines}
"""
    (OUTDIR / "00_ESWA_SUBMISSION_GUIDE_CN.md").write_text(guide, encoding="utf-8")


def build_package() -> None:
    if OUTDIR.exists():
        shutil.rmtree(OUTDIR)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    main_tex_text = (PAPER / "main.tex").read_text(encoding="utf-8")
    ref_figs = find_referenced_figs(main_tex_text)
    if len(ref_figs) != 16:
        raise AssertionError(f"Expected 16 referenced figures, found {len(ref_figs)}: {ref_figs}")

    # 1. Strictly Double-Anonymized Manuscript PDF + LaTeX Source ZIPs
    anon_tex = anonymize_manuscript_tex(main_tex_text)
    anon_pdf = OUTDIR / "01_Manuscript_Anonymized.pdf"
    compile_manuscript_with_bib(anon_tex, ref_figs, anon_pdf)

    # Verify zero identifying leaks in rendered anonymized PDF
    doc_check = pymupdf.open(anon_pdf)
    anon_pdf_text = "\n".join(p.get_text("text") for p in doc_check)
    anon_pages = len(doc_check)
    doc_check.close()
    for tok in BLIND_FORBIDDEN:
        if re.search(re.escape(tok), anon_pdf_text, re.I):
            raise AssertionError(f"Identifying token leaked into {anon_pdf.name}: {tok}")
    if "??" in anon_pdf_text:
        raise AssertionError(f"Unresolved '??' found in {anon_pdf.name}")

    # Locate elsarticle-harv.bst
    bst_name = "elsarticle-harv.bst"
    bst_path = None
    try:
        kpse = subprocess.run(
            ["kpsewhich", bst_name],
            env=env_with_tex(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if kpse and os.path.isfile(kpse):
            bst_path = pathlib.Path(kpse)
    except Exception:
        bst_path = None

    with zipfile.ZipFile(OUTDIR / "02_LaTeX_Source_Anonymized.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main_anonymized.tex", anon_tex.encode("utf-8"))
        zf.write(PAPER / "refs.bib", "refs.bib")
        if bst_path:
            zf.write(bst_path, bst_name)
        for rf in ref_figs:
            zf.write(PAPER / rf, rf.replace("\\", "/"))

    flat_anon_tex = re.sub(
        r"(\\includegraphics(?:\[[^\]]*\])?\{)figs/([^}]+)\}",
        r"\1\2}",
        anon_tex,
    )
    with zipfile.ZipFile(OUTDIR / "02b_LaTeX_Source_Anonymized_Flat.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main_anonymized.tex", flat_anon_tex.encode("utf-8"))
        zf.write(PAPER / "refs.bib", "refs.bib")
        if bst_path:
            zf.write(bst_path, bst_name)
        for rf in ref_figs:
            zf.write(PAPER / rf, pathlib.Path(rf).name)

    # 2. Separate Title Page (DOCX + PDF)
    abstract = extract_abstract()
    build_title_page_files(abstract)

    # 3. Separate High-Resolution Vector Figures (Figure_1..15 + Figure_C1)
    fig_dir = OUTDIR / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig_map: list[tuple[str, str]] = []
    for idx, rf in enumerate(ref_figs, 1):
        dst_name = f"Figure_{idx}.pdf" if idx <= 15 else "Figure_C1.pdf"
        shutil.copy2(PAPER / rf, fig_dir / dst_name)
        fig_map.append((f"figures/{dst_name}", rf))

    # 4. Highlights (TXT + PDF + DOCX, <= 85 chars incl. spaces)
    hl_lines = [
        ln.strip()
        for ln in (PAPER / "highlights.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert 3 <= len(hl_lines) <= 5, f"Invalid highlight count: {len(hl_lines)}"
    for ln in hl_lines:
        assert len(ln) <= 85, f"Highlight exceeds 85 chars ({len(ln)}): {ln}"
    build_highlights_files(hl_lines)

    # 5. Cover Letter (MD + PDF + DOCX)
    cl_md = (ROOT / "docs" / "cover_letter.md").read_text(encoding="utf-8")
    (OUTDIR / "04_Cover_Letter.md").write_text(cl_md, encoding="utf-8")
    compile_single_tex(build_cover_letter_tex(cl_md), OUTDIR / "04_Cover_Letter.pdf")
    build_cover_letter_docx(cl_md, OUTDIR / "04_Cover_Letter.docx")

    # 6. Declaration of Competing Interest & CRediT / Statements (PDF + DOCX)
    build_statements_files()

    # 7. Plain-text Title, Abstract, Keywords
    (OUTDIR / "07_Title_Abstract_Keywords.txt").write_text(
        f"Title:\n{TITLE}\n\nAbstract ({len(abstract.split())} words):\n{abstract}\n\nKeywords:\n{KEYWORDS}\n",
        encoding="utf-8",
    )

    # 8. Anonymized Code & Reproducible JSON Results ZIP (zero author/grant identifiers)
    tracked_files = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True
    ).splitlines()
    allow_prefixes = ("src/", "scripts/", "results/")
    allow_exact = {"DATASETS.md", "requirements.txt", "LICENSE"}
    deny_prefixes = ("scripts/remote/", "scripts/download/", "docs/emails/", ".server/")
    deny_exact = {
        "README.md",
        "scripts/build_submission_package.py",
        "scripts/build_eswa_package.py",
        "scripts/verify_manuscript_claims.py",
    }
    anon_readme = (
        f"# {TITLE}\n\n"
        "Anonymized reproducibility package for double-blind peer review at "
        "*Expert Systems with Applications*.\n\n"
        "Contains all core `src/` modules (calibrated 2.5-D Simulator v3, "
        "MAF-Track chained homography stabilizer, ego-motion estimators), "
        "training/evaluation `scripts/`, and per-fold `results/` JSON summaries "
        "reproducing every table and figure in the manuscript.\n"
        "Full repository URL and attribution will be publicly released upon acceptance.\n"
    )
    with zipfile.ZipFile(
        OUTDIR / "08_Code_and_Results_Anonymized.zip", "w", zipfile.ZIP_DEFLATED
    ) as zf:
        zf.writestr("MAF_Anonymized/README.md", anon_readme.encode("utf-8"))
        for rel in sorted(tracked_files):
            rel_norm = rel.replace("\\", "/")
            if rel_norm in deny_exact or any(rel_norm.startswith(dp) for dp in deny_prefixes):
                continue
            if rel_norm in allow_exact or any(rel_norm.startswith(ap) for ap in allow_prefixes):
                p = ROOT / rel_norm
                if p.is_file():
                    content = p.read_text(encoding="utf-8", errors="ignore")
                    for tok in BLIND_FORBIDDEN:
                        if re.search(re.escape(tok), content, re.I):
                            raise AssertionError(f"Identifying token '{tok}' in {rel_norm}")
                    zf.write(p, f"MAF_Anonymized/{rel_norm}")

    # 9. Camera-Ready Identified Reference Copy (clearly separated from blind upload)
    ref_dir = OUTDIR / "camera_ready_reference"
    ref_dir.mkdir(exist_ok=True)
    ms_src = PAPER / "main_ESWA.pdf" if (PAPER / "main_ESWA.pdf").exists() else PAPER / "main.pdf"
    shutil.copy2(ms_src, ref_dir / "Manuscript_Identified_Reference.pdf")

    # 10. Chinese Submission Guide
    vid = ROOT / "submission" / "build" / "09_Supplementary_Video_anonymized.mp4"
    if vid.exists():
        shutil.copy2(vid, OUTDIR / vid.name)
    write_submission_guide_cn(fig_map, len(abstract.split()))

    print(f"Successfully built ESWA double-blind submission package at: {OUTDIR}")
    print(f"  Anonymized manuscript pages: {anon_pages}, Abstract words: {len(abstract.split())}")
    for f in sorted(OUTDIR.iterdir()):
        if f.is_file():
            kb = f.stat().st_size / 1024.0
            print(f"  {f.name:46s} {kb:10.1f} KB")
        else:
            n_sub = sum(1 for _ in f.iterdir())
            print(f"  {f.name + '/':46s} ({n_sub} items)")


if __name__ == "__main__":
    build_package()
