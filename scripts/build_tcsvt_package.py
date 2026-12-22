"""Build the complete IEEE TCSVT submission package.

IEEE Transactions on Circuits and Systems for Video Technology (TCSVT),
single-anonymous peer review, IEEEtran journal class. ScholarOne / IEEE
Author Portal expects: the compiled manuscript PDF, the LaTeX source that
reproduces it (tex + bbl + bib + figures), a supplementary-material PDF, an
optional supplementary video, and a cover letter. This script gathers those
into tcsvt_submission/ and zips the source + figures for upload.
"""

from __future__ import annotations

import pathlib
import shutil
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER_TCSVT = ROOT / "paper" / "tcsvt"
FIGS = ROOT / "paper" / "figs"
OUTDIR = ROOT / "tcsvt_submission"
DOCS = ROOT / "docs"
SUBM_BUILD = ROOT / "submission" / "build"

# Figures referenced by the main manuscript (\includegraphics).
MAIN_FIGS = [
    "fig_architecture.pdf",
    "fig_framework.pdf",
    "fig_motion_instrument.pdf",
    "fig_qualitative.pdf",
    "fig_sota_gap.pdf",
    "fig_trajectory.pdf",
    "fig_action_gallery.pdf",
]

# Figures referenced exclusively by the supplementary material.
SUPP_FIGS = [
    "fig_simulator_showcase.pdf",
    "fig_real_motion.pdf",
    "fig_stereomis.pdf",
    "fig_identifiability.pdf",
    "fig_action_recognition.pdf",
    "fig_policy.pdf",
    "fig_sim_blur.pdf",
    "fig_sota.pdf",
    "fig_ablation.pdf",
    "fig_robustness.pdf",
    "fig_architecture_aux.pdf",
]

# Main-manuscript LaTeX source (self-contained once figures are co-located).
MAIN_SRC = [
    "main_tcsvt.tex",
    "sec1_intro.tex",
    "sec2_method.tex",
    "sec3_exp_setup.tex",
    "sec4_exp_p12.tex",
    "sec5_exp_p3.tex",
    "refs_tcsvt.bib",
    "main_tcsvt.bbl",
]


def copy_if_exists(src: pathlib.Path, dst: pathlib.Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"[copy] {src.name} -> {dst.relative_to(ROOT)}")
        return True
    print(f"[skip] missing: {src.relative_to(ROOT) if src.is_relative_to(ROOT) else src}")
    return False


def main() -> None:
    if OUTDIR.exists():
        shutil.rmtree(OUTDIR)
    OUTDIR.mkdir(parents=True)

    src_dir = OUTDIR / "source"
    figs_dir = src_dir / "figs"
    src_dir.mkdir(parents=True)
    figs_dir.mkdir(parents=True)

    # 1) Compiled manuscript PDF (top level, for reviewers).
    copy_if_exists(PAPER_TCSVT / "main_tcsvt.pdf", OUTDIR / "01_Manuscript.pdf")

    # 2) LaTeX source + figures that reproduce the PDF.
    for name in MAIN_SRC:
        copy_if_exists(PAPER_TCSVT / name, src_dir / name)
    for name in MAIN_FIGS + SUPP_FIGS:
        copy_if_exists(FIGS / name, figs_dir / name)

    # 3) Supplementary material PDF (+ its source if present).
    copy_if_exists(PAPER_TCSVT / "supplementary_tcsvt.pdf", OUTDIR / "02_Supplementary_Material.pdf")
    for name in ("supplementary_tcsvt.tex", "supplementary_tcsvt.bbl", "refs_supp.bib"):
        copy_if_exists(PAPER_TCSVT / name, src_dir / name)

    # 4) Supplementary video (non-blind, single-anonymous review).
    video = None
    for cand in ("video_tcsvt.mp4", "video.mp4"):
        if (SUBM_BUILD / cand).exists():
            video = SUBM_BUILD / cand
            break
    if video is not None:
        copy_if_exists(video, OUTDIR / "03_Supplementary_Video.mp4")
    else:
        print("[skip] no supplementary video found in submission/build/")

    # 5) Cover letter.
    copy_if_exists(DOCS / "cover_letter_tcsvt.md", OUTDIR / "04_Cover_Letter.md")

    # 6) Zip the source tree (tex + bbl + bib + figs) for the IEEE source upload.
    zip_path = OUTDIR / "05_LaTeX_Source.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(src_dir))
    print(f"[zip]  {zip_path.relative_to(ROOT)}")

    print("\n[DONE] TCSVT package assembled at", OUTDIR)
    for p in sorted(OUTDIR.iterdir()):
        size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
        print(f"  {p.name:32s} {size/1e6:8.2f} MB")


if __name__ == "__main__":
    main()
