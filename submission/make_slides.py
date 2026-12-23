"""Build editable slides.pptx (with embedded MP4 dynamic clips) and unified light-academic 1920x1080 video templates."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from clip_utils import (
    ACC, ACC_SOFT, BG_SOFT, BLUE, BORDER, CH, CLIPS_DIR, CW, INK, MUTED,
    RED, WHITE, draw_text_fit, get_font,
)
from content import AFFIL, AUTHORS, CORR_LINE, GITHUB, SLIDES, T45, T45_HDR, T50, T50_HDR

ROOT = HERE.parent
FIGSRC = ROOT / "paper" / "figs"
FIGS = HERE / "figs"
FRAMES = HERE / "frames"
FIGS.mkdir(parents=True, exist_ok=True)
FRAMES.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
BAR_H = 108
CONTENT_X, CONTENT_Y = 60, 122  # 1800 x 820 -> bottom at y=942; subtitle sits cleanly at y=954..1064


def convert_pdf_fig(name: str) -> Path:
    out = FIGS / name
    pdf_p = FIGSRC / name.replace(".png", ".pdf")
    if (not out.exists()) or (pdf_p.exists() and pdf_p.stat().st_mtime > out.stat().st_mtime):
        doc = pymupdf.open(str(pdf_p))
        doc[0].get_pixmap(dpi=220).save(str(out))
    return out


def fit_image(img: Image.Image, bw: int, bh: int) -> Image.Image:
    s = min(bw / float(img.width), bh / float(img.height))
    return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)


def wrap_text(d: ImageDraw.ImageDraw, text: str, f, maxw: int) -> list[str]:
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > maxw and cur:
            out.append(cur)
            cur = w
        else:
            cur = t
    return out + ([cur] if cur else [])


def table_row_height() -> int:
    """Row height (px) so that both benchmark tables fit the content area."""
    n_rows = len(T50) + len(T45) + 2
    return min(43, (CH - 6 - 18 - 14) // n_rows)


def render_slide_frame(
    idx: int,
    s: dict,
    subtitle: str | None = None,
    clip_rgb: np.ndarray | None = None,
    sent_idx: int = 0,
    n_sents: int = 1,
    global_prog: float = 0.0,
) -> Image.Image:
    """Render a 1920x1080 unified light-academic slide frame (zero overlay boxes on figures)."""
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    kind = s.get("kind", "bullets")
    total_slides = len(SLIDES)

    if kind == "title":
        d.rectangle([0, 0, W, H], fill=BG_SOFT)
        d.rounded_rectangle([140, 140, W - 140, 880], radius=16, fill=WHITE, outline=BORDER, width=2)
        d.rounded_rectangle([140, 140, W - 140, 326], radius=16, fill=ACC, outline=BORDER, width=2)
        d.rectangle([142, 306, W - 142, 326], fill=ACC)
        draw_text_fit(d, (W // 2, 233), s["title"], W - 360, 56, True, INK, "mm", min_sz=28)
        draw_text_fit(d, (W // 2, 420), s["sub"], W - 360, 36, True, BLUE, "mm", min_sz=20)
        d.line([360, 494, W - 360, 494], fill=BORDER, width=2)
        draw_text_fit(d, (W // 2, 545), AUTHORS, W - 360, 30, True, INK, "mm")
        draw_text_fit(d, (W // 2, 594), CORR_LINE, W - 360, 22, True, BLUE, "mm")
        draw_text_fit(d, (W // 2, 642), AFFIL, W - 360, 21, False, MUTED, "mm")
        d.rounded_rectangle([560, 695, W - 560, 758], radius=10, fill=ACC_SOFT, outline=BORDER, width=2)
        d.text((W // 2, 726), "Submitted to IEEE Trans. Circuits Syst. Video Technol. (TCSVT)", font=get_font(24, True), fill=INK, anchor="mm")
        draw_text_fit(d, (W // 2, 816), f"Open-Source Code & Benchmarks: {GITHUB}", W - 360, 20, False, MUTED, "mm")
    else:
        d.rectangle([0, 0, W, BAR_H], fill=ACC)
        d.line([0, BAR_H, W, BAR_H], fill=BORDER, width=2)
        draw_text_fit(d, (60, BAR_H // 2), s["title"], W - 260, 38, True, INK, "lm")
        d.rounded_rectangle([W - 165, 28, W - 50, 80], radius=8, fill=WHITE, outline=BORDER, width=2)
        d.text((W - 107, 54), f"{idx + 1} / {total_slides}", font=get_font(21, True), fill=INK, anchor="mm")

        if kind == "clip":
            if clip_rgb is not None:
                im.paste(Image.fromarray(clip_rgb), (CONTENT_X, CONTENT_Y))
            else:
                poster = CLIPS_DIR / f"{s['clip']}_poster.png"
                if poster.exists():
                    im.paste(Image.open(poster).convert("RGB").resize((CW, CH)), (CONTENT_X, CONTENT_Y))

        elif kind == "fig_static":
            # Clean full-figure display with ZERO overlay boxes
            fimg = fit_image(Image.open(convert_pdf_fig(s["fig"])).convert("RGB"), CW, CH)
            ox = CONTENT_X + (CW - fimg.width) // 2
            oy = CONTENT_Y + (CH - fimg.height) // 2
            im.paste(fimg, (ox, oy))

        elif kind == "fig_bullets":
            fimg = fit_image(Image.open(convert_pdf_fig(s["fig"])).convert("RGB"), 1020, CH - 20)
            im.paste(fimg, (CONTENT_X + (1020 - fimg.width) // 2, CONTENT_Y + (CH - fimg.height) // 2))
            bx0, bw0 = 1105, 755
            d.rounded_rectangle([bx0, CONTENT_Y + 10, bx0 + bw0, CONTENT_Y + CH - 10], radius=12, fill=BG_SOFT, outline=BORDER, width=2)
            yy = CONTENT_Y + 48
            for btxt in s.get("bullets", []):
                lines = wrap_text(d, btxt, get_font(23, False), bw0 - 70)
                d.ellipse([bx0 + 22, yy + 9, bx0 + 34, yy + 21], fill=BLUE)
                for ln in lines:
                    d.text((bx0 + 50, yy), ln, font=get_font(23, False), fill=INK)
                    yy += 35
                yy += 28

        elif kind == "table":
            colw = [380, 100, 128, 128, 128, 128, 128, 130]
            y = CONTENT_Y + 6
            rh = table_row_height()
            for hdr, rows in [(T50_HDR, T50), (T45_HDR, T45)]:
                for r, row in enumerate([hdr] + rows):
                    x = CONTENT_X
                    is_ours = row[0].startswith("Ours")
                    bg = ACC if r == 0 else (ACC_SOFT if is_ours else (WHITE if r % 2 == 1 else BG_SOFT))
                    d.rectangle([x, y, x + sum(colw), y + rh], fill=bg, outline=BORDER, width=1)
                    for c, v in enumerate(row):
                        fc = BLUE if (is_ours and c >= 2) else INK
                        draw_text_fit(d, (x + 10, y + rh // 2), v, colw[c] - 18, 18, r == 0 or is_ours, fc, "lm", min_sz=12)
                        x += colw[c]
                    y += rh
                y += 18
            sx = CONTENT_X + sum(colw) + 25
            sw = CW - sum(colw) - 25
            d.rounded_rectangle([sx, CONTENT_Y + 6, sx + sw, CONTENT_Y + CH - 14], radius=12, fill=BG_SOFT, outline=BORDER, width=2)
            d.rounded_rectangle([sx, CONTENT_Y + 6, sx + sw, CONTENT_Y + 56], radius=12, fill=ACC, outline=BORDER, width=2)
            d.rectangle([sx + 2, CONTENT_Y + 46, sx + sw - 2, CONTENT_Y + 56], fill=ACC)
            draw_text_fit(d, (sx + sw // 2, CONTENT_Y + 31), "Key Benchmark Takeaways", sw - 24, 21, True, INK, "mm")
            takeaways = [
                ("Online (causal) regime:", True, BLUE),
                ("• I: 95.4 vs 95.3 / 96.0 vs 95.7", False, INK),
                ("   on par with the best tabulated", False, MUTED),
                ("• T50: leads V; trails T, IV, IT, IVT", False, INK),
                ("• T45: leads T, IV, IT; trails V, IVT", False, INK),
                ("", False, INK),
                ("Offline (whole-video) regime:", True, BLUE),
                ("• I: 96.0 / 96.6, highest tabulated", False, INK),
                ("• T50: trails IT by 0.4", False, INK),
                ("• T45: trails V, IV, IT, IVT by 0.5-1.7", False, INK),
                ("", False, INK),
                ("Offline triplet AP (IVT):", True, BLUE),
                ("• T50: 40.4 vs 40.3 (SDSwin)", False, INK),
                ("• T45: 41.7 vs 43.4 (CC-Ens+)", False, INK),
                ("", False, INK),
                ("Two 2026 preprints with higher triplet", False, MUTED),
                ("AP are not ranked here (see paper).", False, MUTED),
                ("*Chal. = Challenge split (non-comp.)", False, MUTED),
            ]
            ty = CONTENT_Y + 86
            for ln, bld, col in takeaways:
                if ln:
                    draw_text_fit(d, (sx + 20, ty), ln, sw - 40, 19 if bld else 18, bld, col, "lm")
                ty += 40 if ln else 16

        elif kind == "end":
            d.rounded_rectangle([CONTENT_X, CONTENT_Y + 10, CONTENT_X + CW, CONTENT_Y + CH - 14], radius=14, fill=BG_SOFT, outline=BORDER, width=2)
            yy = CONTENT_Y + 46
            for bi, btxt in enumerate(s.get("bullets", [])):
                col = RED if bi == 0 else BLUE
                d.rounded_rectangle([CONTENT_X + 34, yy, CONTENT_X + CW - 34, yy + 114], radius=10, fill=WHITE, outline=BORDER, width=2)
                d.rectangle([CONTENT_X + 34, yy + 2, CONTENT_X + 44, yy + 112], fill=col)
                lines = wrap_text(d, btxt, get_font(26, bi > 0), CW - 130)
                ty = yy + (114 - 36 * len(lines)) // 2
                for ln in lines:
                    d.text((CONTENT_X + 68, ty), ln, font=get_font(26, bi > 0), fill=INK)
                    ty += 36
                yy += 136
            d.rounded_rectangle([CONTENT_X + 34, CONTENT_Y + CH - 118, CONTENT_X + CW - 34, CONTENT_Y + CH - 36], radius=10, fill=ACC, outline=BORDER, width=2)
            draw_text_fit(d, (W // 2, CONTENT_Y + CH - 77), f"Reproducible Code, Simulator & JSON Benchmarks:  {GITHUB}", CW - 100, 24, True, INK, "mm")

    # Unified soft light-blue subtitle bar (strictly below y=950, zero overlap with content!)
    if subtitle:
        lines = wrap_text(d, subtitle, get_font(28, False), 1740)
        if len(lines) > 2:
            lines = wrap_text(d, subtitle, get_font(24, False), 1760)
            fsz = 24
        else:
            fsz = 28
        lh = fsz + 10
        bh = lh * len(lines) + 22
        by0 = max(CONTENT_Y + CH + 12, H - 14 - bh)
        d.rounded_rectangle([60, by0, W - 60, H - 12], radius=10, fill=ACC_SOFT, outline=BORDER, width=2)
        for k, ln in enumerate(lines):
            d.text((W // 2, by0 + 11 + lh // 2 + lh * k), ln, font=get_font(fsz, False), fill=INK, anchor="mm")
    if global_prog > 0:
        d.rectangle([0, H - 6, int(W * min(1.0, global_prog)), H], fill=BLUE)
    return im


def px(v: float) -> Emu:
    return Emu(int(round(v * 12192000.0 / W)))


def _add_rect(sl, x, y, w, h, fill_rgb, line_rgb=BORDER):
    sh = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, px(x), px(y), px(w), px(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor(*fill_rgb)
    if line_rgb is not None:
        sh.line.color.rgb = RGBColor(*line_rgb)
    else:
        sh.line.fill.background()
    return sh


def _add_tb(sl, x, y, w, h, text: str, pt_sz: float, bold: bool = False, color=INK, center: bool = False):
    tb = sl.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for k, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.text = ln
        p.font.name = "Segoe UI"
        p.font.size = Pt(pt_sz)
        p.font.bold = bold
        p.font.color.rgb = RGBColor(*color)
        if center:
            p.alignment = PP_ALIGN.CENTER
    return tb


def build_pptx():
    prs = Presentation()
    prs.slide_width = Emu(12192000)
    prs.slide_height = Emu(6858000)
    total_slides = len(SLIDES)

    for idx, s in enumerate(SLIDES):
        render_slide_frame(idx, s, subtitle=None).save(FRAMES / f"slide_{idx + 1:02d}.png")
        sl = prs.slides.add_slide(prs.slide_layouts[6])
        kind = s.get("kind", "bullets")

        if kind == "title":
            _add_rect(sl, 0, 0, W, H, BG_SOFT, None)
            _add_rect(sl, 140, 140, W - 280, 740, WHITE, BORDER)
            _add_rect(sl, 140, 140, W - 280, 186, ACC, BORDER)
            _add_tb(sl, 160, 185, W - 320, 100, s["title"], 32, True, INK, True)
            _add_tb(sl, 160, 375, W - 320, 80, s["sub"], 20, True, BLUE, True)
            _add_tb(sl, 160, 502, W - 320, 48, AUTHORS, 15, True, INK, True)
            _add_tb(sl, 160, 554, W - 320, 40, CORR_LINE, 12, True, BLUE, True)
            _add_tb(sl, 160, 602, W - 320, 52, AFFIL, 11, False, MUTED, True)
            _add_rect(sl, 560, 685, W - 1120, 64, ACC_SOFT, BORDER)
            _add_tb(sl, 560, 698, W - 1120, 44, "Submitted to IEEE Trans. Circuits Syst. Video Technol. (TCSVT)", 13.5, True, INK, True)
            _add_tb(sl, 160, 790, W - 320, 44, f"Open-Source Code & Benchmarks: {GITHUB}", 11, False, MUTED, True)
        else:
            _add_rect(sl, 0, 0, W, BAR_H, ACC, BORDER)
            _add_tb(sl, 55, 22, 1660, 68, s["title"], 20, True, INK, False)
            _add_rect(sl, W - 170, 26, 120, 54, WHITE, BORDER)
            _add_tb(sl, W - 170, 36, 120, 40, f"{idx + 1} / {total_slides}", 12, True, INK, True)

            if kind == "clip":
                mp4_p = CLIPS_DIR / f"{s['clip']}.mp4"
                poster_p = CLIPS_DIR / f"{s['clip']}_poster.png"
                if mp4_p.exists() and poster_p.exists():
                    sl.shapes.add_movie(
                        str(mp4_p), px(CONTENT_X), px(CONTENT_Y), px(CW), px(CH),
                        poster_frame_image=str(poster_p), mime_type="video/mp4",
                    )
            elif kind == "fig_static":
                fp = convert_pdf_fig(s["fig"])
                fimg = fit_image(Image.open(fp), CW, CH)
                sl.shapes.add_picture(
                    str(fp),
                    px(CONTENT_X + (CW - fimg.width) // 2),
                    px(CONTENT_Y + (CH - fimg.height) // 2),
                    px(fimg.width), px(fimg.height),
                )
            elif kind == "fig_bullets":
                fp = convert_pdf_fig(s["fig"])
                fimg = fit_image(Image.open(fp), 1020, CH - 20)
                sl.shapes.add_picture(
                    str(fp),
                    px(CONTENT_X + (1020 - fimg.width) // 2),
                    px(CONTENT_Y + (CH - fimg.height) // 2),
                    px(fimg.width), px(fimg.height),
                )
                _add_rect(sl, 1105, CONTENT_Y + 10, 755, CH - 20, BG_SOFT, BORDER)
                b_str = "\n\n".join("• " + b for b in s.get("bullets", []))
                _add_tb(sl, 1130, CONTENT_Y + 40, 705, CH - 80, b_str, 13.5, False, INK, False)
            elif kind == "table":
                colw = [380, 100, 128, 128, 128, 128, 128, 130]
                y = CONTENT_Y + 6
                rh = table_row_height()
                for hdr, rows in [(T50_HDR, T50), (T45_HDR, T45)]:
                    data = [hdr] + rows
                    tbl = sl.shapes.add_table(len(data), len(hdr), px(CONTENT_X), px(y), px(sum(colw)), px(rh * len(data))).table
                    for c, cw in enumerate(colw):
                        tbl.columns[c].width = px(cw)
                    for rr, row in enumerate(data):
                        is_ours = row[0].startswith("Ours")
                        bg = ACC if rr == 0 else (ACC_SOFT if is_ours else WHITE)
                        for c, v in enumerate(row):
                            cell = tbl.cell(rr, c)
                            cell.text = v
                            cell.fill.solid()
                            cell.fill.fore_color.rgb = RGBColor(*bg)
                            p = cell.text_frame.paragraphs[0]
                            p.font.name = "Segoe UI"
                            p.font.size = Pt(10)
                            p.font.bold = rr == 0 or is_ours
                            p.font.color.rgb = RGBColor(*(BLUE if (is_ours and c >= 2) else INK))
                    y += rh * len(data) + 18
                sx = CONTENT_X + sum(colw) + 25
                sw = CW - sum(colw) - 25
                _add_rect(sl, sx, CONTENT_Y + 6, sw, CH - 20, BG_SOFT, BORDER)
                _add_tb(
                    sl, sx + 16, CONTENT_Y + 24, sw - 32, CH - 50,
                    "Key Takeaways\n\n"
                    "• Online I: 95.4 vs 95.3 (T50), 96.0 vs 95.7 (T45): on par with the best tabulated\n"
                    "• Online, other metrics: T50 leads V only; T45 leads T, IV, IT\n"
                    "• Offline I: 96.0 / 96.6, highest tabulated\n"
                    "• Offline IVT: T50 40.4 vs 40.3 (SDSwin); T45 41.7 vs 43.4 (CC-Ens+)",
                    12.5, False, INK, False,
                )
            elif kind == "end":
                _add_rect(sl, CONTENT_X, CONTENT_Y + 10, CW, CH - 24, BG_SOFT, BORDER)
                b_str = "\n\n".join("• " + b for b in s.get("bullets", []))
                _add_tb(sl, CONTENT_X + 40, CONTENT_Y + 42, CW - 80, CH - 180, b_str, 15.5, False, INK, False)
                _add_rect(sl, CONTENT_X + 40, CONTENT_Y + CH - 115, CW - 80, 74, ACC, BORDER)
                _add_tb(sl, CONTENT_X + 40, CONTENT_Y + CH - 100, CW - 80, 50, f"Code & Benchmarks: {GITHUB}", 14, True, INK, True)

        sl.notes_slide.notes_text_frame.text = f"{s['title']}\n\n{s['narr']}"

    out_p = HERE / "slides.pptx"
    prs.save(str(out_p))
    print(f"[OK] Saved {out_p} ({len(SLIDES)} slides, size={out_p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build_pptx()
