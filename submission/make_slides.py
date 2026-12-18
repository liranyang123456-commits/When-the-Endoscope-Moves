"""Build editable slides.pptx (with embedded playable MP4 dynamic experiment clips!) and 1920x1080 video slide templates."""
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
from clip_utils import ACC, BLUE, BORDER, CARD_BG, CH, CLIPS_DIR, CW, INK, MUTED, RED, TEAL, WHITE, get_font
from content import AFFIL, AUTHORS, FULL_TITLE, GITHUB, SLIDES, T45, T45_HDR, T50, T50_HDR

ROOT = HERE.parent
FIGSRC = ROOT / "paper" / "figs"
FIGS = HERE / "figs"
FRAMES = HERE / "frames"
FIGS.mkdir(parents=True, exist_ok=True)
FRAMES.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
BAR_H = 112
CONTENT_X, CONTENT_Y = 60, 126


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


def render_slide_frame(
    idx: int,
    s: dict,
    subtitle: str | None = None,
    clip_rgb: np.ndarray | None = None,
    sent_idx: int = 0,
    n_sents: int = 1,
    global_prog: float = 0.0,
) -> Image.Image:
    """Render a 1920x1080 presentation frame for video assembly and preview PNGs."""
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    kind = s.get("kind", "bullets")
    total_slides = len(SLIDES)

    if kind == "title":
        d.rectangle([0, 0, W, H], fill=(244, 249, 254))
        d.rectangle([0, 0, W, 26], fill=ACC)
        d.rounded_rectangle([130, 150, W - 130, 880], radius=18, fill=WHITE, outline=BORDER, width=3)
        d.rounded_rectangle([130, 150, W - 130, 340], radius=18, fill=ACC, outline=BORDER, width=3)
        d.rectangle([133, 320, W - 133, 340], fill=ACC)
        d.text((W // 2, 245), s["title"], font=get_font(76, True), fill=INK, anchor="mm")
        d.text((W // 2, 430), s["sub"], font=get_font(42, True), fill=BLUE, anchor="mm")
        d.line([360, 505, W - 360, 505], fill=BORDER, width=2)
        d.text((W // 2, 575), AUTHORS, font=get_font(31, True), fill=INK, anchor="mm")
        d.text((W // 2, 638), AFFIL, font=get_font(23, False), fill=MUTED, anchor="mm")
        d.rounded_rectangle([540, 705, W - 540, 770], radius=10, fill=ACC, outline=BORDER, width=2)
        d.text((W // 2, 737), "Submitted to Information Fusion (Elsevier)", font=get_font(25, True), fill=INK, anchor="mm")
        d.text((W // 2, 822), f"Open-Source Code & Benchmarks: {GITHUB}", font=get_font(21, False), fill=MUTED, anchor="mm")
    else:
        d.rectangle([0, 0, W, BAR_H], fill=ACC)
        d.line([0, BAR_H, W, BAR_H], fill=BORDER, width=2)
        d.text((60, BAR_H // 2), s["title"], font=get_font(40, True), fill=INK, anchor="lm")
        d.rounded_rectangle([W - 165, 30, W - 50, 82], radius=8, fill=WHITE, outline=BORDER, width=2)
        d.text((W - 107, 56), f"{idx + 1} / {total_slides}", font=get_font(22, True), fill=INK, anchor="mm")

        if kind == "clip":
            if clip_rgb is not None:
                im.paste(Image.fromarray(clip_rgb), (CONTENT_X, CONTENT_Y))
            else:
                poster = CLIPS_DIR / f"{s['clip']}_poster.png"
                if poster.exists():
                    im.paste(Image.open(poster).convert("RGB").resize((CW, CH)), (CONTENT_X, CONTENT_Y))

        elif kind == "fig_focus":
            fimg = fit_image(Image.open(convert_pdf_fig(s["fig"])).convert("RGB"), CW, CH)
            ox = CONTENT_X + (CW - fimg.width) // 2
            oy = CONTENT_Y + (CH - fimg.height) // 2
            im.paste(fimg, (ox, oy))
            zones = s.get("zones", [])
            if zones and n_sents > 1 and sent_idx > 0:
                zi = min(len(zones) - 1, sent_idx - 1)
                zx, zy, zw, zh = zones[zi]
                rx0 = ox + int(zx * fimg.width)
                ry0 = oy + int(zy * fimg.height)
                rx1 = rx0 + int(zw * fimg.width)
                ry1 = ry0 + int(zh * fimg.height)
                d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, outline=BLUE, width=5)

        elif kind == "fig_bullets":
            fimg = fit_image(Image.open(convert_pdf_fig(s["fig"])).convert("RGB"), 1020, CH - 20)
            im.paste(fimg, (CONTENT_X + (1020 - fimg.width) // 2, CONTENT_Y + (CH - fimg.height) // 2))
            bx0, bw0 = 1105, 755
            d.rounded_rectangle([bx0, CONTENT_Y + 10, bx0 + bw0, CONTENT_Y + CH - 10], radius=12, fill=CARD_BG, outline=BORDER, width=2)
            bullets = s.get("bullets", [])
            vis_n = len(bullets) if n_sents <= 1 else min(len(bullets), max(1, int(np.ceil((sent_idx + 1) / float(n_sents) * len(bullets)))))
            yy = CONTENT_Y + 46
            for bi, btxt in enumerate(bullets[:vis_n]):
                lines = wrap_text(d, btxt, get_font(24, False), bw0 - 65)
                d.ellipse([bx0 + 22, yy + 8, bx0 + 36, yy + 22], fill=BLUE if bi < vis_n - 1 else TEAL)
                for ln in lines:
                    d.text((bx0 + 50, yy), ln, font=get_font(24, False), fill=INK)
                    yy += 36
                yy += 26

        elif kind == "table":
            colw = [405, 110, 128, 128, 128, 128, 128, 135]
            y = CONTENT_Y + 6
            for hdr, rows in [(T50_HDR, T50), (T45_HDR, T45)]:
                for r, row in enumerate([hdr] + rows):
                    x = CONTENT_X
                    is_ours = row[0].startswith("Ours")
                    bg = ACC if r == 0 else ((230, 245, 240) if is_ours else (WHITE if r % 2 == 1 else CARD_BG))
                    d.rectangle([x, y, x + sum(colw), y + 46], fill=bg, outline=BORDER, width=1)
                    for c, v in enumerate(row):
                        fc = TEAL if (is_ours and c >= 2) else INK
                        d.text((x + 12, y + 23), v, font=get_font(21, r == 0 or is_ours), fill=fc, anchor="lm")
                        x += colw[c]
                    y += 46
                y += 24
            sx = CONTENT_X + sum(colw) + 25
            sw = CW - sum(colw) - 25
            d.rounded_rectangle([sx, CONTENT_Y + 6, sx + sw, CONTENT_Y + CH - 14], radius=12, fill=CARD_BG, outline=BORDER, width=2)
            d.rounded_rectangle([sx, CONTENT_Y + 6, sx + sw, CONTENT_Y + 58], radius=12, fill=ACC, outline=BORDER, width=2)
            d.text((sx + sw // 2, CONTENT_Y + 32), "Key Benchmark Takeaways", font=get_font(23, True), fill=INK, anchor="mm")
            d.multiline_text(
                (sx + 22, CONTENT_Y + 84),
                "Online Causal Regime:\n"
                "• Ranks 1st on ALL 6 metrics\n"
                "  on CholecT50 & CholecT45\n"
                "• T50: +2.8 I, +5.1 V, +3.8 IVT\n"
                "  over DiffTriplet-RDV\n"
                "• T45: +4.8 I, +7.1 V, +6.1 IVT\n"
                "  over TDN (33.3–45.0 FPS)\n\n"
                "Offline Whole-Video Regime:\n"
                "• New highs on I (96.1 / 96.6),\n"
                "  V (72.1 / 73.3), T (53.8 / 53.6),\n"
                "  IV (46.6 T50), IT (49.1 T45)\n\n"
                "Candid Triplet Gap:\n"
                "• Compact Tiny 2-BB IVT:\n"
                "  40.4 vs. 42.5 (T50 Graph)\n"
                "  41.7 vs. 42.6 (T45 MoE-Ens)",
                font=get_font(20, False), fill=INK, spacing=7,
            )

        elif kind == "end":
            d.rounded_rectangle([CONTENT_X, CONTENT_Y + 12, CONTENT_X + CW, CONTENT_Y + CH - 16], radius=14, fill=CARD_BG, outline=BORDER, width=2)
            yy = CONTENT_Y + 54
            for bi, btxt in enumerate(s.get("bullets", [])):
                col = RED if bi == 0 else TEAL
                d.rounded_rectangle([CONTENT_X + 34, yy - 4, CONTENT_X + CW - 34, yy + 112], radius=10, fill=WHITE, outline=BORDER, width=2)
                d.rectangle([CONTENT_X + 34, yy - 4, CONTENT_X + 46, yy + 112], fill=col)
                lines = wrap_text(d, btxt, get_font(28, True), CW - 130)
                ty = yy + (108 - 38 * len(lines)) // 2
                for ln in lines:
                    d.text((CONTENT_X + 70, ty), ln, font=get_font(28, bi > 0), fill=INK)
                    ty += 38
                yy += 136
            d.rounded_rectangle([CONTENT_X + 34, CONTENT_Y + CH - 122, CONTENT_X + CW - 34, CONTENT_Y + CH - 38], radius=10, fill=ACC, outline=BORDER, width=2)
            d.text((W // 2, CONTENT_Y + CH - 80), f"Reproducible Code, Simulator & JSON Benchmarks:  {GITHUB}", font=get_font(26, True), fill=BLUE, anchor="mm")

    if subtitle:
        lines = wrap_text(d, subtitle, get_font(30, False), 1720)
        bh = 40 * len(lines) + 20
        by0 = H - 18 - bh
        d.rounded_rectangle([70, by0, W - 70, H - 14], radius=10, fill=(24, 34, 46))
        for k, ln in enumerate(lines):
            d.text((W // 2, by0 + 28 + 40 * k), ln, font=get_font(30, False), fill=WHITE, anchor="mm")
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
        # Always save clean preview PNG in frames/
        render_slide_frame(idx, s, subtitle=None).save(FRAMES / f"slide_{idx + 1:02d}.png")

        sl = prs.slides.add_slide(prs.slide_layouts[6])
        kind = s.get("kind", "bullets")

        if kind == "title":
            _add_rect(sl, 0, 0, W, H, (244, 249, 254), None)
            _add_rect(sl, 130, 150, W - 260, 730, WHITE, BORDER)
            _add_rect(sl, 130, 150, W - 260, 190, ACC, BORDER)
            _add_tb(sl, 150, 195, W - 300, 110, s["title"], 40, True, INK, True)
            _add_tb(sl, 150, 390, W - 300, 80, s["sub"], 22, True, BLUE, True)
            _add_tb(sl, 150, 535, W - 300, 55, AUTHORS, 16, True, INK, True)
            _add_tb(sl, 150, 600, W - 300, 55, AFFIL, 12, False, MUTED, True)
            _add_rect(sl, 540, 695, W - 1080, 66, ACC, BORDER)
            _add_tb(sl, 540, 710, W - 1080, 45, "Submitted to Information Fusion (Elsevier)", 14, True, INK, True)
            _add_tb(sl, 150, 795, W - 300, 45, f"Open-Source Code & Benchmarks: {GITHUB}", 11, False, MUTED, True)
        else:
            _add_rect(sl, 0, 0, W, BAR_H, ACC, BORDER)
            _add_tb(sl, 55, 24, 1660, 70, s["title"], 21, True, INK, False)
            _add_rect(sl, W - 170, 28, 120, 54, WHITE, BORDER)
            _add_tb(sl, W - 170, 38, 120, 40, f"{idx + 1} / {total_slides}", 12, True, INK, True)

            if kind == "clip":
                mp4_p = CLIPS_DIR / f"{s['clip']}.mp4"
                poster_p = CLIPS_DIR / f"{s['clip']}_poster.png"
                if mp4_p.exists() and poster_p.exists():
                    sl.shapes.add_movie(
                        str(mp4_p),
                        px(CONTENT_X), px(CONTENT_Y),
                        px(CW), px(CH),
                        poster_frame_image=str(poster_p),
                        mime_type="video/mp4",
                    )
            elif kind == "fig_focus":
                fp = convert_pdf_fig(s["fig"])
                im_raw = Image.open(fp)
                fimg = fit_image(im_raw, CW, CH)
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
                _add_rect(sl, 1105, CONTENT_Y + 10, 755, CH - 20, CARD_BG, BORDER)
                b_str = "\n\n".join("• " + b for b in s.get("bullets", []))
                _add_tb(sl, 1130, CONTENT_Y + 40, 705, CH - 80, b_str, 14, False, INK, False)
            elif kind == "table":
                colw = [405, 110, 128, 128, 128, 128, 128, 135]
                y = CONTENT_Y + 6
                for hdr, rows in [(T50_HDR, T50), (T45_HDR, T45)]:
                    data = [hdr] + rows
                    tbl = sl.shapes.add_table(len(data), len(hdr), px(CONTENT_X), px(y), px(sum(colw)), px(46 * len(data))).table
                    for c, cw in enumerate(colw):
                        tbl.columns[c].width = px(cw)
                    for rr, row in enumerate(data):
                        is_ours = row[0].startswith("Ours")
                        bg = ACC if rr == 0 else ((230, 245, 240) if is_ours else WHITE)
                        for c, v in enumerate(row):
                            cell = tbl.cell(rr, c)
                            cell.text = v
                            cell.fill.solid()
                            cell.fill.fore_color.rgb = RGBColor(*bg)
                            p = cell.text_frame.paragraphs[0]
                            p.font.name = "Segoe UI"
                            p.font.size = Pt(10.5)
                            p.font.bold = rr == 0 or is_ours
                            p.font.color.rgb = RGBColor(*(TEAL if (is_ours and c >= 2) else INK))
                    y += 46 * len(data) + 24
                sx = CONTENT_X + sum(colw) + 25
                sw = CW - sum(colw) - 25
                _add_rect(sl, sx, CONTENT_Y + 6, sw, CH - 20, CARD_BG, BORDER)
                _add_tb(
                    sl, sx + 16, CONTENT_Y + 24, sw - 32, CH - 50,
                    "Key Takeaways\n\n"
                    "• Online: 1st on all 6 metrics (CholecT50 & CholecT45)\n"
                    "• Offline: New highs on I (96.1/96.6), V (72.1/73.3), T (53.8/53.6)\n"
                    "• Candid IVT gap: 40.4 vs 42.5 (T50), 41.7 vs 42.6 (T45 MoE-Ens)",
                    12.5, False, INK, False,
                )
            elif kind == "end":
                _add_rect(sl, CONTENT_X, CONTENT_Y + 12, CW, CH - 28, CARD_BG, BORDER)
                b_str = "\n\n".join("• " + b for b in s.get("bullets", []))
                _add_tb(sl, CONTENT_X + 40, CONTENT_Y + 45, CW - 80, CH - 180, b_str, 16, False, INK, False)
                _add_rect(sl, CONTENT_X + 40, CONTENT_Y + CH - 115, CW - 80, 74, ACC, BORDER)
                _add_tb(sl, CONTENT_X + 40, CONTENT_Y + CH - 102, CW - 80, 50, f"Code & Benchmarks: {GITHUB}", 14, True, BLUE, True)

        sl.notes_slide.notes_text_frame.text = f"{s['title']}\n\n{s['narr']}"

    out_p = HERE / "slides.pptx"
    prs.save(str(out_p))
    print(f"[OK] Saved {out_p} ({len(SLIDES)} slides, size={out_p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    build_pptx()
