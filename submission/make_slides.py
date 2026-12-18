"""Build slides.pptx and matching 1920x1080 slide PNGs (frames/) from content.py."""
import os, sys
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from content import *

ROOT = os.path.dirname(HERE)
FIGSRC = os.path.join(ROOT, "paper", "figs")
FIGS = os.path.join(HERE, "figs"); FRAMES = os.path.join(HERE, "frames")
os.makedirs(FIGS, exist_ok=True); os.makedirs(FRAMES, exist_ok=True)
INK = (0x26, 0x35, 0x47); ACC = (0xDC, 0xEA, 0xF7); W, H = 1920, 1080

def convert(name):
    out = os.path.join(FIGS, name)
    if not os.path.exists(out):
        d = pymupdf.open(os.path.join(FIGSRC, name.replace(".png", ".pdf")))
        d[0].get_pixmap(dpi=200).save(out)
    return out

def font(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"), sz)

def fit(img, bw, bh):
    s = min(bw / img.width, bh / img.height)
    return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)

# layout in pixels (shared by PIL frames and pptx)
BAR = 130; FOOT = 1010
def figboxes(s):
    if s.get("fig2"):
        return [(60, 160, 890, 820), (970, 160, 890, 820)]
    if s.get("fig"):
        return [(60, 160, 1800, 830)]
    return []

def table_rows():
    return [("CholecT50", T50_HDR, T50), ("CholecT45", T45_HDR, T45)]

COLW = [440, 120, 150, 150, 150, 150, 150, 150]

def render_png(i, s, subtitle=None):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    if s.get("kind") == "title":
        d.rectangle([0, 0, W, H], fill=ACC)
        d.text((W // 2, 330), s["title"], font=font(96, True), fill=INK, anchor="mm")
        d.multiline_text((W // 2, 500), s["sub"], font=font(44), fill=INK, anchor="mm", align="center", spacing=14)
        d.text((W // 2, 680), AUTHORS, font=font(36, True), fill=INK, anchor="mm")
        d.text((W // 2, 740), AFFIL, font=font(26), fill=INK, anchor="mm")
        d.text((W // 2, 800), "Target journal: Information Fusion", font=font(26), fill=INK, anchor="mm")
    else:
        d.rectangle([0, 0, W, BAR], fill=ACC)
        d.text((60, BAR // 2), s["title"], font=font(56, True), fill=INK, anchor="lm")
        for name, box in zip([s.get("fig"), s.get("fig2")], figboxes(s)):
            if name:
                f = fit(Image.open(convert(name)).convert("RGB"), box[2], box[3])
                im.paste(f, (box[0] + (box[2] - f.width) // 2, box[1] + (box[3] - f.height) // 2))
        if s.get("kind") == "table":
            y = 160
            for lab, hdr, rows in table_rows():
                for r, row in enumerate([hdr] + rows):
                    x = 60; ours = row[0].startswith("Ours")
                    if r == 0: d.rectangle([60, y, 60 + sum(COLW), y + 44], fill=ACC)
                    for c, v in enumerate(row):
                        d.text((x + 10, y + 22), v, font=font(24 if c else 26, r == 0 or ours), fill=INK, anchor="lm")
                        x += COLW[c]
                    y += 44
                y += 26
            d.text((1700, 300), "Online:", font=font(28, True), fill=INK, anchor="mm")
            d.multiline_text((1720, 470), "best on all\n6 metrics\n(T50 & T45)\n\nOffline IVT:\n40.4 < 42.5 (T50)\n41.7 < 42.6 (T45)",
                             font=font(26), fill=INK, anchor="mm", align="center", spacing=10)
        y = 190
        for b in s.get("bullets", []):
            sub = b.startswith("  ")
            d.text((140 if sub else 80, y), ("- " if sub else "\u2022 ") + b.strip(), font=font(34 if sub else 40), fill=INK)
            y += 100 if not sub else 80
        if s.get("kind") == "end":
            d.text((80, y + 40), "Code: " + GITHUB, font=font(36, True), fill=INK)
        d.text((W - 60, 1050), f"{i + 1}", font=font(24), fill=INK, anchor="rm")
    if subtitle:
        lines = wrap(d, subtitle, font(36), 1700)
        hh = 50 * len(lines) + 20
        d.rectangle([80, FOOT - hh + 40, W - 80, FOOT + 40], fill=(20, 28, 38))
        for k, ln in enumerate(lines):
            d.text((W // 2, FOOT - hh + 65 + 50 * k), ln, font=font(36), fill="white", anchor="mm")
    return im

def wrap(d, text, f, maxw):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > maxw and cur: out.append(cur); cur = w
        else: cur = t
    return out + [cur]

def px(v): return Emu(int(v * 12192000 / W))

def build_pptx():
    prs = Presentation(); prs.slide_width = Emu(12192000); prs.slide_height = Emu(6858000)
    for i, s in enumerate(SLIDES):
        sl = prs.slides.add_slide(prs.slide_layouts[6])
        def box(x, y, w, h, text, sz, bold=False, center=False):
            tb = sl.shapes.add_textbox(px(x), px(y), px(w), px(h)); tf = tb.text_frame; tf.word_wrap = True
            for k, line in enumerate(text.split("\n")):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.text = line; p.font.size = Pt(sz); p.font.bold = bold; p.font.color.rgb = RGBColor(*INK)
                if center: p.alignment = 2
            return tb
        if s.get("kind") == "title":
            r = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
            r.fill.solid(); r.fill.fore_color.rgb = RGBColor(*ACC); r.line.fill.background()
            box(0, 250, W, 150, s["title"], 48, True, True)
            box(0, 420, W, 160, s["sub"], 22, False, True)
            box(0, 650, W, 60, AUTHORS, 18, True, True)
            box(0, 720, W, 100, AFFIL + "\nTarget journal: Information Fusion", 13, False, True)
        else:
            r = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, px(BAR))
            r.fill.solid(); r.fill.fore_color.rgb = RGBColor(*ACC); r.line.fill.background()
            box(50, 25, 1800, 90, s["title"], 28, True)
            for name, b in zip([s.get("fig"), s.get("fig2")], figboxes(s)):
                if name:
                    im = Image.open(convert(name)); f = fit(im, b[2], b[3])
                    sl.shapes.add_picture(convert(name), px(b[0] + (b[2] - f.width) // 2), px(b[1] + (b[3] - f.height) // 2), px(f.width), px(f.height))
            if s.get("kind") == "table":
                y = 160
                for lab, hdr, rows in table_rows():
                    data = [hdr] + rows
                    t = sl.shapes.add_table(len(data), len(hdr), px(60), px(y), px(sum(COLW)), px(44 * len(data))).table
                    for c, cw in enumerate(COLW): t.columns[c].width = px(cw)
                    for rr, row in enumerate(data):
                        for c, v in enumerate(row):
                            cell = t.cell(rr, c); cell.text = v
                            cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(*(ACC if rr == 0 else (255, 255, 255)))
                            p = cell.text_frame.paragraphs[0]; p.font.size = Pt(11); p.font.color.rgb = RGBColor(*INK)
                            p.font.bold = rr == 0 or row[0].startswith("Ours")
                    y += 44 * len(data) + 26
                box(1590, 260, 300, 400, "Online: best on all 6 metrics (T50 & T45)\n\nOffline IVT:\n40.4 < 42.5 (T50)\n41.7 < 42.6 (T45)", 14, False, True)
            text = "\n".join(("    - " if b.startswith("  ") else "\u2022 ") + b.strip() for b in s.get("bullets", []))
            if s.get("kind") == "end": text += "\n\nCode: " + GITHUB
            if text: box(70, 180, 1780, 800, text, 20)
        sl.notes_slide.notes_text_frame.text = s["narr"]
    prs.save(os.path.join(HERE, "slides.pptx"))

if __name__ == "__main__":
    build_pptx()
    for i, s in enumerate(SLIDES):
        render_png(i, s).save(os.path.join(FRAMES, f"slide_{i + 1:02d}.png"))
    print("slides:", len(SLIDES))
