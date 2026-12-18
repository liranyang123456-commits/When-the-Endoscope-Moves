"""Shared unified light-academic palette, overflow-safe drawing helpers, and FFmpeg streaming."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

FF = imageio_ffmpeg.get_ffmpeg_exe()
CLIPS_DIR = HERE / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

# Unified single-hue light academic blue-slate palette (matches paper Figs. 1-2)
WHITE = (255, 255, 255)
BG_SOFT = (247, 250, 253)     # #F7FAFD card fill
ACC = (220, 234, 247)         # #DCEAF7 light blue header/badge fill
ACC_SOFT = (234, 242, 250)    # #EAF2FA softer highlight / subtitle bar
ACC_MID = (186, 211, 235)     # #BAD3EB secondary light blue bar
BORDER = (203, 216, 230)      # #CBD8E6 subtle border
GRID = (232, 239, 246)        # chart gridlines

INK = (38, 53, 71)            # #263547 primary text
MUTED = (100, 116, 139)       # #64748B secondary text

# Restrained data-encoding tones (monochromatic blue-slate + muted rose for failure/raw only)
BLUE = (62, 116, 174)         # primary method / key metric
BLUE_LIGHT = (118, 162, 206)  # secondary / online method
TEAL = (62, 116, 174)         # unified with primary steel-blue (ours / stabilized)
SLATE_DARK = (74, 96, 122)    # ground truth / reference curve
GRAY_LINE = (176, 190, 204)   # neutral baseline bar/line
RED = (192, 116, 116)         # muted rose-coral (uncompensated / failure / drop)
RED_BG = (249, 238, 238)      # very light rose tint
ORANGE = (148, 164, 182)      # muted slate-gray (secondary baseline)
PURPLE = (118, 162, 206)      # unified soft sky-blue

CW, CH = 1800, 820            # Content canvas inside 1920x1080 slide
FPS = 25

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def get_font(sz: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (sz, bold)
    if key not in _FONT_CACHE:
        fname = "segoeuib.ttf" if bold else "segoeui.ttf"
        p = Path("C:/Windows/Fonts") / fname
        _FONT_CACHE[key] = ImageFont.truetype(str(p), sz)
    return _FONT_CACHE[key]


def fit_font(d: ImageDraw.ImageDraw, text: str, max_w: int, sz: int, bold: bool = False, min_sz: int = 12):
    cur = sz
    while cur > min_sz:
        f = get_font(cur, bold)
        if d.textlength(text, font=f) <= max_w:
            return f
        cur -= 1
    return get_font(min_sz, bold)


def draw_text_fit(
    d: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    max_w: int,
    sz: int,
    bold: bool = False,
    fill=INK,
    anchor: str = "lm",
    min_sz: int = 12,
):
    f = fit_font(d, text, max_w, sz, bold=bold, min_sz=min_sz)
    d.text(pos, text, font=f, fill=fill, anchor=anchor)
    return int(d.textlength(text, font=f))


class MP4Writer:
    """Stream RGB uint8 frames directly to H.264 MP4 via ffmpeg stdin pipe + save poster PNG."""

    def __init__(self, name: str, w: int = CW, h: int = CH, fps: int = FPS, poster_idx: int = 60):
        self.name = name
        self.w, self.h, self.fps = w, h, fps
        self.poster_idx = poster_idx
        self.mp4_path = CLIPS_DIR / f"{name}.mp4"
        self.poster_path = CLIPS_DIR / f"{name}_poster.png"
        self._idx = 0
        self._last_img: Image.Image | None = None
        cmd = [
            FF, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", str(self.mp4_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, img: Image.Image | np.ndarray):
        if isinstance(img, np.ndarray):
            arr = img
            pil_img = None
        else:
            pil_img = img
            arr = np.asarray(img, dtype=np.uint8)
        assert arr.shape == (self.h, self.w, 3), f"Expected {(self.h, self.w, 3)}, got {arr.shape}"
        self.proc.stdin.write(arr.tobytes())
        if self._idx == self.poster_idx:
            (pil_img or Image.fromarray(arr)).save(self.poster_path)
        self._last_img = pil_img if pil_img is not None else Image.fromarray(arr)
        self._idx += 1

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed on {self.name} with code {rc}")
        if not self.poster_path.exists() and self._last_img is not None:
            self._last_img.save(self.poster_path)
        print(f"[OK] {self.mp4_path.name} ({self._idx} frames, {self._idx/self.fps:.1f}s)")


def draw_card(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str = "", header_h: int = 40):
    x, y, w, h = box
    d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=BG_SOFT, outline=BORDER, width=2)
    if title:
        d.rounded_rectangle([x, y, x + w, y + header_h], radius=10, fill=ACC, outline=BORDER, width=2)
        d.rectangle([x + 2, y + header_h - 10, x + w - 2, y + header_h], fill=ACC)
        d.line([x, y + header_h, x + w, y + header_h], fill=BORDER, width=2)
        draw_text_fit(d, (x + 14, y + header_h // 2), title, max_w=w - 28, sz=19, bold=True, fill=INK, anchor="lm", min_sz=13)


def draw_badge(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg=ACC_SOFT,
    fg=INK,
    w_pad: int = 12,
    h: int = 30,
    sz: int = 16,
    max_w: int | None = None,
    fixed_w: int | None = None,
):
    avail = (fixed_w - 2 * w_pad) if fixed_w else ((max_w - 2 * w_pad) if max_w else 1600)
    f = fit_font(d, text, max(40, avail), sz, bold=True, min_sz=11)
    tw = int(d.textlength(text, font=f))
    bw = fixed_w if fixed_w is not None else min(max_w or 1800, tw + 2 * w_pad)
    d.rounded_rectangle([x, y, x + bw, y + h], radius=7, fill=bg, outline=BORDER, width=1)
    d.text((x + bw // 2, y + h // 2), text, font=f, fill=fg, anchor="mm")
    return bw


def flow_to_rgb_and_quiver(flow: np.ndarray, max_mag: float = 18.0, step: int = 24) -> np.ndarray:
    """Convert (H, W, 2) dense optical flow into a soft pastel light-toned magnitude + vector map."""
    h, w = flow.shape[:2]
    fx, fy = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=True)
    # Soft pastel optical-flow map (low saturation, bright white-blue base) for visual harmony
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = (ang / 2.0).astype(np.uint8)
    hsv[..., 1] = np.clip(mag / max(max_mag, 1e-3) * 165.0, 0, 165).astype(np.uint8)
    hsv[..., 2] = 250
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    for yy in range(step // 2, h, step):
        for xx in range(step // 2, w, step):
            dx, dy = float(fx[yy, xx]), float(fy[yy, xx])
            if np.hypot(dx, dy) > 0.7:
                p1 = (xx, yy)
                p2 = (int(np.clip(xx + dx * 1.8, 0, w - 1)), int(np.clip(yy + dy * 1.8, 0, h - 1)))
                cv2.arrowedLine(rgb, p1, p2, (38, 53, 71), 1, cv2.LINE_AA, tipLength=0.32)
    return rgb


def enhance_endoscope_rgb(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR endoscopic frame to slightly brightened, crisp RGB for presentation clarity."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    l_mix = cv2.addWeighted(l, 0.55, l2, 0.45, 4.0)
    return cv2.cvtColor(cv2.merge([l_mix, a, b]), cv2.COLOR_LAB2RGB)
