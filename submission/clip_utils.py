"""Shared rendering, optical-flow, homography, and FFmpeg streaming helpers for dynamic sequence clips."""
from __future__ import annotations

import json
import os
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

# Unified journal palette (matches paper Figure 1 & Figure 2)
INK = (38, 53, 71)          # #263547
MUTED = (95, 112, 132)
ACC = (220, 234, 247)       # #DCEAF7
ACC_DARK = (176, 205, 232)
CARD_BG = (248, 251, 254)
BORDER = (196, 214, 232)
WHITE = (255, 255, 255)
BLUE = (37, 99, 171)
TEAL = (20, 132, 118)
RED = (197, 48, 48)
ORANGE = (217, 119, 6)
PURPLE = (109, 76, 168)
GRAY_LINE = (160, 174, 192)

CW, CH = 1800, 820          # Content canvas inside 1920x1080 slide
FPS = 25

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def get_font(sz: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (sz, bold)
    if key not in _FONT_CACHE:
        fname = "segoeuib.ttf" if bold else "segoeui.ttf"
        p = Path("C:/Windows/Fonts") / fname
        _FONT_CACHE[key] = ImageFont.truetype(str(p), sz)
    return _FONT_CACHE[key]


class MP4Writer:
    """Stream RGB uint8 frames directly to H.264 MP4 via ffmpeg stdin pipe + save poster PNG."""

    def __init__(self, name: str, w: int = CW, h: int = CH, fps: int = FPS, poster_idx: int = 45):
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


def draw_card(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str = "", header_h: int = 42):
    x, y, w, h = box
    d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=CARD_BG, outline=BORDER, width=2)
    if title:
        d.rounded_rectangle([x, y, x + w, y + header_h], radius=10, fill=ACC, outline=BORDER, width=2)
        d.rectangle([x + 2, y + header_h - 10, x + w - 2, y + header_h], fill=ACC)
        d.line([x, y + header_h, x + w, y + header_h], fill=BORDER, width=2)
        d.text((x + 16, y + header_h // 2), title, font=get_font(21, True), fill=INK, anchor="lm")


def draw_badge(d: ImageDraw.ImageDraw, x: int, y: int, text: str, bg=ACC, fg=INK, w_pad: int = 14, h: int = 32, sz: int = 18):
    f = get_font(sz, True)
    tw = int(d.textlength(text, font=f))
    bw = tw + 2 * w_pad
    d.rounded_rectangle([x, y, x + bw, y + h], radius=7, fill=bg, outline=BORDER, width=1)
    d.text((x + bw // 2, y + h // 2), text, font=f, fill=fg, anchor="mm")
    return bw


def flow_to_rgb_and_quiver(flow: np.ndarray, max_mag: float = 18.0, step: int = 24) -> np.ndarray:
    """Convert (H, W, 2) dense optical flow into a bright clean white-background HSV + vector visualization."""
    h, w = flow.shape[:2]
    fx, fy = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=True)
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = (ang / 2.0).astype(np.uint8)
    hsv[..., 1] = np.clip(mag / max(max_mag, 1e-3) * 255.0, 0, 255).astype(np.uint8)
    hsv[..., 2] = 248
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
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    l_mix = cv2.addWeighted(l, 0.55, l2, 0.45, 4.0)
    return cv2.cvtColor(cv2.merge([l_mix, a, b]), cv2.COLOR_LAB2RGB)
