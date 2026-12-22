"""Build the double-anonymized ESWA supplementary video (~6 min, 1920x1080, H.264, silent).

Reuses the dynamic result clips in submission/clips/ (sequences a PDF cannot show) and adds
anonymous title / section / closing cards. No author names, affiliations, emails or URLs.
Output: eswa_submission/09_Supplementary_Video_anonymized.mp4
"""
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
OUT = HERE / "build" / "09_Supplementary_Video_anonymized.mp4"  # copied into eswa_submission/ by build_eswa_package.py
W, H, FPS = 1920, 1080, 25
BG, INK, MUTED, ACC = (250, 250, 248), (31, 42, 54), (86, 96, 107), (63, 110, 122)

SEQ = [
    ("clip01_problem_entanglement", "S1  Entangled camera and instrument motion in live surgery",
     "Raw RAFT flow on CholecT50: camera ego-motion dominates the apparent instrument motion."),
    ("clip02_20hz_vs_1s_stabilization", "S2  20-Hz MAF-Track chaining vs. 1-s warps (StereoMIS)",
     "Trajectories drawn progressively against ground truth; 1-s homographies break down."),
    ("clip03_organ_drift_boundary", "S3  Low-speed organ-drift boundary (simulator sweep)",
     "As tissue drift approaches camera speed, the static-background assumption fails."),
    ("clip04_simtraj_6patterns", "S4  SimTraj-Bench: six surgical motion patterns",
     "Camera-frame vs. stabilized instrument paths for each action class."),
    ("clip05_motion_drop_blur", "S5  Cross-architecture motion drop and blur audit",
     "Recognition accuracy falls in high-motion quintiles for every backbone."),
    ("clip06_six_routes_and_hazard", "S6  Six 1-fps routes and the 5.32x transition hazard",
     "Label flips surge from Q1 to Q5, motivating hazard-aware score fusion."),
    ("clip07_vid02_45s_timeline", "S7  45-s clinical high-motion timeline (CholecT50 VID02)",
     "Single-frame, motion-discounted EMA and MAF score traces over time."),
    ("clip08_clinical_triplet_gallery", "S8  High-motion clinical action-triplet sequences",
     "Frame pairs, optical flow and live class probabilities."),
    ("clip09_ablation_and_sota", "S9  Equal-budget diversity, neural heads and calibration",
     "Ablations and comparison with recent state-of-the-art methods."),
]
TITLE = "Ego-Motion Decoupling Boundaries and Dual-Regime Temporal\nFiltering for Surgical Video Action Recognition"


def font(sz, bold=False):
    for n in (["arialbd.ttf", "segoeuib.ttf"] if bold else ["arial.ttf", "segoeui.ttf"]):
        try:
            return ImageFont.truetype(n, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def card(lines):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 10], fill=ACC)
    y = H // 2 - sum(s for _, s, _, _ in lines) // 2 - 20
    for txt, sz, bold, col in lines:
        for ln in txt.split("\n"):
            f = font(sz, bold)
            w = d.textlength(ln, font=f)
            d.text(((W - w) / 2, y), ln, font=f, fill=col)
            y += int(sz * 1.35)
        y += 18
    return np.asarray(im)


def framed(frame, head, sub):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 6], fill=ACC)
    d.text((60, 40), head, font=font(40, True), fill=INK)
    d.text((60, 100), sub, font=font(26), fill=MUTED)
    fh, fw = frame.shape[:2]
    s = min((W - 120) / fw, (H - 200) / fh)
    fr = cv2.resize(frame, (int(fw * s), int(fh * s)), interpolation=cv2.INTER_AREA)
    x0, y0 = (W - fr.shape[1]) // 2, 160 + (H - 180 - fr.shape[0]) // 2
    a = np.array(im)
    a[y0:y0 + fr.shape[0], x0:x0 + fr.shape[1]] = fr
    return a


def main():
    OUT.parent.mkdir(exist_ok=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    put = lambda a, n=1: [p.stdin.write(a.tobytes()) for _ in range(n)]
    put(card([(TITLE, 54, True, INK), ("Supplementary Video: dynamic result sequences", 32, False, ACC),
              ("Anonymized for double-blind review", 24, False, MUTED)]), FPS * 6)
    n = FPS * 6
    for name, head, sub in SEQ:
        put(card([(head, 46, True, INK), (sub, 28, False, MUTED)]), FPS * 3)
        cap = cv2.VideoCapture(str(HERE / "clips" / f"{name}.mp4"))
        k = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            put(framed(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), head, sub)); k += 1
        n += FPS * 3 + k
        print(name, k, "frames", flush=True)
    put(card([("Summary", 50, True, INK),
              ("Fast camera motion: 20-Hz MAF-Track chaining stabilizes instrument trajectories.", 30, False, INK),
              ("1-fps clinical labels: hazard-aware multi-backbone score fusion (MAF).", 30, False, INK),
              ("Code, simulator and benchmarks will be released upon acceptance.", 26, False, MUTED)]), FPS * 8)
    n += FPS * 8
    p.stdin.close(); p.wait()
    print(f"Wrote {OUT}  {n / FPS:.1f}s  {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
