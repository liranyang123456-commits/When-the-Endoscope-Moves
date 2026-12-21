"""Assemble 1920x1080 25-FPS dynamic submission video (video.mp4) with frame-exact audio & burned English subtitles."""
from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from clip_utils import BLUE, CH, CLIPS_DIR, CW, FPS
from content import SLIDES
from make_slides import CONTENT_X, CONTENT_Y, H, W, render_slide_frame

FF = imageio_ffmpeg.get_ffmpeg_exe()
BUILD = HERE / "build"


def build_master_wav(manifest: dict, intro_pad_s: float = 0.8, outro_pad_s: float = 2.0) -> tuple[Path, list[tuple[int, int, str, int, int]]]:
    """Concatenate all sentence WAVs at 24 kHz mono and return sample-exact frame counts at 25 FPS."""
    sr = 24000
    master_wav = BUILD / "master_audio.wav"
    pcm_chunks: list[bytes] = []
    cum_samples = 0
    prev_frames = 0
    schedule: list[tuple[int, int, str, int, int]] = []  # (slide_idx, sent_idx, subtitle, n_sents, n_frames)

    for sl_m in manifest["slides"]:
        s_idx = int(sl_m["index"])
        sents = sl_m["sentences"]
        n_sents = len(sents)
        for k, s_item in enumerate(sents):
            chunk = b""
            if s_idx == 0 and k == 0 and intro_pad_s > 0:
                n_pre = int(round(intro_pad_s * sr))
                chunk += b"\x00\x00" * n_pre
            with wave.open(s_item["wav"], "rb") as wf:
                assert wf.getframerate() == sr and wf.getnchannels() == 1 and wf.getsampwidth() == 2
                raw = wf.readframes(wf.getnframes())
                chunk += raw
            if s_idx == len(manifest["slides"]) - 1 and k == n_sents - 1 and outro_pad_s > 0:
                n_post = int(round(outro_pad_s * sr))
                chunk += b"\x00\x00" * n_post

            pcm_chunks.append(chunk)
            cum_samples += len(chunk) // 2
            target_cum_frames = int(round((cum_samples / float(sr)) * FPS))
            n_frames = max(1, target_cum_frames - prev_frames)
            prev_frames += n_frames
            schedule.append((s_idx, k, s_item["text"], n_sents, n_frames))

    with wave.open(str(master_wav), "wb") as out_w:
        out_w.setnchannels(1)
        out_w.setsampwidth(2)
        out_w.setframerate(sr)
        for ch in pcm_chunks:
            out_w.writeframes(ch)

    return master_wav, schedule


def main():
    manifest_p = BUILD / "manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError("Run synth_narration.py first to create build/manifest.json")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    master_wav, schedule = build_master_wav(manifest, intro_pad_s=0.0, outro_pad_s=0.0)
    total_frames = sum(x[4] for x in schedule)
    print(f"Assembling {total_frames} frames ({total_frames / FPS:.2f}s) at {W}x{H}@{FPS}fps...")

    raw_vid = BUILD / "video_silent.mp4"
    cmd_v = [
        FF, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "22",
        "-pix_fmt", "yuv420p", str(raw_vid),
    ]
    proc = subprocess.Popen(cmd_v, stdin=subprocess.PIPE)

    cur_clip_slide = -1
    cap: cv2.VideoCapture | None = None
    last_clip_rgb = np.full((CH, CW, 3), 255, dtype=np.uint8)
    global_f = 0

    for s_idx, k, sub_txt, n_sents, n_frames in schedule:
        s = SLIDES[s_idx]
        kind = s.get("kind", "bullets")

        if kind == "clip":
            if cur_clip_slide != s_idx:
                if cap is not None:
                    cap.release()
                mp4_p = CLIPS_DIR / f"{s['clip']}.mp4"
                cap = cv2.VideoCapture(str(mp4_p))
                cur_clip_slide = s_idx
        else:
            if cap is not None:
                cap.release()
                cap = None
            cur_clip_slide = -1

        base_pil = render_slide_frame(s_idx, s, subtitle=sub_txt, clip_rgb=last_clip_rgb if kind == "clip" else None, sent_idx=k, n_sents=n_sents, global_prog=0.0)
        base_arr = np.asarray(base_pil, dtype=np.uint8).copy()

        for _ in range(n_frames):
            if kind == "clip" and cap is not None:
                ok, fr_bgr = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, fr_bgr = cap.read()
                if ok:
                    if fr_bgr.shape[1] != CW or fr_bgr.shape[0] != CH:
                        fr_bgr = cv2.resize(fr_bgr, (CW, CH))
                    last_clip_rgb = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)
                base_arr[CONTENT_Y:CONTENT_Y + CH, CONTENT_X:CONTENT_X + CW] = last_clip_rgb

            prog_x = int(W * min(1.0, (global_f + 1) / float(total_frames)))
            base_arr[H - 6:H, :prog_x] = BLUE
            proc.stdin.write(base_arr.tobytes())
            global_f += 1

    if cap is not None:
        cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Video encode failed with code {rc}")

    import os
    out_mp4 = Path(os.environ["VIDEO_OUT"]) if os.environ.get("VIDEO_OUT") else HERE / "video.mp4"
    subprocess.run(
        [
            FF, "-y", "-loglevel", "error",
            "-i", str(raw_vid), "-i", str(master_wav),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-shortest", str(out_mp4),
        ],
        check=True,
    )
    print(f"[OK] Final video written to {out_mp4} ({total_frames / FPS:.2f}s = {int((total_frames/FPS)//60)}m {(total_frames/FPS)%60:04.1f}s, {out_mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
