"""Synthesize per-sentence English narration using neural TTS (edge-tts) with exact 3.0s fixed duration for non-video slides."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from content import FULL_TITLE, SLIDES

FF = imageio_ffmpeg.get_ffmpeg_exe()
BUILD = HERE / "build"
AUDIO_DIR = BUILD / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

VOICE = os.environ.get("EDGE_VOICE", "en-US-AndrewNeural")
RATE_CLIP = os.environ.get("EDGE_RATE", "+0%")
RATE_STATIC = "+8%"   # slightly brisk so 3.0s non-video slides finish cleanly before 3.0s
GAP_SENT = 0.28
GAP_SLIDE_END = 0.45


def wav_dur(p: Path) -> float:
    with wave.open(str(p)) as w:
        return w.getnframes() / float(w.getframerate())


async def synth_edge(items: list[tuple[str, Path, str]]):
    import edge_tts

    sem = asyncio.Semaphore(4)

    async def one(text: str, mp3_p: Path, rate: str):
        async with sem:
            for attempt in range(3):
                try:
                    c = edge_tts.Communicate(text, VOICE, rate=rate)
                    await asyncio.wait_for(c.save(str(mp3_p)), timeout=25.0)
                    if mp3_p.exists() and mp3_p.stat().st_size > 200:
                        return
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.0)

    await asyncio.gather(*(one(t, p, r) for t, p, r in items))


def main():
    jobs = []
    manifest = []
    for idx, sl in enumerate(SLIDES):
        fixed = sl.get("fixed_duration")
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sl["narr"].strip()) if s.strip()]
        if fixed is not None:
            # Keep fixed 3.0s non-video slides as a single clean segment
            sents = [sl["narr"].strip()]
        sl_entry = {
            "index": idx, "id": sl["id"], "title": sl["title"],
            "kind": sl["kind"], "clip": sl.get("clip"),
            "fixed_duration": fixed, "sentences": [],
        }
        for k, sent in enumerate(sents):
            mp3_p = AUDIO_DIR / f"s{idx:02d}_{k:02d}.mp3"
            wav_p = AUDIO_DIR / f"s{idx:02d}_{k:02d}_pad.wav"
            rate = RATE_STATIC if fixed is not None else RATE_CLIP
            jobs.append((sent, mp3_p, wav_p, k == len(sents) - 1, fixed, rate))
            sl_entry["sentences"].append({"k": k, "text": sent, "wav": str(wav_p)})
        manifest.append(sl_entry)

    asyncio.run(synth_edge([(t, mp3, r) for t, mp3, _, _, _, r in jobs]))

    for _, mp3_p, wav_p, is_last, fixed, _ in jobs:
        raw_wav = mp3_p.with_suffix(".raw.wav")
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(mp3_p), "-ar", "24000", "-ac", "1", str(raw_wav)], check=True)
        rd = wav_dur(raw_wav)
        if fixed is not None:
            # Fit cleanly within exact fixed_duration (3.000s): gentle atempo if >2.85s, then pad/trim to exact 3.000s
            af = "apad"
            if rd > fixed - 0.15:
                spd = min(1.45, rd / (fixed - 0.15))
                af = f"atempo={spd:.4f},apad"
            subprocess.run(
                [FF, "-y", "-loglevel", "error", "-i", str(raw_wav), "-af", af, "-t", f"{fixed:.4f}", "-ar", "24000", "-ac", "1", str(wav_p)],
                check=True,
            )
        else:
            pad = GAP_SLIDE_END if is_last else GAP_SENT
            subprocess.run(
                [FF, "-y", "-loglevel", "error", "-i", str(raw_wav), "-af", f"apad=pad_dur={pad:.3f}", "-ar", "24000", "-ac", "1", str(wav_p)],
                check=True,
            )

    total_s = 0.0
    video_s = 0.0
    static_s = 0.0
    total_words = 0
    md_lines = [f"# Narration Script — {FULL_TITLE}", ""]
    for sl_entry, sl in zip(manifest, SLIDES):
        sdur = 0.0
        for s_item in sl_entry["sentences"]:
            d = wav_dur(Path(s_item["wav"]))
            s_item["duration"] = round(d, 4)
            sdur += d
        sl_entry["duration"] = round(sdur, 4)
        total_s += sdur
        if sl.get("kind") == "clip":
            video_s += sdur
        else:
            static_s += sdur
        wcnt = len(sl["narr"].split())
        total_words += wcnt
        md_lines.append(f"## Slide {sl_entry['index']+1}: {sl['title']} ({sdur:.1f} s)")
        md_lines.append("")
        md_lines.append(sl["narr"])
        md_lines.append("")

    out_manifest = {
        "engine": "edge-tts", "voice": VOICE, "rate": RATE_CLIP,
        "total_seconds": round(total_s, 2), "video_seconds": round(video_s, 2),
        "static_seconds": round(static_s, 2), "total_words": total_words, "slides": manifest,
    }
    (BUILD / "manifest.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    (HERE / "narration.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Total={total_s:.1f}s ({int(total_s//60)}m {total_s%60:04.1f}s) | Dynamic Video={video_s:.1f}s ({video_s/total_s*100:.1f}%) | Non-video={static_s:.1f}s")
    for s in manifest:
        print(f"  Slide {s['index']+1:02d} [{s['kind']:11s}] {s['duration']:5.2f}s | {s['title']}")


if __name__ == "__main__":
    main()
