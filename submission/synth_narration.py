"""Synthesize per-sentence English narration using neural TTS (edge-tts) with SAPI fallback, and write timing manifest + narration.md."""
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
RATE = os.environ.get("EDGE_RATE", "+4%")
GAP_SENT = 0.22
GAP_SLIDE_END = 0.34


def wav_dur(p: Path) -> float:
    with wave.open(str(p)) as w:
        return w.getnframes() / float(w.getframerate())


async def synth_edge(items: list[tuple[str, Path]]):
    import edge_tts

    sem = asyncio.Semaphore(4)

    async def one(text: str, mp3_p: Path):
        async with sem:
            for attempt in range(3):
                try:
                    c = edge_tts.Communicate(text, VOICE, rate=RATE)
                    await asyncio.wait_for(c.save(str(mp3_p)), timeout=25.0)
                    if mp3_p.exists() and mp3_p.stat().st_size > 200:
                        return
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.0)

    await asyncio.gather(*(one(t, p) for t, p in items))


def synth_sapi(items: list[tuple[str, Path]]):
    ps = [
        "Add-Type -AssemblyName System.Speech",
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "$s.SelectVoice('Microsoft David Desktop')",
        "$s.Rate=0",
    ]
    for text, wav_p in items:
        esc = text.replace("'", "''")
        ps.append(f"$s.SetOutputToWaveFile('{wav_p}')")
        ps.append(f"$s.Speak('{esc}')")
    ps.append("$s.Dispose()")
    scr = BUILD / "tts_fallback.ps1"
    scr.write_text("\n".join(ps), encoding="utf-8-sig")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(scr)], check=True)


def main():
    raw_Jobs = []
    manifest = []
    for idx, sl in enumerate(SLIDES):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sl["narr"].strip()) if s.strip()]
        sl_entry = {"index": idx, "id": sl["id"], "title": sl["title"], "kind": sl["kind"], "clip": sl.get("clip"), "sentences": []}
        for k, sent in enumerate(sents):
            mp3_p = AUDIO_DIR / f"s{idx:02d}_{k:02d}.mp3"
            wav_p = AUDIO_DIR / f"s{idx:02d}_{k:02d}_pad.wav"
            raw_Jobs.append((sent, mp3_p, wav_p, k == len(sents) - 1))
            sl_entry["sentences"].append({"k": k, "text": sent, "wav": str(wav_p)})
        manifest.append(sl_entry)

    used_engine = "edge-tts"
    try:
        asyncio.run(synth_edge([(t, mp3) for t, mp3, _, _ in raw_Jobs]))
        for _, mp3_p, wav_p, is_last in raw_Jobs:
            pad = GAP_SLIDE_END if is_last else GAP_SENT
            subprocess.run(
                [FF, "-y", "-loglevel", "error", "-i", str(mp3_p), "-af", f"apad=pad_dur={pad:.3f}", "-ar", "24000", "-ac", "1", str(wav_p)],
                check=True,
            )
    except Exception as e:
        print("edge-tts failed, falling back to SAPI:", e)
        used_engine = "sapi"
        raw_wavs = [(t, AUDIO_DIR / f"raw_{n:03d}.wav") for n, (t, _, _, _) in enumerate(raw_Jobs)]
        synth_sapi(raw_wavs)
        for (_, rwav), (_, _, wav_p, is_last) in zip(raw_wavs, raw_Jobs):
            pad = GAP_SLIDE_END if is_last else GAP_SENT
            subprocess.run(
                [FF, "-y", "-loglevel", "error", "-i", str(rwav), "-af", f"apad=pad_dur={pad:.3f}", "-ar", "24000", "-ac", "1", str(wav_p)],
                check=True,
            )

    total_s = 0.0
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
        wcnt = len(sl["narr"].split())
        total_words += wcnt
        md_lines.append(f"## Slide {sl_entry['index']+1}: {sl['title']} ({sdur:.1f} s)")
        md_lines.append("")
        md_lines.append(sl["narr"])
        md_lines.append("")

    out_manifest = {"engine": used_engine, "voice": VOICE, "rate": RATE, "total_seconds": round(total_s, 2), "total_words": total_words, "slides": manifest}
    (BUILD / "manifest.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    (HERE / "narration.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Engine={used_engine} | Words={total_words} | Total duration={total_s:.1f}s ({int(total_s//60)}m {total_s%60:04.1f}s)")
    for s in manifest:
        print(f"  Slide {s['index']+1:02d} [{s['kind']:11s}] {s['duration']:5.1f}s | {s['title']}")


if __name__ == "__main__":
    main()
