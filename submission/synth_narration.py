"""Cut the per-slide narration recordings into sentences and write build/manifest.json.

One recording per slide, build/audio_tako/<slide id>.wav, with the spoken text next to it in <slide id>.txt. They were
synthesized with the text-to-speech model gpt-4o-mini-tts (voice "ash"). A slide whose narration in content.py no
longer matches its .txt is reported and has to be recorded again; nothing is sent to any service from here.

The sentence boundaries are the longest pauses of the recording: n sentences -> the n-1 longest inner silences, checked
against the position expected from the character counts.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from content import FULL_TITLE, SLIDES

FF = imageio_ffmpeg.get_ffmpeg_exe()
BUILD = HERE / "build"
REC = BUILD / "audio_tako"
AUDIO_DIR = BUILD / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
ENGINE, VOICE = "gpt-4o-mini-tts", "ash"
SR = 24000
TEMPO = 1.08                  # pitch-preserving speed-up of the clip narration
TEMPO_MAX_STATIC = 1.25
GAP_SENT, GAP_SLIDE_END = 0.28, 0.45
SILENCE_DB, MIN_PAUSE = -38.0, 0.18


def sentences(sl: dict) -> list[str]:
    if sl.get("fixed_duration") is not None:
        return [sl["narr"].strip()]
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", sl["narr"].strip()) if s.strip()]


def load(path: Path, tempo: float) -> np.ndarray:
    raw = subprocess.run([FF, "-loglevel", "error", "-i", str(path), "-af", f"atempo={tempo:.4f},loudnorm=I=-18:TP=-2:LRA=11",
                          "-ar", str(SR), "-ac", "1", "-f", "s16le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16)


def pauses(x: np.ndarray) -> list[tuple[int, int]]:
    """Silent stretches [start, end) in samples (10-ms RMS below SILENCE_DB relative to full scale)."""
    h = SR // 100
    n = len(x) // h
    rms = np.sqrt((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1)) / 32768.0
    q = np.r_[False, 20 * np.log10(rms + 1e-9) < SILENCE_DB, False].astype(int)
    a, b = np.flatnonzero(np.diff(q) == 1), np.flatnonzero(np.diff(q) == -1)
    return [(int(s * h), int(e * h)) for s, e in zip(a, b) if (e - s) * h >= MIN_PAUSE * SR or s == 0 or e == n]


def trim(x: np.ndarray, keep: float = 0.06) -> np.ndarray:
    p, k = pauses(x), int(keep * SR)
    lo = max(0, p[0][1] - k) if p and p[0][0] == 0 else 0
    hi = min(len(x), p[-1][0] + 2 * k) if p and p[-1][1] >= len(x) - SR // 50 else len(x)
    return x[lo:hi]


def split(x: np.ndarray, sents: list[str], name: str) -> list[np.ndarray]:
    if len(sents) == 1:
        return [x]
    inner = [p for p in pauses(x) if p[0] > 0 and p[1] < len(x)]
    assert len(inner) >= len(sents) - 1, f"{name}: too few pauses"
    cut = sorted(sorted(inner, key=lambda p: p[0] - p[1])[: len(sents) - 1])
    exp = np.cumsum([len(s) for s in sents])[:-1] / sum(map(len, sents))
    got = np.array([(a + b) / 2 / len(x) for a, b in cut])
    if np.abs(got - exp).max() > 0.09:
        # a long pause inside a sentence: choose the boundary set that best trades pause length against position
        cut = []
        for e in exp:
            cand = [p for p in inner if abs((p[0] + p[1]) / 2 / len(x) - e) < 0.09 and p not in cut]
            assert cand, f"{name}: no pause near {e:.2f}"
            cut.append(max(cand, key=lambda p: (p[1] - p[0]) / SR - 2.0 * abs((p[0] + p[1]) / 2 / len(x) - e)))
        got = np.array([(a + b) / 2 / len(x) for a, b in cut])
        print(f"  {name}: boundaries placed by position, off by {np.abs(got - exp).max():.3f}")
    mid = [0] + [(a + b) // 2 for a, b in cut] + [len(x)]
    out = [trim(x[a:b]) for a, b in zip(mid[:-1], mid[1:])]
    rate = np.array([len(s) / (len(o) / SR) for s, o in zip(sents, out)])
    print(f"  {name}: pauses {[round((b - a) / SR, 2) for a, b in cut]} s, characters per second {rate.round(1).tolist()}")
    return out


def main() -> int:
    stale = []
    for sl in SLIDES:
        wav, txt = REC / f"{sl['id']}.wav", REC / f"{sl['id']}.txt"
        if not wav.exists() or not txt.exists() or txt.read_text(encoding="utf-8").strip() != sl["narr"].strip():
            stale.append(sl)
    if stale:
        print("[narration] to record (audio_tako/<id>.wav and .txt):")
        for sl in stale:
            print(f"  {sl['id']}: {sl['narr']}")
        if "--partial" not in sys.argv:
            return 1

    manifest, md = [], [f"# Narration Script — {FULL_TITLE}", ""]
    for idx, sl in enumerate(SLIDES):
        fixed, sents = sl.get("fixed_duration"), sentences(sl)
        entry = {"index": idx, "id": sl["id"], "title": sl["title"], "kind": sl["kind"], "clip": sl.get("clip"),
                 "fixed_duration": fixed, "sentences": []}
        rec = REC / f"{sl['id']}.wav"
        if not rec.exists():
            continue
        if fixed is not None:
            x = trim(load(rec, 1.0))
            room = fixed - 0.2
            if len(x) / SR > room:
                tempo = len(x) / SR / room
                assert tempo <= TEMPO_MAX_STATIC, f"{sl['id']}: {len(x) / SR:.2f} s of speech does not fit into {fixed} s"
                x = trim(load(rec, tempo))
            assert len(x) <= fixed * SR
            parts = [np.r_[x, np.zeros(int(round(fixed * SR)) - len(x), np.int16)]]
        else:
            parts = split(trim(load(rec, TEMPO)), sents, sl["id"])
            parts = [np.r_[p, np.zeros(int((GAP_SLIDE_END if k == len(parts) - 1 else GAP_SENT) * SR), np.int16)]
                     for k, p in enumerate(parts)]
        for k, (s, p) in enumerate(zip(sents, parts)):
            out = AUDIO_DIR / f"s{idx:02d}_{k:02d}_pad.wav"
            with wave.open(str(out), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
                w.writeframes(p.astype(np.int16).tobytes())
            entry["sentences"].append({"k": k, "text": s, "wav": str(out), "duration": round(len(p) / SR, 4)})
        entry["duration"] = round(sum(s["duration"] for s in entry["sentences"]), 4)
        manifest.append(entry)
        md += [f"## Slide {idx + 1}: {sl['title']} ({entry['duration']:.1f} s)", "", sl["narr"], ""]

    total = sum(e["duration"] for e in manifest)
    clip_s = sum(e["duration"] for e in manifest if e["kind"] == "clip")
    (BUILD / "manifest.json").write_text(json.dumps(
        {"engine": ENGINE, "voice": VOICE, "tempo": TEMPO, "total_seconds": round(total, 2), "video_seconds": round(clip_s, 2),
         "static_seconds": round(total - clip_s, 2), "total_words": sum(len(s["narr"].split()) for s in SLIDES),
         "slides": manifest}, indent=2), encoding="utf-8")
    (HERE / "narration.md").write_text("\n".join(md), encoding="utf-8")
    print(f"total {total:.1f} s ({int(total // 60)} min {total % 60:.1f} s), clips {clip_s:.1f} s")
    for e in manifest:
        print(f"  slide {e['index'] + 1:02d} [{e['kind']:11s}] {e['duration']:5.2f} s  {e['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
