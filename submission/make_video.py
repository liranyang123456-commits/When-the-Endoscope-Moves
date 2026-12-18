"""TTS (Windows SAPI, Microsoft David/Zira) per sentence + burned subtitles -> video.mp4."""
import os, re, sys, subprocess, wave
import imageio_ffmpeg
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from content import SLIDES
from make_slides import render_png

FF = imageio_ffmpeg.get_ffmpeg_exe()
TMP = os.path.join(HERE, "build"); os.makedirs(TMP, exist_ok=True)
VOICE = "Microsoft David Desktop"; RATE = int(os.environ.get("TTS_RATE", "1"))
GAP = 0.30  # silence after each sentence

def tts_batch(items):
    ps = ["Add-Type -AssemblyName System.Speech", "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer",
          f"$s.SelectVoice('{VOICE}')", f"$s.Rate={RATE}"]
    for text, path in items:
        ps += [f"$s.SetOutputToWaveFile('{path}')", "$s.Speak('" + text.replace("'", "''") + "')"]
    ps.append("$s.Dispose()")
    scr = os.path.join(TMP, "tts.ps1"); open(scr, "w", encoding="utf-8-sig").write("\n".join(ps))
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", scr], check=True)

def dur(p):
    with wave.open(p) as w: return w.getnframes() / w.getframerate()

items, segs = [], []
for i, s in enumerate(SLIDES):
    for k, sent in enumerate(re.split(r"(?<=[.!?])\s+", s["narr"].strip())):
        p = os.path.join(TMP, f"a_{i:02d}_{k:02d}.wav"); items.append((sent, p)); segs.append((i, sent, p))
tts_batch(items)

lst = open(os.path.join(TMP, "img.txt"), "w"); alst = open(os.path.join(TMP, "aud.txt"), "w")
total = 0
for n, (i, sent, p) in enumerate(segs):
    img = os.path.join(TMP, f"f_{n:03d}.png"); render_png(i, SLIDES[i], sent).save(img)
    d = dur(p) + GAP; total += d
    lst.write(f"file '{img}'\nduration {d:.3f}\n")
    pad = os.path.join(TMP, f"p_{n:03d}.wav")
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", p, "-af", f"apad=pad_dur={GAP}", "-ar", "22050", "-ac", "1", pad], check=True)
    alst.write(f"file '{pad}'\n")
lst.write(f"file '{img}'\n"); lst.close(); alst.close()
out = os.path.join(HERE, "video.mp4")
subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst.name, "-f", "concat", "-safe", "0", "-i", alst.name,
                "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-c:a", "aac", "-b:a", "160k",
                "-shortest", out], check=True)
print(f"estimated duration {total:.1f}s")
