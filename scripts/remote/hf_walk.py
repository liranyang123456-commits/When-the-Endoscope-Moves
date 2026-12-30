"""Slow, polite, resumable tree walker for a HF repo via hf-mirror (run on server).

Usage: python3 hf_walk.py <repo> <out_dir>
Writes manifest.tsv incrementally; remembers visited dirs in walked.txt.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

repo = sys.argv[1]
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
walked = out / "walked.txt"
manifest = out / "manifest.tsv"
visited = set(walked.read_text().split()) if walked.exists() else set()

HDRS = {"User-Agent": "Mozilla/5.0 (research-downloader)"}


def get(url: str):
    backoff = 5
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers=HDRS)
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            wait = backoff if "429" in str(e) else backoff
            print(f"[retry {attempt}] {url[-50:]}: {e} -> sleep {wait}", flush=True)
            time.sleep(wait)
            backoff = min(backoff * 2, 300)
    raise RuntimeError(f"giving up: {url}")


def list_dir(path: str):
    url = f"https://hf-mirror.com/api/datasets/{repo}/tree/main/{path}?recursive=false"
    return get(url)


def walk(path: str, mf):
    if path in visited:
        return
    items = list_dir(path)
    files = [i for i in items if i["type"] == "file"]
    dirs = [i for i in items if i["type"] == "directory"]
    for i in files:
        mf.write(f"{i['path']}\t{i.get('size', 0)}\n")
    visited.add(path)
    with open(walked, "a") as f:
        f.write(path + "\n")
    print(f"[ok] {path} ({len(files)} files, {len(dirs)} subdirs)", flush=True)
    for d in dirs:
        walk(d["path"], mf)


root = list_dir("")
with open(manifest, "w") as mf:
    for i in root:
        if i["type"] == "file":
            mf.write(f"{i['path']}\t{i.get('size', 0)}\n")
            print(f"[root file] {i['path']}", flush=True)
    visited.add("")
    for d in [x for x in root if x["type"] == "directory"]:
        if d["path"] not in visited:
            walk(d["path"], mf)
            time.sleep(4)
n = len(manifest.read_text().splitlines())
print(f"MANIFEST DONE: {n} files", flush=True)
