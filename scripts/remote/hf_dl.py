"""Parallel, resumable downloader for a HF dataset via hf-mirror (run on server).

Usage: nohup python3 hf_dl.py <repo_id> <out_dir> <workers> &
Writes manifest.tsv (path<TAB>size) and downloads missing/mismatched files.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://hf-mirror.com/api/datasets/{repo}/tree/main{path}?recursive=true&expand=false"
RESOLVE = "https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"
HDRS = {"User-Agent": "Mozilla/5.0 (research-downloader)"}


def api(url: str) -> dict | list:
    req = urllib.request.Request(url, headers=HDRS)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            print(f"[api retry {attempt}] {url[-60:]}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"api failed: {url}")


def walk(repo: str) -> list[tuple[str, int]]:
    """Paginate the tree API into a full (relpath, size) list."""
    out: list[tuple[str, int]] = []
    cursor = ""
    path = ""
    while True:
        url = BASE.format(repo=repo, path=path)
        if cursor:
            url += f"&cursor={urllib.parse.quote(cursor)}"
        data = api(url)
        for item in data:
            if item["type"] == "file":
                out.append((item["path"], item.get("size", 0)))
        link = data.get("link")  # tree pagination uses 'link' with cursor
        if isinstance(data, dict):
            break
        # HF tree API returns a list with 'Link' header pagination; fallback:
        break
    # if pagination needed, do a simple recursive dir walk instead
    return out


def walk_dirs(repo: str, subpath: str = "") -> list[tuple[str, int]]:
    """Recursive directory walk via tree API (no cursor handling needed for most repos)."""
    import urllib.parse
    files: list[tuple[str, int]] = []
    url = f"https://hf-mirror.com/api/datasets/{repo}/tree/main/{subpath}?recursive=false"
    data = api(url)
    for item in data:
        if item["type"] == "file":
            files.append((item["path"], item.get("size", 0)))
        elif item["type"] == "directory":
            files.extend(walk_dirs(repo, item["path"]))
    return files


def download_one(repo: str, out_dir: Path, rel: str, size: int) -> tuple[str, str]:
    dest = out_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (size == 0 or dest.stat().st_size == size):
        return rel, "skip"
    url = RESOLVE.format(repo=repo, path=rel)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=HDRS)
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if size and tmp.stat().st_size != size:
                raise RuntimeError(f"size mismatch {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return rel, "ok"
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                return rel, f"FAIL: {e}"
            time.sleep(5 * (attempt + 1))
    return rel, "FAIL: unreachable"


def main() -> None:
    repo, out = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.tsv"
    if manifest.exists():
        entries = []
        bad = 0
        for l in manifest.read_text().splitlines():
            l = l.strip()
            if not l:
                continue
            parts = l.split("\t")
            if len(parts) != 2 or not parts[1].isdigit():  # torn/last line guard
                bad += 1
                continue
            entries.append((parts[0], int(parts[1])))
        print(f"[manifest] loaded {len(entries)} entries ({bad} malformed skipped)", flush=True)
    else:
        print("[manifest] walking repo tree ...", flush=True)
        entries = []
        # top-level files
        entries += walk_dirs(repo, "") if False else []
        for item in api(f"https://hf-mirror.com/api/datasets/{repo}/tree/main?recursive=false"):
            if item["type"] == "file":
                entries.append((item["path"], item.get("size", 0)))
            else:
                entries.extend(walk_dirs(repo, item["path"]))
        manifest.write_text("\n".join(f"{p}\t{s}" for p, s in entries))
        print(f"[manifest] {len(entries)} files, "
              f"{sum(s for _, s in entries)/1e9:.1f} GB total", flush=True)

    todo = [(rel, size) for rel, size in entries]
    total_bytes = sum(s for _, s in todo)
    done = fail = skipped = 0
    got_bytes = 0
    t0 = time.time()
    status = out / "dl_status.log"
    lock_print = 0

    import threading
    counter = threading.Lock()

    def on_result(rel: str, st: str, size: int) -> None:
        nonlocal done, fail, skipped, got_bytes
        with counter:
            if st == "ok":
                done += 1
                got_bytes += size
            elif st == "skip":
                skipped += 1
            else:
                fail += 1
                with open(out / "dl_failed.log", "a") as fh:
                    fh.write(f"{rel}\t{st}\n")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(download_one, repo, out, rel, size) for rel, size in todo]
        for i, (fut, (rel, size)) in enumerate(zip(futures, todo), 1):
            rel_r, st = fut.result()
            on_result(rel_r, st, size)
            if i % 500 == 0 or i == len(todo):
                rate = got_bytes / max(time.time() - t0, 1) / 1e6
                done_all = done + skipped
                with open(status, "w") as fh:
                    fh.write(f"{i}/{len(todo)} ok={done} skip={skipped} fail={fail} "
                             f"session={got_bytes/1e9:.1f}GB rate={rate:.1f}MB/s\n")
                print(f"[{i}/{len(todo)}] ok={done} skip={skipped} fail={fail} "
                      f"{rate:.1f} MB/s", flush=True)
    print(f"[done] ok={done} skip={skipped} fail={fail} of {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
