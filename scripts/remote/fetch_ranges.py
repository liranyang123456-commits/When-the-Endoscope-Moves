"""Robust parallel range-downloader for one large file (run on server).

Usage: python3 fetch_ranges.py <url> <out_file> [n_parts]
Each part is retried until its exact expected size is on disk.
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HDRS = {"User-Agent": "Mozilla/5.0 (research-downloader)"}


def head_size(url: str) -> int:
    req = urllib.request.Request(url, headers=HDRS, method="HEAD")
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers["Content-Length"])
        except Exception as e:  # noqa: BLE001
            print(f"[head retry {attempt}] {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("HEAD failed")


def fetch_range(url: str, path: Path, start: int, end: int) -> str:
    expected = end - start + 1
    for attempt in range(12):
        try:
            if path.exists() and path.stat().st_size == expected:
                return "ok"
            req = urllib.request.Request(url, headers={**HDRS, "Range": f"bytes={start}-{end}"})
            tmp = path.with_suffix(".tmp")
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size == expected:
                tmp.replace(path)
                return "ok"
            print(f"[part {path.name}] size {tmp.stat().st_size} != {expected}, retry", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[part {path.name} retry {attempt}] {e}", flush=True)
            time.sleep(min(10 * (attempt + 1), 120))
    return f"FAIL {path.name}"


def main() -> None:
    url, out = sys.argv[1], Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    total = head_size(url)
    print(f"total size: {total}", flush=True)
    per = (total + n - 1) // n
    parts = []
    for i in range(n):
        s = i * per
        if s >= total:
            break
        e = min((i + 1) * per - 1, total - 1)
        parts.append((out.parent / f"{out.name}.r{i:02d}", s, e))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(parts)) as ex:
        results = list(ex.submit(fetch_range, url, p, s, e).result()
                       for p, s, e in parts)
    fails = [r for r in results if r != "ok"]
    if fails:
        print("FAILED PARTS:", fails, flush=True)
        sys.exit(1)
    with open(out, "wb") as f:
        for p, _, _ in parts:
            with open(p, "rb") as pf:
                while True:
                    chunk = pf.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
    got = out.stat().st_size
    print(f"assembled {got} bytes (expected {total}) in {time.time()-t0:.0f}s", flush=True)
    if got != total:
        sys.exit(2)
    for p, _, _ in parts:
        p.unlink()
    print("ALL OK", flush=True)


if __name__ == "__main__":
    main()
