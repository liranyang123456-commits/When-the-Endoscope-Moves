"""Resumable chunked parallel HTTP download (range requests), stdlib only.

Usage: python -I chunked_download.py <url> <out_file> <total_bytes> [workers=4] [chunk_mb=32]
Keeps <out_file>.done (one finished chunk index per line); re-running resumes.
An existing contiguous prefix of <out_file> (e.g. from an interrupted curl) is
counted as finished chunks.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

url, out, total = sys.argv[1], sys.argv[2], int(sys.argv[3])
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
chunk = (int(sys.argv[5]) if len(sys.argv) > 5 else 32) * 1024 * 1024
n = (total + chunk - 1) // chunk
done_path = out + ".done"
lock = threading.Lock()

done = set()
if os.path.exists(done_path):
    done = {int(x) for x in open(done_path).read().split()}
elif os.path.exists(out):
    prefix = os.path.getsize(out)
    done = set(range(prefix // chunk))          # whole chunks already on disk
with open(out, "ab") as fh:                       # create, never truncate
    pass
if os.path.getsize(out) < total:
    with open(out, "r+b") as fh:
        fh.truncate(total)                        # sparse preallocation
with open(done_path, "w") as fh:
    fh.write("\n".join(map(str, sorted(done))) + ("\n" if done else ""))
todo = [i for i in range(n) if i not in done]
print(f"{len(done)}/{n} chunks already done, {len(todo)} to fetch", flush=True)
t0, got = time.time(), [0]


def fetch(i: int):
    a = i * chunk
    b = min(total, a + chunk) - 1
    for attempt in range(1000):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise RuntimeError(f"status {r.status}")
                data = r.read()
            if len(data) != b - a + 1:
                raise RuntimeError(f"short read {len(data)}")
            with lock:
                with open(out, "r+b") as fh:
                    fh.seek(a)
                    fh.write(data)
                with open(done_path, "a") as fh:
                    fh.write(f"{i}\n")
                got[0] += len(data)
                el = time.time() - t0
                print(f"chunk {i} ok | {got[0]/el/1e6:.2f} MB/s | "
                      f"{len(done)+got[0]//chunk}/{n}", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            time.sleep(min(60, 5 * (attempt + 1)))
            print(f"chunk {i} retry {attempt+1}: {e}", flush=True)


with ThreadPoolExecutor(workers) as ex:
    list(ex.map(fetch, todo))
finished = {int(x) for x in open(done_path).read().split()}
print("COMPLETE" if len(finished) == n else f"INCOMPLETE {len(finished)}/{n}", flush=True)
