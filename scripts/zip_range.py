"""List or extract single members of a remote ZIP (incl. ZIP64) with HTTP range requests.

Only the bytes of the requested members are downloaded, so a 75-GB archive can be used
one video at a time.

Usage:
  python -I scripts/zip_range.py list <url> <out_index.json>
  python -I scripts/zip_range.py get  <url> <index.json> <member> <out_dir>
Members are written under <out_dir> with their path flattened to the base name; an existing
file with the right size is skipped. Deflated members are inflated on the fly.
"""
from __future__ import annotations

import json
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

UA = {"User-Agent": "research-downloader"}


def rng(url: str, start: int, end: int) -> bytes:
    """Bytes [start, end] inclusive, retried."""
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as e:  # noqa: BLE001
            print(f"  range retry {attempt}: {e}", flush=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"range {start}-{end} failed")


def size_of(url: str) -> int:
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def list_members(url: str) -> list[dict]:
    n = size_of(url)
    tail = rng(url, max(0, n - 65_557), n - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("no end-of-central-directory record")
    _, _, _, _, total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    j = tail.rfind(b"PK\x06\x07", 0, i)          # ZIP64 locator
    if j >= 0:
        z64_off = struct.unpack("<Q", tail[j + 8:j + 16])[0]
        rec = rng(url, z64_off, z64_off + 55)
        total, cd_size, cd_off = struct.unpack("<QQQ", rec[32:56])
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    for _ in range(total):
        (sig, _, _, flag, meth, _, _, crc, csize, usize, nl, el, cl, _, _, _, loff) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        assert sig == 0x02014B50
        name = cd[p + 46:p + 46 + nl].decode("utf-8", "replace")
        extra = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q + 4 <= len(extra):                 # ZIP64 extended information
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals, k = extra[q + 4:q + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if loff == 0xFFFFFFFF:
                    loff = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
            q += 4 + hlen
        out.append(dict(name=name, method=meth, csize=csize, usize=usize, crc=crc, offset=loff))
        p += 46 + nl + el + cl
    return out


def get_member(url: str, m: dict, out_dir: Path, chunk: int = 64 << 20) -> Path:
    dst = out_dir / Path(m["name"]).name
    if dst.exists() and dst.stat().st_size == m["usize"]:
        print(f"{dst.name}: exists", flush=True)
        return dst
    hdr = rng(url, m["offset"], m["offset"] + 29)
    nl, el = struct.unpack("<HH", hdr[26:30])
    start = m["offset"] + 30 + nl + el
    tmp = dst.with_suffix(dst.suffix + ".part")
    dec = zlib.decompressobj(-15) if m["method"] == 8 else None
    crc, t0, done = 0, time.time(), 0
    with open(tmp, "wb") as f:
        for s in range(start, start + m["csize"], chunk):
            e = min(start + m["csize"], s + chunk) - 1
            data = rng(url, s, e)
            data = dec.decompress(data) if dec else data
            crc = zlib.crc32(data, crc)
            f.write(data)
            done += e - s + 1
            print(f"  {dst.name}: {done / 1e9:.2f}/{m['csize'] / 1e9:.2f} GB "
                  f"({done / 1e6 / max(1e-6, time.time() - t0):.1f} MB/s)", flush=True)
        if dec:
            f.write(dec.flush())
    if tmp.stat().st_size != m["usize"] or (crc & 0xFFFFFFFF) != m["crc"]:
        raise RuntimeError(f"{dst.name}: size/CRC mismatch")
    tmp.replace(dst)
    return dst


def get_member_par(url: str, m: dict, out_dir: Path, workers: int = 12,
                   chunk: int = 4 << 20) -> Path:
    """Like get_member, but fetch the compressed bytes with parallel range requests.

    The compressed stream goes to <dst>.raw (finished chunks listed in <dst>.raw.done, so a
    restart resumes), then it is inflated and CRC-checked in one pass.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    dst = out_dir / Path(m["name"]).name
    if dst.exists() and dst.stat().st_size == m["usize"]:
        print(f"{dst.name}: exists", flush=True)
        return dst
    hdr = rng(url, m["offset"], m["offset"] + 29)
    nl, el = struct.unpack("<HH", hdr[26:30])
    start = m["offset"] + 30 + nl + el
    raw = dst.with_suffix(dst.suffix + ".raw")
    done_f = raw.with_suffix(raw.suffix + ".done")
    n = m["csize"]
    if not raw.exists() or raw.stat().st_size != n:
        with open(raw, "wb") as f:
            f.truncate(n)
        done_f.write_text("")
    done = {int(x) for x in done_f.read_text().split()} if done_f.exists() else set()
    todo = [s for s in range(0, n, chunk) if s not in done]
    lock, t0, got = threading.Lock(), time.time(), [0]

    def one(s: int) -> int:
        e = min(n, s + chunk) - 1
        data = rng(url, start + s, start + e)
        with lock:
            with open(raw, "r+b") as f:
                f.seek(s)
                f.write(data)
            with open(done_f, "a") as f:
                f.write(f"{s}\n")
            got[0] += len(data)
        return len(data)

    print(f"{dst.name}: {len(todo)} chunks to fetch ({len(done)} done)", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(one, s) for s in todo]), 1):
            fut.result()
            if k % 10 == 0 or k == len(todo):
                el_t = max(1e-6, time.time() - t0)
                print(f"  {k}/{len(todo)} chunks, {got[0] / 1e9:.2f} GB "
                      f"({got[0] / 1e6 / el_t:.1f} MB/s)", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    dec = zlib.decompressobj(-15) if m["method"] == 8 else None
    crc = 0
    with open(raw, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            b = fi.read(64 << 20)
            if not b:
                break
            b = dec.decompress(b) if dec else b
            crc = zlib.crc32(b, crc)
            fo.write(b)
        if dec:
            tail = dec.flush()
            crc = zlib.crc32(tail, crc)
            fo.write(tail)
    if tmp.stat().st_size != m["usize"] or (crc & 0xFFFFFFFF) != m["crc"]:
        raise RuntimeError(f"{dst.name}: size/CRC mismatch")
    tmp.replace(dst)
    raw.unlink()
    done_f.unlink()
    return dst


if __name__ == "__main__":
    cmd, url = sys.argv[1], sys.argv[2]
    if cmd == "pget":
        ms = {m["name"]: m for m in json.loads(Path(sys.argv[3]).read_text())}
        out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
        print(get_member_par(url, ms[sys.argv[4]], out))
        sys.exit(0)
    if cmd == "list":
        ms = list_members(url)
        Path(sys.argv[3]).write_text(json.dumps(ms, indent=0))
        for m in ms:
            print(f"{m['name']:60s} {m['usize'] / 1e9:8.3f} GB  method={m['method']}")
    elif cmd == "get":
        ms = {m["name"]: m for m in json.loads(Path(sys.argv[3]).read_text())}
        out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
        print(get_member(url, ms[sys.argv[4]], out))
