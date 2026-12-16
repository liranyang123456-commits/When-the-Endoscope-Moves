"""Fetch selected members of a remote ZIP (ZIP64 aware) with HTTP range requests.

Usage: python -I zip_fetch.py <url> <total_bytes> <out_dir> <member_regex>
Only stored (0) and deflated (8) members are supported. Member paths are
validated (relative, no '..', conservative charset) before anything is written.
"""
from __future__ import annotations

import re
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

SAFE = re.compile(r"^[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)*$")


def rng(url: str, a: int, b: int, tries: int = 8) -> bytes:
    import time
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                if r.status != 206:
                    raise RuntimeError(f"HTTP {r.status}")
                data = r.read()
            if len(data) != b - a + 1:
                raise RuntimeError(f"short read {len(data)}")
            return data
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k+1} ({e})", flush=True)
            time.sleep(5 * (k + 1))


def central_directory(url: str, total: int):
    tail = rng(url, total - (1 << 20), total - 1)
    i = tail.rfind(b"PK\x05\x06")
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    if 0xFFFFFFFF in (cd_size, cd_off) or n_total == 0xFFFF:
        j = tail.rfind(b"PK\x06\x07", 0, i)
        _, _, z64_off, _ = struct.unpack("<IIQI", tail[j:j + 20])
        rec = rng(url, z64_off, z64_off + 55)
        *_, n_total, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", rec)
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    p = 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        f = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        method, csz, usz, nlen, xlen, clen, off = f[4], f[8], f[9], f[10], f[11], f[12], f[16]
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals = [struct.unpack("<Q", extra[q + 4 + 8 * k:q + 12 + 8 * k])[0] for k in range(hlen // 8)]
                k = 0
                if usz == 0xFFFFFFFF:
                    usz = vals[k]; k += 1
                if csz == 0xFFFFFFFF:
                    csz = vals[k]; k += 1
                if off == 0xFFFFFFFF:
                    off = vals[k]; k += 1
            q += 4 + hlen
        yield name, method, csz, usz, off
        p += 46 + nlen + xlen + clen


def main():
    url, total, out, pat = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), re.compile(sys.argv[4])
    for name, method, csz, usz, off in central_directory(url, total):
        if not pat.search(name) or name.endswith("/"):
            continue
        if not SAFE.match(name) or ".." in name.split("/"):
            print(f"skip unsafe name {name!r}")
            continue
        if (out / name).exists() and (out / name).stat().st_size == usz:
            continue
        hdr = rng(url, off, off + 29)
        sig, _, _, m2, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", hdr)
        if sig != 0x04034B50:
            raise RuntimeError(f"bad local header for {name}")
        start = off + 30 + nlen + xlen
        raw = rng(url, start, start + csz - 1)
        if method == 0:
            data = raw
        elif method == 8:
            data = zlib.decompressobj(-15).decompress(raw)
        else:
            raise RuntimeError(f"{name}: unsupported method {method}")
        if len(data) != usz:
            raise RuntimeError(f"{name}: size {len(data)} != {usz}")
        dst = out / name
        if dst.exists() and dst.stat().st_size == usz:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        print(f"{name}  {usz} bytes")


if __name__ == "__main__":
    main()
