"""Extract members of a PARTIALLY downloaded ZIP (from chunked_download.py).

The central directory is read once over HTTP (range requests, zip_fetch.py)
and cached as JSON; a member is extracted only if every chunk covering it is
listed in <zip>.done. Deflate is streamed and the CRC-32 is verified.
Member names are validated (relative, conservative charset) before writing.

Usage: python -I zip_extract_local.py <url> <total_bytes> <local_zip> <out_dir> <member_regex> [chunk_mb=32]
"""
from __future__ import annotations

import json
import re
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zip_fetch import SAFE, rng  # noqa: E402


def cd_cache(url: str, total: int, cache: Path) -> list[dict]:
    if cache.exists():
        return json.loads(cache.read_text())
    tail = rng(url, total - (1 << 20), total - 1)
    i = tail.rfind(b"PK\x05\x06")
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    if 0xFFFFFFFF in (cd_size, cd_off) or n_total == 0xFFFF:
        j = tail.rfind(b"PK\x06\x07", 0, i)
        _, _, z64_off, _ = struct.unpack("<IIQI", tail[j:j + 20])
        rec = rng(url, z64_off, z64_off + 55)
        *_, n_total, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", rec)
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    rows, p = [], 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        f = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        method, crc, csz, usz, nlen, xlen, clen, off = f[4], f[7], f[8], f[9], f[10], f[11], f[12], f[16]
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
        rows.append({"name": name, "method": method, "crc": crc, "csz": csz, "usz": usz, "off": off})
        p += 46 + nlen + xlen + clen
    cache.write_text(json.dumps(rows))
    return rows


def main():
    url, total, zpath, out, pat = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), re.compile(sys.argv[5])
    chunk = (int(sys.argv[6]) if len(sys.argv) > 6 else 32) * 1024 * 1024
    rows = cd_cache(url, total, zpath.with_suffix(".cd.json"))
    done = {int(x) for x in Path(str(zpath) + ".done").read_text().split()}
    import os
    quiet = os.environ.get("QUIET") == "1"
    stats = {"have": 0, "extracted": 0, "missing": 0}

    def say(msg, key):
        stats[key] += 1
        if not quiet:
            print(msg)
    with open(zpath, "rb") as zf:
        for r in rows:
            name = r["name"]
            if not pat.search(name) or name.endswith("/"):
                continue
            if not SAFE.match(name) or ".." in name.split("/"):
                print(f"skip unsafe name {name!r}")
                continue
            dst = out / name
            if dst.exists() and dst.stat().st_size == r["usz"]:
                say(f"have {name}", "have")
                continue
            zf.seek(r["off"])
            hdr = zf.read(30)
            need_end = r["off"] + 30 + 65535 * 2 + r["csz"]
            first, last = r["off"] // chunk, min(total - 1, need_end) // chunk
            missing = [c for c in range(first, last + 1) if c not in done]
            if len(hdr) < 30 or struct.unpack("<I", hdr[:4])[0] != 0x04034B50:
                say(f"not yet available: {name} (header chunk missing)", "missing")
                continue
            nlen, xlen = struct.unpack("<HH", hdr[26:30])
            start = r["off"] + 30 + nlen + xlen
            first, last = r["off"] // chunk, (start + r["csz"] - 1) // chunk
            missing = [c for c in range(first, last + 1) if c not in done]
            if missing:
                say(f"not yet available: {name} ({len(missing)} chunks missing)", "missing")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            dec = zlib.decompressobj(-15) if r["method"] == 8 else None
            if r["method"] not in (0, 8):
                print(f"skip {name}: method {r['method']}")
                continue
            crc, left = 0, r["csz"]
            zf.seek(start)
            with open(tmp, "wb") as fo:
                while left:
                    buf = zf.read(min(left, 8 << 20))
                    left -= len(buf)
                    data = dec.decompress(buf) if dec else buf
                    crc = zlib.crc32(data, crc)
                    fo.write(data)
                if dec:
                    data = dec.flush()
                    crc = zlib.crc32(data, crc)
                    fo.write(data)
            if crc & 0xFFFFFFFF != r["crc"] or tmp.stat().st_size != r["usz"]:
                tmp.unlink()
                print(f"CRC/size mismatch for {name}; not written")
                continue
            tmp.replace(dst)
            say(f"extracted {name} ({r['usz']} bytes, CRC ok)", "extracted")
    print(f"members: {stats}")


if __name__ == "__main__":
    main()
