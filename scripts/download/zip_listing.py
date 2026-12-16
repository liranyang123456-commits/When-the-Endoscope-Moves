"""List the members of a remote ZIP (ZIP64 aware) by reading only its central
directory with HTTP range requests. Stdlib only; never executes archive content.

Usage: python -I zip_listing.py <url> <total_bytes> <out_tsv>
Writes name <TAB> compressed_bytes <TAB> uncompressed_bytes per member and
prints a summary by top-level directory and file extension.
"""
from __future__ import annotations

import collections
import struct
import sys
import urllib.request


def rng(url: str, a: int, b: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        if r.status != 206:
            raise RuntimeError(f"HTTP {r.status}")
        return r.read()


def main():
    url, total, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    tail = rng(url, total - (1 << 20), total - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        sys.exit("no end-of-central-directory record in the last 1 MiB")
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    if 0xFFFFFFFF in (cd_size, cd_off) or n_total == 0xFFFF:
        j = tail.rfind(b"PK\x06\x07", 0, i)
        _, _, z64_off, _ = struct.unpack("<IIQI", tail[j:j + 20])
        rec = rng(url, z64_off, z64_off + 55)
        sig, _, _, _, _, _, _, n_total, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", rec)
        if sig != 0x06064B50:
            sys.exit("bad ZIP64 end-of-central-directory record")
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    rows, p = [], 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, _, _, _, _, _, csz, usz, nlen, xlen, clen, _, _, _, _) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        q = 0
        while q + 4 <= len(extra):                      # ZIP64 extended information
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals, r = [], q + 4
                for _ in range(hlen // 8):
                    vals.append(struct.unpack("<Q", extra[r:r + 8])[0]); r += 8
                k = 0
                if usz == 0xFFFFFFFF and k < len(vals):
                    usz = vals[k]; k += 1
                if csz == 0xFFFFFFFF and k < len(vals):
                    csz = vals[k]; k += 1
            q += 4 + hlen
        rows.append((name, csz, usz))
        p += 46 + nlen + xlen + clen
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\n")
    print(f"{len(rows)} members (central directory says {n_total})")
    by_dir = collections.defaultdict(lambda: [0, 0])
    by_ext = collections.defaultdict(lambda: [0, 0])
    for name, _, usz in rows:
        parts = name.strip("/").split("/")
        top = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
        by_dir[top][0] += 1; by_dir[top][1] += usz
        ext = name.rsplit(".", 1)[-1].lower() if "." in parts[-1] else "(dir/none)"
        by_ext[ext][0] += 1; by_ext[ext][1] += usz
    print("\nby directory (files, GB uncompressed):")
    for k in sorted(by_dir):
        print(f"  {k:50s} {by_dir[k][0]:7d} {by_dir[k][1]/1e9:8.2f}")
    print("\nby extension:")
    for k, v in sorted(by_ext.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:12s} {v[0]:7d} {v[1]/1e9:8.2f}")


if __name__ == "__main__":
    main()
