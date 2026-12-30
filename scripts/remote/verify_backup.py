"""Extract one backup tar (from pull_tar.py) and check every file against the server-side SHA-256 manifest.

Usage: python -I scripts/remote/verify_backup.py <part.tar> <part.sha256> <dest_dir> [--delete-tar]
The tar is extracted with tarfile's 'data' filter (no absolute paths, links out of dest, or device files).
Prints OK/FAIL with counts; with --delete-tar the archive is removed only when every file matches.
"""
from __future__ import annotations

import hashlib
import sys
import tarfile
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    tar, man, dest = Path(argv[0]), Path(argv[1]), Path(argv[2])
    dest.mkdir(parents=True, exist_ok=True)
    links = []

    def keep(member: tarfile.TarInfo, path: str):
        # symlinks/hardlinks are not extracted (some point to absolute server paths); they are listed instead
        if member.issym() or member.islnk():
            links.append(f"{member.name}\t{member.linkname}")
            return None
        return tarfile.data_filter(member, path)

    with tarfile.open(tar) as t:
        t.extractall(dest, filter=keep)
    if links:
        (dest / f"_links_{tar.stem}.tsv").write_text("\n".join(links) + "\n", encoding="utf-8")
        print(f"  {len(links)} links listed in _links_{tar.stem}.tsv (not extracted)")
    want = {}
    for line in man.read_text(encoding="utf-8", errors="surrogateescape").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            want[name.lstrip("*").removeprefix("./")] = digest
    bad, missing = [], []
    for name, digest in want.items():
        p = dest / name
        if not p.is_file():
            missing.append(name)
        elif sha256(p) != digest:
            bad.append(name)
    total = sum((dest / n).stat().st_size for n in want if (dest / n).is_file())
    ok = not bad and not missing and want
    print(f"{'OK' if ok else 'FAIL'} {tar.name}: {len(want)} files, {total / 1e9:.2f} GB, "
          f"mismatch={len(bad)} missing={len(missing)} {(bad + missing)[:5]}", flush=True)
    if ok and "--delete-tar" in argv:
        tar.unlink()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
