"""Stream a server directory (or file list) to a local .tar file over SSH, in chunks, without holding it in memory.

The server writes `tar cf -` to stdout; we copy it to `<out>.part`, rename it on success, and print the byte count
and SHA-256 of the archive. A per-file SHA-256 manifest made on the server (see `--manifest`) is checked after
extraction by `verify_backup.py`.

Usage:
  python scripts/remote/pull_tar.py <remote_dir> <relpath>[,<relpath>...] <out.tar> [--exclude PATTERN ...]
  python scripts/remote/pull_tar.py --manifest <remote_dir> <relpath>[,...] <out.sha256> [--exclude PATTERN ...]
Paths are relative to <remote_dir>; exclude patterns follow GNU tar --exclude.
Connection info comes from .server/conn.json (gitignored), as for rssh.py.
"""
from __future__ import annotations

import hashlib
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rssh  # noqa: E402

CHUNK = 4 << 20


def main(argv: list[str]) -> int:
    manifest = argv[:1] == ["--manifest"]
    args = argv[1:] if manifest else argv
    excl = [args[i + 1] for i, a in enumerate(args) if a == "--exclude"]
    pos = [a for i, a in enumerate(args) if a != "--exclude" and (i == 0 or args[i - 1] != "--exclude")]
    root, rels, out = pos[0], pos[1].split(","), Path(pos[2])
    q = " ".join(shlex.quote(r) for r in rels)
    ex = " ".join(f"--exclude={shlex.quote(e)}" for e in excl)
    if manifest:
        # find's -path filters mirror tar's --exclude for the patterns used here (glob on the relative path)
        notp = " ".join(f"-not -path {shlex.quote('*' + e.strip('*') + '*')}" for e in excl)
        cmd = f"cd {shlex.quote(root)} && find {q} -type f {notp} -print0 | sort -z | xargs -0 -r sha256sum"
    else:
        cmd = f"cd {shlex.quote(root)} && tar cf - {ex} {q}"
    return stream(cmd, out)


def stream(cmd: str, out: Path) -> int:
    """Run `cmd` on the server and copy its stdout to `out` (via `out.part`); print size and SHA-256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    c = rssh.client("conn")
    t0, n, h = time.time(), 0, hashlib.sha256()
    try:
        tr = c.get_transport()
        tr.window_size = 64 << 20
        ch = tr.open_session(window_size=64 << 20, max_packet_size=1 << 15)
        ch.exec_command(cmd)
        with open(part, "wb") as f:
            last = t0
            while True:
                b = ch.recv(CHUNK)
                if not b:
                    break
                f.write(b)
                h.update(b)
                n += len(b)
                if time.time() - last > 60:
                    last = time.time()
                    print(f"  {out.name}: {n / 1e9:.2f} GB, {n / 1e6 / (last - t0):.1f} MB/s", flush=True)
        code = ch.recv_exit_status()
        err = b""
        while ch.recv_stderr_ready():
            err += ch.recv_stderr(65536)
    finally:
        c.close()
    dt = time.time() - t0
    if code != 0 or n == 0:
        print(f"FAILED {out.name}: exit {code}, {n} bytes, {err.decode('utf-8', 'replace')[-500:]}")
        return 1
    part.replace(out)
    print(f"OK {out.name}: {n / 1e9:.3f} GB in {dt:.0f} s ({n / 1e6 / max(dt, 1e-9):.1f} MB/s) sha256={h.hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
