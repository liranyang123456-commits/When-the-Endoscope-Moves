"""Run a command on the project GPU server via SSH (paramiko).

Usage:
  python scripts/remote/rssh.py "nvidia-smi"          # run command
  python scripts/remote/rssh.py --put local remote     # upload file
  python scripts/remote/rssh.py --get remote local     # download file

Connection info is read from .server/conn.json (gitignored).
"""

from __future__ import annotations

import json
import pathlib
import sys

import paramiko


def load_conn(conn_name: str = "conn") -> dict:
    base = pathlib.Path(__file__).resolve().parents[2] / ".server"
    conn_file = base / f"{conn_name}.json"
    return json.loads(conn_file.read_text())


def client(conn_name: str = "conn") -> paramiko.SSHClient:
    conn = load_conn(conn_name)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(conn["host"], port=conn["port"], username=conn["user"],
              password=conn["password"], timeout=30, banner_timeout=30,
              auth_timeout=30, look_for_keys=False, allow_agent=False)
    return c


def run(cmd: str, timeout: int = 3600, conn_name: str = "conn") -> int:
    c = client(conn_name)
    try:
        stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        if out:
            print(out, end="" if out.endswith("\n") else "\n")
        if err:
            print("[stderr]", err, file=sys.stderr, end="" if err.endswith("\n") else "\n")
        return rc
    finally:
        c.close()


def put(local: str, remote: str, conn_name: str = "conn") -> None:
    c = client(conn_name)
    try:
        sftp = c.open_sftp()
        sftp.put(local, remote)
        sftp.close()
        print(f"put {local} -> {remote}")
    finally:
        c.close()


def get(remote: str, local: str, conn_name: str = "conn") -> None:
    c = client(conn_name)
    try:
        sftp = c.open_sftp()
        sftp.get(remote, local)
        sftp.close()
        print(f"get {remote} -> {local}")
    finally:
        c.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    conn_name = "conn"
    if args[0].startswith("--conn="):
        conn_name = args[0].split("=", 1)[1]
        args = args[1:]
    if args[0] == "--put":
        put(args[1], args[2], conn_name)
    elif args[0] == "--get":
        get(args[1], args[2], conn_name)
    elif args[0] == "--cmdfile":
        # read the command from a local file: avoids Git Bash MSYS path
        # mangling of /absolute/linux/paths in command strings
        sys.exit(run(pathlib.Path(args[1]).read_text(), conn_name=conn_name))
    else:
        sys.exit(run(" ".join(args)))
