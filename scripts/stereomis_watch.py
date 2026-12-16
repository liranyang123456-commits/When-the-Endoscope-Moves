"""Process StereoMIS sequences as soon as their data finish downloading.

Loop: extract every member whose chunks are complete (zip_extract_local.py),
then, for each sequence that has video, ground truth, calibration and all of
its masks but no results yet, run stereomis_gt.py calib -> run -> interval,
and refresh the pooled summary. Exits when every sequence is processed.

Usage: python -I stereomis_watch.py [poll_s=600]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/8154924/files/StereoMIS_0_0_1.zip?download=1"
TOTAL = 11150243822
ZIP = ROOT / "data/raw/stereomis/StereoMIS_0_0_1.zip"
X = ROOT / "data/raw/stereomis_x"
SEQ = X / "StereoMIS_0_0_1"
OUT = ROOT / "results/stereomis"
PY = sys.executable


def sh(args, log: Path, env=None):
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n[{time.strftime('%H:%M:%S')}] {' '.join(map(str, args))}\n")
        fh.flush()
        return subprocess.run([str(a) for a in args], stdout=fh, stderr=subprocess.STDOUT,
                              env={**os.environ, **(env or {})}).returncode


def main():
    poll = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    cd = json.loads(ZIP.with_suffix(".cd.json").read_text())
    want = {}
    for r in cd:
        p = r["name"].split("/")
        if len(p) >= 3 and r["name"].endswith("l.png") and p[2] == "masks":
            want[p[1]] = want.get(p[1], 0) + 1
    log = OUT / "watch.log"
    while True:
        sh([PY, "-I", ROOT / "scripts/download/zip_extract_local.py", URL, TOTAL, ZIP, X,
            r"\.(mp4|png|txt|ini|csv)$"], OUT / "extract.log", env={"QUIET": "1"})
        pending = []
        for s, n_masks in sorted(want.items()):
            if (OUT / "run" / f"interval_{s}.csv").exists() and (OUT / "run" / f"pairs_{s}.csv").exists():
                continue
            d = SEQ / s
            ok = (d.is_dir() and any(d.glob("*.mp4")) and (d / "groundtruth.txt").exists()
                  and (d / "StereoCalibration.ini").exists() and (d / "masks").is_dir()
                  and len(list((d / "masks").glob("*l.png"))) >= n_masks)
            if not ok:
                pending.append(s)
                continue
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%H:%M:%S')}] processing {s}\n")
            rc = sh([PY, "-I", ROOT / "scripts/stereomis_gt.py", "calib", d, OUT / f"calib_{s}.json"],
                    OUT / f"calib_{s}.log", env={"LEFT_HALF": "top"})
            rc = rc or sh([PY, "-I", ROOT / "scripts/stereomis_gt.py", "run", d, OUT / f"calib_{s}.json",
                           OUT / "run", "0.25", "3"], OUT / f"run_{s}.log")
            rc = rc or sh([PY, "-I", ROOT / "scripts/stereomis_gt.py", "interval", d, OUT / "run", "1.0",
                           "1,3,10,30,60"], OUT / f"interval_{s}.log")
            sh([PY, "-I", ROOT / "scripts/stereomis_gt.py", "summary", OUT / "run"], OUT / "summary.log")
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%H:%M:%S')}] {s} finished rc={rc}\n")
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"[{time.strftime('%H:%M:%S')}] waiting for: {pending}\n")
        if not pending:
            break
        time.sleep(poll)


if __name__ == "__main__":
    main()
