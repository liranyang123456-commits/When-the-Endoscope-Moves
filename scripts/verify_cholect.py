"""Verify a CholecT45/CholecT50 style dataset tree: frame counts vs label lines.

Expected layout (per CAMMA cholect45/50):
    <root>/data/VID##/######.png
    <root>/triplet/VID##.txt   (each line: frame_idx  i1 i2 ... / triplet ids)
    optionally <root>/instrument|verb|target/VID##.txt

Usage: python -I scripts/verify_cholect.py --root data/raw/cholect50
"""

import argparse
import pathlib
import sys


def parse_label_line(line: str) -> tuple[int, list[int]]:
    """CholecT label lines: '<frame_idx> <id1> <id2> ...' (1-based ids)."""
    parts = line.split()
    if not parts:
        raise ValueError("empty line")
    return int(parts[0]), [int(p) for p in parts[1:]]


def verify(root: pathlib.Path) -> int:
    data_dir = root / "data"
    triplet_dir = root / "triplet"
    problems = 0
    if not data_dir.is_dir():
        print(f"[missing] {data_dir}")
        return 1
    for label_file in sorted(triplet_dir.glob("VID*.txt")):
        vid = label_file.stem
        frames = sorted((data_dir / vid).glob("*.png"))
        n_frames = len(frames)
        lines = [ln for ln in label_file.read_text().splitlines() if ln.strip()]
        idxs = [parse_label_line(ln)[0] for ln in lines]
        n_ann = len(idxs)
        # frames are 0-based filenames; labels use 1-based indices (CAMMA convention)
        oob = [i for i in idxs if i < 1 or i > n_frames]
        status = "ok"
        if oob:
            status = f"OUT-OF-RANGE labels: {len(oob)}"
            problems += 1
        print(f"{vid}: frames={n_frames} labels={n_ann} span=[{min(idxs)},{max(idxs)}] {status}")
    print("verification done." if problems == 0 else f"{problems} problem videos.")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=pathlib.Path)
    sys.exit(verify(ap.parse_args().root))
