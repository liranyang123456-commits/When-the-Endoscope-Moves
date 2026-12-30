"""Convert Voxel51/FiftyOne CholecT50 mirror into CholecT50-style layout.

Reads samples.json, then:
  out/data/VIDxx/<frame_number>.png     -> symlinks to mirror shards
  out/{triplet,verb,instrument,target}/VIDxx.txt   (1-based frame idx + ids)
  out/dict/{triplet,verb,instrument,target}.txt    (self-consistent id<->name)

Usage: python3 convert_fiftyone_cholect50.py <mirror_dir> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

mirror = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
samples = json.load(open(mirror / "samples.json"))["samples"]


def labels(sample: dict, field: str) -> list[str]:
    v = sample.get(field)
    if not v:
        return []
    return [c["label"] for c in v.get("classifications", [])]


# 1) collect vocabularies (sorted for determinism)
vocab: dict[str, set[str]] = {f: set() for f in ("triplet", "verb", "instrument", "target")}
for s in samples:
    vocab["instrument"].update(labels(s, "instruments"))
    vocab["verb"].update(labels(s, "verbs"))
    vocab["target"].update(labels(s, "targets"))
    vocab["triplet"].update(labels(s, "triplets"))

name2id: dict[str, dict[str, int]] = {}
for f, names in vocab.items():
    ordered = sorted(names)
    name2id[f] = {n: i + 1 for i, n in enumerate(ordered)}
    d = out / "dict"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{f}.txt").write_text(
        "\n".join(f"{i} {n}" for n, i in sorted(name2id[f].items(), key=lambda kv: kv[1])) + "\n")
    print(f"vocab {f}: {len(ordered)} classes")

# 2) group per video, write label files + symlink frames
per_video: dict[str, list[dict]] = {}
for s in samples:
    per_video.setdefault(s["video_id"], []).append(s)

n_links = 0
for vid, ss in per_video.items():
    ss.sort(key=lambda s: s["frame_number"])
    vdir = out / "data" / vid
    vdir.mkdir(parents=True, exist_ok=True)
    rows = {f: [] for f in ("triplet", "verb", "instrument", "target")}
    for s in ss:
        src = (mirror / s["filepath"].lstrip("./")).resolve()
        dst = vdir / f"{s['frame_number']:06d}.png"
        if not dst.exists():
            dst.symlink_to(src)
            n_links += 1
        fno = s["frame_number"] + 1  # 1-based for label files
        for f, field in (("triplet", "triplets"), ("verb", "verbs"),
                         ("instrument", "instruments"), ("target", "targets")):
            ids = sorted(name2id[f][l] for l in labels(s, field))
            rows[f].append(f"{fno} " + " ".join(map(str, ids)))
    for f in rows:
        fdir = out / f
        fdir.mkdir(exist_ok=True)
        (fdir / f"{vid}.txt").write_text("\n".join(rows[f]) + "\n")

print(f"videos: {len(per_video)} | symlinks created: {n_links}")
print("done ->", out)
