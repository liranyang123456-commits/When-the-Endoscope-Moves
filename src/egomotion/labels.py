"""CholecT-family label parsing (triplet / instrument / verb / target)."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field


@dataclass
class FrameLabel:
    frame_idx: int  # 1-based, as in the annotation files
    triplet_ids: list[int] = field(default_factory=list)


def load_labels(label_file: pathlib.Path) -> list[FrameLabel]:
    """Load one VID##.txt annotation file.

    Line format: '<frame_idx> <id1> <id2> ...' with 1-based ids.
    """
    out: list[FrameLabel] = []
    for line in label_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        out.append(FrameLabel(frame_idx=int(parts[0]),
                              triplet_ids=[int(p) for p in parts[1:]]))
    return out


def load_dict(dict_file: pathlib.Path) -> dict[int, str]:
    """CAMMA dict files map '<id> <name>' per line (1-based)."""
    mapping: dict[int, str] = {}
    for line in dict_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        mapping[int(parts[0])] = parts[1]
    return mapping


def verb_id_from_triplet(triplet_id: int, n_instruments: int = 6,
                         n_verbs: int = 25, n_targets: int = 15) -> tuple[int, int, int]:
    """CAMMA triplet id encodes (instrument, verb, target) positionally.

    ids are 1-based: (i-1)*(V*T) + (v-1)*T + t
    """
    vt = n_verbs * n_targets
    i = (triplet_id - 1) // vt + 1
    rem = (triplet_id - 1) % vt
    v = rem // n_targets + 1
    t = rem % n_targets + 1
    return i, v, t
