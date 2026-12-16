"""Generate a tiny synthetic 'surgical' dataset for pipeline smoke testing.

Simulates an endoscopic view: textured tissue background (static or slowly
deforming) + a moving 'instrument' rectangle. A camera trajectory is injected
with ground truth (GT). Two action classes are simulated by the instrument's
motion pattern (translate vs wiggle), so the diagnostic pipeline
(loader -> ego estimation -> binning -> AP) can run end-to-end offline.
"""

from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from egomotion.inject import inject_sequence  # noqa: E402


def textured_background(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.uniform(40, 90, (h // 8, w // 8, 3))
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    for _ in range(12):  # vessel-like structures
        p0 = (rng.integers(0, w), rng.integers(0, h))
        p1 = (p0[0] + rng.integers(-w // 3, w // 3), p0[1] + rng.integers(-h // 3, h // 3))
        cv2.line(img, tuple(map(int, p0)), tuple(map(int, p1)),
                 (int(rng.integers(20, 60)), 20, 20), thickness=int(rng.integers(2, 6)))
    return img.astype(np.uint8)


def make_clip(n_frames: int, action: str, seed: int,
              h: int = 256, w: int = 320) -> tuple[list[np.ndarray], np.ndarray]:
    """Return (frames, instrument_mask) with no camera motion (added later)."""
    rng = np.random.default_rng(seed)
    bg = textured_background(h, w, seed)
    iw, ih = 90, 24
    x, y = w // 3, h // 2
    frames, masks = [], []
    for t in range(n_frames):
        if action == "translate":      # class 1: lateral sweep
            xx = x + int(60 * np.sin(2 * np.pi * t / n_frames))
            yy = y + int(10 * np.sin(4 * np.pi * t / n_frames))
        else:                          # class 2: in-place wiggle (grasp-like)
            xx = x + int(6 * rng.standard_normal())
            yy = y + int(20 * np.sin(6 * np.pi * t / n_frames))
        frame = bg.copy()
        mask = np.zeros((h, w), dtype=np.uint8)
        x0, y0 = max(0, xx), max(0, yy)
        x1, y1 = min(w, xx + iw), min(h, yy + ih)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (140, 150, 160), -1)
        cv2.rectangle(frame, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), (90, 100, 110), -1)
        mask[y0:y1, x0:x1] = 255
        frames.append(frame)
        masks.append(mask)
    return frames, np.stack(masks)


def main(out_dir: pathlib.Path, n_clips: int = 12, n_frames: int = 40) -> None:
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    rows = []
    clip_id = 0
    for level, (tx, ty, logz, rot) in enumerate(
            [(2, 2, 0.005, 0.3), (8, 8, 0.02, 1.2), (20, 20, 0.05, 3.0)]):
        for k in range(n_clips // 3):
            action = "translate" if k % 2 == 0 else "wiggle"
            frames, masks = make_clip(n_frames, action, seed=1000 + clip_id)
            warped, gts = inject_sequence(frames, tx, ty, logz, rot, seed=clip_id)
            vid = f"VID{clip_id:02d}"
            vdir = out_dir / "data" / vid
            vdir.mkdir(exist_ok=True)
            for i, f in enumerate(warped):
                cv2.imwrite(str(vdir / f"{i:06d}.png"), f)
            # 'labels': frame_idx(1-based), triplet id (1=translate, 2=wiggle)
            with open(out_dir / f"{vid}.txt", "w") as fh:
                for i in range(n_frames):
                    fh.write(f"{i + 1} {1 if action == 'translate' else 2}\n")
            np.savez(out_dir / f"{vid}_meta.npz", masks=masks,
                     gt_h=np.stack(gts), level=level)
            rows.append((vid, action, level))
            clip_id += 1
    print(f"generated {clip_id} clips x {n_frames} frames -> {out_dir}")
    for r in rows[:6]:
        print("  ", r)


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve()
    root = here.parents[2]
    main(root / "data" / "smoke")
