"""Upgrade-1 step A: train instrument segmenter on sim GT; pseudo-label real.

1) UNet with instrument-mask head trained on on-the-fly sim clips.
2) Inference over real CholecT50 frames -> confidence-filtered instrument
   crops harvested to /data/egomotion/data/inst_crops/ (png + alpha mask).
Usage: python harvest_inst_crops.py <root> <mirror> <out_dir>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, "/data/egomotion/code/scripts")
from egomotion.surg_sim import DEFORMS, LAYOUTS, SceneConfig, render_clip  # noqa: E402
from train_stillness import Block, load_textures  # noqa: E402

ROOT, MIRROR, OUT = (Path(a) for a in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
torch.manual_seed(0)


class SegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = Block(3, 32); self.e2 = Block(32, 64); self.e3 = Block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.d2 = Block(128 + 64, 64); self.d1 = Block(64 + 32, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s1 = self.e1(x); s2 = self.e2(self.pool(s1)); s3 = self.e3(self.pool(s2))
        u2 = self.d2(torch.cat([F.interpolate(s3, scale_factor=2, mode="bilinear",
                                              align_corners=False), s2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear",
                                              align_corners=False), s1], 1))
        return torch.sigmoid(self.head(u1))[:, 0]


PATTERNS = ("sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw")


def rand_cfg(rng):
    return SceneConfig(seed=int(rng.integers(0, 2**31)), n_frames=1,
                       ego_level=int(rng.integers(0, 5)),
                       static_ratio=float(rng.uniform(0.0, 1.0)),
                       deform=DEFORMS[int(rng.integers(0, len(DEFORMS)))],
                       deform_mag=float(rng.uniform(1.0, 8.0)),
                       layout=LAYOUTS[int(rng.integers(0, len(LAYOUTS)))],
                       instruments=[PATTERNS[int(rng.integers(0, len(PATTERNS)))]],
                       img_size=(HIMG, WIMG))


def main():
    t0 = time.time()
    textures = load_textures(256, ROOT)
    net = SegNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    bs, steps = 48, 3000
    for step in range(1, steps + 1):
        xs, ms = [], []
        for _ in range(bs):
            cfg = rand_cfg(rng)
            clip = render_clip(cfg, textures[int(rng.integers(0, len(textures)))])
            f = clip["frames"][0][:, :, ::-1].astype(np.float32) / 255.0
            xs.append(f.transpose(2, 0, 1))
            ms.append(clip["instrument_masks"][0].astype(np.float32))
        X = torch.from_numpy(np.stack(xs)).to(DEV)
        M = torch.stack([torch.from_numpy(m) for m in ms]).to(DEV)
        pred = net(X)
        loss = F.binary_cross_entropy(pred[:, None] if pred.dim() == 3 else pred,
                                      M[:, None])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            print(f"[seg] {step}/{steps} loss={loss.item():.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
    torch.save(net.state_dict(), OUT / "inst_seg.pt")

    # ---- pseudo-label real frames, harvest crops
    net.eval()
    files = []
    for vd in sorted((ROOT / "data").glob("VID*")):
        fl = sorted(vd.glob("*.png"))
        files += fl[::8]                     # every 8th frame
    print(f"real frames to label: {len(files)}", flush=True)
    n_crop = 0
    B = 128
    for i in range(0, len(files), B):
        batch_paths = files[i:i + B]
        imgs = []
        for p in batch_paths:
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                continue
            imgs.append((p, cv2.resize(im, (WIMG, HIMG), interpolation=cv2.INTER_AREA)))
        if not imgs:
            continue
        X = torch.from_numpy(np.stack(
            [cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
             for _, im in imgs]).transpose(0, 3, 1, 2)).to(DEV)
        with torch.no_grad():
            masks = net(X).cpu().numpy()
        for (p, im), mk in zip(imgs, masks):
            if mk.max() < 0.8 or (mk > 0.5).mean() < 0.005 or (mk > 0.5).mean() > 0.4:
                continue                     # confident, reasonable-size instruments only
            ys, xs2 = np.where(mk > 0.5)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs2.min(), xs2.max() + 1
            if y1 - y0 < 24 or x1 - x0 < 24:
                continue
            crop = im[y0:y1, x0:x1]
            alpha = (mk[y0:y1, x0:x1] * 255).astype(np.uint8)
            cv2.imwrite(str(OUT / f"crop_{n_crop:05d}.png"), crop)
            cv2.imwrite(str(OUT / f"crop_{n_crop:05d}_a.png"), alpha)
            n_crop += 1
        if (i // B) % 20 == 0:
            print(f"  labeled {i+B}/{len(files)} crops={n_crop} ({time.time()-t0:.0f}s)",
                  flush=True)
    print(f"DONE: {n_crop} instrument crops -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
