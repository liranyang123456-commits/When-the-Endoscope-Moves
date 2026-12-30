"""P1: train stillness + ego-motion heads on the S1 simulator (on-the-fly).

Model: small UNet encoder-decoder.
  - staticness head: sigmoid mask R(x)           (supervised exactly in sim)
  - ego head: 8-d corner-offset parametrization of H (relative prev->cur)
Data: random SceneConfig per sample; textures = real CholecT50 frames.
Eval (fixed grid): mask IoU vs alpha; H corner-error vs alpha;
                  vs RANSAC baseline (estimate_ego_motion) on same pairs.

Usage: python train_stillness.py <cholect50_root> <out_dir> [steps]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/data/egomotion/code/src")
from egomotion.ego_estimator import estimate_ego_motion  # noqa: E402
from egomotion.surg_sim import LAYOUTS, DEFORMS, SceneConfig, render_clip  # noqa: E402

ROOT = None   # set in main() from argv (kept importable for reuse)
OUT = None
STEPS = 6000
torch.manual_seed(0)
np.random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320


def load_textures(n=384, root: Path | None = None) -> list[np.ndarray]:
    root = root or ROOT
    files = []
    for vd in sorted((root / "data").glob("VID*")):
        files += list(vd.glob("*.png"))
    idx = np.linspace(0, len(files) - 1, n).astype(int)
    tex = []
    for i in idx:
        t = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if t is not None:
            tex.append(cv2.resize(t, (WIMG, HIMG), interpolation=cv2.INTER_AREA))
    print(f"textures: {len(tex)}")
    return tex


def random_config(rng) -> SceneConfig:
    return SceneConfig(
        seed=int(rng.integers(0, 2**31)),
        n_frames=2,
        ego_level=int(rng.integers(0, 5)),
        static_ratio=float(rng.uniform(0.0, 1.0)),
        deform=DEFORMS[int(rng.integers(0, len(DEFORMS)))],
        deform_mag=float(rng.uniform(1.0, 8.0)),
        layout=LAYOUTS[int(rng.integers(0, len(LAYOUTS)))],
        instruments=[["sweep", "grasp_cycle", "pull", "dissect_oscillate",
                      "insert", "withdraw"][int(rng.integers(0, 6))]],
        img_size=(HIMG, WIMG),
    )


def make_sample(rng, textures):
    cfg = random_config(rng)
    clip = render_clip(cfg, textures[int(rng.integers(0, len(textures)))])
    a = cv2.cvtColor(clip["frames"][0], cv2.COLOR_BGR2RGB)
    b = cv2.cvtColor(clip["frames"][1], cv2.COLOR_BGR2RGB)
    x = np.concatenate([a, b], axis=2).astype(np.float32) / 255.0
    mask = clip["static_masks"][1].astype(np.float32)
    Hrel = clip["ego_H"][1] @ np.linalg.inv(clip["ego_H"][0])
    cs = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float32)
    ch = np.hstack([cs, np.ones((4, 1))]) @ Hrel.astype(np.float64).T
    pts = (ch[:, :2] / ch[:, 2:3]).astype(np.float32)
    return (torch.from_numpy(x.transpose(2, 0, 1)),
            torch.from_numpy(mask[None]), torch.from_numpy(pts), cfg)


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
                                 nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    """UNet-ish: shared encoder, staticness decoder + ego corner head."""

    def __init__(self, cin=6):
        super().__init__()
        self.e1 = Block(cin, 32); self.e2 = Block(32, 64); self.e3 = Block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.d2 = Block(128 + 64, 64); self.d1 = Block(64 + 32, 32)
        self.mask_head = nn.Conv2d(32, 1, 1)
        self.ego_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 8))

    def forward(self, x):
        s1 = self.e1(x); s2 = self.e2(self.pool(s1)); s3 = self.e3(self.pool(s2))
        u2 = self.d2(torch.cat([F.interpolate(s3, scale_factor=2, mode="bilinear",
                                              align_corners=False), s2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear",
                                              align_corners=False), s1], 1))
        return torch.sigmoid(self.mask_head(u1))[:, 0], self.ego_head(s3)


def ego_loss(pred_pts, gt_pts):
    """Normalized corner reprojection L1 (image-size invariant)."""
    pred_pts = pred_pts.view(-1, 4, 2)
    d = pred_pts - gt_pts
    return (d[..., 0].abs() / WIMG + d[..., 1].abs() / HIMG).mean()


def corner_err_px(pred_pts, gt_pts):
    return float(np.linalg.norm((pred_pts - gt_pts), axis=-1).mean())


def main():
    global ROOT, OUT, STEPS
    ROOT = Path(sys.argv[1])
    OUT = Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 3:
        STEPS = int(sys.argv[3])
    textures = load_textures()
    net = Net().to(DEV)
    ckpt = OUT / "stillness_net.pt"
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location=DEV))
        print("loaded checkpoint — skipping training", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    bs = 48

    # fixed eval grid
    eval_cases = []
    erng = np.random.default_rng(42)
    for alpha in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        cases = [make_sample(erng, textures) for _ in range(24)]
        # force alpha on these samples
        cases = []
        for k in range(24):
            cfg = SceneConfig(seed=1000 + k, n_frames=2, ego_level=1 + k % 4,
                              static_ratio=alpha, deform="breathing", deform_mag=4.0,
                              layout="scattered", instruments=["sweep"],
                              img_size=(HIMG, WIMG))
            clip = render_clip(cfg, textures[k % len(textures)])
            a = cv2.cvtColor(clip["frames"][0], cv2.COLOR_BGR2RGB)
            b = cv2.cvtColor(clip["frames"][1], cv2.COLOR_BGR2RGB)
            x = np.concatenate([a, b], 2).astype(np.float32) / 255.0
            Hrel = clip["ego_H"][1] @ np.linalg.inv(clip["ego_H"][0])
            cs = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float32)
            ch = np.hstack([cs, np.ones((4, 1))]) @ Hrel.astype(np.float64).T
            cases.append((x, clip["static_masks"][1].astype(np.float32),
                          (ch[:, :2] / ch[:, 2:3]).astype(np.float32), clip))
        eval_cases.append((alpha, cases))

    print(f"training {STEPS} steps, bs={bs} on {DEV}", flush=True)
    t0 = time.time()
    step = 0
    while step < STEPS and not ckpt.exists():
        xs, ms, ps = [], [], []
        for _ in range(bs):
            x, m, p, _cfg = make_sample(rng, textures)
            xs.append(x); ms.append(m); ps.append(p)
        X = torch.stack(xs).to(DEV); M = torch.stack(ms).to(DEV)
        P = torch.stack(ps).to(DEV)
        mask_pred, pts_pred = net(X)
        l_mask = F.binary_cross_entropy(mask_pred[:, None], M, reduction="none")
        l_mask = (l_mask * (1 + 2 * M)).mean()          # upweight still pixels
        l_ego = ego_loss(pts_pred, P)
        loss = l_mask + 0.5 * l_ego
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1
        if step % 100 == 0:
            print(f"[{step}/{STEPS}] lmask={l_mask.item():.4f} "
                  f"lego={l_ego.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(net.state_dict(), OUT / "stillness_net.pt")  # no-op if resumed
    net.eval()

    print("\n===== eval: mask IoU & ego error vs alpha (learned vs RANSAC) =====")
    rows = {}
    with torch.no_grad():
        for alpha, cases in eval_cases:
            ious, lerr, rerr = [], [], []
            for x, gt_mask, gt_pts, clip in cases:
                xt = torch.from_numpy(x.transpose(2, 0, 1))[None].to(DEV)
                mp, pp = net(xt)
                mp = (mp[0].cpu().numpy() > 0.5)
                inter = (mp & (gt_mask > 0.5)).sum()
                union = (mp | (gt_mask > 0.5)).sum()
                ious.append(inter / max(union, 1))
                pp = pp[0].cpu().numpy().reshape(4, 2)
                lerr.append(corner_err_px(pp, gt_pts))
                # RANSAC baseline on the same pair
                g1 = cv2.cvtColor(clip["frames"][0], cv2.COLOR_BGR2GRAY)
                g2 = cv2.cvtColor(clip["frames"][1], cv2.COLOR_BGR2GRAY)
                est = estimate_ego_motion(g1, g2)
                if est.ok and est.H is not None:
                    cs = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float64)
                    ch = np.hstack([cs, np.ones((4, 1))]) @ est.H.astype(np.float64).T
                    pe = (ch[:, :2] / ch[:, 2:3])
                    rerr.append(corner_err_px(pe.astype(np.float32), gt_pts))
            rows[alpha] = {"mask_iou": float(np.mean(ious)),
                           "ego_err_learned_px": float(np.mean(lerr)),
                           "ego_err_ransac_px": float(np.mean(rerr)) if rerr else None,
                           "ransac_ok_rate": len(rerr) / len(cases)}
            print(f"alpha={alpha:>4}: IoU={np.mean(ious):.3f} "
                  f"learned={np.mean(lerr):5.2f}px ransac={np.mean(rerr) if rerr else float('nan'):5.2f}px "
                  f"(ransac ok {len(rerr)}/{len(cases)})")
    (OUT / "p1_results.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {OUT}/p1_results.json")


if __name__ == "__main__":
    main()
