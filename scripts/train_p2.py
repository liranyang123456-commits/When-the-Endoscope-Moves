"""P2: camera-policy shortcut experiment (M2) — raw vs ego-compensated motion.

Design:
  - Freeze the P1 net (stillness + ego heads) for ego estimation.
  - Two verb-classification branches over the SAME rendered pairs:
      raw:  pooled dense flow inside instrument mask
      comp: pooled ego-compensated flow (flow minus predicted-H warp field)
  - Train under one camera policy (A6), evaluate under all three
    {independent, follows, anti} -> policy-shift matrix = shortcut evidence.

Usage: python train_p2.py <cholect50_root> <p1_ckpt> <out_dir>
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

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, "/data/egomotion/code/scripts")
from egomotion.surg_sim import DEFORMS, LAYOUTS, SceneConfig, render_clip  # noqa: E402
from train_stillness import Net, load_textures  # noqa: E402  (reuses P1)

ROOT, CKPT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
PATTERNS = ["sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw"]


def rand_cfg(rng, policy):
    return SceneConfig(
        seed=int(rng.integers(0, 2**31)), n_frames=2,
        ego_level=int(rng.integers(2, 5)),
        static_ratio=float(rng.uniform(0.1, 1.0)),
        deform=DEFORMS[int(rng.integers(0, len(DEFORMS)))],
        deform_mag=float(rng.uniform(2.0, 8.0)),
        layout=LAYOUTS[int(rng.integers(0, len(LAYOUTS)))],
        instruments=[PATTERNS[int(rng.integers(0, len(PATTERNS)))]],
        cam_policy=policy, policy_beta=0.8,
    )


def pooled(flow: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """16-d descriptor of flow inside the mask."""
    fx, fy = flow[..., 0][mask], flow[..., 1][mask]
    if fx.size < 10:
        fx = np.zeros(1); fy = np.zeros(1)
    mag = np.hypot(fx, fy)
    ang = np.arctan2(fy, fx)
    hist = np.histogram(ang, bins=8, range=(-np.pi, np.pi))[0] / max(fx.size, 1)
    q = np.percentile(mag, [25, 50, 75, 95]) if fx.size >= 4 else np.zeros(4)
    return np.concatenate([[fx.mean(), fy.mean(), mag.mean(), mag.std()], q,
                           hist]).astype(np.float32)


def make_sample(rng, textures, policy, net=None):
    cfg = rand_cfg(rng, policy)
    clip = render_clip(cfg, textures[int(rng.integers(0, len(textures)))])
    g1 = cv2.cvtColor(clip["frames"][0], cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(clip["frames"][1], cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mask = clip["instrument_masks"][1]
    feat_raw = pooled(flow, mask)
    # ego compensation with PREDICTED H (frozen P1 net)
    x = np.concatenate([clip["frames"][0][:, :, ::-1], clip["frames"][1][:, :, ::-1]],
                       axis=2).astype(np.float32) / 255.0
    if net is not None:
        with torch.no_grad():
            xt = torch.from_numpy(x.transpose(2, 0, 1))[None].to(DEV)
            _, pts = net(xt)
            pts = pts[0].cpu().numpy().reshape(4, 2)
        cs = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float32)
        Hp, _ = cv2.findHomography(cs, pts)  # predicted prev->cur
        if Hp is not None:
            yy, xx = np.mgrid[0:HIMG, 0:WIMG].astype(np.float32)
            ph = np.stack([xx, yy, np.ones_like(xx)], -1) @ Hp.T.astype(np.float32)
            warp_x = ph[..., 0] / ph[..., 2]
            warp_y = ph[..., 1] / ph[..., 2]
            # residual flow: observed displacement minus camera warp
            res = flow.copy()
            res[..., 0] -= (warp_x - xx)
            res[..., 1] -= (warp_y - yy)
            flow_c = res
        else:
            flow_c = flow
    else:
        flow_c = flow
    feat_comp = pooled(flow_c, mask)
    label = PATTERNS.index(cfg.instruments[0])
    return (torch.tensor(feat_raw), torch.tensor(feat_comp),
            torch.tensor(label))


class Head(nn.Module):
    def __init__(self, d=16, n_cls=len(PATTERNS)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.SiLU(),
                                 nn.Linear(64, n_cls))

    def forward(self, x):
        return self.net(x)


def run(train_policy: str, textures, net, steps=1500, bs=32, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head_r, head_c = Head().to(DEV), Head().to(DEV)
    opt = torch.optim.AdamW(list(head_r.parameters()) + list(head_c.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    t0 = time.time()
    for step in range(steps):
        fr, fc, y = zip(*(make_sample(rng, textures, train_policy, net)
                          for _ in range(bs)))
        Fr = torch.stack(fr).to(DEV); Fc = torch.stack(fc).to(DEV)
        Y = torch.stack(y).to(DEV)
        loss = nn.functional.cross_entropy(head_r(Fr), Y) + \
               nn.functional.cross_entropy(head_c(Fc), Y)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 300 == 0:
            print(f"  [{train_policy}] step {step+1}/{steps} loss={loss.item():.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return head_r, head_c


def evaluate(head_r, head_c, textures, net, policy, n=600, seed=99):
    rng = np.random.default_rng(seed)
    cr = cc = 0
    for _ in range(n):
        fr, fc, y = make_sample(rng, textures, policy, net)
        with torch.no_grad():
            pr = head_r(fr[None].to(DEV)).argmax().item()
            pc = head_c(fc[None].to(DEV)).argmax().item()
        cr += pr == y.item()
        cc += pc == y.item()
    return cr / n, cc / n


def main():
    textures = load_textures(192, ROOT)
    net = Net().to(DEV)
    net.load_state_dict(torch.load(CKPT, map_location=DEV))
    net.eval()
    results = {}
    for train_policy in ("follows", "independent"):
        print(f"\n=== training under policy: {train_policy} ===", flush=True)
        head_r, head_c = run(train_policy, textures, net)
        row = {}
        for test_policy in ("independent", "follows", "anti"):
            acc_r, acc_c = evaluate(head_r, head_c, textures, net, test_policy)
            row[test_policy] = {"raw": round(acc_r, 3), "comp": round(acc_c, 3)}
            print(f"  test[{test_policy:>11}] raw={acc_r:.3f} comp={acc_c:.3f}", flush=True)
        results[train_policy] = row
    (OUT / "p2_results.json").write_text(json.dumps(results, indent=1))
    print(f"\nwrote {OUT}/p2_results.json")


if __name__ == "__main__":
    main()
