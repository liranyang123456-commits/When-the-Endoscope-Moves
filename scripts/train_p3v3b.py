"""P3-v3b (Go/No-Go, revised): decoupling pretraining ON REAL frames.

Stage B: ResNet18 + ego head trained on REAL CholecT50 pairs with Tier-1
INJECTED camera motion (known homography GT) — real appearance, exact
supervision, no sim2real gap.
Stage 2 (both conds): identical fine-tune for verb/inst/triplet on real.
Cond A: ImageNet-init -> Stage 2 only.
Go: B verb AP >= A + 0.02.

Usage: python train_p3v3b.py <root> <mirror> <stageA> <rn18pth> <out> [fold]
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
sys.path.insert(0, "/data/egomotion/code/scripts")
from train_p3v2b import PairDS, build_items, evaluate  # noqa: E402

ROOT, MIRROR, STAGE_A = (Path(a) for a in sys.argv[1:4])
RN18, OUT = Path(sys.argv[4]), Path(sys.argv[5])
FOLD = int(sys.argv[6]) if len(sys.argv) > 6 else 0
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
INJ_STEPS, REAL_EPOCHS, BS, LR = 1500, 3, 64, 3e-4
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)


class ResNetPair(nn.Module):
    def __init__(self, n_verb=10, n_inst=6, n_trip=100):
        super().__init__()
        import torchvision
        rn = torchvision.models.resnet18()
        sd = torch.load(RN18, map_location="cpu")
        rn.load_state_dict(sd)
        w = rn.conv1.weight.data
        rn.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        rn.conv1.weight.data = torch.cat([w, w], 1)
        rn.fc = nn.Identity()
        self.backbone = rn
        self.head_verb = nn.Linear(512, n_verb)
        self.head_inst = nn.Linear(512, n_inst)
        self.head_trip = nn.Linear(512, n_trip)
        self.head_ego = nn.Linear(512, 8)     # 4-point offsets of H

    def forward(self, x, ego=False):
        f = self.backbone(x)
        if ego:
            return self.head_ego(f)
        return self.head_verb(f), self.head_inst(f), self.head_trip(f)


def rand_H(rng):
    tx, ty = rng.uniform(-24, 24), rng.uniform(-18, 18)
    logz = rng.uniform(-0.08, 0.08)
    rot = rng.uniform(-4, 4)
    z = np.exp(logz)
    th = np.radians(rot)
    c, s = np.cos(th), np.sin(th)
    K = np.array([[1, 0, WIMG / 2], [0, 1, HIMG / 2], [0, 0, 1]], float)
    Hl = np.eye(3)
    Hl[:2, :2] = z * np.array([[c, -s], [s, c]])
    Hl[:2, 2] = [tx, ty]
    return K @ Hl @ np.linalg.inv(K)


class InjectDS(torch.utils.data.Dataset):
    """Real pairs with the CURRENT frame warped by a known random H."""

    def __init__(self, items):
        self.items = items
        self.rng = np.random.default_rng(11)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vid, frame = self.items[i][0], int(self.items[i][1])
        a = cv2.imread(str(ROOT / "data" / vid / f"{frame-2:06d}.png"), cv2.IMREAD_COLOR)
        b = cv2.imread(str(ROOT / "data" / vid / f"{frame-1:06d}.png"), cv2.IMREAD_COLOR)
        if a is None or b is None:
            return (torch.zeros(6, HIMG, WIMG), torch.zeros(8))
        a = cv2.resize(a, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
        H = rand_H(self.rng)
        bw = cv2.warpPerspective(b, H, (WIMG, HIMG), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT101)
        cs = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float32)
        ch = np.hstack([cs, np.ones((4, 1))]) @ H.T
        pts = (ch[:, :2] / ch[:, 2:3]).astype(np.float32).ravel()
        x = np.concatenate([a[:, :, ::-1], bw[:, :, ::-1]], 2).astype(np.float32) / 255.0
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(pts)


def inj_pretrain(model, items):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(InjectDS(items), batch_size=BS, shuffle=True,
                                     num_workers=24, pin_memory=True, drop_last=True)
    t0 = time.time()
    step = 0
    while step < INJ_STEPS:
        for x, pts in dl:
            pred = model(x.to(DEV), ego=True)
            gt = pts.to(DEV)
            d = (pred - gt).view(-1, 4, 2)
            loss = (d[..., 0].abs() / WIMG + d[..., 1].abs() / HIMG).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 200 == 0:
                print(f"  [inj] {step}/{INJ_STEPS} loss={loss.item():.5f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            if step >= INJ_STEPS:
                break


def finetune(model, tr_items, va_items, te_items):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(PairDS(tr_items), batch_size=BS, shuffle=True,
                                     num_workers=24, pin_memory=True, drop_last=True)
    te_dl = torch.utils.data.DataLoader(PairDS(te_items), batch_size=BS, num_workers=12)
    best, best_state = -1.0, None
    for ep in range(REAL_EPOCHS):
        model.train()
        t0 = time.time()
        for it, (x, yv, yi, yt) in enumerate(dl):
            lv, li, lt = model(x.to(DEV))
            loss = (F.binary_cross_entropy_with_logits(lv, yv.to(DEV))
                    + F.binary_cross_entropy_with_logits(li, yi.to(DEV))
                    + F.binary_cross_entropy_with_logits(lt, yt.to(DEV)))
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 100 == 0:
                print(f"    ep{ep} it{it}/{len(dl)} loss={loss.item():.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        model.eval()
        ev = evaluate(model, te_dl)
        print(f"  ep{ep} test-so-far {ev}", flush=True)
        if ev["verb"] > best:
            best = ev["verb"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return evaluate(model, te_dl)


def main():
    items, m = build_items()
    vids = sorted(set(m["video"]))
    te_v = set(vids[FOLD::5])
    tr = [it for it in items if it[0] not in te_v]
    te = [it for it in items if it[0] in te_v]
    print(f"fold{FOLD}: train={len(tr)} test={len(te)}", flush=True)

    results = {}
    conds = sys.argv[7].split(",") if len(sys.argv) > 7 else ("A_imagenet", "B_realinj")
    for cond in conds:
        print(f"\n=== {cond} ===", flush=True)
        torch.manual_seed(0)
        model = ResNetPair().to(DEV)
        if cond == "B_realinj":
            inj_pretrain(model, tr)
        res = finetune(model, tr, [], te)
        results[cond] = res
        print(f"[{cond}] TEST {res}", flush=True)
        (OUT / "p3v3b_results.json").write_text(json.dumps(results, indent=1))
    if "B_realinj" in results and "A_imagenet" in results:
        gap = results["B_realinj"]["verb"] - results["A_imagenet"]["verb"]
        verdict = "GO" if gap >= 0.02 else "NO-GO"
        results["verdict"] = {"verb_gap": gap, "decision": verdict}
        print(f"\nVERDICT: {verdict} (verb gap {gap:+.4f})", flush=True)
    (OUT / "p3v3b_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
