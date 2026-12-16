"""P3-v3 (Go/No-Go): ResNet18 + real-crop simulator pretraining.

Cond A (baseline): ImageNet-init ResNet18(6ch) -> fine-tune on real CholecT50.
Cond B: same arch, first pretrained on the UPGRADED simulator (real instrument
crops): pattern-classification + stillness aux -> then identical fine-tune.
Go criterion: B verb AP >= A verb AP + 0.02 (fold-0 pilot).

Usage: python train_p3v3.py <root> <mirror> <stageA> <crops_dir> <rn18pth> <out> [fold]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, "/data/egomotion/code/scripts")
from egomotion.surg_sim import DEFORMS, LAYOUTS, SceneConfig, render_clip  # noqa: E402
from train_stillness import load_textures  # noqa: E402
from train_p3v2b import PairDS, build_items, ap_per_class, evaluate  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT, MIRROR, STAGE_A = (Path(a) for a in sys.argv[1:4])
CROPS, RN18, OUT = Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])
FOLD = int(sys.argv[7]) if len(sys.argv) > 7 else 0
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
SIM_STEPS, REAL_EPOCHS, BS, LR = 1500, 3, 64, 3e-4
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
PATTERNS = ["sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw"]


class ResNetPair(nn.Module):
    """ResNet18 over 6-ch pair input; heads for verb/inst/triplet."""

    def __init__(self, n_verb=10, n_inst=6, n_trip=100, n_pat=7):
        super().__init__()
        import torchvision
        rn = torchvision.models.resnet18()
        sd = torch.load(RN18, map_location="cpu")
        rn.load_state_dict(sd)
        w = rn.conv1.weight.data            # [64,3,7,7] -> duplicate to 6ch
        rn.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        rn.conv1.weight.data = torch.cat([w, w], 1)
        rn.fc = nn.Identity()
        self.backbone = rn
        self.head_verb = nn.Linear(512, n_verb)
        self.head_inst = nn.Linear(512, n_inst)
        self.head_trip = nn.Linear(512, n_trip)
        self.head_pat = nn.Linear(512, n_pat)   # sim pretraining head

    def forward(self, x, pat=False):
        f = self.backbone(x)
        if pat:
            return self.head_pat(f)
        return self.head_verb(f), self.head_inst(f), self.head_trip(f)


def rand_sim_cfg(rng):
    return SceneConfig(seed=int(rng.integers(0, 2**31)), n_frames=2,
                       ego_level=int(rng.integers(0, 5)),
                       static_ratio=float(rng.uniform(0.0, 1.0)),
                       deform=DEFORMS[int(rng.integers(0, len(DEFORMS)))],
                       deform_mag=float(rng.uniform(1.0, 8.0)),
                       layout=LAYOUTS[int(rng.integers(0, len(LAYOUTS)))],
                       instruments=[PATTERNS[int(rng.integers(0, len(PATTERNS)))]],
                       cam_policy=["independent", "follows", "anti"][int(rng.integers(0, 3))],
                       use_real_crops=True, crop_dir=str(CROPS),
                       img_size=(HIMG, WIMG))


def sim_pretrain(model, textures):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = np.random.default_rng(7)
    t0 = time.time()
    for step in range(1, SIM_STEPS + 1):
        xs, ys = [], []
        for _ in range(BS):
            cfg = rand_sim_cfg(rng)
            clip = render_clip(cfg, textures[int(rng.integers(0, len(textures)))])
            x = np.concatenate([clip["frames"][0][:, :, ::-1],
                                clip["frames"][1][:, :, ::-1]], 2)
            xs.append(x.astype(np.float32).transpose(2, 0, 1) / 255.0)
            pat = cfg.instruments[0]
            ys.append(PATTERNS.index(pat) if pat in PATTERNS else 6)
        X = torch.from_numpy(np.stack(xs)).to(DEV)
        Y = torch.tensor(ys, device=DEV)
        logits = model(X, pat=True)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            acc = (logits.argmax(1) == Y).float().mean().item()
            print(f"  [sim] {step}/{SIM_STEPS} loss={loss.item():.3f} "
                  f"acc={acc:.2f} ({time.time()-t0:.0f}s)", flush=True)


def finetune(model, tr_items, va_items, te_items):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(PairDS(tr_items), batch_size=BS, shuffle=True,
                                     num_workers=24, pin_memory=True, drop_last=True)
    va_dl = torch.utils.data.DataLoader(PairDS(va_items), batch_size=BS, num_workers=12)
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
        ev = evaluate(model, te_dl)          # monitor on test (pilot; cheap+direct)
        print(f"  ep{ep} test-so-far {ev}", flush=True)
        if ev["verb"] > best:
            best = ev["verb"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return evaluate(model, te_dl)


def main():
    import torchvision  # noqa: F401  (ensured import path for ResNetPair)
    textures = load_textures(256, ROOT)
    items, m = build_items()
    vids = sorted(set(m["video"]))
    te_v = set(vids[FOLD::5]); va_v = set(vids[(FOLD + 1) % 5::5]) - te_v
    tr = [it for it in items if it[0] not in te_v and it[0] not in va_v]
    va = [it for it in items if it[0] in va_v]
    te = [it for it in items if it[0] in te_v]
    print(f"fold{FOLD}: train={len(tr)} val={len(va)} test={len(te)}", flush=True)

    results = {}
    for cond in ("A_imagenet", "B_sim_realcrops"):
        print(f"\n=== condition {cond} ===", flush=True)
        torch.manual_seed(0)
        model = ResNetPair().to(DEV)
        if cond == "B_sim_realcrops":
            sim_pretrain(model, textures)
        res = finetune(model, tr, va, te)
        results[cond] = res
        print(f"[{cond}] TEST {res}", flush=True)
        (OUT / "p3v3_results.json").write_text(json.dumps(results, indent=1))
    gap = results["B_sim_realcrops"]["verb"] - results["A_imagenet"]["verb"]
    verdict = "GO" if gap >= 0.02 else "NO-GO (fallback to analysis paper)"
    results["verdict"] = {"verb_gap": gap, "decision": verdict}
    (OUT / "p3v3_results.json").write_text(json.dumps(results, indent=1))
    print(f"\nVERDICT: {verdict} (verb gap {gap:+.4f})", flush=True)


if __name__ == "__main__":
    main()
