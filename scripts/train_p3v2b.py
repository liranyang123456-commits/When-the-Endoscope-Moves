"""P3-v2b: end-to-end fine-tuning on real CholecT50 — sim-pretrain vs random init.

Identical architecture, identical training, identical capacity:
  cond "sim":    encoder initialized from P1 simulator training (stillness+ego)
  cond "random": same Net, random init
Heads: verb(10) + instrument(6) + triplet(100) multi-label on GAP(e3).
This isolates the value of INITIALIZATION (the capacity confound of
P3-v2a's frozen-feature fusion is controlled by construction).

Usage: python train_p3v2b.py <cholect50_root> <mirror_dir> <stageA_dir> <p1_ckpt> <out_dir> [folds=0]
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
from train_stillness import Net  # noqa: E402

ROOT, MIRROR, STAGE_A, CKPT, OUT = (Path(a) for a in sys.argv[1:6])
FOLDS = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else [0]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
EPOCHS, BS, LR = 3, 64, 3e-4
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)


def ap_per_class(y, s):
    aps = np.full(y.shape[1], np.nan)
    for c in range(y.shape[1]):
        t = y[:, c]
        if t.sum() == 0:
            continue
        order = np.argsort(-s[:, c])
        t = t[order]
        prec = np.cumsum(t) / (np.arange(len(t)) + 1)
        aps[c] = float((prec * t).sum() / t.sum())
    return float(np.nanmean(aps)), aps


class FullNet(nn.Module):
    def __init__(self, n_verb=10, n_inst=6, n_trip=100):
        super().__init__()
        self.backbone = Net()
        self.head_verb = nn.Linear(128, n_verb)
        self.head_inst = nn.Linear(128, n_inst)
        self.head_trip = nn.Linear(128, n_trip)

    def feats(self, x):
        b = self.backbone
        s1 = b.e1(x); s2 = b.e2(b.pool(s1)); s3 = b.e3(b.pool(s2))
        return s3

    def forward(self, x):
        f = torch.nn.functional.adaptive_avg_pool2d(self.feats(x), 1).flatten(1)
        return self.head_verb(f), self.head_inst(f), self.head_trip(f)


def load_pair(vid: str, frame: int):
    f_prev = ROOT / "data" / vid / f"{frame - 2:06d}.png"
    f_cur = ROOT / "data" / vid / f"{frame - 1:06d}.png"
    a = cv2.imread(str(f_prev), cv2.IMREAD_COLOR)
    b = cv2.imread(str(f_cur), cv2.IMREAD_COLOR)
    if a is None or b is None:
        return None
    a = cv2.resize(a, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
    return np.concatenate([a[:, :, ::-1], b[:, :, ::-1]], 2).astype(np.float32) / 255.0


class PairDS(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items  # (vid, frame, yv, yi, yt)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vid, frame, yv, yi, yt = self.items[i]
        x = load_pair(vid, int(frame))
        if x is None:
            x = np.zeros((HIMG, WIMG, 6), np.float32)
        return (torch.from_numpy(x.transpose(2, 0, 1)),
                torch.tensor(yv, dtype=torch.float32),
                torch.tensor(yi, dtype=torch.float32),
                torch.tensor(yt, dtype=torch.float32))


def build_items():
    zc = np.load(MIRROR / "clip_embed.npz", allow_pickle=True)
    df = pd.DataFrame({"video": zc["video"], "frame": zc["frame"],
                       "row": np.arange(len(zc["video"]))})
    ego = pd.concat([pd.read_csv(p) for p in sorted(STAGE_A.glob("ego_VID*.csv"))],
                    ignore_index=True)
    ego = ego[ego["ok"] == 1][["video", "frame"]]
    m = df.merge(ego, on=["video", "frame"])
    rows = m["row"].to_numpy()
    Yv, Yi, Yt = zc["Yv"][rows], zc["Yi"][rows], zc["Yt"][rows]
    return [(v, int(f), Yv[i], Yi[i], Yt[i])
            for i, (v, f) in enumerate(zip(m["video"], m["frame"]))], m


def evaluate(model, loader):
    model.eval()
    S = {"verb": [], "inst": [], "trip": []}
    Ys = {"verb": [], "inst": [], "trip": []}
    with torch.no_grad():
        for x, yv, yi, yt in loader:
            lv, li, lt = model(x.to(DEV))
            S["verb"].append(lv.cpu().numpy()); S["inst"].append(li.cpu().numpy())
            S["trip"].append(lt.cpu().numpy())
            Ys["verb"].append(yv.numpy()); Ys["inst"].append(yi.numpy())
            Ys["trip"].append(yt.numpy())
    out = {}
    for k in S:
        s = np.concatenate(S[k]); y = np.concatenate(Ys[k])
        out[k] = ap_per_class(y, s)[0]
    return out


def run_condition(cond: str, tr_items, va_items, te_items):
    torch.manual_seed(0)
    model = FullNet().to(DEV)
    if cond == "sim":
        sd = torch.load(CKPT, map_location=DEV)
        model.backbone.load_state_dict(sd)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(
        PairDS(tr_items), batch_size=BS, shuffle=True, num_workers=24,
        pin_memory=True, drop_last=True)
    va_dl = torch.utils.data.DataLoader(PairDS(va_items), batch_size=BS,
                                        num_workers=12)
    te_dl = torch.utils.data.DataLoader(PairDS(te_items), batch_size=BS,
                                        num_workers=12)
    best, best_state = -1.0, None
    for ep in range(EPOCHS):
        model.train()
        t0 = time.time()
        for it, (x, yv, yi, yt) in enumerate(dl):
            lv, li, lt = model(x.to(DEV))
            loss = (nn.functional.binary_cross_entropy_with_logits(lv, yv.to(DEV))
                    + nn.functional.binary_cross_entropy_with_logits(li, yi.to(DEV))
                    + nn.functional.binary_cross_entropy_with_logits(lt, yt.to(DEV)))
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 100 == 0:
                print(f"    ep{ep} it{it}/{len(dl)} loss={loss.item():.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        ev = evaluate(model, va_dl)
        vscore = ev["verb"] + 0.3 * ev["trip"]
        print(f"  ep{ep} val: {ev}", flush=True)
        if vscore > best:
            best = vscore
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return evaluate(model, te_dl)


def main():
    items, m = build_items()
    vids = sorted(set(m["video"]))
    print(f"items: {len(items)} videos: {len(vids)} folds: {FOLDS}", flush=True)
    results = {}
    for k in FOLDS:
        te_v = set(vids[k::5]); va_v = set(vids[(k + 1) % 5::5]) - te_v
        tr = [it for it in items if it[0] not in te_v and it[0] not in va_v]
        va = [it for it in items if it[0] in va_v]
        te = [it for it in items if it[0] in te_v]
        for cond in ("sim", "random"):
            print(f"[fold{k}:{cond}] train={len(tr)} val={len(va)} test={len(te)}",
                  flush=True)
            res = run_condition(cond, tr, va, te)
            results[f"fold{k}/{cond}"] = res
            print(f"[fold{k}:{cond}] TEST {res}", flush=True)
            (OUT / "p3v2b_results.json").write_text(json.dumps(results, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
