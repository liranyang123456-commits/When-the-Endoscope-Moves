"""Literature-spec recognition baseline: single-frame ResNet-50 at 448x448.

Purpose: the audit (Sec. 7.3) uses a compact two-frame 240x320 encoder
because its routes need matched controls; Table 6 positions it against
published methods. This script adds the missing piece --- the same
recognition task trained the way the published single-frame methods are
(single frame, 448x448, ResNet-50, ImageNet init, BCE multi-label, official
5-fold video CV, epoch by validation verb AP) --- and reports AP by quintile
of the per-pair median apparent motion (Stage-A v2), so the "recognition does
not degrade with camera motion" finding is tested on a model in the
literature's capacity class. Not a route/control audit; no decoupling here.

Usage:
  python rn50_baseline.py cache <cholect50_root> <mirror_dir> [workers]
  python rn50_baseline.py run   <cholect50_root> <mirror_dir> <rn50.pth> <out_dir> [folds] [epochs]
  python rn50_baseline.py bins  <cholect50_root> <mirror_dir> <stageA_dir> <out_dir>
Env AUDIT_LIMIT strides items (smoke tests only).
Outputs: <mirror>/frames448.npy (+.index.csv); <out>/runs.json, bins.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, "/data/egomotion/code/scripts")
from audit_e2e import NW, TASKS, _decode_named, load_items, ap_per_class, select  # noqa: E402

DEV = "cuda"
H = W = 448
BS = 32
LR = 1e-4
torch.backends.cudnn.benchmark = True
N_VERB, N_INST, N_TRIP = 10, 6, 100
_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def stage_cache(root: Path, mirror: Path, workers: int = 10):
    path, idx_path = mirror / "frames448.npy", mirror / "frames448.index.csv"
    if path.exists() and idx_path.exists():
        print("frames448 cache exists", flush=True)
        return
    vids = sorted(p.name for p in (root / "data").glob("VID*"))
    n_by, off, total = {}, {}, 0
    for v in vids:
        n_by[v] = len(list((root / "data" / v).glob("*.png")))
        off[v] = total
        total += n_by[v]
    print(f"caching {total} frames at {W}x{H} -> {path}", flush=True)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(total, H, W, 3))
    jobs = [(str(root / "data" / v), a, min(a + 100, n_by[v]), H, W)
            for v in vids for a in range(0, n_by[v], 100)]
    t0 = time.time()
    with Pool(workers) as pool:
        for i, (v, a, arr) in enumerate(pool.imap_unordered(_decode_named, jobs, chunksize=4), 1):
            mm[off[v] + a: off[v] + a + len(arr)] = arr
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    mm.flush()
    import csv
    with open(idx_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "file_idx", "row"])
        for v in vids:
            files = sorted((root / "data" / v).glob("*.png"))
            for i, f in enumerate(files):
                w.writerow([v, int(f.stem) if f.stem.isdigit() else -1, off[v] + i])
    print(f"cache done ({time.time()-t0:.0f}s)", flush=True)


class R50(nn.Module):
    def __init__(self, p):
        super().__init__()
        import torchvision
        rn = torchvision.models.resnet50(weights=None)
        rn.load_state_dict(torch.load(p, map_location="cpu"))
        rn.fc = nn.Identity()
        self.backbone = rn
        self.head_verb = nn.Linear(2048, N_VERB)
        self.head_inst = nn.Linear(2048, N_INST)
        self.head_trip = nn.Linear(2048, N_TRIP)

    def forward(self, x):
        f = self.backbone(x)
        return self.head_verb(f), self.head_inst(f), self.head_trip(f)


def make_collate(frames):
    def collate(batch):
        c = np.array([b[0] for b in batch])
        x = np.ascontiguousarray(frames[c])
        return (torch.from_numpy(x.transpose(0, 3, 1, 2)),
                torch.from_numpy(np.stack([b[1] for b in batch])),
                torch.from_numpy(np.stack([b[2] for b in batch])),
                torch.from_numpy(np.stack([b[3] for b in batch])))
    return collate


@torch.no_grad()
def evaluate(model, frames, items, sel, bs=48):
    model.eval()
    S = {t: [] for t in TASKS}
    Y = {"verb": items["Yv"][sel], "inst": items["Yi"][sel], "trip": items["Yt"][sel]}
    cur = items["cur"][sel]
    logits = []
    for i in range(0, len(cur), bs):
        x = torch.from_numpy(np.ascontiguousarray(frames[cur[i:i + bs]].transpose(0, 3, 1, 2)))
        x = ((x.to(DEV).float().div_(255) - _MEAN) / _STD).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lv, li, lt = model(x)
        for t, l in (("verb", lv), ("inst", li), ("trip", lt)):
            S[t].append(l.float().cpu().numpy())
        logits.append(np.concatenate([lv.float().cpu().numpy(), li.float().cpu().numpy(),
                                       lt.float().cpu().numpy()], 1))   # (B, 10+6+100)
    model.train()
    return {t: ap_per_class(Y[t], np.concatenate(S[t]))[0] for t in TASKS}, np.concatenate(logits)


def stage_run(root, mirror, rn50, out, folds, epochs):
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(root, mirror)
    limit = int(os.environ.get("AUDIT_LIMIT", "0"))
    if limit:
        step = int(np.ceil(len(items["video"]) / limit))
        for k in ("prev", "cur", "video", "frame", "Yv", "Yi", "Yt"):
            items[k] = items[k][::step]
    frames = np.load(mirror / "frames448.npy", mmap_mode="r")
    run_file = out / "runs.json"
    runs = json.loads(run_file.read_text()) if run_file.exists() else {}
    vids = sorted(set(items["video"]))
    for k in folds:
        te_v, va_v = set(vids[k::5]), set(vids[(k + 1) % 5::5]) - set(vids[k::5])
        te = np.isin(items["video"], list(te_v))
        va = np.isin(items["video"], list(va_v))
        tr = ~(te | va)
        s_ = int(os.environ.get("RN50_SEED", "0"))
        key = f"fold{k}/seed{s_}" if s_ else f"fold{k}"
        if key in runs:
            continue
        print(f"\n=== r50448 {key}: train={int(tr.sum())} val={int(va.sum())} test={int(te.sum())} ===", flush=True)
        torch.manual_seed(s_)
        net = R50(rn50).to(DEV).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
        data = [(int(items["cur"][i]), items["Yv"][i], items["Yi"][i], items["Yt"][i])
                for i in np.where(tr)[0]]
        g = torch.Generator(device="cpu").manual_seed(s_)
        collate = make_collate(frames)
        hist = []
        for ep in range(epochs):
            t0 = time.time()
            pp = torch.randperm(len(data), generator=g).numpy()
            sampler = [pp[b:b + BS].tolist() for b in range(0, len(pp) - BS + 1, BS)]
            loader = torch.utils.data.DataLoader(data, batch_sampler=sampler, num_workers=NW,
                                                 collate_fn=collate, pin_memory=True)
            net.train()
            run, nb = 0.0, 0
            for xb, yv, yi, yt in loader:
                x = ((xb.to(DEV, non_blocking=True).float().div_(255) - _MEAN) / _STD) \
                    .contiguous(memory_format=torch.channels_last)
                yv, yi, yt = (t.to(DEV, non_blocking=True) for t in (yv, yi, yt))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lv, li, lt = net(x)
                loss = (F.binary_cross_entropy_with_logits(lv.float(), yv)
                        + F.binary_cross_entropy_with_logits(li.float(), yi)
                        + F.binary_cross_entropy_with_logits(lt.float(), yt))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                run += float(loss.item()) * len(yv)
                nb += len(yv)
            va_m, _ = evaluate(net, frames, items, va)
            te_m, te_lg = evaluate(net, frames, items, te)
            hist.append({"epoch": ep, "train_loss": run / max(nb, 1), "val": va_m, "test": te_m,
                         "sec": round(time.time() - t0)})
            print(f"    ep{ep}: train {run/max(nb,1):.4f} | val {va_m} | test {te_m} ({hist[-1]['sec']}s)", flush=True)
            np.savez_compressed(out / f"logits_{key.replace('/', '_')}.npz", video=items["video"][te],
                                frame=items["frame"][te], logits=te_lg.astype(np.float16))
        runs[key] = {"hist": hist}
        tmp = run_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(runs))
        tmp.replace(run_file)
        print(f"[{key}] selected-by-val: {select(hist)}", flush=True)


def stage_bins(root, mirror, stageA, out):
    """AP by quintile of the per-pair median apparent motion, all folds pooled."""
    runs = json.loads((out / "runs.json").read_text())
    items = load_items(root, mirror)
    lab = {(v, int(f)): (yv, yi, yt) for v, f, yv, yi, yt in
           zip(items["video"], items["frame"], items["Yv"], items["Yi"], items["Yt"])}
    ego = pd.read_csv(stageA / os.environ.get("EGO_CSV", "ego_metrics_v2.csv")).set_index(["video", "frame"])
    L, FM, Vv, Ff = [], [], [], []
    for k in runs:
        z = np.load(out / f"logits_{k.replace('/', '_')}.npz")
        ix = ego.index.get_indexer([*zip(z["video"], z["frame"].astype(int))])
        fm = ego["flow_med"].to_numpy()[ix]
        m = np.isfinite(fm)
        L.append(z["logits"][m]); FM.append(fm[m]); Vv.append(z["video"][m]); Ff.append(z["frame"][m])
    L, FM, Vv, Ff = np.concatenate(L), np.concatenate(FM), np.concatenate(Vv), np.concatenate(Ff)
    YVs = np.stack([lab[(v, int(f))][0] for v, f in zip(Vv, Ff)])
    YIs = np.stack([lab[(v, int(f))][1] for v, f in zip(Vv, Ff)])
    YTs = np.stack([lab[(v, int(f))][2] for v, f in zip(Vv, Ff)])
    edges = np.quantile(FM, [0.2, 0.4, 0.6, 0.8])
    bins = np.searchsorted(edges, FM, side="right")
    res = {"n": int(len(FM)), "edges": edges.tolist(), "overall": {}, "by_bin": {}}
    SL = {"verb": slice(0, 10), "inst": slice(10, 16), "trip": slice(16, 116)}
    for t, Y in (("verb", YVs), ("inst", YIs), ("trip", YTs)):
        sc = L[:, SL[t]].astype(np.float32)
        res["overall"][t] = ap_per_class(Y, sc)[0]
        res["by_bin"][t] = [ap_per_class(Y[bins == b], sc[bins == b])[0] for b in range(5)]
    (out / os.environ.get("BINS_JSON", "bins.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "cache":
        stage_cache(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10)
    elif st == "run":
        stage_run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]),
                  [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "0,1,2,3,4").split(",")],
                  int(sys.argv[7]) if len(sys.argv) > 7 else 5)
    elif st == "bins":
        stage_bins(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
