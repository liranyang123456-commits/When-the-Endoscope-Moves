"""Single-frame recognizer under the OFFICIAL CholecT50 benchmark protocol.

Differences from rn50_baseline.py (which reproduces the paper's earlier
Table 6 row and is kept unchanged):
  * official 5-fold cross-validation video lists of CholecT50
    (CAMMA-public/cholect50, ``cholect50-crossval``; Nwoye & Padoy 2022,
    arXiv:2204.05235) instead of vids[k::5]
  * all annotated frames (single-frame model; no consecutive-pair filter)
  * labels I/V/T derived from the triplet labels (as ivtmetrics does)
  * four heads: instrument (6), verb (10), target (15), triplet (100)
  * metric: video-wise AP (ivtmetrics ``compute_video_AP``) and global AP
  * validation = VAL_N videos held out from the training folds (see
    ``split``); epoch selected on validation, never on test (VAL_KEY)
  * the selected weights, test logits and pooled 2048-d features of EVERY
    frame are saved, for the temporal-fusion experiments (temporal_fusion.py)

Usage:
  python rn50_official.py run <cholect50_root> <mirror_dir> <out_dir> [folds=1,2,3,4,5] [epochs=5]
Env: SEED (default 0), BACKBONE (resnet50 | convnext_tiny), WEIGHTS (path),
     VAL_KEY (v|ivt, default v), AUDIT_LIMIT (smoke tests).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import classwise, load_maps, read_multihot, video_map  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
H = W = 448
BS = int(os.environ.get("BS", 32))
LR = float(os.environ.get("LR", 1e-4))
NW = 4
VAL_N = 5
torch.backends.cudnn.benchmark = True
NC = {"i": 6, "v": 10, "t": 15, "ivt": 100}
_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

# CAMMA-public/cholect50 ``cholect50-crossval`` (fold id -> test videos)
CROSSVAL = {
    1: [79, 2, 51, 6, 25, 14, 66, 23, 50, 111],
    2: [80, 32, 5, 15, 40, 47, 26, 48, 70, 96],
    3: [31, 57, 36, 18, 52, 68, 10, 8, 73, 103],
    4: [42, 29, 60, 27, 65, 75, 22, 49, 12, 110],
    5: [78, 43, 62, 35, 74, 1, 56, 4, 13, 92],
}
# CAMMA-public/cholect50 ``cholect45-crossval``: the same five folds without the
# five CholecT50-only videos {92,96,103,110,111}. Used only when SPLIT=t45, so a
# model compared against CholecT45-trained prior work never sees those videos in
# training or test. Default (SPLIT unset / t50) is unchanged.
CROSSVAL_T45 = {k: [v for v in vs if v not in (92, 96, 103, 110, 111)] for k, vs in CROSSVAL.items()}


def crossval(split_name: str | None = None) -> dict:
    name = (split_name or os.environ.get("SPLIT", "t50")).lower()
    return CROSSVAL_T45 if name == "t45" else CROSSVAL


def vname(n: int) -> str:
    return f"VID{n:02d}"


def split(fold: int, split_name: str | None = None):
    """Test = official fold; train = the other four folds in the official
    order; validation = the last VAL_N videos of that training list. SPLIT=t45
    uses the official CholecT45 fold lists (five fewer videos)."""
    cv = crossval(split_name)
    te = [vname(v) for v in cv[fold]]
    tr = [vname(v) for k in sorted(cv) if k != fold for v in cv[k]]
    return tr[:-VAL_N], tr[-VAL_N:], te


def load_frames(root: Path, mirror: Path, maps: np.ndarray):
    idx = pd.read_csv(mirror / "frames448.index.csv")
    rows, vids, frs, Y = [], [], [], []
    for vid, g in idx.groupby("video", sort=True):
        lab = read_multihot(root / "triplet" / f"{vid}.txt", 100)
        for fi, r in zip(g["file_idx"].to_numpy(), g["row"].to_numpy()):
            f = int(fi) + 1                               # 1-based annotation index
            if fi < 0 or f not in lab:
                continue
            rows.append(int(r)); vids.append(vid); frs.append(f); Y.append(lab[f])
    Yt = np.stack(Y)
    comp = lambda col, n: np.stack([Yt[:, maps[:, col] == c].max(1) for c in range(n)], 1)
    items = {"row": np.array(rows), "video": np.array(vids), "frame": np.array(frs),
             "ivt": Yt, "i": comp(1, 6), "v": comp(2, 10), "t": comp(3, 15)}
    print(f"frames: {len(rows)} labelled over {len(set(vids))} videos", flush=True)
    return items


class Net(nn.Module):
    def __init__(self, backbone: str, weights: str | None):
        super().__init__()
        import torchvision
        if backbone == "resnet50":
            m = torchvision.models.resnet50(weights=None)
            if weights:
                m.load_state_dict(torch.load(weights, map_location="cpu"))
            m.fc = nn.Identity()
            d = 2048
        elif backbone == "convnext_tiny":
            m = torchvision.models.convnext_tiny(weights=None)
            if weights:
                m.load_state_dict(torch.load(weights, map_location="cpu"))
            m.classifier[2] = nn.Identity()
            d = 768
        elif backbone == "swin_t":
            m = torchvision.models.swin_t(weights=None)
            if weights:
                m.load_state_dict(torch.load(weights, map_location="cpu"))
            d = m.head.in_features
            m.head = nn.Identity()
        else:
            raise ValueError(backbone)
        self.backbone, self.dim = m, d
        self.heads = nn.ModuleDict({k: nn.Linear(d, n) for k, n in NC.items()})

    def forward(self, x, feats=False):
        f = self.backbone(x)
        out = {k: h(f) for k, h in self.heads.items()}
        return (out, f) if feats else out


def norm(xb):
    return ((xb.to(DEV, non_blocking=True).float().div_(255) - _MEAN) / _STD) \
        .contiguous(memory_format=torch.channels_last)


# Motion-blur augmentation (2026-12-16; AUG_BLUR = probability per training image, 0 = off). A linear blur of
# random length (AUG_BLUR_MAX px at 448) and direction, as camera translation during the exposure; same kernel
# as sim_motion_blur.kernel. Applied on the GPU with one grouped convolution per batch.
AUG_BLUR = float(os.environ.get("AUG_BLUR", "0"))
AUG_BLUR_MAX = int(os.environ.get("AUG_BLUR_MAX", "24"))


def _line_kernel(L: int, theta: float, K: int) -> np.ndarray:
    import cv2
    k = np.zeros((K, K), np.float32)
    c = (K - 1) / 2
    if L <= 0:
        k[int(c), int(c)] = 1.0
        return k
    dx, dy = np.cos(theta) * L / 2, np.sin(theta) * L / 2
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1,
             cv2.LINE_AA)
    return k / k.sum()


def blur_batch(xb_uint8, rng):
    """(B, 3, H, W) uint8 -> normalised float input with motion blur on a random subset."""
    x = xb_uint8.to(DEV, non_blocking=True).float()
    B = x.shape[0]
    K = AUG_BLUR_MAX + 1 if AUG_BLUR_MAX % 2 == 0 else AUG_BLUR_MAX + 2
    on = rng.random(B) < AUG_BLUR
    if on.any():
        Ls = np.where(on, rng.integers(2, AUG_BLUR_MAX + 1, B), 0)
        th = rng.uniform(0, np.pi, B)
        w = torch.from_numpy(np.stack([_line_kernel(int(L), t, K) for L, t in zip(Ls, th)])).to(DEV)
        w = w.repeat_interleave(3, 0)[:, None]
        p = K // 2
        xx = F.pad(x.reshape(1, B * 3, *x.shape[2:]), (p, p, p, p), mode="reflect")
        x = F.conv2d(xx, w, groups=B * 3).reshape(x.shape).round_().clamp_(0, 255)
    return ((x.div_(255) - _MEAN) / _STD).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def infer(model, frames, rows, bs=64, feats=False):
    model.eval()
    L = {k: [] for k in NC}
    Fs = []
    for i in range(0, len(rows), bs):
        x = torch.from_numpy(np.ascontiguousarray(frames[np.sort(rows[i:i + bs])]
                                                  [np.argsort(np.argsort(rows[i:i + bs]))]
                                                  .transpose(0, 3, 1, 2)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, f = model(norm(x), feats=True)
        for k in NC:
            L[k].append(out[k].float().cpu().numpy())
        if feats:
            Fs.append(f.float().cpu().numpy().astype(np.float16))
    model.train()
    L = {k: np.concatenate(v) for k, v in L.items()}
    return (L, np.concatenate(Fs)) if feats else L


def metrics(items, sel, L, null_ivt):
    vid = items["video"][sel]
    out = {}
    for k in NC:
        S = 1 / (1 + np.exp(-L[k]))
        out[k] = video_map(vid, items[k][sel], S)
        out[k + "_global"] = float(np.nanmean(classwise(items[k][sel], S)))
    S = 1 / (1 + np.exp(-L["ivt"]))
    out["ivt_nonull"] = video_map(vid, items["ivt"][sel], S, drop=null_ivt)
    return out


def run(root: Path, mirror: Path, out: Path, folds, epochs):
    out.mkdir(parents=True, exist_ok=True)
    maps = load_maps(root)
    names = [l.split()[1] for l in (root / "dict/triplet.txt").read_text().split("\n") if l.strip()]
    null_ivt = [i for i, n in enumerate(names) if n.endswith("null_verb,null_target")]
    items = load_frames(root, mirror, maps)
    frames = np.load(mirror / "frames448.npy", mmap_mode="r")
    seed = int(os.environ.get("SEED", "0"))
    bb = os.environ.get("BACKBONE", "resnet50")
    wts = os.environ.get("WEIGHTS", "/data/egomotion/data/pretrained/resnet50.pth")
    vkey = os.environ.get("VAL_KEY", "v")
    limit = int(os.environ.get("AUDIT_LIMIT", "0"))
    run_file = out / "runs.json"
    runs = json.loads(run_file.read_text()) if run_file.exists() else {}
    for k in folds:
        key = f"{bb}/fold{k}/seed{seed}"
        if key in runs:
            print(f"skip {key} (done)", flush=True)
            continue
        trv, vav, tev = split(k)
        tr = np.where(np.isin(items["video"], trv))[0]
        va = np.isin(items["video"], vav)
        te = np.isin(items["video"], tev)
        if limit:
            tr = tr[:: max(1, len(tr) // limit)]
        print(f"\n=== {key}: train {len(tr)} ({len(trv)} vids) val {va.sum()} ({vav}) test {te.sum()} ===", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = Net(bb, wts).to(DEV).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
        g = torch.Generator().manual_seed(seed)
        aug_rng = np.random.default_rng(10_000 + seed * 10 + k)
        if AUG_BLUR > 0:
            print(f"motion-blur augmentation: p={AUG_BLUR}, length 2-{AUG_BLUR_MAX} px", flush=True)
        Ytr = {c: torch.from_numpy(items[c][tr]) for c in NC}

        def collate(batch):
            b = np.array(batch)
            r = items["row"][tr[b]]
            o = np.argsort(r)
            x = np.empty((len(b), H, W, 3), np.uint8)
            x[o] = frames[r[o]]
            return torch.from_numpy(x.transpose(0, 3, 1, 2)), torch.from_numpy(b)

        hist, best, best_state = [], -1.0, None
        for ep in range(epochs):
            t0 = time.time()
            perm = torch.randperm(len(tr), generator=g).numpy()
            sampler = [perm[b:b + BS].tolist() for b in range(0, len(perm) - BS + 1, BS)]
            loader = torch.utils.data.DataLoader(list(range(len(tr))), batch_sampler=sampler, num_workers=NW,
                                                 collate_fn=collate, pin_memory=True, persistent_workers=False)
            tot, n = 0.0, 0
            for xb, bi in loader:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = net(blur_batch(xb, aug_rng) if AUG_BLUR > 0 else norm(xb))
                loss = sum(F.binary_cross_entropy_with_logits(o[c].float(), Ytr[c][bi].to(DEV)) for c in NC)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(bi); n += len(bi)
            mv = metrics(items, va, infer(net, frames, items["row"][va]), null_ivt)
            mt = metrics(items, te, infer(net, frames, items["row"][te]), null_ivt)
            hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val": mv, "test": mt,
                         "sec": round(time.time() - t0)})
            print(f"  ep{ep} loss {tot/max(n,1):.4f} | val v {mv['v']:.4f} ivt {mv['ivt']:.4f} | "
                  f"test i {mt['i']:.4f} v {mt['v']:.4f} t {mt['t']:.4f} ivt {mt['ivt']:.4f} ({hist[-1]['sec']}s)", flush=True)
            if mv[vkey] > best:
                best = mv[vkey]
                best_state = copy.deepcopy({kk: vv.detach().cpu() for kk, vv in net.state_dict().items()})
                best_ep = ep
        net.load_state_dict(best_state)
        tag = key.replace("/", "_")
        torch.save(best_state, out / f"ckpt_{tag}.pt")
        allrows = np.arange(len(items["row"]))
        L, Fe = infer(net, frames, items["row"][allrows], feats=True)
        if os.environ.get("SAVE_FEATS", "1") == "1":
            np.save(out / f"feats_{tag}.npy", Fe)
        np.savez_compressed(out / f"logits_{tag}.npz", video=items["video"], frame=items["frame"],
                            **{c: L[c].astype(np.float16) for c in NC})
        runs[key] = {"hist": hist, "selected_epoch": best_ep, "val_key": vkey,
                     "split": {"train": trv, "val": vav, "test": tev},
                     "test_selected": hist[best_ep]["test"]}
        tmp = run_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(runs, indent=1))
        tmp.replace(run_file)
        print(f"[{key}] selected ep{best_ep}: {hist[best_ep]['test']}", flush=True)
        del net, opt, best_state
        torch.cuda.empty_cache()
    np.savez_compressed(out / "frame_index.npz", video=items["video"], frame=items["frame"], row=items["row"])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
            [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "1,2,3,4,5").split(",")],
            int(sys.argv[6]) if len(sys.argv) > 6 else 5)
