"""End-to-end transfer audit under a leak-free protocol.

Routes, each against a matched control (same architecture, same training):
  R3  initialisation: UNet backbone initialised from the simulator-trained
      stillness/ego network  vs  random initialisation
  R5  sequential ego pretraining on REAL frames: ResNet18 pair encoder
      pretrained to regress INJECTED camera warps (the two frames of a pair
      come from the same real frame, so the true scene change is zero and the
      warp GT exact; zero sim-to-real appearance gap)  vs  ImageNet init.
  R6  camera-motion augmentation: the recognizer is fine-tuned on pairs with an
      extra injected camera step  vs  fine-tuning without augmentation
Every rn18 model is moreover evaluated on the test set under ADDITIONAL
injected camera motion (INJ_LEVELS), which measures how recognition degrades
with ego-motion and which route makes it robust.

Injection and the endoscope aperture. The circular view of the endoscope is
fixed in the image; only the content moves behind it. Warping whole frames
(including the black surround) would move the rim and hand the network a
trivial cue (compare rim positions). All injected pairs therefore go through a
per-sample FIXED window: the bright view of the frame eroded by INJ_ERODE px,
applied identically to both frames, so that neither the rim nor the surround
moves and no black enters the view.

Protocol (pre-specified):
  * items = ALL consecutive labelled frame pairs of CholecT50 (no ego gate)
  * 5 video folds; for fold k the test videos are vids[k::5], the validation
    videos vids[(k+1)%5::5]; the epoch is chosen by VALIDATION verb AP, never
    on the test set; all per-epoch validation/test metrics are stored
  * several seeds; a route and its control share seed, split and heads init
  * v1 of this experiment (train_p3v3b.py) selected the epoch on the test set,
    regressed absolute corner coordinates (pretraining never converged: its
    loss stayed above the predict-no-motion baseline) and ran one fold.

Usage:
  python audit_e2e.py cache <cholect50_root> <mirror_dir>
  python audit_e2e.py run <cholect50_root> <mirror_dir> <rn18.pth> <p1_ckpt> <calib.json> <out_dir> <rn18|unet> [folds=0,1,2,3,4] [seeds=0,1,2] [epochs=5]
  python audit_e2e.py summarize <out_dir>
Outputs: <mirror>/frames240.npy (+ .index.csv); <out>/runs_<model>.json; <out>/summary.json
Env AUDIT_LIMIT=<n> subsamples the items (smoke tests only);
    AUDIT_CONDS=<c1,c2> restricts the conditions; AUDIT_TAG=<t> writes
    runs_<model><t>.json (parallel processes); AUDIT_INJ=0 disables the
    injected-motion evaluation; AUDIT_INJ_STEPS=<n> overrides the pretraining
    length (smoke tests).
"""
from __future__ import annotations

import csv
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomotion.ego_estimator import apply_h  # noqa: E402
from egomotion.labels import load_labels  # noqa: E402
from egomotion.stillnet import StillNet  # noqa: E402
from egomotion.surg_sim import similitude  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
BS, LR = 64, 3e-4
torch.backends.cudnn.benchmark = True
NW = 4                                    # data-loading (gather) workers
INJ_STEPS = 4000                         # ego pretraining steps per fold
N_VERB, N_INST, N_TRIP = 10, 6, 100
TASKS = ("verb", "inst", "trip")
_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
# rn18b: R5 with the stronger pretraining configuration (AUDIT_EGO_LR), against the same control
FAMILIES = ("rn18aug", "rn18aug0", "rn18c", "rn18b", "rn18", "unet")
CONDS = {"rn18": ("A_imagenet", "B_realinj"), "unet": ("random", "sim"),
         "rn18aug": ("C_aug",), "rn18b": ("B_realinj",), "rn18c": ("B_realinj",),
         "rn18aug0": ("C_aug",)}          # route C ablation: no clean pairs (AUDIT_P_ZERO=0)
ROUTES = {"rn18": ("B_realinj", "A_imagenet"), "unet": ("sim", "random"),
          "rn18aug": ("C_aug", "A_imagenet"), "rn18b": ("B_realinj", "A_imagenet"),
          "rn18c": ("B_realinj", "A_imagenet"), "rn18aug0": ("C_aug", "A_imagenet")}
P_ZERO = float(__import__("os").environ.get("AUDIT_P_ZERO", 1.0 / 3.0))  # share of clean pairs (route C)


# ----------------------------------------------------------------- frame cache
CACHES = {"frames240": (240, 320),          # recognition inputs (full frame)
          "frames384": (288, 384)}          # wider field of view for motion injection
MARGIN = {"frames384": (24, 32)}            # (dy, dx) crop margins down to 240x320
MAX_INJ_PX = 16.0                           # largest injected step: ~p99 of the real per-step motion at 240-px height
INJ_ERODE = 24                               # erosion (px) of the fixed view window used for injection
INJ_LEVELS = (0.0, 5.6, 11.2, 16.0)          # test-time injected ego steps, px at 320x240 (real median = 5.6)
INJ_LEVELS_STR = [f"{l:g}" for l in INJ_LEVELS]


def _decode_chunk(args):
    vid_dir, a, b, H, W = args
    files = sorted(Path(vid_dir).glob("*.png"))[a:b]
    out = []
    for f in files:
        im = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if im is None:
            im = np.zeros((H, W, 3), np.uint8)
        elif im.shape[:2] != (H, W):
            interp = cv2.INTER_AREA if im.shape[0] > H else cv2.INTER_LINEAR
            im = cv2.resize(im, (W, H), interpolation=interp)
        out.append(im[:, :, ::-1])                     # RGB
    return a, np.stack(out) if out else np.zeros((0, H, W, 3), np.uint8)


def _decode_named(args):
    vid_dir, a, b, H, W = args
    a2, arr = _decode_chunk((vid_dir, a, b, H, W))
    return Path(vid_dir).name, a2, arr


def stage_cache(root: Path, mirror: Path, workers: int = 48, key: str = "frames240"):
    H, W = CACHES[key]
    path, idx_path = mirror / f"{key}.npy", mirror / f"{key}.index.csv"
    if path.exists() and idx_path.exists():
        print(f"{key} cache exists", flush=True)
        return
    vids = sorted(p.name for p in (root / "data").glob("VID*"))
    n_by, off, total = {}, {}, 0
    for v in vids:
        n_by[v] = len(list((root / "data" / v).glob("*.png")))
        off[v] = total
        total += n_by[v]
    print(f"caching {total} frames at {W}x{H} RGB -> {path}", flush=True)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(total, H, W, 3))
    jobs = [(str(root / "data" / v), a, min(a + 200, n_by[v]), H, W)
            for v in vids for a in range(0, n_by[v], 200)]
    t0 = time.time()
    with Pool(workers) as pool:
        for i, (v, a, arr) in enumerate(pool.imap_unordered(_decode_named, jobs, chunksize=4), 1):
            mm[off[v] + a: off[v] + a + len(arr)] = arr
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    mm.flush()
    with open(idx_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "file_idx", "row"])
        for v in vids:
            files = sorted((root / "data" / v).glob("*.png"))
            for i, f in enumerate(files):
                w.writerow([v, int(f.stem) if f.stem.isdigit() else -1, off[v] + i])
    print(f"cache done ({time.time()-t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------- items
def load_items(root: Path, mirror: Path) -> dict:
    idx = pd.read_csv(mirror / "frames240.index.csv")
    items = {"prev": [], "cur": [], "video": [], "frame": [],
             "Yv": [], "Yi": [], "Yt": []}

    def multihot(ids, n):
        v = np.zeros(n, np.float32)
        if ids:
            v[np.asarray(ids) - 1] = 1.0
        return v

    for vid, g in idx.groupby("video", sort=True):
        g = g.sort_values("file_idx")
        fi = g["file_idx"].to_numpy()
        row = g["row"].to_numpy()
        lab = {fl.frame_idx: fl.triplet_ids for fl in load_labels(root / "triplet" / f"{vid}.txt")}
        vlab = {fl.frame_idx: fl.triplet_ids for fl in load_labels(root / "verb" / f"{vid}.txt")}
        ilab = {fl.frame_idx: fl.triplet_ids for fl in load_labels(root / "instrument" / f"{vid}.txt")}
        for i in range(1, len(fi)):
            fno = int(fi[i])                      # 0-based file index
            if fno < 0 or int(fi[i - 1]) != fno - 1 or fno + 1 not in lab:
                continue                          # gap / unlabelled
            items["prev"].append(row[i - 1]); items["cur"].append(row[i])
            items["video"].append(vid); items["frame"].append(fno + 1)
            items["Yv"].append(multihot(vlab.get(fno + 1, []), N_VERB))
            items["Yi"].append(multihot(ilab.get(fno + 1, []), N_INST))
            items["Yt"].append(multihot(lab.get(fno + 1, []), N_TRIP))
    out = {"prev": np.array(items["prev"], np.int64), "cur": np.array(items["cur"], np.int64),
           "video": np.array(items["video"]), "frame": np.array(items["frame"], np.int64),
           "Yv": np.stack(items["Yv"]), "Yi": np.stack(items["Yi"]), "Yt": np.stack(items["Yt"])}
    print(f"items: {len(out['video'])} pairs over {len(set(out['video']))} videos", flush=True)
    return out


def make_x(frames, prev, cur, norm: bool):
    a = torch.from_numpy(np.ascontiguousarray(frames[prev])).to(DEV, non_blocking=True)
    b = torch.from_numpy(np.ascontiguousarray(frames[cur])).to(DEV, non_blocking=True)
    x = torch.cat([a, b], 3).permute(0, 3, 1, 2).float().div_(255.0)
    if norm:
        x = (x - torch.cat([_MEAN, _MEAN], 1)) / torch.cat([_STD, _STD], 1)
    return x.contiguous(memory_format=torch.channels_last)


def _prep(x_uint8, norm):
    x = x_uint8.to(DEV, non_blocking=True).float().div_(255.0)
    if norm:
        x = (x - torch.cat([_MEAN, _MEAN], 1)) / torch.cat([_STD, _STD], 1)
    return x.contiguous(memory_format=torch.channels_last)


def make_collate(frames, items):
    """Gather frame pairs from the (page-cached) frame store inside DataLoader
    workers so that the memcpy does not compete with the GPU step."""
    def collate(batch):
        p = np.array([b[0] for b in batch])
        c = np.array([b[1] for b in batch])
        x = np.concatenate([frames[p], frames[c]], 3)                 # (B,H,W,6) uint8
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))),
                torch.from_numpy(np.stack([b[2] for b in batch])),
                torch.from_numpy(np.stack([b[3] for b in batch])),
                torch.from_numpy(np.stack([b[4] for b in batch])))
    return collate


def make_collate_aug(big):
    """As make_collate, but gathers the WIDE views of both frames separately
    (B,3,288,384 uint8 each); the camera step is injected on the GPU."""
    def collate(batch):
        p = np.array([b[0] for b in batch])
        c = np.array([b[1] for b in batch])
        out = [torch.from_numpy(np.ascontiguousarray(big[r].transpose(0, 3, 1, 2))) for r in (p, c)]
        return (out[0], out[1], torch.from_numpy(np.stack([b[2] for b in batch])),
                torch.from_numpy(np.stack([b[3] for b in batch])),
                torch.from_numpy(np.stack([b[4] for b in batch])))
    return collate


# ----------------------------------------------------------------------- models
class RN18(nn.Module):
    def __init__(self, rn18_path):
        super().__init__()
        import torchvision
        rn = torchvision.models.resnet18(weights=None)
        rn.load_state_dict(torch.load(rn18_path, map_location="cpu"))
        w = rn.conv1.weight.data
        rn.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        rn.conv1.weight.data = torch.cat([w, w], 1)
        rn.fc = nn.Identity()
        self.backbone = rn
        self.head_verb = nn.Linear(512, N_VERB)
        self.head_inst = nn.Linear(512, N_INST)
        self.head_trip = nn.Linear(512, N_TRIP)
        # ego head keeps the spatial layout (stride-16 layer3 features, flattened):
        # globally pooled features cannot resolve 1-fps camera steps of a few px
        self.head_ego = nn.Sequential(nn.Conv2d(256, 64, 1), nn.SiLU(), nn.Flatten(),
                                      nn.Linear(64 * (HIMG // 16) * (WIMG // 16), 512), nn.SiLU(),
                                      nn.Linear(512, 8))

    def forward(self, x, ego=False):
        if ego:
            r = self.backbone
            h = r.maxpool(r.relu(r.bn1(r.conv1(x))))
            return self.head_ego(r.layer3(r.layer2(r.layer1(h))))
        f = self.backbone(x)
        return self.head_verb(f), self.head_inst(f), self.head_trip(f)


class UNetHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = StillNet(mode="full")
        self.head_verb = nn.Linear(128, N_VERB)
        self.head_inst = nn.Linear(128, N_INST)
        self.head_trip = nn.Linear(128, N_TRIP)

    def forward(self, x, ego=False):
        _s1, _s2, s3 = self.backbone.encoder(x)
        f = s3.mean((2, 3))
        return self.head_verb(f), self.head_inst(f), self.head_trip(f)


# ------------------------------------------------------------------ evaluation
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


@torch.no_grad()
def evaluate(model, frames, items, sel, norm, bs=256):
    model.eval()
    S = {t: [] for t in TASKS}
    Y = {"verb": items["Yv"][sel], "inst": items["Yi"][sel], "trip": items["Yt"][sel]}
    prev, cur = items["prev"][sel], items["cur"][sel]
    tot, n = 0.0, 0
    for i in range(0, len(prev), bs):
        x = make_x(frames, prev[i:i + bs], cur[i:i + bs], norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lv, li, lt = model(x)
        S["verb"].append(lv.float().cpu().numpy()); S["inst"].append(li.float().cpu().numpy())
        S["trip"].append(lt.float().cpu().numpy())
        tot += float((F.binary_cross_entropy_with_logits(lv.float(), torch.from_numpy(Y["verb"][i:i + bs]).to(DEV))
                      + F.binary_cross_entropy_with_logits(li.float(), torch.from_numpy(Y["inst"][i:i + bs]).to(DEV))
                      + F.binary_cross_entropy_with_logits(lt.float(), torch.from_numpy(Y["trip"][i:i + bs]).to(DEV))).item()) * len(lv)
        n += len(lv)
    out = {t: ap_per_class(Y[t], np.concatenate(S[t]))[0] for t in TASKS}
    out["loss"] = tot / max(n, 1)
    model.train()
    return out


def finetune(model, frames, items, tr, va, te, seed, epochs, norm, big=None, calib=None):
    """Fine-tune for recognition. With ``big`` (the wide frame store) and a
    calibration, an extra camera step drawn from the real per-step distribution
    is injected into the training pairs (route C); validation and test are
    untouched. Returns the per-epoch history and the weights of the epoch with
    the best validation verb AP."""
    tr_idx = np.where(tr)[0]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    data = [(int(items["prev"][i]), int(items["cur"][i]), items["Yv"][i], items["Yi"][i],
             items["Yt"][i]) for i in tr_idx]
    aug = big is not None
    collate = make_collate_aug(big) if aug else make_collate(frames, items)
    rng = np.random.default_rng(seed + 2000)
    hist, best_val, best_state = [], -1.0, None
    for ep in range(epochs):
        t0 = time.time()
        pp = torch.randperm(len(tr_idx), generator=g).numpy()
        sampler = [pp[b:b + BS].tolist() for b in range(0, len(pp) - BS + 1, BS)]
        loader = torch.utils.data.DataLoader(data, batch_sampler=sampler, num_workers=NW,
                                             collate_fn=collate, pin_memory=True)
        model.train()
        run, nb = 0.0, 0
        for batch in loader:
            yv, yi, yt = (t.to(DEV, non_blocking=True) for t in batch[-3:])
            if aug:
                th, _, _ = inject_batch(len(yv), rng, calib, None, P_ZERO)
                a, cur = inj_pair(_to01(batch[0]), th, _to01(batch[1]))
                x = torch.cat([_norm(a), _norm(cur)], 1)
            else:
                x = _prep(batch[0], norm)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lv, li, lt = model(x)
            loss = (F.binary_cross_entropy_with_logits(lv.float(), yv)
                    + F.binary_cross_entropy_with_logits(li.float(), yi)
                    + F.binary_cross_entropy_with_logits(lt.float(), yt))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss.item()) * len(yv)
            nb += len(yv)
        va_m = evaluate(model, frames, items, va, norm)
        te_m = evaluate(model, frames, items, te, norm)
        if va_m["verb"] > best_val:
            best_val = va_m["verb"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        hist.append({"epoch": ep, "train_loss": run / max(nb, 1), "val": va_m, "test": te_m,
                     "sec": round(time.time() - t0)})
        print(f"    ep{ep}: train {run/max(nb,1):.4f} | val {fmt(va_m)} | test {fmt(te_m)} "
              f"({hist[-1]['sec']}s)", flush=True)
    return hist, best_state


@torch.no_grad()
def evaluate_inj(model, big, items, sel, norm, calib, seed=0, bs=256):
    """Test AP under ADDITIONAL injected camera motion. The real pair keeps its
    own relative (instrument/tissue) motion and gains an ego step of about
    ``level`` px between the frames (fixed per sample), inside the fixed view
    window; level 0 is the same pair through the same window."""
    model.eval()
    prev, cur = items["prev"][sel], items["cur"][sel]
    Y = {"verb": items["Yv"][sel], "inst": items["Yi"][sel], "trip": items["Yt"][sel]}
    res = {}
    for li, level in enumerate(INJ_LEVELS):
        rng = np.random.default_rng(7919 * (seed + 1) + li)
        S = {t: [] for t in TASKS}
        for i in range(0, len(prev), bs):
            j = slice(i, min(i + bs, len(prev)))
            th, _, _ = inject_batch(int(len(prev[j])), rng, calib, level)
            a, c = inj_pair(_big_x(big, prev[j]), th, _big_x(big, cur[j]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lv, lins, lt = model(torch.cat([_norm(a), _norm(c)], 1))
            S["verb"].append(lv.float().cpu().numpy())
            S["inst"].append(lins.float().cpu().numpy())
            S["trip"].append(lt.float().cpu().numpy())
        res[f"{level:g}"] = {t: ap_per_class(Y[t], np.concatenate(S[t]))[0] for t in TASKS}
    model.train()
    return res


def fmt(m):
    return " ".join(f"{t}={m[t]:.4f}" for t in TASKS) + f" loss={m['loss']:.4f}"


# ----------------------------------------------------------- injected ego pretrain
def _T():
    return np.array([[WIMG / 2, 0, WIMG / 2 - 0.5], [0, HIMG / 2, HIMG / 2 - 0.5], [0, 0, 1]], float)


def inject_batch(n, rng, calib, level=None, p_zero=0.0):
    """n camera warps G (prev->cur similitudes at 320x240). level=None: steps
    drawn from the real per-step distribution (lognormal, clipped to
    MAX_INJ_PX); level=m: steps of about m px. p_zero: share of identity warps.
    Returns the grid_sample theta of G^-1 in normalised coords and the target
    normalised corner offsets of G."""
    med, sig = calib["median_step_px_sim"], calib["log_sigma"]
    if level is None:
        m = np.minimum(med * np.exp(rng.normal(0.0, sig, n)), MAX_INJ_PX)
    else:
        m = level * np.exp(rng.normal(0.0, 0.1, n))
    if p_zero > 0:
        m[rng.random(n) < p_zero] = 0.0
    hd = rng.uniform(0, 2 * np.pi, n)
    rot = rng.choice([-1.0, 1.0], n) * calib["rot_deg_per_px"] * m
    logz = rng.choice([-1.0, 1.0], n) * calib["logz_per_px"] * m
    T = _T()
    cs = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], float)
    th, off = [], []
    for i in range(n):
        G = similitude(m[i] * np.cos(hd[i]), m[i] * np.sin(hd[i]), rot[i], logz[i], (HIMG, WIMG))
        Gi = np.linalg.inv(np.linalg.inv(T) @ G @ T)
        th.append(np.hstack([Gi[:2, :2], Gi[:2, 2:3]]))
        off.append(((apply_h(G, cs) - cs) / np.array([WIMG, HIMG])).ravel())
    return (torch.tensor(np.stack(th), dtype=torch.float32, device=DEV),
            torch.tensor(np.stack(off), dtype=torch.float32, device=DEV),
            float(m.mean()))


def view_mask(big, r=INJ_ERODE):
    """Fixed window of the endoscope view for motion injection (B,1,240,320):
    the bright view of the unwarped wide frame, eroded by r px (also from the
    image border) so that the warped frame still fills it with real content.
    The surround threshold adapts to dark scenes (a frame whose centre is
    darker than usual keeps the brighter part of its view); black frames get an
    empty window. The erosion is separable (two 1-D max pools)."""
    g = F.avg_pool2d(big.mean(1, keepdim=True), 9, stride=1, padding=4)
    cen = g[:, :, 96:192, 128:256].flatten(1).median(dim=1).values.clamp_(min=0.0)
    thr = torch.minimum(torch.full_like(cen, 0.07), 0.4 * cen).view(-1, 1, 1, 1)
    outside = F.pad(1.0 - (g > thr).float(), (r, 0, 0, 0), value=1.0)
    outside = F.max_pool2d(outside, (1, 2 * r + 1), stride=1)
    outside = F.pad(outside, (0, 0, r, r), value=1.0)
    outside = F.max_pool2d(outside, (2 * r + 1, 1), stride=1)
    dy, dx = MARGIN["frames384"]
    return (1.0 - outside)[:, :, dy:dy + HIMG, dx:dx + WIMG]


def inj_pair(big_prev, th, big_cur=None, rng=None):
    """Build an injected (prev, cur) pair from WIDER real views (B,3,288,384,
    float in [0,1]): prev = fixed view window of the unwarped frame, cur = the
    same window of the camera-warped frame. ``big_cur`` defaults to ``big_prev``
    (both frames from the same real frame: the true scene change is zero and
    the warp ground truth exact); passing the real next frame ADDS a camera
    step to a real pair. The circular rim and the black surround never move and
    carry no cue. Optional independent photometric jitter."""
    big_cur = big_prev if big_cur is None else big_cur
    dy, dx = MARGIN["frames384"]
    cur_full = F.grid_sample(big_cur, F.affine_grid(th, big_cur.shape, align_corners=False),
                             align_corners=False, padding_mode="zeros")
    win = view_mask(big_prev)
    a = big_prev[:, :, dy:dy + HIMG, dx:dx + WIMG] * win
    cur = cur_full[:, :, dy:dy + HIMG, dx:dx + WIMG] * win
    if rng is not None:
        a, cur = _photometric(a, rng), _photometric(cur, rng)
    return a, cur


def _photometric(x, rng):
    """Independent mild photometric jitter per sample (B,3,H,W, normalised)."""
    B = x.shape[0]
    b = torch.from_numpy(rng.uniform(-0.08, 0.08, (B, 1, 1, 1))).to(DEV).float()
    c = torch.from_numpy(rng.uniform(0.8, 1.2, (B, 1, 1, 1))).to(DEV).float()
    x = (x - 0.5) * c + 0.5 + b
    if rng.random() < 0.7:
        x = x + torch.randn_like(x) * float(rng.uniform(0.0, 0.02))
    if rng.random() < 0.3:
        x = F.avg_pool2d(x, 3, stride=1, padding=1)
    return x.clamp_(0, 1)


def _to01(x_uint8):
    """(B,3,H,W) uint8 -> float in [0,1] on the device."""
    return x_uint8.to(DEV, non_blocking=True).float().div_(255.0)


def _big_x(big, rows):
    """Wide views (B,3,288,384) as float in [0,1] (ImageNet-normalised later)."""
    if hasattr(rows, "numpy"):
        rows = rows.numpy()
    x = torch.from_numpy(np.ascontiguousarray(big[rows])).to(DEV, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div_(255.0)


def _norm(x):
    return (x - _MEAN) / _STD


def inj_pretrain(model, big, items, tr, va, seed, calib, steps=None):
    """Ego pretraining on real frames with injected camera warps (exact GT).

    Backbone and ego head are trained jointly (small backbone LR so ImageNet
    features are not washed out). The ego error on validation videos is logged
    against the predict-no-motion baseline (identity)."""
    steps = int(os.environ.get("AUDIT_INJ_STEPS", INJ_STEPS)) if steps is None else steps
    torch.manual_seed(seed + 1000)
    rng = np.random.default_rng(seed + 1000)
    tr_idx, va_idx = np.where(tr)[0], np.where(va)[0][:4096]
    pg = [{"params": model.backbone.parameters(), "lr": float(os.environ.get("AUDIT_EGO_LR", 3e-5))},
          {"params": model.head_ego.parameters(), "lr": 1e-3}]
    opt = torch.optim.AdamW(pg, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)
    log, t0 = [], time.time()
    pts = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float32)
    scale = np.array([WIMG, HIMG], np.float32)

    def val_ego():
        model.eval()
        e, d, ej = [], [], []
        with torch.no_grad():
            for i in range(0, len(va_idx), 256):
                j = va_idx[i:i + 256]
                th, off, _ = inject_batch(len(j), np.random.default_rng(i), calib)
                bigx = _big_x(big, items["prev"][j])
                r2 = np.random.default_rng(1000 + i)
                Gt = pts + off.cpu().numpy().reshape(-1, 4, 2) * scale
                for jitter, acc in ((False, e), (True, ej)):
                    a, cur = inj_pair(bigx, th, rng=r2 if jitter else None)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        p = model(torch.cat([_norm(a), _norm(cur)], 1), ego=True)
                    P = pts + p.float().cpu().numpy().reshape(-1, 4, 2) * scale
                    acc.append(np.linalg.norm(P - Gt, axis=2).mean(1))
                d.append(np.linalg.norm(Gt - pts, axis=2).mean(1))
        model.train()
        e, d, ej = np.concatenate(e), np.concatenate(d), np.concatenate(ej)
        return {"ego_err_px": float(e.mean()), "ego_err_px_jittered": float(ej.mean()),
                "identity_px": float(d.mean()),
                "err_over_identity": float(e.mean() / max(d.mean(), 1e-6))}

    def collate_big(rows):
        """(1,) tuple with the gathered wide views (B,3,288,384) uint8."""
        r = np.asarray(rows, dtype=np.int64)
        return (torch.from_numpy(np.ascontiguousarray(big[r].transpose(0, 3, 1, 2))),)

    sampler = [rng.integers(0, len(tr_idx), BS).tolist() for _ in range(steps)]
    loader = torch.utils.data.DataLoader(items["prev"][tr_idx].tolist(), batch_sampler=sampler,
                                         num_workers=NW, collate_fn=collate_big, pin_memory=True)
    model.train()
    for step, (rows,) in enumerate(loader, 1):     # rows = gathered wide views (uint8)
        th, off, _ = inject_batch(BS, rng, calib)
        a, cur = inj_pair(_to01(rows), th, rng=rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(torch.cat([_norm(a), _norm(cur)], 1), ego=True)
        loss = F.l1_loss(p.float(), off)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            rec = {"step": step, "loss": float(loss.item()), "sec": round(time.time() - t0)}
            if step % 1500 == 0 or step == steps:
                rec.update(val_ego())
            log.append(rec)
            print(f"    [inj] {rec}", flush=True)
    return {"steps": steps, "log": log, "final": log[-1]}


# ------------------------------------------------------------------------- run
def stage_run(root, mirror, rn18, p1ck, calib_path, out, model, folds, seeds, epochs):
    out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt").mkdir(exist_ok=True)
    items = load_items(root, mirror)
    limit = int(os.environ.get("AUDIT_LIMIT", "0"))
    if limit:                                   # stride so every video is represented
        step = int(np.ceil(len(items["video"]) / limit))
        for k in ("prev", "cur", "video", "frame", "Yv", "Yi", "Yt"):
            items[k] = items[k][::step]
    frames = np.load(mirror / "frames240.npy", mmap_mode="r")
    # wide views serve the injected-motion routes only; the UNet route (R3) does not use them
    big = None if model == "unet" else np.load(mirror / "frames384.npy", mmap_mode="r")
    norm = model.startswith("rn18")
    tag = os.environ.get("AUDIT_TAG", "")       # separate run files for parallel processes
    run_file = out / f"runs_{model}{tag}.json"
    runs = json.loads(run_file.read_text()) if run_file.exists() else {}
    vids = sorted(set(items["video"]))
    calib = json.load(open(calib_path))
    conds = os.environ.get("AUDIT_CONDS", "").split(",") if os.environ.get("AUDIT_CONDS") \
        else list(CONDS[model])
    for cond in conds:            # control condition first: needs no calibration
        for k in folds:
            te_v, va_v = set(vids[k::5]), set(vids[(k + 1) % 5::5]) - set(vids[k::5])
            te = np.isin(items["video"], list(te_v))
            va = np.isin(items["video"], list(va_v))
            tr = ~(te | va)
            for s in seeds:
                key = f"fold{k}/seed{s}/{cond}"
                with_inj = (model != "unet" and s == seeds[0]
                            and os.environ.get("AUDIT_INJ", "1") != "0")
                if key in runs and (not with_inj or "inj" in runs[key]):
                    continue
                print(f"\n=== {model}{tag} {key}: train={int(tr.sum())} val={int(va.sum())} "
                      f"test={int(te.sum())} ===", flush=True)
                torch.manual_seed(s)
                net = (RN18(rn18) if norm else UNetHead()).to(DEV)
                net = net.to(memory_format=torch.channels_last)
                pre = None
                if cond == "B_realinj":
                    # one ego-pretrained backbone per fold, shared by the seeds -- exactly
                    # as the control shares its ImageNet initialisation across seeds
                    pre_file = out / "ckpt" / f"{model}_pre_fold{k}.pt"
                    if pre_file.exists():
                        sd = torch.load(pre_file, map_location="cpu")
                        net.load_state_dict({n: v for n, v in sd["state"].items()
                                             if not n.startswith(("head_verb", "head_inst", "head_trip"))},
                                            strict=False)
                        pre = sd["log"]
                        print(f"  cached pretrain: {pre['final']}", flush=True)
                    else:
                        pre = inj_pretrain(net, big, items, tr, va, 1000 + k, calib)
                        tmp = pre_file.with_suffix(".tmp")
                        torch.save({"state": {n: v.detach().cpu().clone()
                                              for n, v in net.state_dict().items()}, "log": pre}, tmp)
                        tmp.replace(pre_file)
                    if os.environ.get("AUDIT_PRETRAIN_ONLY", "0") != "0":   # learnability probes
                        continue
                if cond == "sim":
                    sd = torch.load(p1ck, map_location="cpu")
                    print("  load sim init:", net.backbone.load_state_dict(sd, strict=True), flush=True)
                hist, best_state = finetune(net, frames, items, tr, va, te, s, epochs, norm,
                                            big if cond == "C_aug" else None, calib)
                rec = {"hist": hist, "pretrain": pre, "n_train": int(tr.sum()),
                       "n_val": int(va.sum()), "n_test": int(te.sum()), "epochs": epochs}
                if with_inj:
                    torch.save(best_state, out / "ckpt" / f"{model}{tag}_{key.replace('/', '_')}.pt")
                    rec["inj"] = evaluate_inj(net, big, items, te, norm, calib, s)
                    print("  injected-motion verb AP: "
                          + "  ".join(f"{l}={rec['inj'][l]['verb']:.4f}" for l in rec["inj"]), flush=True)
                runs[key] = rec
                tmp = run_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(runs))
                tmp.replace(run_file)
                print(f"[{key}] selected-by-val: {select(hist)}", flush=True)
    stage_summary(out)


def select(hist):
    best = max(hist, key=lambda h: h["val"]["verb"])
    return {"epoch": best["epoch"], "test": best["test"]}


# --------------------------------------------------------------------- summary
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 301):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c; c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c; c = c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-14:
            break
    return h


def _betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b)."""
    import math
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_p(t: float, df: int) -> float:
    """Two-sided p-value of Student's t statistic with ``df`` degrees of freedom."""
    if df <= 0 or not np.isfinite(t):
        return float("nan")
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


def _load_runs(out: Path):
    """All run files of the audit directory, merged per model family
    (runs_rn18*.json, runs_unet*.json, runs_rn18aug*.json, runs_rn18b*.json)."""
    allruns = {}
    for f in sorted(out.glob("runs_*.json")):
        name = f.stem[len("runs_"):]
        for m in FAMILIES:
            if name == m or name.startswith(m + "_"):
                allruns.setdefault(m, {}).update(json.loads(f.read_text()))
                break
    return allruns


def _paired(route_v, ctrl_v):
    """Paired statistics of route minus control over folds."""
    va, vb = np.asarray(route_v, float), np.asarray(ctrl_v, float)
    gaps = va - vb
    n = len(gaps)
    sd = float(gaps.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n)
    t = float(gaps.mean() / se) if n > 1 and se > 0 else float("nan")
    return {"route_mean": float(va.mean()), "route_sd": float(va.std(ddof=1)) if n > 1 else None,
            "ctrl_mean": float(vb.mean()), "ctrl_sd": float(vb.std(ddof=1)) if n > 1 else None,
            "gap_mean": float(gaps.mean()), "gap_sd": sd,
            "gap_ci95_halfwidth_df4": 2.776 * se if n > 1 else float("nan"),
            "gap_t": t, "gap_p": t_p(t, n - 1), "folds_route_better": int((gaps > 0).sum()),
            "n_folds": n, "gaps": [float(x) for x in gaps]}


def stage_summary(out: Path):
    summ = {}
    allruns = _load_runs(out)
    for model in FAMILIES[::-1]:
        route, ctrl = ROUTES[model]
        own = dict(allruns.get(model, {}))
        if not own:
            continue
        per = {}
        # the route's own runs plus the rn18 control runs (which serve every rn18 route)
        for key, r in list(own.items()) + [(k, v) for k, v in allruns.get("rn18", {}).items()
                                           if k.endswith("/" + ctrl)]:
            fk, sk, cond = key.split("/")
            sel = select(r["hist"])
            per.setdefault((int(fk[4:]), cond), {})[int(sk[4:])] = {
                "sel": sel["test"], "epoch": sel["epoch"], "last": r["hist"][-1]["test"],
                "pretrain": (r.get("pretrain") or {}).get("final"), "inj": r.get("inj")}
        folds = sorted(set(k[0] for k in per))
        res = {"folds": folds, "seeds": sorted({s for d in per.values() for s in d}),
               "per_fold": {}, "tasks": {}}
        for k in folds:
            row = {}
            for cond in (ctrl, route):
                runs_c = per.get((k, cond), {})
                row[cond] = {t: float(np.mean([v["sel"][t] for v in runs_c.values()])) for t in TASKS} if runs_c else None
                row[cond + "_last"] = {t: float(np.mean([v["last"][t] for v in runs_c.values()])) for t in TASKS} if runs_c else None
                inj_c = [v["inj"] for v in runs_c.values() if v.get("inj")]
                if inj_c:
                    row[cond + "_inj"] = {lvl: {t: float(np.mean([c[lvl][t] for c in inj_c])) for t in TASKS}
                                          for lvl in inj_c[0]}
            row["pretrain_ego"] = [v["pretrain"] for v in per.get((k, route), {}).values() if v["pretrain"]]
            res["per_fold"][str(k)] = row
        for proto in ("sel", "last"):
            for t in TASKS:
                a = [res["per_fold"][str(k)][route + ("_last" if proto == "last" else "")] for k in folds]
                b = [res["per_fold"][str(k)][ctrl + ("_last" if proto == "last" else "")] for k in folds]
                if any(x is None for x in a + b):
                    continue
                rec = _paired([x[t] for x in a], [x[t] for x in b])
                rg = []                           # run-level (fold x seed) paired gaps
                for k in folds:
                    sc, sr = per.get((k, ctrl), {}), per.get((k, route), {})
                    key_t = "sel" if proto == "sel" else "last"
                    rg += [sr[s_][key_t][t] - sc[s_][key_t][t] for s_ in sorted(set(sc) & set(sr))]
                rec.update(run_gaps=rg, runs_route_better=int((np.array(rg) > 0).sum()), n_runs=len(rg))
                res["tasks"][f"{proto}/{t}"] = rec
        res["selected_epochs"] = {f"{k}/{c}": [v["epoch"] for v in per.get((k, c), {}).values()]
                                  for k in folds for c in (ctrl, route)}
        # test AP under injected camera motion: first seed of every fold, paired over folds
        res["inj_seed"] = res["seeds"][0] if res["seeds"] else None
        res["inj"] = {}
        for t in TASKS:
            for lvl in INJ_LEVELS_STR:
                a, b = [], []
                for k in folds:
                    for cond, acc in ((route, a), (ctrl, b)):
                        v = per.get((k, cond), {}).get(res["inj_seed"])
                        acc.append(float(v["inj"][lvl][t]) if v and v.get("inj") else None)
                pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
                if len(pr) < 2:
                    continue
                res["inj"][f"{t}@{lvl}"] = _paired([x for x, _ in pr], [y for _, y in pr])
        summ[model] = res
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    for m, res in summ.items():
        print(f"== {m}: " + " | ".join(
            f"{k}: {v['route_mean']:.4f} vs {v['ctrl_mean']:.4f} (gap {v['gap_mean']:+.4f}, p {v['gap_p']:.3f})"
            for k, v in res["tasks"].items() if k.startswith("sel/")), flush=True)
    print(f"summary written to {out}/summary.json", flush=True)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "cache":
        stage_cache(Path(sys.argv[2]), Path(sys.argv[3]), 48,
                   sys.argv[4] if len(sys.argv) > 4 else "frames240")
    elif st == "run":
        stage_run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]),
                  Path(sys.argv[6]), Path(sys.argv[7]), sys.argv[8],
                  [int(x) for x in (sys.argv[9] if len(sys.argv) > 9 else "0,1,2,3,4").split(",")],
                  [int(x) for x in (sys.argv[10] if len(sys.argv) > 10 else "0,1,2").split(",")],
                  int(sys.argv[11]) if len(sys.argv) > 11 else 5)
    elif st == "summary":
        stage_summary(Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
