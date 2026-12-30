"""S0 (2026-12-23): training-recipe study on the OFFICIAL CholecT50 protocol.

Same data, split, heads, validation-only epoch selection and metrics as
rn50_official.py (imported, not modified). Only the optimisation recipe changes,
each part switchable by an environment variable so that every factor can be
ablated on one fold before it is used on all five:

  SCHED   const | cos        cosine decay to LR_MIN after WARMUP epochs of linear warm-up
  WARMUP  float (epochs)     default 1
  AUG     none | strong      GPU random-resized-crop + rotation + h-flip + colour jitter
  CROP_MIN float             min crop area for AUG=strong (default 0.5)
  LOSS    bce | asl          asymmetric loss (Ridnik et al., ICCV 2021) for the long tail
  ASL_GN, ASL_GP, ASL_CLIP   defaults 4, 0, 0.05
  EMA     0 | decay          weight EMA (e.g. 0.9995); validation/test use the EMA weights
  WD      weight decay       default 1e-4 (the baseline); norm/bias/position terms are not decayed
  CLIP_GRAD float            0 = off
  AUG_BLUR, AUG_BLUR_MAX     motion-blur augmentation as in rn50_official.py (after AUG)

Usage:
  python official_v6.py run <cholect50_root> <mirror_dir> <out_dir> [folds=1] [epochs=12]
Env as rn50_official.py (SEED, BACKBONE, WEIGHTS, BS, LR, VAL_KEY, AUDIT_LIMIT, SAVE_FEATS)
plus the recipe switches above; TAG names the run inside runs.json.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rn50_official as base  # noqa: E402
from rn50_official import DEV, NC, Net, infer, load_frames, metrics, split  # noqa: E402
from eval_official import load_maps  # noqa: E402

H = W = base.H
BS = base.BS
LR = base.LR
NW = base.NW
_MEAN, _STD = base._MEAN, base._STD

SCHED = os.environ.get("SCHED", "cos")
WARMUP = float(os.environ.get("WARMUP", "1"))
LR_MIN = float(os.environ.get("LR_MIN", "1e-6"))
AUG = os.environ.get("AUG", "strong")
CROP_MIN = float(os.environ.get("CROP_MIN", "0.5"))
ROT_DEG = float(os.environ.get("ROT_DEG", "10"))
LOSS = os.environ.get("LOSS", "bce")
ASL_GN = float(os.environ.get("ASL_GN", "4"))
ASL_GP = float(os.environ.get("ASL_GP", "0"))
ASL_CLIP = float(os.environ.get("ASL_CLIP", "0.05"))
EMA = float(os.environ.get("EMA", "0"))
WD = float(os.environ.get("WD", "1e-4"))
CLIP_GRAD = float(os.environ.get("CLIP_GRAD", "0"))
AUG_BLUR = base.AUG_BLUR


def strong_aug(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """x: (B,3,H,W) float in [0,1] on DEV -> augmented, same shape.
    Per-sample random-resized crop (area CROP_MIN..1, aspect 3/4..4/3), rotation (+-ROT_DEG),
    horizontal flip (p=.5) as one affine grid_sample; then brightness/contrast/saturation
    jitter (+-0.3, p=.8)."""
    B = x.shape[0]
    r = lambda *s: torch.rand(*s, generator=gen, device="cpu").to(DEV)
    area = CROP_MIN + (1 - CROP_MIN) * r(B)
    logar = (r(B) * 2 - 1) * math.log(4 / 3)
    sx = (area.sqrt() * logar.exp().sqrt()).clamp(max=1)
    sy = (area.sqrt() / logar.exp().sqrt()).clamp(max=1)
    tx = (r(B) * 2 - 1) * (1 - sx)
    ty = (r(B) * 2 - 1) * (1 - sy)
    th = (r(B) * 2 - 1) * math.radians(ROT_DEG)
    fl = torch.where(r(B) < 0.5, -1.0, 1.0)
    c, s = th.cos(), th.sin()
    A = torch.stack([torch.stack([c * sx * fl, -s * sy, tx], 1),
                     torch.stack([s * sx * fl, c * sy, ty], 1)], 1)
    grid = F.affine_grid(A, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    on = (r(B) < 0.8).float().view(B, 1, 1, 1)
    jit = lambda: (1 + (r(B) * 2 - 1) * 0.3).view(B, 1, 1, 1)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    y = x * jit()                                                   # brightness
    m = gray.mean((2, 3), keepdim=True)
    y = (y - m) * jit() + m                                         # contrast
    g2 = (0.299 * y[:, 0:1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:3])
    y = (y - g2) * jit() + g2                                       # saturation
    return (on * y + (1 - on) * x).clamp_(0, 1)


def prep(xb_uint8, gen, aug_rng):
    x = xb_uint8.to(DEV, non_blocking=True).float().div_(255)
    if AUG == "strong":
        x = strong_aug(x, gen)
    if AUG_BLUR > 0:                                                # reuse the baseline motion blur
        x = base.blur_batch((x * 255).round_().to(torch.uint8), aug_rng)
        return x
    return ((x - _MEAN) / _STD).contiguous(memory_format=torch.channels_last)


def asl(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logit)
    pn = (1 - p + ASL_CLIP).clamp(max=1) if ASL_CLIP > 0 else 1 - p
    lp = y * torch.log(p.clamp(min=1e-8))
    ln = (1 - y) * torch.log(pn.clamp(min=1e-8))
    pt = p * y + pn * (1 - y)
    w = torch.pow(1 - pt, ASL_GP * y + ASL_GN * (1 - y))
    return -((lp + ln) * w).sum(1).mean() / logit.shape[1] * 4      # x4: comparable scale to BCE mean


def loss_fn(o, y):
    if LOSS == "asl":
        return asl(o.float(), y)
    return F.binary_cross_entropy_with_logits(o.float(), y)


def param_groups(net):
    dec, nodec = [], []
    for n, p in net.named_parameters():
        (nodec if p.ndim <= 1 or "relative_position" in n else dec).append(p)
    return [{"params": dec, "weight_decay": WD}, {"params": nodec, "weight_decay": 0.0}]


def lr_at(step, total, per_ep):
    if SCHED == "const":
        return LR
    wu = int(WARMUP * per_ep)
    if step < wu:
        return LR * (step + 1) / wu
    t = (step - wu) / max(1, total - wu)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * t))


def recipe():
    keys = ["SCHED", "WARMUP", "LR_MIN", "AUG", "CROP_MIN", "ROT_DEG", "LOSS", "ASL_GN", "ASL_GP", "ASL_CLIP",
            "EMA", "WD", "CLIP_GRAD", "AUG_BLUR", "HEAD"]
    d = {k: globals()[k] for k in keys}
    d.update(LR=LR, BS=BS)
    return d


class TimmNet(torch.nn.Module):
    """BACKBONE=timm:<name> (e.g. timm:convnext_base, timm:swin_base_patch4_window7_224); WEIGHTS = a timm
    .safetensors checkpoint (classifier keys are dropped). DROP_PATH sets stochastic depth (default 0.2)."""

    def __init__(self, name: str, weights: str | None, maps=None):
        super().__init__()
        import timm
        kw = {"img_size": H} if "swin" in name else {}
        m = timm.create_model(name, pretrained=False, num_classes=0,
                              drop_path_rate=float(os.environ.get("DROP_PATH", "0.2")), **kw)
        if weights:
            from safetensors.torch import load_file
            sd = {k: v for k, v in load_file(weights).items() if not k.startswith(("head.fc", "head.weight",
                                                                                   "head.bias"))}
            own = m.state_dict()
            sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
            miss = [k for k in own if k not in sd and "attn_mask" not in k and "relative_position_index" not in k]
            print(f"timm {name}: loaded {len(sd)} tensors, missing {len(miss)} {miss[:4]}", flush=True)
            m.load_state_dict(sd, strict=False)
        self.backbone, self.dim = m, m.num_features
        self.heads = torch.nn.ModuleDict({k: torch.nn.Linear(self.dim, n) for k, n in NC.items()})
        self.rel = RelationalHead(self.dim, maps) if HEAD == "rel" else None

    def forward(self, x, feats=False):
        if self.rel is None:                                        # default: unchanged linear heads
            f = self.backbone(x)
            out = {k: h(f) for k, h in self.heads.items()}
            return (out, f) if feats else out
        tok = self.backbone.forward_features(x)
        f = self.backbone.forward_head(tok, pre_logits=True)        # same pooled feature as backbone(x)
        out = {k: h(f) for k, h in self.heads.items()}
        for k, r in self.rel(tok).items():                          # residual relational logits
            out[k] = out[k] + r
        return (out, f) if feats else out


HEAD = os.environ.get("HEAD", "lin")                                # lin (default, the paper's runs) | rel


class RelationalHead(torch.nn.Module):
    """Relational triplet head (HEAD=rel). 131 queries (6 I + 10 V + 15 T + 100 IVT); each triplet query is
    the sum of the embeddings of its instrument, verb and target plus a small free residual, so triplets that
    share a component share part of their query. Two transformer-decoder layers: self-attention among the
    queries (relations between components and triplets) and cross-attention to the spatial tokens of the
    encoder. A per-class linear read-out is ADDED to the linear-head logits; it is zero-initialised, so the
    network starts exactly at the linear-head model and the head only learns a residual."""

    def __init__(self, dim: int, maps, d: int = 256, layers: int = 2, heads: int = 8):
        super().__init__()
        assert maps is not None, "HEAD=rel needs the triplet->(i,v,t) map"
        m = torch.as_tensor(np.asarray(maps)[:, 1:4], dtype=torch.long)
        self.register_buffer("tri", m, persistent=False)            # (100, 3)
        self.proj = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, d))
        self.pos = torch.nn.Parameter(torch.zeros(1, 1024, d))      # up to 32x32 tokens
        self.e = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.randn(NC[k], d) * 0.02) for k in ("i", "v", "t")})
        self.e_ivt = torch.nn.Parameter(torch.zeros(NC["ivt"], d))
        layer = torch.nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = torch.nn.TransformerDecoder(layer, layers)
        self.norm = torch.nn.LayerNorm(d)
        self.w = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.zeros(n, d)) for k, n in NC.items()})
        self.b = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.zeros(n)) for k, n in NC.items()})

    def forward(self, tok):
        if tok.ndim == 4:                                           # (B,C,h,w) ConvNeXt or (B,h,w,C) Swin
            tok = tok.flatten(2).transpose(1, 2) if tok.shape[1] == self.proj[0].normalized_shape[0] \
                else tok.flatten(1, 2)
        z = self.proj(tok.float())
        z = z + self.pos[:, : z.shape[1]]
        q_ivt = self.e["i"][self.tri[:, 0]] + self.e["v"][self.tri[:, 1]] + self.e["t"][self.tri[:, 2]] + self.e_ivt
        q = torch.cat([self.e["i"], self.e["v"], self.e["t"], q_ivt], 0).unsqueeze(0).expand(z.shape[0], -1, -1)
        h = self.norm(self.dec(q, z))
        out, s = {}, 0
        for k in ("i", "v", "t", "ivt"):
            n = NC[k]
            out[k] = (h[:, s:s + n] * self.w[k]).sum(-1) + self.b[k]
            s += n
        return out


def make_net(bb, wts, maps=None):
    return TimmNet(bb.split(":", 1)[1], wts, maps) if bb.startswith("timm:") else Net(bb, wts)


def run(root: Path, mirror: Path, out: Path, folds, epochs):
    out.mkdir(parents=True, exist_ok=True)
    maps = load_maps(root)
    names = [l.split()[1] for l in (root / "dict/triplet.txt").read_text().split("\n") if l.strip()]
    null_ivt = [i for i, n in enumerate(names) if n.endswith("null_verb,null_target")]
    items = load_frames(root, mirror, maps)
    frames = np.load(mirror / "frames448.npy", mmap_mode="r")
    seed = int(os.environ.get("SEED", "0"))
    bb = os.environ.get("BACKBONE", "swin_t")
    wts = os.environ.get("WEIGHTS", f"/data/egomotion/data/pretrained/{bb}.pth")
    vkey = os.environ.get("VAL_KEY", "v")
    tagname = os.environ.get("TAG", "v6")
    limit = int(os.environ.get("AUDIT_LIMIT", "0"))
    run_file = out / "runs.json"
    runs = json.loads(run_file.read_text()) if run_file.exists() else {}
    print("recipe:", recipe(), flush=True)
    for k in folds:
        key = f"{tagname}/{bb.replace(':', '-')}/fold{k}/seed{seed}"
        if key in runs:
            print(f"skip {key} (done)", flush=True)
            continue
        trv, vav, tev = split(k)
        tr = np.where(np.isin(items["video"], trv))[0]
        va = np.isin(items["video"], vav)
        te = np.isin(items["video"], tev)
        if limit:
            tr = tr[:: max(1, len(tr) // limit)]
        print(f"\n=== {key}: train {len(tr)} ({len(trv)} vids) val {va.sum()} test {te.sum()} ===", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = make_net(bb, wts, maps).to(DEV).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(param_groups(net), lr=LR)
        ema = copy.deepcopy(net).eval() if EMA > 0 else None
        if ema is not None:
            for p in ema.parameters():
                p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        gaug = torch.Generator().manual_seed(20_000 + seed * 10 + k)
        aug_rng = np.random.default_rng(10_000 + seed * 10 + k)
        Ytr = {c: torch.from_numpy(items[c][tr]) for c in NC}

        def collate(batch):
            b = np.array(batch)
            r = items["row"][tr[b]]
            o = np.argsort(r)
            x = np.empty((len(b), H, W, 3), np.uint8)
            x[o] = frames[r[o]]
            return torch.from_numpy(x.transpose(0, 3, 1, 2)), torch.from_numpy(b)

        per_ep = len(tr) // BS
        total = per_ep * epochs
        step = 0
        hist, best, best_state, best_ep = [], -1.0, None, 0
        for ep in range(epochs):
            t0 = time.time()
            perm = torch.randperm(len(tr), generator=g).numpy()
            sampler = [perm[b:b + BS].tolist() for b in range(0, len(perm) - BS + 1, BS)]
            loader = torch.utils.data.DataLoader(list(range(len(tr))), batch_sampler=sampler, num_workers=NW,
                                                 collate_fn=collate, pin_memory=True, persistent_workers=False)
            tot, n = 0.0, 0
            for xb, bi in loader:
                lr = lr_at(step, total, per_ep)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = net(prep(xb, gaug, aug_rng))
                loss = sum(loss_fn(o[c], Ytr[c][bi].to(DEV)) for c in NC)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if CLIP_GRAD > 0:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP_GRAD)
                opt.step()
                step += 1
                if ema is not None:
                    with torch.no_grad():
                        d = min(EMA, (1 + step) / (10 + step))
                        ep_, np_ = list(ema.parameters()), list(net.parameters())
                        torch._foreach_lerp_(ep_, np_, 1 - d)
                        for be, bn in zip(ema.buffers(), net.buffers()):
                            be.copy_(bn)
                tot += float(loss.item()) * len(bi); n += len(bi)
            ev = ema if ema is not None else net
            mv = metrics(items, va, infer(ev, frames, items["row"][va]), null_ivt)
            mt = metrics(items, te, infer(ev, frames, items["row"][te]), null_ivt)
            for m_ in (mv, mt):                                     # VAL_KEY=mean: all four tasks, equal weight
                m_["mean"] = float(np.mean([m_[c] for c in ("i", "v", "t", "ivt")]))
            if ema is not None:
                ema.eval()
            hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val": mv, "test": mt, "lr_end": lr,
                         "sec": round(time.time() - t0)})
            print(f"  ep{ep} loss {tot/max(n,1):.4f} lr {lr:.2e} | val i {mv['i']:.4f} v {mv['v']:.4f} "
                  f"t {mv['t']:.4f} ivt {mv['ivt']:.4f} | test i {mt['i']:.4f} v {mt['v']:.4f} t {mt['t']:.4f} "
                  f"ivt {mt['ivt']:.4f} ({hist[-1]['sec']}s)", flush=True)
            if mv[vkey] > best:
                best = mv[vkey]
                best_state = copy.deepcopy({kk: vv.detach().cpu() for kk, vv in ev.state_dict().items()})
                best_ep = ep
        net.load_state_dict(best_state)
        tag = key.replace("/", "_")
        torch.save(best_state, out / f"ckpt_{tag}.pt")
        L, Fe = infer(net, frames, items["row"], feats=True)
        if os.environ.get("SAVE_FEATS", "0") == "1":
            np.save(out / f"feats_{tag}.npy", Fe)
        np.savez_compressed(out / f"logits_{tag}.npz", video=items["video"], frame=items["frame"],
                            **{c: L[c].astype(np.float16) for c in NC})
        runs = json.loads(run_file.read_text()) if run_file.exists() else {}   # other runs may share the file
        runs[key] = {"hist": hist, "selected_epoch": best_ep, "val_key": vkey, "recipe": recipe(),
                     "backbone": bb, "split": {"train": trv, "val": vav, "test": tev},
                     "test_selected": hist[best_ep]["test"]}
        tmp = run_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(runs, indent=1))
        tmp.replace(run_file)
        print(f"[{key}] selected ep{best_ep}: {hist[best_ep]['test']}", flush=True)
        del net, opt, best_state, ema
        torch.cuda.empty_cache()


def export_feats(root: Path, mirror: Path, ckpt: Path, out_npy: Path):
    """Pooled features of every labelled frame from a saved checkpoint (BACKBONE as in training)."""
    items = load_frames(root, mirror, load_maps(root))
    frames = np.load(mirror / "frames448.npy", mmap_mode="r")
    bb = os.environ.get("BACKBONE", "swin_t")
    net = make_net(bb, None, load_maps(root)).to(DEV).to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    _, Fe = infer(net, frames, items["row"], feats=True)
    np.save(out_npy, Fe)
    print("saved", out_npy, Fe.shape, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "feats":
        export_feats(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
    elif sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
            [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "1").split(",")],
            int(sys.argv[6]) if len(sys.argv) > 6 else 12)
