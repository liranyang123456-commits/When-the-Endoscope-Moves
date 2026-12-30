"""S3 prototype (2026-12-24): temporal head on cached frame features, official CholecT50 protocol.

Inputs per fold: pooled features + frame logits of the S1/S2 Base backbones (official_v6.py), saved for every
labelled frame in rn50_official.load_frames order. A dilated temporal convolution network (causal = online,
symmetric = offline) predicts I/V/T/IVT for every frame of a video. The frame-fusion scores (mean of the
backbones' probabilities) and their causal EMA / zero-phase bi-EMA (alpha tuned per task on validation) are
the baselines the head must beat.

Variants (env):
  MODE    causal | offline
  INPUT   feat | feat+prob          (prob = frame-fusion probabilities, 131-d)
  SKIP    0 | 1                     output = logit(frame fusion) + head  (residual on the frame scores)
  MOTION  none | raw | comp | shuf  RAFT motion statistics of the previous->current frame pair (16-d,
                                    results/cholect50_stageA_raft/raft_feats.npz); shuf = the same features
                                    permuted across frames within each video (control for "any extra input")
  HID, LAYERS, DROP_IN, EPOCHS, LR, SEEDS

Usage: python s3_temporal.py <fold> <out_json> <feat_npy> <logit_npz> [<feat_npy> <logit_npz> ...]
Epoch selected on the validation mean AP of i/v/t/ivt; the test split is only reported.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rn50_official import NC, load_frames, metrics, split  # noqa: E402
from eval_official import load_maps  # noqa: E402

ROOT = Path(os.environ.get("ROOT", "/data/egomotion/data/cholect50"))
MIR = Path(os.environ.get("MIRROR", "/data/egomotion/data/raw/cholect50_hf"))
RAFT = Path(os.environ.get("RAFT", "/data/egomotion/results/cholect50_stageA_raft/raft_feats.npz"))
MODE = os.environ.get("MODE", "causal")
INPUT = os.environ.get("INPUT", "feat")
SKIP = int(os.environ.get("SKIP", "1"))
MOTION = os.environ.get("MOTION", "none")
HID = int(os.environ.get("HID", "256"))
LAYERS = int(os.environ.get("LAYERS", "9"))
DROP_IN = float(os.environ.get("DROP_IN", "0.5"))
EPOCHS = int(os.environ.get("EPOCHS", "40"))
LR = float(os.environ.get("LR", "5e-4"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
DEV = os.environ.get("DEV", "cpu")
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
KEYS = ("i", "v", "t", "ivt")
SL = {}
_o = 0
for _k in KEYS:
    SL[_k] = slice(_o, _o + NC[_k]); _o += NC[_k]
NOUT = _o


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def score(items, sel, P, null):
    """P: (N_sel, 131) probabilities -> metrics dict incl. mean of the four tasks."""
    m = metrics(items, sel, {k: logit(P[:, SL[k]]) for k in KEYS}, null)
    m["mean"] = float(np.mean([m[k] for k in KEYS]))
    return {k: m[k] for k in ("i", "v", "t", "ivt", "ivt_nonull", "mean")}


def ema(P, vids, a, offline):
    out = np.empty_like(P)
    for v in np.unique(vids):
        ix = np.where(vids == v)[0]
        x = P[ix]
        f = np.empty_like(x); s = x[0]
        for t in range(len(x)):
            s = a * s + (1 - a) * x[t]; f[t] = s
        if offline:
            b = np.empty_like(x); s = x[-1]
            for t in range(len(x) - 1, -1, -1):
                s = a * s + (1 - a) * x[t]; b[t] = s
            f = (f + b) / 2
        out[ix] = f
    return out


class TCN(nn.Module):
    def __init__(self, din):
        super().__init__()
        self.drop = nn.Dropout(DROP_IN)
        self.inp = nn.Conv1d(din, HID, 1)
        self.convs = nn.ModuleList(nn.Conv1d(HID, HID, 3, dilation=2 ** l) for l in range(LAYERS))
        self.mix = nn.ModuleList(nn.Conv1d(HID, HID, 1) for _ in range(LAYERS))
        self.out = nn.Conv1d(HID, NOUT, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):                                       # x: (1, din, T)
        h = self.inp(self.drop(x))
        for l, (c, m) in enumerate(zip(self.convs, self.mix)):
            d = 2 ** l
            hp = F.pad(h, (2 * d, 0) if MODE == "causal" else (d, d), mode="replicate")
            h = h + m(F.dropout(F.relu(c(hp)), 0.2, self.training))
        return self.out(h)                                      # (1, NOUT, T)


def main():
    fold, out_json = int(sys.argv[1]), Path(sys.argv[2])
    srcs = list(zip(sys.argv[3::2], sys.argv[4::2]))
    maps = load_maps(ROOT)
    names = [l.split()[1] for l in (ROOT / "dict/triplet.txt").read_text().split("\n") if l.strip()]
    null = [i for i, n in enumerate(names) if n.endswith("null_verb,null_target")]
    items = load_frames(ROOT, MIR, maps)
    N = len(items["row"])
    Y = np.concatenate([items[k] for k in KEYS], 1).astype(np.float32)
    feats, probs = [], []
    for fn, ln in srcs:
        Fe = np.load(fn).astype(np.float32)
        z = np.load(ln)
        assert Fe.shape[0] == N and (z["video"] == items["video"]).all() and (z["frame"] == items["frame"]).all()
        feats.append(Fe)
        probs.append(np.concatenate([1 / (1 + np.exp(-z[k].astype(np.float32))) for k in KEYS], 1))
    X = np.concatenate(feats, 1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-5)
    Pf = np.mean(probs, 0)                                      # frame fusion
    parts = [X]
    if INPUT == "feat+prob":
        parts.append(logit(Pf) / 4)
    if MOTION != "none":
        z = np.load(RAFT, allow_pickle=True)
        key = {"raw": "raw16", "comp": "comp16", "shuf": "comp16"}[MOTION]
        zv, zf, zm = z["video"], z["frame"], z[key]             # read each array once (npz decompresses on access)
        lut = {(v, int(f)): i for i, (v, f) in enumerate(zip(zv, zf))}
        M = np.zeros((N, 17), np.float32)
        for i, (v, f) in enumerate(zip(items["video"], items["frame"])):
            j = lut.get((v, int(f)))
            if j is not None:
                M[i, :16] = zm[j]; M[i, 16] = 1
        M[:, :16] = (M[:, :16] - M[:, :16].mean(0)) / (M[:, :16].std(0) + 1e-5)
        if MOTION == "shuf":
            rng = np.random.default_rng(123)
            for v in np.unique(items["video"]):
                ix = np.where(items["video"] == v)[0]
                M[ix] = M[rng.permutation(ix)]
        parts.append(M)
    Xin = np.concatenate(parts, 1).astype(np.float32)
    trv, vav, tev = split(fold)
    va, te = np.isin(items["video"], vav), np.isin(items["video"], tev)
    order = {}
    for v in np.unique(items["video"]):
        ix = np.where(items["video"] == v)[0]
        order[v] = ix[np.argsort(items["frame"][ix])]
    res = {"config": {k: globals()[k] for k in ("MODE", "INPUT", "SKIP", "MOTION", "HID", "LAYERS", "DROP_IN",
                                                 "EPOCHS", "LR")} | {"srcs": srcs, "fold": fold}}
    # baselines: frame fusion, and (bi-)EMA with alpha per task tuned on validation
    res["frame"] = {"val": score(items, va, Pf[va], null), "test": score(items, te, Pf[te], null)}
    off = MODE == "offline"
    Pe = Pf.copy()
    alphas = {}
    cache = {a: ema(Pf, items["video"], a, off) for a in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)}
    for k in KEYS:
        best = (score(items, va, Pf[va], null)[k], 0.0)
        for a, Pa in cache.items():
            tmp = Pf.copy(); tmp[:, SL[k]] = Pa[:, SL[k]]
            s = score(items, va, tmp[va], null)[k]
            if s > best[0]:
                best = (s, a)
        alphas[k] = best[1]
        if best[1] > 0:
            Pe[:, SL[k]] = cache[best[1]][:, SL[k]]
    res["ema"] = {"alpha": alphas, "val": score(items, va, Pe[va], null), "test": score(items, te, Pe[te], null)}
    print(f"frame  val {res['frame']['val']}\n       test {res['frame']['test']}", flush=True)
    print(f"ema{'(bi)' if off else ''} {alphas}\n       val {res['ema']['val']}\n       test {res['ema']['test']}",
          flush=True)

    Xt = torch.from_numpy(Xin).to(DEV)
    Yt = torch.from_numpy(Y).to(DEV)
    Lf = torch.from_numpy(logit(Pf).astype(np.float32)).to(DEV)
    train_v = [v for v in trv]
    all_v = sorted(order)
    seeds_out, Pseed = [], []
    for seed in SEEDS:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        net = TCN(Xin.shape[1]).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * len(train_v))
        best, best_P, hist = -1, None, []
        for ep in range(EPOCHS):
            t0 = time.time(); net.train(); tot = 0.0
            for v in rng.permutation(train_v):
                ix = torch.from_numpy(order[v]).to(DEV)
                o = net(Xt[ix].T[None])[0].T
                if SKIP:
                    o = o + Lf[ix]
                loss = sum(F.binary_cross_entropy_with_logits(o[:, SL[k]], Yt[ix, SL[k]]) for k in KEYS)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss)
            net.eval(); P = np.zeros_like(Pf)
            with torch.no_grad():
                for v in all_v:
                    ix = torch.from_numpy(order[v]).to(DEV)
                    o = net(Xt[ix].T[None])[0].T
                    if SKIP:
                        o = o + Lf[ix]
                    P[order[v]] = torch.sigmoid(o).cpu().numpy()
            sv, st = score(items, va, P[va], null), score(items, te, P[te], null)
            hist.append({"ep": ep, "loss": tot / len(train_v), "val": sv, "test": st})
            if sv["mean"] > best:
                best, best_P, best_ep = sv["mean"], P.copy(), ep
            if ep % 5 == 4 or ep == EPOCHS - 1:
                print(f"  seed{seed} ep{ep} loss {tot/len(train_v):.4f} | val {sv['i']:.4f} {sv['v']:.4f} "
                      f"{sv['t']:.4f} {sv['ivt']:.4f} m {sv['mean']:.4f} | test {st['i']:.4f} {st['v']:.4f} "
                      f"{st['t']:.4f} {st['ivt']:.4f} m {st['mean']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        seeds_out.append({"seed": seed, "selected_epoch": best_ep, "val": hist[best_ep]["val"],
                          "test": hist[best_ep]["test"], "hist": hist})
        Pseed.append(best_P)
        print(f"  seed{seed} selected ep{best_ep}: test {hist[best_ep]['test']}", flush=True)
    Pm = np.mean(Pseed, 0)
    res["tcn_seeds"] = seeds_out
    res["tcn_seed_mean"] = {k: float(np.mean([s["test"][k] for s in seeds_out])) for k in seeds_out[0]["test"]}
    res["tcn_ens"] = {"val": score(items, va, Pm[va], null), "test": score(items, te, Pm[te], null)}
    print(f"TCN seed-mean test {res['tcn_seed_mean']}\nTCN seed-ensemble test {res['tcn_ens']['test']}", flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    np.savez_compressed(out_json.with_suffix(".npz"), P=Pm.astype(np.float16), video=items["video"],
                        frame=items["frame"])


if __name__ == "__main__":
    main()
