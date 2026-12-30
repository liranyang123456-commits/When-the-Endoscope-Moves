"""S3b (2026-12-25): temporal head trained on OUT-OF-FOLD probabilities (stacking), official 5-fold protocol.

S3 showed that a TCN trained on in-fold features loses to plain EMA: the backbone has fit its own training
videos, so their features/scores are over-confident. Here every video's input is the prediction of the
official-fold model for which that video was a TEST video (each video is tested exactly once over the five
official folds), so training, validation and test inputs all come from models that never saw them.
For test fold k: the head is trained on the 35 training videos of fold k, the epoch is selected on its 5
validation videos (mean AP of i/v/t/ivt), and the 10 test videos are scored once.

Streams: STREAMS env, comma list of name=pattern with {k} for the fold (default: old M5 streams).
Env as s3_temporal.py (MODE, SKIP, HID, LAYERS, DROP_IN, EPOCHS, LR, SEEDS) + MOTION none|comp|shuf.
Usage: python scripts/s3b_oof.py <out_json>
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("ROOT", str(ROOT / "data/offline_kit/data/cholect50"))
os.environ.setdefault("MIRROR", str(ROOT / "data/offline_kit/mirror"))
os.environ.setdefault("RAFT", str(ROOT / "data/offline_kit/results/cholect50_stageA_raft/raft_feats.npz"))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import s3_temporal as s  # noqa: E402
from eval_official import load_maps  # noqa: E402
from rn50_official import CROSSVAL, load_frames, split  # noqa: E402

A = ROOT / "results/logits_archive"
DEFAULT = (f"r50x3={A}/logits_resnet50_fold{{k}}_seed0.npz|{A}/logits_resnet50_fold{{k}}_seed1.npz|"
           f"{A}/logits_resnet50_fold{{k}}_seed2.npz,cnxT={A}/logits_convnext_tiny_fold{{k}}_seed0.npz,"
           f"swinT={A}/logits_swin_t_fold{{k}}_seed0.npz")


def main():
    out_json = Path(sys.argv[1])
    items = load_frames(s.ROOT, s.MIR, load_maps(s.ROOT))
    names = [l.split()[1] for l in (s.ROOT / "dict/triplet.txt").read_text().split("\n") if l.strip()]
    null = [i for i, n in enumerate(names) if n.endswith("null_verb,null_target")]
    video, N = items["video"], len(items["row"])
    Y = np.concatenate([items[c] for c in s.KEYS], 1).astype(np.float32)
    fold_of = {f"VID{v:02d}": k for k, vs in CROSSVAL.items() for v in vs}
    streams = [x.split("=", 1) for x in os.environ.get("STREAMS", DEFAULT).split(",")]
    # OOF probability table: row of video v taken from the model of the fold where v is a test video
    oof = []
    for name, pat in streams:
        Pn = np.full((N, s.NOUT), np.nan, np.float32)
        for k in range(1, 6):
            ps = []
            for f in pat.split("|"):
                z = np.load(f.format(k=k))
                assert (z["video"] == video).all() and (z["frame"] == items["frame"]).all(), f
                ps.append(np.concatenate([1 / (1 + np.exp(-z[c].astype(np.float32))) for c in s.KEYS], 1))
            m = np.array([fold_of[v] == k for v in video])
            Pn[m] = np.mean(ps, 0)[m]
        assert np.isfinite(Pn).all(), name
        oof.append(Pn)
        print(f"stream {name}: OOF table built", flush=True)
    Pf = np.mean(oof, 0)                                        # uniform fusion (frame baseline)
    Xin = np.concatenate([s.logit(p) / 4 for p in oof], 1)
    if s.MOTION != "none":
        z = np.load(s.RAFT, allow_pickle=True)
        zv, zf, zm = z["video"], z["frame"], z["comp16"]
        lut = {(v, int(f)): i for i, (v, f) in enumerate(zip(zv, zf))}
        M = np.zeros((N, 17), np.float32)
        for i, (v, f) in enumerate(zip(video, items["frame"])):
            j = lut.get((v, int(f)))
            if j is not None:
                M[i, :16] = zm[j]; M[i, 16] = 1
        M[:, :16] = (M[:, :16] - M[:, :16].mean(0)) / (M[:, :16].std(0) + 1e-5)
        if s.MOTION == "shuf":
            rng = np.random.default_rng(123)
            for v in np.unique(video):
                ix = np.where(video == v)[0]
                M[ix] = M[rng.permutation(ix)]
        Xin = np.concatenate([Xin, M], 1)
    order = {v: np.where(video == v)[0][np.argsort(items["frame"][video == v])] for v in np.unique(video)}
    Xt, Yt = torch.from_numpy(Xin.astype(np.float32)), torch.from_numpy(Y)
    Lf = torch.from_numpy(s.logit(Pf).astype(np.float32))
    off = s.MODE == "offline"
    res = {"config": {k: getattr(s, k) for k in ("MODE", "SKIP", "MOTION", "HID", "LAYERS", "DROP_IN", "EPOCHS",
                                                  "LR")} | {"streams": [n for n, _ in streams]}, "folds": {}}
    for k in range(1, 6):
        t0 = time.time()
        trv, vav, tev = split(k)
        va, te = np.isin(video, vav), np.isin(video, tev)
        # EMA baseline on the same OOF fusion, alpha per task on validation
        cache = {a: s.ema(Pf, video, a, off) for a in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)}
        Pe = Pf.copy(); al = {}
        for c in s.KEYS:
            best = (s.score(items, va, Pf[va], null)[c], 0.0)
            for a, Pa in cache.items():
                tmp = Pf.copy(); tmp[:, s.SL[c]] = Pa[:, s.SL[c]]
                v_ = s.score(items, va, tmp[va], null)[c]
                if v_ > best[0]:
                    best = (v_, a)
            al[c] = best[1]
            if best[1]:
                Pe[:, s.SL[c]] = cache[best[1]][:, s.SL[c]]
        fr = {"frame": s.score(items, te, Pf[te], null), "ema": s.score(items, te, Pe[te], null), "alpha": al}
        Ps = []
        for seed in s.SEEDS:
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            net = s.TCN(Xin.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=s.LR, weight_decay=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, s.EPOCHS * len(trv))
            best, bestP = -1, None
            for ep in range(s.EPOCHS):
                net.train()
                for v in rng.permutation(trv):
                    ix = torch.from_numpy(order[v])
                    o = net(Xt[ix].T[None])[0].T + (Lf[ix] if s.SKIP else 0)
                    loss = sum(F.binary_cross_entropy_with_logits(o[:, s.SL[c]], Yt[ix, s.SL[c]]) for c in s.KEYS)
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                net.eval(); P = Pf.copy()
                with torch.no_grad():
                    for v in vav + tev:
                        ix = torch.from_numpy(order[v])
                        P[order[v]] = torch.sigmoid(net(Xt[ix].T[None])[0].T + (Lf[ix] if s.SKIP else 0)).numpy()
                sv = s.score(items, va, P[va], null)["mean"]
                if sv > best:
                    best, bestP = sv, P.copy()
            Ps.append(bestP)
        Pm = np.mean(Ps, 0)
        fr["tcn"] = s.score(items, te, Pm[te], null)
        res["folds"][k] = fr
        f = lambda d: " ".join(f"{100*d[c]:.1f}" for c in ("i", "v", "t", "ivt", "mean"))
        print(f"fold {k}: frame {f(fr['frame'])} | ema {f(fr['ema'])} | tcn {f(fr['tcn'])} ({time.time()-t0:.0f}s)",
              flush=True)
    for m in ("frame", "ema", "tcn"):
        res[m + "_mean"] = {c: float(np.mean([res["folds"][k][m][c] for k in range(1, 6)]))
                            for c in ("i", "v", "t", "ivt", "mean")}
        print(f"5-fold {m:5s} " + " ".join(f"{100*v:.1f}" for v in res[m + "_mean"].values()), flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
