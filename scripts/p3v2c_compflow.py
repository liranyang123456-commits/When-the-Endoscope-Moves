"""P3-v2c: decoupled motion features on REAL data (the structured path).

For each usable real pair: dense flow -> compensate with the P1 net's
PREDICTED homography -> pool (global) -> 16-d feature. Compare verb probes:
  clip | clip+rawflow | clip+compflow | clip+raw+comp
5-fold video CV + ego-quintile curves. If compflow > rawflow (esp. in high
ego bins), the decoupled motion stream carries decoupling value on REAL data.

Usage: python p3v2c_compflow.py <root> <mirror> <stageA> <p1_ckpt> <out>
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, "/data/egomotion/code/scripts")
from train_stillness import Net  # noqa: E402

ROOT, MIRROR, STAGE_A = (Path(a) for a in sys.argv[1:4])
CKPT, OUT = Path(sys.argv[5 - 1]), Path(sys.argv[5])
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
OUT.mkdir(parents=True, exist_ok=True)


def _pair_frames(item):
    vid, frame = item
    a = cv2.imread(str(ROOT / "data" / vid / f"{frame-2:06d}.png"), cv2.IMREAD_COLOR)
    b = cv2.imread(str(ROOT / "data" / vid / f"{frame-1:06d}.png"), cv2.IMREAD_COLOR)
    if a is None or b is None:
        return None, None
    a = cv2.resize(a, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
    g1 = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    x = np.concatenate([a[:, :, ::-1], b[:, :, ::-1]], 2).astype(np.float32) / 255.0
    return x.transpose(2, 0, 1), (g1, g2)


def pooled(fx, fy):
    mag = np.hypot(fx, fy)
    ang = np.arctan2(fy, fx)
    hist = np.histogram(ang, bins=8, range=(-np.pi, np.pi))[0] / fx.size
    q = np.percentile(mag, [25, 50, 75, 95])
    return np.concatenate([[fx.mean(), fy.mean(), mag.mean(), mag.std()],
                           q, hist]).astype(np.float32)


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


def train_probe(Xtr, Ytr, Xva, Yva, epochs=80, lr=1e-3):
    n_cls = Ytr.shape[1]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    n = lambda x: (x - mu) / sd
    lin = torch.nn.Linear(Xtr.shape[1], n_cls).to(DEV)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t = torch.tensor(n(Xtr), device=DEV, dtype=torch.float32)
    Ytr_t = torch.tensor(Ytr, device=DEV)
    Xva_t = torch.tensor(n(Xva), device=DEV, dtype=torch.float32)
    best, best_state = -1.0, {k: v.clone() for k, v in lin.state_dict().items()}
    for ep in range(epochs):
        lin.train()
        idx = torch.randperm(len(Xtr_t), device=DEV)
        for i in range(0, len(Xtr_t), 4096):
            j = idx[i:i + 4096]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                lin(Xtr_t[j]), Ytr_t[j])
            opt.zero_grad(); loss.backward(); opt.step()
        lin.eval()
        with torch.no_grad():
            va_ap, _ = ap_per_class(Yva, lin(Xva_t).cpu().numpy())
        if not np.isnan(va_ap) and va_ap > best:
            best, best_state = va_ap, {k: v.clone() for k, v in lin.state_dict().items()}
    lin.load_state_dict(best_state); lin.eval()

    def score(x):
        with torch.no_grad():
            return lin(torch.tensor(n(x), device=DEV, dtype=torch.float32)).cpu().numpy()
    return score, best


def main():
    t0 = time.time()
    zc = np.load(MIRROR / "clip_embed.npz", allow_pickle=True)
    df = pd.DataFrame({"video": zc["video"], "frame": zc["frame"],
                       "row": np.arange(len(zc["video"]))})
    ego = pd.concat([pd.read_csv(p) for p in sorted(STAGE_A.glob("ego_VID*.csv"))],
                    ignore_index=True)
    ego = ego[ego["ok"] == 1][["video", "frame", "ego_tx"]]
    m = df.merge(ego, on=["video", "frame"]).reset_index(drop=True)
    items = list(zip(m["video"], m["frame"]))
    print(f"pairs: {len(items)}", flush=True)

    net = Net().to(DEV)
    net.load_state_dict(torch.load(CKPT, map_location=DEV))
    net.eval()

    cache = MIRROR / "compflow_feats.npz"
    if cache.exists():
        z = np.load(cache)
        RAW, COMP = z["raw"], z["comp"]
    else:
        with Pool(32) as pool:
            pairs = pool.map(_pair_frames, items, chunksize=64)
        RAW, COMP = [], []
        B = 256
        yy, xx = np.mgrid[0:HIMG, 0:WIMG].astype(np.float32)
        for i in range(0, len(pairs), B):
            chunk = pairs[i:i + B]
            xs = [p[0] for p in chunk if p[0] is not None]
            if not xs:
                continue
            with torch.no_grad():
                xb = torch.from_numpy(np.stack(xs)).to(DEV)
                _, pts_all = net(xb)
            pts_all = pts_all.cpu().numpy().reshape(-1, 4, 2)
            cs = np.array([[0, 0], [WIMG, 0], [WIMG, HIMG], [0, HIMG]], np.float32)
            k = 0
            for p in chunk:
                if p[0] is None:
                    RAW.append(np.zeros(16, np.float32))
                    COMP.append(np.zeros(16, np.float32))
                    continue
                g1, g2 = p[1]
                flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5,
                                                    1.2, 0)
                RAW.append(pooled(flow[..., 0].ravel(), flow[..., 1].ravel()))
                pts = pts_all[k]; k += 1
                Hp, _ = cv2.findHomography(cs, pts)
                if Hp is not None:
                    ph = np.stack([xx, yy, np.ones_like(xx)], -1) @ Hp.T.astype(np.float32)
                    wx = ph[..., 0] / ph[..., 2]
                    wy = ph[..., 1] / ph[..., 2]
                    COMP.append(pooled((flow[..., 0] - (wx - xx)).ravel(),
                                       (flow[..., 1] - (wy - yy)).ravel()))
                else:
                    COMP.append(RAW[-1])
            print(f"  {i+B}/{len(pairs)} ({time.time()-t0:.0f}s)", flush=True)
        RAW, COMP = np.stack(RAW), np.stack(COMP)
        np.savez_compressed(cache, raw=RAW, comp=COMP)
    print(f"features: raw{RAW.shape} comp{COMP.shape} ({time.time()-t0:.0f}s)", flush=True)

    rows = m["row"].to_numpy()
    CLIP = zc["X"].astype(np.float32)[rows]
    Yv = zc["Yv"][rows]
    vids = m["video"].to_numpy()
    ego_tx = m["ego_tx"].to_numpy()
    edges = np.quantile(ego_tx, [0.2, 0.4, 0.6, 0.8])
    bins = np.searchsorted(edges, ego_tx, side="right")
    uniq = sorted(set(vids))
    FEATS = {"clip": CLIP, "clip+raw": np.hstack([CLIP, RAW]),
             "clip+comp": np.hstack([CLIP, COMP]),
             "clip+raw+comp": np.hstack([CLIP, RAW, COMP])}
    curves = {f: [[] for _ in range(5)] for f in FEATS}
    overall = {f: [] for f in FEATS}
    for k in range(5):
        te_v = set(uniq[k::5]); va_v = set(uniq[(k + 1) % 5::5]) - te_v
        te = np.isin(vids, list(te_v)); va = np.isin(vids, list(va_v)); tr = ~(te | va)
        for fname, X in FEATS.items():
            score, va_ap = train_probe(X[tr], Yv[tr], X[va], Yv[va])
            logits = score(X[te])
            ov, _ = ap_per_class(Yv[te], logits)
            overall[fname].append(ov)
            te_bins = bins[te]
            for b in range(5):
                msk = te_bins == b
                if msk.sum() >= 30:
                    bap, _ = ap_per_class(Yv[te][msk], logits[msk])
                    curves[fname][b].append(bap)
            print(f"[fold{k}] {fname:>13}: test={ov:.4f}", flush=True)
    print("\n===== verb AP by feature set (5-fold) =====")
    results = {"edges": edges.tolist()}
    for fname in FEATS:
        cells = [f"{np.mean(curves[fname][b]):.3f}" for b in range(5)]
        print(f"{fname:>13}: {' '.join(cells)} | overall "
              f"{np.mean(overall[fname]):.4f}±{np.std(overall[fname]):.4f}")
        results[fname] = {"bins": [float(np.mean(curves[fname][b])) for b in range(5)],
                          "overall": [float(x) for x in overall[fname]]}
    (OUT / "p3v2c_results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT}/p3v2c_results.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
