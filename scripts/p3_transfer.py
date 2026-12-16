"""P3-v1: does the sim-pretrained stillness/ego representation transfer?

Extract P1-net encoder features (GAP of e3) for all real usable CholecT50
pairs; then 5-fold video-level CV verb probes on {clip}, {p1}, {clip+p1}.
If clip+p1 > clip on verbs, the sim-pretrained motion/ego representation
adds real-data value (transfer evidence for SG-EDN).

Usage: python p3_transfer.py <cholect50_root> <mirror_dir> <stageA_dir> <p1_ckpt> <out_dir>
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
HIMG, WIMG = 240, 320
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

_G = {}


def _load_pair(item):
    vid, frame = item  # frame is 1-based
    f_cur = ROOT / "data" / vid / f"{frame - 1:06d}.png"
    f_prev = ROOT / "data" / vid / f"{frame - 2:06d}.png"
    a = cv2.imread(str(f_prev), cv2.IMREAD_COLOR)
    b = cv2.imread(str(f_cur), cv2.IMREAD_COLOR)
    if a is None or b is None:
        return None
    a = cv2.resize(a, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (WIMG, HIMG), interpolation=cv2.INTER_AREA)
    x = np.concatenate([a[:, :, ::-1], b[:, :, ::-1]], 2).astype(np.float32) / 255.0
    return x.transpose(2, 0, 1)


def extract_p1_feats(merged_df, net):
    feats = np.zeros((len(merged_df), 128), np.float32)
    items = list(zip(merged_df["video"], merged_df["frame"]))
    B = 256
    t0 = time.time()
    with Pool(32) as pool:
        results = pool.map(_load_pair, items, chunksize=64)
    print(f"imread done ({time.time()-t0:.0f}s)", flush=True)
    feats_list = []
    for i in range(0, len(results), B):
        batch = [r for r in results[i:i + B] if r is not None]
        if not batch:
            continue
        xb = torch.from_numpy(np.stack(batch)).to(DEV)
        with torch.no_grad():
            s1 = net.e1(xb); s2 = net.e2(net.pool(s1)); s3 = net.e3(net.pool(s2))
            pooled = torch.nn.functional.adaptive_avg_pool2d(s3, 1).flatten(1)
        feats_list.append(pooled.cpu().numpy())
    feats = np.concatenate(feats_list)
    return feats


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
    bs = 4096
    for ep in range(epochs):
        lin.train()
        idx = torch.randperm(len(Xtr_t), device=DEV)
        for i in range(0, len(Xtr_t), bs):
            j = idx[i:i + bs]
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
    clip = pd.DataFrame({"video": zc["video"], "frame": zc["frame"],
                         "row": np.arange(len(zc["video"]))})
    ego = pd.concat([pd.read_csv(p) for p in sorted(STAGE_A.glob("ego_VID*.csv"))],
                    ignore_index=True)
    ego = ego[ego["ok"] == 1][["video", "frame", "ego_tx"]]
    m = clip.merge(ego, on=["video", "frame"]).reset_index(drop=True)
    print(f"usable pairs: {len(m)}", flush=True)

    net = Net().to(DEV)
    net.load_state_dict(torch.load(CKPT, map_location=DEV))
    net.eval()

    cache = MIRROR / "p1_real_feats.npz"
    if cache.exists():
        z = np.load(cache)
        P1X = z["X"]
        assert len(P1X) == len(m)
    else:
        P1X = extract_p1_feats(m, net)
        np.savez_compressed(cache, X=P1X)
    print(f"p1 features: {P1X.shape} ({time.time()-t0:.0f}s)", flush=True)

    rows = m["row"].to_numpy()
    CLIPX = zc["X"].astype(np.float32)[rows]
    Yv = zc["Yv"][rows]
    vids = m["video"].to_numpy()
    ego_tx = m["ego_tx"].to_numpy()
    edges = np.quantile(ego_tx, [0.2, 0.4, 0.6, 0.8])
    bins = np.searchsorted(edges, ego_tx, side="right")
    uniq = sorted(set(vids))

    FEATS = {"clip": CLIPX, "p1": P1X, "clip+p1": np.hstack([CLIPX, P1X])}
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
            print(f"[fold{k}] {fname:>8}: val={va_ap:.3f} test={ov:.3f}", flush=True)

    print("\n===== verb AP: feature set x ego quintile (mean±std, 5 folds) =====")
    results = {"edges": edges.tolist()}
    for fname in FEATS:
        cells = []
        for b in range(5):
            v = curves[fname][b]
            cells.append(f"{np.mean(v):.3f}±{np.std(v):.3f}")
        print(f"{fname:>8}: {' '.join(cells)} | overall "
              f"{np.mean(overall[fname]):.3f}±{np.std(overall[fname]):.3f}")
        results[fname] = {"bins": [float(np.mean(curves[fname][b])) for b in range(5)],
                          "overall": [float(x) for x in overall[fname]]}
    (OUT / "p3v1_results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT}/p3v1_results.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
