"""P3-v2a: triplet main-table v0 on cached features (5-fold video CV).

Conditions (isolate the value of SIM pretraining, not extra parameters):
  clip         : frozen CLIP 2112-d
  clip+p1      : CLIP + sim-pretrained UNet features (128-d)
  clip+rand    : CLIP + random-init UNet features (128-d, same arch)
Heads: triplet(100) + verb(10) + instrument(6) multi-task probes.
Report: I / V / T / IV / IVT mAP per condition, mean±std over folds.

Usage: python p3v2_triplet.py <cholect50_root> <mirror_dir> <stageA_dir> <p1_ckpt> <out_dir>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/data/egomotion/code/src")
sys.path.insert(0, "/data/egomotion/code/scripts")
from p3_transfer import extract_p1_feats  # noqa: E402
from train_stillness import Net  # noqa: E402

ROOT, MIRROR, STAGE_A = (Path(a) for a in sys.argv[1:4])
CKPT, OUT = Path(sys.argv[5 - 1]), Path(sys.argv[5])
DEV = "cuda" if torch.cuda.is_available() else "cpu"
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


def train_probe(Xtr, Ytr, Xva, Yva, epochs=100, lr=1e-3):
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
    ego = ego[ego["ok"] == 1][["video", "frame"]]
    m = clip.merge(ego, on=["video", "frame"]).reset_index(drop=True)
    rows = m["row"].to_numpy()
    vids = m["video"].to_numpy()

    # P1 (sim-pretrained) features — cached by p3_transfer
    P1X = np.load(MIRROR / "p1_real_feats.npz")["X"]
    # random-init features (same arch, seeded) — cache
    rcache = MIRROR / "rand_real_feats.npz"
    if rcache.exists():
        RANDX = np.load(rcache)["X"]
    else:
        torch.manual_seed(123)
        net = Net().to(DEV).eval()          # random init, no load
        RANDX = extract_p1_feats(m, net)
        np.savez_compressed(rcache, X=RANDX)
    print(f"features ready ({time.time()-t0:.0f}s): P1{P1X.shape} RAND{RANDX.shape}",
          flush=True)

    CLIPX = zc["X"].astype(np.float32)[rows]
    Y = {"triplet": zc["Yt"][rows], "verb": zc["Yv"][rows],
         "instrument": zc["Yi"][rows]}
    # component masks for triplet metric aggregation: reuse dict composition
    # IVT = full triplet mAP (100 classes); also report verb/instrument APs.
    FEATS = {"clip": CLIPX,
             "clip+p1": np.hstack([CLIPX, P1X]),
             "clip+rand": np.hstack([CLIPX, RANDX])}

    uniq = sorted(set(vids))
    results = {}
    acc = {f: {t: [] for t in Y} for f in FEATS}
    for k in range(5):
        te_v = set(uniq[k::5]); va_v = set(uniq[(k + 1) % 5::5]) - te_v
        te = np.isin(vids, list(te_v)); va = np.isin(vids, list(va_v)); tr = ~(te | va)
        for fname, X in FEATS.items():
            for task, Yt in Y.items():
                score, va_ap = train_probe(X[tr], Yt[tr], X[va], Yt[va])
                logits = score(X[te])
                ap, _ = ap_per_class(Yt[te], logits)
                acc[fname][task].append(ap)
                print(f"[fold{k}] {fname:>9}/{task:>10}: test={ap:.4f}", flush=True)

    print("\n===== main-table v0 (5-fold mean±std) =====")
    for fname in FEATS:
        row = {t: (float(np.mean(acc[fname][t])), float(np.std(acc[fname][t])))
               for t in Y}
        results[fname] = {t: {"mean": v[0], "std": v[1]} for t, v in row.items()}
        print(f"{fname:>9}: " + " ".join(
            f"{t}={v[0]:.4f}±{v[1]:.3f}" for t, v in row.items()))
    (OUT / "p3v2_results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT}/p3v2_results.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
