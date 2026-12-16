"""Stage-B2: flow-feature probes under ego-motion bins, 5-fold video-level CV.

The decisive asymmetry test: if motion-pollution is real, the FLOW-feature verb
probe degrades much more with ego-motion than the instrument probe
(instruments are recognizable from appearance; verbs need relative motion).

Feature sets: flow (84-d), clip (2112-d), clip+flow.
Protocol: 5 video-disjoint folds; global ego quintile edges; mean±std over folds.

Usage: python stageB2_flow_probe.py <cholect50_root> <mirror_dir> <stageA_dir> <out_dir>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT, MIRROR, STAGE_A, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

FEATSETS = ("flow", "clip", "clip+flow")
TASKS = ("verb", "instr")


def ap_per_class(y, s):
    """Per-class AP for ALL classes (NaN where class has no positives)."""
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
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_cls = Ytr.shape[1]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    n = lambda x: (x - mu) / sd
    lin = torch.nn.Linear(Xtr.shape[1], n_cls).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t = torch.tensor(n(Xtr), device=dev, dtype=torch.float32)
    Ytr_t = torch.tensor(Ytr, device=dev)
    Xva_t = torch.tensor(n(Xva), device=dev, dtype=torch.float32)
    best, best_state = -1.0, {k: v.clone() for k, v in lin.state_dict().items()}
    bs = 4096
    for ep in range(epochs):
        lin.train()
        idx = torch.randperm(len(Xtr_t), device=dev)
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
            return lin(torch.tensor(n(x), device=dev, dtype=torch.float32)).cpu().numpy()
    return score, best


def main():
    t0 = time.time()
    zc = np.load(MIRROR / "clip_embed.npz", allow_pickle=True)
    zf = np.load(MIRROR / "flow_features.npz", allow_pickle=True)
    clip = pd.DataFrame({"video": zc["video"], "frame": zc["frame"], "row": np.arange(len(zc["video"]))})
    flow = pd.DataFrame({"video": zf["video"], "frame": zf["frame"], "frow": np.arange(len(zf["video"]))})
    ego = pd.concat([pd.read_csv(p) for p in sorted(STAGE_A.glob("ego_VID*.csv"))], ignore_index=True)
    ego = ego[ego["ok"] == 1][["video", "frame", "ego_tx"]]
    m = clip.merge(flow, on=["video", "frame"]).merge(ego, on=["video", "frame"])
    print(f"[data] joined pairs: {len(m)} ({time.time()-t0:.0f}s)", flush=True)

    rows = m["row"].to_numpy(); frows = m["frow"].to_numpy()
    Xc = zc["X"].astype(np.float32)[rows]
    Xf = zf["X"].astype(np.float32)[frows]
    ego_tx = m["ego_tx"].to_numpy()
    vids = m["video"].to_numpy()
    Y = {"verb": zc["Yv"][rows], "instr": zc["Yi"][rows]}
    FEATS = {"flow": Xf, "clip": Xc, "clip+flow": np.hstack([Xc, Xf])}

    uniq = sorted(set(vids))
    print(f"[data] videos: {len(uniq)}", flush=True)
    edges = np.quantile(ego_tx, [0.2, 0.4, 0.6, 0.8])
    bins = np.searchsorted(edges, ego_tx, side="right")
    print(f"[bins] quintile edges: {np.round(edges, 1)}", flush=True)

    # accumulators
    curves = {f: {t: [[] for _ in range(5)] for t in TASKS} for f in FEATSETS}
    overall = {f: {t: [] for t in TASKS} for f in FEATSETS}
    verb_class_drop = []  # per fold: per-class AP bin4 - bin0 (flow)

    for k in range(5):
        te_v = set(uniq[k::5]); va_v = set(uniq[(k + 1) % 5::5]) - te_v
        te = np.isin(vids, list(te_v)); va = np.isin(vids, list(va_v)); tr = ~(te | va)
        print(f"\n[fold {k}] test={len(te)} val={len(va)} train={len(tr)} "
              f"testvideos={sorted(te_v)[:4]}...", flush=True)
        for fname in FEATSETS:
            X = FEATS[fname]
            for task in TASKS:
                score, va_ap = train_probe(X[tr], Y[task][tr], X[va], Y[task][va])
                logits = score(X[te])
                ov, aps = ap_per_class(Y[task][te], logits)
                overall[fname][task].append(ov)
                te_bins = bins[te]
                for b in range(5):
                    msk = te_bins == b
                    if msk.sum() >= 30:
                        bap, _ = ap_per_class(Y[task][te][msk], logits[msk])
                        curves[fname][task][b].append(bap)
                if fname == "flow" and task == "verb":
                    ap0, aps0 = ap_per_class(Y[task][te][te_bins == 0], logits[te_bins == 0])
                    ap4, aps4 = ap_per_class(Y[task][te][te_bins == 4], logits[te_bins == 4])
                    verb_class_drop.append(np.array(aps4) - np.array(aps0))
                print(f"  {fname:>9}/{task}: val={va_ap:.3f} test={ov:.3f}", flush=True)

    print("\n===== AP by ego-motion quintile (mean±std over 5 folds) =====")
    header = f"{'feature/task':>16} " + " ".join(f"bin{b}" for b in range(5))
    print(header)
    table = {}
    for fname in FEATSETS:
        for task in TASKS:
            cells, mean_cells = [], []
            for b in range(5):
                v = curves[fname][task][b]
                if v:
                    cells.append(f"{np.mean(v):.3f}±{np.std(v):.3f}")
                    mean_cells.append(float(np.mean(v)))
                else:
                    cells.append("  -  "); mean_cells.append(float("nan"))
            print(f"{fname+'/'+task:>16} " + " ".join(cells))
            table[f"{fname}/{task}"] = {"bins": mean_cells,
                                        "overall": [float(x) for x in overall[fname][task]]}

    drops = np.nanmean(np.stack(verb_class_drop), 0)
    verbs = [l.split(maxsplit=1)[1] for l in (ROOT / "dict" / "verb.txt").read_text().splitlines()]
    print("\nflow-probe per-verb AP change (bin4 - bin0, avg over folds):")
    for v, d in sorted(zip(verbs, drops), key=lambda x: x[1]):
        print(f"  {v:>10}: {d:+.3f}")

    (OUT / "stageB2_results.json").write_text(json.dumps(
        {"quintile_edges_px": edges.tolist(), "table": table,
         "verb_drop_flow": dict(zip(verbs, drops.tolist()))}, indent=1))
    print(f"\nwrote {OUT}/stageB2_results.json ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
