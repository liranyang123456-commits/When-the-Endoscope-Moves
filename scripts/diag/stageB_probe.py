"""Stage-B: CLIP-embedding probes + AP-by-ego-motion-bin (the P1 test).

P1 (pollution hypothesis): verb AP falls as ego-motion magnitude rises,
while instrument AP (appearance-driven) stays flat.

Steps:
  1. extract per-frame CLIP embeddings from samples.json (decode base64+zlib)
  2. join with Stage-A ego metrics (video, frame)
  3. video-level split: 40 train / 5 val / 5 test
  4. linear probes (GPU): verbs(10), instruments(6), ego-only->verbs (shortcut test)
  5. mAP by ego-motion quintile bin on the test set

Usage: python stageB_probe.py <cholect50_root> <mirror_dir> <stageA_dir> <out_dir>
"""
from __future__ import annotations

import base64
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT, MIRROR, STAGE_A, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)


def load_dict(name: str) -> dict[int, str]:
    out = {}
    for line in (ROOT / "dict" / f"{name}.txt").read_text().splitlines():
        i, n = line.split(maxsplit=1)
        out[int(i)] = n
    return out


def multihot(rows: list[list[int]], n_cls: int) -> np.ndarray:
    m = np.zeros((len(rows), n_cls), dtype=np.float32)
    for i, ids in enumerate(rows):
        for v in ids:
            m[i, v - 1] = 1.0
    return m


def extract_embeddings():
    cache = MIRROR / "clip_embed.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"].astype(np.float32), z["video"], z["frame"], z["Yv"], z["Yi"], z["Yt"]
    print("[1] parsing samples.json ...", flush=True)
    t0 = time.time()
    samples = json.load(open(MIRROR / "samples.json"))["samples"]
    print(f"    {len(samples)} samples ({time.time()-t0:.0f}s)", flush=True)

    verb_dict, inst_dict, trip_dict = load_dict("verb"), load_dict("instrument"), load_dict("triplet")

    X, vids, frs, Yv, Yi, Yt = [], [], [], [], [], []
    bad = 0
    nonfinite = 0
    for s in samples:
        emb = s.get("clip_embeddings")
        if emb is None:
            bad += 1
            continue
        raw = base64.b64decode(emb["$binary"]["base64"])
        try:
            vec = np.frombuffer(zlib.decompress(raw), dtype=np.float16)
        except zlib.error:
            bad += 1
            continue
        if vec.size < 64:
            bad += 1
            continue
        v32 = vec.astype(np.float32)
        if not np.isfinite(v32).all():
            nonfinite += 1
            v32 = np.nan_to_num(v32, nan=0.0, posinf=0.0, neginf=0.0)
        X.append(v32)
        vids.append(s["video_id"])
        frs.append(s["frame_number"] + 1)  # 1-based, matches stage-A frame idx
        get = lambda f: [v for v in (c["label"] for c in s[f]["classifications"])] if s.get(f) else []
        vmap = {name: i for i, name in verb_dict.items()}  # name -> id
        imap = {name: i for i, name in inst_dict.items()}
        tmap = {name: i for i, name in trip_dict.items()}
        Yv.append([vmap[l] for l in get("verbs") if l in vmap])
        Yi.append([imap[l] for l in get("instruments") if l in imap])
        Yt.append([tmap[l] for l in get("triplets") if l in tmap])
    print(f"    embeddings ok={len(X)} bad={bad} nonfinite_rows={nonfinite} "
          f"dim={X[0].size if X else 0}", flush=True)
    X = np.stack(X)
    np.savez_compressed(
        cache, X=X.astype(np.float16), video=np.array(vids), frame=np.array(frs),
        Yv=multihot(Yv, len(verb_dict)), Yi=multihot(Yi, len(inst_dict)),
        Yt=multihot(Yt, len(trip_dict)))
    return X, np.array(vids), np.array(frs), multihot(Yv, len(verb_dict)), \
        multihot(Yi, len(inst_dict)), multihot(Yt, len(trip_dict))


def ap_per_class(y, s):
    """macro AP over classes (sklearn-free)."""
    aps = []
    for c in range(y.shape[1]):
        t = y[:, c]
        if t.sum() == 0:
            continue
        order = np.argsort(-s[:, c])
        t = t[order]
        prec = np.cumsum(t) / (np.arange(len(t)) + 1)
        aps.append(float((prec * t).sum() / t.sum()))
    return float(np.mean(aps)), aps


def train_probe(Xtr, Ytr, Xva, Yva, Xte, Yte, name, epochs=60, lr=1e-3, wd=1e-4):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_cls = Ytr.shape[1]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    def n(x): return (x - mu) / sd
    lin = torch.nn.Linear(Xtr.shape[1], n_cls).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    Xtr_t = torch.tensor(n(Xtr), device=dev); Ytr_t = torch.tensor(Ytr, device=dev)
    Xva_t = torch.tensor(n(Xva), device=dev); Yva_t = torch.tensor(Yva, device=dev)
    Xte_t = torch.tensor(n(Xte), device=dev)
    bs = 4096
    best_state = {k: v.clone() for k, v in lin.state_dict().items()}  # init fallback
    best, patience = -1.0, 0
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
        if np.isnan(va_ap):
            continue
        if va_ap > best:
            best, best_state, patience = va_ap, {k: v.clone() for k, v in lin.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 8:
                break
    lin.load_state_dict(best_state); lin.eval()
    with torch.no_grad():
        te_logits = lin(Xte_t).cpu().numpy()
    te_ap, _ = ap_per_class(Yte, te_logits)
    print(f"    [{name}] val mAP={best:.4f} test mAP={te_ap:.4f}", flush=True)
    return te_logits, te_ap


def main():
    X, vids, frs, Yv, Yi, Yt = extract_embeddings()
    ego = pd.read_csv(STAGE_A / "ego_metrics.csv")
    ego = ego[ego["ok"] == 1][["video", "frame", "ego_tx"]]
    df = pd.DataFrame({"video": vids, "frame": frs})
    df["row"] = np.arange(len(df))
    merged = df.merge(ego, on=["video", "frame"], how="inner")
    print(f"[2] frames with embeddings+ego: {len(merged)}", flush=True)

    rows = merged["row"].to_numpy()
    v = merged["video"].to_numpy()
    Xa, Xv_idx = X[rows], merged["ego_tx"].to_numpy()
    Yva, Yia, Yta = Yv[rows], Yi[rows], Yt[rows]
    vids_all = sorted(set(v))
    test_vids = set(vids_all[::10][:5])            # deterministic 5 test videos
    va_vids = set(vids_all[1::10][:5])             # 5 val videos
    tr = ~np.isin(v, list(test_vids | va_vids))
    va = np.isin(v, list(va_vids))
    te = np.isin(v, list(test_vids))
    print(f"[3] split: train={tr.sum()} val={va.sum()} test={te.sum()} "
          f"(test videos: {sorted(test_vids)})", flush=True)

    print("[4] probes ...", flush=True)
    results = {}
    verb_logits, verb_ap = train_probe(Xa[tr], Yva[tr], Xa[va], Yva[va], Xa[te], Yva[te], "verb")
    inst_logits, inst_ap = train_probe(Xa[tr], Yia[tr], Xa[va], Yia[va], Xa[te], Yia[te], "instrument")
    trip_logits, trip_ap = train_probe(Xa[tr], Yta[tr], Xa[va], Yta[va], Xa[te], Yta[te], "triplet")

    # shortcut test: ego-motion features only -> verbs
    E = np.stack([Xv_idx, np.abs(Xv_idx), np.log1p(Xv_idx)], 1).astype(np.float32)
    _, ego_verb_ap = train_probe(E[tr], Yva[tr], E[va], Yva[va], E[te], Yva[te],
                                 "ego-only->verb", epochs=200)
    chance = Yva[te].mean(0)

    print("\n[5] === AP by ego-motion quintile (test set) ===")
    q = np.quantile(Xv_idx[te], [0.2, 0.4, 0.6, 0.8])
    bins = np.searchsorted(q, Xv_idx[te], side="right")
    table = []
    for b in range(5):
        m = bins == b
        if m.sum() < 30:
            continue
        vap, _ = ap_per_class(Yva[te][m], verb_logits[m])
        iap, _ = ap_per_class(Yia[te][m], inst_logits[m])
        tap, _ = ap_per_class(Yta[te][m], trip_logits[m])
        lo, hi = Xv_idx[te][m].min(), Xv_idx[te][m].max()
        table.append({"bin": b, "ego_px_lo": round(lo, 1), "ego_px_hi": round(hi, 1),
                      "n": int(m.sum()), "verb_AP": round(vap, 4),
                      "instr_AP": round(iap, 4), "triplet_AP": round(tap, 4)})
        print(f"  bin{b} [{lo:5.1f},{hi:5.1f}]px n={m.sum():5d} "
              f"verb={vap:.4f} instr={iap:.4f} triplet={tap:.4f}")
    print(f"\noverall: verb={verb_ap:.4f} instr={inst_ap:.4f} triplet={trip_ap:.4f}")
    print(f"shortcut (ego-only features -> verb AP): {ego_verb_ap:.4f} "
          f"(chance-level mean positive rate: {chance.mean():.3f})")
    summary = {"test_videos": sorted(test_vids), "overall": {"verb": verb_ap,
               "instrument": inst_ap, "triplet": trip_ap},
               "ego_only_verb_ap": ego_verb_ap, "bins": table}
    (OUT / "stageB_results.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT}/stageB_results.json")


if __name__ == "__main__":
    main()
