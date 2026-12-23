"""Probes on frozen features (Stage B/B-2 v2 + routes R2/R4), all consecutive pairs.

Replaces stageB_probe.py / stageB2_flow_probe.py / p3_transfer.py /
p3v2_triplet.py / p3v2c_compflow.py, which gated items on the v1 sparse ego
fit (38% of pairs) and used the un-converged v1 network for compensation.

Feature sets (per consecutive labelled pair):
  clip          frozen CLIP embedding of the current frame (2112-d)
  flow84        pooled Farneback flow, 6x6 grid + magnitude histogram
  raw16 / comp_pred16 / comp_dense16   global pooled flow (16-d), as observed,
                minus the warp predicted by the P1-v2 network, minus the
                dense-fit (geometric) warp
  unet128 / rand128   GAP encoder features of the simulator-trained vs a
                random-initialised StillNet
Protocol: 5 video folds, validation fold for early stopping, mean +- sd.
Bins: quintiles of the per-pair median apparent motion (Stage-A v2 ``flow_med``)
and of the global-coherence share (``d_share2``).

Usage:
  python probes_v2.py feats <cholect50_root> <mirror_dir> <p1_ckpt> <out_dir> [workers]
  python probes_v2.py probe <cholect50_root> <mirror_dir> <stageA_v2_dir> <out_dir>
Outputs: <out>/feats.npz, <out>/probes_v2_results.json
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_e2e import TASKS, load_items  # noqa: E402
from egomotion import stillnet  # noqa: E402
from egomotion.ego_estimator import dense_fit  # noqa: E402
from egomotion.stillnet import StillNet, off_to_pts  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = 240, 320
_FR = None


def pooled(fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    mag = np.hypot(fx, fy)
    ang = np.arctan2(fy, fx)
    hist = np.histogram(ang, bins=8, range=(-np.pi, np.pi))[0] / fx.size
    q = np.percentile(mag, [25, 50, 75, 95])
    return np.concatenate([[fx.mean(), fy.mean(), mag.mean(), mag.std()], q, hist]).astype(np.float32)


def _feat_chunk(args):
    a, b = args
    out = {"raw16": np.zeros((b - a, 16), np.float32), "comp_pred16": np.zeros((b - a, 16), np.float32),
           "comp_dense16": np.zeros((b - a, 16), np.float32), "dense_inl": np.zeros(b - a, np.float32),
           "dense_disp": np.zeros(b - a, np.float32)}
    yy, xx = np.mgrid[0:HIMG, 0:WIMG].astype(np.float64)
    one = np.ones_like(xx)
    for i in range(a, b):
        pa, pb = _PAIRS[i]
        ga = cv2.cvtColor(_FR[pa], cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor(_FR[pb], cv2.COLOR_RGB2GRAY)
        fv = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        fx, fy = fv[..., 0], fv[..., 1]
        out["raw16"][i - a] = pooled(fx.ravel(), fy.ravel())
        d = dense_fit(ga, gb, work_h=240, step=8)
        out["dense_inl"][i - a] = d["inlier_ratio"]
        out["dense_disp"][i - a] = d["disp"] if np.isfinite(d["disp"]) else 0.0
        for key, H in (("comp_pred16", _HP[i]), ("comp_dense16", d["H"])):
            if H is None:
                out[key][i - a] = out["raw16"][i - a]
                continue
            px = H[0, 0] * xx + H[0, 1] * yy + H[0, 2] * one
            py = H[1, 0] * xx + H[1, 1] * yy + H[1, 2] * one
            pz = H[2, 0] * xx + H[2, 1] * yy + H[2, 2] * one
            out[key][i - a] = pooled((fx - (px / pz - xx)).ravel(), (fy - (py / pz - yy)).ravel())
    return a, out


def stage_feats(root: Path, mirror: Path, ckpt: Path, out: Path, workers: int):
    global _FR, _PAIRS, _HP
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(root, mirror)
    _FR = np.load(mirror / "frames240.npy", mmap_mode="r")
    _PAIRS = np.stack([items["prev"], items["cur"]], 1)
    n = len(items["video"])
    # predicted warps + encoder features (sim-trained and random nets)
    cs = stillnet.CORNERS.astype(np.float32)

    def run_nets(dev, bs):
        """Predicted warps + encoder features of the simulator-trained and of a
        random-initialised network (encoder only; no full-resolution decoder)."""
        net = StillNet(mode="full").to(dev)
        net.load_state_dict(torch.load(ckpt, map_location=dev))
        net.eval()
        torch.manual_seed(123)
        rnd = StillNet(mode="full").to(dev).eval()
        HP = np.zeros((n, 3, 3), np.float32)
        U = np.zeros((n, 128), np.float32)
        R = np.zeros((n, 128), np.float32)
        with torch.no_grad():
            for i in range(0, n, bs):
                j = slice(i, min(n, i + bs))
                x = np.concatenate([_FR[items["prev"][j]], _FR[items["cur"][j]]], 3).astype(np.float32) / 255
                x = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(dev)
                s3 = net.encoder(x)[2]
                p = net.ego_head(s3.mean((2, 3))).cpu().numpy()
                for k, o in enumerate(p):
                    HP[i + k] = cv2.getPerspectiveTransform(cs, off_to_pts(o).astype(np.float32))
                U[j] = s3.mean((2, 3)).cpu().numpy()
                R[j] = rnd.encoder(x)[2].mean((2, 3)).cpu().numpy()
        del net, rnd
        return HP, U, R

    try:
        HP, U, R = run_nets(DEV, 64)
    except torch.OutOfMemoryError:          # GPU shared with the training jobs
        torch.cuda.empty_cache()
        print("GPU full: extracting network features on CPU", flush=True)
        HP, U, R = run_nets("cpu", 64)
    torch.cuda.empty_cache()
    _HP = HP
    parts = {k: np.zeros((n, 16) if "16" in k else (n,), np.float32)
             for k in ("raw16", "comp_pred16", "comp_dense16", "dense_inl", "dense_disp")}
    t0 = time.time()
    edges = list(range(0, n, 512)) + [n]
    with Pool(workers) as pool:
        for a, res in pool.imap_unordered(_feat_chunk, list(zip(edges[:-1], edges[1:]))):
            for k in parts:
                parts[k][a:a + len(res[k])] = res[k]
            if (a // 512) % 20 == 0:
                print(f"  feats {a}/{n} ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(out / "feats.npz", unet128=U, rand128=R, **parts,
                        video=items["video"], frame=items["frame"])
    print(f"features written ({time.time()-t0:.0f}s)", flush=True)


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
    lin = torch.nn.Linear(Xtr.shape[1], n_cls).to(DEV)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t = torch.tensor((Xtr - mu) / sd, device=DEV)
    Ytr_t = torch.tensor(Ytr, device=DEV)
    Xva_t = torch.tensor((Xva - mu) / sd, device=DEV)
    best, best_state, patience = -1.0, None, 0
    for _ in range(epochs):
        lin.train()
        idx = torch.randperm(len(Xtr_t), device=DEV)
        for i in range(0, len(Xtr_t), 4096):
            j = idx[i:i + 4096]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xtr_t[j]), Ytr_t[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        lin.eval()
        with torch.no_grad():
            va_ap, _ = ap_per_class(Yva, lin(Xva_t).cpu().numpy())
        if not np.isnan(va_ap) and va_ap > best:
            best, best_state, patience = va_ap, {k: v.clone() for k, v in lin.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 10:
                break
    lin.load_state_dict(best_state)
    lin.eval()

    def score(x):
        with torch.no_grad():
            return lin(torch.tensor((x - mu) / sd, device=DEV)).cpu().numpy()
    return score


def stage_probe(root: Path, mirror: Path, stageA: Path, out: Path):
    t0 = time.time()
    f = np.load(out / "feats.npz")
    zc = np.load(mirror / "clip_embed.npz", allow_pickle=True)
    zf = np.load(mirror / "flow_features.npz", allow_pickle=True)
    n = len(f["video"])
    v, fr = f["video"], f["frame"]
    row_of = {(a, int(b)): i for i, (a, b) in enumerate(zip(zc["video"], zc["frame"]))}
    rows = np.array([row_of.get((a, int(b)), -1) for a, b in zip(v, fr)])
    frow_of = {(a, int(b)): i for i, (a, b) in enumerate(zip(zf["video"], zf["frame"]))}
    frows = np.array([frow_of.get((a, int(b)), -1) for a, b in zip(v, fr)])
    keep = (rows >= 0) & (frows >= 0)
    print(f"pairs {n}, with clip+flow {keep.sum()}", flush=True)
    CLIP = zc["X"].astype(np.float32)[rows[keep]]
    FLOW = zf["X"].astype(np.float32)[frows[keep]]
    import os
    raft_mode = os.environ.get("PROBE_FLOW", "farneback") == "raft"
    if raft_mode:
        # RAFT motion descriptors from stageA_raft.py (same pairs; Farneback rows kept only to fix the pair set)
        zr = np.load(stageA / "raft_feats.npz")
        rrow = {(a, int(b)): i for i, (a, b) in enumerate(zip(zr["video"], zr["frame"]))}
        ri = np.array([rrow.get((a, int(b)), -1) for a, b in zip(v[keep], fr[keep])])
        okr = ri >= 0
        print(f"RAFT descriptors for {okr.mean():.4f} of the probe pairs", flush=True)

        def take(k, d):
            a = np.zeros((int(keep.sum()), d), np.float32)
            a[okr] = np.nan_to_num(zr[k][ri[okr]].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            return a
        FLOW, FLOWC, RAW16, COMP16 = take("grid84", 84), take("gridc84", 84), take("raw16", 16), take("comp16", 16)
    # estimator-free compensation (R4-lite): per-cell mean flow minus the median
    # flow vector over the 6x6 grid, i.e. motion relative to the dominant translation
    grid = FLOW[:, :72].reshape(len(FLOW), 36, 2)
    FLOWREL = np.concatenate([(grid - np.median(grid, axis=1, keepdims=True)).reshape(len(FLOW), 72),
                              FLOW[:, 72:]], 1)
    F = {k: f[k][keep] for k in ("unet128", "rand128", "raw16", "comp_pred16", "comp_dense16",
                                 "dense_inl", "dense_disp")}
    if raft_mode:
        F["raw16"], F["comp_dense16"], F["comp_pred16"] = RAW16, COMP16, RAW16   # no learned warp for RAFT
    vids = v[keep]
    Y = {"verb": zc["Yv"][rows[keep]], "inst": zc["Yi"][rows[keep]], "trip": zc["Yt"][rows[keep]]}
    import os
    ego = pd.read_csv(stageA / os.environ.get("EGO_CSV", "ego_metrics_v2.csv")).set_index(["video", "frame"])
    idx = pd.MultiIndex.from_arrays([vids, fr[keep]])
    e = ego.reindex(idx)
    flow_med = e["flow_med"].to_numpy()
    share = e["d_share2"].to_numpy()
    print(f"ego joined: {np.isfinite(flow_med).mean():.3f}", flush=True)
    FEATS = {"clip": CLIP, "flow84": FLOW, "clip+flow84": np.hstack([CLIP, FLOW]),
             "clip+raw16": np.hstack([CLIP, F["raw16"]]),
             "clip+comp_pred16": np.hstack([CLIP, F["comp_pred16"]]),
             "clip+comp_dense16": np.hstack([CLIP, F["comp_dense16"]]),
             "clip+unet128": np.hstack([CLIP, F["unet128"]]),
             "clip+rand128": np.hstack([CLIP, F["rand128"]]),
             "unet128": F["unet128"], "rand128": F["rand128"],
             "flow84rel": FLOWREL, "clip+flow84rel": np.hstack([CLIP, FLOWREL])}
    if raft_mode:
        del FEATS["clip+comp_pred16"]
        gate = np.nan_to_num(flow_med, nan=0.0) >= float(os.environ.get("GATE_PX", 50.0))   # see temporal_fusion.GATE_PX
        FEATS.update({"flow84comp": FLOWC, "clip+flow84comp": np.hstack([CLIP, FLOWC]),
                      "clip+gated16": np.hstack([CLIP, np.where(gate[:, None], COMP16, RAW16)])})
        print(f"gated16: warp subtracted on {gate.mean():.3f} of probe pairs", flush=True)
    uniq = sorted(set(vids))
    has = np.isfinite(flow_med)
    edges = np.quantile(flow_med[has], [0.2, 0.4, 0.6, 0.8])
    bins = np.where(has, np.searchsorted(edges, flow_med, side="right"), -1)
    sedges = np.quantile(share[np.isfinite(share)], [0.2, 0.4, 0.6, 0.8])
    sbins = np.where(np.isfinite(share), np.searchsorted(sedges, share, side="right"), -1)
    res = {"n": int(keep.sum()), "flow_med_quintile_edges": edges.tolist(),
           "share_quintile_edges": sedges.tolist(),
           "flow_med_range_by_bin": [[float(np.nanmin(flow_med[bins == b])), float(np.nanmax(flow_med[bins == b]))]
                                     for b in range(5)],
           "share_range_by_bin": [[float(np.nanmin(share[sbins == b])), float(np.nanmax(share[sbins == b]))]
                                  for b in range(5)],
           "n_by_bin": [int((bins == b).sum()) for b in range(5)],
           "n_by_sbin": [int((sbins == b).sum()) for b in range(5)], "table": {}}
    for name, X in FEATS.items():
        res["table"][name] = {}
        for task in TASKS:
            overall, cur, scur = [], [[] for _ in range(5)], [[] for _ in range(5)]
            for k in range(5):
                te_v = set(uniq[k::5]); va_v = set(uniq[(k + 1) % 5::5]) - te_v
                te = np.isin(vids, list(te_v)); va = np.isin(vids, list(va_v)); tr = ~(te | va)
                score = train_probe(X[tr], Y[task][tr], X[va], Y[task][va])
                lg = score(X[te])
                overall.append(ap_per_class(Y[task][te], lg)[0])
                tb, sb = bins[te], sbins[te]
                for b in range(5):
                    m = tb == b
                    if m.sum() >= 30:
                        cur[b].append(ap_per_class(Y[task][te][m], lg[m])[0])
                    m = sb == b
                    if m.sum() >= 30:
                        scur[b].append(ap_per_class(Y[task][te][m], lg[m])[0])
            res["table"][name][task] = {
                "mean": float(np.mean(overall)), "sd": float(np.std(overall)), "folds": [float(x) for x in overall],
                "by_flow_bin": [float(np.mean(c)) if c else None for c in cur],
                "by_share_bin": [float(np.mean(c)) if c else None for c in scur]}
            print(f"[{name:>15}/{task:>5}] {np.mean(overall):.4f}+-{np.std(overall):.4f} "
                  f"flow-bins {[None if not c else round(float(np.mean(c)), 3) for c in cur]} ({time.time()-t0:.0f}s)",
                  flush=True)
    import os
    name = os.environ.get("RESULTS_JSON", "probes_v2_results.json")
    (out / name).write_text(json.dumps(res, indent=1))
    print(f"wrote {out}/{name} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "feats":
        stage_feats(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]),
                    int(sys.argv[6]) if len(sys.argv) > 6 else 10)
    else:
        stage_probe(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
