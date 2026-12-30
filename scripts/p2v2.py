"""P2 v2: camera-policy shortcut (M2) with exact, predicted and geometric compensation.

On the calibrated simulator a verb head reads pooled optical flow inside the
instrument region. The camera policy (axis A6) makes the camera step grow with
instrument activity ('follows'), ignore it ('independent') or shrink with it
('anti'). Four feature variants are compared on the SAME rendered pairs:
  raw          pooled flow as observed
  comp_oracle  flow minus the TRUE camera warp (upper bound of compensation)
  comp_pred    flow minus the warp predicted by the P1-v2 stillness/ego network
  comp_ransac  flow minus the blind LK+RANSAC warp (identity when the fit fails)
Train under one policy, test under all three. A shortcut appears as a drop
under policy shift that vanishes once the camera warp is removed exactly.

v1 (train_p2.py) used the uncalibrated simulator (consecutive frames moved ~5x
less than claimed), kept a 1.4x instrument parallax that no homography
compensation can remove, and compensated with a network that had not converged.

Flow (env P2_FLOW): "farneback" (default, the v2 runs) or "raft" (torchvision RAFT-large, 12 updates, gray input,
the model of stageA_raft.py). Farneback at this size saturates near 20 px: on the RAFT-calibrated simulator v3 it
reports 0.18 of the true camera flow at 20-40 px and 0.07 above 40 px (diag/sim_flow_check.py), so subtracting the
true warp from it ADDS error. Simulator v3 must use P2_FLOW=raft (2026-12-16).

Usage: python p2v2.py <cholect50_root> <calib.json> <p1_ckpt> <out_dir> [seeds=0,1,2]
Output: <out>/p2v2_results.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import egomotion.surg_sim as SS  # noqa: E402
from egomotion import stillnet  # noqa: E402
from egomotion.ego_estimator import apply_h  # noqa: E402
from egomotion.stillnet import StillNet, fit_tracked, level_step_px, off_to_pts, track  # noqa: E402
from egomotion.surg_sim import DEFORMS, LAYOUTS, SceneConfig, render_clip  # noqa: E402

ROOT, CALIB, CKPT, OUT = (Path(a) for a in sys.argv[1:5])
SEEDS = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 1, 2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HIMG, WIMG = stillnet.HIMG, stillnet.WIMG
PATTERNS = stillnet.PATTERNS
POLICIES = ("independent", "follows", "anti")
VARIANTS = ("raw", "comp_oracle", "comp_pred", "comp_ransac")
N_TRAIN, N_TEST = 12000, 3000       # ~13 GiB peak: the 91 GiB container limit is shared with the audits
NW = 12                            # rendering workers (the container has 11 CPU cores)
BASE = {("follows", "train"): 100_000, ("independent", "train"): 200_000}
TEX: dict[str, list] = {}
OUT.mkdir(parents=True, exist_ok=True)
CS = stillnet.CORNERS.astype(np.float64)
_A = _B = None
FLOW = os.environ.get("P2_FLOW", "farneback")
assert FLOW in ("farneback", "raft"), FLOW


def _render_init(state, tex):
    stillnet.set_worker_state(state)
    TEX.update(tex)


def _render(args):
    i, policy, split = args
    rng = np.random.default_rng(BASE.get((policy, split), 300_000 + 10_000 * POLICIES.index(policy)) + i)
    lvl = int(rng.integers(2, 5))
    cfg = SceneConfig(seed=int(rng.integers(0, 2**31)), n_frames=2, ego_level=lvl,
                      static_ratio=float(rng.uniform(0.1, 1.0)),
                      deform=DEFORMS[int(rng.integers(1, len(DEFORMS)))],
                      deform_mag=float(rng.uniform(0.2, 1.5)) * level_step_px(lvl),
                      layout=LAYOUTS[int(rng.integers(0, len(LAYOUTS)))],
                      instruments=[PATTERNS[int(rng.integers(0, len(PATTERNS)))]],
                      img_size=(HIMG, WIMG), cam_policy=policy, policy_beta=0.8)
    tex = TEX["eval" if split == "test" else "train"]        # held-out textures for tests
    clip = render_clip(cfg, tex[int(rng.integers(0, len(tex)))])
    g1 = cv2.cvtColor(clip["frames"][0], cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(clip["frames"][1], cv2.COLOR_BGR2GRAY)
    if FLOW == "farneback":
        flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    else:                                    # RAFT runs on the GPU in the main process (build_pool)
        flow = np.zeros(g1.shape + (2,), np.float32)
    G = clip["ego_H"][1] @ np.linalg.inv(clip["ego_H"][0])          # prev -> cur
    return (clip["frames"][0][:, :, ::-1], clip["frames"][1][:, :, ::-1],   # RGB uint8
            flow[..., 0].astype(np.float16), flow[..., 1].astype(np.float16),
            clip["instrument_masks"][1], G.astype(np.float32),
            PATTERNS.index(cfg.instruments[0]))


def build_pool(policy: str, split: str, n: int) -> dict:
    jobs = [(i, policy, split) for i in range(n)]
    A = np.zeros((n, HIMG, WIMG, 3), np.uint8); B = np.zeros_like(A)
    FX = np.zeros((n, HIMG, WIMG), np.float16); FY = np.zeros_like(FX)
    INST = np.zeros((n, HIMG, WIMG), bool); G = np.zeros((n, 3, 3), np.float32)
    Y = np.zeros(n, np.int64)
    t0 = time.time()
    with Pool(NW, initializer=_render_init, initargs=(stillnet.worker_state(), TEX)) as pool:
        for k, r in enumerate(pool.imap(_render, jobs, chunksize=16)):
            A[k], B[k] = r[0], r[1]; FX[k], FY[k] = r[2], r[3]; INST[k] = r[4]
            G[k], Y[k] = r[5], r[6]
            if (k + 1) % 8000 == 0:
                print(f"  render {policy}/{split}: {k+1}/{n} ({time.time()-t0:.0f}s)", flush=True)
    if FLOW == "raft":
        raft_into(A, B, FX, FY)
        print(f"  raft {policy}/{split}: {n} pairs ({time.time()-t0:.0f}s)", flush=True)
    disp = np.linalg.norm(np.stack([apply_h(g, CS) for g in G]) - CS, axis=2).mean(1)
    return {"A": A, "B": B, "FX": FX, "FY": FY, "INST": INST, "G": G, "Y": Y, "disp": disp}


def raft_into(A, B, FX, FY, bs=32):
    """RAFT flow (frame 0 -> frame 1) of every pair, gray input as in the real-data study."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stageA_raft import raft_batch
    for i in range(0, len(A), bs):
        g1 = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in A[i:i + bs]]
        g2 = [cv2.cvtColor(b, cv2.COLOR_RGB2GRAY) for b in B[i:i + bs]]
        for k, f in enumerate(raft_batch(g1, g2)):
            FX[i + k], FY[i + k] = f[..., 0].astype(np.float16), f[..., 1].astype(np.float16)
    torch.cuda.empty_cache()


def fit_tracked_h(pts0, pts1, gt):
    """Blind RANSAC warp with the real-study gate; returns H or None."""
    if pts0 is None:
        return None
    H, inl = cv2.findHomography(pts0, pts1, cv2.RANSAC, 3.0)
    if H is None or inl is None:
        return None
    ni = int(inl.sum())
    return H if (ni >= 20 and ni / len(pts0) > 0.3) else None


def _ransac_range(a, b):
    out = np.zeros((b - a, 3, 3), np.float32)
    for i in range(a, b):
        g1 = cv2.cvtColor(_A[i], cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(_B[i], cv2.COLOR_RGB2GRAY)
        p0, p1 = track(g1, g2)
        H = fit_tracked_h(p0, p1, None)
        out[i - a] = H if H is not None else np.eye(3, dtype=np.float32)
    return a, out


def _ransac_job(ab):
    return _ransac_range(*ab)


def ransac_warps(A, B) -> np.ndarray:
    global _A, _B
    _A, _B = A, B
    n = len(A)
    edges = list(range(0, n, 256)) + [n]
    out = np.zeros((n, 3, 3), np.float32)
    with (ThreadPool if os.name == "nt" else Pool)(NW) as pool:     # threads where fork is unavailable
        for a, res in pool.imap_unordered(_ransac_job, list(zip(edges[:-1], edges[1:]))):
            out[a:a + len(res)] = res
    return out


def pooled(FX, FY, INST, H=None) -> np.ndarray:
    """16-d flow descriptor inside the instrument mask, optionally compensated."""
    n = len(FX)
    out = np.zeros((n, 16), np.float32)
    yy, xx = np.mgrid[0:HIMG, 0:WIMG].astype(np.float32)
    one = np.ones_like(xx)
    for a in range(0, n, 1024):
        b = min(n, a + 1024)
        fx, fy = FX[a:b].astype(np.float32), FY[a:b].astype(np.float32)
        if H is not None:
            h = H[a:b].astype(np.float32)
            px = h[:, 0, 0, None, None] * xx + h[:, 0, 1, None, None] * yy + h[:, 0, 2, None, None] * one
            py = h[:, 1, 0, None, None] * xx + h[:, 1, 1, None, None] * yy + h[:, 1, 2, None, None] * one
            pz = h[:, 2, 0, None, None] * xx + h[:, 2, 1, None, None] * yy + h[:, 2, 2, None, None] * one
            fx = fx - (px / pz - xx)
            fy = fy - (py / pz - yy)
        m = INST[a:b]
        cnt = np.maximum(m.sum((1, 2)), 1)
        mag = np.hypot(fx, fy)
        mm = np.where(m, mag, np.nan)
        with np.errstate(all="ignore"):
            qs = np.nan_to_num(np.nanpercentile(mm, [25, 50, 75, 95], axis=(1, 2)).T)
            mean_mag = np.nan_to_num(np.nanmean(mm, axis=(1, 2)))
            std_mag = np.nan_to_num(np.nanstd(mm, axis=(1, 2)))
        ang = np.arctan2(fy, fx)
        bins = np.clip(((ang + np.pi) / (2 * np.pi) * 8).astype(np.int32), 0, 7)
        hist = np.stack([((bins == k) & m).sum((1, 2)) for k in range(8)], 1) / cnt[:, None]
        out[a:b] = np.concatenate([(np.where(m, fx, 0).sum((1, 2)) / cnt)[:, None],
                                   (np.where(m, fy, 0).sum((1, 2)) / cnt)[:, None],
                                   mean_mag[:, None], std_mag[:, None], qs, hist], 1)
    return out


def predict_offsets(net, P, n, bs=48):
    """Ego-head offsets of the "full" network for all pairs of a pool (encoder
    only; falls back to the CPU when the shared GPU is full)."""
    def run(model, dev):
        out = []
        with torch.no_grad():
            for i in range(0, n, bs):
                x = np.concatenate([P["A"][i:i + bs], P["B"][i:i + bs]], 3).astype(np.float32) / 255
                s3 = model.encoder(torch.from_numpy(x.transpose(0, 3, 1, 2)).to(dev))[2]
                out.append(model.ego_head(s3.mean((2, 3))).cpu().numpy())
        return np.concatenate(out)

    try:
        return run(net, DEV)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("   GPU full: ego prediction on CPU", flush=True)
        import copy
        return run(copy.deepcopy(net).to("cpu"), "cpu")


class Head(nn.Module):
    def __init__(self, d=16, n=6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, n))

    def forward(self, x):
        return self.net(x)


def train_head(Xtr, Ytr, Xte, seed, epochs=30, bs=256):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    n = lambda x: torch.tensor((x - mu) / sd, dtype=torch.float32, device=DEV)
    X, Y = n(Xtr), torch.tensor(Ytr, device=DEV)
    head = Head().to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    head.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g).to(DEV)
        for i in range(0, len(X) - bs + 1, bs):
            j = perm[i:i + bs]
            loss = F.cross_entropy(head(X[j]), Y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval()
    out = {}
    with torch.no_grad():
        for k, Xt in Xte.items():
            out[k] = float((head(n(Xt)).argmax(1).cpu().numpy() == YTE[k]).mean())
    return out


def build_all(net):
    """Render every pool and extract the four feature variants (16-d each)."""
    feats, meta = {}, {}
    for policy in POLICIES:
        splits = [("train", N_TRAIN)] if policy in ("follows", "independent") else []
        splits += [("test", N_TEST)]
        for split, n in splits:
            key = f"{policy}/{split}"
            print(f"== pool {key} (n={n})", flush=True)
            P = build_pool(policy, split, n)
            offs = predict_offsets(net, P, n)
            torch.cuda.empty_cache()
            Hp = np.stack([cv2.getPerspectiveTransform(CS.astype(np.float32), off_to_pts(o).astype(np.float32))
                           for o in offs])
            Hr = ransac_warps(P["A"], P["B"])
            gt_pts = np.stack([apply_h(g, CS) for g in P["G"]])
            err_H = lambda H: float(np.linalg.norm(np.stack([apply_h(h, CS) for h in H]) - gt_pts, axis=2).mean())
            eye = np.tile(np.eye(3, dtype=np.float64), (n, 1, 1))
            meta[key] = {"true_disp": float(P["disp"].mean()),
                         "ego_err_pred_px": err_H(Hp), "ego_err_ransac_px": err_H(Hr),
                         "ego_err_identity_px": err_H(eye),
                         "ransac_fit_rate": float((np.abs(Hr - np.eye(3)).sum((1, 2)) > 1e-6).mean()),
                         "disp_by_verb": {PATTERNS[k]: float(P["disp"][P["Y"] == k].mean()) for k in range(6)}}
            print("   " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                       for k, v in meta[key].items() if k != "disp_by_verb"}), flush=True)
            feats[(key, "raw")] = pooled(P["FX"], P["FY"], P["INST"])
            feats[(key, "comp_oracle")] = pooled(P["FX"], P["FY"], P["INST"], P["G"])
            feats[(key, "comp_pred")] = pooled(P["FX"], P["FY"], P["INST"], Hp)
            feats[(key, "comp_ransac")] = pooled(P["FX"], P["FY"], P["INST"], Hr)
            if split == "test":
                YTE[key] = P["Y"]
            else:
                YTR[key] = P["Y"]
            del P
    return feats, meta


def main():
    SS.apply_calibration(CALIB)
    cache = OUT / "p2v2_cache.npz"
    feats, meta = {}, {}
    if cache.exists():
        # pool keys are stored with "_" instead of "/" (zip entry names)
        z = np.load(cache, allow_pickle=True)
        for k in z.files:
            if k == "meta":
                meta = json.loads(str(z[k]))
            elif k.startswith("Y|"):
                (YTR if k.endswith("_train") else YTE)[k[2:].replace("_", "/")] = z[k]
            else:
                pool, var = k.split("|")
                feats[(pool.replace("_", "/"), var)] = z[k]
        print(f"loaded cached pools: {len(feats)} feature sets", flush=True)
    else:
        stillnet.load_textures(ROOT, 256, part="train")
        TEX["train"] = list(stillnet.TEXTURES)
        stillnet.load_textures(ROOT, 256, part="eval")
        TEX["eval"] = list(stillnet.TEXTURES)
        net = StillNet(mode="full").to(DEV)
        net.load_state_dict(torch.load(CKPT, map_location=DEV))
        net.eval()
        feats, meta = build_all(net)
        np.savez(cache, meta=np.array(json.dumps(meta)),
                 **{f"{k[0].replace('/', '_')}|{k[1]}": v for k, v in feats.items()},
                 **{f"Y|{k.replace('/', '_')}": v for k, v in list(YTR.items()) + list(YTE.items())})
    results = {"calib": {"median_step_px": SS.MEDIAN_STEP_PX, "level_scale": SS.LEVEL_SCALE},
               "flow": FLOW, "pools": meta, "acc": {}}
    for tr_policy in ("follows", "independent"):
        ktr = f"{tr_policy}/train"
        for v in VARIANTS:
            accs = []
            for s in SEEDS:
                accs.append(train_head(feats[(ktr, v)], YTR[ktr],
                                       {kte: feats[(kte, v)] for kte in YTE}, s))
            results["acc"][f"{tr_policy}|{v}"] = {
                kte: {"mean": float(np.mean([a[kte] for a in accs])),
                      "sd": float(np.std([a[kte] for a in accs]))} for kte in YTE}
            r = results["acc"][f"{tr_policy}|{v}"]
            print(f"train={tr_policy:>11} {v:>12}: " + "  ".join(
                f"{kte.split('/')[0]}={r[kte]['mean']:.3f}+-{r[kte]['sd']:.3f}" for kte in YTE), flush=True)
    (OUT / "p2v2_results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT}/p2v2_results.json", flush=True)


YTR: dict = {}
YTE: dict = {}

if __name__ == "__main__":
    main()
