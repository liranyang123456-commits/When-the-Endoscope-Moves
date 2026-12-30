"""RAFT arm of the clinical step-rate sweep (reviewer R1-M2, round 2).

Same windows, step rates, chaining, and accuracy proxy as scripts/cholec80_align.py, with each
sparse LK+RANSAC step replaced by the dense RAFT route of the StereoMIS benchmark
(scripts/stereomis_raft_flow.py): RAFT-large (torchvision weights, 12 updates, fp16) at the 240-px
work height, flow sampled on an 8-px lattice inside both apertures, one RANSAC fit at 1 work px
(seeded by the source frame index). A rejected fit is the identity, as for MAF-Track.

Windows: the k list of results/cholec80_align/VID<nn>.npz (every 8th labelled frame; Cholec80 frame
f = 25(k-1), window f-25..f). Frames are read sequentially, so frame indices are exact; as a check,
the no-warp residual res_id of every window must equal that of the LK run.

Output VID<nn>.npz has the keys of cholec80_align.py (res_id, res_n, ov_n, ok_n, cam_n), so
scripts/cholec80_align_summary.py summarizes it unchanged.

Usage: python -I scripts/cholec80_align_raft.py <video_dir> <lk_align_dir> <out_dir> [batch=24] [only=VID01,...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cholec80_align import RATES, residual  # noqa: E402
from egomotion.ego_estimator import aperture_mask, resize_to_height  # noqa: E402

WORK_H, STEP, THRESH = 240, 8, 1.0


def window_pairs():
    """(p, q) frame offsets inside a 26-frame window for every rate, and the union of all pairs."""
    per = {}
    for n in RATES:
        pos = np.unique(np.round(np.linspace(0, 25, n + 1)).astype(int))
        per[n] = list(zip(pos[:-1].tolist(), pos[1:].tolist()))
    return per, sorted({pq for v in per.values() for pq in v})


def fit_flow(flat, valid, seed, s):
    """Homography (480-px coords) from lattice flow (work px); None if rejected."""
    yy, xx = np.mgrid[STEP // 2:valid.shape[0]:STEP, STEP // 2:valid.shape[1]:STEP]
    ok = valid[yy.ravel(), xx.ravel()]
    if ok.sum() < 20:
        return None
    p0 = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(np.float64)
    p1 = p0 + flat.reshape(-1, 2)[ok].astype(np.float64)
    o = np.random.default_rng(seed).permutation(len(p0))
    H, _ = cv2.findHomography(p0[o], p1[o], cv2.RANSAC, THRESH, maxIters=3000, confidence=0.995)
    if H is None or not np.isfinite(H).all():
        return None
    S = np.diag([1.0 / s, 1.0 / s, 1.0])
    return S @ H @ np.linalg.inv(S)


class Raft:
    def __init__(self, bs):
        self.m = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()
        self.bs = bs

    @torch.no_grad()
    def __call__(self, A, B):
        """A, B: lists of work-res uint8 gray frames -> lattice flows (N, gh, gw, 2)."""
        h, w = A[0].shape
        H8, W8 = (h + 7) // 8 * 8, (w + 7) // 8 * 8
        yy, xx = np.mgrid[STEP // 2:h:STEP, STEP // 2:w:STEP]

        def t(xs):
            x = np.stack([np.pad(a, ((0, H8 - h), (0, W8 - w)), mode="edge") for a in xs])
            x = torch.from_numpy(x).cuda().float().div_(255.0).mul_(2).sub_(1)
            return x[:, None].expand(-1, 3, -1, -1).contiguous()
        out = []
        for i in range(0, len(A), self.bs):
            with torch.autocast("cuda", dtype=torch.float16):
                fl = self.m(t(A[i:i + self.bs]), t(B[i:i + self.bs]), num_flow_updates=12)[-1]
            fl = fl.float().permute(0, 2, 3, 1).cpu().numpy()[:, :h, :w]
            out.append(fl[:, yy, xx])
        return np.concatenate(out)


def process_windows(raft, wins, per, union):
    """wins: list of (k, frames[26] 480-px gray). Returns {k: dict of results}."""
    s = WORK_H / wins[0][1][0].shape[0]
    A, B, meta = [], [], []
    work = []
    for k, fr in wins:
        wk = [cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for f in fr]
        va = [cv2.resize(aperture_mask(f), (wk[0].shape[1], wk[0].shape[0]), interpolation=cv2.INTER_NEAREST) > 0
              for f in fr]
        work.append((wk, va))
        for p, q in union:
            A.append(wk[p]); B.append(wk[q]); meta.append((len(work) - 1, p, q))
    flows = raft(A, B)
    Hs = {}
    for (wi, p, q), fl in zip(meta, flows):
        wk, va = work[wi]
        k = wins[wi][0]
        Hs[wi, p, q] = fit_flow(fl, va[p] & va[q], 25 * (k - 1) - 25 + p, s)
    res = {}
    I = np.eye(3)
    for wi, (k, fr) in enumerate(wins):
        o = {}
        o["res_id"], _ = residual(fr[0], fr[-1], I)
        for n in RATES:
            Hc, oks = np.eye(3), []
            for p, q in per[n]:
                H = Hs[wi, p, q]
                Hc = (H if H is not None else I) @ Hc
                Hc /= Hc[2, 2]
                oks.append(H is not None)
            o[f"res_{n}"], o[f"ov_{n}"] = residual(fr[0], fr[-1], Hc)
            o[f"ok_{n}"] = float(np.mean(oks))
            c = np.array([fr[0].shape[1] / 2, fr[0].shape[0] / 2, 1.0])
            qc = Hc @ c
            o[f"cam_{n}"] = float(np.hypot(qc[0] / qc[2] - c[0], qc[1] / qc[2] - c[1]))
        res[k] = o
    return res


def run_video(raft, path, ks, chunk=8):
    per, union = window_pairs()
    need = {}
    for k in ks:
        f = 25 * (int(k) - 1)
        for j in range(f - 25, f + 1):
            need.setdefault(j, []).append(int(k))
    last = max(need)
    cap = cv2.VideoCapture(str(path))
    store, ready, res, i = {}, [], {}, 0
    pending = {int(k): 26 for k in ks}
    while i <= last:
        if i in need:
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(resize_to_height(fr, 480), cv2.COLOR_BGR2GRAY)
            store[i] = g
            for k in need[i]:
                pending[k] -= 1
                if pending[k] == 0:
                    f = 25 * (k - 1)
                    ready.append((k, [store[j] for j in range(f - 25, f + 1)]))
            if len(ready) >= chunk:
                res.update(process_windows(raft, ready, per, union))
                ready = []
                lo = min((25 * (k - 1) - 25 for k, n in pending.items() if n > 0), default=i + 1)
                for j in [j for j in store if j < lo]:
                    del store[j]
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()
    if ready:
        res.update(process_windows(raft, ready, per, union))
    return res


def main():
    vdir, lkdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    bs = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    only = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else None
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    raft = Raft(bs)
    for lk in sorted(lkdir.glob("VID*.npz")):
        name = lk.stem
        if only and name not in only:
            continue
        dst = out / f"{name}.npz"
        if dst.exists():
            print(f"{name}: exists, skipped", flush=True)
            continue
        src = vdir / f"video{name[3:]}.mp4"
        if not src.exists():
            print(f"{name}: no source video in {vdir}, skipped", flush=True)
            continue
        L = np.load(lk)
        ks = L["k"].tolist()
        t0 = time.time()
        res = run_video(raft, src, ks)
        keys = sorted(res)
        assert keys == sorted(int(k) for k in ks), f"{name}: {len(keys)} of {len(ks)} windows"
        cols = sorted(res[keys[0]])
        rid = np.array([res[k]["res_id"] for k in keys])
        lk_rid = L["res_id"][np.searchsorted(L["k"], keys)]
        same = bool(np.allclose(rid, lk_rid, equal_nan=True, atol=1e-6))
        np.savez_compressed(dst, k=np.array(keys), seek_exact=same,
                            **{c: np.array([res[k][c] for k in keys]) for c in cols})
        r = {n: np.nanmedian([res[k][f"res_{n}"] / res[k]["res_id"] for k in keys if res[k]["res_id"] > 0]) for n in RATES}
        print(f"{name}: {len(keys)} windows res_id==LK {same} median ratio "
              + " ".join(f"{n}:{v:.3f}" for n, v in r.items()) + f" [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
