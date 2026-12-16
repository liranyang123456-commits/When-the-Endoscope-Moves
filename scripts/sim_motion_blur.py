"""Simulated camera motion on real CholecT50 frames: is motion blur a cause of the instrument-recognition loss,
and how much can temporal fusion recover when the corrupted frames are known?

Real frames keep their labels; only the image is degraded by a linear motion-blur kernel (camera translation
during the exposure; length L in px of the 448-px network input, direction uniform per frame; L = 0 is the
clean frame). The single-frame ResNet-50 of each official fold (rn50_official.py, seed 0 checkpoint, epoch
chosen on validation) is evaluated on validation and test videos of that fold.

  dose:   every frame blurred with L in LEVELS -> instrument video-wise AP of the single frame
  bursts: 25% of the frames, in runs of 3-10 consecutive frames (simulated camera repositioning), blurred with
          L = BURST_L; compared on identical corrupted sequences:
            S0  single frame
            S1  causal EMA, a tuned on the corrupted validation videos
            S2o oracle-weighted EMA: a_t = a * w on corrupted frames (w, a tuned on the corrupted validation videos)
          S2o - S1 is the most that knowing which frames the camera blurred can add to plain temporal smoothing.

Usage: python sim_motion_blur.py <cholect50_root> <official_rn50_dir> <out_json> [folds=1,2,3,4,5]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import classwise, load_maps, video_map  # noqa: E402
from rn50_official import _MEAN, _STD, NC, Net, load_frames, norm, split  # noqa: E402

LEVELS = (0, 3, 6, 12, 24)
BURST_L = (12, 24)
BURST_SHARE, RUN_MIN, RUN_MAX = 0.25, 3, 10
A_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
W_GRID = (1.0, 0.5, 0.25, 0.1, 0.0)
COMPS = ("i", "v", "t")


def kernel(L, theta):
    k = np.zeros((L + 1, L + 1), np.float32) if L > 0 else np.ones((1, 1), np.float32)
    if L > 0:
        c = L / 2
        dx, dy = np.cos(theta) * L / 2, np.sin(theta) * L / 2
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1,
                 cv2.LINE_AA)
        k /= k.sum()
    return k


def blur_gpu(x, L, thetas):
    """x: (B, H, W, 3) uint8 on the GPU -> (B, 3, H, W) float, linear motion blur of length L, per-frame direction.
    Same kernels as kernel(); correlation as cv2.filter2D; reflect-101 border; rounded and clipped like uint8."""
    xb = x.permute(0, 3, 1, 2).float()
    if L == 0:
        return xb
    B, C, Hh, Ww = xb.shape
    k = L + 1
    w = torch.from_numpy(np.stack([kernel(int(L), t) for t in thetas])).to(x.device)
    w = w.repeat_interleave(C, 0)[:, None]                       # (B*C, 1, k, k)
    p0 = k // 2
    xx = torch.nn.functional.pad(xb.reshape(1, B * C, Hh, Ww), (p0, k - 1 - p0, p0, k - 1 - p0), mode="reflect")
    y = torch.nn.functional.conv2d(xx, w, groups=B * C).reshape(B, C, Hh, Ww)
    return y.round_().clamp_(0, 255)


@torch.no_grad()
def predict_levels(model, frames, rows, levels, thetas, bs=96):
    """Each frame is read once; every blur level is applied to the same batch on the GPU."""
    out = {L: {c: [] for c in NC} for L in levels}
    order = np.argsort(rows)
    inv = np.argsort(order)
    rs, th = rows[order], thetas[order]
    for i in range(0, len(rs), bs):
        batch = torch.from_numpy(np.ascontiguousarray(frames[rs[i:i + bs]])).cuda(non_blocking=True)
        for L in levels:
            x = blur_gpu(batch, L, th[i:i + bs])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(((x / 255.0 - _MEAN) / _STD).contiguous(memory_format=torch.channels_last))
            for c in NC:
                out[L][c].append(torch.sigmoid(o[c].float()).cpu().numpy())
        if (i // bs) % 50 == 0:
            print(f"  {i + len(rs[i:i + bs])}/{len(rs)} frames", flush=True)
    return {L: {c: np.concatenate(v)[inv] for c, v in d.items()} for L, d in out.items()}


def bursts(seqs, vids, rng):
    mask = {}
    for v in vids:
        n = len(seqs[v])
        m = np.zeros(n, bool)
        while m.mean() < BURST_SHARE:
            ln = int(rng.integers(RUN_MIN, RUN_MAX + 1))
            s = int(rng.integers(0, max(1, n - ln)))
            m[s:s + ln] = True
        mask[v] = m
    return mask


def ema(P, a_t, order):
    Q = np.empty_like(P)
    q = None
    for j, idx in enumerate(order):
        q = P[idx].astype(np.float64) if j == 0 else (1 - a_t[idx]) * q + a_t[idx] * P[idx]
        Q[idx] = q
    return Q


def smooth(P, a_t, seqs, vids):
    Q = P.copy()
    for v in vids:
        Q[seqs[v]] = ema(P, a_t, seqs[v])[seqs[v]]
    return Q


def main():
    root, od, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    folds = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,2,3,4,5").split(",")]
    mirror = Path("/data/egomotion/data/raw/cholect50_hf")
    lab = load_frames(root, mirror, load_maps(root))
    frames = np.load(mirror / "frames448.npy", mmap_mode="r")
    video, frame, rows = lab["video"], lab["frame"], lab["row"]
    seqs = {}
    for v in np.unique(video):
        j = np.where(video == v)[0]
        seqs[v] = j[np.argsort(frame[j])]
    res = json.loads(out.read_text()) if out.exists() else {}
    for k in folds:
        if str(k) in res:
            continue
        trv, vav, tev = split(k)
        model = Net("resnet50", None).cuda().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(od / f"ckpt_resnet50_fold{k}_seed0.pt", map_location="cuda"))
        model.eval()
        rng = np.random.default_rng(1000 + k)
        sel = np.where(np.isin(video, vav + tev))[0]
        theta = rng.uniform(0, np.pi, len(video))
        r = {"dose": {}, "bursts": {}}
        preds = {}
        allp = predict_levels(model, frames, rows[sel], LEVELS, theta[sel])
        for L in LEVELS:
            p = allp[L]
            P = {c: np.zeros((len(video), NC[c]), np.float32) for c in COMPS}
            for c in COMPS:
                P[c][sel] = p[c]
            preds[L] = P
            te = np.isin(video, tev)
            r["dose"][L] = {c: video_map(video[te], lab[c][te], P[c][te]) for c in COMPS}
            print(f"fold{k} L={L}: test i {r['dose'][L]['i']:.4f} v {r['dose'][L]['v']:.4f}", flush=True)
        for BL in BURST_L:
            mask = bursts(seqs, vav + tev, np.random.default_rng(2000 + k))
            corr = np.zeros(len(video), bool)
            for v, m in mask.items():
                corr[seqs[v][m]] = True
            P = {c: np.where(corr[:, None], preds[BL][c], preds[0][c]) for c in COMPS}
            va, te = np.isin(video, vav), np.isin(video, tev)
            best1 = max((video_map(video[va], lab["i"][va], smooth(P["i"], np.full(len(video), a), seqs, vav)[va]), a)
                        for a in A_GRID)
            best2 = max((video_map(video[va], lab["i"][va],
                                   smooth(P["i"], np.where(corr, a * w, a), seqs, vav)[va]), a, w)
                        for a in A_GRID for w in W_GRID)
            row = {"corrupted_share_test": float(corr[te].mean()), "S1_a": best1[1], "S2o_a": best2[1], "S2o_w": best2[2]}
            for name, a_t in (("S0", None), ("S1", np.full(len(video), best1[1])),
                              ("S2o", np.where(corr, best2[1] * best2[2], best2[1]))):
                row[name] = {}
                for c in COMPS:
                    Q = P[c] if a_t is None else smooth(P[c], a_t, seqs, tev)
                    row[name][c] = video_map(video[te], lab[c][te], Q[te])
                    row[name][c + "_corrupted_frames"] = float(np.nanmean(classwise(lab[c][te & corr], Q[te & corr])))
                    row[name][c + "_clean_frames"] = float(np.nanmean(classwise(lab[c][te & ~corr], Q[te & ~corr])))
            clean = {c: video_map(video[te], lab[c][te], smooth(preds[0][c], np.full(len(video), best1[1]), seqs, tev)[te])
                     for c in COMPS}
            row["S1_on_clean_video"] = clean
            r["bursts"][BL] = row
            print(f"fold{k} bursts L={BL}: S0 {row['S0']['i']:.4f} S1 {row['S1']['i']:.4f} (a={best1[1]}) "
                  f"S2o {row['S2o']['i']:.4f} (a={best2[1]}, w={best2[2]}) | corrupted frames S0 "
                  f"{row['S0']['i_corrupted_frames']:.4f} S1 {row['S1']['i_corrupted_frames']:.4f} "
                  f"S2o {row['S2o']['i_corrupted_frames']:.4f} | S1 on clean video {clean['i']:.4f}", flush=True)
        res[str(k)] = r
        out.write_text(json.dumps(res, indent=1))
        del model
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
