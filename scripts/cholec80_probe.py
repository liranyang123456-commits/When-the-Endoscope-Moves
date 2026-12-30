"""Does video-rate (25 Hz) camera compensation help clinical recognition? Probe on Cholec80 windows.

For each official CholecT50 fold, a per-class L2 logistic probe is trained on the fold's
validation videos and scored on its test videos (only videos with a Cholec80 source and a
cholec80_rate.py output; same frames in every arm). Inputs: the fold's ConvNeXt-T scores
(verb 10 + instrument 6 logits), optionally plus one motion descriptor reduced to 16 dims by PCA
fitted on the training frames:
  A0 scores only | A1 +1-fps raw flow | A2 +1-fps flow minus 1-s homography
  A1r/A2r the same with 1-fps RAFT flow (E7 descriptors) | A3 +25-Hz raw flow | A4 +25-Hz flow minus chained per-step homographies (MAF-Track)
Reported: video-wise verb and instrument AP (ivtmetrics definition) per arm and fold.
Usage: python -I scripts/cholec80_probe.py <rate_dir> <cholect50_root> <logits_dir> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import read_multihot, video_map  # noqa: E402
from rn50_official import split  # noqa: E402

ARMS = {"A0_scores": None, "A1_raw1fps_fb": "raw1", "A2_comp1fps_fb": "comp1",
        "A1r_raw1fps_raft": "grid84", "A2r_comp1fps_raft": "gridc84",
        "A3_raw25hz": "raw25", "A4_comp25hz_maftrack": "comp25"}
RAFT = None  # (video, frame) -> row of raft_feats.npz (1-fps RAFT grid descriptors, E7)
LAM, NPC = 1.0, 16


def logreg(X, y, lam=LAM):
    """L2 logistic regression (bias unpenalized) by L-BFGS; returns weights incl. bias."""
    Xb = np.hstack([X, np.ones((len(X), 1))])

    def f(w):
        z = Xb @ w
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam / len(X) * w[:-1] @ w[:-1]
        g = Xb.T @ (p - y) / len(X)
        g[:-1] += lam / len(X) * w[:-1]
        return loss, g
    return minimize(f, np.zeros(Xb.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


def load(rate_dir, root, logits, vids):
    """Rows of frames present in rate output for the given videos."""
    rows = {k: [] for k in ("video", "S", "Yv", "Yi")}
    M = {c: [] for c in ("raw1", "comp1", "raw25", "comp25", "grid84", "gridc84")}
    for v in vids:
        f = rate_dir / f"{v}.npz"
        if not f.exists():
            continue
        R = np.load(f)
        yv = read_multihot(root / "verb" / f"{v}.txt", 10)
        yi = read_multihot(root / "instrument" / f"{v}.txt", 6)
        sel = logits["video"] == v
        fr = {int(k): j for k, j in zip(logits["frame"][sel], np.where(sel)[0])}
        for n, k in enumerate(R["k"]):
            k = int(k)
            if k not in fr or k not in yv or (v, k) not in RAFT["idx"]:
                continue
            j = fr[k]
            rows["video"].append(v)
            rows["S"].append(np.concatenate([logits["v"][j], logits["i"][j]]).astype(np.float64))
            rows["Yv"].append(yv[k]); rows["Yi"].append(yi[k])
            for c in ("raw1", "comp1", "raw25", "comp25"):
                M[c].append(R[c][n].astype(np.float64))
            r = RAFT["idx"][(v, k)]
            for c in ("grid84", "gridc84"):
                M[c].append(RAFT[c][r].astype(np.float64))
    return ({k: np.array(v) for k, v in rows.items()}, {c: np.array(v) for c, v in M.items()})


def main():
    global RAFT
    rate_dir, root, ldir, out = (Path(x) for x in sys.argv[1:5])
    Z = np.load(rate_dir / "raft1fps" / "raft_feats.npz")
    RAFT = {"idx": {(str(v), int(f)): i for i, (v, f) in enumerate(zip(Z["video"], Z["frame"]))},
            "grid84": Z["grid84"], "gridc84": Z["gridc84"]}
    res = {"folds": {}, "arms": list(ARMS)}
    saved = {}  # per-frame test scores, for the video-bootstrap CIs of cholec80_probe_ci.py
    for fold in range(1, 6):
        _, va, te = split(fold)
        L = np.load(ldir / f"logits_convnext_tiny_fold{fold}_seed0.npz")
        logits = {k: L[k] for k in L.files}
        tr, Mtr = load(rate_dir, root, logits, va)
        ts, Mts = load(rate_dir, root, logits, te)
        if len(tr["video"]) == 0 or len(ts["video"]) == 0:
            continue
        fr = {"train_videos": sorted(set(tr["video"])), "test_videos": sorted(set(ts["video"])),
              "n_train": int(len(tr["video"])), "n_test": int(len(ts["video"]))}
        saved.update({f"f{fold}_video": ts["video"], f"f{fold}_Yv": ts["Yv"], f"f{fold}_Yi": ts["Yi"]})
        for arm, key in ARMS.items():
            Xtr, Xts = tr["S"], ts["S"]
            if key is not None:
                mu, sd = Mtr[key].mean(0), Mtr[key].std(0) + 1e-6
                Ztr, Zts = (Mtr[key] - mu) / sd, (Mts[key] - mu) / sd
                _, _, Vt = np.linalg.svd(Ztr, full_matrices=False)
                P = Vt[:NPC].T
                Xtr, Xts = np.hstack([Xtr, Ztr @ P]), np.hstack([Xts, Zts @ P])
            m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
            Xtr, Xts = (Xtr - m) / s, (Xts - m) / s
            out_arm = {}
            for task, Y, Yt in (("verb", tr["Yv"], ts["Yv"]), ("instrument", tr["Yi"], ts["Yi"])):
                S = np.zeros(Yt.shape)
                for c in range(Y.shape[1]):
                    if Y[:, c].min() == Y[:, c].max():
                        S[:, c] = Xts[:, 10 + c] if task == "instrument" else Xts[:, c]
                        continue
                    w = logreg(Xtr, Y[:, c])
                    S[:, c] = np.hstack([Xts, np.ones((len(Xts), 1))]) @ w
                out_arm[task] = video_map(ts["video"], Yt, S)
                saved[f"f{fold}_{arm}_{task}"] = S.astype(np.float32)
            fr[arm] = out_arm
            print(f"fold{fold} {arm:22s} verb {out_arm['verb'] * 100:6.2f}  instr {out_arm['instrument'] * 100:6.2f}"
                  f"  (train {fr['n_train']}, test {fr['n_test']})", flush=True)
        res["folds"][fold] = fr
    out.write_text(json.dumps(res, indent=1))
    np.savez_compressed(out.with_suffix(".scores.npz"), **saved)


if __name__ == "__main__":
    main()
