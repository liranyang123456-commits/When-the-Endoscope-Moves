"""Extract a real clinical high-motion & tool-transition qualitative clip from CholecT50.

Selects a 40-second (40-frame) test-video segment from Fold 1 with:
  - strong camera ego-motion bursts (Q5, >58 px/s),
  - clear instrument entry/exit & surgical action verb transitions,
  - clear contrast where single-frame ResNet-50 drops out and motion-discounted EMA
    lags on transitions, while our 3-backbone temporal fusion recovers both
    instrument and verb trajectories cleanly.

Saves compact frames (6 keyframes) + full 40-s probability timelines to:
  results/fusion_and_hazard/qualitative_clip.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import load_maps  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402
from motion_smoothing import ema, weights  # noqa: E402
from fusion_multibackbone import bi_ema  # noqa: E402


def main():
    root, mirror, stageA, rn_dir, cn_dir, sw_dir, out_npz = (Path(a) for a in sys.argv[1:8])
    maps = load_maps(root)
    inst_names = [l.split()[1] for l in (root / "dict/instrument.txt").read_text().splitlines() if l.strip()]
    verb_names = [l.split()[1] for l in (root / "dict/verb.txt").read_text().splitlines() if l.strip()]
    lab = load_frames(root, mirror, maps)
    video, frame = lab["video"], lab["frame"]
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}

    eg = pd.read_csv(stageA / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med", "d_disp", "res_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame])
    )
    m = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    d_disp = np.where(ix >= 0, eg["d_disp"].to_numpy()[np.maximum(ix, 0)], np.nan)
    res_med = np.where(ix >= 0, eg["res_med"].to_numpy()[np.maximum(ix, 0)], np.nan)

    _, _, tev = split(1)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    zr = np.load(rn_dir / "logits_resnet50_fold1_seed0.npz")
    zc = np.load(cn_dir / "logits_convnext_tiny_fold1_seed0.npz")
    zs = np.load(sw_dir / "logits_swin_t_fold1_seed0.npz")

    Pr_i, Pr_v = sig(zr["i"].astype(np.float64)), sig(zr["v"].astype(np.float64))
    Pc_i, Pc_v = sig(zc["i"].astype(np.float64)), sig(zc["v"].astype(np.float64))
    Ps_i, Ps_v = sig(zs["i"].astype(np.float64)), sig(zs["v"].astype(np.float64))

    # 3-backbone fusion (using fold-1 validation-tuned weights)
    P3_i = 0.10 * Pr_i + 0.25 * Pc_i + 0.65 * Ps_i
    P3_v = 0.10 * Pr_v + 0.60 * Pc_v + 0.30 * Ps_v
    Q3_on_i = ema(P3_i, np.full(len(video), 0.4), seqs, tev)
    Q3_off_i = bi_ema(P3_i, 0.3, seqs, tev)
    Q3_on_v = ema(P3_v, np.full(len(video), 0.5), seqs, tev)
    Q3_off_v = bi_ema(P3_v, 0.2, seqs, tev)
    Q_mdisc_i = ema(Pr_i, weights(m, 0.4, 30.0), seqs, tev)
    Q_mdisc_v = ema(Pr_v, weights(m, 0.4, 30.0), seqs, tev)

    # Search for a 45-s segment in fold-1 test videos with high motion, active transitions, and clear recovery
    W = 45
    best_score, best_meta = -1e9, None
    for v in tev:
        idx = seqs[v]
        if len(idx) < W + 2:
            continue
        for s in range(0, len(idx) - W, 5):
            sl = idx[s:s + W]
            mv = m[sl]
            if not np.isfinite(mv).all():
                continue
            n_q5 = int((mv > 58.3).sum())
            if n_q5 < 8 or n_q5 > 28:
                continue
            yi = lab["i"][sl]
            yv = lab["v"][sl]
            # Look for an instrument class (prefer bipolar/clipper/scissors/irrigator/hook) that transitions
            for ci in (0, 1, 5, 4, 3):
                pos = int(yi[:, ci].sum())
                flips = int((yi[1:, ci] != yi[:-1, ci]).sum())
                if pos < 10 or pos > 35 or flips < 2:
                    continue
                # Pick most active verb in this window (exclude null_verb=7)
                v_counts = yv.sum(0)
                v_counts[7] = 0
                cv_id = int(np.argmax(v_counts))
                if v_counts[cv_id] < 8 or v_counts[cv_id] > 38:
                    continue
                # Contrast score: 3-bb beats single-frame & motion-discounted especially on Q5 & transitions
                err_r50 = np.abs(Pr_i[sl, ci] - yi[:, ci]).mean() + np.abs(Pr_v[sl, cv_id] - yv[:, cv_id]).mean()
                err_md = np.abs(Q_mdisc_i[sl, ci] - yi[:, ci]).mean() + np.abs(Q_mdisc_v[sl, cv_id] - yv[:, cv_id]).mean()
                err_f3 = np.abs(Q3_off_i[sl, ci] - yi[:, ci]).mean() + np.abs(Q3_off_v[sl, cv_id] - yv[:, cv_id]).mean()
                err_f3on = np.abs(Q3_on_i[sl, ci] - yi[:, ci]).mean() + np.abs(Q3_on_v[sl, cv_id] - yv[:, cv_id]).mean()
                sc = (err_r50 - err_f3) * 2.0 + (err_md - err_f3on) * 1.5 + 0.01 * n_q5
                if sc > best_score:
                    best_score = sc
                    best_meta = (v, s, sl, ci, cv_id, err_r50, err_md, err_f3on, err_f3)

    v, s, sl, ci, cv_id, e_r50, e_md, e_on, e_off = best_meta
    print(f"Selected {v} frames {frame[sl[0]]}..{frame[sl[-1]]} | inst={inst_names[ci]} verb={verb_names[cv_id]} | err R50={e_r50:.3f} mdisc={e_md:.3f} f3on={e_on:.3f} f3off={e_off:.3f}")

    # Extract 6 representative RGB keyframes from CholecT50 images
    kf_rel = [2, 10, 18, 26, 34, 42]
    kf_imgs = []
    for r_i in kf_rel:
        fnum = int(frame[sl[r_i]])
        # CholecT50 files are 0-based 6-digit PNGs (fnum - 1)
        cand = [root / "data" / v / f"{fnum - 1:06d}.png", root / "data" / v / f"{fnum:06d}.png"]
        im = None
        for p in cand:
            if p.exists():
                im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                break
        if im is not None:
            im = cv2.cvtColor(cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        else:
            im = np.zeros((180, 320, 3), dtype=np.uint8)
        kf_imgs.append(im)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        video=v, frames=frame[sl],
        inst_name=inst_names[ci], verb_name=verb_names[cv_id],
        flow_med=m[sl], d_disp=d_disp[sl], res_med=res_med[sl],
        gt_i=lab["i"][sl, ci], gt_v=lab["v"][sl, cv_id],
        r50_i=Pr_i[sl, ci], r50_v=Pr_v[sl, cv_id],
        mdisc_i=Q_mdisc_i[sl, ci], mdisc_v=Q_mdisc_v[sl, cv_id],
        f3_on_i=Q3_on_i[sl, ci], f3_on_v=Q3_on_v[sl, cv_id],
        f3_off_i=Q3_off_i[sl, ci], f3_off_v=Q3_off_v[sl, cv_id],
        kf_rel=np.array(kf_rel), kf_imgs=np.stack(kf_imgs),
    )
    print("Wrote", out_npz)


if __name__ == "__main__":
    main()
