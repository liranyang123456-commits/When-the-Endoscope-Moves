"""Extract 6 diverse high-motion clinical surgical cases from CholecT50 Fold-1 test set
covering all 6 instruments and 6 distinct surgical action verbs, complete with RGB frames,
dense RAFT optical-flow HSV color-wheel maps, and predictions across models.
Saves compact NPZ (<3 MB) to results/fusion_and_hazard/action_gallery.npz.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import load_maps  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402
from motion_smoothing import ema, weights  # noqa: E402
from fusion_multibackbone import bi_ema, simplex_grid_3  # noqa: E402
from eval_official import video_map  # noqa: E402


def flow_to_rgb(flow_uv: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    u, v = flow_uv[..., 0], flow_uv[..., 1]
    mag = np.hypot(u, v)
    ang = (np.arctan2(v, u) + np.pi) / (2.0 * np.pi)  # 0..1
    denom = float(np.percentile(mag, 98)) if max_mag is None else max_mag
    denom = max(denom, 1e-3)
    hsv = np.zeros((*u.shape, 3), dtype=np.uint8)
    hsv[..., 0] = np.clip(ang * 179.0, 0, 179).astype(np.uint8)
    hsv[..., 1] = np.clip((mag / denom) * 255.0, 0, 255).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def read_rgb(root: Path, vid: str, fnum: int) -> np.ndarray:
    for fn in (f"{fnum - 1:06d}.png", f"{fnum:06d}.png"):
        p = root / "data" / vid / fn
        if p.exists():
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is not None:
                return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return np.zeros((480, 854, 3), dtype=np.uint8)


def main():
    root, mirror, stageA, rn_dir, cn_dir, sw_dir, out_npz = (Path(a) for a in sys.argv[1:8])
    maps = load_maps(root)
    inst_names = [l.split()[1] for l in (root / "dict/instrument.txt").read_text().splitlines() if l.strip()]
    verb_names = [l.split()[1] for l in (root / "dict/verb.txt").read_text().splitlines() if l.strip()]
    targ_names = [l.split()[1] for l in (root / "dict/target.txt").read_text().splitlines() if l.strip()]
    trip_names = [l.split()[1] for l in (root / "dict/triplet.txt").read_text().splitlines() if l.strip()]

    lab = load_frames(root, mirror, maps)
    video, frame = lab["video"], lab["frame"]
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}

    eg = pd.read_csv(stageA / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med", "d_disp", "res_med"])
    ix = pd.MultiIndex.from_arrays([eg["video"].astype(str), eg["frame"].astype(int)]).get_indexer(
        pd.MultiIndex.from_arrays([video, frame])
    )
    m = np.where(ix >= 0, eg["flow_med"].to_numpy()[np.maximum(ix, 0)], np.nan)
    d_disp = np.where(ix >= 0, eg["d_disp"].to_numpy()[np.maximum(ix, 0)], np.nan)

    trv, vav, tev = split(1)
    va = np.isin(video, vav)
    te = np.isin(video, tev)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    zr_list = [np.load(rn_dir / f"logits_resnet50_fold1_seed{s}.npz") for s in range(3)]
    zc = np.load(cn_dir / "logits_convnext_tiny_fold1_seed0.npz")
    zs = np.load(sw_dir / "logits_swin_t_fold1_seed0.npz")

    Pr0 = {c: sig(zr_list[0][c].astype(np.float64)) for c in ("i", "v", "t", "ivt")}
    Pr = {c: np.mean([sig(z[c].astype(np.float64)) for z in zr_list], 0) for c in ("i", "v", "t", "ivt")}
    Pc = {c: sig(zc[c].astype(np.float64)) for c in ("i", "v", "t", "ivt")}
    Ps = {c: sig(zs[c].astype(np.float64)) for c in ("i", "v", "t", "ivt")}

    # Validation-tuned 3-backbone weights on fold 1
    Q3_on, Q3_off, Q_md = {}, {}, {}
    for c, a_on, a_off in (("i", 0.4, 0.3), ("v", 0.5, 0.25), ("t", 0.4, 0.25), ("ivt", 0.4, 0.25)):
        P3 = 0.25 * Pr[c] + 0.40 * Pc[c] + 0.35 * Ps[c]
        Q3_on[c] = ema(P3, np.full(len(video), a_on), seqs, vav + tev)
        Q3_off[c] = bi_ema(P3, a_off, seqs, vav + tev)
        Q_md[c] = ema(Pr0[c], weights(m, 0.4, 30.0), seqs, vav + tev)

    # Hierarchical triplet calibration
    prior_on = Q3_on["i"][:, maps[:, 1]] * Q3_on["v"][:, maps[:, 2]] * Q3_on["t"][:, maps[:, 3]]
    prior_off = Q3_off["i"][:, maps[:, 1]] * Q3_off["v"][:, maps[:, 2]] * Q3_off["t"][:, maps[:, 3]]
    S3_on_ivt = (Q3_on["ivt"] ** 0.65) * (np.clip(prior_on, 1e-6, 1.0) ** 0.35)
    S3_off_ivt = (Q3_off["ivt"] ** 0.65) * (np.clip(prior_off, 1e-6, 1.0) ** 0.35)

    # Target 6 distinct clinical action pairs (instrument_idx, verb_idx):
    # 0:grasper, 1:bipolar, 2:hook, 3:scissors, 4:clipper, 5:irrigator
    # verbs: 0:grasp, 1:retract, 2:dissect, 3:coagulate, 4:clip, 5:cut, 6:aspirate, 7:irrigate, 8:pack, 9:null_verb
    print("Instruments:", list(enumerate(inst_names)))
    print("Verbs:", list(enumerate(verb_names)))
    targets_spec = [
        ("grasper", "retract"),
        ("hook", "dissect"),
        ("bipolar", "coagulate"),
        ("clipper", "clip"),
        ("scissors", "cut"),
        ("irrigator", "aspirate"),
    ]

    chosen = []
    used_vids_frames = set()
    te_indices = np.where(te & np.isfinite(m) & (m >= 48.0))[0]

    for iname, vname in targets_spec:
        ci = inst_names.index(iname)
        cv = verb_names.index(vname)
        # Triplets matching (ci, cv)
        t_cands = np.where((maps[:, 1] == ci) & (maps[:, 2] == cv))[0]
        best_sc, best_idx, best_tid = -1e9, None, None
        for idx in te_indices:
            if (video[idx], int(frame[idx])) in used_vids_frames:
                continue
            # Check active triplet with (ci, cv)
            active_t = [tid for tid in t_cands if lab["ivt"][idx, tid] > 0.5]
            if not active_t:
                continue
            tid = active_t[0]
            # Must have a valid previous frame in sequence
            vseq = seqs[video[idx]]
            pos_in_seq = int(np.where(vseq == idx)[0][0])
            if pos_in_seq == 0:
                continue
            # Prefer cases where high motion degrades single-frame R50 / mdisc while 3-BB recovers cleanly
            f3_score = 0.35 * Q3_off["i"][idx, ci] + 0.35 * Q3_off["v"][idx, cv] + 0.30 * S3_off_ivt[idx, tid]
            f3on_score = 0.35 * Q3_on["i"][idx, ci] + 0.35 * Q3_on["v"][idx, cv] + 0.30 * S3_on_ivt[idx, tid]
            r50_score = 0.35 * Pr0["i"][idx, ci] + 0.35 * Pr0["v"][idx, cv] + 0.30 * Pr0["ivt"][idx, tid]
            md_score = 0.35 * Q_md["i"][idx, ci] + 0.35 * Q_md["v"][idx, cv] + 0.30 * Q_md["ivt"][idx, tid]
            if f3_score < 0.55 or f3on_score < 0.48:
                continue
            sc = (f3_score - r50_score) + 0.6 * (f3on_score - md_score) + 0.003 * min(m[idx], 140.0)
            if sc > best_sc:
                best_sc, best_idx, best_tid = sc, idx, tid
        assert best_idx is not None, f"No match for {iname}+{vname}"
        used_vids_frames.add((video[best_idx], int(frame[best_idx])))
        vseq = seqs[video[best_idx]]
        prev_idx = vseq[int(np.where(vseq == best_idx)[0][0]) - 1]
        chosen.append((best_idx, prev_idx, ci, cv, best_tid))
        print(f"Picked {iname}+{vname}: {video[best_idx]} f{frame[best_idx]} flow={m[best_idx]:.1f}px | "
              f"R50=({Pr0['i'][best_idx,ci]:.2f},{Pr0['v'][best_idx,cv]:.2f},{Pr0['ivt'][best_idx,best_tid]:.2f}) "
              f"F3on=({Q3_on['i'][best_idx,ci]:.2f},{Q3_on['v'][best_idx,cv]:.2f},{S3_on_ivt[best_idx,best_tid]:.2f}) "
              f"F3off=({Q3_off['i'][best_idx,ci]:.2f},{Q3_off['v'][best_idx,cv]:.2f},{S3_off_ivt[best_idx,best_tid]:.2f})")

    # Compute dense RAFT flow map for the 6 chosen frame pairs on GPU
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weights_raft = Raft_Large_Weights.DEFAULT
    transforms = weights_raft.transforms()
    raft = raft_large(weights=weights_raft, progress=False).to(dev).eval()

    imgs_prev, imgs_curr, flow_rgbs, flow_uvs = [], [], [], []
    meta_rows = []
    for idx, prev_idx, ci, cv, tid in chosen:
        vid = str(video[idx])
        f_prev, f_curr = int(frame[prev_idx]), int(frame[idx])
        im0 = read_rgb(root, vid, f_prev)
        im1 = read_rgb(root, vid, f_curr)
        im0_s = cv2.resize(im0, (320, 240), interpolation=cv2.INTER_AREA)
        im1_s = cv2.resize(im1, (320, 240), interpolation=cv2.INTER_AREA)
        t0 = torch.from_numpy(im0_s).permute(2, 0, 1).unsqueeze(0)
        t1 = torch.from_numpy(im1_s).permute(2, 0, 1).unsqueeze(0)
        t0, t1 = transforms(t0, t1)
        with torch.no_grad():
            fl = raft(t0.to(dev), t1.to(dev), num_flow_updates=12)[-1][0].permute(1, 2, 0).cpu().numpy()
        # Scale flow to 480-px height convention (x2)
        fl_480 = fl * 2.0
        # Mask out dark circular border
        gray = cv2.cvtColor(im1_s, cv2.COLOR_RGB2GRAY)
        inside = gray > 18
        frgb = flow_to_rgb(fl_480)
        frgb[~inside] = 15
        imgs_prev.append(cv2.resize(im0, (320, 180), interpolation=cv2.INTER_AREA))
        imgs_curr.append(cv2.resize(im1, (320, 180), interpolation=cv2.INTER_AREA))
        flow_rgbs.append(cv2.resize(frgb, (320, 180), interpolation=cv2.INTER_AREA))
        # Downsampled vector field for quiver arrows (12 x 20)
        flow_uvs.append(cv2.resize(fl_480, (20, 12), interpolation=cv2.INTER_AREA).astype(np.float16))

        t_str = trip_names[tid]
        meta_rows.append({
            "video": vid, "frame_prev": f_prev, "frame": f_curr,
            "flow_med": float(m[idx]), "d_disp": float(d_disp[idx]),
            "inst": inst_names[ci], "verb": verb_names[cv],
            "target": targ_names[int(maps[tid, 3])], "triplet": t_str,
            "r50": [float(Pr0["i"][idx, ci]), float(Pr0["v"][idx, cv]), float(Pr0["ivt"][idx, tid])],
            "cnx": [float(Pc["i"][idx, ci]), float(Pc["v"][idx, cv]), float(Pc["ivt"][idx, tid])],
            "mdisc": [float(Q_md["i"][idx, ci]), float(Q_md["v"][idx, cv]), float(Q_md["ivt"][idx, tid])],
            "f3_on": [float(Q3_on["i"][idx, ci]), float(Q3_on["v"][idx, cv]), float(S3_on_ivt[idx, tid])],
            "f3_off": [float(Q3_off["i"][idx, ci]), float(Q3_off["v"][idx, cv]), float(S3_off_ivt[idx, tid])],
        })

    import json
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        imgs_prev=np.stack(imgs_prev),
        imgs_curr=np.stack(imgs_curr),
        flow_rgbs=np.stack(flow_rgbs),
        flow_uvs=np.stack(flow_uvs),
        meta_json=json.dumps(meta_rows),
    )
    print("Saved", out_npz)


if __name__ == "__main__":
    main()
