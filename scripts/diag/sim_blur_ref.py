"""Same-frames references for the burst experiment of sim_motion_blur.py.

The burst bars report AP pooled over the blurred test frames. The fair reference is the same frames
without blur, scored the same way: the single frame and the causal moving average (the smoothing
constant chosen for that burst condition, S1_a in sim_blur.json) on the clean video.

The burst mask is rebuilt exactly as in sim_motion_blur.py (same frame order, same RNG seed 2000 + k,
same validation + test video order). Clean scores come from the seed-0 logits written by
rn50_official.py; the script first checks that they reproduce the clean dose level (L = 0) of
sim_blur.json.

usage: sim_blur_ref.py <cholect50_root> <official_rn50_dir> <sim_blur.json> <out_json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_official import classwise, load_maps, video_map  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402
from sim_motion_blur import bursts, smooth  # noqa: E402


def main():
    root, od, simj, out = (Path(a) for a in sys.argv[1:5])
    sim = json.loads(simj.read_text())
    mirror = Path("/data/egomotion/data/raw/cholect50_hf")
    lab = load_frames(root, mirror, load_maps(root))
    video, frame = lab["video"], lab["frame"]
    seqs = {}
    for v in np.unique(video):
        j = np.where(video == v)[0]
        seqs[v] = j[np.argsort(frame[j])]
    key = {(v, int(f)): i for i, (v, f) in enumerate(zip(video, frame))}
    res = {}
    for k in sorted(int(x) for x in sim):
        trv, vav, tev = split(k)
        z = np.load(od / f"logits_resnet50_fold{k}_seed0.npz")
        ix = np.array([key.get((v, int(f)), -1) for v, f in zip(z["video"].astype(str), z["frame"].astype(int))])
        P = np.full((len(video), 6), np.nan, np.float32)
        ok = ix >= 0
        P[ix[ok]] = 1 / (1 + np.exp(-z["i"][ok].astype(np.float32)))
        te = np.isin(video, tev)
        check = video_map(video[te], lab["i"][te], P[te])
        r = {"clean_video_ap_from_logits": check, "clean_video_ap_sim": sim[str(k)]["dose"]["0"]["i"], "bursts": {}}
        for BL, row in sim[str(k)]["bursts"].items():
            mask = bursts(seqs, vav + tev, np.random.default_rng(2000 + k))
            corr = np.zeros(len(video), bool)
            for v, m in mask.items():
                corr[seqs[v][m]] = True
            sel = te & corr
            Q = smooth(P, np.full(len(video), row["S1_a"]), seqs, tev)
            r["bursts"][BL] = {"share": float(corr[te].mean()), "share_sim": row["corrupted_share_test"],
                               "S0_clean_on_burst_frames": float(np.nanmean(classwise(lab["i"][sel], P[sel]))),
                               "S1_clean_on_burst_frames": float(np.nanmean(classwise(lab["i"][sel], Q[sel])))}
        res[str(k)] = r
        print(k, json.dumps(r), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
