"""How much synthetic motion blur matches the sharpness loss of real high-motion frames?

All sharpness values use one pipeline: the 448-px model input, area-resized to 320x240, grey,
variance of the 3x3 Laplacian inside the eroded endoscope view.

Real loss: sharpness of top-motion-quintile frames relative to the bottom-quintile median of the
same video (within-video, so scene content is partly held fixed).
Synthetic loss: the same bottom-quintile frames after a linear blur of length L (px at 448),
direction uniform, exactly the kernel of sim_motion_blur.py.

Tail check: the share of frames whose relative sharpness falls below the median ratio produced by
an L-px blur, in the top quintile versus the bottom quintile. The excess share estimates how many
moving frames are as blurred as an L-px blur beyond what content variation alone produces.

usage: blur_equiv.py <mirror> <stageA_dir> <bins_json> <out_json> [per_video=20]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/data/egomotion/code/src")
from sim_motion_blur import kernel  # noqa: E402
from egomotion.ego_estimator import aperture_mask  # noqa: E402

LEVELS = (1, 2, 3, 4, 6, 8, 12, 24)


def sharp(im):
    g = cv2.cvtColor(cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    m = aperture_mask(g) > 0
    if m.sum() < 500:
        return np.nan
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(cv2.Laplacian(g, cv2.CV_32F, ksize=3)[m].var())


def main():
    mirror, stage_a, bins, out = (Path(a) for a in sys.argv[1:5])
    per_video = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    cv2.setNumThreads(4)
    edges = np.array(json.loads(bins.read_text())["edges"])
    idx = pd.read_csv(mirror / "frames448.index.csv")
    eg = pd.read_csv(stage_a / "ego_metrics_raft.csv", usecols=["video", "frame", "flow_med"])
    # a pair's motion belongs to its later frame; the frame file index is frame - 1
    d = idx.merge(eg.assign(file_idx=eg.frame - 1), on=["video", "file_idx"]).dropna(subset=["flow_med"])
    d["q"] = np.searchsorted(edges, d.flow_med.to_numpy(), side="right")
    fr = np.load(mirror / "frames448.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    rows = []
    for v, g in d.groupby("video"):
        lo, hi = g[g.q == 0], g[g.q == 4]
        if len(lo) < 5 or len(hi) < 5:
            continue
        lo = lo.sample(min(per_video, len(lo)), random_state=0)
        hi = hi.sample(min(per_video, len(hi)), random_state=0)
        for q, sub in ((0, lo), (4, hi)):
            for r, fm in zip(sub.row.to_numpy(), sub.flow_med.to_numpy()):
                im = np.asarray(fr[r])
                rec = {"video": v, "q": q, "flow_med": float(fm), "s0": sharp(im)}
                if q == 0:
                    th = rng.uniform(0, np.pi)
                    for L in LEVELS:
                        rec[f"s{L}"] = sharp(cv2.filter2D(im, -1, kernel(L, th), borderType=cv2.BORDER_REFLECT))
                rows.append(rec)
    t = pd.DataFrame(rows)
    ref = t[t.q == 0].groupby("video").s0.median()
    t["rel"] = t.s0 / t.video.map(ref)
    lo, hi = t[t.q == 0], t[t.q == 4]
    res = {"n_videos": int(t.video.nunique()), "n_low": int(len(lo)), "n_high": int(len(hi)),
           "pooled_ratio_high_over_low": float(hi.s0.median() / lo.s0.median()),
           "within_video_ratio_median": float(hi.groupby("video").rel.median().median()),
           "videos_high_less_sharp": int((hi.groupby("video").rel.median() < 1).sum()),
           "blur_ratio_median": {}, "share_below_blur_ratio": {}}
    for L in LEVELS:
        r_l = float(np.nanmedian(lo[f"s{L}"] / lo.s0))
        res["blur_ratio_median"][L] = r_l
        p_hi, p_lo = float((hi.rel < r_l).mean()), float((lo.rel < r_l).mean())
        res["share_below_blur_ratio"][L] = {"high": p_hi, "low": p_lo, "excess": p_hi - p_lo}
    # equivalent blur length: interpolate log(ratio) over L, with ratio 1 at L = 0
    Ls = np.array((0,) + LEVELS, float)
    lr = np.log(np.array([1.0] + [res["blur_ratio_median"][L] for L in LEVELS]))
    target = np.log(res["within_video_ratio_median"])
    res["equivalent_blur_px"] = float(np.interp(-target, -lr, Ls)) if target > lr[-1] else None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    t.to_csv(out.with_suffix(".csv"), index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
