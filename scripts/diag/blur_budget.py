"""How many instrument-AP points can blur account for in the most moving quintile?

Inputs: blur_equiv.json (sharpness of real frames against synthetic blur, diag/blur_equiv.py) and
sim_blur.json (dose response and bursts, sim_motion_blur.py).

1. Proportionality check from the bursts: blurring a random 25% of the frames at L should cost the
   whole video about 25% of what blurring every frame at L costs.
2. Budget: the excess share of top-quintile frames whose sharpness falls into each blur band
   [L_k, L_k+1) (beyond the share among bottom-quintile frames of the same videos) is charged the
   dose-response cost at the lower and at the upper end of the band; the sum brackets the AP the
   quintile would lose if the excess sharpness deficit were all blur.

usage: blur_budget.py <blur_equiv.json> <sim_blur.json> [out.json]
"""
import json
import sys

import numpy as np


def main():
    eq = json.load(open(sys.argv[1]))
    sim = json.load(open(sys.argv[2]))
    folds = sorted(sim)
    levels = sorted(sim[folds[0]]["dose"], key=int)
    dose = np.array([[sim[f]["dose"][L]["i"] for L in levels] for f in folds]).mean(0) * 100
    Ls = np.array([int(L) for L in levels], float)

    def loss(L):
        return float(dose[0] - np.interp(L, Ls, dose))

    out = {"dose_i": dict(zip(levels, dose.round(2).tolist())), "proportionality": {}}
    for b in sorted(sim[folds[0]]["bursts"], key=int):
        whole = np.mean([sim[f]["bursts"][b]["S0"]["i"] for f in folds]) * 100
        share = np.mean([sim[f]["bursts"][b]["corrupted_share_test"] for f in folds])
        out["proportionality"][b] = {"observed_loss": round(dose[0] - whole, 2),
                                     "share_times_dose_loss": round(share * loss(int(b)), 2),
                                     "corrupted_share": round(float(share), 3)}
    sb = eq["share_below_blur_ratio"]
    bands = sorted(int(L) for L in sb)
    excess = [max(sb[str(L)]["excess"], 0.0) for L in bands]
    lo = hi = 0.0
    rows = []
    for k, L in enumerate(bands):
        share_band = excess[k] - (excess[k + 1] if k + 1 < len(bands) else 0.0)
        share_band = max(share_band, 0.0)
        L_up = bands[k + 1] if k + 1 < len(bands) else L
        c_lo, c_hi = loss(L), loss(L_up)
        lo += share_band * c_lo
        hi += share_band * c_hi
        rows.append({"band_px": [L, L_up], "excess_share": round(share_band, 4),
                     "cost_lo": round(c_lo, 2), "cost_hi": round(c_hi, 2)})
    out.update({"within_video_sharpness_ratio": eq["within_video_ratio_median"],
                "equivalent_blur_px": eq["equivalent_blur_px"], "bands": rows,
                "budget_ap_points": [round(lo, 2), round(hi, 2)]})
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
