"""Estimator skill on Simulator v3 split by held-out background subject and by lighting (P3 also has fluorescence frames).

p1v2.py renders pair i on eval texture (7 i) mod n, where the eval textures are the StereoMIS frames of P1 and P3 in
file-name order, so the subject of every pair is recoverable without re-rendering.

    python p1_split_by_subject.py <p1v2_eval.npz> <texture_dir> [n_textures=384]
Writes <same dir>/p1v2_by_subject<tag>.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_v2_analysis import ALPHAS, fb, hybrid, skill_ci  # noqa: E402


def main(path: Path, tex: Path, n_tex: int = 384) -> None:
    z = np.load(path)
    disp, meta = z["DISP"].astype(np.float64), z["META"]
    pool = [f for f in sorted(tex.glob("*.png")) if f.name.split("_")[0] in ("P1", "P3")]
    pick = np.linspace(0, len(pool) - 1, min(n_tex, len(pool))).astype(int)
    subj = np.array([pool[k].name.split("_")[0] for k in pick])
    # lighting: in the near-infrared fluorescence mode red and blue are equal, in white light tissue is red
    rb = np.array([np.median(np.abs(np.subtract(*cv2.split(cv2.imread(str(pool[k])).astype(np.int16))[::2]))) for k in pick])
    white = rb > 5
    assert white[subj == "P1"].all(), "P1 was recorded in white light only"
    groups = {"P1": subj == "P1", "P3": subj == "P3", "P3 white light": (subj == "P3") & white, "P3 fluorescence": ~white}
    of_pair = np.arange(len(disp)) * 7 % len(pick)
    e = {k: np.nan_to_num(z[k + "__err"].astype(np.float64)) for k in ("ransac_blind", "ransac_oracle", "learned_ego")}
    ok = {k: z[k + "__ok"].astype(bool) for k in ("ransac_blind", "ransac_oracle")}
    est = {"blind RANSAC": fb(e["ransac_blind"], ok["ransac_blind"], disp),
           "oracle R -> blind": hybrid(e["ransac_oracle"], ok["ransac_oracle"], e["ransac_blind"], ok["ransac_blind"], disp),
           "learned ego": e["learned_ego"]}
    res = {}
    for name, g in groups.items():
        m = g[of_pair]
        r = {"n_pairs": int(m.sum()), "n_textures": int(len(np.unique(of_pair[m]))), "true_disp": float(disp[m].mean()),
             "blind_pass": float(ok["ransac_blind"][m].mean()), "skill": {}, "by_alpha": {}}
        for k, v in est.items():
            r["skill"][k] = skill_ci(v, disp, np.flatnonzero(m))
            r["by_alpha"][k] = {f"{a:g}": float(1 - v[m & (meta[:, 0] == i)].mean() / disp[m & (meta[:, 0] == i)].mean())
                                for i, a in enumerate(ALPHAS)}
        res[name] = r
        print(name, r["n_pairs"], r["n_textures"], f"pass {r['blind_pass']:.2f}",
              {k: round(v[1], 3) for k, v in r["skill"].items()})
        for k, v in r["by_alpha"].items():
            print("   ", f"{k:18s}", " ".join(f"{x:.2f}" for x in v.values()))
    out = path.with_name(path.name.replace("p1v2_eval", "p1v2_by_subject").replace(".npz", ".json"))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 384)
