"""MAF-Track with a rest rule on StereoMIS (reviewer R1-M6, round 2).

When the scope rests over drifting tissue, every accepted 20-Hz step adds a small bias in the same direction
(Observation 1 fails) and the gate cannot detect it. Rest rule: split the 20-Hz chain into 1-s blocks; if the
camera displacement that the chained steps of a block predict (mean over the 5x5 probe grid) is below tau px,
the block is treated as camera rest and its steps contribute the identity.

tau is chosen on animal 1 (sequence P1) by mean 5-s camera ATE and tested on animals 2 and 3 (P2_*, P3).
Windows, frames, ground truth, and the N_DRAWS RANSAC draws are those of scripts/stereomis_trajectory.py.

Usage: python -I scripts/stereomis_deadband.py <out_dir>
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stereomis_trajectory as st  # noqa: E402

TAUS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0)
TRAIN = ("P1",)


def step_lists(fdict, pts):
    """Per draw: list of per-step homographies (identity where the gate rejects)."""
    S = [[] for _ in range(st.N_DRAWS)]
    for u, v in zip(pts[:-1], pts[1:]):
        for k, Hk in enumerate(st.sparse_draws(fdict[u], fdict[v], u)):
            S[k].append(np.eye(3) if Hk is None else Hk)
    return S


def run_sequence(seq):
    ctx = st.prepare_sequence(seq)
    if ctx is None:
        return []
    g = st.g
    gx = np.linspace(g.W480 * 0.2, g.W480 * 0.8, 5); gy = np.linspace(g.H480 * 0.2, g.H480 * 0.8, 5)
    xx, yy = np.meshgrid(gx, gy); probe = np.stack([xx.ravel(), yy.ravel()], 1)
    poses, dl, oc, K480, R1, z_med = (ctx[k] for k in ("poses", "dl", "oc", "K480", "R1", "z_med"))
    rows = []
    for a0, pts in ctx["windows"]:
        if not all(p in ctx["fdict"] for p in pts):
            continue
        n = len(pts) - 1
        Hgt = [np.eye(3)]
        for j in range(n):
            Hgt.append(st.chain(st.gt_camera_homography(poses[pts[j] + dl], poses[pts[j + 1] + dl], K480, R1, z_med,
                                                        oc["convention"], oc["trans_scale_to_mm"]), Hgt[-1]))
        kf = [0]
        while kf[-1] < n:
            kf.append(min(n, kf[-1] + int(round(st.STEP_HZ))))
        err = lambda Hs: float(np.mean([np.linalg.norm(st.apply_H_pts(Hh, probe) - st.apply_H_pts(Hg, probe), axis=1).mean()
                                        for Hh, Hg in zip(Hs[1:], [Hgt[i] for i in kf][1:])]))
        ate_id = err([np.eye(3)] * len(kf))
        S = step_lists(ctx["fdict"], pts)
        res = {tau: [] for tau in TAUS}
        for k in range(st.N_DRAWS):
            # predicted camera displacement of each 1-s block
            blocks = []
            for b0, b1 in zip(kf[:-1], kf[1:]):
                Hb = np.eye(3)
                for j in range(b0, b1):
                    Hb = st.chain(S[k][j], Hb)
                blocks.append(float(np.linalg.norm(st.apply_H_pts(Hb, probe) - probe, axis=1).mean()))
            for tau in TAUS:
                cum, out = np.eye(3), [np.eye(3)]
                for bi, (b0, b1) in enumerate(zip(kf[:-1], kf[1:])):
                    if blocks[bi] >= tau:
                        for j in range(b0, b1):
                            cum = st.chain(S[k][j], cum)
                    out.append(cum)
                res[tau].append(err(out))
        rows.append({"seq": seq, "start_frame": a0, "cam_ate_id": ate_id,
                     **{f"ate_tau{tau:g}": float(np.mean(v)) for tau, v in res.items()}})
    return rows


def summary(df, tau_sel):
    out = {}
    for name, sub in (("all", df), ("calm_lt30px", df[df.cam_ate_id < 30]), ("moving_ge30px", df[df.cam_ate_id >= 30])):
        e0 = float(sub.cam_ate_id.mean())
        out[name] = {"n": int(len(sub)), "identity": e0,
                     "maf_track": float(sub["ate_tau0"].mean()), "maf_track_rest_rule": float(sub[f"ate_tau{tau_sel:g}"].mean())}
        out[name]["skill_maf_track"] = 1 - out[name]["maf_track"] / e0
        out[name]["skill_rest_rule"] = 1 - out[name]["maf_track_rest_rule"] / e0
    return out


def main():
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for seq, r in zip(st.SEQS, ex.map(run_sequence, st.SEQS)):
            print(f"{seq}: {len(r)} windows", flush=True); rows.extend(r)
    df = pd.DataFrame(rows); df.to_csv(out_dir / "windows_rest_rule.csv", index=False)
    tr, te = df[df.seq.isin(TRAIN)], df[~df.seq.isin(TRAIN)]
    curve = {f"{t:g}": float(tr[f"ate_tau{t:g}"].mean()) for t in TAUS}
    tau_sel = min(TAUS, key=lambda t: tr[f"ate_tau{t:g}"].mean())
    # sequence-bootstrap CI of the test-set ATE change (rest rule minus MAF-Track), all and calm windows
    rng = np.random.default_rng(0); seqs = te.seq.unique(); ci = {}
    for name, sub in (("all", te), ("calm_lt30px", te[te.cam_ate_id < 30]), ("moving_ge30px", te[te.cam_ate_id >= 30])):
        d = []
        for _ in range(2000):
            pick = pd.concat([sub[sub.seq == s] for s in rng.choice(seqs, len(seqs))])
            d.append(float((pick[f"ate_tau{tau_sel:g}"] - pick["ate_tau0"]).mean()) if len(pick) else np.nan)
        ci[name] = np.nanpercentile(d, [2.5, 97.5]).tolist()
    res = {"taus": list(TAUS), "train_seqs": list(TRAIN), "train_curve_ate": curve, "tau_selected_px_per_s": tau_sel,
           "test": summary(te, tau_sel), "test_ci95_change_px": ci, "train": summary(tr, tau_sel),
           "test_curve_ate": {f"{t:g}": float(te[f"ate_tau{t:g}"].mean()) for t in TAUS}}
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
