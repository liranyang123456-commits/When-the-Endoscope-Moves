"""P1 v2: learned stillness / ego-motion estimation on the calibrated simulator.

Fixes vs v1 (train_stillness.py):
  * per-step camera motion is the calibrated quantity (v1 re-drew the drift
    phase every frame, so consecutive frames moved ~5x less than claimed and
    the estimator "errors" were as large as the motion itself)
  * the ego head regresses NORMALISED corner offsets (v1 regressed absolute
    pixel coordinates and never converged)
  * rendering runs in DataLoader workers; several training seeds
  * one fixed pre-rendered evaluation grid shared by every estimator, with
    the baselines v1 lacked: identity (predict no motion), RANSAC blind,
    RANSAC with the ORACLE stillness mask, RANSAC gated by a PREDICTED mask
  * the stillness mask GT is warped in the correct direction

Usage (run stages in this order):
  python p1v2.py grid  <cholect50_root> <out_dir> <calib.json> [jitter] [tag]
      <cholect50_root> may also be a flat StereoMIS texture folder (build_sim_textures.py)
  python p1v2.py train <cholect50_root> <out_dir> <calib.json> <variant> <seed> [steps]
  python p1v2.py eval  <cholect50_root> <out_dir> <calib.json> <variants> <seeds>
      variant in {full, guided, ego, still};  e.g. variants=full,guided,ego,still seeds=0,1,2
Outputs: <out>/grid.npz, <out>/ckpt/<variant>_s<seed>.pt,
         <out>/p1v2_eval.npz (per-pair errors), <out>/p1v2_results.json
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import egomotion.surg_sim as SS  # noqa: E402
from egomotion import stillnet  # noqa: E402
from egomotion.stillnet import (StillNet, SimPairDataset, render_pair, random_config,  # noqa: E402
                                ego_err_px, fit_tracked, level_step_px, mask_iou, track)
from egomotion.surg_sim import DEFORMS, LAYOUTS, SceneConfig  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ALPHAS = (1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.0)
LEVELS = (1, 2, 3, 4)
RATIOS = (0.5, 1.0)            # deformation amplitude / camera step
NSEED = 4
PATTERNS = stillnet.PATTERNS
HIMG, WIMG = stillnet.HIMG, stillnet.WIMG
BS, NW, STEPS_PER_EPOCH = 48, int(os.environ.get("P1_WORKERS", "12")), 500
MICRO = int(os.environ.get("P1_MICRO", "1"))    # gradient accumulation; exact for GroupNorm networks


def _grid_init(state, jitter, specs):
    global SPECS, JITTER
    stillnet.set_worker_state(state)
    JITTER, SPECS = jitter, specs


def _loader_init(state, _worker_id):
    stillnet.set_worker_state(state)


# ----------------------------------------------------------------------------- grid
JITTER = 0.0                # residual jitter (px) of the rigid tissue for the grid being built


PARALLAX = float(os.environ.get("P1_PARALLAX", "1.0"))


def _grid_one(i: int):
    a_i, lvl, r_i, d_i, l_i, s = SPECS[i]
    cfg = SceneConfig(seed=10_000 + i, n_frames=2, ego_level=lvl, static_ratio=ALPHAS[a_i],
                      inst_parallax=PARALLAX,
                      deform=DEFORMS[1 + d_i], deform_mag=RATIOS[r_i] * level_step_px(lvl),
                      layout=LAYOUTS[l_i], instruments=[PATTERNS[s % len(PATTERNS)]],
                      img_size=(HIMG, WIMG), still_jitter=JITTER)
    x, _still, trk, off, disp = render_pair(cfg, stillnet.TEXTURES[(i * 7) % len(stillnet.TEXTURES)])
    x = (x * 255).round().astype(np.uint8)
    return x[:3].transpose(1, 2, 0), x[3:].transpose(1, 2, 0), trk, off, disp


def stage_grid(root: Path, out: Path, calib: Path, jitter: float = 0.0, tag: str = ""):
    SS.apply_calibration(calib)
    n = stillnet.load_textures(root, 384, part="eval")
    global SPECS, JITTER
    JITTER = jitter
    SPECS = [(a, l, r, d, lay, s) for a in range(len(ALPHAS)) for l in LEVELS
             for r in range(len(RATIOS)) for d in range(3) for lay in range(4) for s in range(NSEED)]
    print(f"grid: {len(SPECS)} pairs, {n} held-out textures", flush=True)
    t0 = time.time()
    with Pool(NW, initializer=_grid_init, initargs=(stillnet.worker_state(), JITTER, SPECS)) as pool:
        parts = pool.map(_grid_one, range(len(SPECS)), chunksize=8)
    A = np.stack([p[0] for p in parts]); B = np.stack([p[1] for p in parts])
    TRK = np.stack([p[2] for p in parts]); OFF = np.stack([p[3] for p in parts])
    DISP = np.stack([p[4] for p in parts])
    META = np.array(SPECS, np.int16)
    np.savez_compressed(out / f"grid{tag}.npz", A=A, B=B, TRACK=TRK, OFF=OFF, DISP=DISP, META=META)
    print(f"grid written ({time.time()-t0:.0f}s): still-track frac mean={TRK.mean():.3f} "
          f"disp mean={DISP.mean():.2f}px", flush=True)


# ---------------------------------------------------------------------------- train
def stage_train(root: Path, out: Path, calib: Path, variant: str, seed: int, steps: int):
    SS.apply_calibration(calib)
    torch.manual_seed(seed)
    net = StillNet(mode=variant).to(DEV)
    use_still = variant in ("full", "guided", "still")
    use_ego = variant in ("full", "guided", "ego")
    ck = out / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    done = ck / f"{variant}_s{seed}.pt"
    if done.exists():
        print(f"checkpoint exists: {done}", flush=True)
        return
    stillnet.load_textures(root, 384, part="train")
    ds = SimPairDataset(STEPS_PER_EPOCH * BS, seed)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    n_ep = max(1, steps // STEPS_PER_EPOCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=2e-5)
    trace, step, t0 = [], 0, time.time()
    for ep in range(n_ep):
        ds.epoch = ep
        dl = torch.utils.data.DataLoader(ds, batch_size=BS, shuffle=True, num_workers=NW,
                                         drop_last=True, pin_memory=True,
                                         worker_init_fn=functools.partial(_loader_init, stillnet.worker_state()))
        for x, still, off, disp in dl:
            x, still, off = x.to(DEV, non_blocking=True), still.to(DEV, non_blocking=True), \
                off.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            parts, preds = {}, []
            for xc, sc, oc in zip(x.chunk(MICRO), still.chunk(MICRO), off.chunk(MICRO)):
                f = len(xc) / len(x)
                m, p = net(xc)
                loss = torch.zeros((), device=DEV)
                if use_still:
                    w = 1 + 2 * sc[:, None]
                    lm = (F.binary_cross_entropy(m[:, None], sc[:, None], reduction="none") * w).mean()
                    parts["mask"] = parts.get("mask", 0) + f * lm.detach()
                    loss = loss + lm
                if use_ego:
                    le = F.l1_loss(p, oc)
                    parts["ego"] = parts.get("ego", 0) + f * le.detach()
                    loss = loss + 5 * le
                (f * loss).backward()
                preds.append(p.detach())
            p = torch.cat(preds)
            opt.step()
            step += 1
            if step % 200 == 0:
                with torch.no_grad():
                    e = float(ego_err_px(p.detach().cpu().numpy(), off.cpu().numpy()).mean())
                rec = {"step": step, **{k: float(v.item()) for k, v in parts.items()},
                       "batch_ego_err_px": e, "batch_true_disp_px": float(disp.mean()),
                       "sec": round(time.time() - t0)}
                trace.append(rec)
                print(f"[{variant}/s{seed}] {step}/{steps} {rec}", flush=True)
        sched.step()
    # held-out simulated validation (textures never used for training)
    stillnet.load_textures(root, 512, part="eval")
    net.eval()
    vds = SimPairDataset(1536, 777 + seed)
    errs, ious = [], []
    with torch.no_grad():
        for x, still, off, disp in torch.utils.data.DataLoader(
                vds, batch_size=32, num_workers=min(8, NW),
                worker_init_fn=functools.partial(_loader_init, stillnet.worker_state())):
            m, p = net(x.to(DEV))
            errs.append(np.stack([ego_err_px(p.cpu().numpy(), off.numpy()), disp.numpy()], 1))
            if use_still:
                ious.append(mask_iou(m.cpu().numpy(), still.numpy()))
    errs = np.concatenate(errs)
    val = {"ego_err_px": float(errs[:, 0].mean()), "identity_px": float(errs[:, 1].mean()),
           "ego_over_identity": float(errs[:, 0].mean() / max(errs[:, 1].mean(), 1e-6)),
           "mask_iou": float(np.concatenate(ious).mean()) if ious else None, "n": int(len(errs))}
    torch.save(net.state_dict(), done)
    (out / f"trainlog_{variant}_s{seed}.json").write_text(
        json.dumps({"variant": variant, "seed": seed, "steps": step, "trace": trace,
                    "val": val, "calib": {"median_step_px": SS.MEDIAN_STEP_PX,
                                          "level_scale": SS.LEVEL_SCALE}}, indent=1))
    print(f"[{variant}/s{seed}] done in {time.time()-t0:.0f}s; held-out {val}", flush=True)


# ----------------------------------------------------------------------------- eval
def stage_eval(root: Path, out: Path, calib: Path, variants: list[str], seeds: list[int],
               tag: str = ""):
    SS.apply_calibration(calib)
    g = np.load(out / f"grid{tag}.npz")
    A, B, TRK, OFF, DISP, META = g["A"], g["B"], g["TRACK"], g["OFF"], g["DISP"], g["META"]
    N = len(DISP)
    print(f"eval on {N} pairs", flush=True)
    cols: dict = {"identity": (DISP.copy(), None)}
    ious: dict = {}
    pred_masks: dict = {}
    t0 = time.time()
    for v in variants:
        errs_s = []
        for s in seeds:
            f = out / "ckpt" / f"{v}_s{s}.pt"
            if not f.exists():
                print(f"missing {f}", flush=True)
                continue
            net = StillNet(mode=v).to(DEV)
            net.load_state_dict(torch.load(f, map_location=DEV))
            net.eval()
            E, Io, M = [], [], []
            with torch.no_grad():
                for i in range(0, N, 64):
                    x = np.concatenate([A[i:i + 64], B[i:i + 64]], 3).astype(np.float32) / 255.0
                    m, p = net(torch.from_numpy(x.transpose(0, 3, 1, 2)).to(DEV))
                    E.append(ego_err_px(p.cpu().numpy(), OFF[i:i + 64]))
                    M.append(m.cpu().numpy() > 0.5)
                    if v != "ego":
                        Io.append(mask_iou(m.cpu().numpy(), TRK[i:i + 64].astype(np.float32)))
            pred_masks[f"{v}_s{s}"] = np.concatenate(M)
            errs_s.append(np.concatenate(E))
            if Io:
                ious[f"{v}_s{s}"] = float(np.concatenate(Io).mean())
        if errs_s:
            Es = np.stack(errs_s)
            cols[f"learned_{v}"] = (Es.mean(0), None)
            cols[f"learned_{v}_seedstd"] = (Es.std(0), None)
        print(f"  {v}: evaluated ({time.time()-t0:.0f}s)", flush=True)
    # geometric baselines + predicted-mask gating, pair by pair (same tracks)
    geo = {k: ([], []) for k in ["ransac_blind", "ransac_oracle"] + [f"ransac_gate_{k}" for k in pred_masks]}
    for i in range(N):
        g1, g2 = cv2.cvtColor(A[i], cv2.COLOR_RGB2GRAY), cv2.cvtColor(B[i], cv2.COLOR_RGB2GRAY)
        pts0, pts1 = track(g1, g2)
        gt = stillnet.off_to_pts(OFF[i]).astype(np.float64)
        for k, keep in [("ransac_blind", None), ("ransac_oracle", TRK[i])] + \
                [(f"ransac_gate_{m}", pred_masks[m][i]) for m in pred_masks]:
            r = fit_tracked(pts0, pts1, keep, gt)
            geo[k][0].append(r["err"]); geo[k][1].append(r["ok"])
        if (i + 1) % 512 == 0:
            print(f"  geometric {i+1}/{N} ({time.time()-t0:.0f}s)", flush=True)
    for k, (e, o) in geo.items():
        cols[k] = (np.array(e, float), np.array(o, bool))
    save = {"META": META, "DISP": DISP, "STILLFRAC": TRK.reshape(N, -1).mean(1)}
    for k, (e, o) in cols.items():
        save[k + "__err"] = e
        if o is not None:
            save[k + "__ok"] = o
    np.savez_compressed(out / f"p1v2_eval{tag}.npz", **save)

    def agg(idx):
        r = {"n": int(len(idx)), "true_disp": float(DISP[idx].mean())}
        for k, (e, o) in cols.items():
            if k.endswith("_seedstd"):
                r[k] = float(e[idx].mean())
                continue
            ei = e[idx]
            if o is None:
                r[k] = {"err": float(ei.mean()), "se": float(ei.std() / np.sqrt(len(idx))),
                        "ok_rate": 1.0}
                fb = float(ei.mean())
            else:
                oi = o[idx]
                fb = float(np.where(oi, np.nan_to_num(ei, nan=0.0), DISP[idx]).mean())
                r[k] = {"err_ok": float(np.nanmean(ei[oi])) if oi.any() else None,
                        "ok_rate": float(oi.mean()), "err_fb": fb}
            r[k]["skill"] = 1.0 - fb / max(r["true_disp"], 1e-6)
        return r

    names = ["alpha", "level", "ratio", "deform", "layout"]
    res = {"calib": {"median_step_px": SS.MEDIAN_STEP_PX, "level_scale": SS.LEVEL_SCALE},
           "grid": {"alphas": ALPHAS, "levels": LEVELS, "ratios": RATIOS,
                    "deforms": DEFORMS[1:], "layouts": LAYOUTS, "n_seeds": NSEED},
           "mask_iou_mean": ious, "overall": agg(np.arange(N))}
    for c, name in enumerate(names):
        vals = sorted(set(META[:, c].tolist()))
        res[f"by_{name}"] = {}
        for v in vals:
            res[f"by_{name}"][str(v)] = agg(np.where(META[:, c] == v)[0])
    res["by_alpha_level"] = {}
    for a in range(len(ALPHAS)):
        res["by_alpha_level"][str(ALPHAS[a])] = {
            str(l): agg(np.where((META[:, 0] == a) & (META[:, 1] == l))[0]) for l in LEVELS}
    (out / f"p1v2_results{tag}.json").write_text(json.dumps(res, indent=1))
    # compact report
    def cell(k, r):
        if k in r and isinstance(r[k], dict) and "err_fb" in r[k]:
            return f"{r[k]['err_fb']:5.2f} (ok {r[k]['ok_rate']:.2f})"
        if k in r and isinstance(r[k], dict):
            return f"{r[k]['err']:5.2f}        "
        return "  -  "
    keys = ["identity", "ransac_blind", "ransac_oracle"] + [f"ransac_gate_{k}" for k in pred_masks] + \
        [f"learned_{v}" for v in variants if f"learned_{v}" in cols]
    print("\nmean corner error in px with fallback to identity (ok rate)")
    print(f"{'alpha':>6} {'true':>5} | " + " | ".join(f"{k[:18]:>18}" for k in keys))
    for a, r in res["by_alpha"].items():
        print(f"{a:>6} {r['true_disp']:5.2f} | " + " | ".join(f"{cell(k, r):>18}" for k in keys))
    print(f"{'all':>6} {res['overall']['true_disp']:5.2f} | " +
          " | ".join(f"{cell(k, res['overall']):>18}" for k in keys))
    print("mask IoU:", {k: round(v, 3) for k, v in ious.items()})
    print(f"wrote {out}/p1v2_results.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "grid":
        stage_grid(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
                   float(sys.argv[5]) if len(sys.argv) > 5 else 0.0,
                   sys.argv[6] if len(sys.argv) > 6 else "")
    elif st == "train":
        stage_train(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5],
                    int(sys.argv[6]), int(sys.argv[7]) if len(sys.argv) > 7 else 6000)
    elif st == "eval":
        stage_eval(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
                   sys.argv[5].split(","), [int(x) for x in sys.argv[6].split(",")],
                   sys.argv[7] if len(sys.argv) > 7 else "")
    else:
        sys.exit(__doc__)
