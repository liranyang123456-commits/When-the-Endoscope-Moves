"""Causal temporal fusion of appearance, scene motion and camera ego-motion.

Question (pre-specified): once recognition aggregates over time --- where the
camera moves the view between the frames being fused --- does an explicit
ego-motion stream, or camera-compensated motion, improve online triplet
recognition on CholecT50 under the official protocol?

Inputs per fold (from rn50_official.py): pooled per-frame backbone features of
the selected checkpoint (feats_<bb>_fold<k>_seed<s>.npy, all frames), and
per-pair motion streams keyed by (video, 1-based frame) of the CURRENT frame:
  raw16 / comp_dense16 / comp_pred16   global pooled flow as observed / minus
                     the dense-fit camera warp / minus the learned warp
                     (results/probes_v2/feats.npz)
  flow84             6x6 grid flow + magnitude histogram + quantiles
                     (data/raw/cholect50_hf/flow_features.npz)
  ego                camera descriptor of the dense fit and the flow field
                     (Stage-A v2 ego_metrics_v2.csv: displacement, rotation,
                     zoom, coherent shares, flow quantiles, residual, static
                     share, view fraction)
Frames without a previous annotated frame get zeros and a missing flag.

Variants (streams concatenated to the 2048-d appearance feature). Comparisons
are dimension-matched: compensation is judged against raw16 (same 16-d
pooling, camera warp not removed); every camera stream has a shuffled twin
(rows permuted within each video, fixed seed: same dimension and marginal
distribution, no frame-to-frame correspondence).
  app              appearance only
  app+raw16        + raw16 (matched control for the two compensations)
  app+comp         + comp_dense16 (geometric camera compensation)
  app+comppred     + comp_pred16 (learned camera compensation)
  app+flow84       + flow84 (6x6 grid flow; richer motion)
  app+cam          + camera-warp parameters only (dense and loose fit:
                   displacement, mean displacement, rotation, zoom; 8-d)
  app+cam_shuf     matched null for app+cam
  app+ego          + full ego descriptor (camera warp + coherent shares +
                   global flow statistics; 19-d)
  app+ego_shuf     matched null for app+ego
  app+flow84+ego   motion and camera together (let the model decouple)
  cam / ego / flow84   one stream alone (how much action signal it carries)
Model: causal dilated TCN (6 layers, kernel 3, dilations 1..32, receptive
field 127 s at 1 fps), streams projected and summed (early fusion), heads
I/V/T/IVT at every step; trained on random 512-step crops of the training
videos; epoch chosen on the validation videos of rn50_official.split();
metric = ivtmetrics video-wise AP. Seeds are paired across variants.

Usage:
  python temporal_fusion.py <cholect50_root> <official_dir> <out_dir> [folds=1,2,3,4,5] [seeds=0,1,2] [variants=all]
Env BACKBONE (resnet50), FSEED (backbone seed, 0), EPOCHS (40),
    MOTION (farneback | raft: motion streams from results/cholect50_stageA_raft).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import classwise, video_map  # noqa: E402
from rn50_official import NC, split  # noqa: E402

DEV = "cuda"
EGO_COLS = ["d_disp", "d_mdisp", "d_rot", "d_zoom", "d_share1", "d_share2", "d_share3", "d_inl",
            "L_disp", "L_mdisp", "L_rot", "L_zoom", "L_inl", "flow_med", "flow_p25", "flow_p90",
            "res_med", "static_share", "valid_frac"]
CAM_COLS = ["d_disp", "d_mdisp", "d_rot", "d_zoom", "L_disp", "L_mdisp", "L_rot", "L_zoom"]
VARIANTS = {"app": ("app",), "app+raw16": ("app", "raw16"), "app+comp": ("app", "comp16"),
            "app+comppred": ("app", "comppred16"), "app+flow84": ("app", "flow84"),
            "app+cam": ("app", "cam"), "app+cam_shuf": ("app", "cam_shuf"),
            "app+ego": ("app", "ego"), "app+ego_shuf": ("app", "ego_shuf"),
            "app+flow84+ego": ("app", "flow84", "ego"),
            "app+compgrid": ("app", "compgrid84"),       # RAFT only: grid descriptor of the residual flow
            "app+gated": ("app", "gated16"),             # RAFT only: comp16 where the warp is the camera, else raw16
            # FiLM motion gate (pre-specified 2026-12-16, PLAN_v3.md 4.9): the Stage-A motion descriptors scale
            # and shift the appearance projection per frame (h = W x (1 + g) + b); control: motion permuted in video
            "app+gate": ("app", "gate"), "app+gate_shuf": ("app", "gate_shuf"),
            # post hoc (2026-12-16 01:05, after the Farneback run showed raw16_vs_app > 0 for instruments): the same
            # streams permuted within each video, to tell motion information from a non-specific extra input
            "app+raw16_shuf": ("app", "raw16_shuf"), "app+comp_shuf": ("app", "comp16_shuf"),
            "app+compgrid_shuf": ("app", "compgrid84_shuf"),
            "cam": ("cam",), "ego": ("ego",), "flow84": ("flow84",)}
SHUF_SEED = 12345
# Pre-specified 2026-12-15 23:30, before any RAFT temporal result: on StereoMIS (stereomis_gt1s.py,
# kinematics time-aligned) the warp fitted between frames 1 s apart removes camera motion only when
# the observed RAFT median motion is >= 50 px (dense-fit skill 0.43 [0.14, 0.61] at 50-80 px,
# 0.71 at > 80 px; <= 0 below 50 px). gated16 subtracts the warp only there.
GATE_PX = float(os.environ.get("GATE_PX", 50.0))
# validation metric for checkpoint selection: v (verbs, default, as pre-specified for the triplet study)
# or i (instrument presence: the primary task since 2026-12-16)
VAL_KEY = os.environ.get("VAL_KEY", "v")
CROP, BSZ = 512, 8
D = int(os.environ.get("TCN_D", 256))
P_IN = float(os.environ.get("P_IN", 0.5))
# APP_SOURCE=oof_logits (2026-12-16): the appearance stream is the single-frame logits (i, v, t, ivt; 131-d) of the
# backbone that did NOT train on that video (each video is in exactly one official test fold). Backbone features of
# the training videos come from a model fit on them, are near-separable, and teach the temporal model to ignore
# temporal context and motion; out-of-fold logits have test-like errors on every video.
# EXPLORATORY ONLY: the backbones of the other folds j != k, whose test logits feed the fold-k training videos, were
# themselves trained on data that include the fold-k test videos (no nested CV). Test inputs are clean (backbone k),
# but the training inputs carry indirect exposure to fold-k labels; report as exploratory, never as a main result.
APP_SOURCE = os.environ.get("APP_SOURCE", "feats")


def key_index(video, frame):
    return pd.MultiIndex.from_arrays([np.asarray(video).astype(str), np.asarray(frame).astype(int)])


def load_streams(root: Path, base: Path, video, frame):
    """All motion streams aligned to the frame index; returns dict name -> (N, d) float32 + flag."""
    idx = key_index(video, frame)
    out = {}
    if os.environ.get("MOTION", "farneback") == "raft":
        return load_streams_raft(base, idx)
    pf = np.load(base / "results/probes_v2/feats.npz")
    pix = key_index(pf["video"], pf["frame"]).get_indexer(idx)
    ok = pix >= 0
    for name, k in (("raw16", "raw16"), ("comp16", "comp_dense16"), ("comppred16", "comp_pred16")):
        a = np.zeros((len(idx), 16), np.float32)
        a[ok] = pf[k][pix[ok]]
        out[name] = a
    ff = np.load(base / "data/raw/cholect50_hf/flow_features.npz")
    fix = key_index(ff["video"], ff["frame"]).get_indexer(idx)
    a = np.zeros((len(idx), 84), np.float32)
    a[fix >= 0] = ff["X"][fix[fix >= 0]]
    out["flow84"] = a
    eg = pd.read_csv(base / "results/cholect50_stageA_v2/ego_metrics_v2.csv")
    eix = key_index(eg["video"], eg["frame"]).get_indexer(idx)
    E = eg[EGO_COLS].to_numpy(np.float32)
    a = np.zeros((len(idx), len(EGO_COLS)), np.float32)
    a[eix >= 0] = np.nan_to_num(E[eix[eix >= 0]], nan=0.0, posinf=0.0, neginf=0.0)
    out["ego"] = a
    C = eg[CAM_COLS].to_numpy(np.float32)
    c = np.zeros((len(idx), len(CAM_COLS)), np.float32)
    c[eix >= 0] = np.nan_to_num(C[eix[eix >= 0]], nan=0.0, posinf=0.0, neginf=0.0)
    out["cam"] = c
    out["_flag"] = np.stack([ok, fix >= 0, eix >= 0], 1).astype(np.float32)
    print(f"streams: probes {ok.mean():.3f}, flow84 {(fix>=0).mean():.3f}, ego {(eix>=0).mean():.3f} of frames", flush=True)
    return out


def load_streams_raft(base: Path, idx):
    """Same stream names, from the RAFT Stage A (stageA_raft.py): raw16 / comp16 pooled RAFT
    flow and its residual after the global warp, flow84 = 6x6 grid descriptor, compgrid84 =
    its residual version, ego / cam = the same Stage-A columns computed from RAFT flow.
    comppred16 (learned warp) has no RAFT counterpart and is filled with raw16."""
    out = {}
    z = np.load(base / "results/cholect50_stageA_raft/raft_feats.npz")
    zi = key_index(z["video"], z["frame"]).get_indexer(idx)
    ok = zi >= 0
    for name, k, dim in (("raw16", "raw16", 16), ("comp16", "comp16", 16), ("flow84", "grid84", 84),
                         ("compgrid84", "gridc84", 84)):
        a = np.zeros((len(idx), dim), np.float32)
        a[ok] = np.nan_to_num(z[k][zi[ok]], nan=0.0, posinf=0.0, neginf=0.0)
        out[name] = a
    out["comppred16"] = out["raw16"].copy()
    eg = pd.read_csv(base / "results/cholect50_stageA_raft/ego_metrics_raft.csv")
    eix = key_index(eg["video"], eg["frame"]).get_indexer(idx)
    fm = np.zeros(len(idx), np.float32)
    fm[eix >= 0] = np.nan_to_num(eg["flow_med"].to_numpy(np.float32)[eix[eix >= 0]], nan=0.0)
    gate = fm >= GATE_PX
    out["gated16"] = np.where(gate[:, None], out["comp16"], out["raw16"]).astype(np.float32)
    print(f"gated16: warp subtracted on {gate.mean():.3f} of frames (RAFT flow_med >= {GATE_PX:g} px)", flush=True)
    for name, cols in (("ego", EGO_COLS), ("cam", CAM_COLS)):
        E = eg[cols].to_numpy(np.float32)
        a = np.zeros((len(idx), len(cols)), np.float32)
        a[eix >= 0] = np.nan_to_num(E[eix[eix >= 0]], nan=0.0, posinf=0.0, neginf=0.0)
        out[name] = a
    out["_flag"] = np.stack([ok, ok, eix >= 0], 1).astype(np.float32)
    print(f"RAFT streams: feats {ok.mean():.3f}, ego {(eix >= 0).mean():.3f} of frames", flush=True)
    return out


class CausalTCN(nn.Module):
    def __init__(self, dims: dict, d=D, layers=6, k=3, p_in=P_IN, p=0.2):
        super().__init__()
        self.gate_name = next((n for n in dims if n in ("gate", "gate_shuf")), None)   # not "gated16" (additive)
        self.proj = nn.ModuleDict({n: nn.Sequential(nn.Dropout(p_in if n == "app" else 0.1), nn.Linear(di, d))
                                   for n, di in dims.items() if n != self.gate_name})
        if self.gate_name:
            self.film = nn.Sequential(nn.Linear(dims[self.gate_name], 64), nn.GELU(), nn.Linear(64, 2 * d))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)              # starts as the identity: h = W x
        self.convs = nn.ModuleList([nn.Conv1d(d, d, k, dilation=2 ** l) for l in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.k, self.drop = k, nn.Dropout(p)
        self.heads = nn.ModuleDict({c: nn.Linear(d, n) for c, n in NC.items()})

    def forward(self, xs: dict):                       # each (B, T, d_i)
        h = sum(self.proj[n](x) for n, x in xs.items() if n != self.gate_name)
        if self.gate_name:
            g, b = self.film(xs[self.gate_name]).chunk(2, dim=-1)
            h = h * (1 + g) + b
        for conv, ln in zip(self.convs, self.norms):
            z = h.transpose(1, 2)
            z = F.pad(z, ((self.k - 1) * conv.dilation[0], 0))
            h = ln(h + self.drop(F.gelu(conv(z).transpose(1, 2))))
        return {c: hd(h) for c, hd in self.heads.items()}


def evaluate(model, seqs, streams, sel_vids, Y, video):
    model.eval()
    P = {c: np.zeros((len(video), n), np.float32) for c, n in NC.items()}
    with torch.no_grad():
        for v in sel_vids:
            ix = seqs[v]
            xs = {n: torch.from_numpy(streams[n][ix][None]).to(DEV, torch.float16).float() for n in streams}
            o = model(xs)
            for c in NC:
                P[c][ix] = torch.sigmoid(o[c][0].float()).cpu().numpy()
    model.train()
    sel = np.isin(video, sel_vids)
    return {c: video_map(video[sel], Y[c][sel], P[c][sel]) for c in NC}, P


def main():
    root, odir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    folds = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1,2,3,4,5").split(",")]
    seeds = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0,1,2").split(",")]
    vnames = list(VARIANTS) if len(sys.argv) <= 6 or sys.argv[6] == "all" else sys.argv[6].split(",")
    bb, fseed = os.environ.get("BACKBONE", "resnet50"), int(os.environ.get("FSEED", "0"))
    epochs = int(os.environ.get("EPOCHS", "40"))
    base = Path("/data/egomotion")
    out.mkdir(parents=True, exist_ok=True)
    fi = np.load(odir / "frame_index.npz")
    video, frame = fi["video"].astype(str), fi["frame"].astype(int)
    streams_all = load_streams(root, base, video, frame)
    from rn50_official import load_frames
    from eval_official import load_maps
    labels = load_frames(root, Path("/data/egomotion/data/raw/cholect50_hf"), load_maps(root))
    assert (labels["video"] == video).all() and (labels["frame"] == frame).all()
    Y = {c: labels[c] for c in NC}
    seqs = {}
    for v in np.unique(video):
        ix = np.where(video == v)[0]
        seqs[v] = ix[np.argsort(frame[ix])]
    res_file = out / "results.json"
    res = json.loads(res_file.read_text()) if res_file.exists() else {}
    oof = None
    if APP_SOURCE == "oof_logits":
        oof, have = np.zeros((len(video), sum(NC.values())), np.float32), np.zeros(len(video), bool)
        for j in range(1, 6):
            z = np.load(odir / f"logits_{bb}_fold{j}_seed{fseed}.npz")
            assert (z["video"].astype(str) == video).all() and (z["frame"].astype(int) == frame).all()
            tj = np.isin(video, split(j)[2])
            oof[tj] = np.concatenate([z[c][tj].astype(np.float32) for c in NC], 1)
            have |= tj
        assert have.all(), "out-of-fold logits missing for some videos"
        print(f"app = out-of-fold logits ({oof.shape[1]}-d), backbone seed {fseed}", flush=True)
    for k in folds:
        trv, vav, tev = split(k)
        trm = np.isin(video, trv)
        if oof is not None:
            st = {"app": oof.copy()}
        else:
            app = np.load(odir / f"feats_{bb}_fold{k}_seed{fseed}.npy", mmap_mode="r")
            st = {"app": np.asarray(app, dtype=np.float32)}
        for n in [n for n in ("raw16", "flow84", "comp16", "comppred16", "ego", "cam", "compgrid84", "gated16")
                  if n in streams_all]:
            a = streams_all[n]
            mu, sd = a[trm].mean(0), a[trm].std(0) + 1e-6
            st[n] = np.concatenate([(a - mu) / sd, streams_all["_flag"]], 1).astype(np.float32)
        srng = np.random.default_rng(SHUF_SEED)
        for n in ("cam", "ego"):
            sh = st[n].copy()
            for v, ix in seqs.items():
                sh[ix] = st[n][ix[srng.permutation(len(ix))]]
            st[n + "_shuf"] = sh
        st["gate"], st["gate_shuf"] = st["ego"], st["ego_shuf"]
        prng = np.random.default_rng(SHUF_SEED + 1)          # separate stream: cam/ego shuffles stay as before
        for n in ("raw16", "comp16", "compgrid84"):
            if n in st:
                sh = st[n].copy()
                for v, ix in seqs.items():
                    sh[ix] = st[n][ix[prng.permutation(len(ix))]]
                st[n + "_shuf"] = sh
        mu, sd = st["app"][trm].mean(0), st["app"][trm].std(0) + 1e-6
        st["app"] = ((st["app"] - mu) / sd).astype(np.float32)
        lg = np.load(odir / f"logits_{bb}_fold{k}_seed{fseed}.npz")
        tem = np.isin(video, tev)
        single = {c: video_map(video[tem], Y[c][tem], 1 / (1 + np.exp(-lg[c][tem].astype(np.float32)))) for c in NC}
        res.setdefault(f"fold{k}", {})["single_frame"] = single
        print(f"\n=== fold{k}: single-frame test {single}", flush=True)
        for vn in vnames:
            for s in seeds:
                key = f"{vn}/seed{s}"
                if key in res[f"fold{k}"]:
                    continue
                torch.manual_seed(s); rng = np.random.default_rng(s)
                use = {n: st[n] for n in VARIANTS[vn]}
                model = CausalTCN({n: a.shape[1] for n, a in use.items()}).to(DEV)
                opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
                Yt = {c: torch.from_numpy(Y[c]).to(DEV) for c in NC}
                gpu = {n: torch.from_numpy(a).to(DEV, torch.float16) for n, a in use.items()}
                best, hist, t0 = -1, [], time.time()
                n_frames = int(trm.sum())
                steps = max(1, n_frames // (CROP * BSZ)) * 4
                for ep in range(epochs):
                    for _ in range(steps):
                        vs = rng.choice(trv, BSZ)
                        bix = []
                        for v in vs:
                            ix = seqs[v]
                            a = rng.integers(0, max(1, len(ix) - CROP))
                            sl = ix[a:a + CROP]
                            bix.append(np.pad(sl, (0, CROP - len(sl)), mode="edge"))
                        bix = torch.from_numpy(np.stack(bix)).to(DEV)
                        o = model({n: g[bix].float() for n, g in gpu.items()})
                        loss = sum(F.binary_cross_entropy_with_logits(o[c], Yt[c][bix]) for c in NC)
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                    if ep % 4 == 3 or ep == epochs - 1:
                        mv, _ = evaluate(model, seqs, use, vav, Y, video)
                        if mv[VAL_KEY] > best:               # checkpoint selected on validation only
                            best = mv[VAL_KEY]
                            state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
                            best_ep = ep
                        hist.append({"epoch": ep, "val": mv})
                model.load_state_dict(state)
                mt, P = evaluate(model, seqs, use, tev, Y, video)
                np.savez_compressed(out / f"pred_fold{k}_{vn.replace('+', '_')}_seed{s}.npz",
                                    idx=np.where(tem)[0], **{c: P[c][tem].astype(np.float16) for c in NC})
                res[f"fold{k}"][key] = {"test": mt, "selected_epoch": best_ep, "hist": hist}
                tmp = res_file.with_suffix(".tmp"); tmp.write_text(json.dumps(res, indent=1)); tmp.replace(res_file)
                print(f"  {key:22s} test i {mt['i']:.4f} v {mt['v']:.4f} t {mt['t']:.4f} ivt {mt['ivt']:.4f} "
                      f"(ep{best_ep}, {time.time()-t0:.0f}s)", flush=True)
                del model, opt, gpu
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
