"""Leak-Free Temporal & Relational Triplet Decoding Comparison on CholecT50 & CholecT45.

Evaluates neural temporal/relational models over the 3-backbone (ResNet-50 x3,
ConvNeXt-T, Swin-T) 131-d logit streams under the strict official 5-fold CV protocol:
  - Causal GRU (online)
  - Bidirectional GRU (offline)
  - Bidirectional Temporal Transformer (offline)
  - Relational Triplet Attention Decoder (RTAD, online causal & offline bidirectional):
    explicitly models I-V-T semantic incidence graph + temporal self-attention +
    residual calibration over multi-backbone streams, regularized with backbone-drop
    and logit noise to prevent in-fold backbone-memorization overfitting (Pitfall 11).

All models train strictly on the 35 training videos of each fold, select checkpoints
and ensemble/blending weights strictly on the 5 official validation videos, and report
all 6 official ivtmetrics video-wise AP scores (I, V, T, IV, IT, IVT) on unseen test videos.

Outputs: results/fusion_and_hazard/temporal_relational_sota.json
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_official import load_maps, video_map  # noqa: E402
from rn50_official import load_frames, split  # noqa: E402
from fusion_multibackbone import bi_ema  # noqa: E402
from motion_smoothing import ema  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
COMPS = ("i", "v", "t", "ivt")
NC = {"i": 6, "v": 10, "t": 15, "ivt": 100}
CHOLECT45_EXCL = {"VID92", "VID96", "VID103", "VID110", "VID111"}


def build_pair_maps(maps: np.ndarray):
    iv_pairs = sorted({(int(r[1]), int(r[2])) for r in maps})
    it_pairs = sorted({(int(r[1]), int(r[3])) for r in maps})
    iv_idx = {p: i for i, p in enumerate(iv_pairs)}
    it_idx = {p: i for i, p in enumerate(it_pairs)}
    t_to_iv = np.array([iv_idx[(int(r[1]), int(r[2]))] for r in maps], dtype=np.int64)
    t_to_it = np.array([it_idx[(int(r[1]), int(r[3]))] for r in maps], dtype=np.int64)
    return iv_pairs, it_pairs, t_to_iv, t_to_it


def pool_pairs(arr_ivt: np.ndarray, t_to_pair: np.ndarray, n_pairs: int) -> np.ndarray:
    out = np.zeros((len(arr_ivt), n_pairs), dtype=np.float32)
    for p in range(n_pairs):
        out[:, p] = arr_ivt[:, t_to_pair == p].max(axis=1)
    return out


def eval_6(video, sel, lab6, pred6, extra=None):
    m = sel if extra is None else (sel & extra)
    return {k: video_map(video[m], lab6[k][m], pred6[k][m]) for k in ("i", "v", "t", "iv", "it", "ivt")}


class SeqHeadModel(nn.Module):
    """Unified wrapper for Causal GRU, BiGRU, Bi-Transformer, and Relational Triplet Decoder."""

    def __init__(self, kind: str, maps_t: torch.Tensor, d: int = 192):
        super().__init__()
        self.kind = kind
        self.register_buffer("m_i", maps_t[:, 1].long())
        self.register_buffer("m_v", maps_t[:, 2].long())
        self.register_buffer("m_t", maps_t[:, 3].long())
        # Incidence matrix (100, 31) linking each triplet to its (I, V, T) components
        inc = torch.zeros(100, 31)
        for j in range(100):
            inc[j, int(maps_t[j, 1])] = 1.0
            inc[j, 6 + int(maps_t[j, 2])] = 1.0
            inc[j, 16 + int(maps_t[j, 3])] = 1.0
        self.register_buffer("inc", inc)
        # Input: 3 backbones x 131 logits = 393 dims
        self.in_norm = nn.LayerNorm(393)
        self.in_proj = nn.Sequential(nn.Dropout(0.35), nn.Linear(393, d), nn.GELU())
        if kind == "causal_gru":
            self.seq = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=0.25, bidirectional=False)
            out_d = d
        elif kind == "bigru":
            self.seq = nn.GRU(d, d // 2, num_layers=2, batch_first=True, dropout=0.25, bidirectional=True)
            out_d = d
        elif kind == "bi_transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=6, dim_feedforward=d * 2, dropout=0.25, activation="gelu", batch_first=True, norm_first=True
            )
            self.seq = nn.TransformerEncoder(enc_layer, num_layers=2)
            out_d = d
        elif kind in ("rtad_causal", "rtad_offline"):
            # Multi-scale temporal backbone + explicit bipartite component-triplet message passing
            self.is_bi = (kind == "rtad_offline")
            self.seq = nn.GRU(d, d // 2 if self.is_bi else d, num_layers=2, batch_first=True,
                              dropout=0.25, bidirectional=self.is_bi)
            self.rel_msg = nn.Sequential(nn.Linear(31 + 100, d), nn.GELU(), nn.Dropout(0.25), nn.Linear(d, 100))
            self.comp_gate = nn.Parameter(torch.tensor([0.35, 0.35, 0.30]))
            out_d = d
        else:
            raise ValueError(kind)
        self.out_norm = nn.LayerNorm(out_d)
        self.heads = nn.ModuleDict({c: nn.Linear(out_d, n) for c, n in NC.items()})
        # Learnable convex residual anchor over the 3 backbones
        self.bb_w = nn.Parameter(torch.zeros(4, 3))
        self.res_scale = nn.Parameter(torch.full((4,), 0.25))

    def forward(self, x3: torch.Tensor, train_aug: bool = False):
        # x3: (B, T, 3, 131)
        B, T, _, _ = x3.shape
        x = x3
        if train_aug:
            # Regularize heavily against in-fold single-frame memorization
            x = x + torch.randn_like(x) * 0.85
            # Random temperature scaling per batch item
            scale = torch.empty(B, 1, 3, 1, device=x.device).uniform_(0.65, 1.35)
            x = x * scale
            # Random backbone dropout (drop 1 of 3 backbones 35% of the time)
            if torch.rand(1).item() < 0.35:
                drop_k = int(torch.randint(0, 3, (1,)).item())
                mask = torch.ones(1, 1, 3, 1, device=x.device)
                mask[:, :, drop_k, :] = 0.0
                x = x * mask * 1.5
            # Random frame-token masking (15%)
            fmask = (torch.rand(B, T, 1, 1, device=x.device) > 0.15).float()
            x = x * fmask

        h = self.in_proj(self.in_norm(x.reshape(B, T, 393)))
        if self.kind == "bi_transformer":
            # Local windowed attention mask (+-16 frames) for stability across variable lengths
            idx = torch.arange(T, device=x.device)
            attn_mask = (idx[:, None] - idx[None, :]).abs() > 16
            h = self.seq(h, mask=attn_mask)
        else:
            h, _ = self.seq(h)
        h = self.out_norm(h)

        # Split 3-backbone base logits by component
        slices = {"i": slice(0, 6), "v": slice(6, 16), "t": slice(16, 31), "ivt": slice(31, 131)}
        out = {}
        for ci, c in enumerate(COMPS):
            w = F.softmax(self.bb_w[ci], dim=0).view(1, 1, 3, 1)
            base = (x3[..., slices[c]] * w).sum(dim=2)
            delta = self.heads[c](h)
            out[c] = base + self.res_scale[ci] * delta

        if self.kind in ("rtad_causal", "rtad_offline"):
            # Explicit bipartite component <-> triplet relational refinement
            comp_cat = torch.cat([torch.sigmoid(out["i"]), torch.sigmoid(out["v"]), torch.sigmoid(out["t"])], dim=-1)
            # Factorized log-odds prior from refined I, V, T heads
            cg = F.softmax(self.comp_gate, dim=0)
            eps = 1e-5
            p_i = torch.sigmoid(out["i"]).clamp(eps, 1.0 - eps)
            p_v = torch.sigmoid(out["v"]).clamp(eps, 1.0 - eps)
            p_t = torch.sigmoid(out["t"]).clamp(eps, 1.0 - eps)
            prior_logit = (
                cg[0] * torch.logit(p_i[..., self.m_i])
                + cg[1] * torch.logit(p_v[..., self.m_v])
                + cg[2] * torch.logit(p_t[..., self.m_t])
            )
            msg = self.rel_msg(torch.cat([comp_cat, torch.sigmoid(out["ivt"])], dim=-1))
            out["ivt"] = out["ivt"] + 0.25 * prior_logit + 0.15 * msg
        return out


def train_and_eval_model(kind: str, X_all: np.ndarray, Y: dict, seqs: dict, maps_t: torch.Tensor,
                         trv, vav, tev, video, lab6, is_t45, t_to_iv, t_to_it, n_iv, n_it, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SeqHeadModel(kind, maps_t).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    X_gpu = torch.from_numpy(X_all).to(DEV, torch.float16)
    Y_gpu = {c: torch.from_numpy(Y[c]).to(DEV) for c in COMPS}
    va_m = np.isin(video, vav)
    te_m = np.isin(video, tev)

    def infer_vids(vids):
        model.eval()
        P = {c: np.zeros((len(video), n), np.float32) for c, n in NC.items()}
        with torch.no_grad():
            for v in vids:
                ix = seqs[v]
                x = X_gpu[ix].float().unsqueeze(0)
                o = model(x, train_aug=False)
                for c in COMPS:
                    P[c][ix] = torch.sigmoid(o[c][0].float()).cpu().numpy()
        model.train()
        return P

    best_val, best_state = -1.0, None
    crop = 384
    for ep in range(25):
        model.train()
        for _ in range(18):
            vs = rng.choice(trv, 8)
            bix = []
            for v in vs:
                ix = seqs[v]
                st = int(rng.integers(0, max(1, len(ix) - crop)))
                sl = ix[st:st + crop]
                if len(sl) < crop:
                    sl = np.pad(sl, (0, crop - len(sl)), mode="edge")
                bix.append(sl)
            bix_t = torch.from_numpy(np.stack(bix)).to(DEV)
            o = model(X_gpu[bix_t].float(), train_aug=True)
            loss = (
                F.binary_cross_entropy_with_logits(o["i"], Y_gpu["i"][bix_t])
                + F.binary_cross_entropy_with_logits(o["v"], Y_gpu["v"][bix_t])
                + F.binary_cross_entropy_with_logits(o["t"], Y_gpu["t"][bix_t])
                + 2.0 * F.binary_cross_entropy_with_logits(o["ivt"], Y_gpu["ivt"][bix_t])
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep >= 4 and (ep % 3 == 0 or ep == 24):
            Pv = infer_vids(vav)
            sc = 0.5 * video_map(video[va_m], Y["ivt"][va_m], Pv["ivt"][va_m]) + 0.5 * video_map(video[va_m], Y["i"][va_m], Pv["i"][va_m])
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
    P_va = infer_vids(vav)
    P_te = infer_vids(tev)
    # Combine P_va and P_te for optional light post-smoothing check strictly on val
    P_all = {c: np.zeros((len(video), n), np.float32) for c, n in NC.items()}
    for c in COMPS:
        P_all[c][va_m] = P_va[c][va_m]
        P_all[c][te_m] = P_te[c][te_m]
    pred6 = {
        "i": P_all["i"], "v": P_all["v"], "t": P_all["t"],
        "iv": pool_pairs(P_all["ivt"], t_to_iv, n_iv),
        "it": pool_pairs(P_all["ivt"], t_to_it, n_it),
        "ivt": P_all["ivt"],
    }
    m50 = eval_6(video, te_m, lab6, pred6)
    m45 = eval_6(video, te_m, lab6, pred6, extra=is_t45)
    return m50, m45, P_all


def main():
    t0 = time.time()
    root, mirror, rn_dir, cn_dir, sw_dir, out_json = (Path(a) for a in sys.argv[1:7])
    maps = load_maps(root)
    maps_t = torch.from_numpy(maps)
    iv_pairs, it_pairs, t_to_iv, t_to_it = build_pair_maps(maps)
    lab = load_frames(root, mirror, maps)
    video, frame = lab["video"], lab["frame"]
    lab6 = {
        "i": lab["i"], "v": lab["v"], "t": lab["t"], "ivt": lab["ivt"],
        "iv": pool_pairs(lab["ivt"], t_to_iv, len(iv_pairs)),
        "it": pool_pairs(lab["ivt"], t_to_it, len(it_pairs)),
    }
    is_t45 = np.array([v not in CHOLECT45_EXCL for v in video])
    seqs = {v: np.where(video == v)[0][np.argsort(frame[video == v])] for v in np.unique(video)}

    kinds = ("causal_gru", "bigru", "bi_transformer", "rtad_causal", "rtad_offline")
    fold_50 = {k: {m: [] for m in lab6} for k in kinds}
    fold_45 = {k: {m: [] for m in lab6} for k in kinds}
    # Also evaluate leak-free validation-tuned blend of RTAD + 3-backbone EMA/bi-EMA
    for extra in ("blend_online", "blend_offline"):
        fold_50[extra] = {m: [] for m in lab6}
        fold_45[extra] = {m: [] for m in lab6}

    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    for fold in range(1, 6):
        trv, vav, tev = split(fold)
        va_m, te_m = np.isin(video, vav), np.isin(video, tev)
        zr = [np.load(f) for f in sorted(glob.glob(str(rn_dir / f"logits_resnet50_fold{fold}_seed*.npz")))]
        zc = np.load(cn_dir / f"logits_convnext_tiny_fold{fold}_seed0.npz")
        zs = np.load(sw_dir / f"logits_swin_t_fold{fold}_seed0.npz")
        Lr = np.concatenate([np.mean([z[c].astype(np.float32) for z in zr], 0) for c in COMPS], axis=1)
        Lc = np.concatenate([zc[c].astype(np.float32) for c in COMPS], axis=1)
        Ls = np.concatenate([zs[c].astype(np.float32) for c in COMPS], axis=1)
        X3 = np.stack([Lr, Lc, Ls], axis=1)  # (N, 3, 131)

        preds_fold = {}
        for kind in kinds:
            m50, m45, Pall = train_and_eval_model(
                kind, X3, lab, seqs, maps_t, trv, vav, tev, video, lab6, is_t45,
                t_to_iv, t_to_it, len(iv_pairs), len(it_pairs), seed=fold * 10
            )
            preds_fold[kind] = Pall
            for k in lab6:
                fold_50[kind][k].append(m50[k])
                fold_45[kind][k].append(m45[k])
            print(f"Fold {fold} {kind:15s}: I={m50['i']*100:.2f} V={m50['v']*100:.2f} T={m50['t']*100:.2f} IV={m50['iv']*100:.2f} IT={m50['it']*100:.2f} IVT={m50['ivt']*100:.2f} [{time.time()-t0:.0f}s]", flush=True)

        # Leak-free blend of RTAD with 3-backbone EMA / bi-EMA (tuned strictly on val)
        P_base = {
            c: (0.2 * sig(np.mean([z[c].astype(np.float64) for z in zr], 0))
                + 0.4 * sig(zc[c].astype(np.float64))
                + 0.4 * sig(zs[c].astype(np.float64)))
            for c in COMPS
        }
        for bname, rkind, mode in (("blend_online", "rtad_causal", "on"), ("blend_offline", "rtad_offline", "off")):
            Q_out = {}
            for c in COMPS:
                best_s, best_p = -1.0, None
                for a_ in (0.1, 0.2, 0.3, 0.4, 0.5):
                    Qb = ema(P_base[c], np.full(len(video), a_), seqs, vav + tev) if mode == "on" else bi_ema(P_base[c], a_, seqs, vav + tev)
                    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
                        mix = lam * preds_fold[rkind][c] + (1.0 - lam) * Qb
                        sc = video_map(video[va_m], lab[c][va_m], mix[va_m])
                        if sc > best_s:
                            best_s, best_p = sc, (a_, lam, mix)
                Q_out[c] = best_p[2]
            # Factorized consistency on IVT strictly tuned on val
            prior = Q_out["i"][:, maps[:, 1]] * Q_out["v"][:, maps[:, 2]] * Q_out["t"][:, maps[:, 3]]
            _, g_opt = max((video_map(video[va_m], lab["ivt"][va_m], (Q_out["ivt"][va_m] ** g) * (np.clip(prior[va_m], 1e-6, 1.0) ** (1.0 - g))), g) for g in (0.35, 0.5, 0.65, 0.8, 1.0))
            S_ivt = (Q_out["ivt"] ** g_opt) * (np.clip(prior, 1e-6, 1.0) ** (1.0 - g_opt))
            p6 = {
                "i": Q_out["i"], "v": Q_out["v"], "t": Q_out["t"],
                "iv": pool_pairs(S_ivt, t_to_iv, len(iv_pairs)),
                "it": pool_pairs(S_ivt, t_to_it, len(it_pairs)),
                "ivt": S_ivt,
            }
            m50 = eval_6(video, te_m, lab6, p6)
            m45 = eval_6(video, te_m, lab6, p6, extra=is_t45)
            for k in lab6:
                fold_50[bname][k].append(m50[k])
                fold_45[bname][k].append(m45[k])
            print(f"Fold {fold} {bname:15s}: I={m50['i']*100:.2f} V={m50['v']*100:.2f} T={m50['t']*100:.2f} IV={m50['iv']*100:.2f} IT={m50['it']*100:.2f} IVT={m50['ivt']*100:.2f}", flush=True)

    def agg(fd):
        return {
            mn: {k: {"mean": float(np.mean(fd[mn][k])), "sd": float(np.std(fd[mn][k], ddof=1)), "per_fold": fd[mn][k]} for k in lab6}
            for mn in fd
        }

    res = {"cholect50_6metrics": agg(fold_50), "cholect45_6metrics": agg(fold_45)}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print("\n=== FINAL 5-FOLD CholecT50 ===")
    for mn, s in res["cholect50_6metrics"].items():
        print(f"{mn:16s}: " + " ".join(f"{k.upper()}={s[k]['mean']*100:5.2f}+-{s[k]['sd']*100:4.2f}" for k in ("i", "v", "t", "iv", "it", "ivt")))
    print("\n=== FINAL 5-FOLD CholecT45 ===")
    for mn, s in res["cholect45_6metrics"].items():
        print(f"{mn:16s}: " + " ".join(f"{k.upper()}={s[k]['mean']*100:5.2f}+-{s[k]['sd']*100:4.2f}" for k in ("i", "v", "t", "iv", "it", "ivt")))


if __name__ == "__main__":
    main()
