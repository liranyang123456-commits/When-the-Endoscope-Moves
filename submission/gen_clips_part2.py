"""Generate dynamic sequence clips 05-09 with unified light-academic palette and zero box/text overlaps."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from clip_utils import (
    ACC, ACC_MID, ACC_SOFT, BG_SOFT, BLUE, BLUE_LIGHT, BORDER, CH, CW, FPS,
    GRAY_LINE, GRID, INK, MUTED, RED, RED_BG, SLATE_DARK, WHITE, MP4Writer,
    draw_badge, draw_card, draw_text_fit, get_font,
)


def _motion_blur_img(rgb: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1:
        return rgb.copy()
    k = max(3, int(ksize) | 1)
    kern = np.zeros((k, k), dtype=np.float32)
    cv2.line(kern, (0, k // 3), (k - 1, k - 1 - k // 3), 1.0, 1)
    kern /= max(float(kern.sum()), 1e-6)
    return cv2.filter2D(rgb, -1, kern)


def gen_clip05(duration_s: float):
    """Clip 05: Cross-architecture Q1->Q5 recognition drop, per-instrument vulnerability, and live blur sweep (E5-E6)."""
    n_out = max(75, int(round(duration_s * FPS)))
    mb = json.load(open(ROOT / "results/fusion_and_hazard/multibackbone_summary.json"))
    sb = json.load(open(ROOT / "results/sim_blur/blur_budget.json"))
    pi_cnx = json.load(open(ROOT / "results/official_convnext/m1_per_instrument.json"))
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    sample_rgb = ag["imgs_curr"][4]

    iq = mb["instrument_ap_by_quintile"]
    r50_q = [x * 100 for x in iq["r50_single"]]
    cnx_q = [x * 100 for x in iq["convnext_single"]]
    swn_q = [x * 100 for x in iq["swin_single"]]
    f3_q = [x * 100 for x in iq["fused3_offline_bi_ema"]]

    def span(q):
        return f"{q[0]:.1f}% -> {q[4]:.1f}% ({q[4] - q[0]:+.1f} pp)"

    blurs = [0, 3, 6, 12, 24]
    blur_aps = [sb["dose_i"][str(b)] for b in blurs]
    blur_imgs = {b: cv2.resize(_motion_blur_img(sample_rgb, b * 2), (510, 286)) for b in blurs}

    inst_order = ["grasper", "hook", "bipolar", "clipper", "irrigator", "scissors"]
    per_i_rows = []
    pdict = pi_cnx.get("per_class", pi_cnx)
    fallback_tbl = {
        "grasper": (98.4, 95.3, 96.3), "hook": (98.7, 95.7, 96.3), "bipolar": (95.0, 84.7, 90.5),
        "clipper": (96.7, 87.1, 91.7), "irrigator": (90.0, 80.9, 86.3), "scissors": (83.2, 67.1, 77.0),
    }
    for nm in inst_order:
        if nm in pdict and isinstance(pdict[nm], dict) and "Q1" in pdict[nm]:
            q1 = pdict[nm]["Q1"]["ap_single"] * 100
            q5 = pdict[nm]["Q5"]["ap_single"] * 100
            q5e = pdict[nm]["Q5"]["ap_ema"] * 100
        else:
            q1, q5, q5e = fallback_tbl[nm]
        per_i_rows.append((nm, q1, q5, q5e))

    writer = MP4Writer("clip05_motion_drop_blur", poster_idx=min(95, n_out // 2))
    for f_idx in range(n_out):
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 585, 800), "1. Q1->Q5 Motion Drop Across Backbones (E5)")
        draw_card(d, (610, 10, 585, 800), "2. Thin-Tool Vulnerability & Recovery (CholecT50)")
        draw_card(d, (1210, 10, 580, 800), "3. Live Motion-Blur Dose Sweep vs. Real Q5 (E6)")

        # Panel 1: Animated Q1..Q5 curves
        q_prog = min(4.0, (f_idx / float(max(1, int(0.35 * n_out)))) * 4.0)
        q_max = int(q_prog) + 1
        gx0, gy0, gw, gh = 72, 74, 500, 415
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        for yv in [80, 84, 88, 92, 96]:
            yy = gy0 + gh - int((yv - 78) / 20.0 * gh)
            d.line([gx0, yy, gx0 + gw, yy], fill=GRID, width=1)
            d.text((gx0 - 8, yy), f"{yv}%", font=get_font(14), fill=MUTED, anchor="rm")
        qlabs = ["Q1\n<12px", "Q2\n12-20", "Q3\n20-33", "Q4\n33-58", "Q5\n>58px"]
        xs = [gx0 + 34 + int(i / 4.0 * (gw - 68)) for i in range(5)]
        for i, ql in enumerate(qlabs):
            d.multiline_text((xs[i], gy0 + gh + 24), ql, font=get_font(13, i in (0, 4)), fill=INK, anchor="mm", align="center")

        for arr, col, lab, ly in [
            (f3_q, BLUE, "Ours MAF bi-EMA: " + span(f3_q), 576),
            (cnx_q, BLUE_LIGHT, "ConvNeXt-T (1-f): " + span(cnx_q), 614),
            (swn_q, SLATE_DARK, "Swin-T (1-f): " + span(swn_q), 652),
            (r50_q, RED, "ResNet-50 (1-f): " + span(r50_q), 690),
        ]:
            pts = [(xs[i], gy0 + gh - int((arr[i] - 78) / 20.0 * gh)) for i in range(min(5, q_max))]
            if len(pts) >= 2:
                d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=WHITE)
            d.rectangle([28, ly - 6, 46, ly + 6], fill=col)
            draw_text_fit(d, (56, ly), lab, 520, 16, True, INK, "lm")
        draw_badge(d, 26, 742, "Video-wise instrument AP. Pooled drops: 8.5–10.0 pp (I), 6.5–7.2 pp (V)", ACC_SOFT, INK, fixed_w=552, h=38, sz=15)

        # Panel 2: Per-instrument Q1 vs Q5 vs EMA bars (strictly inside x=610..1195)
        grow = min(1.0, (f_idx + 1) / (0.32 * n_out))
        draw_text_fit(d, (628, 70), "ConvNeXt-T Pooled AP by Instrument Category:", 548, 17, True, INK, "lm")
        for idx, (nm, q1, q5, q5e) in enumerate(per_i_rows):
            by = 104 + idx * 102
            draw_text_fit(d, (628, by + 32), nm, 108, 18, True, INK, "lm")
            x0 = 746
            for si, (val, col) in enumerate([(q1, SLATE_DARK), (q5, RED), (q5e, BLUE)]):
                sy = by + si * 24
                bw = int(((val - 50.0) / 50.0) * 355 * grow)
                d.rectangle([x0, sy, x0 + max(6, bw), sy + 18], fill=col)
                d.text((x0 + max(6, bw) + 8, sy + 9), f"{val:.1f}%", font=get_font(14, True), fill=col, anchor="lm")
        draw_badge(d, 626, 742, "Slate: Calm Q1  |  Rose: Fast Q5 (1-f)  |  Blue: EMA Recovery", ACC_SOFT, INK, fixed_w=552, h=38, sz=15)

        # Panel 3: Live animated blur kernel sweep (strictly inside x=1210..1790)
        bi = (f_idx // (FPS * 2)) % len(blurs)
        b_px = blurs[bi]
        b_ap = blur_aps[bi]
        im.paste(Image.fromarray(blur_imgs[b_px]), (1245, 62))
        draw_badge(
            d, 1245, 358,
            f"Injected Blur Kernel: {b_px} px  |  R50 Instrument AP: {b_ap:.2f}%",
            RED_BG if b_px >= 12 else ACC_SOFT,
            RED if b_px >= 12 else BLUE,
            fixed_w=510, h=34, sz=15,
        )

        bx0, by0, bw0, bh0 = 1268, 412, 474, 200
        d.rectangle([bx0, by0, bx0 + bw0, by0 + bh0], fill=WHITE, outline=BORDER, width=2)
        for yv in [60, 70, 80, 90]:
            yy = by0 + bh0 - int((yv - 55.0) / 38.0 * bh0)
            d.line([bx0, yy, bx0 + bw0, yy], fill=GRID, width=1)
            d.text((bx0 - 8, yy), f"{yv}%", font=get_font(13), fill=MUTED, anchor="rm")
        bxs = [bx0 + 24 + int(b / 24.0 * (bw0 - 48)) for b in blurs]
        bpts = [(bxs[i], by0 + bh0 - int((blur_aps[i] - 55.0) / 38.0 * bh0)) for i in range(len(blurs))]
        d.line(bpts, fill=BLUE_LIGHT, width=4)
        for i, (px, py) in enumerate(bpts):
            r = 8 if i == bi else 5
            d.ellipse([px - r, py - r, px + r, py + r], fill=RED if i == bi else BLUE, outline=WHITE)
            d.text((px, by0 + bh0 + 18), f"{blurs[i]}px", font=get_font(14, i == bi), fill=BLUE if i == bi else INK, anchor="mm")

        d.rounded_rectangle([1230, 662, 1770, 788], radius=8, fill=ACC_SOFT, outline=BORDER, width=2)
        for li, ln in enumerate([
            "Sharpness-Matched Blur Budget (E6):",
            "• Real Q5 excess blur equiv. = 0.27 px (0.7 AP, CI 0.5–1.1)",
            "• Exposure blur explains only ~7% of the 10-AP drop",
        ]):
            draw_text_fit(d, (1246, 688 + li * 34), ln, 508, 16, li != 1, BLUE if li == 2 else INK, "lm")
        writer.write(im)
    writer.close()


def gen_clip06(duration_s: float):
    """Clip 06: Six-Route 1-fps Camera-Motion Audit (E7) + 5.32x Transition Hazard & Filter Families (E8)."""
    n_out = max(75, int(round(duration_s * FPS)))
    mb = json.load(open(ROOT / "results/fusion_and_hazard/multibackbone_summary.json"))
    hz = [x["step_transition_rate"] * 100 for x in mb["hazard_by_motion_quintile"]]
    a_r50 = [x["a_star_opt_gain"] for x in mb["prop3_empirical"]["resnet50_15runs"]]
    a_cnx = [x["a_star_opt_gain"] for x in mb["prop3_empirical"]["convnext_tiny_5runs"]]
    a_swn = [x["a_star_opt_gain"] for x in mb["prop3_empirical"]["swin_t_5runs"]]

    # Route labels and values follow the audit table in the paper (R1-R6).
    pol = json.load(open(ROOT / "results/p2v5_raft/p2v2_results.json"))["acc"]
    r1 = {v: pol[f"follows|{v}"]["anti/test"]["mean"] for v in ("raw", "comp_pred", "comp_ransac", "comp_oracle")}
    r1_share = {v: 100.0 * (r1[v] - r1["raw"]) / (r1["comp_oracle"] - r1["raw"]) for v in ("comp_pred", "comp_ransac")}
    routes = [
        ("R1: Warp-sub. flow (OOF)", -0.41, "vs. raw flow"),
        ("R2: StillNet enc. + CLIP", -0.62, "vs. random"),
        ("R3: Simulator ego-init", -0.50, "p=0.25"),
        ("R4: Flow in causal TCN", +0.01, "p=0.86"),
        ("R4: FiLM motion gate", -0.10, "p=0.02"),
        ("R5: Ego-pretrain (.35)", -0.30, "p=0.52"),
        ("R5: Ego-pretrain (.17)", -11.80, "p<0.001"),
        ("R6: Camera-warp aug.", -2.80, "p=0.029"),
    ]
    filters = [
        ("Motion-Disc. S2- (m0=30)", 54.84, RED),
        ("Causal Median", 59.33, GRAY_LINE),
        ("Causal Boxcar", 71.25, GRAY_LINE),
        ("Constant Causal EMA (S1)", 76.65, BLUE_LIGHT),
        ("Prop. 3 Hazard-Boost (S2+)", 81.86, BLUE),
        ("Single Frame (MAF 1-f)", 84.22, SLATE_DARK),
        ("Offline Zero-Phase bi-EMA", 84.03, BLUE),
    ]

    writer = MP4Writer("clip06_six_routes_and_hazard", poster_idx=min(100, n_out // 2))
    for f_idx in range(n_out):
        grow = min(1.0, (f_idx + 1) / (0.32 * n_out))
        q_max = min(5, int((f_idx / float(max(1, int(0.38 * n_out)))) * 5) + 1)
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 575, 800), "1. Six 1-fps Camera-Motion Routes vs. Controls (E7)")
        draw_card(d, (600, 10, 585, 800), "2. 5.32x Transition Hazard Lifts Optimal Gain (E8)")
        draw_card(d, (1200, 10, 590, 800), "3. High-Motion Q5 Transition AP Across Filters (E9)")

        # Panel 1: Non-overlapping 3-zone layout (label 24..216 | bar 226..366 | text 376..570)
        draw_text_fit(d, (26, 70), "Instrument AP change vs. matched control (pts):", 540, 17, True, INK, "lm")
        zx = 354
        d.line([zx, 94, zx, 556], fill=SLATE_DARK, width=2)
        for ri, (rlab, dv, ptxt) in enumerate(routes):
            ry = 102 + ri * 58
            draw_text_fit(d, (24, ry + 14), rlab, 192, 16, True, INK, "lm")
            bw = int(min(abs(dv), 12.0) / 12.0 * 124 * grow)
            if dv >= 0:
                d.rectangle([zx, ry + 3, zx + max(3, bw), ry + 26], fill=BLUE)
            else:
                d.rectangle([zx - max(4, bw), ry + 3, zx, ry + 26], fill=RED)
            draw_text_fit(d, (372, ry + 14), f"{dv:+.2f} AP ({ptxt})", 196, 15, True, RED if dv < -0.1 else MUTED, "lm")

        draw_text_fit(d, (26, 584), "R1 in the simulator, 6-class accuracy (follows -> anti):", 540, 15, True, INK, "lm")
        draw_text_fit(d, (26, 612), f"{r1['raw']:.3f} raw, {r1['comp_pred']:.3f} StillNet, {r1['comp_ransac']:.3f} RANSAC, {r1['comp_oracle']:.3f} true warp",
                      540, 15, False, MUTED, "lm")
        d.rounded_rectangle([24, 646, 570, 788], radius=8, fill=ACC_SOFT, outline=BORDER, width=2)
        for li, ln in enumerate([
            "Result: 0 / 6 routes pass the acceptance criterion at 1 fps.",
            f"• Simulated R1 gain kept: RANSAC {r1_share['comp_ransac']:.0f}%, StillNet {r1_share['comp_pred']:.0f}%",
            "• Strong ego-pretraining costs 11.8 AP (negative transfer)",
        ]):
            draw_text_fit(d, (40, 676 + li * 36), ln, 514, 16, li == 0, INK, "lm")

        # Panel 2: Hazard 5.32x + optimal gain a*
        gx0, gy0, gw, gh = 665, 86, 465, 410
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        xs = [gx0 + 40 + int(i / 4.0 * (gw - 80)) for i in range(5)]
        for i in range(5):
            d.text((xs[i], gy0 + gh + 20), f"Q{i+1}", font=get_font(16, True), fill=INK, anchor="mm")
        for i in range(q_max):
            bh = int((hz[i] / 17.5) * gh * 0.80)
            d.rectangle([xs[i] - 24, gy0 + gh - bh, xs[i] + 24, gy0 + gh], fill=RED_BG, outline=RED, width=2)
            lbl_y = gy0 + gh - bh + 18 if i == 4 else gy0 + gh - bh - 12
            d.text((xs[i], lbl_y), f"{hz[i]:.1f}%", font=get_font(14, True), fill=RED, anchor="mm")
        for av in (0.45, 0.50, 0.55, 0.60, 0.65):
            yy = gy0 + gh - int(((av - 0.45) / 0.20) * gh)
            d.line([gx0 + gw - 6, yy, gx0 + gw, yy], fill=MUTED, width=2)
            d.text((gx0 + gw + 7, yy), f"{av:.2f}", font=get_font(13), fill=MUTED, anchor="lm")
        for arr, col in [(a_r50, SLATE_DARK), (a_cnx, BLUE), (a_swn, BLUE_LIGHT)]:
            pts = [(xs[i], gy0 + gh - int(((arr[i] - 0.45) / 0.20) * gh)) for i in range(q_max)]
            if len(pts) >= 2:
                d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=WHITE)

        p2_lines = [
            "Proposition 3 Empirical Verification (97,766 pairs):",
            "• Rose bars: tool-flip probability 2.64% -> 14.07% (5.32x)",
            "• Curves (right axis): optimal causal gain a*(m) rises with motion:",
            "  - ResNet-50:  0.511 (Q1) -> 0.599 (Q5)",
            "  - ConvNeXt-T: 0.523 (Q1) -> 0.615 (Q5)",
            "  - Swin-T:     0.515 (Q1) -> 0.611 (Q5)",
        ]
        for li, ln in enumerate(p2_lines):
            draw_text_fit(d, (622, 558 + li * 37), ln, 545, 16, li in (0, 2), INK if li < 3 else MUTED, "lm")

        # Panel 3: Q5 Transition AP across 7 filter regimes (strictly inside x=1200..1790)
        draw_text_fit(d, (1220, 70), "M5, Q5 (>58.3 px/s) transition-frame AP (bars start at 40%):", 550, 17, True, INK, "lm")
        for fi, (flab, fval, fcol) in enumerate(filters):
            fy = 104 + fi * 78
            draw_text_fit(d, (1220, fy + 10), flab, 550, 16, True, INK, "lm")
            bw = int(((fval - 40.0) / 50.0) * 435 * grow)
            d.rectangle([1220, fy + 28, 1220 + max(8, bw), fy + 52], fill=fcol)
            d.text((1230 + max(8, bw), fy + 40), f"{fval:.2f}%", font=get_font(16, True), fill=fcol, anchor="lm")
        draw_badge(d, 1220, 674, "S2+ is +27.02 AP over S2-, but still below single frames (84.22)", ACC_SOFT, BLUE, fixed_w=550, h=38, sz=15)
        draw_badge(d, 1220, 722, "Offline bi-EMA (M5, no hCal): 91.91% Q5 All, 96.10% I-AP", ACC, INK, fixed_w=550, h=38, sz=15)
        writer.write(im)
    writer.close()


def gen_clip07(duration_s: float):
    """Clip 07: Continuous 45-s Clinical High-Motion Case Study on CholecT50 VID02 (f1331-f1375)."""
    n_out = max(90, int(round(duration_s * FPS)))
    zq = np.load(ROOT / "results/fusion_and_hazard/qualitative_clip.npz", allow_pickle=True)
    frames_id = zq["frames"]
    flow = zq["flow_med"]
    gt_i, gt_v = zq["gt_i"], zq["gt_v"]
    r50_i, mdisc_i, on_i, off_i = zq["r50_i"], zq["mdisc_i"], zq["f3_on_i"], zq["f3_off_i"]
    r50_v, mdisc_v, on_v, off_v = zq["r50_v"], zq["mdisc_v"], zq["f3_on_v"], zq["f3_off_v"]
    kf_rel = zq["kf_rel"]
    kf_imgs = zq["kf_imgs"]
    T = len(frames_id)

    interp_imgs = []
    for t in range(T):
        pos = np.searchsorted(kf_rel, t)
        if pos == 0:
            img = kf_imgs[0]
        elif pos >= len(kf_rel):
            img = kf_imgs[-1]
        else:
            i0, i1 = kf_rel[pos - 1], kf_rel[pos]
            w = (t - i0) / float(max(1, i1 - i0))
            w_cf = np.clip((w - 0.35) / 0.30, 0.0, 1.0)
            img = ((1.0 - w_cf) * kf_imgs[pos - 1] + w_cf * kf_imgs[pos]).astype(np.uint8)
        interp_imgs.append(img)

    writer = MP4Writer("clip07_vid02_45s_timeline", poster_idx=min(160, int(n_out * 0.72)))
    for f_idx in range(n_out):
        t_float = (f_idx / float(max(1, n_out - 1))) * (T - 1)
        t = min(T - 1, int(round(t_float)))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)

        draw_card(d, (10, 10, 580, 800), "CholecT50 VID02 Live Clinical View (f1331–f1375)")
        draw_card(d, (605, 10, 1185, 800), "Synchronized 45-s Camera Flow & Recognition Probability Timelines")

        big = cv2.resize(interp_imgs[t], (548, 308), interpolation=cv2.INTER_CUBIC)
        im.paste(Image.fromarray(big), (26, 62))
        is_q5 = flow[t] > 58.3
        # Non-overlapping split badges (26..418 and 428..574)
        draw_badge(
            d, 26, 382,
            f"t = {t:02d}s (f{frames_id[t]})  |  Flow: {flow[t]:.1f} px/s",
            RED_BG if is_q5 else ACC_SOFT, RED if is_q5 else INK,
            fixed_w=392, h=34, sz=15,
        )
        draw_badge(
            d, 428, 382,
            "Q5 BURST" if is_q5 else "CALM / MOD",
            RED_BG if is_q5 else ACC_SOFT, RED if is_q5 else MUTED,
            fixed_w=146, h=34, sz=15,
        )

        draw_text_fit(d, (26, 438), f"Instantaneous Scores at t={t}s  (GT: scissors={int(gt_i[t])}, cut={int(gt_v[t])}):", 548, 16, True, INK, "lm")
        cur_rows = [
            ("ResNet-50 (1-f)", r50_i[t], r50_v[t], RED),
            ("Motion-Disc. EMA", mdisc_i[t], mdisc_v[t], GRAY_LINE),
            ("Ours MAF Online", on_i[t], on_v[t], BLUE_LIGHT),
            ("Ours MAF Offline", off_i[t], off_v[t], BLUE),
        ]
        for ri, (mname, pi, pv, col) in enumerate(cur_rows):
            ry = 466 + ri * 48
            draw_text_fit(d, (26, ry + 14), mname, 158, 15, True, INK, "lm")
            d.rectangle([194, ry + 2, 374, ry + 13], fill=GRID)
            d.rectangle([194, ry + 16, 374, ry + 27], fill=GRID)
            d.rectangle([194, ry + 2, 194 + int(np.clip(pi, 0, 1) * 180), ry + 13], fill=col)
            d.rectangle([194, ry + 16, 194 + int(np.clip(pv, 0, 1) * 180), ry + 27], fill=col)
            draw_text_fit(d, (384, ry + 14), f"I: {pi:.2f}   V: {pv:.2f}", 188, 15, True, col, "lm")

        near_kf = int(np.argmin(np.abs(kf_rel - t)))
        for ki in range(6):
            kx = 24 + ki * 92
            im.paste(Image.fromarray(cv2.resize(kf_imgs[ki], (86, 48))), (kx, 682))
            col_b = BLUE if ki == near_kf else BORDER
            d.rectangle([kx - 2, 680, kx + 88, 732], outline=col_b, width=3 if ki == near_kf else 1)
            d.text((kx + 43, 748), f"t={kf_rel[ki]}s", font=get_font(14, ki == near_kf), fill=INK, anchor="mm")
            d.text((kx + 43, 768), f"{flow[kf_rel[ki]]:.0f}px", font=get_font(13), fill=RED if flow[kf_rel[ki]] > 58.3 else MUTED, anchor="mm")

        tx0, tw = 670, 1095
        xs = [tx0 + int(i / float(T - 1) * tw) for i in range(T)]

        y1, h1 = 68, 175
        d.rectangle([tx0, y1, tx0 + tw, y1 + h1], fill=WHITE, outline=BORDER, width=2)
        draw_text_fit(d, (tx0 + 14, y1 + 18), "1-s RAFT Apparent Motion Magnitude (px/s)", 620, 16, True, INK, "lm")
        q5_y = y1 + h1 - int(58.3 / 180.0 * (h1 - 34))
        d.line([tx0, q5_y, tx0 + tw, q5_y], fill=RED, width=2)
        d.text((tx0 + tw - 12, y1 + 18), "Red line: Q5 threshold (58.3 px/s)", font=get_font(14, True), fill=RED, anchor="rm")
        fpts = [(xs[i], y1 + h1 - int(min(flow[i], 180.0) / 180.0 * (h1 - 34))) for i in range(t + 1)]
        if len(fpts) >= 2:
            d.line(fpts, fill=SLATE_DARK, width=3)
        d.line([xs[t], y1, xs[t], y1 + h1], fill=BLUE, width=2)

        for y0, h0, ttl, gt_arr, s_r50, s_md, s_on, s_off in [
            (270, 215, "Instrument Presence: scissors (Probability)  [Shaded = Ground Truth Active]", gt_i, r50_i, mdisc_i, on_i, off_i),
            (512, 215, "Action Verb Presence: cut (Probability)  [Shaded = Ground Truth Active]", gt_v, r50_v, mdisc_v, on_v, off_v),
        ]:
            d.rectangle([tx0, y0, tx0 + tw, y0 + h0], fill=WHITE, outline=BORDER, width=2)
            for i in range(T - 1):
                if gt_arr[i] > 0.5:
                    d.rectangle([xs[i], y0 + 30, xs[i + 1], y0 + h0 - 2], fill=ACC_SOFT)
            draw_text_fit(d, (tx0 + 14, y0 + 16), ttl, tw - 28, 16, True, INK, "lm")
            d.line([tx0, y0 + 30 + (h0 - 34) // 2, tx0 + tw, y0 + 30 + (h0 - 34) // 2], fill=GRID, width=1)
            for arr, col, lw in [(s_r50, RED, 2), (s_md, GRAY_LINE, 3), (s_on, BLUE_LIGHT, 4), (s_off, BLUE, 4)]:
                pts = [(xs[i], y0 + h0 - 4 - int(np.clip(arr[i], 0, 1) * (h0 - 38))) for i in range(t + 1)]
                if len(pts) >= 2:
                    d.line(pts, fill=col, width=lw)
            d.line([xs[t], y0, xs[t], y0 + h0], fill=BLUE, width=2)

        # Evenly distributed 4-column legend strictly inside x=625..1775
        legs = [
            ("ResNet-50 (1-f dropout)", RED),
            ("Motion-Disc. EMA (lag)", GRAY_LINE),
            ("Ours MAF Online Causal", BLUE_LIGHT),
            ("Ours MAF Offline bi-EMA", BLUE),
        ]
        for li, (lab, col) in enumerate(legs):
            lx = 630 + li * 288
            d.rectangle([lx, 756, lx + 20, 770], fill=col)
            draw_text_fit(d, (lx + 28, 763), lab, 250, 15, True, INK, "lm")
        writer.write(im)
    writer.close()


def gen_clip08(duration_s: float):
    """Clip 08: Six High-Motion Clinical Action-Triplet Sequences with clean non-overlapping image & bar zones."""
    n_out = max(90, int(round(duration_s * FPS)))
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    imgs_prev = ag["imgs_prev"]
    imgs_curr = ag["imgs_curr"]
    flow_rgbs = ag["flow_rgbs"]
    flow_uvs = ag["flow_uvs"].astype(np.float32)
    meta = json.loads(str(ag["meta_json"]))

    flow_vis = []
    for idx in range(6):
        # Soften saturation slightly so optical-flow thumbnails harmonize with light palette
        hsv = cv2.cvtColor(flow_rgbs[idx], cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= 0.72
        hsv[..., 2] = np.clip(hsv[..., 2] * 0.9 + 25.0, 0, 252)
        fv = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        uv = flow_uvs[idx]
        for r in range(0, 12, 2):
            for c in range(0, 20, 2):
                dx, dy = float(uv[r, c, 0]), float(uv[r, c, 1])
                p1 = (int((c + 0.5) * 16), int((r + 0.5) * 15))
                p2 = (int(np.clip(p1[0] + dx * 0.22, 0, 319)), int(np.clip(p1[1] + dy * 0.22, 0, 179)))
                cv2.arrowedLine(fv, p1, p2, (38, 53, 71), 1, cv2.LINE_AA, tipLength=0.35)
        flow_vis.append(fv)

    writer = MP4Writer("clip08_clinical_triplet_gallery", poster_idx=min(90, n_out // 2))
    for f_idx in range(n_out):
        show_curr = ((f_idx // 12) % 2) == 1
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)

        for idx in range(6):
            r, c = divmod(idx, 3)
            bx, by = 10 + c * 596, 10 + r * 404
            m = meta[idx]
            hdr = f"{m['video']} f{m['frame']} | {m['inst']}, {m['verb']}, {m['target']} ({m['flow_med']:.0f} px/s)"
            draw_card(d, (bx, by, 586, 394), hdr, header_h=38)

            # Images occupy by+46 .. by+178 (272x132), badges sit cleanly BELOW at by+182..by+206 (ZERO overlap!)
            src = imgs_curr[idx] if show_curr else imgs_prev[idx]
            im.paste(Image.fromarray(cv2.resize(src, (272, 132))), (bx + 14, by + 46))
            im.paste(Image.fromarray(cv2.resize(flow_vis[idx], (272, 132))), (bx + 300, by + 46))
            tag = f"Frame t (f{m['frame']})" if show_curr else f"Frame t-1 (f{m['frame_prev']})"
            draw_badge(d, bx + 14, by + 183, tag, ACC if show_curr else ACC_SOFT, BLUE if show_curr else INK, fixed_w=272, h=24, sz=13)
            draw_badge(d, bx + 300, by + 183, f"RAFT Flow: {m['flow_med']:.0f} px/s", ACC_SOFT, SLATE_DARK, fixed_w=272, h=24, sz=13)

            tasks = [f"I: {m['inst']}", f"V: {m['verb']}", "IVT Triplet"]
            methods = [("R50 1-f", m["r50"], RED), ("M-Disc.", m["mdisc"], GRAY_LINE), ("MAF On", m["f3_on"], BLUE_LIGHT), ("MAF Off", m["f3_off"], BLUE)]
            for ti, tname in enumerate(tasks):
                tx = bx + 16 + ti * 188
                draw_text_fit(d, (tx, by + 224), tname, 178, 14, True, INK, "lm")
                for mi, (mlab, vals, mcol) in enumerate(methods):
                    my = by + 244 + mi * 34
                    v = float(vals[ti])
                    d.text((tx, my + 9), mlab, font=get_font(12, mi >= 2), fill=MUTED if mi < 2 else INK, anchor="lm")
                    bw = int(np.clip(v, 0.0, 1.0) * 76)
                    d.rectangle([tx + 58, my + 1, tx + 134, my + 17], fill=GRID)
                    d.rectangle([tx + 58, my + 1, tx + 58 + max(2, bw), my + 17], fill=mcol)
                    d.text((tx + 140, my + 9), f"{v:.2f}", font=get_font(12, True), fill=mcol, anchor="lm")
        writer.write(im)
    writer.close()


def gen_clip09(duration_s: float):
    """Clip 09: Equal-Budget Diversity, Neural Heads, Gain Sensitivity & Real-Time FPS (strictly bounded)."""
    n_out = max(75, int(round(duration_s * FPS)))
    ra = json.load(open(ROOT / "results/fusion_and_hazard/reviewer_ablation.json"))
    gs = ra["gain_sensitivity"]
    gains = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    off_i_curve = [gs["off_i"][str(g)]["mean"] * 100 for g in gains]
    on_i_curve = [gs["on_i"][str(g)]["mean"] * 100 for g in gains]

    writer = MP4Writer("clip09_ablation_and_sota", poster_idx=min(95, n_out // 2))
    for f_idx in range(n_out):
        grow = min(1.0, (f_idx + 1) / (0.32 * n_out))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 880, 392), "1. Equal-Budget Diversity (M=3, 5/5 Folds) & Q5 Calibration")
        draw_card(d, (905, 10, 885, 392), "2. Score Filtering vs. Neural Sequence/Relational Heads (CholecT50)")
        draw_card(d, (10, 416, 880, 394), "3. Temporal Gain Sensitivity, a in [0.05, 1.0]")
        draw_card(d, (905, 416, 885, 394), "4. Single-GPU A100 Throughput & Real-Time Deployment Budget")

        # Panel 1
        eq_rows = [
            ("3xResNet-50 Homog. (Online)", 93.79, GRAY_LINE),
            ("R50+CNX+Swin Het. (Online)", 95.19, BLUE_LIGHT),
            ("3xResNet-50 Homog. (Offline)", 94.62, GRAY_LINE),
            ("R50+CNX+Swin Het. (Offline)", 95.92, BLUE),
        ]
        draw_text_fit(d, (28, 66), "Instrument AP (M=3, bars start at 90%): +1.41 Online (p=0.008), +1.30 Offline (p=0.030)", 840, 16, True, INK, "lm")
        for ei, (elab, eval_, ecol) in enumerate(eq_rows):
            ey = 92 + ei * 38
            draw_text_fit(d, (28, ey + 11), elab, 245, 15, "Het" in elab, INK, "lm")
            bw = int(((eval_ - 90.0) / 7.0) * 440 * grow)
            d.rectangle([285, ey, 285 + bw, ey + 22], fill=ecol)
            d.text((295 + bw, ey + 11), f"{eval_:.2f}%", font=get_font(15, True), fill=ecol, anchor="lm")

        draw_text_fit(d, (28, 260), "Q5 High-Motion 10-Verb Calibration Error (15-bin ECE, -83% vs. ResNet-50):", 840, 16, True, INK, "lm")
        ece_rows = [("Swin-T (1-f)", 0.0312, RED), ("ResNet-50 (1-f)", 0.0298, GRAY_LINE), ("M5 Online EMA", 0.0055, BLUE_LIGHT), ("M5 Offline bi-EMA", 0.0051, BLUE)]
        for ci, (clab, cval, ccol) in enumerate(ece_rows):
            cx = 28 + ci * 212
            d.rounded_rectangle([cx, 288, cx + 198, 382], radius=8, fill=WHITE, outline=BORDER, width=2)
            d.text((cx + 99, 320), f"{cval:.4f}", font=get_font(24, True), fill=ccol, anchor="mm")
            draw_text_fit(d, (cx + 99, 358), clab, 182, 14, True, INK, "mm")

        # Panel 2: Strictly bounded (label 922..1152 | bar 1164..1414 | readout 1424..1776)
        dec_rows = [
            ("MS-TCN (2-stage, Off)", 84.1, 58.5, 20.78, RED),
            ("Causal GRU (2-layer, On)", 94.1, 69.2, 34.24, GRAY_LINE),
            ("Bi-Transformer (Off)", 94.0, 69.0, 34.52, GRAY_LINE),
            ("RTAD Standalone (Off)", 94.0, 69.5, 35.32, SLATE_DARK),
            ("Ours M5+R On. EMA+RTAD", 95.4, 71.3, 38.86, BLUE_LIGHT),
            ("Ours M5s MS bi-EMA", 96.0, 72.1, 39.86, BLUE),
            ("Ours M2 CNX+Swin bi-EMA", 95.9, 71.8, 40.38, BLUE),
        ]
        draw_text_fit(d, (922, 66), "Identical 3-family (M2=2-BB) Streams — Bar = IVT AP (I/V/IVT %):", 848, 16, True, INK, "lm")
        for di, (dlab, vi, vv, vivt, dcol) in enumerate(dec_rows):
            dy = 92 + di * 42
            draw_text_fit(d, (922, dy + 12), dlab, 232, 15, "Ours" in dlab, INK, "lm")
            bw = int((vivt / 43.0) * 255 * grow)
            d.rectangle([1164, dy + 2, 1164 + bw, dy + 23], fill=dcol)
            draw_text_fit(d, (1428, dy + 12), f"I:{vi:.1f}  V:{vv:.1f}  IVT:{vivt:.2f}%", 348, 14, True, dcol, "lm")

        # Panel 3: Gain sensitivity plateau
        gx0, gy0, gw, gh = 84, 480, 765, 246
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        p0 = gx0 + int((0.20 - 0.05) / 0.95 * gw)
        p1 = gx0 + int((0.50 - 0.05) / 0.95 * gw)
        d.rectangle([p0, gy0 + 2, p1, gy0 + gh - 2], fill=ACC_SOFT)
        draw_text_fit(d, ((p0 + p1) // 2, gy0 + 22), "Offline: 0.3 AP range for a in [0.20, 0.50]", p1 - p0 - 10, 14, True, BLUE, "mm")
        n_pts = max(2, int(round(grow * len(gains))))
        for arr, col in [(off_i_curve, BLUE), (on_i_curve, BLUE_LIGHT)]:
            pts = [(gx0 + int((gains[i] - 0.05) / 0.95 * gw), gy0 + gh - int((max(arr[i], 86.0) - 86.0) / 11.5 * gh)) for i in range(n_pts)]
            d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col, outline=WHITE)
        for g_v in [0.05, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
            xx = gx0 + int((g_v - 0.05) / 0.95 * gw)
            d.text((xx, gy0 + gh + 18), f"{g_v}", font=get_font(14), fill=INK, anchor="mm")
        draw_text_fit(d, (gx0 + gw // 2, gy0 + gh + 48), "Temporal EMA Gain a  (Dark Blue = Offline bi-EMA | Light Blue = Online EMA)", 780, 15, True, INK, "mm")

        # Panel 4: Latency & FPS
        fps_rows = [
            ("ConvNeXt-Tiny (27.9M, 6.93 ms)", 144.4, BLUE_LIGHT),
            ("ResNet-50 (23.8M, 7.83 ms)", 127.7, BLUE_LIGHT),
            ("Swin-Tiny (27.6M, 15.29 ms)", 65.4, SLATE_DARK),
            ("2-BB CNX+Swin Fusion (22.2 ms)", 45.0, BLUE),
            ("MAF M3 R50+CNX+Swin (30.1 ms)", 33.3, BLUE),
            ("MAF-Full M5 3R+C+S (45.7 ms)", 21.9, BLUE),
        ]
        for li, (llab, lfps, lcol) in enumerate(fps_rows):
            ly = 468 + li * 45
            draw_text_fit(d, (925, ly + 12), llab, 315, 15, li >= 3, INK, "lm")
            bw = int((lfps / 155.0) * 355 * grow)
            d.rectangle([1250, ly, 1250 + bw, ly + 24], fill=lcol)
            d.text((1260 + bw, ly + 12), f"{lfps:.1f} FPS", font=get_font(15, True), fill=lcol, anchor="lm")
        draw_badge(d, 925, 748, "bs1: M2 45.0 & M3 33.3 FPS (>30 Hz), M5 21.9 | batch-32: 198–394 fused (675–1188 single)", ACC_SOFT, BLUE, fixed_w=845, h=38, sz=14)
        writer.write(im)
    writer.close()


def main():
    """Render every clip of this file, or only those named on the command line (e.g. clip02 clip04)."""
    manifest = json.loads((HERE / "build/manifest.json").read_text(encoding="utf-8"))
    durs = {s["clip"]: float(s["duration"]) + 0.5 for s in manifest["slides"] if s.get("clip")}
    for gen, clip, default in (
        (gen_clip05, "clip05_motion_drop_blur", 38.0),
        (gen_clip06, "clip06_six_routes_and_hazard", 38.0),
        (gen_clip07, "clip07_vid02_45s_timeline", 36.0),
        (gen_clip08, "clip08_clinical_triplet_gallery", 36.0),
        (gen_clip09, "clip09_ablation_and_sota", 38.0),
    ):
        if len(sys.argv) < 2 or clip.split("_")[0] in sys.argv[1:]:
            gen(durs.get(clip, default))


if __name__ == "__main__":
    main()
