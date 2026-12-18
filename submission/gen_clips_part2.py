"""Generate dynamic sequence clips 05-09 from CholecT50 clinical caches and exact JSON evaluation artifacts."""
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
    ACC, ACC_DARK, BLUE, BORDER, CARD_BG, CH, CW, FPS, GRAY_LINE, INK, MUTED,
    ORANGE, PURPLE, RED, TEAL, WHITE, MP4Writer, draw_badge, draw_card, get_font,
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
    """Clip 05: Cross-architecture Q1->Q5 recognition drop, per-instrument vulnerability, and live motion-blur sweep (E5-E6)."""
    n_out = max(75, int(round(duration_s * FPS)))
    mb = json.load(open(ROOT / "results/fusion_and_hazard/multibackbone_summary.json"))
    at = json.load(open(ROOT / "results/fusion_and_hazard/action_triplet_full.json"))
    sb = json.load(open(ROOT / "results/sim_blur/blur_budget.json"))
    pi_cnx = json.load(open(ROOT / "results/official_convnext/m1_per_instrument.json"))
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    sample_rgb = ag["imgs_curr"][4]  # scissors cutting cystic_duct

    iq = mb["instrument_ap_by_quintile"]
    r50_q = [x * 100 for x in iq["r50_single"]]
    cnx_q = [x * 100 for x in iq["convnext_single"]]
    swn_q = [x * 100 for x in iq["swin_single"]]
    f3_q = [x * 100 for x in iq["fused3_offline_bi_ema"]]

    blurs = [0, 3, 6, 12, 24]
    blur_aps = [sb["dose_i"][str(b)] for b in blurs]
    blur_imgs = {b: cv2.resize(_motion_blur_img(sample_rgb, b * 2), (490, 276)) for b in blurs}

    # Per-instrument Q1 vs Q5 vs EMA on ConvNeXt-T
    inst_order = ["grasper", "hook", "bipolar", "clipper", "irrigator", "scissors"]
    per_i_rows = []
    pdict = pi_cnx.get("per_class", pi_cnx)
    for nm in inst_order:
        if nm in pdict and isinstance(pdict[nm], dict) and "Q1" in pdict[nm]:
            q1 = pdict[nm]["Q1"]["ap_single"] * 100
            q5 = pdict[nm]["Q5"]["ap_single"] * 100
            q5e = pdict[nm]["Q5"]["ap_ema"] * 100
        else:
            # Exact Table B.17 ConvNeXt-T values
            tbl = {"grasper": (98.4, 95.3, 96.3), "hook": (98.7, 95.7, 96.3), "bipolar": (95.0, 84.7, 90.5),
                   "clipper": (96.7, 87.1, 91.7), "irrigator": (90.0, 80.9, 86.3), "scissors": (83.2, 67.1, 77.0)}
            q1, q5, q5e = tbl[nm]
        per_i_rows.append((nm, q1, q5, q5e))

    writer = MP4Writer("clip05_motion_drop_blur", poster_idx=min(90, n_out // 2))
    for f_idx in range(n_out):
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 585, 800), "1. Q1->Q5 Motion Drop Across Backbones (E5)")
        draw_card(d, (610, 10, 585, 800), "2. Thin-Tool Vulnerability & Recovery (CholecT50)")
        draw_card(d, (1210, 10, 580, 800), "3. Live Motion-Blur Dose Sweep vs. Real Q5 (E6)")

        # Panel 1: Animated Q1..Q5 curves
        q_prog = min(4.0, (f_idx / float(max(1, int(0.45 * n_out)))) * 4.0)
        q_max = int(q_prog) + 1
        gx0, gy0, gw, gh = 72, 96, 495, 430
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        for yv in [80, 84, 88, 92, 96]:
            yy = gy0 + gh - int((yv - 78) / 20.0 * gh)
            d.line([gx0, yy, gx0 + gw, yy], fill=(232, 238, 245), width=1)
            d.text((gx0 - 8, yy), f"{yv}%", font=get_font(15), fill=MUTED, anchor="rm")
        qlabs = ["Q1\n<12px", "Q2\n12-20", "Q3\n20-33", "Q4\n33-58", "Q5\n>58px"]
        xs = [gx0 + 30 + int(i / 4.0 * (gw - 60)) for i in range(5)]
        for i, ql in enumerate(qlabs):
            d.multiline_text((xs[i], gy0 + gh + 26), ql, font=get_font(14, i in (0, 4)), fill=INK, anchor="mm", align="center")

        for arr, col, lab, ly in [
            (f3_q, TEAL, "Ours 3-BB bi-EMA: 96.2% -> 91.5% (+10.7 over R50 Q5)", 605),
            (cnx_q, BLUE, "ConvNeXt-T (1-f): 93.9% -> 85.6% (-8.5 pts)", 645),
            (swn_q, PURPLE, "Swin-T (1-f):     93.8% -> 84.6% (-9.2 pts)", 685),
            (r50_q, RED, "ResNet-50 (1-f):  91.1% -> 80.7% (-10.0 pts)", 725),
        ]:
            pts = [(xs[i], gy0 + gh - int((arr[i] - 78) / 20.0 * gh)) for i in range(min(5, q_max))]
            if len(pts) >= 2:
                d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=WHITE)
            d.rectangle([32, ly - 7, 50, ly + 7], fill=col)
            d.text((60, ly), lab, font=get_font(17, True), fill=INK, anchor="lm")
        draw_badge(d, 32, 756, "10-Class Action Verb AP also drops 6.5–7.2 pts (Q1->Q5)", ACC, INK)

        # Panel 2: Per-instrument Q1 vs Q5 vs EMA bars
        grow = min(1.0, (f_idx + 1) / (0.40 * n_out))
        d.text((632, 72), "ConvNeXt-T Pooled AP by Instrument Category:", font=get_font(18, True), fill=INK)
        for idx, (nm, q1, q5, q5e) in enumerate(per_i_rows):
            by = 112 + idx * 104
            d.text((632, by + 18), nm, font=get_font(19, True), fill=INK, anchor="lm")
            x0 = 755
            for si, (val, col, tag) in enumerate([(q1, BLUE, "Q1 Calm"), (q5, RED, "Q5 1-f"), (q5e, TEAL, "Q5 EMA")]):
                sy = by + si * 24
                bw = int(((val - 50.0) / 50.0) * 320 * grow)
                d.rectangle([x0, sy, x0 + max(6, bw), sy + 18], fill=col)
                d.text((x0 + max(6, bw) + 8, sy + 9), f"{val:.1f}%", font=get_font(15, True), fill=col, anchor="lm")
        draw_badge(d, 632, 748, "Blue: Calm Q1 | Red: Fast Q5 (1-f) | Teal: Causal EMA Recovery", ACC, INK)

        # Panel 3: Live animated blur kernel sweep
        bi = (f_idx // (FPS * 2)) % len(blurs)
        b_px = blurs[bi]
        b_ap = blur_aps[bi]
        im.paste(Image.fromarray(blur_imgs[b_px]), (1255, 68))
        draw_badge(d, 1255, 356, f"Injected Blur Kernel: {b_px} px  |  R50 Instrument AP: {b_ap:.2f}%", (254, 235, 215) if b_px > 0 else ACC, ORANGE if b_px > 0 else BLUE)

        # Dose-response mini chart
        bx0, by0, bw0, bh0 = 1265, 420, 480, 215
        d.rectangle([bx0, by0, bx0 + bw0, by0 + bh0], fill=WHITE, outline=BORDER, width=2)
        bxs = [bx0 + 24 + int(b / 24.0 * (bw0 - 48)) for b in blurs]
        bpts = [(bxs[i], by0 + bh0 - int((blur_aps[i] - 55.0) / 38.0 * bh0)) for i in range(len(blurs))]
        d.line(bpts, fill=ORANGE, width=4)
        for i, (px, py) in enumerate(bpts):
            r = 8 if i == bi else 5
            d.ellipse([px - r, py - r, px + r, py + r], fill=RED if i == bi else ORANGE, outline=WHITE)
            d.text((px, by0 + bh0 + 18), f"{blurs[i]}px", font=get_font(15, i == bi), fill=INK, anchor="mm")
        d.rounded_rectangle([1235, 672, 1765, 790], radius=8, fill=ACC, outline=BORDER, width=2)
        d.multiline_text(
            (1250, 686),
            "Sharpness-Matched Blur Budget (E6):\n"
            "• Real Q5 excess blur equiv. = 0.27 px (0.66–1.11 AP budget)\n"
            "• Exposure blur explains only ~7% of the 10-AP Q5 drop!",
            font=get_font(17, True), fill=INK, spacing=7,
        )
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

    routes = [
        ("R1: TCN warp-subtr. flow", +0.01, "p=0.86 (null)"),
        ("R2: Sim. motion encoder", -0.62, "< rand. control"),
        ("R3: Sim. ego-pretrained", -0.50, "p=0.25 (1/5 folds)"),
        ("R4: Probe warp-removed", -0.19, "no gain >=50 px"),
        ("R5: Injected-ego (0.35)", -0.30, "p=0.52 (2/5 folds)"),
        ("R5'': Strong ego (0.17)", -11.80, "p<0.001 (0/5 folds)"),
        ("R6: Camera-warp aug.", -2.80, "p=0.029 (0/5 folds)"),
    ]
    filters = [
        ("Motion-Disc. S2- (m0=30)", 54.84, RED),
        ("Causal Median", 59.33, ORANGE),
        ("Causal Boxcar", 71.25, GRAY_LINE),
        ("Constant Causal EMA (S1)", 76.65, BLUE),
        ("Prop. 5 Hazard-Boost (S2+)", 81.86, TEAL),
        ("Single Frame (3-BB 1-f)", 84.22, PURPLE),
        ("Offline Zero-Phase bi-EMA", 84.03, TEAL),
    ]

    writer = MP4Writer("clip06_six_routes_and_hazard", poster_idx=min(95, n_out // 2))
    for f_idx in range(n_out):
        grow = min(1.0, (f_idx + 1) / (0.38 * n_out))
        q_max = min(5, int((f_idx / float(max(1, int(0.45 * n_out)))) * 5) + 1)
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 575, 800), "1. Six 1-fps Camera-Motion Routes vs. Controls (E7)")
        draw_card(d, (600, 10, 585, 800), "2. 5.32x Transition Hazard Surge Lifts Optimal Gain (E8)")
        draw_card(d, (1200, 10, 590, 800), "3. High-Motion Q5 Transition AP Across Filters (E9)")

        # Panel 1: Route minus control deltas
        d.text((28, 70), "Instrument AP change vs. matched control (pts):", font=get_font(18, True), fill=INK)
        zx = 415
        d.line([zx, 105, zx, 640], fill=INK, width=2)
        for ri, (rlab, dv, ptxt) in enumerate(routes):
            ry = 118 + ri * 74
            d.text((26, ry + 14), rlab, font=get_font(17, True), fill=INK, anchor="lm")
            bw = int(min(abs(dv), 12.0) / 12.0 * 145 * grow)
            if dv >= 0:
                d.rectangle([zx, ry + 2, zx + max(3, bw), ry + 28], fill=TEAL)
            else:
                d.rectangle([zx - max(4, bw), ry + 2, zx, ry + 28], fill=RED)
            d.text((430, ry + 14), f"{dv:+.2f} AP ({ptxt})", font=get_font(15, True), fill=RED if dv < -0.1 else MUTED, anchor="lm")
        d.rounded_rectangle([26, 655, 566, 790], radius=8, fill=ACC, outline=BORDER, width=2)
        d.multiline_text(
            (42, 670),
            "Result: 0 / 6 routes beat matched controls at 1 fps.\n"
            "• Specializing features to camera warps discards semantic\n"
            "  anatomy/tool cues (-11.8 AP negative transfer).",
            font=get_font(17, True), fill=INK, spacing=7,
        )

        # Panel 2: Hazard 5.32x + optimal gain a*
        gx0, gy0, gw, gh = 665, 98, 465, 430
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        xs = [gx0 + 35 + int(i / 4.0 * (gw - 70)) for i in range(5)]
        for i in range(5):
            d.text((xs[i], gy0 + gh + 22), f"Q{i+1}", font=get_font(17, True), fill=INK, anchor="mm")
        for i in range(q_max):
            bh = int((hz[i] / 16.0) * gh * 0.85)
            d.rectangle([xs[i] - 24, gy0 + gh - bh, xs[i] + 24, gy0 + gh], fill=(254, 218, 218), outline=RED, width=2)
            d.text((xs[i], gy0 + gh - bh - 14), f"{hz[i]:.1f}%", font=get_font(15, True), fill=RED, anchor="mm")
        for arr, col in [(a_r50, BLUE), (a_cnx, TEAL), (a_swn, PURPLE)]:
            pts = [(xs[i], gy0 + gh - int(((arr[i] - 0.45) / 0.20) * gh)) for i in range(q_max)]
            if len(pts) >= 2:
                d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=WHITE)
        d.multiline_text(
            (622, 578),
            "Property 5 Empirical Verification (97,766 pairs):\n"
            "• Red bars: Step tool-flip hazard surges 2.64% -> 14.07% (5.32x)\n"
            "• Curves: Optimal causal gain a*(m) INCREASES with motion:\n"
            "  - ResNet-50:  0.511 (Q1) -> 0.599 (Q5)\n"
            "  - ConvNeXt-T: 0.523 (Q1) -> 0.615 (Q5)\n"
            "  - Swin-T:     0.515 (Q1) -> 0.611 (Q5)",
            font=get_font(17, True), fill=INK, spacing=8,
        )

        # Panel 3: Q5 Transition AP across 7 filter regimes
        d.text((1222, 70), "3-Backbone Q5 (>58.3 px/s) Transition Frame AP:", font=get_font(18, True), fill=INK)
        for fi, (flab, fval, fcol) in enumerate(filters):
            fy = 118 + fi * 76
            d.text((1222, fy), flab, font=get_font(17, True), fill=INK)
            bw = int(((fval - 40.0) / 50.0) * 440 * grow)
            d.rectangle([1222, fy + 26, 1222 + max(8, bw), fy + 50], fill=fcol)
            d.text((1232 + max(8, bw), fy + 38), f"{fval:.2f}%", font=get_font(17, True), fill=fcol, anchor="lm")
        draw_badge(d, 1222, 668, "Hazard-Boost S2+ beats Motion-Disc. S2- by +27.02 AP!", (226, 245, 241), TEAL)
        draw_badge(d, 1222, 712, "Offline bi-EMA hits 91.91% Q5 All & 96.10% Overall I-AP", ACC, BLUE)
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
    kf_imgs = zq["kf_imgs"]  # (6, 180, 320, 3) RGB
    T = len(frames_id)

    # Smoothly interpolate between nearest keyframes for continuous visual display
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
            # Hold crisp frame near keyframe, quick crossfade in between
            w_cf = np.clip((w - 0.35) / 0.30, 0.0, 1.0)
            img = ((1.0 - w_cf) * kf_imgs[pos - 1] + w_cf * kf_imgs[pos]).astype(np.uint8)
        interp_imgs.append(img)

    writer = MP4Writer("clip07_vid02_45s_timeline", poster_idx=min(130, int(n_out * 0.72)))
    for f_idx in range(n_out):
        t_float = (f_idx / float(max(1, n_out - 1))) * (T - 1)
        t = min(T - 1, int(round(t_float)))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)

        draw_card(d, (10, 10, 580, 800), "CholecT50 VID02 Live Clinical View (f1331–f1375)")
        draw_card(d, (605, 10, 1185, 800), "Synchronized 45-s Camera Flow & Recognition Probability Timelines")

        big = cv2.resize(interp_imgs[t], (548, 308), interpolation=cv2.INTER_CUBIC)
        im.paste(Image.fromarray(big), (26, 64))
        is_q5 = flow[t] > 58.3
        draw_badge(d, 26, 384, f"t = {t:02d}s (Frame {frames_id[t]}) | Flow: {flow[t]:.1f} px/s", (254, 226, 226) if is_q5 else ACC, RED if is_q5 else INK)
        if is_q5:
            draw_badge(d, 425, 384, "Q5 BURST!", RED, WHITE)

        # Live probability readout bars at current second t
        d.text((28, 434), f"Instantaneous Scores at t={t}s  (GT: scissors={int(gt_i[t])}, cut={int(gt_v[t])}):", font=get_font(17, True), fill=INK)
        cur_rows = [
            ("ResNet-50 (1-f)", r50_i[t], r50_v[t], RED),
            ("Motion-Disc. EMA", mdisc_i[t], mdisc_v[t], ORANGE),
            ("Ours 3-BB Online", on_i[t], on_v[t], BLUE),
            ("Ours 3-BB Offline", off_i[t], off_v[t], TEAL),
        ]
        for ri, (mname, pi, pv, col) in enumerate(cur_rows):
            ry = 468 + ri * 46
            d.text((28, ry + 12), mname, font=get_font(16, True), fill=INK, anchor="lm")
            d.rectangle([195, ry + 2, 195 + int(pi * 160), ry + 13], fill=col)
            d.rectangle([195, ry + 16, 195 + int(pv * 160), ry + 27], fill=col)
            d.text((368, ry + 14), f"I:{pi:.2f}  V:{pv:.2f}", font=get_font(15, True), fill=col, anchor="lm")

        # Keyframe strip at bottom left
        near_kf = int(np.argmin(np.abs(kf_rel - t)))
        for ki in range(6):
            kx = 24 + ki * 92
            thumb = cv2.resize(kf_imgs[ki], (86, 48))
            im.paste(Image.fromarray(thumb), (kx, 682))
            col_b = RED if ki == near_kf else BORDER
            d.rectangle([kx - 2, 680, kx + 88, 732], outline=col_b, width=3 if ki == near_kf else 1)
            d.text((kx + 43, 748), f"t={kf_rel[ki]}s", font=get_font(14, ki == near_kf), fill=INK, anchor="mm")
            d.text((kx + 43, 768), f"{flow[kf_rel[ki]]:.0f}px", font=get_font(13), fill=RED if flow[kf_rel[ki]] > 58.3 else MUTED, anchor="mm")

        # Right 3 stacked timelines
        tx0, tw = 695, 1065
        xs = [tx0 + int(i / float(T - 1) * tw) for i in range(T)]

        # Track 1: Flow
        y1, h1 = 76, 175
        d.rectangle([tx0, y1, tx0 + tw, y1 + h1], fill=WHITE, outline=BORDER, width=2)
        d.text((tx0 + 12, y1 + 10), "1-s RAFT Apparent Motion Magnitude (px/s)", font=get_font(17, True), fill=INK)
        q5_y = y1 + h1 - int(58.3 / 180.0 * (h1 - 30))
        d.line([tx0, q5_y, tx0 + tw, q5_y], fill=(245, 170, 170), width=2)
        d.text((tx0 + tw - 10, q5_y - 12), "Q5 threshold (58.3 px/s)", font=get_font(14, True), fill=RED, anchor="rm")
        fpts = [(xs[i], y1 + h1 - int(min(flow[i], 180.0) / 180.0 * (h1 - 30))) for i in range(t + 1)]
        if len(fpts) >= 2:
            d.line(fpts, fill=INK, width=3)
        d.line([xs[t], y1, xs[t], y1 + h1], fill=RED, width=2)

        # Track 2 & 3: Instrument (scissors) & Action Verb (cut)
        for tr_idx, (y0, h0, ttl, gt_arr, s_r50, s_md, s_on, s_off) in enumerate([
            (282, 215, "Surgical Instrument Presence: scissors (Probability)", gt_i, r50_i, mdisc_i, on_i, off_i),
            (528, 215, "Surgical Action Verb Presence: cut (Probability)", gt_v, r50_v, mdisc_v, on_v, off_v),
        ]):
            d.rectangle([tx0, y0, tx0 + tw, y0 + h0], fill=WHITE, outline=BORDER, width=2)
            for i in range(T - 1):
                if gt_arr[i] > 0.5:
                    d.rectangle([xs[i], y0 + 28, xs[i + 1], y0 + h0 - 2], fill=(232, 245, 238))
            d.text((tx0 + 12, y0 + 8), ttl + "  [Green band = Ground Truth Active]", font=get_font(17, True), fill=INK)
            d.line([tx0, y0 + 28 + (h0 - 32) // 2, tx0 + tw, y0 + 28 + (h0 - 32) // 2], fill=(220, 228, 236), width=1)
            for arr, col, lw in [(s_r50, RED, 2), (s_md, ORANGE, 3), (s_on, BLUE, 4), (s_off, TEAL, 4)]:
                pts = [(xs[i], y0 + h0 - 4 - int(np.clip(arr[i], 0, 1) * (h0 - 36))) for i in range(t + 1)]
                if len(pts) >= 2:
                    d.line(pts, fill=col, width=lw)
            d.line([xs[t], y0, xs[t], y0 + h0], fill=RED, width=2)

        # Legend at bottom right
        lx = tx0
        for lab, col in [("ResNet-50 (1-f dropout)", RED), ("Motion-Discounted EMA (transition lag)", ORANGE), ("Ours 3-BB Online Causal", BLUE), ("Ours 3-BB Offline bi-EMA", TEAL)]:
            d.rectangle([lx, 764, lx + 20, 778], fill=col)
            d.text((lx + 26, 771), lab, font=get_font(16, True), fill=INK, anchor="lm")
            lx += int(d.textlength(lab, font=get_font(16, True))) + 52
        writer.write(im)
    writer.close()


def gen_clip08(duration_s: float):
    """Clip 08: Six Real High-Motion Clinical Action-Triplet Sequences (alternating t-1 / t + RAFT flow + probabilities)."""
    n_out = max(90, int(round(duration_s * FPS)))
    ag = np.load(ROOT / "results/fusion_and_hazard/action_gallery.npz", allow_pickle=True)
    imgs_prev = ag["imgs_prev"]  # (6, 180, 320, 3) RGB
    imgs_curr = ag["imgs_curr"]
    flow_rgbs = ag["flow_rgbs"]
    flow_uvs = ag["flow_uvs"].astype(np.float32)  # (6, 12, 20, 2)
    meta = json.loads(str(ag["meta_json"]))

    # Pre-draw quiver arrows onto flow_rgbs
    flow_vis = []
    for idx in range(6):
        fv = flow_rgbs[idx].copy()
        uv = flow_uvs[idx]
        for r in range(0, 12, 2):
            for c in range(0, 20, 2):
                dx, dy = float(uv[r, c, 0]), float(uv[r, c, 1])
                p1 = (int((c + 0.5) * 16), int((r + 0.5) * 15))
                p2 = (int(np.clip(p1[0] + dx * 0.22, 0, 319)), int(np.clip(p1[1] + dy * 0.22, 0, 179)))
                cv2.arrowedLine(fv, p1, p2, (38, 53, 71), 1, cv2.LINE_AA, tipLength=0.35)
        flow_vis.append(fv)

    writer = MP4Writer("clip08_clinical_triplet_gallery", poster_idx=min(85, n_out // 2))
    for f_idx in range(n_out):
        # Alternate frame t-1 and frame t every 0.48s (12 frames) so camera jump is visually unmistakable!
        show_curr = ((f_idx // 12) % 2) == 1
        spot = min(5, int((f_idx / float(n_out)) * 6))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)

        for idx in range(6):
            r, c = divmod(idx, 3)
            bx, by = 10 + c * 596, 10 + r * 404
            m = meta[idx]
            is_spot = idx == spot
            hdr = f"{m['video']} f{m['frame']} | <{m['inst']}, {m['verb']}, {m['target']}> ({m['flow_med']:.0f} px/s)"
            draw_card(d, (bx, by, 586, 394), hdr, header_h=40)
            if is_spot:
                d.rounded_rectangle([bx, by, bx + 586, by + 394], radius=10, outline=BLUE, width=4)

            src = imgs_curr[idx] if show_curr else imgs_prev[idx]
            im.paste(Image.fromarray(cv2.resize(src, (272, 153))), (bx + 14, by + 50))
            im.paste(Image.fromarray(cv2.resize(flow_vis[idx], (272, 153))), (bx + 300, by + 50))
            tag = f"Frame t ({m['frame']})" if show_curr else f"Frame t-1 ({m['frame_prev']})"
            draw_badge(d, bx + 18, by + 168, tag, RED if show_curr else ACC, WHITE if show_curr else INK, w_pad=8, h=26, sz=14)
            draw_badge(d, bx + 304, by + 168, f"RAFT Flow {m['flow_med']:.0f} px/s", (254, 235, 215), ORANGE, w_pad=8, h=26, sz=14)

            # 3 task columns (Instrument, Verb, Triplet) x 4 methods
            tasks = [f"I: {m['inst']}", f"V: {m['verb']}", "IVT Triplet"]
            methods = [("R50 1-f", m["r50"], RED), ("M-Disc.", m["mdisc"], ORANGE), ("3-BB On", m["f3_on"], BLUE), ("3-BB Off", m["f3_off"], TEAL)]
            for ti, tname in enumerate(tasks):
                tx = bx + 16 + ti * 188
                d.text((tx, by + 214), tname, font=get_font(15, True), fill=INK)
                for mi, (mlab, vals, mcol) in enumerate(methods):
                    my = by + 240 + mi * 34
                    v = float(vals[ti])
                    d.text((tx, my + 9), mlab, font=get_font(13, mi >= 2), fill=MUTED if mi < 2 else INK, anchor="lm")
                    bw = int(np.clip(v, 0.0, 1.0) * 78)
                    d.rectangle([tx + 62, my + 1, tx + 140, my + 18], fill=(236, 241, 247))
                    d.rectangle([tx + 62, my + 1, tx + 62 + max(2, bw), my + 18], fill=mcol)
                    d.text((tx + 144, my + 9), f"{v:.2f}", font=get_font(13, True), fill=mcol, anchor="lm")
        writer.write(im)
    writer.close()


def gen_clip09(duration_s: float):
    """Clip 09: Equal-Budget M=3 Diversity, Parameter-Free vs Neural Sequence Heads, Q5 Calibration & Real-Time FPS (E9)."""
    n_out = max(75, int(round(duration_s * FPS)))
    ra = json.load(open(ROOT / "results/fusion_and_hazard/reviewer_ablation.json"))
    gs = ra["gain_sensitivity"]
    gains = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    off_i_curve = [gs["off_i"][str(g)]["mean"] * 100 for g in gains]
    on_i_curve = [gs["on_i"][str(g)]["mean"] * 100 for g in gains]

    writer = MP4Writer("clip09_ablation_and_sota", poster_idx=min(85, n_out // 2))
    for f_idx in range(n_out):
        grow = min(1.0, (f_idx + 1) / (0.38 * n_out))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 880, 392), "1. Equal-Budget Diversity (M=3 Models, 5/5 Folds) & Q5 Calibration")
        draw_card(d, (905, 10, 885, 392), "2. Score Filtering vs. Neural Sequence/Relational Heads (CholecT50)")
        draw_card(d, (10, 416, 880, 394), "3. Temporal Gain Sensitivity Plateau a in [0.05, 1.0]")
        draw_card(d, (905, 416, 885, 394), "4. Single-GPU A100 Throughput & Real-Time Deployment Budget")

        # Panel 1: Equal budget M=3 + Q5 Verb ECE
        eq_rows = [
            ("3xResNet-50 Homog. (Online)", 93.79, GRAY_LINE),
            ("R50+CNX+Swin Het. (Online)", 95.19, BLUE),
            ("3xResNet-50 Homog. (Offline)", 94.62, GRAY_LINE),
            ("R50+CNX+Swin Het. (Offline)", 95.92, TEAL),
        ]
        d.text((28, 64), "Instrument AP (M=3 networks): +1.41 Online (p=0.008), +1.30 Offline (p=0.030)", font=get_font(16, True), fill=INK)
        for ei, (elab, eval_, ecol) in enumerate(eq_rows):
            ey = 98 + ei * 38
            d.text((28, ey + 11), elab, font=get_font(15, "Het" in elab), fill=INK, anchor="lm")
            bw = int(((eval_ - 90.0) / 7.0) * 320 * grow)
            d.rectangle([285, ey, 285 + bw, ey + 22], fill=ecol)
            d.text((295 + bw, ey + 11), f"{eval_:.2f}%", font=get_font(15, True), fill=ecol, anchor="lm")

        d.text((28, 262), "Q5 High-Motion 10-Verb Calibration Error (15-bin ECE, -84%):", font=get_font(16, True), fill=INK)
        ece_rows = [("Swin-T (1-f)", 0.0312, RED), ("ResNet-50 (1-f)", 0.0298, ORANGE), ("3-BB Online EMA", 0.0055, BLUE), ("3-BB Offline bi-EMA", 0.0051, TEAL)]
        for ci, (clab, cval, ccol) in enumerate(ece_rows):
            cx = 28 + ci * 212
            d.rounded_rectangle([cx, 294, cx + 198, 382], radius=8, fill=WHITE, outline=BORDER, width=2)
            d.text((cx + 99, 322), f"{cval:.4f}", font=get_font(24, True), fill=ccol, anchor="mm")
            d.text((cx + 99, 358), clab, font=get_font(15, True), fill=INK, anchor="mm")

        # Panel 2: Neural decoders vs Ours on identical 3-BB features
        dec_rows = [
            ("MS-TCN (2-stage TeCNO, Off)", 84.11, 58.50, 20.78, RED),
            ("Causal GRU (2-layer, On)", 94.06, 69.23, 34.24, GRAY_LINE),
            ("Bi-Transformer (6-head, Off)", 93.99, 69.00, 34.52, GRAY_LINE),
            ("RTAD Standalone (Offline)", 94.00, 69.48, 35.32, ORANGE),
            ("Ours 3-BB Online EMA+RTAD", 95.43, 71.28, 38.86, BLUE),
            ("Ours 3-BB MS bi-EMA+hCal", 96.05, 72.12, 39.86, TEAL),
            ("Ours CNX+Swin bi-EMA+hCal", 95.88, 71.77, 40.38, TEAL),
        ]
        d.text((925, 64), "Identical 3-Backbone Features (AP_I / AP_V / AP_IVT %):", font=get_font(16, True), fill=INK)
        for di, (dlab, vi, vv, vivt, dcol) in enumerate(dec_rows):
            dy = 98 + di * 41
            d.text((925, dy + 12), dlab, font=get_font(15, "Ours" in dlab), fill=INK, anchor="lm")
            bw = int((vivt / 43.0) * 300 * grow)
            d.rectangle([1200, dy + 2, 1200 + bw, dy + 23], fill=dcol)
            d.text((1210 + bw, dy + 12), f"I:{vi:.1f} | V:{vv:.1f} | IVT:{vivt:.2f}%", font=get_font(14, True), fill=dcol, anchor="lm")

        # Panel 3: Gain sensitivity plateau
        gx0, gy0, gw, gh = 84, 482, 765, 250
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        p0 = gx0 + int((0.20 - 0.05) / 0.95 * gw)
        p1 = gx0 + int((0.55 - 0.05) / 0.95 * gw)
        d.rectangle([p0, gy0 + 2, p1, gy0 + gh - 2], fill=(230, 245, 240))
        d.text(((p0 + p1) // 2, gy0 + 22), "Flat Optimality Plateau a in [0.20, 0.55] (<0.3 AP var.)", font=get_font(15, True), fill=TEAL, anchor="mm")
        n_pts = max(2, int(round(grow * len(gains))))
        for arr, col, lab in [(off_i_curve, TEAL, "3-BB Offline bi-EMA (peaks 96.05%)"), (on_i_curve, BLUE, "3-BB Online Causal EMA (peaks 95.43%)")]:
            pts = [(gx0 + int((gains[i] - 0.05) / 0.95 * gw), gy0 + gh - int((max(arr[i], 86.0) - 86.0) / 11.5 * gh)) for i in range(n_pts)]
            d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col, outline=WHITE)
        for g_v in [0.05, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
            xx = gx0 + int((g_v - 0.05) / 0.95 * gw)
            d.text((xx, gy0 + gh + 18), f"{g_v}", font=get_font(14), fill=INK, anchor="mm")
        d.text((gx0 + gw // 2, gy0 + gh + 46), "Temporal EMA Gain a  (Teal = Offline bi-EMA | Blue = Online EMA)", font=get_font(16, True), fill=INK, anchor="mm")

        # Panel 4: Latency & FPS
        fps_rows = [
            ("ConvNeXt-Tiny (27.9M, 6.93 ms)", 144.4, BLUE),
            ("ResNet-50 (23.8M, 7.83 ms)", 127.7, BLUE),
            ("Swin-Tiny (27.6M, 15.29 ms)", 65.4, PURPLE),
            ("2-BB CNX+Swin Fusion (22.2 ms)", 45.0, TEAL),
            ("3-BB Full R50+CNX+Swin (30.1 ms)", 33.3, TEAL),
        ]
        for li, (llab, lfps, lcol) in enumerate(fps_rows):
            ly = 476 + li * 54
            d.text((925, ly + 13), llab, font=get_font(16, li >= 3), fill=INK, anchor="lm")
            bw = int((lfps / 155.0) * 355 * grow)
            d.rectangle([1255, ly, 1255 + bw, ly + 26], fill=lcol)
            d.text((1265 + bw, ly + 13), f"{lfps:.1f} FPS", font=get_font(16, True), fill=lcol, anchor="lm")
        draw_badge(d, 925, 752, "Exceeds 25-30 Hz live surgical video rate (>675 FPS batched offline)", (226, 245, 241), TEAL)
        writer.write(im)
    writer.close()


def main():
    manifest = json.loads((HERE / "build/manifest.json").read_text(encoding="utf-8"))
    durs = {s["clip"]: float(s["duration"]) + 0.5 for s in manifest["slides"] if s.get("clip")}
    gen_clip05(durs.get("clip05_motion_drop_blur", 25.0))
    gen_clip06(durs.get("clip06_six_routes_and_hazard", 27.0))
    gen_clip07(durs.get("clip07_vid02_45s_timeline", 25.0))
    gen_clip08(durs.get("clip08_clinical_triplet_gallery", 23.0))
    gen_clip09(durs.get("clip09_ablation_and_sota", 24.0))


if __name__ == "__main__":
    main()
