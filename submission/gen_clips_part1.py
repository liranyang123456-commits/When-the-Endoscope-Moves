"""Generate dynamic sequence clips 01-04 from real StereoMIS surgical videos, Simulator v3, and SimTraj-Bench."""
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import stereomis_gt as g
from clip_utils import (
    ACC, ACC_DARK, BLUE, BORDER, CARD_BG, CH, CW, FPS, GRAY_LINE, INK, MUTED,
    ORANGE, PURPLE, RED, TEAL, WHITE, MP4Writer, draw_badge, draw_card,
    enhance_endoscope_rgb, flow_to_rgb_and_quiver, get_font,
)
from egomotion import surg_sim as SS
from egomotion.ego_estimator import aperture_mask, apply_h, estimate_ego_motion
from stereomis_trajectory import apply_H_pts, gt_camera_homography, mask_centroid_and_tip


def load_stereomis_window(seq_name: str, start_frame: int, dur_s: float = 5.0):
    """Decode rectified RGB frames, tool masks, 20-Hz chained warps, 1-s warps, and da Vinci GT trajectories."""
    deltas = json.loads((ROOT / "results/stereomis/gt1s_aligned/deltas.json").read_text())
    dl = int(deltas[seq_name])
    vdir = ROOT / "data/raw/stereomis_x/StereoMIS_0_0_1" / seq_name
    mdir = ROOT / "data/raw/stereomis_meta/StereoMIS_0_0_1" / seq_name
    calib = json.loads((ROOT / f"results/stereomis/calib_{seq_name}.json").read_text())
    oc = calib["official_convention"]
    rc = g.Rectifier(g.read_calib(mdir / "StereoCalibration.ini"), oc["left_half"] == "bottom")
    poses = g.read_poses(mdir / "groundtruth.txt")
    Z = np.load(ROOT / f"results/stereomis/gt1s/pairs_{seq_name}.npz")
    fps = float(Z["fps"])
    K480, R1 = Z["K480"], Z["R1"]
    d_vals = Z["D"][np.isfinite(Z["D"]) & (Z["D"] > 10.0) & (Z["D"] < 250.0)]
    z_med = float(np.median(d_vals)) if len(d_vals) > 0 else 75.0

    step_20 = max(1, int(round(fps / 20.0)))
    win_frames = int(round(dur_s * fps))
    pts_20 = list(range(start_frame, start_frame + win_frames, step_20))
    if pts_20[-1] != start_frame + win_frames:
        pts_20.append(start_frame + win_frames)

    mp4 = list(vdir.glob("*.mp4"))[0]
    cap = cv2.VideoCapture(str(mp4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, pts_20[0])
    rgbs, grays, masks, tips, cens = [], [], [], [], []
    cur = pts_20[0]
    want = set(pts_20)
    fmap_rgb, fmap_gray = {}, {}
    while cur <= pts_20[-1]:
        if cur in want:
            ok, fr = cap.read()
            if not ok:
                break
            L, _ = rc.split(fr)
            rect_bgr = rc.rect(L, 0)
            fmap_rgb[cur] = enhance_endoscope_rgb(rect_bgr)
            fmap_gray[cur] = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        else:
            if not cap.grab():
                break
        cur += 1
    cap.release()

    pts_20 = [p for p in pts_20 if p in fmap_rgb and (p + dl) in poses]
    last_tip, last_cen, last_mask = None, None, np.zeros((g.H480, g.W480), dtype=np.uint8)
    for p in pts_20:
        rgbs.append(fmap_rgb[p])
        grays.append(fmap_gray[p])
        mp = None
        for cand in (p, p - 1, p + 1):
            cp = vdir / "masks" / f"{cand:06d}l.png"
            if cp.exists():
                mp = cp
                break
        if mp is not None:
            mraw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            inst = cv2.resize((mraw < 128).astype(np.uint8), (g.W480, g.H480), interpolation=cv2.INTER_NEAREST)
            _, cen, tip = mask_centroid_and_tip(mp, g.H480, g.W480)
            if tip is not None:
                last_tip, last_cen, last_mask = tip, cen, inst
        masks.append(last_mask.copy())
        tips.append(last_tip.copy() if last_tip is not None else np.array([300.0, 240.0]))
        cens.append(last_cen.copy() if last_cen is not None else np.array([300.0, 240.0]))

    H_gt = [np.eye(3)]
    H_20 = [np.eye(3)]
    for j in range(len(pts_20) - 1):
        u, v = pts_20[j], pts_20[j + 1]
        Hg = gt_camera_homography(poses[u + dl], poses[v + dl], K480, R1, z_med, oc["convention"], oc["trans_scale_to_mm"])
        H_gt.append((Hg @ H_gt[-1]) / (Hg @ H_gt[-1])[2, 2])
        ap = aperture_mask(grays[j])
        est = estimate_ego_motion(grays[j], grays[j + 1], valid=ap)
        Hs = est.H if (est.ok and est.H is not None and np.isfinite(est.H).all()) else np.eye(3)
        H_20.append((Hs @ H_20[-1]) / (Hs @ H_20[-1])[2, 2])

    kf = list(range(0, len(pts_20), 20))
    if kf[-1] != len(pts_20) - 1:
        kf.append(len(pts_20) - 1)
    H_1s_kf = [np.eye(3)]
    for j in range(len(kf) - 1):
        u_i, v_i = kf[j], kf[j + 1]
        ap = aperture_mask(grays[u_i])
        est = estimate_ego_motion(grays[u_i], grays[v_i], valid=ap)
        Hs = est.H if (est.ok and est.H is not None and np.isfinite(est.H).all()) else np.eye(3)
        H_1s_kf.append((Hs @ H_1s_kf[-1]) / (Hs @ H_1s_kf[-1])[2, 2])

    center = np.array([[g.W480 * 0.5, g.H480 * 0.5]], dtype=np.float64)
    cam_gt_xy = np.array([apply_H_pts(np.linalg.inv(H), center)[0] - center[0] for H in H_gt])
    cam_20_xy = np.array([apply_H_pts(np.linalg.inv(H), center)[0] - center[0] for H in H_20])
    cam_1s_xy = np.array([apply_H_pts(np.linalg.inv(H), center)[0] - center[0] for H in H_1s_kf])

    tips_arr = np.stack(tips)
    tip_raw = tips_arr - tips_arr[0:1]
    tip_gt = np.array([apply_H_pts(np.linalg.inv(H_gt[i]), tips_arr[i:i+1])[0] for i in range(len(pts_20))])
    tip_gt = tip_gt - tip_gt[0:1]
    tip_20 = np.array([apply_H_pts(np.linalg.inv(H_20[i]), tips_arr[i:i+1])[0] for i in range(len(pts_20))])
    tip_20 = tip_20 - tip_20[0:1]

    return {
        "seq": seq_name, "start": start_frame, "rgbs": rgbs, "grays": grays, "masks": masks,
        "tips": tips_arr, "H_gt": H_gt, "H_20": H_20, "kf": kf,
        "cam_gt": cam_gt_xy, "cam_20": cam_20_xy, "cam_1s": cam_1s_xy,
        "tip_raw": tip_raw, "tip_gt": tip_gt, "tip_20": tip_20,
    }


def gen_clip01(duration_s: float):
    """Clip 01: Live surgical video + dense optical flow + non-planar residual & CholecT50 E1 stats."""
    n_out = max(75, int(round(duration_s * FPS)))
    wdata = load_stereomis_window("P2_2", 448, dur_s=5.0)
    rgbs, grays, masks = wdata["rgbs"], wdata["grays"], wdata["masks"]
    M = len(rgbs) - 1
    flows, res_flows, flow_meds, res_meds = [], [], [], []
    fb_cfg = dict(pyr_scale=0.5, levels=3, winsize=21, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    yy, xx = np.mgrid[0:240, 0:300].astype(np.float32)
    pts_grid = np.stack([xx * 2.0, yy * 2.0], axis=-1).reshape(-1, 2)
    for j in range(M):
        g0 = cv2.resize(grays[j], (300, 240))
        g1 = cv2.resize(grays[j + 1], (300, 240))
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, **fb_cfg) * 2.0
        ap = aperture_mask(grays[j])
        est = estimate_ego_motion(grays[j], grays[j + 1], valid=ap)
        if est.ok and est.H is not None:
            wpts = apply_H_pts(est.H, pts_grid).reshape(240, 300, 2) - pts_grid.reshape(240, 300, 2)
        else:
            wpts = np.zeros_like(fl)
        rf = fl - wpts
        flows.append(flow_to_rgb_and_quiver(fl, max_mag=22.0, step=18))
        res_flows.append(flow_to_rgb_and_quiver(rf, max_mag=14.0, step=18))
        flow_meds.append(float(np.median(np.linalg.norm(fl, axis=-1))))
        res_meds.append(float(np.median(np.linalg.norm(rf, axis=-1))))

    writer = MP4Writer("clip01_problem_entanglement", poster_idx=min(55, n_out // 2))
    for f_idx in range(n_out):
        k = (f_idx // 2) % M
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 580, 560), "1. Live Endoscope & Tool Mask (StereoMIS P2_2)")
        draw_card(d, (605, 10, 580, 560), "2. Entangled Apparent Dense Optical Flow F(x)")
        draw_card(d, (1200, 10, 590, 560), "3. Residual Non-Planar Motion |F(x) - W_H(x)|")

        fr = rgbs[k].copy()
        cnts, _ = cv2.findContours(masks[k], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(fr, cnts, -1, (20, 210, 175), 3, cv2.LINE_AA)
        im.paste(Image.fromarray(cv2.resize(fr, (550, 440))), (25, 65))
        im.paste(Image.fromarray(cv2.resize(flows[k], (550, 440))), (620, 65))
        im.paste(Image.fromarray(cv2.resize(res_flows[k], (560, 440))), (1215, 65))

        draw_badge(d, 30, 518, f"Step t={(k*0.05):.2f}s | Tool contour overlaid", ACC, INK)
        draw_badge(d, 625, 518, f"Step flow: {flow_meds[k]*20:.0f} px/s equiv.", (254, 235, 215), ORANGE)
        draw_badge(d, 1220, 518, f"Tool + tissue residual: {res_meds[k]*20:.0f} px/s", (232, 245, 242), TEAL)

        draw_card(d, (10, 585, 1780, 225), "CholecT50 Clinical Motion Audit Across All 100,801 Frame Pairs (Experiment E1)")
        stats = [
            ("25.7 px/s", "Median 1-s apparent flow", "90th / 99th pct: 89.5 / 231 px", BLUE),
            ("0.000", "Median strictly static share", "Static majority in only 0.2% of pairs", RED),
            ("38.1%", "Pairs with majority 1-warp coherence", "c4 >= 0.5 (median c4 = 0.44)", ORANGE),
            ("5.7 px/s", "Median non-planar residual flow", "Deformable tissue + articulating tools", TEAL),
        ]
        prog = min(1.0, (f_idx + 1) / (0.45 * n_out))
        for si, (val, l1, l2, col) in enumerate(stats):
            bx = 35 + si * 438
            d.rounded_rectangle([bx, 642, bx + 415, 792], radius=8, fill= WHITE, outline=BORDER, width=2)
            d.rectangle([bx, 642, bx + int(415 * prog), 650], fill=col)
            d.text((bx + 20, 684), val, font=get_font(36, True), fill=col, anchor="lm")
            d.text((bx + 20, 732), l1, font=get_font(20, True), fill=INK, anchor="lm")
            d.text((bx + 20, 764), l2, font=get_font(17, False), fill=MUTED, anchor="lm")
        writer.write(im)
    writer.close()


def _draw_xy_plot(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], series: list[tuple[np.ndarray, tuple, int, str]], upto: int, title: str):
    x, y, w, h = box
    d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=WHITE, outline=BORDER, width=2)
    d.text((x + 14, y + 10), title, font=get_font(18, True), fill=INK)
    all_pts = np.concatenate([pts for pts, _, _, _ in series if len(pts) > 0], axis=0)
    xmin, ymin = all_pts.min(axis=0) - 12.0
    xmax, ymax = all_pts.max(axis=0) + 12.0
    span = max(xmax - xmin, ymax - ymin, 20.0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    px0, py0, pw, ph = x + 18, y + 38, w - 36, h - 72
    d.line([px0, py0 + ph // 2, px0 + pw, py0 + ph // 2], fill=(230, 236, 242), width=1)
    d.line([px0 + pw // 2, py0, px0 + pw // 2, py0 + ph], fill=(230, 236, 242), width=1)

    def to_px(pt):
        u = px0 + int((pt[0] - (cx - 0.5 * span)) / span * pw)
        v = py0 + int((pt[1] - (cy - 0.5 * span)) / span * ph)
        return (max(px0, min(px0 + pw, u)), max(py0, min(py0 + ph, v)))

    lx = px0
    for pts, col, lw, lab in series:
        n = min(len(pts), max(1, upto))
        mapped = [to_px(p) for p in pts[:n]]
        if len(mapped) >= 2:
            d.line(mapped, fill=col, width=lw)
        ex, ey = mapped[-1]
        d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=col, outline=WHITE)
        d.rectangle([lx, y + h - 26, lx + 14, y + h - 14], fill=col)
        d.text((lx + 20, y + h - 20), lab, font=get_font(15, True), fill=INK, anchor="lm")
        lx += int(d.textlength(lab, font=get_font(15, True))) + 42


def gen_clip02(duration_s: float):
    """Clip 02: 20-Hz Homography Chaining vs 1-s Direct Warps on StereoMIS (raw vs stabilized video + live trajectories)."""
    n_out = max(75, int(round(duration_s * FPS)))
    wdata = load_stereomis_window("P2_2", 448, dur_s=5.0)
    rgbs, masks, tips = wdata["rgbs"], wdata["masks"], wdata["tips"]
    H_20 = wdata["H_20"]
    N = len(rgbs)

    # Pre-warp stabilized tissue-frame views
    stab_rgbs = []
    stab_tips = []
    for i in range(N):
        Hinv = np.linalg.inv(H_20[i])
        Hinv = Hinv / Hinv[2, 2]
        warped = cv2.warpPerspective(rgbs[i], Hinv, (g.W480, g.H480), borderValue=(238, 243, 248))
        stab_rgbs.append(warped)
        stab_tips.append(apply_H_pts(Hinv, tips[i:i + 1])[0])
    stab_tips = np.stack(stab_tips)
    # Dense 1-s linearly interpolated trajectory for frame-by-frame plotting
    kf = wdata["kf"]
    cam_1s_dense = np.zeros_like(wdata["cam_gt"])
    for j in range(len(kf) - 1):
        a, b = kf[j], kf[j + 1]
        for t in range(a, b + 1):
            w = (t - a) / max(1, b - a)
            cam_1s_dense[t] = (1 - w) * wdata["cam_1s"][j] + w * wdata["cam_1s"][j + 1]

    writer = MP4Writer("clip02_20hz_vs_1s_stabilization", poster_idx=min(80, n_out // 2))
    cycle = int(5.5 * FPS)
    for f_idx in range(n_out):
        prog = (f_idx % cycle) / float(cycle - 1)
        k = min(N - 1, int(round(prog * (N - 1))))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)

        draw_card(d, (10, 10, 565, 535), "Raw Endoscope Frame & Camera-Frame Tip Path")
        draw_card(d, (590, 10, 565, 535), "20-Hz Inverse-Warp Stabilized Tissue Frame")
        draw_card(d, (1170, 10, 620, 800), "Live 5-s Trajectory vs. da Vinci Xi Kinematics")

        raw_v = rgbs[k].copy()
        cnts, _ = cv2.findContours(masks[k], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(raw_v, cnts, -1, (255, 180, 90), 2, cv2.LINE_AA)
        for j in range(1, k + 1):
            p1 = tuple(np.round(tips[j - 1]).astype(int))
            p2 = tuple(np.round(tips[j]).astype(int))
            cv2.line(raw_v, p1, p2, (220, 48, 48), 3, cv2.LINE_AA)
        cv2.circle(raw_v, tuple(np.round(tips[k]).astype(int)), 7, (220, 48, 48), -1, cv2.LINE_AA)

        st_v = stab_rgbs[k].copy()
        for j in range(1, k + 1):
            p1 = (int(np.clip(stab_tips[j - 1, 0], 0, 599)), int(np.clip(stab_tips[j - 1, 1], 0, 479)))
            p2 = (int(np.clip(stab_tips[j, 0], 0, 599)), int(np.clip(stab_tips[j, 1], 0, 479)))
            cv2.line(st_v, p1, p2, (20, 148, 130), 3, cv2.LINE_AA)
        cv2.circle(st_v, (int(np.clip(stab_tips[k, 0], 0, 599)), int(np.clip(stab_tips[k, 1], 0, 479))), 7, (20, 148, 130), -1, cv2.LINE_AA)

        im.paste(Image.fromarray(cv2.resize(raw_v, (535, 428))), (25, 62))
        im.paste(Image.fromarray(cv2.resize(st_v, (535, 428))), (605, 62))
        draw_badge(d, 25, 500, f"Uncompensated tip ATE: 237.3 px | t={k*0.05:.2f}s", (254, 226, 226), RED)
        draw_badge(d, 605, 500, "20-Hz Stabilized tip ATE: 25.7 px (-89.2% on clip)", (226, 245, 241), TEAL)

        _draw_xy_plot(
            d, (1190, 66, 580, 350),
            [(wdata["cam_gt"], BLUE, 4, "da Vinci GT"), (cam_1s_dense, RED, 3, "1-s Direct"), (wdata["cam_20"], TEAL, 4, "20-Hz Chained")],
            k + 1, "Camera Trajectory in Tissue Plane (px)",
        )
        _draw_xy_plot(
            d, (1190, 434, 580, 356),
            [(wdata["tip_gt"], BLUE, 4, "Kinematics GT"), (wdata["tip_raw"], RED, 3, "Raw Tip"), (wdata["tip_20"], TEAL, 4, "20-Hz Compensated")],
            k + 1, "Surgical Instrument Distal-Tip Trajectory (px)",
        )

        draw_card(d, (10, 560, 1145, 250), "Pooled Benchmark Across 10 Synchronized StereoMIS Sequences (180 Windows, E2)")
        bars = [
            ("5-s Camera ATE (all 180 windows)", 104.44, 103.21, 41.64, "-60.1% (skill 0.601)"),
            ("5-s Camera ATE (fast >=80 px)", 271.56, 264.20, 85.23, "-68.6% (skill 0.686)"),
            ("Moving Instrument Centroid ATE", 167.29, 216.26, 102.85, "-38.5% (1-s hurts!)"),
        ]
        for bi, (lbl, v_raw, v_1s, v_20, note) in enumerate(bars):
            by = 618 + bi * 62
            d.text((28, by + 14), lbl, font=get_font(18, True), fill=INK, anchor="lm")
            mx = 280.0
            x0 = 375
            d.rectangle([x0, by, x0 + int(v_raw / mx * 430), by + 13], fill=GRAY_LINE)
            d.rectangle([x0, by + 15, x0 + int(min(v_1s, mx) / mx * 430), by + 28], fill=RED)
            d.rectangle([x0, by + 30, x0 + int(v_20 / mx * 430), by + 43], fill=TEAL)
            d.text((825, by + 20), f"{v_raw:.1f} -> {v_20:.1f} px  ({note})", font=get_font(17, True), fill=TEAL, anchor="lm")
        writer.write(im)
    writer.close()


def gen_clip03(duration_s: float):
    """Clip 03: Low-Speed Organ-Drift Boundary (StereoMIS calm clip) + Simulator v3 Spatial-Support Sweep (E2-E3)."""
    n_out = max(75, int(round(duration_s * FPS)))
    wdata = load_stereomis_window("P2_1", 3056, dur_s=5.0)
    rgbs, grays = wdata["rgbs"], wdata["grays"]
    N = len(rgbs) - 1
    fb_cfg = dict(pyr_scale=0.5, levels=3, winsize=21, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    drift_vis = []
    for j in range(N):
        fr = rgbs[j].copy()
        fl = cv2.calcOpticalFlowFarneback(cv2.resize(grays[j], (300, 240)), cv2.resize(grays[j + 1], (300, 240)), None, **fb_cfg) * 2.0
        for yy in range(20, 240, 24):
            for xx in range(20, 300, 24):
                dx, dy = float(fl[yy, xx, 0]), float(fl[yy, xx, 1])
                p1 = (xx * 2, yy * 2)
                p2 = (int(np.clip(xx * 2 + dx * 6.0, 0, 599)), int(np.clip(yy * 2 + dy * 6.0, 0, 479)))
                cv2.arrowedLine(fr, p1, p2, (255, 215, 70), 2, cv2.LINE_AA, tipLength=0.35)
        drift_vis.append(fr)

    tex_p = sorted((ROOT / "data/smoke/data/VID02").glob("*.png"))[0]
    tex = cv2.resize(cv2.imread(str(tex_p)), (320, 240))
    alphas = [1.0, 0.6, 0.4, 0.3, 0.2, 0.0]
    sim_frames_by_a = {}
    for a in alphas:
        cfg = SS.SceneConfig(seed=42, n_frames=20, ego_level=2, static_ratio=a, deform="breathing", deform_mag=5.5, instruments=["sweep"], still_jitter=1.0)
        cl = SS.render_clip(cfg, tex)
        vis_list = []
        for fr_bgr, rmask in zip(cl["frames"], cl["static_masks"]):
            rgb = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB).copy()
            ov = rgb.copy()
            ov[rmask > 0] = (0.45 * ov[rmask > 0] + 0.55 * np.array([45, 135, 235])).astype(np.uint8)
            vis_list.append(ov)
        sim_frames_by_a[a] = vis_list

    skill_exact = [0.76, 0.65, 0.50, 0.40, 0.26, 0.18]
    skill_jit1 = [0.62, 0.55, 0.43, 0.34, 0.27, 0.18]
    skill_jit2 = [0.40, 0.37, 0.33, 0.27, 0.27, 0.18]
    skill_unet = [0.45, 0.52, 0.49, 0.51, 0.48, 0.48]

    writer = MP4Writer("clip03_organ_drift_boundary", poster_idx=min(75, n_out // 2))
    for f_idx in range(n_out):
        k = (f_idx // 2) % N
        ai = min(len(alphas) - 1, int((f_idx / float(n_out)) * len(alphas)))
        a_val = alphas[ai]
        sf = sim_frames_by_a[a_val][(f_idx // 2) % 20]

        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 575, 800), "1. In-Vivo Organ Drift Dominates Calm Camera (E2)")
        draw_card(d, (600, 10, 575, 800), "2. Simulator v3 Shrinking Rigid Support R (E3)")
        draw_card(d, (1190, 10, 600, 800), "3. Identifiability Collapse Across Still Ratio alpha")

        im.paste(Image.fromarray(cv2.resize(drift_vis[k], (545, 436))), (25, 64))
        draw_badge(d, 25, 514, "StereoMIS P2_1: True camera ATE = 13.7 px", ACC, BLUE)
        draw_badge(d, 25, 554, "Fitted warp ATE = 33.7 px (1-s) / 42.9 px (20-Hz)", (254, 226, 226), RED)
        d.multiline_text(
            (28, 606),
            "Property 3 (Dominant Coherent Motion):\n"
            "• Living organs drift at 6.3–12.9 px/s (breathing/peristalsis)\n"
            "• When v_cam < v_tis, RANSAC locks onto moving tissue\n"
            "• Direct 1-s warps fail across 75.5% of CholecT50 (<50 px)\n"
            "• Positive skill requires camera speed > tissue drift",
            font=get_font(18), fill=INK, spacing=9,
        )

        im.paste(Image.fromarray(cv2.resize(sf, (545, 408))), (615, 64))
        draw_badge(d, 615, 490, f"Active Still Ratio alpha = |R|/|Omega| = {a_val:.1f} (blue = rigid R)", ACC, BLUE)
        draw_badge(d, 615, 530, f"Blind RANSAC skill @ 1-px jitter: {skill_jit1[ai]:.2f} | 2-px: {skill_jit2[ai]:.2f}", (254, 235, 215), ORANGE)
        d.multiline_text(
            (618, 586),
            "Property 2 (Spatial-Support Variance Bound):\n"
            "• Without a rigid still set R, H is algebraically non-unique\n"
            "• Estimation variance scales as kappa(J_R)^2 / (n_R Var_x(R))\n"
            "• Quasi-static 2-px tissue jitter cuts RANSAC skill .76 -> .40\n"
            "• Foreground parallax (0.5x–2.0x) leaves hierarchy unchanged",
            font=get_font(18), fill=INK, spacing=9,
        )

        # Animated line chart on right card
        gx0, gy0, gw, gh = 1245, 110, 510, 470
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        for yv in [0.0, 0.2, 0.4, 0.6, 0.8]:
            yy = gy0 + gh - int(yv / 0.85 * gh)
            d.line([gx0, yy, gx0 + gw, yy], fill=(232, 238, 245), width=1)
            d.text((gx0 - 10, yy), f"{yv:.1f}", font=get_font(16), fill=MUTED, anchor="rm")
        xs = [gx0 + 25 + int(i / 5.0 * (gw - 50)) for i in range(6)]
        for i, av in enumerate(alphas):
            d.text((xs[i], gy0 + gh + 22), f"{av:.1f}", font=get_font(16, i == ai), fill=INK, anchor="mm")
        d.text((gx0 + gw // 2, gy0 + gh + 52), "Rigid background still ratio alpha", font=get_font(18, True), fill=INK, anchor="mm")

        for arr, col, lab, ly in [
            (skill_exact, BLUE, "RANSAC (exact still R)", 660),
            (skill_jit1, TEAL, "RANSAC (1-px tissue jitter)", 695),
            (skill_jit2, RED, "RANSAC (2-px tissue jitter)", 730),
            (skill_unet, PURPLE, "Learned UNet regressor", 765),
        ]:
            pts = [(xs[i], gy0 + gh - int(arr[i] / 0.85 * gh)) for i in range(ai + 1)]
            if len(pts) >= 2:
                d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=WHITE)
            d.line([1235, ly, 1275, ly], fill=col, width=4)
            d.text((1290, ly), f"{lab}: {arr[ai]:.2f}", font=get_font(18, True), fill=INK, anchor="lm")
        writer.write(im)
    writer.close()


def gen_clip04(duration_s: float):
    """Clip 04: 6-Class Articulated Surgical Motion Patterns Playing Simultaneously on SimTraj-Bench (E4)."""
    n_out = max(75, int(round(duration_s * FPS)))
    pats = ["sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw"]
    titles = ["Sweep", "Grasp-Cycle", "Pull", "Dissect-Oscillate", "Insert", "Withdraw"]
    tex_files = sorted((ROOT / "data/smoke/data").rglob("*.png"))[::40]

    clips_data = []
    for idx, pat in enumerate(pats):
        tex = cv2.resize(cv2.imread(str(tex_files[idx % len(tex_files)])), (320, 240))
        cfg = SS.SceneConfig(seed=300 + idx * 13, n_frames=20, ego_level=3, static_ratio=0.75, deform="breathing", deform_mag=3.0, instruments=[pat], cam_policy="follows")
        cl = SS.render_clip(cfg, tex)
        frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in cl["frames"]]
        imasks = cl["instrument_masks"]
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        H0_inv = np.linalg.inv(cl["ego_H"][0])
        H_gt = [(H @ H0_inv) / (H @ H0_inv)[2, 2] for H in cl["ego_H"]]
        H_ch = [np.eye(3)]
        for t in range(19):
            est = estimate_ego_motion(grays[t], grays[t + 1], valid=aperture_mask(grays[t]))
            Hs = est.H if (est.ok and est.H is not None and np.isfinite(est.H).all()) else np.eye(3)
            Hc = Hs @ H_ch[-1]
            H_ch.append(Hc / Hc[2, 2])
        raw_t, gt_t, ch_t = [], [], []
        for t in range(20):
            ys, xs = np.where(imasks[t])
            if len(xs) > 10:
                bd = np.minimum(np.minimum(xs, 319 - xs), np.minimum(ys, 239 - ys))
                ti = int(np.argmax(bd))
                pt = np.array([[float(xs[ti]), float(ys[ti])]])
            else:
                pt = raw_t[-1][None] if raw_t else np.array([[160.0, 120.0]])
            raw_t.append(pt[0])
            gt_t.append(apply_H_pts(np.linalg.inv(H_gt[t]), pt)[0])
            ch_t.append(apply_H_pts(np.linalg.inv(H_ch[t]), pt)[0])
        raw_t, gt_t, ch_t = np.stack(raw_t), np.stack(gt_t), np.stack(ch_t)
        # Anchor compensated paths at frame-0 tip for clean visual overlay
        gt_vis = gt_t - gt_t[0:1] + raw_t[0:1]
        ch_vis = ch_t - ch_t[0:1] + raw_t[0:1]
        clips_data.append((frames, imasks, raw_t, ch_vis, gt_vis))

    writer = MP4Writer("clip04_simtraj_6patterns", poster_idx=min(75, n_out // 2))
    cycle = int(4.0 * FPS)
    for f_idx in range(n_out):
        t = min(19, int(((f_idx % cycle) / float(cycle - 1)) * 19))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        for idx in range(6):
            r, c = divmod(idx, 3)
            bx, by = 10 + c * 392, 10 + r * 402
            draw_card(d, (bx, by, 380, 392), f"{idx+1}. {titles[idx]} (Fast Camera L3)")
            frames, imasks, raw_t, ch_vis, gt_vis = clips_data[idx]
            fr = frames[t].copy()
            cnts, _ = cv2.findContours(imasks[t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(fr, cnts, -1, (255, 220, 100), 2, cv2.LINE_AA)
            for j in range(1, t + 1):
                cv2.line(fr, tuple(np.clip(raw_t[j - 1], 0, [319, 239]).astype(int)), tuple(np.clip(raw_t[j], 0, [319, 239]).astype(int)), (220, 48, 48), 2, cv2.LINE_AA)
                cv2.line(fr, tuple(np.clip(gt_vis[j - 1], 0, [319, 239]).astype(int)), tuple(np.clip(gt_vis[j], 0, [319, 239]).astype(int)), (37, 99, 171), 2, cv2.LINE_AA)
                cv2.line(fr, tuple(np.clip(ch_vis[j - 1], 0, [319, 239]).astype(int)), tuple(np.clip(ch_vis[j], 0, [319, 239]).astype(int)), (20, 175, 145), 3, cv2.LINE_AA)
            cv2.circle(fr, tuple(np.clip(raw_t[t], 0, [319, 239]).astype(int)), 5, (220, 48, 48), -1)
            cv2.circle(fr, tuple(np.clip(ch_vis[t], 0, [319, 239]).astype(int)), 5, (20, 175, 145), -1)
            im.paste(Image.fromarray(cv2.resize(fr, (356, 267))), (bx + 12, by + 52))
            d.text((bx + 16, by + 344), "Red: Raw tip | Teal: 20-Hz Stab. | Blue: GT", font=get_font(16, True), fill=MUTED)

        draw_card(d, (1190, 10, 600, 800), "6-Class Motion Recognition Accuracy (E4)")
        d.text((1212, 74), "Trained under 'follows' camera policy (chance = 16.7%):", font=get_font(18, True), fill=INK)
        pols = [
            ("Independent Camera Test", 54.4, 93.3, 96.7),
            ("Follows-Tool Camera Test", 57.8, 86.7, 91.1),
            ("Anti-Tool Camera Test", 53.3, 90.0, 97.8),
        ]
        grow = min(1.0, (f_idx + 1) / (0.4 * n_out))
        for pi, (plab, vr, vc, vo) in enumerate(pols):
            py = 122 + pi * 155
            d.text((1215, py), plab, font=get_font(19, True), fill=INK)
            for si, (slab, val, col) in enumerate([("Raw camera-frame", vr, RED), ("20-Hz Chained (Ours)", vc, TEAL), ("Oracle true warp", vo, BLUE)]):
                sy = py + 32 + si * 34
                d.text((1218, sy + 11), slab, font=get_font(16), fill=MUTED, anchor="lm")
                bw = int((val / 100.0) * 280 * grow)
                d.rectangle([1405, sy, 1405 + bw, sy + 22], fill=col)
                d.text((1415 + bw, sy + 11), f"{val:.1f}%", font=get_font(16, True), fill=col, anchor="lm")

        d.rounded_rectangle([1212, 595, 1768, 790], radius=8, fill=ACC, outline=BORDER, width=2)
        d.multiline_text(
            (1228, 612),
            "SimTraj-Bench L3 Fast Camera Summary:\n"
            "• Camera ATE: 56.3 px (raw) -> 6.86 px (1-s) -> 2.71 px (20-Hz)\n"
            "• Tool Tip ATE: 48.0 px (raw) -> 1.85 px (20-Hz, skill 0.96)\n"
            "• Overall 6-class accuracy across all train/test policies:\n"
            "  50.0%–58.9% (Raw)  -->  83.3%–94.4% (20-Hz Chained)",
            font=get_font(17, True), fill=INK, spacing=8,
        )
        writer.write(im)
    writer.close()


def main():
    manifest = json.loads((HERE / "build/manifest.json").read_text(encoding="utf-8"))
    durs = {s["clip"]: float(s["duration"]) + 0.5 for s in manifest["slides"] if s.get("clip")}
    gen_clip01(durs.get("clip01_problem_entanglement", 18.0))
    gen_clip02(durs.get("clip02_20hz_vs_1s_stabilization", 22.0))
    gen_clip03(durs.get("clip03_organ_drift_boundary", 20.0))
    gen_clip04(durs.get("clip04_simtraj_6patterns", 20.0))


if __name__ == "__main__":
    main()
