"""Generate dynamic sequence clips 01-04 with unified light-academic palette and zero box/text overlaps."""
from __future__ import annotations

import csv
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
    ACC, ACC_MID, ACC_SOFT, BG_SOFT, BLUE, BLUE_LIGHT, BORDER, CH, CW, FPS,
    GRAY_LINE, GRID, INK, MUTED, RED, RED_BG, SLATE_DARK, WHITE, MP4Writer,
    draw_badge, draw_card, draw_text_fit, enhance_endoscope_rgb,
    flow_to_rgb_and_quiver, get_font,
)
from egomotion import surg_sim as SS
from egomotion.ego_estimator import aperture_mask, estimate_ego_motion
from stereomis_trajectory import apply_H_pts, gt_camera_homography, mask_centroid_and_tip


SIM_TEX = ROOT / "data/sim_textures/toolfree"      # StereoMIS tissue backgrounds (P1, P3: held-out subjects)


def held_out_textures() -> list[np.ndarray]:
    files = sorted(p for p in SIM_TEX.glob("*.png") if p.name.startswith(("P1_", "P3_")))
    assert files, f"no backgrounds in {SIM_TEX}; run scripts/build_sim_textures.py"
    return [cv2.resize(cv2.imread(str(p)), (320, 240)) for p in files]


def load_stereomis_window(seq_name: str, start_frame: int, dur_s: float = 5.0):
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
    # Decode from frame 0: seeking in these videos can land >100 frames off, away from the masks and poses.
    fmap_rgb, fmap_gray = {}, {}
    cur = 0
    want = set(pts_20)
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
    rgbs, grays, masks, tips = [], [], [], []
    last_tip, last_mask = None, np.zeros((g.H480, g.W480), dtype=np.uint8)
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
            inst = cv2.resize((mraw == 0).astype(np.uint8), (g.W480, g.H480), interpolation=cv2.INTER_NEAREST)
            _, _, tip = mask_centroid_and_tip(mp, g.H480, g.W480)
            if tip is not None:
                last_tip, last_mask = tip, inst
        masks.append(last_mask.copy())
        tips.append(last_tip.copy() if last_tip is not None else np.array([300.0, 240.0]))

    H_gt, H_20 = [np.eye(3)], [np.eye(3)]
    for j in range(len(pts_20) - 1):
        u, v = pts_20[j], pts_20[j + 1]
        Hg = gt_camera_homography(poses[u + dl], poses[v + dl], K480, R1, z_med, oc["convention"], oc["trans_scale_to_mm"])
        H_gt.append((Hg @ H_gt[-1]) / (Hg @ H_gt[-1])[2, 2])
        est = estimate_ego_motion(grays[j], grays[j + 1], valid=aperture_mask(grays[j]))
        Hs = est.H if (est.ok and est.H is not None and np.isfinite(est.H).all()) else np.eye(3)
        H_20.append((Hs @ H_20[-1]) / (Hs @ H_20[-1])[2, 2])

    kf = list(range(0, len(pts_20), 20))
    if kf[-1] != len(pts_20) - 1:
        kf.append(len(pts_20) - 1)
    H_1s_kf = [np.eye(3)]
    for j in range(len(kf) - 1):
        u_i, v_i = kf[j], kf[j + 1]
        est = estimate_ego_motion(grays[u_i], grays[v_i], valid=aperture_mask(grays[u_i]))
        Hs = est.H if (est.ok and est.H is not None and np.isfinite(est.H).all()) else np.eye(3)
        H_1s_kf.append((Hs @ H_1s_kf[-1]) / (Hs @ H_1s_kf[-1])[2, 2])

    center = np.array([[g.W480 * 0.5, g.H480 * 0.5]], dtype=np.float64)
    cam_gt = np.array([apply_H_pts(np.linalg.inv(H), center)[0] - center[0] for H in H_gt])
    cam_20 = np.array([apply_H_pts(np.linalg.inv(H), center)[0] - center[0] for H in H_20])
    cam_1s = np.array([apply_H_pts(np.linalg.inv(H), center)[0] - center[0] for H in H_1s_kf])
    cam_1s_dense = np.zeros_like(cam_gt)
    for j in range(len(kf) - 1):
        a, b = kf[j], kf[j + 1]
        for t in range(a, b + 1):
            w = (t - a) / max(1, b - a)
            cam_1s_dense[t] = (1 - w) * cam_1s[j] + w * cam_1s[j + 1]

    tips_arr = np.stack(tips)
    tip_raw = tips_arr - tips_arr[0:1]
    tip_gt = np.array([apply_H_pts(np.linalg.inv(H_gt[i]), tips_arr[i:i + 1])[0] for i in range(len(pts_20))])
    tip_gt -= tip_gt[0:1]
    tip_20 = np.array([apply_H_pts(np.linalg.inv(H_20[i]), tips_arr[i:i + 1])[0] for i in range(len(pts_20))])
    tip_20 -= tip_20[0:1]

    return {
        "seq": seq_name, "start": start_frame, "rgbs": rgbs, "grays": grays, "masks": masks,
        "tips": tips_arr, "H_20": H_20, "cam_gt": cam_gt, "cam_20": cam_20,
        "cam_1s_dense": cam_1s_dense, "tip_raw": tip_raw, "tip_gt": tip_gt, "tip_20": tip_20,
    }


def _prep_flow_seq(wdata: dict):
    rgbs, grays, masks = wdata["rgbs"], wdata["grays"], wdata["masks"]
    M = len(rgbs) - 1
    flows, res_flows, f_meds, r_meds = [], [], [], []
    fb_cfg = dict(pyr_scale=0.5, levels=3, winsize=21, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    yy, xx = np.mgrid[0:240, 0:300].astype(np.float32)
    pts_grid = np.stack([xx * 2.0, yy * 2.0], axis=-1).reshape(-1, 2)
    for j in range(M):
        fl = cv2.calcOpticalFlowFarneback(cv2.resize(grays[j], (300, 240)), cv2.resize(grays[j + 1], (300, 240)), None, **fb_cfg) * 2.0
        est = estimate_ego_motion(grays[j], grays[j + 1], valid=aperture_mask(grays[j]))
        wpts = (apply_H_pts(est.H, pts_grid).reshape(240, 300, 2) - pts_grid.reshape(240, 300, 2)) if (est.ok and est.H is not None) else np.zeros_like(fl)
        rf = fl - wpts
        flows.append(flow_to_rgb_and_quiver(fl, max_mag=22.0, step=18))
        res_flows.append(flow_to_rgb_and_quiver(rf, max_mag=14.0, step=18))
        f_meds.append(float(np.median(np.linalg.norm(fl, axis=-1))))
        r_meds.append(float(np.median(np.linalg.norm(rf, axis=-1))))
    return {"seq": wdata["seq"], "rgbs": rgbs, "masks": masks, "flows": flows, "res_flows": res_flows, "f_meds": f_meds, "r_meds": r_meds}


def gen_clip01(duration_s: float):
    """Clip 01: Two live StereoMIS sequences (P2_2 & P2_0) + dense flow + non-planar residual + E1 audit."""
    n_out = max(75, int(round(duration_s * FPS)))
    seqs = [_prep_flow_seq(load_stereomis_window("P2_2", 448, 5.0)), _prep_flow_seq(load_stereomis_window("P2_0", 7609, 5.0))]
    half = max(1, n_out // 2)
    writer = MP4Writer("clip01_problem_entanglement", poster_idx=min(65, half // 2))
    for f_idx in range(n_out):
        sq = seqs[0 if f_idx < half else 1]
        M = len(sq["flows"])
        k = ((f_idx % half) // 2) % M
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 580, 560), f"1. Live Endoscope & Tool Contour (StereoMIS {sq['seq']})")
        draw_card(d, (605, 10, 580, 560), "2. Entangled Apparent Dense Optical Flow F(x)")
        draw_card(d, (1200, 10, 590, 560), "3. Non-Planar Residual Flow |F(x) - W_H(x)|")

        fr = sq["rgbs"][k].copy()
        cnts, _ = cv2.findContours(sq["masks"][k], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(fr, cnts, -1, (62, 116, 174), 3, cv2.LINE_AA)
        im.paste(Image.fromarray(cv2.resize(fr, (550, 440))), (25, 62))
        im.paste(Image.fromarray(cv2.resize(sq["flows"][k], (550, 440))), (620, 62))
        im.paste(Image.fromarray(cv2.resize(sq["res_flows"][k], (560, 440))), (1215, 62))

        draw_badge(d, 25, 514, f"Sequence {sq['seq']} | t = {k*0.05:.2f}s | Tool contour in blue", ACC_SOFT, INK, fixed_w=550, h=34)
        draw_badge(d, 620, 514, f"Apparent step flow: {sq['f_meds'][k]*20:.0f} px/s equiv.", ACC_SOFT, BLUE, fixed_w=550, h=34)
        draw_badge(d, 1215, 514, f"Tool + organ residual: {sq['r_meds'][k]*20:.0f} px/s", ACC_SOFT, SLATE_DARK, fixed_w=560, h=34)

        draw_card(d, (10, 585, 1780, 225), "CholecT50 Clinical Motion Audit Across All 100,801 Frame Pairs (Experiment E1)")
        stats = [
            ("25.7 px/s", "Median 1-s apparent flow", "90th / 99th pct: 89.5 / 231 px", BLUE),
            ("0.000", "Median strictly static share", "Static majority in only 0.2% of pairs", RED),
            ("38.1%", "Pairs with majority 1-warp coherence", "c4 >= 0.5 (median c4 = 0.44)", SLATE_DARK),
            ("5.7 px/s", "Median non-planar residual flow", "Deformable organs + articulating tools", BLUE_LIGHT),
        ]
        prog = min(1.0, (f_idx + 1) / (0.30 * n_out))
        for si, (val, l1, l2, col) in enumerate(stats):
            bx = 32 + si * 438
            d.rounded_rectangle([bx, 640, bx + 416, 792], radius=8, fill=WHITE, outline=BORDER, width=2)
            d.rectangle([bx + 2, 640, bx + max(6, int(414 * prog)), 647], fill=col)
            draw_text_fit(d, (bx + 18, 682), val, 380, 34, True, col, "lm")
            draw_text_fit(d, (bx + 18, 728), l1, 380, 19, True, INK, "lm")
            draw_text_fit(d, (bx + 18, 762), l2, 380, 16, False, MUTED, "lm")
        writer.write(im)
    writer.close()


def _draw_xy_plot(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], series: list[tuple[np.ndarray, tuple, int, str]], upto: int, title: str):
    x, y, w, h = box
    d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=WHITE, outline=BORDER, width=2)
    draw_text_fit(d, (x + 14, y + 18), title, w - 28, 17, True, INK, "lm")
    all_pts = np.concatenate([pts for pts, _, _, _ in series if len(pts) > 0], axis=0)
    xmin, ymin = all_pts.min(axis=0) - 12.0
    xmax, ymax = all_pts.max(axis=0) + 12.0
    span = max(xmax - xmin, ymax - ymin, 20.0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    px0, py0, pw, ph = x + 18, y + 38, w - 36, h - 76
    d.line([px0, py0 + ph // 2, px0 + pw, py0 + ph // 2], fill=GRID, width=1)
    d.line([px0 + pw // 2, py0, px0 + pw // 2, py0 + ph], fill=GRID, width=1)

    def to_px(pt):
        u = px0 + int((pt[0] - (cx - 0.5 * span)) / span * pw)
        v = py0 + int((pt[1] - (cy - 0.5 * span)) / span * ph)
        return (max(px0, min(px0 + pw, u)), max(py0, min(py0 + ph, v)))

    col_step = (w - 32) // max(1, len(series))
    for si, (pts, col, lw, lab) in enumerate(series):
        n = min(len(pts), max(1, upto))
        mapped = [to_px(p) for p in pts[:n]]
        if len(mapped) >= 2:
            d.line(mapped, fill=col, width=lw)
        ex, ey = mapped[-1]
        d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=col, outline=WHITE)
        lx = x + 16 + si * col_step
        d.rectangle([lx, y + h - 25, lx + 14, y + h - 13], fill=col)
        draw_text_fit(d, (lx + 20, y + h - 19), lab, col_step - 26, 15, True, INK, "lm")


def gen_clip02(duration_s: float):
    """Clip 02: Three live StereoMIS sequences (P2_2, P2_0, P2_1) comparing raw vs 20-Hz stabilized video & trajectories."""
    n_out = max(90, int(round(duration_s * FPS)))
    tdir = ROOT / "results/stereomis/trajectory"
    win = {(r["seq"], int(r["start_frame"])): r for r in csv.DictReader(open(tdir / "windows_5s.csv", encoding="utf-8"))}
    summ = json.loads((tdir / "summary.json").read_text())
    loaded = []
    for seq, f0 in (("P2_2", 448), ("P2_0", 7609), ("P2_1", 6971)):
        raw_ate, st_ate = (float(win[seq, f0][k]) for k in ("inst_ate_raw_tip", "inst_ate_sp20_tip"))
        gain_txt = f"{100 * (st_ate / raw_ate - 1):+.1f}%"
        wd = load_stereomis_window(seq, f0, 5.0)
        # Tissue-anchored view: scale the canvas so the whole camera path fits, and accumulate the registered frames.
        cw, ch = 535, 428
        corners = np.array([[0, 0], [g.W480, 0], [g.W480, g.H480], [0, g.H480]], np.float64)
        invs = [np.linalg.inv(H) / np.linalg.inv(H)[2, 2] for H in wd["H_20"][:len(wd["rgbs"])]]
        quads = [apply_H_pts(Hinv, corners) for Hinv in invs]
        lo, hi = np.concatenate(quads).min(0), np.concatenate(quads).max(0)
        s = min((cw - 8) / (hi[0] - lo[0]), (ch - 8) / (hi[1] - lo[1]))
        off = np.array([cw, ch]) / 2 - s * (lo + hi) / 2
        T = np.array([[s, 0, off[0]], [0, s, off[1]], [0, 0, 1.0]])
        stab_rgbs, stab_tips = [], []
        canvas = np.full((ch, cw, 3), (240, 245, 250), np.uint8)
        for i, Hinv in enumerate(invs):
            frame = cv2.warpPerspective(wd["rgbs"][i], T @ Hinv, (cw, ch), flags=cv2.INTER_AREA)
            valid = cv2.warpPerspective(np.full((g.H480, g.W480), 255, np.uint8), T @ Hinv, (cw, ch), flags=cv2.INTER_NEAREST) > 0
            canvas[valid] = frame[valid]
            view = canvas.copy()
            cv2.polylines(view, [np.round(apply_H_pts(T, quads[i])).astype(np.int32)], True, (62, 116, 174), 2, cv2.LINE_AA)
            stab_rgbs.append(view)
            stab_tips.append(apply_H_pts(T @ Hinv, wd["tips"][i:i + 1])[0])
        wd["stab_rgbs"] = stab_rgbs
        wd["stab_tips"] = np.stack(stab_tips)
        wd["raw_ate"] = raw_ate
        wd["st_ate"] = st_ate
        wd["gain_txt"] = gain_txt
        loaded.append(wd)

    seg_len = max(1, n_out // len(loaded))
    writer = MP4Writer("clip02_20hz_vs_1s_stabilization", poster_idx=min(85, seg_len // 2))
    for f_idx in range(n_out):
        si = min(len(loaded) - 1, f_idx // seg_len)
        wd = loaded[si]
        N = len(wd["rgbs"])
        local_prog = ((f_idx - si * seg_len) % seg_len) / float(max(1, seg_len - 1))
        # Loop cleanly over 5-s trajectory inside each sequence segment
        k = min(N - 1, int(round(min(1.0, local_prog * 1.05) * (N - 1))))

        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        draw_card(d, (10, 10, 565, 535), f"Raw Endoscope & Tip Path ({wd['seq']}, fast window)")
        draw_card(d, (590, 10, 565, 535), f"Tissue-Anchored View, Chained 20 Hz ({wd['seq']})")
        draw_card(d, (1170, 10, 620, 800), f"Live 5-s Trajectory vs. da Vinci Kinematics ({wd['seq']})")

        raw_v = wd["rgbs"][k].copy()
        cnts, _ = cv2.findContours(wd["masks"][k], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(raw_v, cnts, -1, (186, 211, 235), 2, cv2.LINE_AA)
        for j in range(1, k + 1):
            cv2.line(raw_v, tuple(np.round(wd["tips"][j - 1]).astype(int)), tuple(np.round(wd["tips"][j]).astype(int)), (192, 116, 116), 3, cv2.LINE_AA)
        cv2.circle(raw_v, tuple(np.round(wd["tips"][k]).astype(int)), 7, (192, 116, 116), -1, cv2.LINE_AA)

        st_v = wd["stab_rgbs"][k].copy()
        st_t = wd["stab_tips"]
        track = np.round(st_t[:k + 1]).astype(np.int32)
        for col, th in (((255, 255, 255), 5), ((62, 116, 174), 2)):  # white casing keeps the path visible on tissue
            cv2.polylines(st_v, [track], False, col, th, cv2.LINE_AA)
        cv2.circle(st_v, tuple(int(v) for v in track[-1]), 6, (62, 116, 174), -1, cv2.LINE_AA)

        im.paste(Image.fromarray(cv2.resize(raw_v, (535, 428))), (25, 58))
        im.paste(Image.fromarray(st_v), (605, 58))
        draw_badge(d, 25, 498, f"Raw tip ATE: {wd['raw_ate']:.1f} px | t = {k*0.05:.2f}s", RED_BG, RED, fixed_w=535, h=34)
        draw_badge(d, 605, 498, f"20-Hz Stabilized tip ATE: {wd['st_ate']:.1f} px ({wd['gain_txt']})", ACC_SOFT, BLUE, fixed_w=535, h=34)

        _draw_xy_plot(
            d, (1190, 62, 580, 354),
            [(wd["cam_gt"], SLATE_DARK, 4, "da Vinci GT"), (wd["cam_1s_dense"], RED, 3, "1-s Direct"), (wd["cam_20"], BLUE, 4, "20-Hz Chained")],
            k + 1, "Camera Trajectory in Tissue Plane (px)",
        )
        _draw_xy_plot(
            d, (1190, 432, 580, 360),
            [(wd["tip_gt"], SLATE_DARK, 4, "Kinematics GT"), (wd["tip_raw"], RED, 3, "Raw Tip"), (wd["tip_20"], BLUE, 4, "20-Hz Stab.")],
            k + 1, "Instrument Distal-Tip Trajectory (px)",
        )

        draw_card(d, (10, 560, 1145, 250), "Pooled Benchmark Across 10 Synchronized StereoMIS Sequences (180 Windows, E2)")
        # Legend inside card header-bottom strip
        for li, (llab, lcol) in enumerate([("Uncompensated", GRAY_LINE), ("1-s Direct Warp", RED), ("20-Hz Chained (Ours)", BLUE)]):
            lx = 620 + li * 172
            d.rectangle([lx, 610, lx + 16, 622], fill=lcol)
            d.text((lx + 22, 616), llab, font=get_font(14, True), fill=INK, anchor="lm")
        tool = summ["instrument_traj_by_speed"]["moving_ge30px"]
        bars = []
        for lbl, r in ((f"5-s Camera ATE (all {summ['n_windows']} windows)", summ["camera_ate_all"]),
                       ("5-s Camera ATE (fast >=80 px)", summ["camera_ate_by_speed"]["fast_ge80px"]),
                       (f"Tool Centroid ATE ({tool['n']} moving windows)", tool)):
            v0, v1, v20 = r["baseline_err_px"], r["sparse_1s"]["err_px"], r["sparse_20hz"]["err_px"]
            bars.append((lbl, v0, v1, v20, f"{100 * (v20 / v0 - 1):.1f}%, 1-s: {v1:.1f}"))
        for bi, (lbl, v_raw, v_1s, v_20, note) in enumerate(bars):
            by = 636 + bi * 55
            draw_text_fit(d, (26, by + 20), lbl, 310, 17, True, INK, "lm")
            mx, x0 = 285.0, 350
            d.rectangle([x0, by + 2, x0 + int(v_raw / mx * 410), by + 13], fill=GRAY_LINE)
            d.rectangle([x0, by + 16, x0 + int(min(v_1s, mx) / mx * 410), by + 27], fill=RED)
            d.rectangle([x0, by + 30, x0 + int(v_20 / mx * 410), by + 41], fill=BLUE)
            draw_text_fit(d, (775, by + 20), f"{v_raw:.1f} -> {v_20:.1f} px ({note})", 360, 16, True, BLUE, "lm")
        writer.write(im)
    writer.close()


def gen_clip03(duration_s: float):
    """Clip 03: Low-Speed Organ-Drift Boundary (StereoMIS calm clip) + Simulator v3 Spatial-Support Sweep (E2-E3)."""
    n_out = max(75, int(round(duration_s * FPS)))
    wdata = load_stereomis_window("P2_1", 3056, dur_s=5.0)
    with open(ROOT / "results/stereomis/trajectory/windows_5s.csv", encoding="utf-8") as fh:
        calm = next(r for r in csv.DictReader(fh) if r["seq"] == "P2_1" and r["start_frame"] == "3056")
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
                cv2.arrowedLine(fr, p1, p2, (220, 234, 247), 2, cv2.LINE_AA, tipLength=0.35)
        drift_vis.append(fr)

    tex = held_out_textures()[0]
    alphas = [1.0, 0.6, 0.4, 0.3, 0.2, 0.0]
    sim_frames_by_a = {}
    for a in alphas:
        cfg = SS.SceneConfig(seed=42, n_frames=20, ego_level=2, static_ratio=a, deform="breathing", deform_mag=5.5, instruments=["sweep"], still_jitter=1.0)
        cl = SS.render_clip(cfg, tex)
        vis_list = []
        for fr_bgr, rmask in zip(cl["frames"], cl["static_masks"]):
            rgb = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB).copy()
            ov = rgb.copy()
            ov[rmask > 0] = (0.50 * ov[rmask > 0] + 0.50 * np.array([118, 162, 206])).astype(np.uint8)
            vis_list.append(ov)
        sim_frames_by_a[a] = vis_list

    # Skill by still ratio from the identifiability study (rejected fits fall back to the identity warp).
    by_a = {t: json.loads((ROOT / f"results/p1v5/p1v2_analysis{t}.json").read_text())["by_alpha"] for t in ("", "_j1", "_j2")}

    def curve(tag: str, est: str) -> list[float]:
        return [by_a[tag][f"{a:g}"]["est"][est]["skill"] for a in alphas]

    skill_exact, skill_jit1, skill_jit2 = (curve(t, "oracle R -> identity") for t in ("", "_j1", "_j2"))
    skill_blind, skill_net = curve("", "blind RANSAC"), curve("", "learned ego")
    y_top = max(0.85, max(map(max, (skill_exact, skill_jit1, skill_jit2, skill_blind, skill_net))) + 0.05)

    writer = MP4Writer("clip03_organ_drift_boundary", poster_idx=min(90, n_out // 2))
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

        im.paste(Image.fromarray(cv2.resize(drift_vis[k], (545, 420))), (25, 60))
        draw_badge(d, 25, 492, f"StereoMIS P2_1: True camera ATE = {float(calm['cam_ate_id']):.1f} px", ACC_SOFT, BLUE, fixed_w=545, h=34)
        draw_badge(d, 25, 534, f"Fitted warp ATE = {float(calm['cam_ate_sp1s']):.1f} px (1-s) / {float(calm['cam_ate_sp20']):.1f} px (20-Hz)", RED_BG, RED, fixed_w=545, h=34)
        notes1 = [
            "Proposition 1 (Dominant Coherent Motion):",
            "• Living organs drift at 6.3–13.2 px/s (breathing/peristalsis)",
            "• When v_cam < v_tis, consensus locks onto moving tissue",
            "• Direct 1-s warps fail on 75.4% of CholecT50 (<50 px)",
            "• Positive skill requires camera speed > organ drift",
        ]
        for ni, ln in enumerate(notes1):
            draw_text_fit(d, (28, 594 + ni * 38), ln, 540, 17 if ni > 0 else 18, ni == 0, INK if ni == 0 else MUTED, "lm")

        im.paste(Image.fromarray(cv2.resize(sf, (545, 408))), (615, 60))
        draw_badge(d, 615, 480, f"Still Ratio alpha = |R|/|Omega| = {a_val:.1f} (light blue = rigid R)", ACC_SOFT, BLUE, fixed_w=545, h=34)
        draw_badge(d, 615, 522, f"Skill on the true still set: {skill_exact[ai]:.2f} rigid | {skill_jit1[ai]:.2f} (1 px) | {skill_jit2[ai]:.2f} (2 px)", ACC_SOFT, SLATE_DARK, fixed_w=545, h=34)
        notes2 = [
            "Condition 1 (Spatial-Support Variance Bound):",
            "• Without a rigid still set R, H is algebraically non-unique",
            "• Estimation variance scales as kappa(J_R)^2 / (n_R Var_x(R))",
            f"• At alpha = 1, 2-px tissue motion cuts skill {skill_exact[0]:.2f} -> {skill_jit2[0]:.2f}",
            "• Rejected fits count as the identity warp (skill 0)",
        ]
        for ni, ln in enumerate(notes2):
            draw_text_fit(d, (618, 586 + ni * 38), ln, 540, 17 if ni > 0 else 18, ni == 0, INK if ni == 0 else MUTED, "lm")

        gx0, gy0, gw, gh = 1252, 86, 512, 460
        d.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=WHITE, outline=BORDER, width=2)
        for yv in [0.0, 0.2, 0.4, 0.6, 0.8]:
            yy = gy0 + gh - int(yv / y_top * gh)
            d.line([gx0, yy, gx0 + gw, yy], fill=GRID, width=1)
            d.text((gx0 - 10, yy), f"{yv:.1f}", font=get_font(15), fill=MUTED, anchor="rm")
        xs = [gx0 + 28 + int(i / 5.0 * (gw - 56)) for i in range(6)]
        for i, av in enumerate(alphas):
            d.text((xs[i], gy0 + gh + 20), f"{av:.1f}", font=get_font(15, i == ai), fill=BLUE if i == ai else INK, anchor="mm")
        d.text((gx0 + gw // 2, gy0 + gh + 48), "Rigid background still ratio alpha", font=get_font(17, True), fill=INK, anchor="mm")

        for arr, col, lab, ly in [
            (skill_exact, BLUE, "RANSAC on true still set (rigid)", 632),
            (skill_jit1, BLUE_LIGHT, "RANSAC on true still set (1-px motion)", 666),
            (skill_jit2, RED, "RANSAC on true still set (2-px motion)", 700),
            (skill_blind, SLATE_DARK, "RANSAC on all tracks", 734),
            (skill_net, GRAY_LINE, "Learned regression", 768),
        ]:
            pts = [(xs[i], gy0 + gh - int(arr[i] / y_top * gh)) for i in range(ai + 1)]
            if len(pts) >= 2:
                d.line(pts, fill=col, width=4)
            for px, py in pts:
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=WHITE)
            d.line([1225, ly, 1265, ly], fill=col, width=4)
            draw_text_fit(d, (1280, ly), f"{lab}: {arr[ai]:.2f}", 490, 17, True, INK, "lm")
        writer.write(im)
    writer.close()


def gen_clip04(duration_s: float):
    """Clip 04: 6-Class Articulated Surgical Motion Patterns Playing Simultaneously on SimTraj-Bench (E4)."""
    n_out = max(75, int(round(duration_s * FPS)))
    pats = ["sweep", "grasp_cycle", "pull", "dissect_oscillate", "insert", "withdraw"]
    titles = ["Sweep", "Grasp-Cycle", "Pull", "Dissect-Oscillate", "Insert", "Withdraw"]
    textures = held_out_textures()
    bench = json.loads((ROOT / "results/simtraj/summary.json").read_text())

    clips_data = []
    for idx, pat in enumerate(pats):
        tex = textures[(idx * 5) % len(textures)]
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
        gt_vis = gt_t - gt_t[0:1] + raw_t[0:1]
        ch_vis = ch_t - ch_t[0:1] + raw_t[0:1]
        clips_data.append((frames, imasks, raw_t, ch_vis, gt_vis))

    writer = MP4Writer("clip04_simtraj_6patterns", poster_idx=min(85, n_out // 2))
    cycle = int(4.0 * FPS)
    for f_idx in range(n_out):
        t = min(19, int(((f_idx % cycle) / float(cycle - 1)) * 19))
        im = Image.new("RGB", (CW, CH), WHITE)
        d = ImageDraw.Draw(im)
        for idx in range(6):
            r, c = divmod(idx, 3)
            bx, by = 10 + c * 392, 10 + r * 402
            draw_card(d, (bx, by, 380, 392), f"{idx+1}. {titles[idx]} (Fast Camera L3)", header_h=38)
            frames, imasks, raw_t, ch_vis, gt_vis = clips_data[idx]
            fr = frames[t].copy()
            cnts, _ = cv2.findContours(imasks[t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(fr, cnts, -1, (220, 234, 247), 2, cv2.LINE_AA)
            for j in range(1, t + 1):
                cv2.line(fr, tuple(np.clip(raw_t[j - 1], 0, [319, 239]).astype(int)), tuple(np.clip(raw_t[j], 0, [319, 239]).astype(int)), (192, 116, 116), 2, cv2.LINE_AA)
                cv2.line(fr, tuple(np.clip(gt_vis[j - 1], 0, [319, 239]).astype(int)), tuple(np.clip(gt_vis[j], 0, [319, 239]).astype(int)), (74, 96, 122), 2, cv2.LINE_AA)
                cv2.line(fr, tuple(np.clip(ch_vis[j - 1], 0, [319, 239]).astype(int)), tuple(np.clip(ch_vis[j], 0, [319, 239]).astype(int)), (62, 116, 174), 3, cv2.LINE_AA)
            cv2.circle(fr, tuple(np.clip(raw_t[t], 0, [319, 239]).astype(int)), 5, (192, 116, 116), -1)
            cv2.circle(fr, tuple(np.clip(ch_vis[t], 0, [319, 239]).astype(int)), 5, (62, 116, 174), -1)
            im.paste(Image.fromarray(cv2.resize(fr, (356, 267))), (bx + 12, by + 50))
            draw_badge(d, bx + 12, by + 332, "Rose: Raw tip | Blue: Chained | Slate: GT", ACC_SOFT, INK, fixed_w=356, h=34, sz=14)

        draw_card(d, (1190, 10, 600, 800), "6-Class Motion Recognition Accuracy (E4)")
        draw_text_fit(d, (1212, 74), "L3 camera, trained under 'follows' policy (chance = 16.7%):", 556, 17, True, INK, "lm")
        acc3 = bench["motion_recognition"]["L3"]["accuracy"]["follows"]
        pols = [(lab, *(100.0 * acc3[k][te]["mean"] for k in ("raw", "chained", "oracle"))) for lab, te in [
            ("Independent Camera Test", "independent"), ("Follows-Tool Camera Test", "follows"), ("Anti-Tool Camera Test", "anti")]]
        grow = min(1.0, (f_idx + 1) / (0.32 * n_out))
        for pi, (plab, vr, vc, vo) in enumerate(pols):
            py = 112 + pi * 150
            draw_text_fit(d, (1215, py + 8), plab, 550, 18, True, INK, "lm")
            for si, (slab, val, col) in enumerate([("Raw camera-frame", vr, RED), ("Chained (Ours)", vc, BLUE), ("Oracle true warp", vo, SLATE_DARK)]):
                sy = py + 32 + si * 34
                draw_text_fit(d, (1218, sy + 11), slab, 178, 15, si == 1, INK if si == 1 else MUTED, "lm")
                bw = int((val / 100.0) * 285 * grow)
                d.rectangle([1408, sy, 1408 + bw, sy + 22], fill=col)
                d.text((1418 + bw, sy + 11), f"{val:.1f}%", font=get_font(15, True), fill=col, anchor="lm")

        d.rounded_rectangle([1212, 578, 1768, 790], radius=8, fill=ACC_SOFT, outline=BORDER, width=2)
        l3 = bench["trajectory_by_level"]["L3"]
        every = {k: [100.0 * v["mean"] for lv in bench["motion_recognition"].values() for tr in lv["accuracy"].values()
                     for v in tr[k].values()] for k in ("raw", "chained")}
        summary_lines = [
            "SimTraj-Bench L3 (fast camera), 20-frame clips:",
            f"• Camera ATE: {l3['cam_ate_id_px']:.1f} -> {l3['cam_ate_1s_px']:.2f} (1-s) -> {l3['cam_ate_chained_px']:.2f} px (chained)",
            f"• Tool tip ATE: {l3['tip_ate_raw_px']:.1f} -> {l3['tip_ate_chained_px']:.2f} px (chained)",
            "• Six-class accuracy, L2-L3 and all camera policies:",
            f"  {min(every['raw']):.1f}%–{max(every['raw']):.1f}% (raw)  ->  {min(every['chained']):.1f}%–{max(every['chained']):.1f}% (chained)",
        ]
        for si, ln in enumerate(summary_lines):
            draw_text_fit(d, (1228, 608 + si * 37), ln, 524, 17 if si == 0 else 16, si in (0, 4), BLUE if si == 4 else INK, "lm")
        writer.write(im)
    writer.close()


def main():
    """Render every clip of this file, or only those named on the command line (e.g. clip02 clip04)."""
    manifest = json.loads((HERE / "build/manifest.json").read_text(encoding="utf-8"))
    durs = {s["clip"]: float(s["duration"]) + 0.5 for s in manifest["slides"] if s.get("clip")}
    for gen, clip, default in (
        (gen_clip01, "clip01_problem_entanglement", 34.0),
        (gen_clip02, "clip02_20hz_vs_1s_stabilization", 42.0),
        (gen_clip03, "clip03_organ_drift_boundary", 38.0),
        (gen_clip04, "clip04_simtraj_6patterns", 38.0),
    ):
        if len(sys.argv) < 2 or clip.split("_")[0] in sys.argv[1:]:
            gen(durs.get(clip, default))


if __name__ == "__main__":
    main()
