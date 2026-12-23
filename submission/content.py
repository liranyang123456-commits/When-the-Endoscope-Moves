"""Slide definitions: exact 3.0s for all non-video slides, remaining ~5m42s dedicated to 9 dynamic experimental video sequences."""

import os
BLIND = os.environ.get("BLIND", "0") == "1"  # double-anonymized review build

TITLE_MAIN = "Ego-Motion Decoupling Boundaries"
TITLE_SUB = "and Dual-Regime Temporal Filtering for Surgical Video Action Recognition"
FULL_TITLE = f"{TITLE_MAIN} {TITLE_SUB}"

AUTHORS = "Ranyang Li*, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan"
CORR_LINE = "*Corresponding author: Ranyang Li (lry@haut.edu.cn)"
AFFIL = (
    "Henan University of Technology  |  Henan Provincial People's Hospital  |  "
    "State Key Laboratory of VR Technology and Systems, Beihang University"
)
GITHUB = "https://github.com/liranyang123456-commits/When-the-Endoscope-Moves"
if BLIND:
    AUTHORS = "Anonymous authors (double-anonymized review)"
    CORR_LINE = " "
    AFFIL = " "
    GITHUB = "[released upon acceptance]"

T50_HDR = ["Method (CholecT50, 5-fold)", "Mode", "I", "V", "T", "IV", "IT", "IVT"]
T50 = [
    ["Rendezvous (2022)", "Online", "89.4", "60.4", "40.3", "34.5", "31.8", "29.4"],
    ["DiffTriplet-RDV (2024)", "Online", "92.6", "66.2", "45.0", "42.5", "42.4", "35.1"],
    ["DiffTriplet-SDSwin (2024)", "Online", "95.3", "70.9", "53.1", "46.4", "48.2", "40.3"],
    ["Ours: MAF-Lite Online (M2)", "Online", "95.3", "70.6", "51.5", "45.8", "46.4", "39.0"],
    ["Ours: MAF-Full Online + RTAD (M5+R)", "Online", "95.4", "71.3", "51.8", "45.7", "46.7", "38.9"],
    ["Triplet Correlations (2025, Chal.)", "Off.*", "-", "-", "-", "-", "-", "42.5"],
    ["Ours: MAF-Full MS bi-EMA + hCal (M5s)", "Offline", "96.0", "72.1", "53.1", "46.5", "47.4", "39.9"],
    ["Ours: MAF-Lite bi-EMA + hCal (M2)", "Offline", "95.9", "71.8", "52.9", "46.6", "47.8", "40.4"],
]

T45_HDR = ["Method (CholecT45, 5-fold)", "Mode", "I", "V", "T", "IV", "IT", "IVT"]
T45 = [
    ["RiT (2023)", "Online", "88.6", "64.0", "43.4", "38.3", "36.9", "29.7"],
    ["TDN (2023)", "Online", "91.2", "65.3", "43.7", "-", "-", "33.8"],
    ["DiffTriplet-SDSwin (2024)", "Online", "95.1", "71.1", "51.7", "46.2", "47.4", "40.2"],
    ["TRCoRSurg (2026)", "Online", "95.7", "73.6", "51.1", "-", "-", "40.9"],
    ["Ours: MAF-Lite Online (M2)", "Online", "95.8", "71.9", "51.9", "46.7", "47.5", "40.1"],
    ["Ours: MAF-Full Online + RTAD (M5+R)", "Online", "96.0", "72.4", "52.1", "46.5", "47.6", "39.9"],
    ["MoeCo-B / MoeCo-Ens (2026)", "Offline", "94.5/94.7", "72.9/72.5", "51.5/52.3", "48.4/47.8", "46.6/47.7", "41.7/42.6"],
    ["CurConMix-Ens+ (TMI 2026)", "Offline", "94.1", "73.9", "52.0", "49.2", "49.6", "43.4"],
    ["Ours: MAF-Full MS bi-EMA + hCal (M5s)", "Offline", "96.6", "73.3", "53.6", "47.1", "48.6", "41.0"],
    ["Ours: MAF-Lite bi-EMA + hCal (M2)", "Offline", "96.4", "73.3", "53.3", "47.5", "49.1", "41.7"],
]

SLIDES = [
    dict(
        id="s01_title",
        kind="title",
        fixed_duration=8.0,
        title=TITLE_MAIN,
        sub=TITLE_SUB,
        narr="Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition.",
    ),
    dict(
        id="s02_problem_seq",
        kind="clip",
        clip="clip01_problem_entanglement",
        title="Dynamic Sequence 1: Entangled Endoscopic Motion in Live Surgery (E1)",
        narr=(
            "In minimally invasive surgery, the laparoscope moves almost constantly to follow instruments and reframe anatomy. "
            "These two live da Vinci sequences and optical flow maps show how rigid camera panning blends with articulated tools and deformable tissue. "
            "Across all 100,801 pairs of CholecT50, median one-second displacement reaches 25.7 pixels and strictly static pixels vanish. "
            "A single global homography explains majority motion in only 38.1 percent of pairs, leaving a 5.7-pixel non-planar residual."
        ),
    ),
    dict(
        id="s03_paradigm",
        kind="fig_static",
        fixed_duration=3.0,
        fig="fig_framework.png",
        title="Unified Two-Regime Paradigm & Operational Boundary",
        narr="Our two-regime framework.",
    ),
    dict(
        id="s04_architecture",
        kind="fig_static",
        fixed_duration=3.0,
        fig="fig_architecture.png",
        title="Motion-Aware Trajectory & Multi-Backbone Fusion Architecture",
        narr="Trajectory chaining and score fusion.",
    ),
    dict(
        id="s05_datasets",
        kind="fig_bullets",
        fixed_duration=3.0,
        fig="fig_simulator_showcase.png",
        title="Three Validation Domains: CholecT50, StereoMIS & Simulator v3",
        bullets=[
            "CholecT50 & CholecT45 (1 fps): 50 surgeries, 100,801 pairs, official 5-fold CV, 6 triplet AP metrics",
            "StereoMIS (53-60 Hz): 10 synchronized da Vinci Xi sequences with 6-DoF kinematics & tool masks",
            "Simulator v3 & SimTraj-Bench: StereoMIS tissue textures, exact still masks R, 6 tool motion patterns",
            "Each analytical property is tested in the domain where its quantities can be measured",
        ],
        narr="Three evaluation domains.",
    ),
    dict(
        id="s06_stereomis_traj",
        kind="clip",
        clip="clip02_20hz_vs_1s_stabilization",
        title="Dynamic Sequence 2: 20-Hz Chaining vs. 1-s Warps on StereoMIS (E2)",
        narr=(
            "Here are three five-second StereoMIS robotic sequences, selected for rapid endoscope panning. "
            "On the left, raw instrument tips drift across hundreds of pixels and direct one-second warps lose correspondence. "
            "In the center, chaining 20-hertz sparse homographies stabilizes the tissue frame without deep optical flow. "
            "On the right, recovered camera and distal-tip trajectories stay close to da Vinci kinematics. "
            "Across all 180 windows, 20-hertz chaining cuts camera trajectory error by 66.5 percent, and in moving windows it cuts tool centroid error by 72.8 percent. "
            "In calm windows, however, chaining adds drift, as the next sequence shows."
        ),
    ),
    dict(
        id="s07_organ_drift",
        kind="clip",
        clip="clip03_organ_drift_boundary",
        title="Dynamic Sequence 3: Low-Speed Organ-Drift Boundary & Still Support (E2-E3)",
        narr=(
            "Why can geometric decoupling fail even when the endoscope barely moves? "
            "In this calm StereoMIS clip, the endoscope moves only 13.7 pixels, yet breathing shifts organs coherently at 6.3 to 13.2 pixels per second. "
            "Global consensus locks onto moving tissue instead of the camera, inflating warp error to 33.6 and 42.9 pixels. "
            "On the right, sweeping the rigid still ratio alpha in Simulator v3 shows that even fits on the true still set lose skill as rigid support shrinks or tissue jitter grows."
        ),
    ),
    dict(
        id="s08_simtraj_6actions",
        kind="clip",
        clip="clip04_simtraj_6patterns",
        title="Dynamic Sequence 4: 6-Class Surgical Motion Recognition (SimTraj-Bench, E4)",
        narr=(
            "Here all six simulated surgical motion patterns play simultaneously under fast L3 camera panning: sweep, grasp-cycle, pull, dissect-oscillate, insert, and withdraw. "
            "Muted red trails show raw camera-frame tips distorted by scope panning, whereas chained trails recover true tool kinematics. "
            "At fast L3 speed, chaining cuts camera error from 56.5 to 1.34 pixels and tip error from 47.9 to 1.01 pixels. "
            "Across medium and fast camera levels and all camera policies, six-class accuracy rises from 39 to 55 percent up to 78 to 97 percent."
        ),
    ),
    dict(
        id="s09_motion_drop_blur",
        kind="clip",
        clip="clip05_motion_drop_blur",
        title="Dynamic Sequence 5: Cross-Architecture Motion Drop & Blur Audit (E5-E6)",
        narr=(
            "On CholecT50, moving from calm Q1 to fast Q5 camera motion drops single-frame instrument AP by 8.5 to 10.0 points and verb AP by 6.5 to 7.2 points across ResNet-50, ConvNeXt-Tiny, and Swin-Tiny. "
            "In the middle panel, thin-shafted tools such as scissors, bipolar, and irrigator suffer the sharpest loss yet recover strongly with temporal filtering. "
            "On the right, sweeping synthetic motion blur up to 24 pixels and matching real Q5 sharpness shows that exposure blur explains only 7 percent of the high-motion drop."
        ),
    ),
    dict(
        id="s10_routes_hazard",
        kind="clip",
        clip="clip06_six_routes_and_hazard",
        title="Dynamic Sequence 6: Six-Route 1-fps Audit & 5.32x Transition Hazard (E7-E8)",
        narr=(
            "Auditing six canonical one-hertz camera-motion fusion routes against matched controls reveals that none passes our acceptance criterion, while strong ego pretraining causes an 11.8-point negative transfer. "
            "Motion-discounted filtering also backfires because surgeons pan the camera while exchanging tools, raising the tool-flip probability 5.32 times from Q1 to Q5. "
            "Optimal causal gain therefore rises with motion, motion discounting collapses Q5 transition AP to 54.8 percent, and a hazard-boosted filter lifts it to 81.9 percent, still below the 84.2 percent of unsmoothed single frames."
        ),
    ),
    dict(
        id="s11_vid02_timeline",
        kind="clip",
        clip="clip07_vid02_45s_timeline",
        title="Dynamic Sequence 7: 45-s Clinical High-Motion Timeline (CholecT50 VID02, E8-E9)",
        narr=(
            "This continuous 45-second clinical sequence from CholecT50 video two tracks scissors cutting tissue across repeated Q5 motion bursts exceeding 160 pixels per second. "
            "Watch the cursor advance second by second across camera flow, instrument presence, and cutting action probabilities. "
            "Single-frame ResNet-50 drops out sharply during camera shifts, while motion-discounted EMA lags behind tool entry and exit. "
            "At a threshold of one half, our three-backbone fusion labels scissors correctly in 82 percent of frames online and 87 percent offline, against 62 percent for ResNet-50. "
            "The remaining errors fall at the clip start and around tool withdrawal and re-insertion."
        ),
    ),
    dict(
        id="s12_triplet_gallery",
        kind="clip",
        clip="clip08_clinical_triplet_gallery",
        title="Dynamic Sequence 8: Selected High-Motion Action Triplets, MAF-Full M5 (E9)",
        narr=(
            "Here are six clinical frame pairs under camera shifts from 53 up to 281 pixels per second, selected for a large gain over the single-frame baseline. "
            "They span retracting gallbladder, dissecting, coagulating liver, clipping cystic duct, cutting, and aspirating fluid. "
            "Alternating frame t minus 1 and frame t beside each RAFT flow map reveals abrupt viewpoint jumps where the single-frame baseline scores low. "
            "Heterogeneous fusion raises the instrument, verb, and triplet scores over that baseline, although two of the six triplet scores stay below one half."
        ),
    ),
    dict(
        id="s13_ablation_neural",
        kind="clip",
        clip="clip09_ablation_and_sota",
        title="Dynamic Sequence 9: Equal-Budget Diversity, Neural Heads & Calibration (E9)",
        narr=(
            "Five-fold ablations show why heterogeneous fusion helps. "
            "Under an equal three-model budget, combining CNN, ConvNeXt, and Transformer backbones beats a three-seed homogeneous ensemble on all five folds. "
            "Relative to single-frame ResNet-50, the full model cuts Q5 verb calibration error by 83 percent. "
            "On identical features, parameter-free score filtering with hierarchical calibration outperforms MS-TCN, GRU, Bi-Transformer, and standalone relational decoders. "
            "Offline accuracy varies by 0.3 AP across a wide gain range, and the variants run at 21.9 to 45.0 frames per second on one A100 GPU."
        ),
    ),
    dict(
        id="s14_sota_tables",
        kind="table",
        fixed_duration=3.0,
        title="Official 5-Fold Comparison on CholecT50 & CholecT45",
        narr="Official five-fold comparison.",
    ),
    dict(
        id="s15_conclusion",
        kind="end",
        fixed_duration=3.0,
        title="Limitations, Conclusions & Open-Source Reproducibility",
        bullets=[
            "Limitations: 1-fps clinical labels leave 25-Hz verb fusion untested; single-center CholecT; IVT AP trails larger and ensembled models",
            "Camera motion degrades all visual families by 8.5-10.0 I-AP & 6.5-7.2 V-AP; exposure blur explains only 7%",
            "Two-regime solution: 20-Hz warp chaining (-66.5% cam ATE, -59.0% to -72.8% tool ATE) + 1-fps multi-backbone score fusion",
            "Instrument AP: on par with the best tabulated online results (95.4 / 96.0), highest tabulated offline (96.0 / 96.6); triplet AP still trails",
        ],
        narr=("Thank you. Code and benchmarks will be released upon acceptance." if BLIND else "Thank you. Our code is on GitHub."),
    ),
]
