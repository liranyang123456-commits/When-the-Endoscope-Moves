"""Slide definitions, exact benchmark tables, and calibrated 6-minute narration for dynamic video & PPTX."""

TITLE_MAIN = "When the Endoscope Moves"
TITLE_SUB = "Motion-Aware Fusion for Surgical Instrument and Action Recognition"
FULL_TITLE = f"{TITLE_MAIN}: {TITLE_SUB}"

AUTHORS = "Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan"
AFFIL = (
    "Henan University of Technology  |  Henan Provincial People's Hospital  |  "
    "State Key Laboratory of VR Technology and Systems, Beihang University"
)
GITHUB = "https://github.com/liranyang123456-commits/When-the-Endoscope-Moves"

T50_HDR = ["Method (CholecT50, 5-fold CV)", "Mode", "I", "V", "T", "IV", "IT", "IVT"]
T50 = [
    ["Rendezvous (2022)", "Online", "89.4", "60.4", "40.3", "34.5", "31.8", "29.4"],
    ["DiffTriplet-RDV (2024)", "Online", "92.6", "66.2", "45.0", "42.5", "42.4", "35.1"],
    ["Ours: 3-BB EMA + RTAD", "Online", "95.4", "71.3", "51.8", "45.7", "46.8", "38.9"],
    ["DiffTriplet-SDSwin (2024)", "Offline", "95.3", "70.9", "53.1", "46.4", "48.2", "40.3"],
    ["Triplet Correlations (2025)", "Offline", "-", "-", "-", "-", "-", "42.5"],
    ["Ours: 3-BB MS bi-EMA + hCal", "Offline", "96.1", "72.1", "53.1", "46.5", "47.4", "39.9"],
    ["Ours: CNX+Swin bi-EMA + hCal", "Offline", "95.9", "71.8", "52.9", "46.6", "47.8", "40.4"],
]

T45_HDR = ["Method (CholecT45, 5-fold CV)", "Mode", "I", "V", "T", "IV", "IT", "IVT"]
T45 = [
    ["RiT (2023)", "Online", "88.6", "64.0", "43.4", "38.3", "36.9", "29.7"],
    ["TDN (2023)", "Online", "91.2", "65.3", "43.7", "-", "-", "33.8"],
    ["Ours: 3-BB EMA + RTAD", "Online", "96.0", "72.4", "52.1", "46.5", "47.6", "39.9"],
    ["DiffTriplet-SDSwin (2024)", "Offline", "95.1", "71.1", "51.7", "46.2", "47.4", "40.2"],
    ["MoeCo-B / MoeCo-Ens (2026)", "Offline", "94.5/94.7", "72.9/72.5", "51.5/52.3", "48.4/47.8", "46.6/47.7", "41.7/42.6"],
    ["Ours: 3-BB MS bi-EMA + hCal", "Offline", "96.6", "73.3", "53.6", "47.1", "48.6", "41.0"],
    ["Ours: CNX+Swin bi-EMA + hCal", "Offline", "96.4", "73.3", "53.3", "47.5", "49.1", "41.7"],
]

SLIDES = [
    dict(
        id="s01_title",
        kind="title",
        title=TITLE_MAIN,
        sub=TITLE_SUB,
        narr=(
            "Welcome to our presentation, When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition. "
            "We examine how continuous camera motion disrupts laparoscopic video understanding and how a two-regime fusion framework restores reliability."
        ),
    ),
    dict(
        id="s02_problem_seq",
        kind="clip",
        clip="clip01_problem_entanglement",
        title="Entangled Endoscopic Motion in Live Surgery (Experiment E1)",
        narr=(
            "In laparoscopy, the camera moves almost constantly, mixing rigid panning with tool articulation and soft-tissue deformation. "
            "As these live sequences and optical flow fields illustrate, strictly static pixels vanish across CholecT50: "
            "median one-second flow reaches 25.7 pixels, and one global warp explains majority motion in only 38.1 percent of pairs."
        ),
    ),
    dict(
        id="s03_paradigm",
        kind="fig_focus",
        fig="fig_framework.png",
        title="Why Current Remedies Fail & Our Two-Regime Paradigm",
        zones=[(0.01, 0.04, 0.31, 0.92), (0.33, 0.04, 0.33, 0.92), (0.67, 0.04, 0.32, 0.92)],
        narr=(
            "Current pipelines either subtract a fitted one-second warp or down-weight fast frames during smoothing, yet both fail clinically. "
            "Coherent organ drift dominates one-second warps below 50 pixels, while camera repositioning coincides with tool exchanges. "
            "Our analysis separates two regimes: 20-hertz warp chaining for continuous trajectories, and hazard-aware multi-backbone fusion for 1-fps recognition."
        ),
    ),
    dict(
        id="s04_architecture",
        kind="fig_focus",
        fig="fig_architecture.png",
        title="Motion-Aware Trajectory & Multi-Backbone Fusion Architecture",
        zones=[(0.01, 0.03, 0.98, 0.56), (0.01, 0.60, 0.34, 0.38), (0.35, 0.60, 0.64, 0.38)],
        narr=(
            "In our architecture, ResNet-50, ConvNeXt-Tiny, and Swin-Tiny predict parallel scores for instruments, verbs, targets, and triplets, "
            "followed by simplex fusion, causal or zero-phase temporal filtering, and hierarchical triplet calibration. "
            "In parallel, a 20-hertz Lucas-Kanade and RANSAC chainer stabilizes continuous camera and instrument trajectories."
        ),
    ),
    dict(
        id="s05_datasets",
        kind="fig_bullets",
        fig="fig_simulator_showcase.png",
        title="Multi-Source Experimental Design Across Three Evidence Domains",
        bullets=[
            "CholecT50 & CholecT45 (Clinical, 1 fps): 50 surgeries, 100,801 pairs, official 5-fold CV, 6 triplet AP metrics",
            "StereoMIS (Robotic In-Vivo, 53-60 Hz): 10 synchronized da Vinci Xi sequences with 6-DoF camera kinematics & tool masks",
            "Simulator v3 & SimTraj-Bench (Controlled 2.5-D): real CholecT50 textures, exact still masks R, 6 articulated tool actions",
            "Every analytical property is cross-validated across clinical benchmarks, robotic kinematics, and controlled simulation",
        ],
        narr=(
            "We evaluate across three complementary sources: 100,801 clinical pairs on CholecT50 and CholecT45 under official five-fold validation. "
            "We further test ten in-vivo da Vinci Xi sequences on StereoMIS with forward-kinematics ground truth, "
            "together with controlled 2.5-D scenes in Simulator v3 and SimTraj-Bench."
        ),
    ),
    dict(
        id="s06_stereomis_traj",
        kind="clip",
        clip="clip02_20hz_vs_1s_stabilization",
        title="Dynamic Sequence 1: 20-Hz Chaining vs. 1-s Warps on StereoMIS (E2)",
        narr=(
            "Watch two live five-second robotic sequences from StereoMIS under rapid camera panning. "
            "Uncompensated tool tips drift across hundreds of pixels and direct one-second warps lose correspondence. "
            "Chaining 20-hertz homographies locks onto background tissue and recovers smooth tool paths matching da Vinci kinematics, "
            "cutting five-second camera trajectory error by 60.1 percent and moving tool error by up to 38.5 percent."
        ),
    ),
    dict(
        id="s07_organ_drift",
        kind="clip",
        clip="clip03_organ_drift_boundary",
        title="Dynamic Sequence 2: Organ-Drift Boundary & Spatial Support (E2-E3)",
        narr=(
            "Why does decoupling break at low camera speeds? "
            "In this calm StereoMIS clip, the camera moves under 14 pixels, yet breathing shifts tissue coherently at 6 to 13 pixels per second, pulling the fitted warp onto moving anatomy. "
            "Our simulator sweep across rigid still ratio alpha confirms that warps fail whenever rigid support shrinks or organ drift exceeds camera speed."
        ),
    ),
    dict(
        id="s08_simtraj_6actions",
        kind="clip",
        clip="clip04_simtraj_6patterns",
        title="Dynamic Sequence 3: 6-Class Surgical Motion Recognition (SimTraj-Bench, E4)",
        narr=(
            "Here all six simulated surgical motion patterns play simultaneously under fast camera panning: sweep, grasp-cycle, pull, dissect-oscillate, insert, and withdraw. "
            "Red raw trails are severely distorted by camera motion, whereas teal 20-hertz stabilized trails recover the true tool kinematics, "
            "lifting six-class motion recognition from 50 to 59 percent up to 83 to 94 percent across camera policies."
        ),
    ),
    dict(
        id="s09_motion_drop_blur",
        kind="clip",
        clip="clip05_motion_drop_blur",
        title="Dynamic Sequence 4: Cross-Architecture Motion Drop & Blur Audit (E5-E6)",
        narr=(
            "On CholecT50, fast Q5 camera motion lowers single-frame instrument AP by 8.5 to 10 points and verb AP by 6.5 to 7.2 points across ResNet-50, ConvNeXt-Tiny, and Swin-Tiny alike, hitting thin tools like scissors hardest. "
            "Sweeping synthetic motion blur to 24 pixels and matching sharpness shows exposure blur explains only 7 percent of this loss."
        ),
    ),
    dict(
        id="s10_routes_hazard",
        kind="clip",
        clip="clip06_six_routes_and_hazard",
        title="Dynamic Sequence 5: Six-Route 1-fps Audit & 5.32x Transition Hazard (E7-E8)",
        narr=(
            "Auditing six one-hertz camera-motion fusion routes against matched controls reveals that none improve recognition, while strong ego pretraining hurts by 11.8 points. "
            "Moreover, because camera movement coincides with tool exchanges, step transition hazard surges 5.32 times in Q5. "
            "Motion discounting collapses Q5 transition AP to 54.8 percent, whereas our hazard-boosted filter lifts it to 81.9 percent."
        ),
    ),
    dict(
        id="s11_vid02_timeline",
        kind="clip",
        clip="clip07_vid02_45s_timeline",
        title="Dynamic Sequence 6: 45-s Clinical High-Motion Timeline (CholecT50 VID02, E8-E9)",
        narr=(
            "This continuous 45-second clinical sequence from CholecT50 video two tracks recognition frame by frame. "
            "When optical flow spikes above 160 pixels per second, single-frame ResNet-50 drops both scissors and cut, while motion discounting lags at tool boundaries. "
            "Our three-backbone online causal and offline zero-phase fusion maintain accurate, stable predictions throughout every motion burst."
        ),
    ),
    dict(
        id="s12_triplet_gallery",
        kind="clip",
        clip="clip08_clinical_triplet_gallery",
        title="Dynamic Sequence 7: High-Motion Clinical Action-Triplet Sequences (E9)",
        narr=(
            "We next inspect six diverse action triplets under sudden camera shifts up to 281 pixels per second, including retract, dissect, coagulate, clip, cut, and aspirate. "
            "Alternating consecutive frames highlights severe viewpoint jumps where single-frame CNNs and motion discounting fail, "
            "while multi-backbone fusion reliably recovers instrument, verb, and triplet probabilities."
        ),
    ),
    dict(
        id="s13_ablation_neural",
        kind="clip",
        clip="clip09_ablation_and_sota",
        title="Dynamic Sequence 8: Equal-Budget Diversity, Neural Heads & Calibration (E9)",
        narr=(
            "Five-fold ablations confirm that an equal-budget heterogeneous ensemble beats a three-seed homogeneous ensemble on every fold and cuts high-motion verb calibration error by 84 percent. "
            "On identical features, parameter-free score filtering with hierarchical calibration outperforms MS-TCN, GRU, Bi-Transformer, and standalone relational heads at 33 to 45 frames per second."
        ),
    ),
    dict(
        id="s14_sota_tables",
        kind="table",
        title="Official 5-Fold SOTA Comparison on CholecT50 & CholecT45",
        narr=(
            "On official five-fold benchmarks, our online fusion beats all published online methods across all six metrics on CholecT50 and CholecT45, reaching 95.4 and 96.0 percent instrument AP. "
            "Offline, we set new highs on instruments, verbs, and targets, while noting that triplet AP of 40.4 and 41.7 trails specialized mixture-of-experts and graph ensembles."
        ),
    ),
    dict(
        id="s15_conclusion",
        kind="end",
        title="Limitations, Conclusions & Open-Source Reproducibility",
        bullets=[
            "Limitations: 1-fps clinical labels leave 25-Hz verb fusion untested; single-center CholecT data; offline IVT trails MoE graphs",
            "Camera ego-motion degrades all visual families by 8.5-10.0 I-AP & 6.5-7.2 V-AP; blur explains only 7%",
            "Two-regime solution: 20-Hz warp chaining (-60.1% cam ATE, -38.5% tool ATE) + 1-fps multi-backbone score fusion",
            "Hazard-aware online & offline fusion sets new online SOTA across all 6 metrics on CholecT50 & CholecT45 (33-45 FPS)",
        ],
        narr=(
            "In conclusion, separating 20-hertz trajectory chaining from one-hertz hazard-aware multi-backbone fusion makes surgical recognition reliable when the endoscope moves. "
            "All code, simulation benchmarks, and verification scripts are available on GitHub. Thank you."
        ),
    ),
]
