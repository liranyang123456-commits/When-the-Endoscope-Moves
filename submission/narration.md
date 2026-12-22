# Narration Script — Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition

## Slide 1: Ego-Motion Decoupling Boundaries (7.0 s)

Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition.

## Slide 2: Dynamic Sequence 1: Entangled Endoscopic Motion in Live Surgery (E1) (36.2 s)

In minimally invasive surgery, the laparoscope moves almost constantly to follow instruments and reframe anatomy. These two live da Vinci sequences and optical flow maps show how rigid camera panning blends with articulated tools and deformable tissue. Across all 100,801 pairs of CholecT50, median one-second displacement reaches 25.7 pixels and strictly static pixels vanish. A single global homography explains majority motion in only 38.1 percent of pairs, leaving a 5.7-pixel non-planar residual.

## Slide 3: Unified Two-Regime Paradigm & Operational Boundary (3.0 s)

Overview of our unified two-regime theoretical and fusion framework.

## Slide 4: Motion-Aware Trajectory & Multi-Backbone Fusion Architecture (3.0 s)

Architecture combining 20-hertz trajectory chaining with multi-backbone score fusion.

## Slide 5: Three Validation Domains: CholecT50, StereoMIS & Simulator v3 (3.0 s)

Evaluated across CholecT50, robotic StereoMIS, and Simulator v3.

## Slide 6: Dynamic Sequence 2: 20-Hz Chaining vs. 1-s Warps on StereoMIS (E2) (40.9 s)

Watch three live five-second StereoMIS robotic sequences under rapid endoscope panning across P2_2, P2_0, and P2_1. On the left, raw instrument tips drift across hundreds of pixels and direct one-second warps lose correspondence. In the center, chaining 20-hertz sparse homographies stabilizes the tissue frame without deep optical flow. On the right, recovered camera and distal-tip trajectories closely match da Vinci kinematics. Across all 180 windows, 20-hertz chaining cuts camera trajectory error by 60.1 percent and moving tool error by 38.5 percent.

## Slide 7: Dynamic Sequence 3: Low-Speed Organ-Drift Boundary & Still Support (E2-E3) (40.9 s)

Why does geometric decoupling fail across most one-second clinical pairs? In this calm StereoMIS clip, the endoscope moves only 13.7 pixels, yet breathing shifts organs coherently at 6.3 to 12.9 pixels per second. Global consensus locks onto moving tissue instead of the camera, inflating warp error to 33.7 and 42.9 pixels. On the right, sweeping the rigid still ratio alpha in Simulator v3 confirms that skill collapses as rigid support shrinks or tissue jitter grows, explaining why one-second warps fail across the lower 75.5 percent of CholecT50.

## Slide 8: Dynamic Sequence 4: 6-Class Surgical Motion Recognition (SimTraj-Bench, E4) (40.5 s)

Here all six simulated surgical motion patterns play simultaneously under fast L3 camera panning: sweep, grasp-cycle, pull, dissect-oscillate, insert, and withdraw. Muted red trails show raw camera-frame tips distorted by scope panning, whereas steel-blue 20-hertz stabilized trails recover true tool kinematics. At fast L3 speed, chaining cuts camera error from 56.3 to 2.71 pixels and tip error from 48.0 to 1.85 pixels. Across all camera policies, 6-class motion accuracy jumps from 50 to 59 percent up to 83 to 94 percent.

## Slide 9: Dynamic Sequence 5: Cross-Architecture Motion Drop & Blur Audit (E5-E6) (38.2 s)

On CholecT50, moving from calm Q1 to fast Q5 camera motion drops single-frame instrument AP by 8.5 to 10.0 points and verb AP by 6.5 to 7.2 points across ResNet-50, ConvNeXt-Tiny, and Swin-Tiny. In the middle panel, thin-shafted tools such as scissors, bipolar, and irrigator suffer the sharpest loss yet recover strongly with temporal filtering. On the right, sweeping synthetic motion blur up to 24 pixels and matching real Q5 sharpness shows that exposure blur explains only 7 percent of the high-motion drop.

## Slide 10: Dynamic Sequence 6: Six-Route 1-fps Audit & 5.32x Transition Hazard (E7-E8) (36.1 s)

Auditing six canonical one-hertz camera-motion fusion routes against matched controls reveals that none improve recognition, while strong ego pretraining causes an 11.8-point negative transfer. Motion-discounted filtering also backfires because surgeons pan the camera while exchanging tools, raising step transition hazard 5.32 times from Q1 to Q5. Optimal causal gain therefore rises with motion, motion discounting collapses Q5 transition AP to 54.8 percent, and our hazard-boosted filter lifts it to 81.9 percent.

## Slide 11: Dynamic Sequence 7: 45-s Clinical High-Motion Timeline (CholecT50 VID02, E8-E9) (35.4 s)

This continuous 45-second clinical sequence from CholecT50 video two tracks scissors cutting tissue across repeated Q5 motion bursts exceeding 160 pixels per second. Watch the cursor advance second by second across camera flow, instrument presence, and cutting action probabilities. Single-frame ResNet-50 drops out sharply during camera shifts, while motion-discounted EMA lags behind tool entry and exit. Our three-backbone online causal and offline bidirectional fusion stay accurate and stable throughout every motion burst.

## Slide 12: Dynamic Sequence 8: High-Motion Clinical Action-Triplet Sequences (E9) (33.1 s)

Here are six clinical consecutive frame pairs under sudden camera shifts from 53 up to 281 pixels per second. They span retracting gallbladder, dissecting, coagulating liver, clipping cystic duct, cutting, and aspirating fluid. Alternating frame t minus 1 and frame t beside each RAFT flow map reveals abrupt viewpoint jumps where single-frame CNNs and motion discounting fail. Across all six sequences, heterogeneous multi-backbone fusion restores reliable instrument, verb, and triplet scores.

## Slide 13: Dynamic Sequence 9: Equal-Budget Diversity, Neural Heads & Calibration (E9) (40.8 s)

Five-fold ablations confirm why heterogeneous fusion excels. Under an equal three-model budget, combining CNN, ConvNeXt, and Transformer backbones beats a three-seed homogeneous ensemble on all five folds and cuts Q5 verb calibration error by 84 percent. On identical features, parameter-free score filtering with hierarchical calibration outperforms MS-TCN, GRU, Bi-Transformer, and standalone relational decoders. Accuracy stays within 0.3 AP across a wide gain plateau while running at 21.9 to 45.0 frames per second on one A100 GPU.

## Slide 14: Official 5-Fold SOTA Comparison on CholecT50 & CholecT45 (3.0 s)

Official five-fold SOTA comparison on CholecT50 and CholecT45.

## Slide 15: Limitations, Conclusions & Open-Source Reproducibility (3.0 s)

Thank you. Full code and benchmarks are on GitHub.
