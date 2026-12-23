# Narration Script — Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition

## Slide 1: Ego-Motion Decoupling Boundaries (8.0 s)

Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition.

## Slide 2: Dynamic Sequence 1: Entangled Endoscopic Motion in Live Surgery (E1) (37.4 s)

In minimally invasive surgery, the laparoscope moves almost constantly to follow instruments and reframe anatomy. These two live da Vinci sequences and optical flow maps show how rigid camera panning blends with articulated tools and deformable tissue. Across all 100,801 pairs of CholecT50, median one-second displacement reaches 25.7 pixels and strictly static pixels vanish. A single global homography explains majority motion in only 38.1 percent of pairs, leaving a 5.7-pixel non-planar residual.

## Slide 3: Unified Two-Regime Paradigm & Operational Boundary (3.0 s)

Our two-regime framework.

## Slide 4: Motion-Aware Trajectory & Multi-Backbone Fusion Architecture (3.0 s)

Trajectory chaining and score fusion.

## Slide 5: Three Validation Domains: CholecT50, StereoMIS & Simulator v3 (3.0 s)

Three evaluation domains.

## Slide 6: Dynamic Sequence 2: 20-Hz Chaining vs. 1-s Warps on StereoMIS (E2) (43.2 s)

Here are three five-second StereoMIS robotic sequences, selected for rapid endoscope panning. On the left, raw instrument tips drift across hundreds of pixels and direct one-second warps lose correspondence. In the center, chaining 20-hertz sparse homographies stabilizes the tissue frame without deep optical flow. On the right, recovered camera and distal-tip trajectories stay close to da Vinci kinematics. Across all 180 windows, 20-hertz chaining cuts camera trajectory error by 66.5 percent, and in moving windows it cuts tool centroid error by 72.8 percent. In calm windows, however, chaining adds drift, as the next sequence shows.

## Slide 7: Dynamic Sequence 3: Low-Speed Organ-Drift Boundary & Still Support (E2-E3) (35.5 s)

Why can geometric decoupling fail even when the endoscope barely moves? In this calm StereoMIS clip, the endoscope moves only 13.7 pixels, yet breathing shifts organs coherently at 6.3 to 13.2 pixels per second. Global consensus locks onto moving tissue instead of the camera, inflating warp error to 33.6 and 42.9 pixels. On the right, sweeping the rigid still ratio alpha in Simulator v3 shows that even fits on the true still set lose skill as rigid support shrinks or tissue jitter grows.

## Slide 8: Dynamic Sequence 4: 6-Class Surgical Motion Recognition (SimTraj-Bench, E4) (41.2 s)

Here all six simulated surgical motion patterns play simultaneously under fast L3 camera panning: sweep, grasp-cycle, pull, dissect-oscillate, insert, and withdraw. Muted red trails show raw camera-frame tips distorted by scope panning, whereas chained trails recover true tool kinematics. At fast L3 speed, chaining cuts camera error from 56.5 to 1.34 pixels and tip error from 47.9 to 1.01 pixels. Across medium and fast camera levels and all camera policies, six-class accuracy rises from 39 to 55 percent up to 78 to 97 percent.

## Slide 9: Dynamic Sequence 5: Cross-Architecture Motion Drop & Blur Audit (E5-E6) (41.1 s)

On CholecT50, moving from calm Q1 to fast Q5 camera motion drops single-frame instrument AP by 8.5 to 10.0 points and verb AP by 6.5 to 7.2 points across ResNet-50, ConvNeXt-Tiny, and Swin-Tiny. In the middle panel, thin-shafted tools such as scissors, bipolar, and irrigator suffer the sharpest loss yet recover strongly with temporal filtering. On the right, sweeping synthetic motion blur up to 24 pixels and matching real Q5 sharpness shows that exposure blur explains only 7 percent of the high-motion drop.

## Slide 10: Dynamic Sequence 6: Six-Route 1-fps Audit & 5.32x Transition Hazard (E7-E8) (44.5 s)

Auditing six canonical one-hertz camera-motion fusion routes against matched controls reveals that none passes our acceptance criterion, while strong ego pretraining causes an 11.8-point negative transfer. Motion-discounted filtering also backfires because surgeons pan the camera while exchanging tools, raising the tool-flip probability 5.32 times from Q1 to Q5. Optimal causal gain therefore rises with motion, motion discounting collapses Q5 transition AP to 54.8 percent, and a hazard-boosted filter lifts it to 81.9 percent, still below the 84.2 percent of unsmoothed single frames.

## Slide 11: Dynamic Sequence 7: 45-s Clinical High-Motion Timeline (CholecT50 VID02, E8-E9) (46.0 s)

This continuous 45-second clinical sequence from CholecT50 video two tracks scissors cutting tissue across repeated Q5 motion bursts exceeding 160 pixels per second. Watch the cursor advance second by second across camera flow, instrument presence, and cutting action probabilities. Single-frame ResNet-50 drops out sharply during camera shifts, while motion-discounted EMA lags behind tool entry and exit. At a threshold of one half, our three-backbone fusion labels scissors correctly in 82 percent of frames online and 87 percent offline, against 62 percent for ResNet-50. The remaining errors fall at the clip start and around tool withdrawal and re-insertion.

## Slide 12: Dynamic Sequence 8: Selected High-Motion Action Triplets, MAF-Full M5 (E9) (39.3 s)

Here are six clinical frame pairs under camera shifts from 53 up to 281 pixels per second, selected for a large gain over the single-frame baseline. They span retracting gallbladder, dissecting, coagulating liver, clipping cystic duct, cutting, and aspirating fluid. Alternating frame t minus 1 and frame t beside each RAFT flow map reveals abrupt viewpoint jumps where the single-frame baseline scores low. Heterogeneous fusion raises the instrument, verb, and triplet scores over that baseline, although two of the six triplet scores stay below one half.

## Slide 13: Dynamic Sequence 9: Equal-Budget Diversity, Neural Heads & Calibration (E9) (46.8 s)

Five-fold ablations show why heterogeneous fusion helps. Under an equal three-model budget, combining CNN, ConvNeXt, and Transformer backbones beats a three-seed homogeneous ensemble on all five folds. Relative to single-frame ResNet-50, the full model cuts Q5 verb calibration error by 83 percent. On identical features, parameter-free score filtering with hierarchical calibration outperforms MS-TCN, GRU, Bi-Transformer, and standalone relational decoders. Offline accuracy varies by 0.3 AP across a wide gain range, and the variants run at 21.9 to 45.0 frames per second on one A100 GPU.

## Slide 14: Official 5-Fold Comparison on CholecT50 & CholecT45 (3.0 s)

Official five-fold comparison.

## Slide 15: Limitations, Conclusions & Open-Source Reproducibility (3.0 s)

Thank you. Our code is on GitHub.
