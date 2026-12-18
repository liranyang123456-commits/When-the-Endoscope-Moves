# Narration Script — When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition

## Slide 1: When the Endoscope Moves (15.3 s)

Welcome to our presentation, When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition. We examine how continuous camera motion disrupts laparoscopic video understanding and how a two-regime fusion framework restores reliability.

## Slide 2: Entangled Endoscopic Motion in Live Surgery (Experiment E1) (24.0 s)

In laparoscopy, the camera moves almost constantly, mixing rigid panning with tool articulation and soft-tissue deformation. As these live sequences and optical flow fields illustrate, strictly static pixels vanish across CholecT50: median one-second flow reaches 25.7 pixels, and one global warp explains majority motion in only 38.1 percent of pairs.

## Slide 3: Why Current Remedies Fail & Our Two-Regime Paradigm (24.8 s)

Current pipelines either subtract a fitted one-second warp or down-weight fast frames during smoothing, yet both fail clinically. Coherent organ drift dominates one-second warps below 50 pixels, while camera repositioning coincides with tool exchanges. Our analysis separates two regimes: 20-hertz warp chaining for continuous trajectories, and hazard-aware multi-backbone fusion for 1-fps recognition.

## Slide 4: Motion-Aware Trajectory & Multi-Backbone Fusion Architecture (24.5 s)

In our architecture, ResNet-50, ConvNeXt-Tiny, and Swin-Tiny predict parallel scores for instruments, verbs, targets, and triplets, followed by simplex fusion, causal or zero-phase temporal filtering, and hierarchical triplet calibration. In parallel, a 20-hertz Lucas-Kanade and RANSAC chainer stabilizes continuous camera and instrument trajectories.

## Slide 5: Multi-Source Experimental Design Across Three Evidence Domains (22.5 s)

We evaluate across three complementary sources: 100,801 clinical pairs on CholecT50 and CholecT45 under official five-fold validation. We further test ten in-vivo da Vinci Xi sequences on StereoMIS with forward-kinematics ground truth, together with controlled 2.5-D scenes in Simulator v3 and SimTraj-Bench.

## Slide 6: Dynamic Sequence 1: 20-Hz Chaining vs. 1-s Warps on StereoMIS (E2) (26.8 s)

Watch two live five-second robotic sequences from StereoMIS under rapid camera panning. Uncompensated tool tips drift across hundreds of pixels and direct one-second warps lose correspondence. Chaining 20-hertz homographies locks onto background tissue and recovers smooth tool paths matching da Vinci kinematics, cutting five-second camera trajectory error by 60.1 percent and moving tool error by up to 38.5 percent.

## Slide 7: Dynamic Sequence 2: Organ-Drift Boundary & Spatial Support (E2-E3) (22.8 s)

Why does decoupling break at low camera speeds? In this calm StereoMIS clip, the camera moves under 14 pixels, yet breathing shifts tissue coherently at 6 to 13 pixels per second, pulling the fitted warp onto moving anatomy. Our simulator sweep across rigid still ratio alpha confirms that warps fail whenever rigid support shrinks or organ drift exceeds camera speed.

## Slide 8: Dynamic Sequence 3: 6-Class Surgical Motion Recognition (SimTraj-Bench, E4) (26.2 s)

Here all six simulated surgical motion patterns play simultaneously under fast camera panning: sweep, grasp-cycle, pull, dissect-oscillate, insert, and withdraw. Red raw trails are severely distorted by camera motion, whereas teal 20-hertz stabilized trails recover the true tool kinematics, lifting six-class motion recognition from 50 to 59 percent up to 83 to 94 percent across camera policies.

## Slide 9: Dynamic Sequence 4: Cross-Architecture Motion Drop & Blur Audit (E5-E6) (26.3 s)

On CholecT50, fast Q5 camera motion lowers single-frame instrument AP by 8.5 to 10 points and verb AP by 6.5 to 7.2 points across ResNet-50, ConvNeXt-Tiny, and Swin-Tiny alike, hitting thin tools like scissors hardest. Sweeping synthetic motion blur to 24 pixels and matching sharpness shows exposure blur explains only 7 percent of this loss.

## Slide 10: Dynamic Sequence 5: Six-Route 1-fps Audit & 5.32x Transition Hazard (E7-E8) (28.3 s)

Auditing six one-hertz camera-motion fusion routes against matched controls reveals that none improve recognition, while strong ego pretraining hurts by 11.8 points. Moreover, because camera movement coincides with tool exchanges, step transition hazard surges 5.32 times in Q5. Motion discounting collapses Q5 transition AP to 54.8 percent, whereas our hazard-boosted filter lifts it to 81.9 percent.

## Slide 11: Dynamic Sequence 6: 45-s Clinical High-Motion Timeline (CholecT50 VID02, E8-E9) (25.5 s)

This continuous 45-second clinical sequence from CholecT50 video two tracks recognition frame by frame. When optical flow spikes above 160 pixels per second, single-frame ResNet-50 drops both scissors and cut, while motion discounting lags at tool boundaries. Our three-backbone online causal and offline zero-phase fusion maintain accurate, stable predictions throughout every motion burst.

## Slide 12: Dynamic Sequence 7: High-Motion Clinical Action-Triplet Sequences (E9) (23.8 s)

We next inspect six diverse action triplets under sudden camera shifts up to 281 pixels per second, including retract, dissect, coagulate, clip, cut, and aspirate. Alternating consecutive frames highlights severe viewpoint jumps where single-frame CNNs and motion discounting fail, while multi-backbone fusion reliably recovers instrument, verb, and triplet probabilities.

## Slide 13: Dynamic Sequence 8: Equal-Budget Diversity, Neural Heads & Calibration (E9) (24.3 s)

Five-fold ablations confirm that an equal-budget heterogeneous ensemble beats a three-seed homogeneous ensemble on every fold and cuts high-motion verb calibration error by 84 percent. On identical features, parameter-free score filtering with hierarchical calibration outperforms MS-TCN, GRU, Bi-Transformer, and standalone relational heads at 33 to 45 frames per second.

## Slide 14: Official 5-Fold SOTA Comparison on CholecT50 & CholecT45 (25.6 s)

On official five-fold benchmarks, our online fusion beats all published online methods across all six metrics on CholecT50 and CholecT45, reaching 95.4 and 96.0 percent instrument AP. Offline, we set new highs on instruments, verbs, and targets, while noting that triplet AP of 40.4 and 41.7 trails specialized mixture-of-experts and graph ensembles.

## Slide 15: Limitations, Conclusions & Open-Source Reproducibility (15.9 s)

In conclusion, separating 20-hertz trajectory chaining from one-hertz hazard-aware multi-backbone fusion makes surgical recognition reliable when the endoscope moves. All code, simulation benchmarks, and verification scripts are available on GitHub. Thank you.
