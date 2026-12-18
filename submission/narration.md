# Narration script (861 words, about 6 minutes)

## Slide 1: When the Endoscope Moves

Hello. This talk presents our work, When the Endoscope Moves. We study camera ego-motion identifiability and multi-backbone fusion for surgical instrument and action recognition in laparoscopic video.

## Slide 2: Clinical scenario and problem

In laparoscopy the camera never stands still. Assistants and robotic arms pan to follow instruments, zoom in for dissection, and pull back to reframe organs. So camera motion is mixed with tool manipulation and tissue deformation. Standard benchmarks such as CholecT50 annotate at one frame per second and hide this effect inside one aggregate score. When we split frames by motion, recognition drops by eight and a half to ten instrument AP points, and six and a half to seven verb AP points, from the calmest to the fastest quintile. This holds for convolutional, ConvNeXt and transformer backbones, and exposure blur explains only seven percent of the loss.

## Slide 3: Why existing remedies fail

Two remedies dominate the literature. The first is geometric decoupling: fit a background warp and subtract camera motion. But over a one second interval, organs drift coherently by six to thirteen pixels per second, so a fitted warp tracks tissue rather than the camera, and direct estimation fails below fifty pixels. The second remedy down-weights fast-moving frames. Yet surgeons often move the scope while exchanging instruments. In the fastest motion quintile the transition hazard rises five point three two times, so discounting those frames blinds the filter exactly when the state changes.

## Slide 4: Unified framework

Our framework has three parts. First, projective parallax, spatial support and velocity-dominance bounds tell us when camera warps are identifiable. They show that video-rate chaining at twenty hertz stabilizes trajectories, while one-hertz decoupling fails. Second, a closed-form corruption and transition-hazard trade-off explains why motion discounting backfires. Third, a variance-reduction theorem motivates fusing complementary backbones in score space.

## Slide 5: Architecture

On the trajectory side, a twenty hertz chained Lucas-Kanade and RANSAC homography stabilizer recovers camera and ego-compensated instrument trajectories. On the recognition side, ResNet-50, ConvNeXt-Tiny and Swin-Tiny produce frame scores. These are fused with constant-gain causal filtering for online use, or zero-phase bidirectional filtering offline, followed by leak-free hierarchical triplet calibration.

## Slide 6: Datasets and benchmarks

We evaluate on three sources. CholecT50 and CholecT45 with the official five-fold splits and video-wise AP for all six triplet metrics. StereoMIS, where da Vinci kinematics give camera ground truth. And our Simulator version three with SimTraj-Bench, which uses real CholecT50 textures, exact still masks, six instrument motion patterns, and camera speeds calibrated to real CholecT50 motion.

## Slide 7: Camera motion degrades recognition

This figure shows the motion degradation. From calm to fast camera motion, instrument AP drops by eight and a half to ten points and action verb AP by six and a half to seven points; average precision falls steadily from the calmest to the fastest motion quintile, for every backbone, within individual surgeries and across sharpness bands. The failure is geometric, not just blur.

## Slide 8: 20-Hz chaining stabilizes trajectories

When frames are chained at twenty hertz, the picture changes. On StereoMIS, fast-camera one-second skill rises from zero point zero five to zero point seven seven. Five-second camera trajectory error drops by sixty point one percent, and instrument centroid and tip error by thirty one to thirty nine percent.

## Slide 9: Motion-pattern recognition in simulation

In simulation, ego-compensated trajectories raise six-class instrument motion-pattern recognition from fifty to fifty nine percent, up to eighty three to ninety four percent, a relative gain of 42 to 85 percent.

## Slide 10: Why 1-fps decoupling fails

At one frame per second, we audited six canonical camera-motion fusion routes against matched controls. None of them beat the controls. The reason is the transition hazard, which surges five point three two times during camera movement. Our hazard-aware filtering restores high-motion transition AP to eighty one point nine percent, compared with fifty four point eight percent for motion discounting.

## Slide 11: Fusion ablation

The ablation shows that heterogeneous three-backbone fusion beats equal-budget homogeneous ensembles on five of five folds. It removes fifty seven percent of high-motion single-frame instrument error and cuts action calibration error by eighty four percent, while running at thirty three to forty five frames per second on an A100.

## Slide 12: Comparison with state of the art

Against published methods, online causal fusion gives relative gains of three to seven percent on instruments, eight to eighteen percent on actions, and eleven to thirty three percent on composite triplets.

## Slide 13: SOTA tables (video-wise AP %, official 5-fold CV)

The tables give the details. Online, our method beats published online methods on all six metrics for both CholecT50 and CholecT45. Offline, we set new highs on instrument, verb and target AP. We state one limitation honestly. On full triplets, our compact two-backbone model reaches forty point four on CholecT50 and forty one point seven on CholecT45. This trails Triplet Correlations at forty two point five, and the MoeCo ensemble at forty two point six.

## Slide 14: Qualitative results

Qualitative examples show stable instrument and action predictions during fast camera repositioning, where single-frame models flicker.

## Slide 15: Limitations

There are limitations. Clinical benchmarks are at one frame per second, so whether full-rate chained warps help verb recognition needs frame-accurate full-rate data. Our simulator uses layered deformation instead of full three-dimensional organ meshes. The CholecT data come from one centre. And triplet AP still trails specialized mixture-of-experts ensembles.

## Slide 16: Conclusion

To conclude. Camera motion is a real failure condition across architectures. Our bounds separate the regime where twenty hertz chaining works from where one-hertz decoupling fails. And hazard-aware multi-backbone score fusion gives reliable recognition when the endoscope moves. Code is available on GitHub. Thank you.

