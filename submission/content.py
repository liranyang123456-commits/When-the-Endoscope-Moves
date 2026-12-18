# Shared slide content + narration. All numbers taken from paper/main_InformationFusion.pdf.
AUTHORS = "Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, Chao Fan"
AFFIL = ("Henan University of Technology  |  Henan Provincial People's Hospital  |  "
         "State Key Laboratory of VR Technology and Systems, Beihang University")
GITHUB = "https://github.com/liranyang123456-commits/When-the-Endoscope-Moves"

T50_HDR = ["Method (CholecT50)", "Mode", "I", "V", "T", "IV", "IT", "IVT"]
T50 = [
    ["Rendezvous", "Online", "89.4", "60.4", "40.3", "34.5", "31.8", "29.4"],
    ["DiffTriplet (RDV)", "Online", "92.6", "66.2", "45.0", "42.5", "42.4", "35.1"],
    ["Ours 3-BB EMA+RTAD", "Online", "95.4", "71.3", "51.8", "45.7", "46.8", "38.9"],
    ["DiffTriplet (SDSwin)", "Offline", "95.3", "70.9", "53.1", "46.4", "48.2", "40.3"],
    ["Triplet Correlations", "Offline", "-", "-", "-", "-", "-", "42.5"],
    ["Ours 3-BB MS bi-EMA+hCal", "Offline", "96.1", "72.1", "53.1", "46.5", "47.4", "39.9"],
    ["Ours 2-BB CNX+Swin", "Offline", "95.9", "71.8", "52.9", "46.6", "47.8", "40.4"],
]
T45_HDR = ["Method (CholecT45)", "Mode", "I", "V", "T", "IV", "IT", "IVT"]
T45 = [
    ["TDN (best online I/V/T)", "Online", "91.2", "65.3", "43.7", "-", "-", "33.8"],
    ["RiT", "Online", "88.6", "64.0", "43.4", "38.3", "36.9", "29.7"],
    ["Ours 3-BB EMA+RTAD", "Online", "96.0", "72.4", "52.1", "46.5", "47.6", "39.9"],
    ["MoeCo-B / MoeCo-Ens", "Offline", "94.5/94.7", "72.9/72.5", "51.5/52.3", "48.4/47.8", "46.6/47.7", "41.7/42.6"],
    ["Ours 3-BB MS bi-EMA+hCal", "Offline", "96.6", "73.3", "53.6", "47.1", "48.6", "41.0"],
    ["Ours 2-BB CNX+Swin", "Offline", "96.4", "73.3", "53.3", "47.5", "49.1", "41.7"],
]

# each slide: title, bullets, fig (png name in figs/ or None), kind, narration
SLIDES = [
 dict(kind="title", title="When the Endoscope Moves",
      sub="Camera Ego-Motion Identifiability and Multi-Backbone Fusion\nfor Surgical Instrument and Action Recognition",
      narr="Hello. This talk presents our work, When the Endoscope Moves. We study camera ego-motion identifiability and multi-backbone fusion for surgical instrument and action recognition in laparoscopic video."),
 dict(title="Clinical scenario and problem", fig=None, bullets=[
      "The laparoscope is steered continuously: panning to follow tools, zooming, reframing organs",
      "Camera ego-motion is entangled with instrument manipulation and soft-tissue deformation",
      "Benchmarks (CholecT50/T45) annotate at 1 fps and pool calm and fast-motion frames into one score",
      "From calmest to fastest motion quintile: -8.5 to -10.0 instrument AP, -6.5 to -7.2 verb AP",
      "The drop holds for CNN, ConvNeXt and ViT backbones; exposure blur explains only 7% of the loss"],
      narr="In laparoscopy the camera never stands still. Assistants and robotic arms pan to follow instruments, zoom in for dissection, and pull back to reframe organs. So camera motion is mixed with tool manipulation and tissue deformation. Standard benchmarks such as CholecT50 annotate at one frame per second and hide this effect inside one aggregate score. When we split frames by motion, recognition drops by eight and a half to ten instrument AP points, and six and a half to seven verb AP points, from the calmest to the fastest quintile. This holds for convolutional, ConvNeXt and transformer backbones, and exposure blur explains only seven percent of the loss."),
 dict(title="Why existing remedies fail", fig=None, bullets=[
      "Remedy 1 - geometric decoupling: fit a background homography and subtract camera motion",
      "  At 1 fps, coherent organ drift (6-13 px/s) dominates; 1-s warps fail below 50 px",
      "Remedy 2 - motion-discounted filtering: down-weight fast-moving frames",
      "  Scope repositioning coincides with instrument exchange: Q5 transition hazard rises 5.32x",
      "  Down-weighting then blinds the filter exactly at state transitions",
      "Six controlled 1-fps camera-motion fusion routes fail to beat matched controls"],
      narr="Two remedies dominate the literature. The first is geometric decoupling: fit a background warp and subtract camera motion. But over a one second interval, organs drift coherently by six to thirteen pixels per second, so a fitted warp tracks tissue rather than the camera, and direct estimation fails below fifty pixels. The second remedy down-weights fast-moving frames. Yet surgeons often move the scope while exchanging instruments. In the fastest motion quintile the transition hazard rises five point three two times, so discounting those frames blinds the filter exactly when the state changes."),
 dict(title="Unified framework", fig="fig_framework.png", bullets=[],
      narr="Our framework has three parts. First, projective parallax, spatial support and velocity-dominance bounds tell us when camera warps are identifiable. They show that video-rate chaining at twenty hertz stabilizes trajectories, while one-hertz decoupling fails. Second, a closed-form corruption and transition-hazard trade-off explains why motion discounting backfires. Third, a variance-reduction theorem motivates fusing complementary backbones in score space."),
 dict(title="Architecture", fig="fig_architecture.png", bullets=[],
      narr="On the trajectory side, a twenty hertz chained Lucas-Kanade and RANSAC homography stabilizer recovers camera and ego-compensated instrument trajectories. On the recognition side, ResNet-50, ConvNeXt-Tiny and Swin-Tiny produce frame scores. These are fused with constant-gain causal filtering for online use, or zero-phase bidirectional filtering offline, followed by leak-free hierarchical triplet calibration."),
 dict(title="Datasets and benchmarks", fig="fig_simulator_showcase.png", bullets=[
      "CholecT50 / CholecT45: official 5-fold CV, video-wise AP (I, V, T, IV, IT, IVT)",
      "StereoMIS: porcine da Vinci Xi sequences with robot kinematics as camera ground truth",
      "Simulator v3 / SimTraj-Bench: real CholecT50 textures, exact still masks,",
      "  6 instrument motion patterns, camera levels calibrated to real motion (13.8-81.1 px)"],
      narr="We evaluate on three sources. CholecT50 and CholecT45 with the official five-fold splits and video-wise AP for all six triplet metrics. StereoMIS, where da Vinci kinematics give camera ground truth. And our Simulator version three with SimTraj-Bench, which uses real CholecT50 textures, exact still masks, six instrument motion patterns, and camera speeds calibrated to real CholecT50 motion."),
 dict(title="Camera motion degrades recognition", fig="fig_action_recognition.png", bullets=[],
      narr="This figure shows the motion degradation. From calm to fast camera motion, instrument AP drops by eight and a half to ten points and action verb AP by six and a half to seven points; average precision falls steadily from the calmest to the fastest motion quintile, for every backbone, within individual surgeries and across sharpness bands. The failure is geometric, not just blur."),
 dict(title="20-Hz chaining stabilizes trajectories", fig="fig_trajectory.png", bullets=[],
      narr="When frames are chained at twenty hertz, the picture changes. On StereoMIS, fast-camera one-second skill rises from zero point zero five to zero point seven seven. Five-second camera trajectory error drops by sixty point one percent, and instrument centroid and tip error by thirty one to thirty nine percent."),
 dict(title="Motion-pattern recognition in simulation", fig="fig_motion_instrument.png", bullets=[],
      narr="In simulation, ego-compensated trajectories raise six-class instrument motion-pattern recognition from fifty to fifty nine percent, up to eighty three to ninety four percent, a relative gain of 42 to 85 percent."),
 dict(title="Why 1-fps decoupling fails", fig="fig_real_motion.png", bullets=[],
      narr="At one frame per second, we audited six canonical camera-motion fusion routes against matched controls. None of them beat the controls. The reason is the transition hazard, which surges five point three two times during camera movement. Our hazard-aware filtering restores high-motion transition AP to eighty one point nine percent, compared with fifty four point eight percent for motion discounting."),
 dict(title="Fusion ablation", fig="fig_ablation.png", bullets=[],
      narr="The ablation shows that heterogeneous three-backbone fusion beats equal-budget homogeneous ensembles on five of five folds. It removes fifty seven percent of high-motion single-frame instrument error and cuts action calibration error by eighty four percent, while running at thirty three to forty five frames per second on an A100."),
 dict(title="Comparison with state of the art", fig="fig_sota.png", bullets=[],
      narr="Against published methods, online causal fusion gives relative gains of three to seven percent on instruments, eight to eighteen percent on actions, and eleven to thirty three percent on composite triplets."),
 dict(kind="table", title="SOTA tables (video-wise AP %, official 5-fold CV)", bullets=[],
      narr="The tables give the details. Online, our method beats published online methods on all six metrics for both CholecT50 and CholecT45. Offline, we set new highs on instrument, verb and target AP. We state one limitation honestly. On full triplets, our compact two-backbone model reaches forty point four on CholecT50 and forty one point seven on CholecT45. This trails Triplet Correlations at forty two point five, and the MoeCo ensemble at forty two point six."),
 dict(title="Qualitative results", fig="fig_qualitative.png", fig2="fig_action_gallery.png", bullets=[],
      narr="Qualitative examples show stable instrument and action predictions during fast camera repositioning, where single-frame models flicker."),
 dict(title="Limitations", fig=None, bullets=[
      "Benchmarks are 1 fps: whether 25-fps chained warps help clinical verb recognition is untested",
      "Simulator uses layered deformation and homographic warps, not full 3-D organ meshes",
      "CholecT45 is a subset of CholecT50 from a single centre; cross-centre validation is needed",
      "Composite triplet AP trails specialised MoE ensembles and triplet-correlation graphs"],
      narr="There are limitations. Clinical benchmarks are at one frame per second, so whether full-rate chained warps help verb recognition needs frame-accurate full-rate data. Our simulator uses layered deformation instead of full three-dimensional organ meshes. The CholecT data come from one centre. And triplet AP still trails specialized mixture-of-experts ensembles."),
 dict(kind="end", title="Conclusion", bullets=[
      "Camera ego-motion is a cross-architecture failure condition for surgical recognition",
      "Identifiability bounds separate two regimes: 20-Hz chaining works, 1-fps decoupling fails",
      "Motion discounting backfires (5.32x hazard); hazard-aware multi-backbone score fusion fixes it",
      "Online: best on all 6 metrics on CholecT50 and CholecT45; 33.3-45.0 FPS"],
      narr="To conclude. Camera motion is a real failure condition across architectures. Our bounds separate the regime where twenty hertz chaining works from where one-hertz decoupling fails. And hazard-aware multi-backbone score fusion gives reliable recognition when the endoscope moves. Code is available on GitHub. Thank you."),
]
