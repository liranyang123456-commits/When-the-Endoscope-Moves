# Cover Letter — IEEE Transactions on Circuits and Systems for Video Technology

Dear Editor-in-Chief,

We submit the manuscript **"Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition"** by Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan for consideration as a regular paper in the *IEEE Transactions on Circuits and Systems for Video Technology*.

## The scenario and the problem

The paper addresses laparoscopic surgery, where every video is recorded by a moving camera. Workflow analysis, skill assessment, and decision-support displays all need to know which instruments are in the field and what they are doing. This is hardest when the scope sweeps across the abdomen while a tool is being exchanged. On the public CholecT50 benchmark, three standard recognizers lose 8.5–10.0 points of instrument average precision (AP) between the calmest and the fastest fifth of the frames. Benchmarks report one average over all frames, so this loss has, to our knowledge, gone unmeasured.

Current methods use two remedies. They fit a homography between frames and subtract the camera motion, or they give fast frames less weight when smoothing over time. We show that both rest on assumptions that often fail in the abdomen:

- **Subtracting the camera.** Clinical benchmarks provide one frame per second. A standard homography fit is then rejected on 61.3% of the frame pairs, and drifting organs are easily mistaken for camera motion.
- **Trusting fast frames less.** Tool changes are 5.32 times more frequent in fast motion, while the squared prediction error grows only 1.48–1.64 times. A filter that slows down on fast frames reacts late exactly when the label changes.

## What is new

1. **Theory.** We derive when a homography can recover the camera motion (enough rigid support, a camera faster than the drifting organs, and frames close enough to match) and which filter gain is optimal when noise and label changes both depend on motion. The analysis separates two regimes: video at 20 Hz or more, and 1-fps frames.
2. **MAF-Track for video rate, with a simulator.** Chained, gated homographies stabilize camera and tool paths on a CPU. Our simulator provides what clinical video cannot: the exact rigid area, the true tool path, and a controllable camera policy.
3. **Measurement at 1 fps.** We measure camera motion on 100,801 frame pairs and its cost for 25 trained recognizers, attribute only about 7% of the loss to blur, and test six ways of using motion at 1 fps against matched controls. None helps.
4. **Flow-free fusion for 1 fps.** Motion-Aware Fusion (MAF) combines encoders from different families, filters their scores with a constant or zero-phase gain, and calibrates action triplets from their components. The same pipeline serves Tiny and Base encoders.

## Quantitative comparison

All recognition results use the official five-fold protocol. Prior values are those published by their authors.

| Measure | Best compared method | Ours | Change |
|---|---|---|---|
| Instrument AP, CholecT50, online | 95.3% (DiffTriplet-SDSwin) | 96.2% | +0.9 points (19% less error) |
| Instrument AP, CholecT45, online | 95.7% (TRCoRSurg) | 96.3% | +0.6 points (14% less error) |
| Instrument AP, CholecT50, offline | 95.3% (DiffTriplet-SDSwin, online) | 96.6% | +1.3 points (28% less error) |
| Instrument AP, CholecT45, offline | 95.7% (TRCoRSurg, online) | 96.8% | +1.1 points (26% less error) |
| Triplet AP, CholecT50 / CholecT45, online | 40.3% / 40.9% | 42.0% / 43.4% | +1.7 / +2.5 points |
| Triplet AP, CholecT50 / CholecT45, offline | 40.3% / 43.4% | 42.8% / 44.6% | +2.5 / +1.2 points |
| All 24 tabulated APs (6 metrics, 2 datasets, 2 modes) | best prior per value | MAF-B / MAF-XL | 23 of 24 lead; online target AP on CholecT50 trails by 0.6 points |
| Online instrument AP, three models each, CholecT50 | 3 × ResNet-50 | MAF (three families) | +1.41 points (5/5 folds, p = 0.0083) |
| 5-s camera path error, StereoMIS | 96.52 px (uncompensated) | 32.31 px | −66.5% |
| 5-s tool path error, StereoMIS | 42.24 px (uncompensated) | 17.33 px | −59.0% (−72.8% in moving windows) |
| Six-class action accuracy, simulated clips | 39.3–54.7% (uncompensated) | 78.1–96.9% | +35.5 to +46.5 points |

The recognition rows use MAF-B (ConvNeXt-B and Swin-B, 30.7 frames per second on one A100 GPU) or MAF-XL (which adds the three Tiny-encoder families, 14.2 frames per second). In instrument recognition, our primary task, MAF has the highest AP of all compared methods in both modes on both datasets. The gain over the Tiny variants comes from the stronger encoders; the fusion, filter, and calibration are unchanged and still add 1.4 points of instrument AP and 5.2 points of triplet AP on top of the Base encoders (1.9 and 4.7 on Tiny encoders). Two 2026 preprints (SPIRIT and STRIDE) report triplet AP up to 0.5 points higher on three of four values, and the manuscript reports this. With Tiny encoders (26.4–54.3 frames per second), MAF is level with the best methods in instrument AP but trails in online triplet AP.

## Fit to the journal

The paper concerns motion decomposition, video stabilization, temporal filtering, and real-time recognition, which are core topics of TCSVT. It builds on work published in the journal on surgical triplets (Xi et al., 2022; Hu et al., 2026), surgical phases and scenes (Fan et al., 2026; Shen et al., 2026), and video stabilization (Zhao and Ling, 2021; Liu et al., 2022). The finding that motion and label changes are linked should also interest readers who work on other videos in which the camera follows the event.

## Declarations

This manuscript is original, unpublished, and not under consideration elsewhere. All authors have approved the submission and declare no competing interests. The study uses only public, de-identified data (CholecT50, CholecT45, StereoMIS); no new human or animal experiments were conducted. As disclosed in the Acknowledgment, the authors used the generative AI systems Claude (Anthropic) and Gemini (Google), through coding assistants, to draft and edit text in all sections and in the supplementary material, and to write and edit scripts for analysis, verification, plotting, figure layout, and packaging. The narration of Supplementary Video S1 is synthesized with a neural text-to-speech service. No figure contains AI-generated imagery. The authors reviewed and edited all of this content and take full responsibility for the published work. Code, the simulator, and result summaries are available at https://github.com/liranyang123456-commits/When-the-Endoscope-Moves.

The submission comprises the manuscript, a supplementary PDF, and a narrated supplementary video.

Thank you for your time and consideration.

Sincerely,

**Ranyang Li** (Corresponding Author)  
School of Artificial Intelligence and Big Data  
Henan University of Technology, Zhengzhou 450001, China  
E-mail: lry@haut.edu.cn
