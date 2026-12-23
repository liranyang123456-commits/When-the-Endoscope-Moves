# When the Endoscope Moves: Dual-Regime Motion-Aware Fusion for Surgical Instrument and Action Recognition

Official codebase, calibrated 2.5-D surgical motion simulator (`Simulator v3` & `SimTraj-Bench`), statistical audit pipeline, and reproducible JSON result summaries for the manuscript *Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition*.

Authors: **Ranyang Li\*** (Corresponding author, `lry@haut.edu.cn`), Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan

Repository: https://github.com/liranyang123456-commits/When-the-Endoscope-Moves

## Overview

Laparoscopic cameras move continuously during surgery, blending camera ego-motion with instrument articulation and deformable organ drift. While existing surgical video pipelines commonly prescribe geometric ego-motion decoupling or quality-discounted temporal filtering, this study establishes **exact mathematical and physical bounds on when endoscopic camera motion and tissue-frame instrument trajectories are identifiable**, and demonstrates **how hazard-aware heterogeneous multi-backbone fusion repairs high-motion surgical instrument, action verb, and triplet recognition**.

### Core Contributions & Findings

1. **Projective Identifiability, Chaining, and Hazard-Aware Fusion Theory:** Derives the 3-D $\mathrm{SE}(3)$ planar-homography parallax bound, finite-sample Gauss–Markov spatial-support conditioning and coherent-drift consensus bounds, 20-Hz trajectory-chaining error bounds (**MAF-Track**), the closed-form corruption–transition hazard trade-off for causal filtering (**MAF-Online**), and cross-family variance-reduction conditions for zero-phase multi-backbone fusion (**MAF-Offline**).
2. **Continuous Camera & Ego-Compensated Instrument Trajectories (MAF-Track on StereoMIS & SimTraj-Bench):** Against da Vinci Xi 6-DoF kinematics across 10 synchronized stereo sequences, coherent organ drift (6.3–13.2 px/s) blinds direct 1-s warps below 50 px, whereas chaining classical 20-Hz sparse homographies in **MAF-Track** lifts fast-camera 1-s skill from **0.053 to 0.777**, cuts 5-s continuous camera ATE by **66.5%** (96.52 to 32.31 px; fast $\ge 80$ px skill **0.763**) and instrument centroid ATE by **59.0%–72.8%**, and boosts 6-class simulated surgical motion-pattern recognition from **39.3%–54.7% to 78.1%–96.9%** (SimTraj-Bench, planar StereoMIS-tissue backgrounds, 300 clips per camera-speed level, 5 draws).
3. **Cross-Architecture High-Motion Recognition Audit (CholecT50, 100,801 pairs):** Fast camera motion lowers single-frame instrument AP by **8.5–10.0 points** and 10-class macro action verb AP by **6.5–7.2 points** across ResNet-50, ConvNeXt-T, and Swin-T, surviving controls for prevalence, video identity, sharpness, and transitions. Exposure blur explains only **7%** (0.7 AP) of the loss.
4. **Six-Route 1-fps Motion Audit & Transition-Hazard Verification:** All six controlled 1-fps camera-motion fusion routes (R1–R6) fail to beat matched controls (strong ego specialization causes **-11.8 AP** negative transfer). Because tool transition hazard surges **5.32x** during camera repositioning (2.64% to 14.07%), optimal causal gain $a_t^*(m)$ *increases* with motion and motion-discounted filtering collapses by **17.6–20.0 AP** on Q5 transitions.
5. **Multi-Backbone MAF & MAF-Lite Fusion on CholecT50 & CholecT45 (21.9–45.0 FPS on A100):** Leak-free heterogeneous temporal score fusion across ResNet-50, ConvNeXt-T, and Swin-T with hierarchical calibration (`hCal`) and relational triplet attention blending (`RTAD`) outperforms standalone neural sequence decoders (Causal TCN, Causal GRU, BiGRU, Bi-Transformer, RTAD) on identical backbone streams. Instrument AP matches the best reported online results (95.4/96.0) and exceeds all compared methods offline (96.0/96.6). Triplet AP trails the best causal methods, including recent preprints (SPIRIT, STRIDE).

## Official 5-Fold Benchmark Results (Video-Wise AP, %)

| Benchmark & Method | Mode | $\mathrm{AP}_I$ | $\mathrm{AP}_V$ | $\mathrm{AP}_T$ | $\mathrm{AP}_{IV}$ | $\mathrm{AP}_{IT}$ | $\mathrm{AP}_{IVT}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **CholecT50** — Rendezvous (2022) | Online (1-f) | 89.4 ± 2.0 | 60.4 ± 2.8 | 40.3 ± 2.2 | 34.5 ± 2.8 | 31.8 ± 1.0 | 29.4 ± 2.5 |
| **CholecT50** — DiffTriplet-RDV (2024) | Online causal | 92.6 ± 1.7 | 66.2 ± 2.1 | 45.0 ± 2.1 | 42.5 ± 4.3 | 42.4 ± 1.3 | 35.1 ± 2.7 |
| **CholecT50** — DiffTriplet-SDSwin (2024) | Online causal | 95.3 ± 1.4 | 70.9 ± 0.8 | 53.1 ± 2.6 | 46.4 ± 4.1 | **48.2 ± 1.8** | **40.3 ± 2.5** |
| **CholecT50** — **MAF-Online (ours, 3-BB EMA+hCal)** | Online causal | 95.2 ± 1.3 | 70.7 ± 2.3 | 51.4 ± 4.8 | 45.5 ± 4.5 | 45.8 ± 3.4 | 38.3 ± 4.1 |
| **CholecT50** — **MAF-Online + RTAD (ours)** | Online causal | **95.4 ± 1.5** | **71.3 ± 2.2** | **51.8 ± 4.0** | **45.7 ± 4.5** | **46.7 ± 3.5** | **38.9 ± 4.6** |
| **CholecT50** — **MAF-Offline MS (ours, primary)** | Offline | **96.0 ± 1.4** | **72.1 ± 2.3** | 53.1 (53.8 logit) | 46.5 ± 4.4 | 47.4 ± 3.0 | 39.9 ± 3.5 |
| **CholecT50** — **MAF-Lite (ours, 2-BB, 45 FPS)** | Offline | 95.9 ± 1.5 | 71.8 ± 1.3 | 52.9 ± 4.7 | **46.6 ± 5.0** | 47.8 ± 3.2 | **40.4 ± 3.6** |
| **CholecT45** — DiffTriplet-SDSwin (2024) | Online causal | 95.1 ± 1.6 | 71.1 ± 1.3 | 51.7 ± 3.3 | 46.2 ± 3.9 | 47.4 ± 2.4 | 40.2 ± 1.9 |
| **CholecT45** — MoeCo-T / B (2026, Swin-T / B) | Offline MoE | 93.8 / 94.5 | 72.1 / 72.9 | 51.1 / 51.5 | 47.5 / **48.4** | 46.6 / 46.6 | 40.5 / 41.7 |
| **CholecT45** — **MAF-Lite Online (ours, 2-BB)** | Online causal | 95.8 ± 1.5 | 71.9 ± 1.3 | 51.9 ± 4.5 | 46.7 ± 4.6 | 47.5 ± 2.9 | **40.1 ± 2.7** |
| **CholecT45** — **MAF-Offline MS (ours, primary)** | Offline | **96.6 ± 1.1** | **73.3 ± 1.7** | **53.6 ± 4.6** | 47.1 ± 4.8 | 48.6 ± 3.2 | 41.0 ± 2.8 |
| **CholecT45** — **MAF-Lite (ours, 2-BB, 45 FPS)** | Offline | 96.4 ± 1.2 | **73.3 ± 1.3** | 53.3 ± 4.7 | 47.5 ± 5.2 | **49.1 ± 3.0** | **41.7 ± 2.5** |

## Repository Structure

```
src/egomotion/                  # Core library: aperture masking, homography estimation, Simulator v3
scripts/                        # End-to-end training, trajectory recovery, audits, fusion & figure scripts
  rn50_official.py              # Official 5-fold trainer (resnet50, convnext_tiny, swin_t)
  eval_official.py              # Exact video-wise AP (ivtmetrics-compatible, scikit-learn >= 1.6 safe)
  stereomis_chaining.py         # 20-Hz classical homography chaining & velocity-dominance analysis
  stereomis_trajectory.py       # 5-s continuous camera & ego-compensated instrument trajectory recovery
  simtraj_bench.py              # SimTraj-Bench 20-frame continuous trajectory & 6-class motion recognition
  fusion_multibackbone.py       # Hazard-trade-off verification & leak-free multi-backbone score fusion
  action_triplet_eval.py        # 6-metric CholecT50/T45, 10-verb Q1-Q5, complementarity & A100 latency
  train_triplet_relational.py   # Neural sequence/relational heads (Causal GRU, BiGRU, Bi-Trans, RTAD)
  fusion_reviewer_ablation.py   # Equal-budget M=3, operators, 8 filters, MS-TCN, Brier/ECE & sensitivity
  verify_tcsvt_claims.py        # Checks the TCSVT manuscript's numbers and table cells against results/, citations, references, page count
  verify_manuscript_claims.py   # The same kind of check for the earlier manuscript in paper/main.tex
  make_fig_*.py                 # Publication-grade vector PDF figure generators (Figs. 1-15)
results/                        # Released JSON result summaries reproducing every table & figure
paper/tcsvt/                    # LaTeX sources of the current manuscript and its supplement (figures in paper/figs/)
paper/                          # Earlier manuscript (paper/new/*.tex, main.tex, refs.bib, main.pdf)
```

## Quick Verification & Figure Reproduction

```bash
pip install -r requirements.txt

# 1. Verify the manuscript numbers, table cells, citations, and compiled PDFs
python -I scripts/verify_tcsvt_claims.py
python -I scripts/verify_manuscript_claims.py   # earlier manuscript (paper/main.tex)
python -I scripts/audit_all_metrics.py

# 2. Regenerate core figures
python -I scripts/make_fig_simulator_showcase.py
python -I scripts/make_fig_framework.py
python -I scripts/make_fig_architecture.py
python -I scripts/make_fig_trajectory.py
python -I scripts/make_fig_action_recognition.py
python -I scripts/make_fig_action_gallery.py
python -I scripts/make_fig_qualitative.py
python -I scripts/make_fig_ablation.py
python -I scripts/make_fig_sota.py
```

## Datasets & Licenses

- **CholecT50 & CholecT45**: Publicly available from CAMMA (University of Strasbourg) under CC BY-NC-SA 4.0.
- **StereoMIS**: Publicly available da Vinci Xi stereo dataset under CC BY-NC-SA 4.0.
- **Simulator v3 & SimTraj-Bench**: 2.5-D generator and continuous 6-action trajectory benchmark in `src/egomotion/` and `scripts/simtraj_bench.py`. Backgrounds are StereoMIS tissue crops (train: P2; test: P1, P3) built by `scripts/build_sim_textures.py`; camera steps are calibrated on CholecT50. `results/simtraj/summary.json` holds the reported run, `summary_procedural.json` the low-texture control, and `summary_v1_synthetic.json` the superseded first release (synthetic backgrounds, 240-frame test sets). The still mask is exact in frame coordinates since release 3.1.
