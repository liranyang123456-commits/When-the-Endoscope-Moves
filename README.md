# When the Endoscope Moves: Camera Ego-Motion, Its Identifiability, and Surgical Instrument Recognition

Official code, calibrated 2.5-D surgical motion simulator, statistical audit pipeline, and reproducible JSON result summaries for the manuscript submitted to *Information Fusion* (Elsevier).

## Overview

Laparoscopic endoscopes move continuously during surgery, blending camera ego-motion with instrument articulation and soft-tissue deformation. While existing surgical video pipelines commonly prescribe geometric ego-motion decoupling or motion-discounted temporal filtering, this repository systematically tests **when endoscopic camera motion is geometrically identifiable across 1-fps benchmarks** and **what fusion strategy genuinely recovers high-motion surgical instrument recognition**.

### Core Findings

1. **Cross-Architecture High-Motion Failure (CholecT50, 100,801 pairs):** Single-frame instrument AP drops by **8.5–10.0 points** from the calmest (Q1) to the fastest (Q5) camera-motion quintile across ResNet-50, ConvNeXt-T, and Swin-T, surviving controls for class prevalence, video identity, image sharpness, and label transitions. Exposure blur accounts for only **7%** of the drop.
2. **Identifiability Bounds & 20-Hz Homography Chaining (StereoMIS & Simulator v3):** Against da Vinci Xi forward kinematics, living tissue drifts coherently at **6.3–12.9 px/s** while the camera is still. Direct 1-s estimation recovers the camera only above **50 px**; chaining classical 20-Hz sparse homographies lifts fast-camera ($\ge 30$ px) skill from **0.05 to 0.77** without deep flow, yet cannot overcome low-speed tissue drift.
3. **Controlled Six-Route Audit (1 fps):** None of six canonical 1-fps camera-motion fusion routes (flow compensation, simulator feature fusion, simulator initialization, warp-compensated TCN/FiLM, fixed-aperture ego pretraining, camera-motion augmentation) beats its matched control; strong ego pretraining induces monotonic negative transfer (**-11.8 AP**).
4. **Corruption–Transition Hazard Trade-Off (Proposition 3):** Instrument entry/exit hazard jumps **5.32x** from Q1 (2.64%) to Q5 (14.07%) while single-frame MSE grows by only **1.48x–1.62x**, causing the optimal causal gain $a_t^*(m)$ to *increase* with motion and making motion-discounted EMA collapse by 18–20 AP on Q5 transitions.
5. **State-of-the-Art Leak-Free Multi-Backbone Temporal Score Fusion:** Validation-tuned cross-architecture temporal score fusion recovers high-motion accuracy cleanly without any camera model, reaching **94.9%+** online causal and **95.5%+** offline zero-phase instrument AP on the official 5-fold CholecT50 split.

## Official 5-Fold CholecT50 Results (Video-Wise AP, %)

| Method | Temporal Mode | Instr. AP | Verb AP | Target AP | Triplet AP | Q5 Instr. AP |
|---|---|---:|---:|---:|---:|---:|
| Tripnet (official CV) | Online (1-f) | 89.1 ± 1.7 | 58.8 ± 3.1 | 38.4 ± 1.3 | 25.3 ± 2.4 | -- |
| Rendezvous (official CV) | Online (1-f) | 89.4 ± 2.0 | 60.4 ± 2.8 | 40.3 ± 2.2 | 29.4 ± 2.5 | -- |
| DiffTriplet (RDV) | Offline (diff.) | 92.6 ± 1.7 | 66.2 ± 2.1 | 45.0 ± 2.1 | 35.1 ± 2.7 | -- |
| DiffTriplet (SDSwin) | Offline (diff.) | 95.3 ± 1.4 | 70.9 ± 0.8 | **53.1 ± 2.6** | **40.3 ± 2.5** | -- |
| **Ours: ResNet-50 + causal EMA** | Online causal | 92.5 ± 1.7 | 64.3 ± 1.3 | 44.2 ± 2.6 | 28.1 ± 1.7 | 86.2 |
| **Ours: ConvNeXt-T + causal EMA** | Online causal | 94.7 ± 1.5 | 69.2 ± 1.4 | 49.9 ± 4.4 | 34.0 ± 4.0 | 89.6 |
| **Ours: Multi-Backbone + causal EMA** | Online causal | **94.9 ± 1.4** | **69.8 ± 1.8** | **51.0 ± 4.4** | 35.9 ± 2.4 | **90.1** |
| **Ours: ConvNeXt-T + bi-EMA** | Offline bi-EMA | 95.4 ± 1.6 | **71.2 ± 1.2** | 51.8 ± 4.9 | 35.3 ± 4.2 | 91.3 |
| **Ours: Multi-Backbone + bi-EMA** | Offline bi-EMA | **95.5 ± 1.6** | 70.9 ± 2.1 | 52.5 ± 4.5 | 36.8 ± 2.8 | **91.4** |

*(Table will be updated with final 3-backbone ResNet-50 + ConvNeXt-T + Swin-T metrics upon completion of Swin-T 5-fold validation.)*

## Repository Structure

```
src/egomotion/           # Core library: aperture masking, homography estimation, simulator v3
scripts/                 # End-to-end training, StereoMIS chaining, 6-route audit, fusion & plotting
  rn50_official.py       # Official 5-fold trainer supporting resnet50, convnext_tiny, swin_t
  eval_official.py       # Exact video-wise AP (scikit-learn >= 1.6 safe)
  stereomis_chaining.py  # 20-Hz classical homography chaining & velocity-matched analysis
  fusion_multibackbone.py# Proposition 3 verification & leak-free multi-backbone fusion
  audit_all_metrics.py   # Automated 1:1 verification of manuscript numbers vs. JSON artifacts
  make_fig_*.py          # Publication-grade figure generation scripts
results/                 # Compact JSON result summaries reproducing every table & figure
paper/                   # LaTeX sources (paper/new/*.tex, main.tex, refs.bib) & vector PDF figures
docs/                    # Cover letter & experimental design documentation
```

## Quick Reproduction (CPU, from released JSON summaries)

```bash
pip install -r requirements.txt

# 1. Verify all manuscript numbers against saved JSON summaries
python -I scripts/audit_all_metrics.py

# 2. Regenerate main figures
python -I scripts/make_fig_sota.py results/fusion_and_hazard/multibackbone_summary.json results/official_convnext/bins_raft.json paper/figs/fig_sota.pdf
python -I scripts/make_fig_identifiability_v3.py results/p1v3 results/cholect50_stageA_raft/stageA_v2.json paper/figs/fig_identifiability.pdf
python -I scripts/make_fig_policy_v3.py results/p2v3_raft/p2v2_results.json paper/figs/fig_policy.pdf
python -I scripts/make_fig_motion_instrument.py results/official_rn50/m1_confound_raft_15runs.json results/motion_smoothing/motion_smoothing_15runs.json paper/figs/fig_motion_instrument.pdf
python -I scripts/make_fig_sim_blur.py results/sim_blur/sim_blur.json paper/figs/fig_sim_blur.pdf results/sim_blur/sim_blur_ref.json
```

## Datasets & Licenses

- **CholecT50**: Publicly available from CAMMA under CC BY-NC-SA 4.0 (see `DATASETS.md`).
- **StereoMIS**: Publicly available under CC BY-NC-SA 4.0.
- **Simulator v3**: Procedural 2.5-D generator included in `src/egomotion/`.
