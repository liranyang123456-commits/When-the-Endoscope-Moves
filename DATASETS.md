# Datasets and Reproducibility Guide

This document specifies the four datasets and synthetic benchmarks evaluated in **"When the Endoscope Moves: Motion-Aware Fusion for Surgical Instrument and Action Recognition"**, along with official split verification and step-by-step reproduction commands.

## 1. Benchmark Summary

| Dataset / Benchmark | Domain & Modality | Scale & Resolution | Annotations & Ground Truth | Evaluation Protocol | License |
|---|---|---|---|---|---|
| **CholecT50** | Clinical laparoscopic cholecystectomy (1 fps) | 50 videos, 100,863 frames (100,801 valid consecutive pairs), $854\times 480$ / $1920\times 1080$ | 6 instruments ($I$), 10 surgical action verbs ($V$), 15 anatomical targets ($T$), 100 composite triplets ($IVT$) | Official 5-fold cross-validation (35 train / 5 val / 10 test videos per fold; strictly leak-free) | CC BY-NC-SA 4.0 |
| **CholecT45** | Clinical laparoscopic cholecystectomy (1 fps) | 45-video official subset of CholecT50, 90,489 frames | Same $I / V / T / IV / IT / IVT$ label space | Official 5-fold cross-validation (9 test videos per fold; excludes `VID92`, `VID96`, `VID103`, `VID110`, `VID111`) | CC BY-NC-SA 4.0 |
| **StereoMIS** | *In vivo* porcine robotic surgery on da Vinci Xi | 10 timestamp-aligned stereo sequences (60 Hz native; 20 Hz / 6 Hz / 2 Hz / 1 Hz strided), $1280\times 1024$; 3,156 pairs, 789 1-s chains, 180 5-s windows (68 tool windows) | Synchronized 6-DoF endoscope forward kinematics ($\mathbf{T}_t \in \mathrm{SE}(3)$), stereo baseline ($b = 5.45\text{ mm}$), SAM-initialized tracking masks | Sequence-stratified evaluation + 2,000-draw sequence-cluster bootstrap 95% CIs | CC BY-NC-SA 4.0 |
| **Simulator v3 & SimTraj-Bench** | Procedural 2.5-D surgical motion & trajectory simulator | **Simulator v3**: $3{,}072$ factorial grid $\times 3$ jitter levels ($9{,}216$ runs); **SimTraj-Bench**: 180 diagnostic + 540 train / 270 held-out 20-frame clips ($320\times 240$) | Exact analytical homography $\mathbf{H}_{\text{cam}}(t)$, non-rigid organ deformation field, pixel-exact tool masks/centroids, 6 surgical motion classes | Deterministic seeded generation (`seed=42`); held-out evaluation across deformation levels L1--L3 | MIT (included in `src/egomotion/`) |

---

## 2. Official Access and Directory Layout

Clinical datasets are distributed by their respective custodians under CC BY-NC-SA 4.0 and cannot be redistributed directly in this repository:

1. **CholecT50 & CholecT45** (CAMMA, University of Strasbourg):
   - Official page & request form: https://camma.unistra.fr/datasets/ (Nwoye et al., *Medical Image Analysis*, 2022; Nwoye and Padoy, *arXiv:2204.05235*, 2022).
2. **StereoMIS** (Hamlyn Centre / Intuitive Surgical):
   - Official repository & release: Hayoz et al., *Int. J. Comput. Assist. Radiol. Surg.*, 2023 (Zenodo / institutional release under CC BY-NC-SA 4.0).
3. **Simulator v3 & SimTraj-Bench**:
   - Self-contained in `src/egomotion/surg_sim.py` and `scripts/simtraj_bench.py` (no external download required).

Place downloaded clinical datasets under `data/raw/`:

```text
data/raw/
  cholect50/
    videos/VID01/*.png          # 1-fps RGB frames
    labels/VID01.json           # Official CholecT50 JSON annotations
  stereomis/
    P1/ ... P3/                 # Synchronized stereo video + kinematics (.avi / .hdf5 / .txt)
```

Verify CholecT50 frame counts and label alignment before running training scripts:

```bash
python -I scripts/verify_cholect.py --root data/raw/cholect50
```

---

## 3. Official Five-Fold Split Specification (Zero Leakage)

All recognition and multi-backbone fusion experiments strictly follow the official CholecT50 / CholecT45 five-fold cross-validation split (`CROSSVAL` in `scripts/rn50_official.py` and `scripts/action_triplet_eval.py`):

- **Fold 1 Test (10 videos)**: `VID79, VID02, VID51, VID06, VID25, VID14, VID66, VID23, VID50, [VID111]`
- **Fold 2 Test (10 videos)**: `VID80, VID32, VID05, VID15, VID40, VID47, VID26, VID48, VID70, [VID96]`
- **Fold 3 Test (10 videos)**: `VID31, VID57, VID36, VID18, VID52, VID68, VID10, VID08, VID73, [VID103]`
- **Fold 4 Test (10 videos)**: `VID42, VID29, VID60, VID27, VID65, VID75, VID22, VID49, VID12, [VID110]`
- **Fold 5 Test (10 videos)**: `VID78, VID43, VID62, VID35, VID74, VID01, VID56, VID04, VID13, [VID92]`

*(Bracketed videos are excluded when evaluating on the 45-video CholecT45 benchmark.)* Within every fold, 5 non-test videos are held out exclusively for validation (early checkpoint selection, fusion weights, filter coefficients, and hierarchical calibration temperatures), and the remaining 35 videos are used for training. Test videos are never accessed during training or hyperparameter selection.

---

## 4. Reproducibility Commands

### A. Instant Verification from Released Result Summaries (No Raw Video Required)

All per-fold metrics, statistical tests, and figure/table summaries are archived under `results/`:

```bash
# 1. Verify all 50 manuscript claims, BibTeX entries, and compiled PDF checks
python -I scripts/verify_manuscript_claims.py

# 2. Print complete quantitative audit across experimental blocks E1-E9
python -I scripts/audit_all_metrics.py

# 3. Regenerate publication-grade vector figures (paper/figs/*.pdf)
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

### B. Full Retraining & Evaluation Pipeline (With Datasets & GPU)

```bash
# 1. Calibrated 2.5-D Simulator v3 & SimTraj-Bench (runs standalone on CPU/GPU)
python -I scripts/simtraj_bench.py

# 2. StereoMIS 20-Hz homography chaining & 5-s continuous trajectory recovery
python -I scripts/stereomis_chaining.py --root data/raw/stereomis
python -I scripts/stereomis_trajectory.py --root data/raw/stereomis

# 3. Official 5-fold single-frame backbones (ResNet-50, ConvNeXt-T, Swin-T)
python -I scripts/rn50_official.py --arch resnet50 --fold 1 --seed 0 --data data/raw/cholect50
python -I scripts/rn50_official.py --arch convnext_tiny --fold 1 --seed 0 --data data/raw/cholect50
python -I scripts/rn50_official.py --arch swin_t --fold 1 --seed 0 --data data/raw/cholect50

# 4. Hazard-aware multi-backbone fusion, neural sequence heads & reviewer ablations
python -I scripts/fusion_multibackbone.py
python -I scripts/train_triplet_relational.py
python -I scripts/action_triplet_eval.py
python -I scripts/fusion_reviewer_ablation.py
```
