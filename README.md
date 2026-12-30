# Motion-Aware Fusion (MAF): code and reproduction

Code for camera-motion analysis and recognition in laparoscopic video: aperture-masked
homography estimation, video-rate homography chaining (MAF-Track), a calibrated 2.5-D surgical
motion simulator (Simulator v3) with a trajectory benchmark (SimTraj-Bench), multi-encoder
score fusion with temporal filtering and hierarchical triplet calibration on CholecT50/CholecT45,
and the statistical audit scripts. JSON result summaries under `results/` let every number be
recomputed without retraining.

## Repository structure

```
src/egomotion/                  # Core library: aperture masking, homography estimation, Simulator v3
scripts/                        # Training, trajectory recovery, audits, fusion, statistics, figures
  rn50_official.py              # Official 5-fold trainer (ResNet-50, ConvNeXt-T, Swin-T)
  official_v6.py                # Official 5-fold trainer for the Base encoders (ConvNeXt-B, Swin-B)
  eval_official.py              # Video-wise AP (ivtmetrics-compatible, scikit-learn >= 1.6 safe)
  stereomis_chaining.py         # 20-Hz homography chaining and velocity-dominance analysis
  stereomis_trajectory.py       # 5-s camera and camera-compensated instrument trajectories
  simtraj_bench.py              # SimTraj-Bench trajectories and six-class motion recognition
  fusion_multibackbone.py       # Hazard/noise analysis and leak-free multi-encoder score fusion
  action_triplet_eval.py        # Six AP metrics on CholecT50/T45, motion quintiles, latency
  train_triplet_relational.py   # Neural sequence and relational heads (GRU, BiGRU, Transformer, RTAD)
  fusion_reviewer_ablation.py   # Fusion operators, temporal filters, MS-TCN, calibration, sensitivity
  s4_eval.py, s5_*.py           # Base-encoder evaluation, robustness, and seed replicate
  make_fig_*.py, fig_pareto.py  # Vector figure generators (read results/)
results/                        # JSON result summaries
docs/                           # Reproduction notes, dataset design, preregistration
```

## Setup and quick checks

```bash
pip install -r requirements.txt

# Recompute the metric summaries from results/
python -I scripts/audit_all_metrics.py

# Regenerate figures from results/
python -I scripts/make_fig_simulator_showcase.py
python -I scripts/make_fig_trajectory.py
python -I scripts/make_fig_action_recognition.py
python -I scripts/make_fig_ablation.py
python -I scripts/make_fig_sota.py
```

Commands for the clinical video-rate tests, the camera-only hazard analysis, the StereoMIS
extensions, and the Base seed-1 replicate are in `docs/REPRODUCE_EXPERIMENTS.md`; dataset
preparation is in `DATASETS.md`.

## Datasets and licenses

- **CholecT50 and CholecT45**: available from CAMMA (University of Strasbourg) under CC BY-NC-SA 4.0; official cross-validation folds.
- **Cholec80** 25-fps source videos: CAMMA, CC BY-NC-SA 4.0.
- **StereoMIS**: da Vinci Xi stereo sequences with kinematics, CC BY-NC-SA 4.0.
- **Simulator v3 and SimTraj-Bench**: generator in `src/egomotion/` and `scripts/simtraj_bench.py`. Backgrounds are StereoMIS tissue crops (training: P2; test: P1, P3) built by `scripts/build_sim_textures.py`; camera steps are calibrated on CholecT50. `results/simtraj/summary.json` holds the main run, `summary_procedural.json` the low-texture control, and `summary_v1_synthetic.json` the superseded first release.

No dataset is redistributed here; obtain each from its custodian.
