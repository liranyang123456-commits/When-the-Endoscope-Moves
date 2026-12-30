# Reproducing the additional experiments

This file lists the commands behind the clinical video-rate tests, the camera-only hazard
analysis, the StereoMIS extensions, and the Base seed-1 replicate. Each step writes JSON under
`results/`.

`results/` is not in the repository (`.gitignore`). Run the steps below to recreate it.

## Data and environment

- **CholecT50 / CholecT45** (CAMMA, CC BY-NC-SA 4.0), official cross-validation folds.
- **Cholec80 25-fps source videos** (CAMMA, CC BY-NC-SA 4.0) for the clinical video-rate tests.
  CholecT50 frame `k` (1 fps, 1-based) is Cholec80 frame `25(k-1)` of the same video.
- **StereoMIS** (CC BY-NC-SA 4.0) for the trajectory benchmark.
- RAFT steps need a CUDA build of PyTorch with torchvision (`raft_large`, default weights).
  Base-encoder training was run on one A100 in BF16; recognition evaluation and the statistics
  run on CPU.

In the commands below, `<n_labels>` is the number of labelled CholecT50 frames of that video, and
`<mirror_dir>` is the CholecT50 frame mirror that `rn50_official.py` reads.

## 1. Base encoders, seed 1

Training uses the same recipe as seed 0. Only `SEED` and `TAG` differ. Run it once per encoder:

```bash
SEED=1 TAG=s1 BACKBONE=timm:convnext_base \
WEIGHTS=<pretrained>/convnext_base.fb_in22k_ft_in1k.safetensors \
BS=32 LR=1e-4 SCHED=cos WARMUP=1 AUG=strong EMA=0.9995 WD=0.05 CLIP_GRAD=1 DROP_PATH=0.3 VAL_KEY=mean \
python scripts/official_v6.py run <cholect50_root> <mirror_dir> <out_dir>/cnxb 1,2,3,4,5 8

# Swin-B: same line with
#   BACKBONE=timm:swin_base_patch4_window7_224
#   WEIGHTS=<pretrained>/swin_base_patch4_window7_224.ms_in22k_ft_in1k.safetensors
```

Copy the ten `logits_s1_*_fold{k}_seed1.npz` files to `results/s5_seed1_logits/`. The seed-0
logits stay in `results/s4_logits/`. Then evaluate and summarize:

```bash
for k in 1 2 3 4 5; do
  S4_BASE_SEED=1 S4_FOLDS=$k python -I scripts/s4_eval.py results/s5_seed1_eval/eval_seed1_f$k.json
done
python -I scripts/s5_seed1_report.py   # -> results/s5_seed1_eval/seed1_report.json
```

`S4_BASE_SEED` can be `0` (default; reproduces `results/s4/s4_eval.json` exactly), `1`, or `avg`
(the mean of both seeds). Seed 0 is the primary run, and seed 1 is a replicate.

## 2. Q5 instrument AP of the Base rows

```bash
python -I scripts/s4_q5.py results/s4/s4_q5.json
```

## 3. Clinical 25-fps tests on Cholec80

Per video, then one summary per directory:

```bash
# 1-s direct fit vs. 25-Hz chained steps
python -I scripts/cholec80_rate.py  <video.mp4> <n_labels> results/cholec80_rate/VIDxx.npz
python -I scripts/cholec80_summary.py results/cholec80_rate results/cholec80_rate/summary.json

# photometric registration of 1-s windows at five step rates (sparse LK)
python -I scripts/cholec80_align.py <video.mp4> <n_labels> results/cholec80_align/VIDxx.npz
python -I scripts/cholec80_align_summary.py results/cholec80_align results/cholec80_align/summary.json

# the same windows with a dense RAFT fit per step (GPU)
python -I scripts/cholec80_align_raft.py <video_dir> results/cholec80_align results/cholec80_align_raft
python -I scripts/cholec80_align_summary.py results/cholec80_align_raft results/cholec80_align_raft/summary.json

# recognition probe with 25-Hz camera compensation, and its video-bootstrap CIs
python -I scripts/cholec80_probe.py results/cholec80_rate <cholect50_root> <logits_dir> results/cholec80_rate/probe_5fold.json
python -I scripts/cholec80_probe_ci.py results/cholec80_rate/probe_5fold.json results/cholec80_rate/probe_5fold_ci.json
```

`cholec80_align_raft.py` asserts that its windows match the LK run, so run the LK alignment first.

## 4. Hazard-noise gain by camera-only motion

```bash
python -I scripts/hazard_camera_strata.py <cholect50_root> <mirror_dir> <stageA_raft_dir> \
    <logits_dir> results/cholec80_rate results/hazard_camera_strata/hazard_camera_strata.json
```

## 5. StereoMIS trajectory benchmark

```bash
# chained RAFT homographies (export and fit on CPU, flow on GPU),
# then the 5-s trajectory benchmark on them
python scripts/stereomis_raft_flow.py export <frames_dir>
python scripts/stereomis_raft_flow.py flow <frames_dir> <flow_dir>
python scripts/stereomis_raft_flow.py fit <frames_dir> <flow_dir> <H_dir>
python scripts/stereomis_trajectory.py results/stereomis/trajectory_raft --raft <H_dir>
python scripts/stereomis_raft_compare.py results/stereomis/trajectory_raft

# MAF-Track with the rest rule (tau chosen on P1 only)
python -I scripts/stereomis_deadband.py results/stereomis/rest_rule_ext
```

## 6. MAF-Track CPU timing (single thread)

```bash
python -I scripts/maftrack_cpu_timing.py <video.mp4> <start_frame> <n_steps> results/maftrack_timing/cpu_videoXX.json
```

## Helper scripts

- `scripts/zip_range.py` downloads single members of a remote ZIP with HTTP range requests, so
  one video at a time can be taken from a large archive.
- `scripts/s3_temporal.py` and `scripts/s3b_oof.py` are the learned temporal heads from the
  comparison study (in-fold features and out-of-fold stacking). Neither beat the causal EMA.
