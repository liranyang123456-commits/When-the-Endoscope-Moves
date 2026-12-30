#!/usr/bin/env bash
# S7: Base encoders (ConvNeXt-B, Swin-B) with the relational triplet head (HEAD=rel) on the
# official CholecT50 folds, seed 0, same recipe as the paper's Base runs. Starts only after the
# S6 CholecT45 retrain has finished (one Base job fits on the GPU at a time). Adoption rule:
# docs/PREREG_relational_head.md (validation only). Resumable: skips folds whose logits exist.
PY=/data/egomotion/venv/bin/python
CODE=/data/egomotion/code_v7/scripts
ROOT=/data/egomotion/data/cholect50
MIR=/data/egomotion/data/raw/cholect50_hf
W=/data/egomotion/data/pretrained/in22k
O=/data/egomotion/results/s7_rel
S6LOG=/data/egomotion/results/s6_t45/launch.log
mkdir -p $O/cnxb $O/swinb
until grep -q S6_T45_DONE $S6LOG 2>/dev/null; do sleep 300; done
echo "S6 finished, S7 starting $(date)"
cd $CODE
common="BS=32 LR=1e-4 SEED=0 HEAD=rel SCHED=cos WARMUP=1 AUG=strong EMA=0.9995 WD=0.05 CLIP_GRAD=1 LOSS=bce DROP_PATH=0.3 VAL_KEY=mean TAG=rel SAVE_FEATS=0 SAVE_CKPT=0"
CNX="BACKBONE=timm:convnext_base WEIGHTS=$W/convnext_base.fb_in22k_ft_in1k.safetensors"
SWB="BACKBONE=timm:swin_base_patch4_window7_224 WEIGHTS=$W/swin_base_patch4_window7_224.ms_in22k_ft_in1k.safetensors"
wait_gpu() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
one() {  # $1 name, $2 backbone env, $3 fold, $4 logits file
  for t in 1 2 3; do
    [ -f $4 ] && return 0
    wait_gpu 25000; echo "$1 fold$3 try$t start $(date)"
    env $common $2 $PY official_v6.py run $ROOT $MIR $O/$1 $3 8 >> $O/$1_fold$3.log 2>&1
    echo "$1 fold$3 try$t exit $? $(date)"; df -h /data | tail -1
  done
}
for k in 1 2 3 4 5; do
  one cnxb "$CNX" $k $O/cnxb/logits_rel_timm-convnext_base_fold${k}_seed0.npz
  one swinb "$SWB" $k $O/swinb/logits_rel_timm-swin_base_patch4_window7_224_fold${k}_seed0.npz
done
echo S7_REL_DONE $(date)
