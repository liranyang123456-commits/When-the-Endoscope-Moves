#!/bin/bash
# Simulator v3.1 on instrument-free backgrounds (2026-12-23): full run of the identifiability study (P1) and the
# camera-policy study (P2) with StereoMIS tissue backgrounds (train P2, eval P1+P3). Same seeds, specs and calibration as
# p1v3/p2v3. Backgrounds: python scripts/build_sim_textures.py data/sim_textures/toolfree_e3 48 96
#   PY=<python with CUDA torch> RAFT_WEIGHTS=<raft_large_C_T_SKHT_V2> bash scripts/run_sim_v5.sh
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}; C=scripts; R=data/sim_textures/toolfree_e3; O=results/p1v5; O2=results/p2v5_raft
CAL=$O/calib_sim_v3.json
export P1_WORKERS=${P1_WORKERS:-14} P1_MICRO=${P1_MICRO:-2} PYTHONUNBUFFERED=1 STILLMAP_DEV=cuda
mkdir -p $O/ckpt $O2
say() { echo "[$(date +%H:%M:%S)] $*" >> $O/chain.log; }
say start
for J in "0 " "1 _j1" "2 _j2"; do
  set -- $J
  [ -f $O/grid${2:-}.npz ] || "$PY" $C/p1v2.py grid $R $O $CAL $1 "${2:-}" > $O/grid${2:-}.log 2>&1
done
for P in "0.5 _p05" "2.0 _p20"; do
  set -- $P
  [ -f $O/grid$2.npz ] || P1_PARALLAX=$1 "$PY" $C/p1v2.py grid $R $O $CAL 0 $2 > $O/grid$2.log 2>&1
done
say grids
for spec in "full 0" "full 1" "full 2" "guided 0" "ego 0" "ego 1" "still 0"; do
  set -- $spec
  [ -f $O/ckpt/$1_s$2.pt ] || "$PY" $C/p1v2.py train $R $O $CAL $1 $2 3000 >> $O/train.log 2>&1
  say "trained $1 $2 (exit $?)"
done
for T in "" _j1 _j2 _p05 _p20; do
  "$PY" $C/p1v2.py eval $R $O $CAL full,guided,ego,still 0,1,2 "$T" > $O/eval$T.log 2>&1
  "$PY" $C/analysis/p1_v2_analysis.py $O/p1v2_eval$T.npz $T > $O/analysis$T.log 2>&1
  say "eval+analysis '$T' (exit $?)"
done
for T in "" _j1 _j2; do
  STILLMAP_FLOW=raft "$PY" $C/p1v2_stillmap.py $O $T > $O/stillmap${T}_raft.log 2>&1
  say "stillmap '$T' (exit $?)"
done
"$PY" $C/analysis/p1_split_by_subject.py $O/p1v2_eval.npz $R > $O/by_subject.log 2>&1
say "by subject (exit $?)"
P2_FLOW=raft "$PY" $C/p2v2.py $R $CAL $O/ckpt/full_s0.pt $O2 0,1,2 > $O2/p2v5_raft.log 2>&1
say "P2 (exit $?)"
say done
