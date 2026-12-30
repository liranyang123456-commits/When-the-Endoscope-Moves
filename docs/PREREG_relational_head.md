# Pre-specified adoption rule: relational triplet head (S7)

Written 2026-12-29, before any S7 run started and before any S7 result exists.

## What is tested
`HEAD=rel` in `scripts/official_v6.py`: a 2-layer transformer decoder with 131 structured
queries (6 I, 10 V, 15 T, 100 IVT; each IVT query = sum of its I, V, T embeddings plus a free
residual) that cross-attends to the encoder's spatial tokens. Its zero-initialised read-out is
added to the linear-head logits, so training starts exactly at the linear-head model.

Everything else is identical to the Base runs (ConvNeXt-B and Swin-B, seed 0, official
CholecT50 folds, 8 epochs, same recipe, checkpoint = best mean validation AP over I, V, T, IVT).

## Adoption rule (decided now, validation videos only)
Run the unchanged MAF-B pipeline (`scripts/s4_eval.py`; fusion, filter and hCal retuned on the
5 validation videos of each fold) on the S7 logits. Adopt the relational head as the headline
encoder head only if BOTH hold:

1. the 5-fold mean VALIDATION triplet AP (IVT) of MAF-B offline is higher with `HEAD=rel` than
   with the linear head, and
2. the 5-fold mean VALIDATION instrument AP of MAF-B offline is not lower by more than 0.2 pp.

Test results are computed for both heads and reported either way, whether or not the rule
adopts the head. If it is not adopted, it is reported as a negative result (as with the
other learned decoders in E9) and the headline stays MAF-B with linear heads.

## If adopted
The CholecT45 comparison then also needs `HEAD=rel` Base encoders retrained on the official
CholecT45 folds (`SPLIT=t45`), so that the headline model on CholecT45 never trains on the five
CholecT50-only videos.
