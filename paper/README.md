# Paper Workspace — *Information Fusion* (Elsevier)

- `main.tex` — full manuscript assembled from modular sources in `paper/new/` (`00_front.tex`, `03_method.tex`, `04_setup.tex`, `05a_results.tex`, `05b_recognition.tex`, `05c_fusion_audit.tex`, `06_discussion_appendix.tex`).
- `refs.bib` — verified BibTeX bibliography.
- `figs/` — publication-grade vector PDF (and PNG preview) figures generated directly from JSON/CSV artifacts.

## Compile (`pdflatex` + `bibtex`)

```powershell
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Result-to-Manuscript Provenance Map

Every empirical number, statistical test, table, and figure in `main.tex` traces directly to versioned result summaries under `results/` and scripts under `scripts/`:

| Manuscript Element | Result Artifact (`results/...`) | Generating / Plotting Script (`scripts/...`) |
|---|---|---|
| Fig. `fig:framework` (3-stage architecture & theory overview) | `cholect50_stageA_raft/stageA_v2.json`, `stereomis/gt1s_aligned/chaining_summary.json`, `fusion_and_hazard/multibackbone_summary.json` | `make_fig_framework.py` |
| Sec. E1 (5.1), Tab. `tab:stageA`, Fig. `fig:real` (CholecT50 RAFT motion & coherence) | `cholect50_stageA_raft/stageA_v2.json`, `calib.json`, `cholect50_stageA_v2/model_check.json` | `stageA_raft.py`, `make_fig_real_raft.py` |
| Sec. E2 (5.2), Fig. `fig:stereomis` (StereoMIS kinematic GT & 20-Hz chaining) | `stereomis/gt1s_aligned/summary_aligned.json`, `chaining_summary.json`, `deltas.json` | `stereomis_gt1s.py`, `stereomis_chaining.py`, `make_fig_stereomis_gt1s.py` |
| Sec. E3 (5.3), Tab. `tab:ident`, Fig. `fig:identifiability`, App. `sec:e3-robust` | `p1v3/p1v2_analysis{,_j1,_j2,_p05,_p20}.json`, `p1v3/p1v2_stillmap{,_j1,_j2}.json` | `p1v2.py`, `make_fig_identifiability_v3.py` |
| Sec. E4 (5.4), Tab. `tab:policy`, Fig. `fig:policy` (Camera-policy shortcut M2) | `p2v3_raft/p2v2_results.json` | `p2v2.py`, `make_fig_policy_v3.py` |
| Sec. E5 (5.5), Tab. `tab:probes`, Fig. `fig:motioninst` (High-motion drop & confound controls) | `official_rn50/m1_confound_raft_15runs.json`, `m1_transitions_raft_15runs.json`, `m1_decompose_raft_15runs.json`, `probes_v3/probes_v2_results.json` | `m1_confound.py`, `make_fig_motion_instrument.py` |
| Sec. E6 (5.6), Fig. `fig:simblur` (Blur dose-response & blur-augmented retraining) | `sim_blur/sim_blur.json`, `sim_blur/blur_budget.json`, `official_rn50_blur/bluraug_compare.json` | `sim_motion_blur.py`, `make_fig_sim_blur.py` |
| Sec. E7 (5.7), Tabs. `tab:temporal`, `tab:pretext`, `tab:audit`, Fig. `fig:robustness` | `temporal_v3_raft_i/v3_analysis.json`, `audit/summary.json`, `probes_v3/probes_v2_results.json` | `temporal_v3.py`, `p3v3_5fold.py`, `make_figs_v3.py` |
| Sec. E8 (5.8), Tab. `tab:prop3`, Fig. `fig:sota`b,c (Proposition 3 empirical verification) | `motion_smoothing/motion_smoothing_15runs.json`, `fusion_and_hazard/multibackbone_summary.json` | `motion_smoothing.py`, `fusion_multibackbone.py`, `make_fig_sota.py` |
| Sec. E9 (5.9), Tabs. `tab:stats`, `tab:sota`, Fig. `fig:sota`a,d (3-backbone fusion & SOTA) | `official_convnext/m1_confound_raft.json`, `official_swin/m1_confound_raft.json`, `fusion_and_hazard/multibackbone_summary.json` | `rn50_official.py`, `fusion_multibackbone.py`, `make_fig_sota.py` |
| App. `app:selection`, `app:per-inst`, `app:oof` (Tab. `tab:per-inst`) | `official_rn50/inst_selection.json`, `official_rn50/m1_per_instrument.json`, `official_convnext/m1_per_instrument.json`, `official_swin/m1_per_instrument.json`, `temporal_v3_oof/v3_analysis.json` | `inst_selection_check.py`, `temporal_v3_oof.py` |
