# SurgSim-Decouple: Synthetic Benchmark for Ego-Motion Decoupling in Surgical Scenes

Design owner note: core insight from the user (2026-12-13) — decoupling is an
identifiability problem: ego-motion is only estimable from a static reference
pixel set R; |R|, R's layout, and scene-motion statistics control difficulty.
Human annotation cannot label R reliably → simulation with exact R is the only
path to supervise "absolute stillness".

## Problem formalization

observed flow F(x) = W(H)[x] (camera warp) ⊕ S(x) (scene motion) ⊕ noise.
Identifiable ⟺ ∃ R = {x : S(x)≡0}, |R| large & well-distributed.

## Factor axes (full factorial, stratified sampling)

| axis | values |
|---|---|
| A1 camera | static; L0–L4 (translation/rotation/zoom; smooth drift + jerky reframing) — trajectories CALIBRATED to Stage-A measured stats (median 12.1px, p90 31.3px @854×480, 1fps) |
| A2 instruments | static; pattern bank {sweep, grasp-cycle, sustained-pull, dissect-oscillation, insert/withdraw, jaw open/close} × intensity; each pattern bound to a verb label |
| A3 static ratio α | 100/90/80/70/50/30/10/0% of background pixels truly rigid |
| A4 tissue deformation | none / breathing-like (global low-freq) / pulsation (local periodic) / manipulation bulge (near instrument) / combos × magnitude |
| A5 static-region layout | central block / annular periphery / scattered patches / horizontal band |
| A6 camera policy | independent / follows-action (p=0.3,0.6) / anti-correlated — the shortcut-learning dial |
| A7 photometric | blur ∝ ego speed, smoke puffs, speculars, noise, exposure drift |

Per-pixel GT (impossible to annotate by hand): static mask R(x), ego warp W,
scene motion S, semantic masks (instrument/tissue), depth layer id; per-frame
verb labels.

## Renderer tiers

- S1 (main): 2.5D layered renderer. Static layers = REAL CholecT50 frames as
  textures (single frame = clean texture, no baked motion). Deforming layers =
  real textures + procedural deformation fields (exact GT). Instruments =
  procedural articulated 2D model (shaft+wrist+jaws). Camera = depth-aware
  per-layer warp (parallax), in-plane motion homography-exact. ON-THE-FLY
  procedural generation: store (seed, config) only; deterministic; infinite
  data; fixed eval suite of ~20K configs.
- S2 (validation): AMBF physics sim — scripted ECM trajectories + PSM actions +
  FEM soft tissue; full 3D GT; validates S1's 2.5D approximation and covers
  contact-rich scenes.
- S3 (optional): 4D Gaussian re-rendering of real scenes for photoreal
  counterfactual camera trajectories (qualitative figures).

## Decoupling model

shared encoder → heads: staticness R(x) (supervised exactly in sim),
ego-motion H (loss weighted by predicted R), residual scene motion,
action head over 4 fused streams [appearance, compensated instrument motion,
tissue deformation, explicit ego embedding].
Losses: L_static + L_ego + L_flow + L_action + equivariance (same scene,
different injected H → invariant action logits, ego head predicts delta)
+ curriculum annealing α 100%→0% + ego-uncertainty output.

## Sim2Real credibility

1. ego-trajectory statistics fit to Stage-A measurements; deformation stats
   matched to real tissue.
2. flow-magnitude/direction histogram alignment test (sim vs real, one figure).
3. anchor to real GT when approved: SCARED (kinematic poses) for ego head;
   AutoLaparo motion-mode labels for staticness head.
4. transfer protocol: synth pretrain → CholecT50 finetune → re-run Stage-B/B2
   binning curves → MultiBypass-4C cross-center.

## Paper mapping (Information Fusion)

C1 diagnostics (Stage A/B/B2 real-data evidence); C2 resource = this synthetic
benchmark with absolute-stillness GT (complementary to SurgTAP-3D pseudo-GT);
C3 method = staticness-guided decoupling, consistent gains across backbones,
cross-center robustness.

## Roadmap

P0 S1 renderer v0 + identifiability curve (ego error vs α) — this week.
P1 +A6/A7 + verb bank; train staticness+ego heads. P2 action head + equivariance
+ controlled shortcut experiments. P3 transfer to CholecT50, re-run B curves.
P4 AMBF validation track + MultiBypass-4C cross-center.
