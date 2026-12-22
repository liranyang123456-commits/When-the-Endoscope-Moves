# Submission Presentation & 6-Minute Dynamic Video

Title: **Ego-Motion Decoupling Boundaries and Dual-Regime Temporal Filtering for Surgical Video Action Recognition**

## Deliverables

- `slides.pptx`: 15-slide 16:9 editable PowerPoint deck with **9 embedded playable MP4 dynamic sequence clips**, publication figures, benchmark comparison tables, and speaker notes.
- `video.mp4`: 1920x1080 @ 25 FPS (~6:00) narrated academic video showcasing live surgical optical-flow entanglement, 20-Hz StereoMIS robotic video & trajectory stabilization, organ-drift boundaries, 6-class SimTraj-Bench motion sequences, synthetic motion-blur sweeps, 45-s CholecT50 high-motion probability timelines, 6 high-motion clinical action-triplet sequences, and 5-fold fusion ablations.
- `clips/*.mp4`: Standalone 1800x820 dynamic experimental sequence clips embedded in the presentation.
- `narration.md`: Complete slide-by-slide English narration script with per-slide timings.

## Regenerate End-to-End

```powershell
cd o:\egoMotionBased_Motion_Capture\submission
python synth_narration.py
python gen_clips_part1.py
python gen_clips_part2.py
python make_slides.py
python make_video.py
```
