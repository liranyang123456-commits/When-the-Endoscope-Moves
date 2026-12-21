# Cover Letter — IEEE Transactions on Circuits and Systems for Video Technology

Dear Editor-in-Chief,

We are pleased to submit our original research manuscript entitled **"When the Endoscope Moves: Dual-Regime Motion-Aware Fusion for Surgical Instrument and Action Recognition"** by Ranyang Li, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan for consideration as a regular paper in the *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*.

**Core Problem & Scientific Thesis.** Reliable analysis of surgical video must recognize instruments, fine-grained actions, and physical tool trajectories while the endoscopic camera moves continuously. Prevailing laparoscopic video pipelines rest on two widely adopted yet untested assumptions: (1) fitting a 1-fps background homography decouples camera ego-motion, and (2) down-weighting fast-moving frames during temporal smoothing lowers recognition error. Our central thesis is that endoscopic motion handling obeys a strict sampling-rate and transition-hazard duality: coherent organ drift (6.3–12.9 px/s) blinds 1-fps camera warps across the lower 75.5% of clinical motion (<50 px), whereas rapid scope repositioning drives a **5.32×** surge in instrument entry/exit hazard, inverting the optimal causal smoothing gain and collapsing motion-discounted filtering by 17.6–20.0 AP on transition frames.

**Core Innovations & Contributions (C1–C4).** Guided by this diagnosis-to-design principle, we formulate **Motion-Aware Fusion (MAF)** with four tightly linked contributions:

- **C1 (Identifiability & Hazard-Aware Fusion Theory):** We derive 3-D SE(3) depth-parallax bounds, finite-sample Gauss–Markov spatial-support limits, a coherent-drift velocity-dominance threshold, 20-Hz chaining error bounds, and a closed-form corruption–transition hazard optimality law that explains why quality discounting fails while cross-family score fusion with zero-phase filtering succeeds.
- **C2 (Video-Rate MAF-Track & Calibrated 2.5-D Benchmark):** For ≥20 Hz streams, GPU-free **MAF-Track** chains gated classical homographies to eliminate 1-s track loss (lifting fast-camera 1-s skill from 0.052 to 0.766), cutting 5-s StereoMIS robotic camera trajectory error (ATE) by **60.1%** and instrument ATE by **31.3%–38.5%**, and raising 6-class simulated action accuracy on our calibrated **SimTraj-Bench** from 50.0%–58.9% to **83.3%–94.4%**.
- **C3 (Cross-Architecture Degradation Attribution & 1-fps Falsification):** Across 25 official 5-fold runs (ResNet-50, ConvNeXt-T, Swin-T) on CholecT50 (100,801 pairs), we isolate an 8.5–10.0-point instrument AP drop and 6.5–7.2-point verb AP drop under fast camera motion, show causally that exposure blur accounts for only **7%** (3-D framing dominates), and audit six canonical 1-fps motion-fusion routes exhibiting null or negative transfer.
- **C4 (Real-Time Heterogeneous Score Fusion):** For 1-fps recognition, flow-free, leak-free **MAF** variants run at 21.9–45.0 FPS on one A100, beat equal-budget homogeneous ensembles across 5/5 folds, outperform five trained neural sequence/graph decoders on identical 3-backbone streams by **+3.2–5.4 AP_IVT**, and cut Q5 verb calibration error (ECE) from 0.0312 to 0.0051. In strictly causal online mode, MAF leads all six metrics on CholecT50 and CholecT45; representative online MAF-Full+RTAD reaches **95.4% AP_I / 71.3% AP_V / 38.9% AP_IVT** on CholecT50. We additionally report, candidly, the five offline metrics on which our Tiny-backbone fusion still trails graph/MoE/distillation specialists, and specify the concrete steps that would close them.

**Scope Fit.** This paper is a direct fit for TCSVT. It centers on video-technology problems—motion decomposition, trajectory stabilization, temporal filtering with provable noise/phase properties, and real-time multi-stream score fusion—evaluated on real surgical video at both video rate (≥20 Hz) and the standard 1-fps benchmark protocol. A narrated video demonstration (Supplementary Video S1) shows result sequences that the PDF cannot convey (scope-motion bursts, trajectory overlays, and online-vs-offline stability), which is central to the contribution and well suited to the journal's video-technology focus.

**Submission Declarations.** This manuscript is original, unpublished, and not under consideration elsewhere. All authors have approved the submission and declare no competing financial or personal interests. The study uses only publicly available, de-identified clinical surgical videos (CholecT50/CholecT45) and public porcine robotic sequences (StereoMIS); no new human-subject or animal experiments were conducted. AI tools were used only for language polishing and grammar checking; all content, experiments, and conclusions were reviewed and are the full responsibility of the authors. Code and benchmarks will be publicly released to support reproducibility.

Thank you for your time and consideration.

Sincerely,

**Ranyang Li** (Corresponding Author)  
School of Artificial Intelligence and Big Data  
Henan University of Technology, Zhengzhou 450001, China  
E-mail: lry@haut.edu.cn
