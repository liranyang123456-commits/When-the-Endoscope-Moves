# SurgTAP-3D data request email

**To:** corresponding author of SurgTAP-3D (Guo Jiaxin / Qi Dou / Yun-Hui Liu group, CUHK-SZ)
**Subject:** Request for early access to the SurgTAP-3D dataset (surgical action recognition research)

Dear authors,

I am a researcher working on surgical action recognition in minimally invasive
surgery. I read your T-RO paper "SurgTAP-3D: A Large-Scale Cross-Surgery Video
Dataset with Contact-Aware 3D Motion Tracking" with great interest — in
particular the camera/instrument trajectories provided in both camera and
global coordinates, and your observation that decoupling camera ego-motion
from scene motion is critical for action understanding.

Our current work quantifies exactly this: we measure how camera ego-motion
affects surgical action triplet recognition (verb AP in particular), both as
domain noise and as a spurious cross-center shortcut, and develop an
ego-motion decoupled recognition framework. Your dataset — with per-clip
camera poses, 3D trajectories, and the unified action categories across 8
source datasets — would be the ideal evaluation substrate for the decoupled
instrument-motion representation, since no public benchmark currently pairs
action labels with camera pose.

Could you let me know:

1. the expected timeline for the public release;
2. whether early academic access is possible under a research-only agreement
   (we will cite the T-RO paper and abide by the license of the source
   datasets, e.g. CC BY-NC-SA subsets);
3. which subset you would recommend for a first round of experiments.

Thank you very much for your time, and congratulations on the dataset.

Best regards,
<your name>, <affiliation>

---

# SCARED access email (alternative to grand-challenge join)

**To:** max.allan@intusurg.com
**Subject:** Request for access to the SCARED dataset (academic research)

Dear Dr. Allan,

I am a researcher at <affiliation> working on camera ego-motion estimation
and surgical video understanding. I would like to request access to the SCARED
dataset (Stereo Correspondence and Reconstruction of Endoscopic Data) for
non-commercial academic research. We will use it to validate monocular
ego-motion estimation on endoscopic video, with the keyframe poses obtained
from da Vinci kinematics serving as reference.

I have read and agree to the dataset terms of use; the data will not be
redistributed and results will cite the dataset paper (Allan et al., ICRA 2019).

Best regards,
<your name>, <affiliation>, <institutional email>
