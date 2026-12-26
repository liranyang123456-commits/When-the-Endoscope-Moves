# 中文译本术语表与翻译规则

## 规则
1. 只翻译正文、小节标题、图表标题（caption）、表头中的英文词语、段首 `\emph{...}` 小标题。
2. 原样保留：所有 LaTeX 命令与环境、数学公式（`$...$`、equation 等）、`\label`、`\ref`、`\eqref`、`\cite`、
   `\url`、表格中的数字单元格、`\sd{...}`、`\texttt{...}` 里的代号（`M2`、`M2B`、`M5+R`、`hCal` 等）。
3. 所有数字、百分比、p 值、区间必须与英文原文一字不差。不增删内容，不改结论的强弱。
4. 方法名、数据集名、模型名保持英文：MAF、MAF-Track、MAF-Lite、MAF-B、MAF-XL、MAF-Full、RTAD、hCal、
   CholecT50、CholecT45、StereoMIS、Simulator~v3、SimTraj-Bench、ResNet-50、ConvNeXt-T/B、Swin-T/B、RAFT、
   DiffTriplet、TRCoRSurg、CurConMix 等；ivtmetrics、E1–E10、Q1–Q5、Fold 写作“第 k 折”。
5. 中文正文用全角标点（，。；：（）），公式与英文名两侧不加多余空格；`~\cite{...}` 保留在中文词后。
6. 文风：学术、简洁、通顺，像中文期刊论文，不要逐词硬译。

## 术语
| English | 中文 |
|---|---|
| camera ego-motion / camera motion | 相机自运动 / 相机运动 |
| decoupling, decouple | 解耦 |
| Regime I / Regime II | 情形 I / 情形 II（`Regime~I` → `情形~I`） |
| Motion-Aware Fusion (MAF) | 运动感知融合（MAF） |
| homography | 单应变换（单应矩阵） |
| parallax | 视差 |
| chained, gated homographies | 链式、门控的单应变换 |
| rigid support / rigid area | 刚性支撑区域 / 刚性区域 |
| organ drift | 器官漂移 |
| stabilized tissue frame | 稳定后的组织坐标系 |
| trajectory error (ATE) | 轨迹误差（ATE） |
| temporal filter, gain | 时间滤波器，增益 |
| causal EMA | 因果指数滑动平均（EMA） |
| bi-EMA, zero-phase | 双向 EMA，零相位 |
| motion-discounted / hazard-boosted EMA | 运动折减 EMA / 风险提升 EMA |
| hazard (label-change hazard) | 标签变化风险（hazard） |
| score fusion, simplex weights | 分数融合，单纯形权重 |
| encoder, backbone | 编码器，骨干网络 |
| instrument / verb / target / triplet | 器械 / 动作 / 目标 / 三元组 |
| average precision (AP), video-wise AP | 平均精度（AP），按视频平均的 AP |
| online / offline / single frame | 在线 / 离线 / 单帧 |
| fold, official 5-fold CV | 折，官方五折交叉验证 |
| validation videos | 验证视频 |
| state of the art, prior methods | 现有最优方法，已有方法 |
| preprint | 预印本 |
| motion-fusion route | 运动融合路线 |
| matched control / control of equal capacity | 匹配对照 / 等容量对照 |
| fast frames, calm frames | 快速运动帧，平稳帧 |
| transition / stationary frames | 过渡帧 / 静止帧 |
| calibration | 校准 |
| ablation | 消融 |
| paired t test, permutation test, bootstrap | 配对 t 检验，置换检验，自助法（bootstrap） |
| proposition, assumption, proof | 命题，假设，证明 |
| simulator | 仿真器 |
| optical flow | 光流 |
| exposure blur | 曝光模糊 |
| frames per second (FPS) | 帧/秒（FPS） |
