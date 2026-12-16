# 数据集获取指南（全部入口已于 2026-12-07 核实）

磁盘：O: 剩余约 928 GB。注意 MultiBypass140 全量约 1–2 TB，**不要全下**，按需取视频。

## 状态总览

| # | 数据集 | 优先级 | 入口类型 | 状态 | 预计大小 |
|---|---|---|---|---|---|
| 1 | CholecT50 | ★★★ 主基准 | Google 表单 → 邮件发链接 | ⬜ 待填表 | ~50 GB |
| 2 | MultiBypass-4C-T40 | ★★★ 跨中心主基准 | 注册 MICCAI 2026 挑战 | ⬜ 待注册 | ~40 视频 |
| 3 | CholecT45 | ★★ 备用/管线先行 | Google 表单 | ⬜ 待填表 | ~40 GB |
| 4 | AutoLaparo | ★★ 相机运动模式标签 | Google 表单 | ⬜ 待填表 | 1080p×21 视频 |
| 5 | SCARED (+SCARED-C) | ★★ 自运动估计验证 | grand-challenge 加入审批 / 邮件 | ⬜ 待申请 | ~50 GB |
| 6 | ROBUST-MIPS | ★★ 器械运动真值 | Synapse 账号 + access request | ⬜ 待申请 | — |
| 7 | MISAW | ★ 运动学+工作流 | Synapse 账号 + 接受条款 | ⬜ 待申请 | — |
| 8 | MultiBypass140 | ☆ 次要(阶段标签) | S3 直链（免表单） | ⬜ 暂缓（太大） | ~1–2 TB 全量 |
| 9 | JIGSAWS | ☆ 相机静止对照组 | JHU 页面(403) / Kaggle 镜像 | ⬜ 暂缓 | ~5 GB |

## 需要你人工完成的申请（按优先级）

1. **CholecT50**：填表 <https://forms.gle/GbMj8TwNoNpMUJuv9>（学术邮箱）。
   收到下载链接后把 URL 填进 `scripts/download/cholect50.txt`，运行
   `bash scripts/download/download_from_list.sh scripts/download/cholect50.txt data/raw/cholect50`。
   - 格式：`data/VID01..VID50`（1fps PNG）+ `triplet/VIDxx.txt` 等；5 个视频带器械 bbox。
   - 引用义务：Nwoye et al., MedIA 2022（Rendezvous）+ 数据切分论文 arXiv:2204.05235。
2. **MultiBypass-4C-T40**：挑战官网 <https://camma-public.github.io/mbt40_challenge/>（MICCAI 2026 EndoVis）。
   训练集 16 视频 / 未来公开测试 9 / 隐藏测试 15；85 类三元组；在线(因果)评测，triplet mAP + F1。
   入口页面为 JS 渲染，注册后在挑战平台获取训练集下载；仓库：
   <https://github.com/CAMMA-public/mbt40_challenge>。批下来后同样用下载脚本。
3. **AutoLaparo**：填表 <https://forms.gle/GWgSLHCSsSdZ3mfQ6>。
   - 21 例全子宫切除 1080p25 视频 + 逐帧 7 阶段；
   - **300 个 10s 片段带腹腔镜运动模式标签**（Static/Up/Down/Left/Right/Zoom-in/Zoom-out，170/57/73 划分）
     —— 用来自运动分支的分类级验证；分段标注（6 类：子宫+4 器械）。
4. **SCARED**：加入 <https://endovissub2019-scared.grand-challenge.org>（注册账号→join 审批），
   或用机构邮箱发邮件给 max.allan@intusurg.com（模板见 docs/emails/）。
   关键帧位姿来自 da Vinci 运动学真值；SCARED-C（全帧位姿修正版）：
   <https://huggingface.co/datasets/juseonghan/SCARED-C>（需先有 SCARED 权限）。
5. **ROBUST-MIPS**：Synapse <https://www.synapse.org/Synapse:syn64023381>（账号 + Request Access，含认证测验）。
   立体 + 运动学 + 器械骨架姿态 + 实例分割（6 类 da Vinci 器械，真实手术含烟雾/出血）。
   论文 arXiv:2508.21096；代码 github.com/cai4cai/ROBUST_MIPS_toolpose。
6. **MISAW**：Synapse <https://www.synapse.org/MISAW>（syn21776936，账号 + 接受条款）。
   27 段 dVRK 显微吻合，30Hz 视频-运动学-工作流标注同步。

## 免申请直链（暂缓下载）

- MultiBypass140：`https://s3.unistra.fr/camma_public/datasets/MultiBypass140/multibypassNN.zip`
  （multibypass01_corrected.zip = 91.6 GB，单中心包；确认要哪些视频后再按需下）

## 下载脚本用法

```bash
# 把直链（每行一个 URL）放进 urls.txt，然后：
bash scripts/download/download_from_list.sh urls.txt data/raw/<dataset>
# 下载完做完整性/标签对齐校验（CholecT 系列）：
python scripts/verify_cholect.py --root data/raw/cholect50
```

注意：解压后的数据是不可信输入，一律放 `data/raw/<dataset>/`，脚本不要放在该目录内，
处理脚本用 `python -I` 运行。
