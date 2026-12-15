# 原生 536×403 Round-3 单种子低光探索预注册（2026-12-15）

> 状态：**单种子探索训练开始前冻结**。本文只授权在隔离目录
> `logs/experiments/native536_round3_explore/seed2026_lowlight/` 中训练
> 1 个 seed=2026 的诊断 checkpoint 并做只读诊断；**不授权部署、不授权
> 实车/在线驾驶、不授权替换 `logs/m5_seg/seg_model/best.pt`、不授权写入
> Round-2 目录、不授权把探索结果当作晋级**。判据冻结后不得修改；失败止损，
> 不得调参重跑同一 seed。

## 1. 背景与问题定义

1. Round-2 三种子评估（`logs/experiments/native536_round2_3seed/eval_20261215_155243/`）
   已完成：`evaluation_completed=true`、`promotion_pass=false`。失败项为
   s42/s1337/s2026 三份 `checkpoint_last.pt` 的 C2，以及 s2026_last 的 C3。
   Round-2 全部产物、评估结论与冻结预注册永久留档，不覆盖、不重跑。
2. 只读诊断（`logs/experiments/native536_round2_diagnostics/diagnostics_20261215_164308/`）
   将 `P_fold` 拆为 `noon_clear`（10 帧）与 `night_clear`（3 帧）。s2026_last
   在 `P_fold/night_clear` 上 `background_called_asphalt = 0.184122`（80,511 px
   暗背景被判成沥青），相对部署 `0.053752`（23,504 px）上升 +13.04pp，是
   s2026 C3 唯一失败项的直接来源。三个 Round-2 种子的 `night_clear`
   bg→asphalt 均上升（s42 +2.04pp、s1337 +6.02pp、s2026 +13.04pp），说明这是
   种子共性而非单次数值噪声。
3. 本轮要回答的唯一问题：在保持 Round-2 控制臂数据、架构、初始化、优化器
   与预算不变的前提下，加入已实现的训练期真低光增强 `--aug-lowlight`
   后，seed=2026 的 `P_fold/night_clear` 暗背景→沥青虚警能否明显下降
   （目标绝对值 ≤0.08），同时不破坏 C1、P_noon、holdout_west_clean 与 f56
   草肩诊断。
4. **历史背景披露**：`docs/T16_TRAINING_SIDE_LOWLIGHT_PREREG_20261111.md`
   的旧训练侧低光预注册曾在旧池/旧后处理口径下判训练侧增强与 boundary loss
   未达成；`docs/LOWLIGHT_LINE_CAPABILITY_STATUS_20261111.md` 记录了后续
   后处理分段策略使部署链低光能力可用的结论。本轮不是重复旧判据，也不是
   宣称旧结论错误；新问题是原生 536 冻结池与当前后处理链上的夜间暗背景虚警。
   该历史说明低光增强存在负收益风险，故本轮只做单种子探索并预冻结止损，
   不据此直接晋级。
5. 本轮只做单 seed 探索；现有 `P_fold` / `holdout_west_clean` / `s51_x236`
   已在 Round-2 前用于协议选择，属于选择集而非从未触碰的独立终验集。本轮
   不声称独立终验，不建立新评估集。

## 2. 代码基线与 provenance（冻结）

- 训练器 `scripts/m5_train_seg.py`（提交 `5837653`）SHA256：
  `3a0f6a5ddddeac67d33f778afaff5cccacbb85a53e3d0d6d37038c9e2165e4cc`。
  相对 Round-2 冻结训练器 `6f2610dd…decf39` 的唯一变化：在 checkpoint 的
  `train_args` 中补录 `"aug_lowlight": bool(args.aug_lowlight)`，不做任何
  训练行为改动；`--aug-lowlight` 默认关闭，逐位保持旧行为；新增单测
  `tests/test_train_lowlight_aug.py::test_lowlight_switch_is_recorded_in_both_checkpoints`
  验证 `checkpoint_last.pt` 与 `best.pt` 均落盘该布尔值。
- Round-3 探索 runner `scripts/m5_native536_round3_explore.py`（提交
  `14d9c88`）SHA256：
  `126ae4675e0f4121decb911fc6df3c6d032bd0364d07ec3a575d31841ad89c87`。
  它固定 seed=2026、`--white-line-aug 0.0`、`--aug-lowlight`，并校验
  checkpoint 记录、输入清单、训练器/初始化/部署/冻结 Round-2 baseline 哈希。
- 未修改的冻结工具：
  - Round-2 runner `scripts/m5_native536_3seed_train.py` SHA256：
    `676d0d4bb148618286b67c3ed24b7a4f74b1fc997233c015b641fe8e59ee69a4`；
  - 评估器 `scripts/m5_native536_3seed_eval.py` SHA256：
    `da52666864631d82531cd4cf54fbb829a7c44840f99a7c479ec3633b7c168f09`。
- 初始化 `logs/m5_seg/ssl_strip_W_43.pt` SHA256：
  `cec09dacbc238edfd6a01c7a276675203231d5fb4555145e73a89a4679b88dd2`。
- 部署参考 `logs/m5_seg/seg_model/best.pt` 只读，SHA256：
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`。
- 冻结对比基线 `logs/experiments/native536_round2_3seed/seed2026/checkpoint_last.pt`
  SHA256：
  `020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e`。
- **训练器哈希变更披露**：Round-2 预注册文档中的训练器哈希对应历史提交
  `ec270cd`，Round-2 产物按其当时哈希留档；本轮是新协议，使用补录字段后的
  新训练器哈希并写入本文件与 runner 校验，不把 Round-3 伪装成与 Round-2
  完全相同哈希的复现。Round-2 冻结评估不重跑。

## 3. 训练输入（与 Round-1/Round-2 完全相同的冻结池）

- 根：`logs/m5_seg/curated_native536_20261211/{train,val}/`。
- train 9 目录 2397 帧；val 7 目录 161 帧；总帧数 2558，训练/验证打印必须为
  `2397 / 161`，整帧跳过为 0。
- `dataset_id`：
  `e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`。
- 逐 split 文件清单 SHA256：
  - train：`c95a144ec5adec9d710d65c63e789a2fc736a7876ded61820d5c7eb2efce1ca5`；
  - val：`7ffaaed19cb3234160edefba99a3c45fa471014533ae47f92ebeed6e1dc170e8`；
  - combined：`d7507cc9765b8016c349809dd2e1581adb03814c12d6cea5d2a6482f1b3aff46`。
- 任何文件增删、改名、字节变化或清单/`dataset_id` 不符立即停止。评估帧及
  其近邻帧（`P_fold`、`holdout_west_clean`、`s51_x236` 等）严禁进入训练。

## 4. 训练协议（冻结）

### 4.1 唯一执行方式

工作区干净、游戏关闭、无并发重负载（pytest/训练/评估）时执行：

```pwsh
.\.venv\Scripts\python.exe scripts\m5_native536_round3_explore.py --verify-only

.\.venv\Scripts\python.exe scripts\m5_native536_round3_explore.py `
  --out-base logs\experiments\native536_round3_explore `
  --prereg-doc docs\T16_NATIVE536_ROUND3_LOWLIGHT_PREREG_20261215.md
```

runner 训练后自动运行只读诊断并写 `summary.json` / `summary.md` /
`diagnostics.json` 到
`logs/experiments/native536_round3_explore/seed2026_lowlight/`。若目录已有
文件则拒绝复用。

### 4.2 参数（冻结）

- 固定 seed=2026；
- 其余训练参数与 Round-2 控制臂一致：
  - `--arch strip --width 1.0`；init `logs/m5_seg/ssl_strip_W_43.pt`；
  - `--epochs 40 --batch 8 --lr 0.001 --line-weight 2.0`；
  - `--aug-dappled-shadow --aug-scale 0.15`；
  - `--white-line-aug 0.0`（显式传入）；
  - `--paint-source engine_verified`；
  - `--bn-anchor-orig` 关闭；
  - 唯一训练协议新增项：`--aug-lowlight`。
- 40 轮 × `ceil(2397/8)=300` 步 = **12000 optimizer steps**。
- 每个产物必须同时满足：
  - 训练返回码 0，`steps_done==12000`、`stopped_by=="epochs"`；
  - 打印帧数 `2397 / 161`、总 2558、整帧跳过 0；
  - train LINE slots = 95,880、val = 6,440、合计 **102,320**；
  - `LINE.measured==102320`、`ROAD.measured==102320`、`masked_frames==0`、
    `line_ignored_frames` 缺失或为 0；
  - `checkpoint_last.pt` 与 `best.pt` 的 `train_args` 均记录
    `aug_lowlight=true`、`white_line_aug=0.0`、`seed=2026`、
    `aug_dappled_shadow=true`、`line_weight=2.0`、
    `paint_source=engine_verified`；
  - `source_unchanged==true`，训练器/init SHA 与本文件一致；
  - 训练前后部署 SHA256 均为 `fb643d5a…d47e22`；
  - `inspect_seed_output` 与低光 provenance 校验 `errors==[]`。
- 任一条件不满足即 invalid：保留日志与产物，不据此作模型结论，不换 seed、
  不重跑同一 seed 调参。

## 5. 只读诊断协议与冻结判据

训练完成后由 runner 在安静环境自动执行（不修改任何阈值、模型或部署权重）：

- 只读比较三个模型：`deployed`、冻结 Round-2 `s2026_last`、新
  `explore`（`seed2026_lowlight/checkpoint_last.pt`）。
- 重算部署模型并对照冻结参考（`lane_ahead_deployed_repro.json`、
  `class_counts_deployed.json`、`bands_series_deployed.json`），任何偏离
  fail-closed；`P_fold` 拆分的 noon/night 混淆表及像素数与合并表逐项核对。
- 指标：`P_fold` 合并与 noon/night 拆分（混淆表、IoU、mIoU、
  asphalt_precision、background_called_asphalt、bg→asphalt 像素数）、
  冻结 C3 12 项、C1、C2（c1 与 c12 诊断，不作本轮门槛）、
  `holdout_west_clean` / `P_noon_clear` / `P_night_clear` 线指标、
  f56/44–68 草肩带诊断、`s51_x236` evidence-off 配对与 c1/c12 只读摘要。
- **冻结诊断判据（全部满足才 `diagnostic_target_pass=true`）**：
  1. `training_valid`：训练凭证与 provenance 全部通过，`errors==[]`；
  2. `c1_pass`：`criteria_c1` 通过（阈值不变）；
  3. `c3_12_of_12`：`criteria_c3` 的 holdout + P_fold 共 12 项全部通过；
  4. `night_clear_bg_to_asphalt_le_0_08`：
     `P_fold/night_clear` 的 `background_called_asphalt <= 0.08`
     （从 s2026_last 的 0.184122 压到 ≤0.08）；
  5. `p_noon_line_iou_ge_deployed`：`P_noon_clear` 线 IoU 不低于同次运行
     重算并校验过的部署值；
  6. `holdout_west_clean_line_iou_ge_deployed`：`holdout_west_clean`
     线 IoU 不低于部署值；
  7. `f56_no_regression`：不得比 Round-2 s2026_last 更外扩：
     `own_median==1.0`、`right_half_median==1.0`、`f56 own==1.0`、
     `f56 right_half==1.0`、`f56 grass<=0.14`、`grass_max<=0.18`。
- 诊断失败不是晋级失败（本轮本就不晋级），但必须如实报告；不得据此修改
  C1–C4、不得放宽阈值、不得事后挑 seed/best。

## 6. 收手与结果处置

- 单 seed 训练 + 只读诊断完成、`summary.json` / `summary.md` /
  `diagnostics.json` 落盘后立即收手送审，不自动启动第 2 个 seed、不部署、
  不实车。
- 诊断判据全过：仅说明低光增强在 seed=2026 上值得进一步验证；需送
  Antigravity 审阅后另立正式协议（并先建 P1 独立留出集或按审阅指示），
  不得把本探索 checkpoint 当主候选或直接部署。
- 诊断判据未过（包括仅夜间指标未过）：本轮探索止损，不调参、不换 seed、
  不追加训练臂；下一步只能按长期方案 P1 扩池夜间/黄昏暗背景负例提案走
  独立预注册（严禁混入 `P_fold` / 评估近邻帧）。
- 训练 invalid 或环境/测量异常：只修测量/环境并留档，不据此作模型结论。

## 7. provenance

- 长期方案：`docs/LONG_TERM_DEVELOPMENT_PLAN_20261213.md`。
- Round-2 冻结预注册：`docs/T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md`。
- Round-2 正式评估：`logs/experiments/native536_round2_3seed/eval_20261215_155243/`。
- Round-2 只读诊断：`logs/experiments/native536_round2_diagnostics/diagnostics_20261215_164308/`。
- 旧低光预注册与状态：
  `docs/T16_TRAINING_SIDE_LOWLIGHT_PREREG_20261111.md`、
  `docs/LOWLIGHT_LINE_CAPABILITY_STATUS_20261111.md`。
- 本轮代码提交：`5837653`（训练器 provenance 补录）、`14d9c88`
  （Round-3 探索 runner + 纯单测）。
- 本文件由 runner 在 `summary.json` 中记录路径与 SHA256；任何后续改动都必须
  另立 AMEND，不得直接改写本冻结协议。
