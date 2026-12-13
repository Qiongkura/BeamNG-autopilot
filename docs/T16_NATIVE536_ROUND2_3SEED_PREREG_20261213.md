# 原生 536×403 Round 2 三种子训练预注册（2026-12-13）

> 状态：**Round 2 正式训练开始前冻结**。本轮取代受 `803b29c` 缩放增强
> 标签错位缺陷污染的 Round-1 训练协议；Round-1 的
> `evaluation_completed=true / promotion_pass=false` 结论永久留档，不覆盖、
> 不重跑。本文只授权新目录中的三个 seed 训练与冻结离线评估；**不授权部署、
> 不授权实车/在线驾驶、不替换 `logs/m5_seg/seg_model/best.pt`**。
>
> 评审依据：Antigravity `ddd8ac15-0841-4618-add2-c2eca298677f` 与
> `760391c9`。控制臂选择、三种子执行、C2 失败取证和收手点均已送审；
> C1–C4 阈值与唯一主候选口径不变。

## 1. 与 Round-1 的关系及选择偏差披露

1. Round-1 全部三种子使用了含 `np.pad(label, (pad,))` 两轴广播缺陷的
   `m5_train_seg.py`。`803b29c` 已修复为仅沿高度方向 padding，并加入颜色/
   标签几何断言与 150 种子回归测试。Round-1 结果用于留档和归因，不作为
   无污染训练基线。
2. Round-1 之后完成了两个 **seed42 单种子探索臂**：
   - 控制臂 `white_line_aug=0.0`：checkpoint SHA256
     `d1117e5a74300fce9efca70475d8eb530c6ed07ff8c71eaa71c0e077068a729d`；
   - 增强臂 `white_line_aug=0.35`：checkpoint SHA256
     `ea0159a2c891066a1a7446abc940064923ba85f1b076f90fe465771fef9539c5`。
3. 两臂均在 `s51_x236`、`P_fold`、`holdout_west_clean` 上做过对照，并据此
   冻结控制臂。**这些旧评估集是协议选择集，不是从未触碰的独立终验集**。
   Round 2 仍按本文冻结判据测量，但不得宣称独立终验；后续独立确认由
   `docs/LONG_TERM_DEVELOPMENT_PLAN_20261213.md` P1 的原生 536 独立道路
   留出集承担。
4. 探索产物只用于选定本协议，不直接晋级、不复制为正式 seed42。正式三个
   seed 必须在新目录中重新训练。不跑 `line-weight 1.5` 臂，不新增第三臂，
   不在看到正式结果后改选控制臂或阈值。

## 2. 代码基线与工具身份（冻结）

- 代码提交：`ec270cd`（`feat(native536): Round 2 评估取证与协议参数化`）。
- 全门禁：`5221 passed, 1 skipped`；offline validate / debt / docs index
  全部 PASS；日志 `logs/experiments/gate_20261213_234252.log`。
- 训练器 `scripts/m5_train_seg.py`（P0 不再修改）SHA256：
  `6f2610dd414229bbf84b704a4e40252da7f34114a3833caeab27e69c6ddecf39`。
- runner `scripts/m5_native536_3seed_train.py` SHA256：
  `676d0d4bb148618286b67c3ed24b7a4f74b1fc997233c015b641fe8e59ee69a4`。
- evaluator `scripts/m5_native536_3seed_eval.py` SHA256：
  `da52666864631d82531cd4cf54fbb829a7c44840f99a7c479ec3633b7c168f09`。
- 初始化 `logs/m5_seg/ssl_strip_W_43.pt` SHA256：
  `cec09dacbc238edfd6a01c7a276675203231d5fb4555145e73a89a4679b88dd2`。
- 部署参考 `logs/m5_seg/seg_model/best.pt` 只读，SHA256：
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`。
- 训练期间不得修改源码；每个 seed 的训练器 `source_before` 与
  `source_after` 必须一致且 `source_unchanged=true`。训练前工作区必须干净。

## 3. 训练输入（与 Round-1 完全相同的冻结池）

- 根：`logs/m5_seg/curated_native536_20261211/{train,val}/`。
- train 9 目录、2397 帧：
  `run_native536_pool_east_a`、`run_native536_pool_east_b`、
  `run_native536_pool_east_c`、`run_native536_pool_east_shadow_a`、
  `run_native536_pool_east_shadow_b`、`run_native536_pool_east_shadow_c`、
  `run_native536_pool_west_a`、`run_native536_pool_west_b`、
  `run_native536_pool_west_shadow_c`。
- val 7 目录、161 帧：
  `run_native536_pool_utah_a`、`run_native536_pool_utah_line_a`、
  `run_native536_pool_val_shadow_west_a`、
  `run_native536_pool_val_shadow_west_b`、
  `run_native536_pool_val_shadow_west_c`、
  `run_native536_pool_val_shadow_west_d`、
  `run_native536_pool_val_shadow_west_e`。
- 总帧数 2558，训练/验证打印必须为 `2397 / 161`，整帧跳过为 0。
- `dataset_id`：
  `e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`。
- 逐 split 文件清单 SHA256：
  - train：`c95a144ec5adec9d710d65c63e789a2fc736a7876ded61820d5c7eb2efce1ca5`；
  - val：`7ffaaed19cb3234160edefba99a3c45fa471014533ae47f92ebeed6e1dc170e8`；
  - combined：`d7507cc9765b8016c349809dd2e1581adb03814c12d6cea5d2a6482f1b3aff46`。
- `DatasetManifest.build` 的 7 个 `dev_groups` 与 Round-1 AMEND 1 §5.1
  完全相同。任何文件增删、改名、字节变化或清单/`dataset_id` 不符立即停止。

## 4. 训练协议（冻结）

### 4.1 唯一正式执行方式

在仓库根目录、游戏关闭、无并发重活、工作区干净时执行：

```pwsh
.\.venv\Scripts\python.exe scripts\m5_native536_3seed_train.py --verify-only

.\.venv\Scripts\python.exe scripts\m5_native536_3seed_train.py `
  --out-base logs\experiments\native536_round2_3seed `
  --prereg-doc docs\T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md `
  --seeds 42,1337,2026
```

**三个 seed 必须由同一次 runner 调用串行完成**。runner 每个 seed 后验收，
seed42 不合格即停止，合格才继续 1337 / 2026。不得分两次调用写同一
`run_summary.json`，避免覆盖先完成 seed 的记录。正式训练结束后，先人工
核对 `run_summary.json` 含 seed42 / seed1337 / seed2026 三条完整记录，再评估。

### 4.2 每个 seed 的训练器参数

- `--arch strip --width 1.0`；init `logs/m5_seg/ssl_strip_W_43.pt`；
- `--epochs 40 --batch 8 --lr 0.001 --line-weight 2.0`；
- `--aug-dappled-shadow --aug-scale 0.15`；
- **`--white-line-aug 0.0`（控制臂，显式传入并写入 checkpoint）**；
- `--paint-source engine_verified`；
- `--bn-anchor-orig` 保持关闭，落盘 `bn_anchor_orig_requested=false`；
- 其余超参与 Round-1 相同；AMP 开，deterministic 默认关；
- seed 依次为 42 / 1337 / 2026；
- 输出分别为 `logs/experiments/native536_round2_3seed/seed<seed>/`。

40 轮 × `ceil(2397/8)=300` 步 = **12000 optimizer steps/seed**。每个 seed
必须同时满足：

- `steps_done==12000`、`stopped_by=="epochs"`、训练返回码 0；
- train LINE slots = 95,880，val = 6,440，合计 **102,320**；
- `LINE.measured==102320`、`ROAD.measured==102320`、
  `masked_frames==0`、`line_ignored_frames` 缺失或为 0；
- `white_line_aug==0.0`、`bn_anchor_orig_requested==false`；
- `source_unchanged==true`，训练器与 init 哈希与本文件一致；
- `best.pt` 和 `checkpoint_last.pt` 均通过 runner 产物检查，`errors==[]`；
- 训练前后部署 SHA256 均保持 `fb643d5a…d47e22`。

任一条件不满足，该 seed 记为 invalid，归档到
`logs/experiments/native536_round2_3seed_invalid/` 并注明原因；不得据此作
模型结论，不得跳过失败 seed 或改跑其他 seed。

## 5. 冻结评估（训练完成后单独执行）

安静机器上执行：

```pwsh
.\.venv\Scripts\python.exe scripts\m5_native536_3seed_eval.py `
  --base-dir logs\experiments\native536_round2_3seed `
  --prereg-doc docs\T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md `
  --gate
```

### 5.1 模型与参考输入

- 共 7 个模型：部署基线 + 三个 seed 各自的 `best.pt` 与
  `checkpoint_last.pt`，全部记录 SHA256。
- **唯一主候选是三份 `checkpoint_last.pt`**；`best.pt` 只作诊断，不参与
  晋级，不允许看到结果后替换 last 或按 seed 择优。
- 冻结集合不变：`holdout_west_clean` 30 帧（全部为 192×144）、P_fold
  13 帧、`s51_x236_frames` 69 帧。
- 冻结参考 SHA256：
  - `clean_retrain_prereg.json`：
    `24ee6584f8cdcf06e8af75a3e16e4210fdf2220d56f7ae0d4224256f2fecd6eb`；
  - `lane_ahead_deployed_repro.json`：
    `d26f0a3bdb57795db87ccaba20172cb4039d6ac4651122c762ff5a5ba349bca6`；
  - 部署 class counts：
    `49f61609533da019197e563df1790540954549037048fe9246e5d2a96ed38a32`；
  - 部署 band series：
    `0c043cec09805a0cfe2b9b66e814d0dfcd3ed2df9544209bd8c4265103b56abe`；
  - holdout 列表：
    `1fde9b1274e02c344dde8318ae564d07156b380982ace3a81595511265dfe9b1`。
- `run_identity.json` 必须记录 dataset、输入清单、模型、训练器、训练
  summary、上述参考，以及 prereg JSON、doc prereg、runner、evaluator 的
  SHA256。doc prereg 必须指向本文件，不得误写 Round-1 文档。

### 5.2 C1–C4（逐字沿用 Round-1，不放宽）

1. 录制行程 46–68 每帧前方沥青占比 ≥0.6，且 38、40 帧 ≥0.6。
2. 停车前 43 帧（0–45，除 3、38、40）没有任何一帧比部署模型低 0.05
   以上，且每帧 ≥0.6。实现继续使用固定 60 格 band 的整数判据：候选比
   部署少 **3 格**（3/60=0.05）即失败；少 2 格不因相对跌落失败。
3. `holdout_west_clean` 与 P 折：背景 IoU、沥青 IoU、线 IoU、mIoU、
   沥青准确率不低于部署 −0.03；背景被认成沥青不高于部署 +0.02。
4. 同一组两个 seed 的 46–68 均值差 ≤0.1。对三份 `checkpoint_last.pt`
   报告全部 3 对**未舍入**均值差值，任一对 >0.1 记为不满足。

三个 last 必须全部通过 C1–C3，三对 last 必须全部通过 C4，才可有
`promotion_pass=true`。评估缺帧、NaN、非有限值、参考变化或输入身份变化
均为 INCOMPLETE（exit 2），不得解释成模型通过或失败。

### 5.3 时延与只读诊断

- `m5_seg_eval_matrix.py` 跑两遍，p50/p95 取两遍较小值；不得与训练、
  pytest 或其他重负载并发。
- f56 右肩/草地诊断不变：44–68 帧报告 `own`、`right_half`、`grass`，
  另记录 f56 与 `grass_max`。它只用于解释，不新增晋级阈值。
- 对三份 last 的 C2 失败帧自动输出
  `c2_fail_overlays/<model>_f<idx>.png` 四联图（原图 / 部署掩码 / 候选
  掩码 / `dep=1 & cand=0` 差异），并把缺失格 fwd/lat 坐标写入
  `summary.json`。C2 `idx` 为 lane_ahead 0-based 行号，读取
  `frame_d{idx+1:05d}.npz`；例如 `f15 -> frame_d00016.npz`，不得复用
  band 的 1-based 编号。
- 取证在冻结 verdict 之后生成，复算格数必须与 C2 判定一致；不一致即为
  INCOMPLETE。取证不得修改 C1–C4、模型或部署权重。

## 6. 收手条件与结果分支

### 6.1 硬收手点

三个 seed 串行完成、逐 seed 凭证合格、7 模型双遍矩阵与 C1–C4 评估完成，
`summary.json` / `summary.md` / `run_identity.json` / `metrics_*.json` 及
C2 失败取证（如有）落盘，部署 SHA 仍未变。**到此处立即停止并送审，不
继续调参、不部署、不实车。**

### 6.2 预先冻结的结果处置

| 结果 | 唯一合法处置 |
| --- | --- |
| INCOMPLETE / 训练 invalid | 只修测量、环境或输入；归档后重跑，不作模型结论 |
| 三种子全绿 | 送 Antigravity 复核，再申请人类 LINE 拼图最终签认；部署仍需用户另行明确授权 |
| 仅 f15 类土肩假回归未过旧 C2，其余全绿 | 保持本轮 `promotion_pass=false`；凭三种子全套视觉证据独立立项议 C2，不改本轮阈值 |
| 其他 C2 回退或混合失败 | 保持不晋级，回到感知/数据归因，不得套用 f15 分支 |
| C1 / C3 真实失败 | 按长期方案探索预算另开预注册探索，不改本轮判据 |
| C4 失败 | 查训练稳定性与数据；禁止挑种子、禁止事后选 best.pt |

## 7. provenance

- Round-1 预注册：`docs/T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md`。
- Round-1 正式结果：`logs/experiments/native536_3seed/eval_20261212_211442/`；
  结论永久留档，不重跑。
- 缺陷修复：`803b29c`；证据链与探索工具：`048e4cf`、`ae38446`、
  `cc2b2f6`、`009b75a`、`b86302a`、`9698a44`、`e22eb18`。
- 探索证据：`logs/experiments/native536_round2_explore/seed42_whiteaug000/`
  与 `seed42_whiteaug035/`。
- 长期方案：`docs/LONG_TERM_DEVELOPMENT_PLAN_20261213.md`（冻结于 v3，
  不为推迟实测继续迭代文案）。
- 本文件由 runner 记录协议路径与 SHA256；任何后续改动都必须另立 AMEND，
  不得直接改写本冻结协议。
