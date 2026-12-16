# T16 原生 536×403 C2 v2 门禁预注册（2026-12-16）

> 状态：**执行前冻结，仅用于 Round-4 及之后的晋级评估**。本预注册
> 永久不改判 Round-1/Round-2 既有结论，不修改
> `scripts/m5_native536_3seed_eval.py`、冻结 Round-2 评估结果、
> C2 真值审计 `audit_20261215_193254` 或任何旧冻结预注册/权重/
> 数据字节；不授权训练、Round-4、部署或实车/在线驾驶；不构成人工
> LINE 签认。按 Antigravity 审阅指示，本块为纯离线工程：
> 冻结 C2 v2 门禁、提交版本化评估器 v2（含单测与 RGB→BGR overlay
> 修正），并仅用 `deployed` 做一次只读校准自检。

## 1. 冻结输入

- 独立引擎真值方案：
  `docs/T16_NATIVE536_C2_TRUTH_REFERENCE_PROPOSAL_20261215.md`
  SHA256 `a83cdc7aa8c49e76c87ad6a4fe75ab7934b0cda9a999664bc8e6d5ac99d58908`。
- 真值审计预注册：
  `docs/T16_NATIVE536_C2_TRUTH_AUDIT_PREREG_20261215.md`
  SHA256 `903fecf4e8c4026cefa89918d99208e2b7c978204c186edf83f1734c59656f0c`。
- 冻结 C2 真值审计结果/脚本：
  - `docs/T16_NATIVE536_C2_TRUTH_AUDIT_RESULT_20261215.md`
    SHA256 `5a72fbbbcc3cf11033e1332b9375b29deca53b72253959ce35d05cd233fe7775`；
  - 审计脚本 `scripts/m5_native536_c2_truth_audit.py`
    SHA256 `9009317044363ae081a47781bdcafc63968ea0d3f17985ac0b1d49d6c989861e`；
  - 审计输出
    `logs/experiments/native536_c2_truth_audit/audit_20261215_193254/summary.json`
    SHA256 `15910091455e1fe96ce87512c344c5b7037d169850ee46a513df28946e5b38c0`；
  - `truth_manifest.json`
    SHA256 `174bdc521a16e9a83377948b0b33f0e527cfae8b0192d56bef6ecd26d91ba84b`；
  - `run_identity.json`
    SHA256 `1bbbd514f057d31d05f3c9aeaa53c1155e22a674d784da9a14a539e9c1a150c7`。
- 冻结旧评估器（只读、不改）：
  `scripts/m5_native536_3seed_eval.py`
  SHA256 `da52666864631d82531cd4cf54fbb829a7c44840f99a7c479ec3633b7c168f09`；
  冻结 Round-2 评估结果
  `summary.json` SHA256 `8a733f91ef5ce7f45b480d8731a7011033ca4ca2ff24b772609eed2dc2970cc6`。
- 冻结 `DecalRoad` 几何快照：
  `logs/experiments/native536_c2_truth/road_geometry_east_coast_usa.json`
  SHA256 `8b2941523128c32858f58258d771df71aee0d22a0e68569b39e4a42ad3c0f003`。
- 冻结 C2 评估帧（43 帧）：
  `C2_FRAMES = tuple(i for i in range(46) if i not in (3, 38, 40))`，
  文件 `logs/experiments/s51_x236_frames/frame_d{index+1:05d}.npz`；
  43 帧内容 identity SHA256
  `8327aac36622b5de6a846cb649e16d8444c516971c96f1ceb36c044044ed0795`；
  69 帧 identity SHA256
  `e29c0ff71c92db3df4d9707d1900df52aceba192af3d7e9fb7624e6af5618e31`。
- 冻结历史 deployed 权重：
  `iot-driving-model/pkg/beamng_autopilot/vision/models/native536_direct.pt`
  （权重 SHA256 `fb643d5a…d47e22`，完整值以旧评估器
  `DEPLOYED_SHA` 常量为准），只用于只读校准对照，不更新、不替换。

## 2. 冻结真值定义与既有基线（只读事实）

- `T_i`：由冻结 `DecalRoad` 几何快照按确定性方式解析左右边并构造
  quads，使用 inclusive point-in-polygon 生成 60×60 占据栅格并经
  60 格固定带 `B = {fwd ∈ [5,10) m, |lat| <= 1.5 m}` 投影的引擎真值；
  43 帧全部有效，`|T_i|` 最小 27 / 中位 60 / 最大 60 / 均值 50.163。
- 候选路面：`C_i^{road} = strip_soil_from_road(pred==1, frame)`，
  `C_i^{paved} = strip_soil_from_road((pred==1)|(pred==2), frame)`，
  使用 `ground_z = float(pos[2]) - 0.17` 投影到同一 60×60 栅格与带 `B`。
- 逐帧指标：
  `paved_coverage = |C_paved ∩ T| / |T|`、
  `truth_missing = |T \ C_paved|`（带内）、
  `paved_outside = |C_paved \ T|`（带内）、
  `road_cells = |C_road|`（带内）；
  另保留既有 `f56` 带外草地联报（`f56` 帧自身草地比例与 25 帧
  `grass_max`，定义沿用旧评估器/真值审计）。
- 历史 `deployed` 基线（`audit_20261215_193254` 冻结值）：
  `paved_coverage` 均值/最小 `0.9748106910897609 / 0.6216216216216216`，
  `truth_missing_total = 53`，
  `paved_outside_total = 370`、`paved_outside_max = 30`，
  `road_cells` 最小/最大 `46 / 60`，
  `f56 grass = 0.08`、`grass_max = 0.14`，旧相对 C2 bad 数量 0。
  该基线仅用于校准数值与冻结阈值对照，不作为任何新候选的判决。

## 3. C2 v2 门禁阈值（永久冻结）

仅锚定历史 `deployed` 基线且不放任外扩；不查看任何新候选，不在
结果出来后放宽。所有以下条件必须同时满足：

| 条件 | 冻结阈值 | 判定 |
| --- | --- | --- |
| `unknown_frames` | 必须 `== 0` | fail-closed，任何真值 UNKNOWN 即失败 |
| 逐帧绝对下限 | 每帧 `|C_i^{road}| >= 36/60`（`road_cells >= 36`） | 与原 C2 绝对下限一致 |
| 平均路面覆盖率 | `mean(paved_coverage) >= 0.98` | 跨全部 43 帧 |
| 最差帧覆盖率 | `min(paved_coverage) >= 0.90` | 跨全部 43 帧 |
| 漏真值总量 | `truth_missing_total <= 20` | 43 帧求和 |
| 越界外扩总量 | `paved_outside_total <= 370` | 43 帧求和，等于 deployed 基线 |
| 单帧最差外扩 | `paved_outside_max <= 30` | 43 帧最大，等于 deployed 基线 |
| 带外 f56 联报 | `f56 grass <= 0.14` | 与旧门一致 |
| 带外最差草地 | `grass_max <= 0.18` | 与旧门一致 |

- 边界判定使用容差 `TOL = 1e-9`（`>=`/`<=` 闭区间），数值必须全部
  有限；缺失帧/多余帧/NaN/Inf/非数值/布尔冒充整数/字段缺失/范围
  越界均抛出 `EvalV2Incomplete` 并 fail-closed，不得视为通过。
- 任何阈值在执行后不得放宽；若未来需要新口径，必须另立版本化预注册
  与结果，不得改写本预注册或 v2 常量。

## 4. 不变项与晋级规则

- C1、C3、C4 阈值与计算完全沿用冻结旧评估器
  `scripts/m5_native536_3seed_eval.py`，不改任何阈值或算法。
- C2 绝对下限 `|C_i^{road}| >= 36/60` 不变；`unknown_frames == 0`
  fail-closed；带外联报 `f56 grass <= 0.14` 且
  `grass_max <= 0.18` 不变。
- 仅三个主模型 `checkpoint_last`（`s42_last`、`s1337_last`、
  `s2026_last`）决定晋级；`best` 仅作诊断报告，不参与晋级。
- 旧“相对 deployed class-1 格数下降 `<= ref_cells - 3`”的 C2 列
  永久保留在报告中作只读对照，不再决定 v2 晋级判决；旧 Round-1/
  Round-2 判决不回写、不重新判定。

## 5. 版本化评估器 v2

- 新脚本：`scripts/m5_native536_3seed_eval_v2.py`
  SHA256 `8f5ddaf06d57234d508e17a3043c265be6e169a2c54944378fc41070073a9945`；
  单测：`tests/test_native536_3seed_eval_v2.py`
  SHA256 `2f17addcdfcaf0059d21c69719d136515c81348dc618bbafbaee27e8fc1783b7`。
- 不修改冻结 `scripts/m5_native536_3seed_eval.py`；v2 在运行前强制
  校验旧评估器、真值审计脚本、几何快照、审计 summary/manifest/
  run_identity、deployed 权重 SHA 与 43 帧内容 identity，任一变化
  即 fail-closed；`T_i` 逐帧重算两次并须与冻结 manifest 的
  `truth_cells` 与 `truth_band_sha256` 一致。
- v2 复用冻结投影与 band 指标函数（`model_prediction_masks`、
  `project_mask`、`band_metrics`、`strip_soil_from_road`），保证与
  `audit_20261215_193254` 数值口径一致；C1/C3/C4 复用旧评估器实现，
  不改阈值。
- 新 overlay 输出修正 cv2 RGB→BGR 偏色：生成 2×2 RGB 画布后调用
  `cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)` 再 `cv2.imwrite`，并在
  单测中解码 PNG 验证目标颜色存在且通道交换颜色不存在。
- 评估结果输出 `summary.json`/`summary.md`，始终保留旧 C2 只读列、
  C2 v2 门禁指标/阈值/失败原因、逐帧 v2 数值、evaluation_version=v2
  与 C2 v2 预注册/真值审计 SHA；evaluation incomplete 时 fail-closed
  返回非零且 `promotion_pass=false`。

## 6. 只读 deployed 校准自检（验收条件）

- 运行命令：
  `.venv/Scripts/python.exe scripts/m5_native536_3seed_eval_v2.py --calibrate-deployed`；
  输出写入 `logs/experiments/native536_c2_v2_calibration/calibration_<timestamp>/`
  （新目录、不覆盖旧产物）。
- 校准仅加载 `deployed` 一个 checkpoint；不加载任何候选模型，不查看
  资产 A，不训练，不部署，不启动 Round-4。
- 必须逐字段精确相等（不允许容差）：43 帧 C2 逐帧全部字段与
  `audit_20261215_193254` 的 `models.deployed.c2` 完全一致；聚合指标、
  f56 摘要、legacy_c2_bad 完全一致；`exact_match=true`、
  `max_abs_diff=0`；deployed 权重在校准前后 SHA 不变；输出
  `run_identity.json`、`summary.json`、`summary.md` 与一张 RGB 正确
  的 deployed f0 overlay。
- 校准报告同时记录 deployed 历史基线在该 v2 门禁下的只读事实结果
  （仅基线事实，不是新候选判决，不改写任何旧结论）。
- 单测覆盖：冻结阈值与 43 帧计数；边界通过；逐项违规失败；dict/
  list 输入与 43 帧完整性；NaN/布尔/缺失 f56/非法参数 fail-closed；
  legacy 只读不阻塞 v2；绝对下限 36 边界；仅 last 候选决定晋级；
  overlay 颜色经 `RGB2BGR` 保持；错误 mask 形状拒绝；`_compare_exact`
  精确与有限性；聚合字段。

## 7. 收手条件与红线

- 本块完成并提交：预注册文档、`scripts/m5_native536_3seed_eval_v2.py`
  与对应单测（文档/代码分模块提交，`scripts/check_commit_scope.py --last 1`
  检查）；全量 `pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`
  全绿；deployed 只读校准自检 `exact_match=true` 且 `max_abs_diff=0`，
  输出 SHA 记录在结果文档中。
- 本块完成后停在“C2 v2 预注册 + 评估器就绪/校准通过”审阅点，随后
  再进入资产 A/B 正式放量前置块；不授权训练、Round-4、部署、实车/
  在线驾驶、资产 A 摸底或调参。
- 继续严禁：放宽 C1–C4/安全/truth-quality/drive 阈值、挑 seed、
  事后选 best、修改冻结结果/模型权重/旧预注册、
  `s57_async2v2_prereg.json`、评估帧及近邻入训练、回流 `s51_x236`/
  `P_fold` 近邻、资产 A 在 Round-4 最终确认前用于任何评估摸底/调参/
  模型选择、绕过/伪造 `tech.key` 或许可。
