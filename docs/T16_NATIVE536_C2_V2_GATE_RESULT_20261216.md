# T16 原生 536×403 C2 v2 门禁预注册与评估器结果（2026-12-16）

> 状态：**C2 v2 独立真值门禁预注册已冻结，版本化评估器 v2 与单测
> 已提交，deployed 只读校准逐字段精确匹配
> `audit_20261215_193254`（453 字段，`max_abs_diff=0`），全量
> `dev_validate.ps1` 全绿**。本块为 Round-4+ 纯离线前置工程，
> 不改判 Round-1/Round-2，不评价任何新候选、不触碰资产 A、不启动
> 训练/Round-4/部署/实车；停在“C2 v2 就绪”审阅点，随后再进入
> 资产 A/B 正式放量前置块。

## 1. 冻结输入与提交

- 预注册：`docs/T16_NATIVE536_C2_V2_GATE_PREREG_20261216.md`
  SHA256 `74db080188a436344ed7379067e04018cd8912c60c22dcc03cfb740b7bdf32c6`（提交 `b6a7ac1`）。
- 评估器 v2：`scripts/m5_native536_3seed_eval_v2.py`
  SHA256 `8f5ddaf06d57234d508e17a3043c265be6e169a2c54944378fc41070073a9945`。
- 单测：`tests/test_native536_3seed_eval_v2.py`
  SHA256 `2f17addcdfcaf0059d21c69719d136515c81348dc618bbafbaee27e8fc1783b7`。
- 评估器/单测提交 `82590c7`；`check_commit_scope.py --last 1` 均为
  `RESULT: OK - 每个提交只动一个模块`。
- 冻结旧评估器、C2 真值审计脚本、几何快照、审计 summary/manifest/
  run_identity、deployed 权重与旧预注册/数据字节全部未改；运行前
  强制校验其 SHA，逐帧真值按冻结 manifest 的 `truth_cells` 与
  `truth_band_sha256` 双重核对。

## 2. 冻结门禁与不变项

- 仅用于 Round-4+；Round-1/Round-2 结论永久不改判。
- 冻结 C2 v2 阈值：`unknown_frames == 0`（fail-closed）、每帧
  `|C_i^{road}| >= 36/60`、`mean_paved_coverage >= 0.98`、
  `min_paved_coverage >= 0.90`、`truth_missing_total <= 20`、
  `paved_outside_total <= 370`、`paved_outside_max <= 30`、带外
  `f56 grass <= 0.14`、`grass_max <= 0.18`，`TOL=1e-9`。
- C1、C3、C4 阈值与算法沿用冻结旧评估器；仅三个
  `checkpoint_last` 决定晋级，`best` 仅诊断。
- 旧相对 deployed C2 列始终输出为只读对照，不决定 v2 晋级判决；
  C2 绝对下限 `>=36` 不变。
- `EvalV2Incomplete` fail-closed：缺帧/多余帧/NaN/Inf/非数值/布尔
  冒充整数/范围越界/缺失 f56/冻结 SHA 变化全部拒绝。
- 新 overlay 输出修正 cv2 RGB→BGR 偏色（2×2 RGB 画布先
  `cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)` 再写 PNG），单测解码
  验证目标颜色存在、通道交换颜色不存在；candidate C_paved 为 class 1|2。

## 3. deployed 只读校准自检

执行：

```text
.venv/Scripts/python.exe scripts/m5_native536_3seed_eval_v2.py --calibrate-deployed
```

仅加载 `deployed` 一个检查点；未加载/评估任何新候选，未训练、未
部署。输出目录
`logs/experiments/native536_c2_v2_calibration/calibration_20261216_195624/`：

- `run_identity.json` SHA256
  `a049784bee90c9097bc711314fcb83f5dca7ee12abd3a6c8bd0060e39d600ccd`；
- `summary.json` SHA256
  `e54b7cbed81984fc2dbfc133e6d0235a1a23520c68ea36493e4af1ddd4e9920b`；
- `summary.md` SHA256
  `102959eb68174a43884aec96533389957ca7823f9799d70db546348c54c00630`；
- `c2_v2_overlays/deployed_f0.png` SHA256
  `7107918ba97d73c26143e82ebac1050b5b9b829e704f47e46d7d652d6afdfead`
  （目检：真值绿、候选蓝、漏真值红、越界橙、带框黄，RGB 正确）。

校准结果：

- `exact_match=true`、`compared_fields=453`、`max_abs_diff=0.0`；
- 8 项 checks 全 true：冻结依赖匹配、43 帧 identity 匹配审计、
  几何真值与 manifest 匹配、逐帧 C2、aggregate、f56、
  legacy_c2、deployed 权重未变；
- 逐帧/聚合数值与 `audit_20261215_193254` 完全一致：
  `paved_coverage mean/min 0.974811 / 0.621622`、
  `truth_missing_total 53`、`paved_outside total/max 370 / 30`、
  `road_cells min/max 46 / 60`、`f56 grass 0.0800 / grass_max 0.1400`；
- deployed 历史基线在该 v2 门禁下的只读事实为 `pass=false`
  （`mean 0.974811 < 0.98`、`min 0.621622 < 0.90`、
  `truth_missing_total 53 > 20`），仅基线记录，不是新候选判决，
  不改写任何旧结论。

## 4. 单测与全量验证

- `pytest tests/test_native536_3seed_eval_v2.py -o addopts= -q`：
  `20 passed`；随后全量套件覆盖全部相关旧/新测试。
- 全量验证（提交后执行，验证期间未改仓库文件）：

```text
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1
```

结果：`5330 passed, 1 skipped, 21 warnings in 1799.03s`；
`m5_offline_validate.py` ALL PASS；债务棘轮
`RESULT: OK - 没有新增债务`（except_exception 328 / silent_except 55 /
prints 169）；`m5_docs_index.py --check` OK。
`check_commit_scope.py --last 1` 均 OK。

## 5. 边界

- 本结果完成 Antigravity 指示的模块块一（C2 v2 预注册 + 版本化评估器
  v2 + 单测 + deployed 只读校准自检），停在审阅点。
- 未启动资产 A/B 放量扫描/采集、未训练、未启动 Round-4、未部署、
  未实车/在线驾驶；资产 A 未用于任何评估摸底/调参/模型选择。
- 旧冻结预注册、数据、审计、模型权重、阈值、`s57_async2v2_prereg.json`
  及 `curated_native536_20261211/` 字节未改；Pilot-4 批准记录不变。
- 后续按 Antigravity 指示进入模块块二：只读多图扩选、锁定
  `exclusion_registry_v5.json`、P1 正式放量预注册/采集/清洗导出与
  双审计；任何异常按早停条款附证据送审。
