# T16 池重导出 Stage 4c 预注册：协议 B′ 应用与资格化判定（2026-11-14）

> 状态：**预注册，先于重导出执行。** 本文冻结池重导出的范围、
> 隔离方式与资格化判定规则；重导出只写**新的池代**（旧 npz 移入
> `stale/`，quarantine 永不删除），不改阈值、不改标签、不改
> 训练/评测配置。

## 1. 决定（用户路线确认）

- Stage 4b 验证的失败分析：44% 失败集中 ±2 m 横向姿态
  （coverage/corridor 在左线远距/出画时失败），中心姿态全过；
  标注管线右向尾部（p90 +0.24 m）如实记录；
- **路线**：门/协议保持冻结（B′，阈值 0.080/0.160/0.80 不变），
  **不修标注管线、不调门**；±2 m 姿态的失败作为协议已知限制
  记录（池帧是车道内行驶，分布不同于压力姿态集）；
- 依据：Stage 4b 验证（`T16_RESIDUAL_PROTOCOL_STAGE4B_VALIDATION_20261114.md`）、
  保留率四站一致（几何决定而非数据质量）、放置审计
  （`T16_DECAL_PLACEMENT_AUDIT_20261114.md`）。

## 2. 重导出范围与执行

- 对现有池全部 40 格（S1/S2/S3 各 12 格 + P 4 格）以
  `--gate-protocol stage4b --frozen-params
  logs/m5_seg/proving_diagnostics/calibration_stage3p_fit_20261114.json
  --force` 重导出；
- 每帧门 = `label_and_gate_frame(delta_reference=+0.1)`，
  投影走冻结 Stage 3p 相机（`cam_dx_off`/`gz_off`/逐视角
  `fx/cx`）；**像素门仍只诊断**；右线只记录；
- 隔离：`--force` 把旧 npz/manifest 移入 `stale/`，
  quarantine 全保留；manifest 记录 `gate_protocol`、
  `stage4b.frozen_params`、`delta_left_m/delta_right_m`；
- 旧池证据（272 kept 的 pilot 代）完整保留于 `stale/`；
- 执行为 seg 推理批处理（约 1000+ 帧，后台串行，数小时）。

## 3. 资格化判定规则（冻结）

- **训练帧预算**：v2 第一阶段目标 **710 帧**（`T16_PROVING_CAPTURE_PREREG_V2_20261108.md`
  §修订；1080 需第二阶段扩站）；
- 判定：重导出后训练 split（S1–S9 的 kept，P 不计）≥710 →
  新池代 `training_qualified=true`（manifest 记录协议与常数）；
  <710 → 维持 `training_qualified=false`，路径为 v2 第二阶段
  扩站（另预注册）；
- P holdout（4 格）单独 kept 记录，不入训练计数；
- `training_qualified=true` **只表示池按新协议资格化**：
  不晋级模型、不改评测配置、不消费最终集（P 折仍留出）。

## 4. 失败解释

- 若重导出 kept <710：如实记录每格 kept/rejected 分布与主因
  （coverage/残差/伪迹带），资格化维持 false；
- 若某些格门失败率异常：逐格记录，不挑格、不重跑凑数；
- 重导出崩溃：已写格保留（隔离机制），续跑同命令。

## 5. 实现边界（已随本预注册提交）

- `scripts/m5_proving_export.py`：`--gate-protocol stage4b`、
  `--frozen-params`；`label_and_gate_frame(delta_reference=)`；
  manifest 的 `gates.stage4b` 记录；
- 测试：`test_label_delta_reference_shifts_left_gate_reference`
  （渲染左偏 0.1 m 时 delta=+0.1 使 med 归零、delta=0 超门）；
- `training_qualified` 字段仍按重导出结果写入（本次起可为
  true/false 由 §3 规则决定）。

## 6. 产物

- 新池代：`logs/m5_seg/proving_pool/<site>/<cell>/`（`stale/`
  保存旧代；quarantine 保留）；
- 重导出汇总：逐格 kept/rejected + 协议记录（manifest）；
- 池报告：`scripts/m5_proving_pool_report.py` 输出更新。
