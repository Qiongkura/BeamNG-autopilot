# T16 池重导出 Stage 4c 结果：协议 B′ 资格化达成（2026-11-14）

> 状态：**新池代已生成并按冻结规则 `training_qualified=true`**
> ——训练 split（S1–S9）kept **791 帧 ≥ 710**（v2 第一阶段
> 预算）；P holdout kept 79 帧单独记录。重导出 78 格、0 失败；
> 旧代完整保留于 `stale/`，quarantine 未动。
>
> 边界：`training_qualified=true` 只表示**池按协议 B′ 资格化**
> ——不晋级模型、不改评测配置、不消费 P 留出（仍留出）；
> P4 训练/评测按 v2 冻结配方另立预注册并需用户确认。

## 1. 路线决定（用户确认流程）

- Stage 4b 验证显示 44% 失败集中在 ±2 m 横向姿态
  （coverage/corridor 几何限制），中心姿态全过；按会话授权
  与"门不放宽"纪律，路线取：**门/协议保持冻结，不修标注
  管线、不调门**；±2 m 姿态失败作为协议已知限制记录
  （池帧为车道内行驶，分布不同于压力姿态集）；
- 决定与依据记录于 `T16_POOL_REEXPORT_STAGE4C_PREREG_20261114.md` §1。

## 2. 重导出执行

- 78 格（S1–S9 各 12 格内已采集格 + P 12 格内已采集格），
  每格 `--gate-protocol stage4b --frozen-params
  calibration_stage3p_fit_20261114.json --force`；
- **0 失败**；每格 manifest 记录 `gate_protocol=stage4b`、
  `stage4b.frozen_params`、`delta_left_m=+0.1`、
  `delta_right_m=−0.3`；
- 隔离：旧 npz/manifest 移入 `stale/`，quarantine 全保留；
- 驱动日志：`stage4c_reexport_progress.log`（78/78）。

## 3. 新池代 kept 分布

| split | kept | 主要贡献 |
| --- | ---: | --- |
| train（S1–S9） | **791** | noon_clear/noon_rain 各 27×9（S9 noon_clear 26）、dawn_clear 22–27、night/dusk 少量 |
| holdout（P） | **79** | noon_clear/noon_rain 各 27、dawn_clear 20、night_clear 5 |

- 雾/雨格 kept=0（v2 预注册已记录的 0 产出格，符合预期）；
- dusk/night 少量 kept（1–14 帧）——低照度下右线覆盖不足的
  已知限制如实保留；
- 与旧代对照：旧代 kept 272（27 格 noon/night 等），新代
  791+79——**协议 B′ 的渲染参照修正使更多帧过门**（旧门的
  声明几何参照把渲染偏移计入残差）。

## 4. 资格化判定（冻结规则 §3）

- 训练 kept 791 ≥ 710 → **`training_qualified=true`**；
- 判定记录写入全部 78 个 manifest（`qualification` 字段：
  规则、train_kept=791、holdout_kept=79、budget=710、
  protocol=stage4b）；
- 标记工具：`scripts/m5_pool_mark_qualified.py`（只读统计 +
  manifest 单字段写入）。

## 5. P4 入口链状态

1. 独立物理标定识别 ✓（Stage 3p `CALIBRATED_STAGE3`）；
2. 真值链复核 ✓（Stage 4a R-5 归因 + 放置审计）；
3. 残差协议 ✓（Stage 4b B′ 冻结 + 验证）；
4. 数据资格化 ✓（Stage 4c：791/79 kept，协议 B′）；
5. **P4 训练/评测**：按 v2 §2–§3 冻结配方与判据，**另立
   预注册并需用户确认**（模型晋级门不变）；训练前须记录：
   池协议代（stage4b）、标注尾部偏差（p90 +0.24 m）作为
   已知数据质量项。

## 6. 产物与代码

- 新池代：`logs/m5_seg/proving_pool/<site>/<cell>/`
  （78 manifest，`gates.gate_protocol=stage4b`）；
- 旧代：同目录 `stale/`（保留）；quarantine 保留；
- 驱动/标记：`scripts/m5_pool_mark_qualified.py`；
  重导出日志：`stage4c_reexport_progress.log`；
- 预注册：`T16_POOL_REEXPORT_STAGE4C_PREREG_20261114.md`；
- 导出器协议：`ab3d41f`（stage4b 门 + 测试）；
- **更正**：`ab3d41f` 提交的 `_stage4b_gate_cam` 有类体闭包缺陷
  （运行时崩溃）；重导出实际运行的是工作树修复版（kept 计数
  有效），修复已补提交 `f50de57`。
