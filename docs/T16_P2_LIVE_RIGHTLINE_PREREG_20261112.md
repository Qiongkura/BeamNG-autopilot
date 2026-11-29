# T16 P2 live：右线对象分离对照预注册（2026-11-12）

> 状态：**预注册，先于实现与运行**。本实验用 live 单线场景做右线
> 对象分离对照，回答“右线约 −0.9 m 的渲染横向偏移是右线自身属性，
> 还是左右两条 DecalRoad 同时存在时的相互作用”。不重导出、不写池、
> 不改默认门禁/阈值/模型、不训练/评测/晋级。

## 1. 背景

P2 离线核实（`T16_P2_OFFLINE_VERIFY_RESULT_20261112.md`）确认右线
真值节点/宽度/角色与生成函数一致，但 R-5“引擎是否把右线画在真值
位置”仍为 `not_adjudicated_offline`。A1 诊断（`T16_PROVING_EXPORT_
PILOT_BLOCKER_20261105.md` §9–§11）曾用 `proving_lane_left` 单线场景
观察到左线偏移精确为 0、双线场景左 −0.15 / 右 −0.90 m，并据此提出
“两条平行 DecalRoad 被引擎当作同一条路的两侧边界”的候选机制；但 A1
没有右线单独场景，且产物不是正式 attempt，故 P2 不据此裁决。

本实验补上**右线单独**对照，并把三种场景放在同一站点/同一环境/同一
运动学序列下重跑：

| 臂 | 场景规格 | 线 |
| --- | --- | --- |
| B 基线 | `proving_lane` | 左 + 右 |
| L 左线单独 | `proving_lane_left` | 仅左 |
| R 右线单独 | `proving_lane_right`（本实验新增诊断规格） | 仅右 |

## 2. 目标与判据

**站点/条件**：S1 / noon_clear（与 A1 可直接对照），每臂 27 帧，
运动学参数与正式采集完全一致（step 1.0 m、span 30 m、lat jitter 0.25 m、
yaw jitter 2.0°、settle 0.6 s）。

**测量**（复用 `scripts/m5_proving_diag_a1.py`，只读）：

1. `scan`：对本臂实际生成的每条线，在 5–25 m 内逐节点扫描 ±3 m，
   取渲染漆像素相对构建节点的横向偏移中位数。
2. `phantom`：以 B 臂的 `probe.built.json` 为参照，把目标线真值投影
   进本臂帧，统计 6 px 内漆像素覆盖率；用于检查“该线对象不存在时，
   其真值位置是否仍有漆”。

**判据（解释性，不改 P2 状态）**：

- 每臂必须 27 帧、`environment.valid=true`、引擎清理确认；否则该臂
  `UNKNOWN`，不参与结论。
- B 臂必须复现右线偏移 `≤ −0.50 m`（A1 为 −0.90 m 量级）；否则记
  `BASELINE_NOT_REPRODUCED`，其余臂不解释。
- L 臂：左线 `|offset_median| ≤ 0.10 m` 且右线 phantom 覆盖率
  `≤ 0.05` → `LEFT_ONLY_ZERO_AND_RIGHT_ABSENT`；否则记对应异常。
- R 臂：右线 `|offset_median| ≤ 0.10 m` → `RIGHT_ONLY_ZERO`；
  `offset_median ≤ −0.50 m` → `RIGHT_ONLY_INTRINSIC`；
  其余 → `RIGHT_ONLY_INTERMEDIATE`。
- 组合解释：
  - `LEFT_ONLY_ZERO_AND_RIGHT_ABSENT` + `RIGHT_ONLY_ZERO` +
    B 的右线负偏移 → 支持“两线相互作用/共享边界”机制；
  - `LEFT_ONLY_ZERO_AND_RIGHT_ABSENT` + `RIGHT_ONLY_INTRINSIC` →
    右线偏移是单线自身属性，相互作用假设被否证；
  - 其他组合记 `INCONCLUSIVE`。
- **不新增通过门**：这些是因果诊断标签，不是池资格门；`0.10 m` 与
  `0.50 m` 在看到本轮 live 数据前冻结。

## 3. 场景规格变更（诊断专用）

在 `scripts/m5_controlled_scenes.py` 增加：

```python
"proving_lane_right": {"lines": [("yellow", -1, "right")],
                       "line_width_m": 0.225},
```

与 `proving_lane_left` 完全对称：只生成右线、无铺装、材质/宽度/节点
生成函数不变。只用于诊断，**不进认证/训练池**，不改变 `proving_lane`
或任何正式采集规格。

## 4. live 方法

- 每臂启动全新引擎实例；启动前必须明确读到 BeamNG 进程集合为空，
  否则停止整批；跑完按 `probe.json` 的 `engine_pid` 清理并确认引擎
  集合为空，失败即停止整批。
- 命令与 `m5_proving_capture.capture_cmd` 相同，仅把
  `--scene-type` 换成对应臂；`--mat-white/--mat-yellow` 均保持
  `line_yellow_double`，`--line-convention right_lane`，
  `--edge-margin-m` 取 S1 的 0.8。
- 输出只写
  `logs/m5_seg/proving_diagnostics/p2_live_rightline_20261112/<arm>/`；
  不写 `proving_capture` / `proving_pool`，不改 `capture.json`。
- 每臂超时 900 s；超时按进程树强杀并记 `UNKNOWN`。
- 不使用 `--reclaim`，不触碰历史 attempt。

## 5. 产物

- 预注册：本文件。
- 工具：`scripts/m5_p2_live_check.py --mode rightline`（只读分析 +
  live 编排；不写池）。
- 正式产物：
  `logs/m5_seg/proving_diagnostics/p2_live_rightline_20261112_v1.json`
  （gitignored），含每臂环境/帧数/清理、scan 偏移、phantom 覆盖率、
  组合标签。
- 结果：`T16_P2_LIVE_RIGHTLINE_RESULT_20261112.md`。

## 6. 边界

- 只测 S1/noon_clear 一个站点；不外推到其他站点/天气/TOD。
- 单线场景是**诊断变体**，不是正式采集协议；即使偏移消失，也不能
  直接把单线数据入池——预注册 §2.1 要求双线配对，改协议需另立预注册。
- 不改变 P2 R-5 的离线 UNKNOWN 记录；本实验只提供 live 因果证据，
  是否据此更新 R-5 结论需在结果文档中单独裁决并留出反证条件。
- 不改变残差协议 A/B/C、池状态、默认门禁或模型。
