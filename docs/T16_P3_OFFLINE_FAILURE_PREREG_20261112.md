# T16 P3 离线失败分类预注册（2026-11-12）

> 状态：**预注册，先于实现与运行**。范围仅限 40 格 pilot 池现有 1080 帧
> 的拒帧原因分类。不启动 BeamNG，不重采、不重导出、不读写训练池，
> 不改变门禁/阈值/池状态/模型，不训练/评测/晋级。分类是描述性审计，
> 不是数据可用性判决，也不是“补数据”授权。

## 1. 问题

第 4 步 40 格采集的 1080 帧中只有 272 帧入池；fog/rain 格几乎全拒。
现有记录把主因归为低照度下漆色连通域纵向跨度不足，但没有把
**组件不可用、偏移、走廊、覆盖、残差**分开量化，也没有区分
“门禁/实现原因”与“物理可见性原因”。本预注册冻结一套只读分类，
回答：

1. 每个拒帧首先被哪一类门禁拒绝；
2. 各类失败在 clear/rain/fog、TOD、站点上的分布；
3. 多门禁共失败的比例；
4. 组件类失败中，“无组件 / 组件全被厚度拒 / 跨度不足 / 仅右侧
   不可用”各占多少；
5. 当前 manifest 的 kept/rejected 与重新计算的门禁是否一致。

**不**回答“漆是否真的可见”“换阈值能否救回”“是否应补采”；这些
需要 live 或新预注册。

## 2. 数据（冻结）

- 40 格矩阵：S1/S2/S3 各 12 格（4 TOD × 3 天气）+ P 4 格
  （noon_clear、noon_rain、dusk_clear、night_clear）。
- 每格当前 `capture.json.attempt` 指向的 `EVIDENCE_READY` attempt，
  27 帧/格，共 1080 帧。
- 池 manifest：`logs/m5_seg/proving_pool/<site>/<cell>/manifest.json`
  （40 份，仅当前矩阵；不读取 S4–S9 的 v2 池）。
- 生成/门禁参照：`scripts/m5_proving_export.py` 的
  `validate_built_lines`、`geometry_from_built`、
  `label_and_gate_frame`；来源绑定与帧清单重验复用
  `validate_attempt_binding`、`verify_attempt_frames`。
- 不读取、不写入 `proving_pool` 之外的新池；诊断只写
  `logs/m5_seg/proving_diagnostics/`。

## 3. 一致性核对（先于分类）

对 40 格逐帧重新计算 `label_and_gate_frame`：

0. manifest 的 `frames_source.path`、`built_source.path` 必须指向当前
   attempt 的 `probe.frames` / `probe.built.json`，`capture_source.sha256`
   必须等于当前 `capture.json`；任一不符记整格 `manifest_mismatch`，
   该格所有帧分类 UNKNOWN。
1. 帧集合必须与 manifest 的 `frames`（kept）∪ `rejections`（file）
   完全一致；缺帧/多帧记该格 `manifest_mismatch`。
2. 重算 `gate.ok` 必须与 manifest 的 kept/rejected 归属一致。
3. 重算 reasons 的**类别集合**必须与 manifest 记录的类别集合一致
   （类别按 §4 前缀归一；数值只比较类别，不比较四舍五入后的字符串）。
4. 任一不一致：该帧记 `manifest_mismatch`，分类结果记 `UNKNOWN`，
   不静默采用任一侧；该格在汇总中单列，不用来支持结论。
5. 预门禁的 `duplicate` / `pose_repeat` 记录：manifest 有则按
   `redundant` 分类，不要求重算 gate；若 manifest 无而重算拒绝，
   按 mismatch 处理。

一致性核对只证明“manifest 与当前代码/当前帧一致”，不证明
`probe.built.json` 的引擎侧真实性。

## 4. 分类规则（冻结）

### 4.1 失败类别

对每个拒帧，收集以下布尔标志（可多选）：

| 标志 | 触发条件 |
| --- | --- |
| `redundant` | manifest 原因含 `duplicate` 或 `pose_repeat(` |
| `component` | 任一 role 含 `<role>_component_span_or_missing` |
| `offset` | 任一 role 含 `<role>_offset=` |
| `corridor` | 含 `corridor=` |
| `coverage` | 含 `left_coverage=` |
| `residual` | 含 `left_residual_med_m=` 或 `left_residual_max_m=` |
| `other` | 有原因但不属于以上前缀 |

`component` 的子原因（按 role 的 manifest metrics 判定，固定优先级）：

| 子原因 | 判据 |
| --- | --- |
| `no_component` | 左右 `components` 之和为 0 |
| `left_no_component` | 左 `components=0`，右 >0 |
| `left_thickness` | 左 `components>0` 且 `kept=0` |
| `left_span_short` | 左 `kept>0` 且 `span_m < 10.0` |
| `right_only` | 左组件可用（`kept>0` 且 `span_m≥10`），仅右不可用 |
| `component_other` | 其余 component 情况 |

`right_only` 只在 `component` 为真且左侧可用时使用；左右都不可用
按 `no_component`/`left_*` 优先。厚度/跨度阈值直接引用导出器常量
（`COMPONENT_SPAN_MIN_M=10.0` 等），不新增阈值。

### 4.2 主因（每帧只一个）

按固定优先级取第一个命中的标志：

```
redundant > component > offset > corridor > coverage > residual > other
```

主因只用于汇总排序；所有标志另存 `flags`，多门禁共失败不被主因
掩盖。`kept` 帧记为 `kept`，不参与主因统计。

### 4.3 不做的事

- 不把 `component` 自动解释为“物理无漆”：它只表示当前漆掩码/组件
  分配/厚度/跨度门下没有可用组件，可能是低光、雨雾、遮挡、材质或
  实现原因。
- 不把 `residual` 自动解释为几何错误：当前残差是到最近漆像素边缘
  的距离，受线宽/掩码影响；协议仍按 P1 待决。
- 不用分类结果改阈值、重导出、改池状态或训练。

## 5. 汇总（冻结）

输出以下计数，均限定 40 格矩阵：

1. 总帧、kept、rejected；按天气（clear/rain/fog）、TOD、站点、格。
2. 每个失败标志的帧数（可多选）与占拒帧比例。
3. 主因分布（按天气/TOD/站点）。
4. 多门禁共失败：恰 1/2/3/≥4 个标志的拒帧数。
5. `component` 子原因分布。
6. `manifest_mismatch` 帧数与格数；若有，单列。
7. 每格 27 帧的 kept/rejected 与主因摘要。

不计算“可救回帧数”“补采后通过率”等预测值。

## 6. 运行与产物

- 实现：`scripts/m5_p3_failure_classify.py`（只读）。
- 命令：

  ```
  .venv/Scripts/python.exe scripts/m5_p3_failure_classify.py --all
  ```

- 产物：`logs/m5_seg/proving_diagnostics/p3_failure_classify_<timestamp>.json`
  （gitignored），含 schema、脚本 SHA-256、git HEAD、逐帧分类、
  逐格/全局汇总、`manifest_mismatch` 清单。
- 工具拒绝把 `--out` 写进 `proving_pool` 或 `proving_capture`。
- 运行后另写结果文档；不修改任何历史 attempt/manifest。

## 7. 判定

本审计没有“数据通过/不通过”判决，只有：

- `complete=true`：40 格全部处理，manifest 一致性核对完成；
- `manifest_mismatch>0`：一致性核对失败，相关帧分类 UNKNOWN，
  整体结论不得声称“manifest 与代码一致”；
- 分类计数是描述性结果，不是训练资格。

`training_qualified` 保持 false；不因本审计改变。

## 8. 边界

- 只分类现有 40 格 1080 帧，不重采、不补数据。
- 不证明引擎实际渲染对象、真实漆可见性或相机标定。
- 不重算像素/米制协议优劣；不改变 P1 的 A/B/C 待决状态。
- 失败/隔离证据保留；不删除、不覆盖历史记录。
- 不训练、不评测、不消费最终集、不晋级模型。
