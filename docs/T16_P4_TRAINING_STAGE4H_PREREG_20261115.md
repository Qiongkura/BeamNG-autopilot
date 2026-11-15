# T16 P4 训练 Stage 4h 预注册：线宽尺度不匹配的编码器侧隔离（2026-11-15）

> 状态：**预注册，先于任何 Stage 4h 训练。** Stage 4g 判负后，只读
> 诊断（§1）把唯一有明确机制的失败项（B 折过检）定位到**线宽标签
> 尺度不匹配**，而不是外观域冲突。本文冻结修复方案与判据；门与
> 阈值全部不变（净效应 ≥ −0.5 pp、P 门 ≥ +5 pp、两 seed 同向）。

## 1. 诊断证据（只读，已完成）

`logs/m5_seg/proving_diagnostics/stage4h_proving_overdetect_diag.json`：

| 量 | proving 池 | utah_late 留出（B 折） |
| --- | ---: | ---: |
| 线宽中位（行游程，px） | **12.0** | **27.5** |
| 线宽均值（px） | 10.59 | 26.89 |

- 锚定臂在 P 折留出上：noon_clear precision 0.8758 / recall **0.9998**、
  night_clear precision 0.7021 / recall **0.9973**；
- 预测线像素 / 真值线像素 = **1.143**（noon）/ **1.427**（night）
  → proving 侧目标本身偏"宽/多"，模型在该域被训练成"多画"；
- B 折（utah_late，宽线 27.5 px）上锚定臂 precision 0.852 → 0.822、
  recall 持平、预测像素增多 → **宽线域上画得更宽**，即把 proving 的
  "画宽"先验外溢到宽线域。

结论：B 折回归的机制是**线宽尺度先验外溢**，不是外观/材质域冲突。
这决定了修复方向：需要把 proving 的尺度先验**隔离**在编码器的一部分，
而不是靠调比例（Stage 4e 已证明无效）或只锚 BN（Stage 4f/4g 已证明
不充分）。

## 2. 修复方案（冻结，三选一，按成本排序）

### 2.1 方案 A（首选）：proving 侧低秩适配器（LoRA-style adapter）

- 在编码器每个 block 的 3×3 卷积旁并联一个低秩支路
  （`Conv2d(cin, r, 1) → Conv2d(r, cout, 3, padding=1)`，r=4），
  初始化为零（零初始化 ⇒ 训练开始时**逐位等价**于原模型）；
- 训练时：原权重与适配器都更新，但适配器**只在 proving 帧上启用**
  （原池帧走 `adapter_scale=0`），推理时按部署域选择；
- 参数量：实测 **+8960（+1.07%）**——预注册初稿写"约 +0.3%"是
  估算错误，实现后按实测更正（旁路挂在 e1/e2/e3 的**输出**通道上，
  e3 的 128 通道使占比高于初估）。
- 实现：`beamng_autopilot/vision/segmentation.py` 加 `SegUNet(adapters=True)`
  + `set_adapter_scale()`；`m5_train_seg.py` 加 `--proving-adapters`
  （默认关闭）与按域切换。

### 2.2 方案 B：编码器分层学习率

- 编码器（e1/e2/e3/mid）lr × 0.1，解码器与 head 保持 1e-3；
- 实现成本最低（`param_groups`），但不隔离尺度先验——只是让编码器
  少动，可能同时削弱 P 增益。

### 2.3 方案 C：proving 子集筛选

- 只保留线宽接近原域的 proving 帧（如 12–18 px 带），丢弃极宽/极窄；
- 会减少 proving 数据量，可能削弱 P 增益；且属"改数据"而非"改架构"。

**筛选顺序（冻结）**：先试 A（机制最对口、零初始化保证默认行为不变）；
A 若在 B 折仍不过 → 试 B；B 也不过 → 试 C；三者都不过 → 路线判负，
转"部署域限定 + 按地图专家"（已有 `by_map/<map>/best.pt` 机制）。

## 3. 筛选判据（冻结，与 Stage 4g 完全一致）

对 fold **B**（唯一稳定失败折）× seed **42**：

1. **净原域效应**：`IoU(臂) − IoU(同折对照臂) ≥ −0.5 pp`；
2. **P 折门**：`P IoU ≥ 0.3974`；
3. 两者同时满足 → 该方案为候选；否则按 §2 顺序换下一方案。

## 4. 全折验证（冻结，仅对胜出方案）

- 胜出方案跑 fold A/B/C/W × seed 42/43（8 臂）+ P 折；
- 判据与 Stage 4g §2 完全相同：每折每 seed 净效应 ≥ −0.5 pp、
  P 门 ≥ +5 pp、两 seed 同向；
- 全过 → 12 格条件矩阵（判据不变）→ 晋级建议（**需用户单独确认**）
  → D1–D4；
- 任一不过 → 如实记录，不晋级。

## 5. A 折 seed 方差的处理（冻结）

A 折两 seed 净效应 +0.5 / −5.5 pp，对照臂两 seed 差 5.8 pp。本轮：

- **不**通过"取较优 seed"或"放宽门槛"处理；
- 先按 §4 用 8 臂结果如实判定；若 A 折仍反向，则记录为
  "该折净效应在噪声量级内不可分辨"，并在晋级建议中明确标注
  A 折不可作为判据依据（而不是声称它通过）；
- 降方差（更多 seed）留作后续独立预注册，不与本轮混做。

## 6. 实现边界

- 方案 A 需改 `beamng_autopilot/vision/segmentation.py`（模型）与
  `scripts/m5_train_seg.py`（训练开关），**两个模块 → 两个提交**；
- 默认关闭时逐位等价于现行行为（零初始化 + `adapters=False`），
  由回归测试守护（同 seed 同数据两次前向逐位相同、旧 checkpoint
  可加载）；
- 输出目录 `seg_model_t16v2_s4h_*`；只写 `logs/m5_seg/` 与
  `proving_diagnostics/`；
- 不动运行时产物、不重导出历史证据、不消费最终集。

## 7. 产物

- 实现：`beamng_autopilot/vision/segmentation.py` +
  `scripts/m5_train_seg.py`（各自单独提交）+ 单元测试；
- 筛选与全折评测 JSON：`stage4h_*.json`；
- 结果文档：`T16_P4_TRAINING_STAGE4H_RESULT_20261115.md`。
