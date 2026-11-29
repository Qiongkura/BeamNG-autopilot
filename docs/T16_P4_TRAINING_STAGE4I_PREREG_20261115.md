# T16 P4 训练 Stage 4i 预注册：部署域限定（2026-11-15）

> 状态：**预注册，先于任何部署动作。** Stage 4h 三方案全部判负后，
> 按预注册 §2 末条转"部署域限定 + 按地图专家"。本文冻结该路线的
> 判据与边界；**任何实际部署动作需用户单独确认**。

## 1. 现状（已核实）

- `default_model_path()` 当前返回 **None**（`logs/m5_seg/seg_model/`
  不存在）→ 感知链处于 fail-closed 状态，**没有部署模型**；
- 按地图专家机制已存在：`by_map/<map>/best.pt` 优先，缺失回退
  `seg_model/best.pt`，两者都缺则返回 None（不静默回退到研究
  checkpoint）；
- Stage 4g/4h 的结论：proving 模型在 P 站 **+15.3~+25.7 pp**，
  但在原域折净效应 −3.6~−23.4 pp，根因是**标注尺度不重叠**
  （proving 线宽 4–17 px vs 原域 27.5 px）。

## 2. 路线定义（冻结）

**部署域限定** = proving 训练的模型**只**用于 proving 域（P 站），
原域不加载它。两种实现形态：

### 2.1 形态 A：按地图专家（推荐）

- 把 proving 模型放到 `by_map/<P 站地图名>/best.pt`；
- 原域地图无专家 → 回退 `seg_model/best.pt`（当前缺失 → fail-closed，
  即原域感知禁用，与现状一致，**不引入退化**）；
- 优点：零代码改动、机制已存在、可逆（删文件即回退）；
- 前提：P 站采集用的地图名需确认（proving 池 manifest 记录）。

### 2.2 形态 B：显式域开关

- 新增部署侧开关（如 `--seg-domain proving|original`），按域选
  checkpoint；
- 需改 `connector.py` + `segmentation.py`，且引入"人工选域"风险
  （选错即用错模型）；
- 仅在形态 A 的地图名不可区分时采用。

## 3. 判据（冻结）

部署域限定**不是模型晋级**，因此不适用原晋级门（P 折 +5 pp 等）；
它需要满足的是"限定本身正确且不引入退化"：

1. **域识别正确**：P 站地图名与 proving 池采集地图一致（manifest
   核对，逐字比对）；
2. **原域零影响**：原域地图的 `default_model_path()` 结果与部署前
   **完全相同**（当前为 None → 部署后仍为 None）；
3. **P 站生效**：P 站地图下 `default_model_path()` 指向 proving 模型，
   且该模型 sha256 与评测过的 `best.pt` 一致；
4. **可回退**：删除 `by_map/<map>/` 后 `default_model_path()` 恢复
   到部署前结果（实测验证，不是声明）；
5. **不晋级、不改默认模型**：`seg_model/best.pt` 保持缺失（维持
   fail-closed），不因本阶段被创建。

## 4. 明确不做的事

- 不把 proving 模型放成全局默认（`seg_model/best.pt`）——那会让
  原域用上净 −3.6~−23.4 pp 的模型；
- 不声称"解决了跨域泛化"——本路线是**规避**，不是修复；
- 不改任何门限、不改 12 格矩阵判据（该矩阵属晋级流程，本路线
  不进入）；
- 不消费最终集。

## 5. P 站地图名确认（前置，已完成）

`stage4i_map_names.json`（逐站读 `probe.json`）：

| 站 | 地图 |
| --- | --- |
| P / S1–S9 | **`gridmap_v2`**（部分早期 attempt 的 map 字段为 None，是 probe 缺字段，不是另一张图） |

- 全部 proving 站同一张地图 `gridmap_v2`；
- 原域是 `utah_early` / `utah_late` / `east` / `west` / `italy` 等真实地图；
- **形态 A 可行**：`by_map/gridmap_v2/best.pt` 只在该图生效，原域地图
  无专家 → 回退（当前 `seg_model/best.pt` 缺失 → None，fail-closed
  不变）。

### 5.1 必须由用户判断的一点

`gridmap_v2` 是**合成标定网格图**，不是真实道路。把 proving 模型
部署到它上面，实际用途是"在标定/合成场景里跑感知"，而不是真实
道路驾驶。是否值得部署需用户判断——本文只冻结机制与判据，不代替
该判断。

## 6. 产物

- 地图名核对记录：`logs/m5_seg/proving_diagnostics/stage4i_map_names.json`；
- 部署动作（**需用户确认后**）：`by_map/<map>/best.pt`；
- 验证记录：`stage4i_deploy_verify.json`（判据 1–5 逐条实测）；
- 结果文档：`T16_P4_TRAINING_STAGE4I_RESULT_20261115.md`。
