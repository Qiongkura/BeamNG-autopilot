# 预注册：远场标线候选门改用旋转不变判据

- **ID**：`T16_REALROAD_FARFIELD_GATE_PREREG_20261119`
- **日期**：2026-11-19
- **状态**：**已实现、已运行 → FAIL**（结果见
  `T16_REALROAD_FARFIELD_GATE_RESULT_20261119.md`）
- **上游证据**：`T16_REALROAD_STARTUP_BLOCKER_20261119.md`
- **性质**：单因子后处理修复；**不改模型、不训练、不引入新数据、不碰最终集**

## 1. 问题与假设

真实道路上，T16 的线类概率覆盖到前方 ~18 m，但 `gate_line_candidates`
用**轴对齐 bbox 长宽比 ≥ 2.5** 判"细长笔画"，把斜向的 25–34 m 真线
判成 `blob`。bbox 是旋转相关的，斜线的 bbox 近似正方形。

**假设（单因子）**：把"无 learned 支撑候选"的形状判据从
`bbox_aspect >= 2.5` 换成 **旋转不变** 的组合判据——
`pca_ratio >= 8.0` **且** `polyline_len >= 3.0 m`——可在不新增假候选的前提下，
让真实道路的远场长线通过候选门。

阈值依据（本轮实测，见上游文档 §4）：

| 类别 | PCA `sqrt(λ1/λ2)` | 折线长度 |
| --- | ---: | ---: |
| 25–34 m 真线 | 23.3 / 29.6 / 32.8 | 26.8–33.8 m |
| 远场无支撑 blob | 1.78 / 2.15 / 2.59 | 24.7–25.4 m |
| 1.2 m 碎段 | 3.9–13.9 | 1.2–1.3 m |

`pca_ratio=8.0` 落在 2.59 与 23.3 之间的几何中点附近；
`polyline_len=3.0 m` 落在 1.3 与 26.8 之间。**两个阈值都留有 ≥2× 余量。**

## 2. 实现范围（写死，不得扩大）

- **唯一改动点**：`beamng_autopilot/vision/segmentation.py::gate_line_candidates`
  的 `learned < 0.5` 分支。
- **新判据**：`keep = (pca_ratio >= 8.0 and polyline_len >= 3.0) or bbox_aspect >= 2.5`
  - `pca_ratio`：对 `mk.pixels`（已下采样 ≤36 点）做协方差特征值，
    `sqrt(λmax/λmin)`；点 <3 时视为 1.0（拒绝）。
  - `polyline_len`：`mk.world` 相邻点欧氏距离之和（米），旋转不变。
- **不得改动**：`_sensor_lane_is_centered`、`PLACEMENT_LANE_SRCS`、
  `LANE_BOUNDARY_SPAN_M`、`filter_line_shape` 的默认常量、
  `_LINE_MIN_AREA_PX`、任何模型权重与训练路径。
- **开关**：沿用现有 `BEAMNG_LINE_CAND_GATE`；新判据作为默认行为，
  旧判据保留为 `BEAMNG_LINE_CAND_GATE=legacy` 便于消融。
- **测试**：新增/扩展 `tests/` 内单测，至少覆盖：
  斜向细长笔画（bbox 1:1、PCA 高）保留；方形 blob（PCA 低）删除；
  短碎段（长 1.2 m、PCA 高）删除；`learned>=0.5` 路径行为不变。

## 3. 判据（离线，119 帧，无引擎）

**主终点 E1**：逐帧构造 `pair_lane_markings` 的输入（`sem.meta["markings"]`
= 修复后 `detect_lines` 的输出），统计：

| 指标 | 通过线 | 当前基线 |
| --- | --- | --- |
| E1 至少 1 条 `≥15 m` 候选通过候选门 | **≥ 80% 帧** | **0%**（0 条通过） |
| E2 `pair_lane_markings` 返回 `paired=True` | ≥ 80% 帧 | 0% |
| E3 近场宽度 ∈ [2.5, 6.0] m 且 `|center_lat| ≤ 2.0 m` | ≥ 80% 帧 | — |
| E4 生产判据 `_sensor_lane_is_centered`（`src="sensor"`）返回 True | **≥ 80% 帧** | 0% |

E4 是**反事实调用**：把配对产出的 `LaneFrame` 装进最小 `Namespace`
（`lane_ref/lane_left/lane_right/meta["lane_src_sel"]="sensor"`），
直接调用生产谓词。它代表"融合层若选中 vision，起步门会不会放行"，
**不是完整栈回放**，结论中必须这样标注。
`lidar` 缺省（本场景 `lane_pts=0`，与六次闭环一致）。

## 4. 回归哨兵（任一失败 → 本批判 FAIL，不继续调参）

| ID | 哨兵 | 基线 |
| --- | --- | --- |
| R1 | known_line 3 目录 `marks` 数 | 3 / 3 / 3 不变 |
| R2 | known_line 3 目录 `span_max` | 7.0 / 12.9 / 8.4 m 不变 |
| R3 | 每条**新放行**候选 `on_road_frac` | ≥ 0.5 |
| R4 | 每帧新放行数 | ≤ 基线 +2 |
| R5 | 那两条 PCA≤2.6 的远场候选 | 仍被拒 |

## 5. 判定与失败处理

- **PASS**：E1–E4 全部达标且 R1–R5 全部不变；
  随后只做 **一次** 闭环确认（west，90 s，只放置），
  逐 tick 记录 `paired/src/target`，手动终止。
- **FAIL**：任一主终点未达标。**不得在同一批内改阈值重试**；
  记录数字，回到 `filter_line_shape` / `appearance_gate` 层重新定位。
- **UNKNOWN**：若离线输入无法构造（例如 `detect_lines` 依赖运行期状态），
  报 UNKNOWN，不用近似值充数。

## 6. 明确不做

- 不动 `LANE_BOUNDARY_SPAN_M`（1.5 m）与任何配对门槛。
- 不动 `_sensor_lane_is_centered`（起步安全门）。
- 不新增人工标注，不读最终集，不训练，不晋级模型。
- 不把 118 帧诊断数据写入训练/评测池。
- 任何一步都不允许"为了让 E1 达标"而扩大候选来源集合。
