# 预注册：候选门 on_road 对齐到补洞路面口径

- **ID**：`T16_REALROAD_ONROAD_PREREG_20261119`
- **日期**：2026-11-19
- **状态**：已实现、已运行 → **FAIL（E1 0.647 < 0.80）**，
  结果见 `T16_REALROAD_ONROAD_RESULT_20261119.md`
- **上游**：`T16_REALROAD_FARFIELD_GATE_RESULT_20261119.md`（前两因子已测定为必要前置）

## 1. 问题与假设

`gate_line_candidates` 用**原始**路面掩码逐像素判 on_road。但模型把白漆
判为非路面，标线自己的像素在路面掩码里就是洞——同一现象
`constrain_line_to_road` 已用 `fill_interior_holes + dilate(7)` 解决，
候选门没有沿用。

**假设（单因子）**：把 on_road 改为在 `fill_interior_holes + dilate(7)` 后的
路面掩码上计算，keep 阈值 **0.35**，可放行真实远场车道线而不放行路外候选。

实测依据（4 帧，AREA=60 + 新形状判据下）：

| 候选 | raw | filled+dil7 |
| --- | ---: | ---: |
| ego 左侧长线（26.8–33.8 m） | 0.000 | **0.387 / 0.406 / 0.531 / 0.500** |
| 左远 thin（24.7–25.1 m） | 0.000 | **0.000** |
| 右远 solid（25.4 m） | 0.000 | **0.000** |

0.35 落在 0.000 与 0.387 之间，两侧余量 ≥0.35。

## 2. 实现范围

- **唯一新增改动点**：`gate_line_candidates` 里 on_road 的**掩码来源**，
  新增开关 `BEAMNG_LINE_CAND_ONROAD`（默认 `aligned`，`raw` = 旧口径消融）。
- 补洞/膨胀参数与 `constrain_line_to_road` 完全一致：`fill_interior_holes`
  + `cv2.MORPH_RECT (7,7)`；若补洞后路面仍低于
  `LINE_ROAD_MIN_MASK_FRAC`，按"无证据"处理（on_road=None，不拒）。
- **不改**：keep 阈值 0.35 只作用于 unlearned 候选；learned 路径不变；
  形状判据、面积门、`_sensor_lane_is_centered` 均不动。
- **本轮实验条件**（非变量）：
  `BEAMNG_LINE_SHAPE_AREA=60` + 已实现的旋转不变形状判据。
  二者已分别测定为必要前置（见上游 §3）。
- 单测：补洞后的路面应接受"漆洞里的线"；真·路外仍拒；`raw` 模式恢复旧行为。

## 3. 判据（119 帧）

| 终点 | 定义 | 门槛 |
| --- | --- | ---: |
| E1 | ≥1 条世界跨度 ≥15 m 的候选通过 | ≥0.80 |
| E2 | `pair_lane_markings` 返回 `paired=True` | ≥0.80 |
| E3 | 宽度 ∈[2.5,6.0] m 且近带 `|center_lat| ≤2.0 m` | ≥0.80 |
| E4 | 生产判据 `_sensor_lane_is_centered`（src=sensor） | ≥0.80 |

## 4. 回归哨兵

| ID | 哨兵 | 基线 |
| --- | --- | --- |
| R1/R2 | known_line 3 目录 marks/span_max | 3/3/3，7.0/12.9/8.4 m |
| R6 | filled+dil7 < 0.35 的长候选 | 仍被拒（实测 0.000 两条） |
| R7 | 新放行候选的 filled+dil7 | ≥ 0.35 |

## 5. 判定

- **PASS**：E1–E4 全 ≥0.80 且哨兵不变 → 只做**一次**闭环确认（west 90 s 放置）。
- **FAIL**：任一未达标 → 记录数字，定位下一段（预期下一个可能阻塞：
  `pair_lane_markings` 需要两侧边界，单侧只能走 mirror 分支），**不再同批调参**。
- **部分通过**（E1 达标、E2 未达标）同样记 FAIL，但结论写明"感知已到达配对层"。

## 6. 明确不做

- 不动 `LANE_BOUNDARY_SPAN_M`、`perspective_angle` 等配对门。
- 不动 `_sensor_lane_is_centered` / `lane_paired` 起步门。
- 不训练、不新增标注、不读最终集、不把诊断帧写入任何池。
