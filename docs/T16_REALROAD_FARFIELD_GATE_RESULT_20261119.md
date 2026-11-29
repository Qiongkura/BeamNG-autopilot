# 结果：旋转不变候选门（预注册 T16_REALROAD_FARFIELD_GATE_PREREG）

- **日期**：2026-11-19
- **判定**：**FAIL**（E1–E4 全部 0.000）
- **性质**：单因子实现 + 离线验证；**未达主终点，按预注册 §5 不在同批调参重试**

## 1. 实现（已落地，含消融开关与单测）

`beamng_autopilot/vision/segmentation.py`：

| 项 | 内容 |
| --- | --- |
| 新常量 | `_LINE_PCA_RATIO_MIN = 8.0`、`_LINE_POLYLINE_MIN_M = 3.0` |
| 新助手 | `_cand_pca_ratio(pixels)`（旋转不变 `sqrt(λ1/λ2)`）、`_cand_polyline_len(world)` |
| 判据 | 无 learned 支撑候选：`bbox_aspect >= 2.5` **或** (`pca >= 8` 且 `polyline >= 3 m`) |
| 消融 | `BEAMNG_LINE_CAND_GATE=legacy` 恢复 bbox-only；`=0` 关闭整门 |
| 诊断 | 新放行候选的 meta 记录 `pca_ratio` / `polyline_m` |

单测（`tests/test_semantic_line_pipeline.py`）：**16 passed**，新增 4 条——
斜向细长笔画保留、短碎段（1.2 m）仍拒、方形 blob 仍拒、
`legacy` 模式恢复 bbox-only。

## 2. 主终点（119 帧真实道路，新判据默认开启）

| 终点 | 结果 | 门槛 |
| --- | ---: | ---: |
| E1 至少 1 条 ≥15 m 候选通过 | **0.000** | ≥0.80 |
| E2 `pair_lane_markings` paired | **0.000** | ≥0.80 |
| E3 宽度/近带中心合格 | **0.000** | ≥0.80 |
| E4 生产判据 `_sensor_lane_is_centered` | **0.000** | ≥0.80 |

每帧平均 marks = **1.00**，最大跨度中位 = **1.29 m**，新放行 = **0 条/帧**。
与改动前完全一致——**新分支在本批帧上一次都没触发。**

## 3. 为什么没触发：上游还有两道坎

### 3.1 第一道：`filter_line_shape` 在候选门之前就删了远场

默认 `_LINE_MIN_AREA_PX = 150`，远场 1 px 宽细线面积 ~125 px → 整条删除。
只有把 `BEAMNG_LINE_SHAPE_AREA=60` 才出现 6 条候选：

| # | kind | 世界跨度 | pca | 折线 | learned | on_road | 结果 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | solid | 25.4 m | 1.78 | 32.08 | 0.00 | 0.000 | `blob` |
| **1** | **solid** | **26.8 m** | **23.28** | **32.19** | 0.00 | **0.000** | **`off_pavement`** |
| 2 | thin | 24.7 m | 2.59 | 31.84 | 0.00 | 0.000 | `blob` |
| 3 | unknown | 1.2 m | 3.93 | 2.95 | 0.00 | 0.846 | `blob` |
| 4 | unknown | 1.2 m | — | — | 0.68 | 0.162 | KEEP（learned 路径） |
| 5 | unknown | 1.2 m | 10.79 | 2.20 | 0.00 | 0.108 | `blob`（长度不足） |

**候选 #1 已经通过新判据**（pca 23.28、折线 32.19 m），证明旋转不变分支
按设计工作；它被下一个判据 `on_road=0.000` 以 `off_pavement` 丢弃。

### 3.2 第二道：`on_road` 用的是原始路面掩码，而标线像素在路面掩码里是"洞"

逐点测量候选 #1（u=72..133，v=207..345）：

```
u=72 v=232 road=0   u=79 v=246 road=0   u=86 v=260 road=0
u=95 v=274 road=0   u=102 v=288 road=0  u=113 v=301 road=0
```

同一行路面列范围：`v=207 road_u=0..77`、`v=237 road_u=2..97`、
`v=269 road_u=2..157`——**模型把白漆判为非路面**，标线自己的像素
正是路面掩码的洞。这不是远场特例：`constrain_line_to_road` 的 docstring
早就记录了同一现象（"路面掩码在标线处是破洞的"），并在那里用
`fill_interior_holes + dilate(7)` 解决了；**候选门这一步没有沿用同一口径。**

补洞 + 膨胀后重测（4 帧）：

| 长候选 | raw on_road | filled+dil7 |
| --- | ---: | ---: |
| ego 左线（span 26.8–33.8 m） | 0.000 | **0.387 / 0.406 / 0.531 / 0.500** |
| 左远处 thin（span 24.7–25.1 m） | 0.000 | **0.000** |
| 右远处 solid（span 25.4 m） | 0.000 | **0.000** |

**分离极干净**：真候选 ≥0.387，真·路外候选恒 0.000。

### 3.3 2×2 因子（60 帧）确认两个因子是"必要但不充分"

| 格 | AREA | 候选门 | E1 | marks/帧 | 跨度中位 |
| --- | ---: | --- | ---: | ---: | ---: |
| A0G0 | 150 | legacy | 0.000 | 1.00 | 1.29 |
| A0G1 | 150 | 新 | 0.000 | 1.00 | 1.29 |
| A1G0 | 60 | legacy | 0.000 | 1.00 | 1.29 |
| A1G1 | 60 | 新 | 0.000 | 1.00 | 1.29 |

四格同值：A0 格被面积门挡住，A1 格被 on_road 挡住。
**没有交互效应可测——因为第三个因子还没动。**

## 4. 本项证明了什么 / 没证明什么

**证明**：
- 旋转不变判据本身正确：26.8 m 斜向真线通过了 bbox 会拒的形状门；
- 零回归：known_line 3 目录 `marks=3`、`span_max=7.0/12.9/8.4` 全不变；
- 零新增假候选（新放行 0 条）。

**没证明**：任何"闭环能起步"的结论。E1–E4 全 0。

## 5. 按预注册的处理

预注册 §5 明确：**FAIL 不得在同一批内改阈值重试**。
本项不调 `_LINE_PCA_RATIO_MIN` / `_LINE_POLYLINE_MIN_M` / 面积门 / on_road 门。
下一因子另立预注册：`T16_REALROAD_ONROAD_PREREG_20261119.md`
（把 `on_road` 对齐到 `constrain_line_to_road` 的补洞+膨胀口径）。

## 6. 代码与纪律状态

- 改动文件：`beamng_autopilot/vision/segmentation.py`（一个模块）、
  `tests/test_semantic_line_pipeline.py`（同模块测试）。
- 债务棘轮：待跑（结果附在本轮回复）。
- 未提交、未推送；未动模型/训练/数据；未读最终集。
- 119 帧诊断数据仍在 `tmp_stage3p/probe_frames_west_20261119/`，未进池。
