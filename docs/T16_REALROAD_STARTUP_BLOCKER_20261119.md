# 真实道路闭环起步被阻塞的后处理根因（2026-11-19）

> **性质**：**失败记录 + 代码级根因定位**。失败证据按纪律保留，不美化。
>
> **结论：问题不在模型、不在门槛数值、也不在"跑得不够久"。**
> T16 的线类概率在真实道路上覆盖到前方 **~18 m**（v=250，prob 0.99），
> 但最终 `line` 掩码只剩 **3.8–6.4 m**；远场被后处理的三道筛子依次删除，
> 最后 `gate_line_candidates` 用**轴对齐 bbox 长宽比**把两条
> **25–34 m 的真线判成 `blob`**（斜向细长笔画的 bbox 近似正方形）。
> 闭环因此永远拿不到 `LaneFrame`，起步判据在 `src=perception-unavailable`
> 第一行就返回 False，六跑 161 个 tick `lane_paired` 全为 0。

## 1. 三组实验与证据

### 1.1 闭环内具名拒绝原因（`--pairing-probe-out`）

`m5_fsd_drive.py --map west_coast_usa --seconds 60`
（`out_t16_west_drops.log`，15 条诊断行）：

| 模式 | 次数 | 含义 |
| --- | ---: | --- |
| `mk=1 drops=dashed:span:1` | 11 | 唯一一条标线是虚线碎段，`span` 未过 1.5 m |
| `mk=1 drops=dashed:align:1` | 2 | 局部方向与车头 cos < 0.65 |
| `mk=1 drops=thin:align:1` | 1 | 同上（thin） |
| `mk=2 drops=[]` | 1 | 两条候选进入配对，`pair_rejects={'perspective_angle': 1}` |

配对探针（`pairing_probe_west_20261119.jsonl`，**130 tick**）：

| 量 | 结果 |
| --- | --- |
| `pair.mode` | **`none` 130/130** |
| `marking_count` | 2 → 128 tick，1 → 2 tick |
| `collect_drops` | `dashed:span` 107，`thin:span` 93，`thin:align` 41，`dashed:align` 17 |
| 被拒 span 中位/最大 | dashed **1.34 / 1.44 m**；thin **1.12 / 1.38 m** |
| 通过候选 `cands` | **0 条（130/130 tick）** |

**没有任何一条标线超过 1.5 m 的边界跨度门槛**——不是偶发，是全量。

### 1.2 真实道路帧离线回放（119 帧，`--pairing-probe-frames-dir`）

保存 119 帧 536×403 的 live 帧 + 位姿 + 相机模型（仅诊断，**不进训练池**）。
离线重跑 `Segmenter.detect_lines`：

| 量 | frame_1 | frame_2 | frame_3 | frame_4 |
| --- | ---: | ---: | ---: | ---: |
| `line_px` | 514 | 435 | 495 | 521 |
| 掩码行范围 | 291..399 | 291..398 | 291..399 | 291..399 |
| 行内像素 中位 | 6 | 6 | 6 | 6 |
| 行内像素 最大 | 14 | 13 | 14 | 15 |
| marking 跨度 | 1.24 m | 1.27 m | 1.32 m | 1.29 m |
| marking 像素行 | 289..324 | 289..322 | 289..324 | 289..323 |

**掩码只有底部 108 行**（403 行中的 27%）。按 `_back_project_many` 换算
（cam `cx=268.0 cy=201.5 fx=316.3`）：

| 图像行 | 前方距离 |
| --- | ---: |
| 399 | 3.8 m |
| 360 | 4.4 m |
| 320 | 5.3 m |
| **291（掩码起点）** | **6.4 m** |
| 290 | 6.4 m |
| 250 | 9.8 m |
| 220 | 18.3 m |

**可用标线只有 3.8–6.4 m，共 2.6 m 路面。**

### 1.3 概率剖面：模型信号在，掩码把它丢了

`predict_with_probs` 的 `maps.line` 逐行统计：

| 量 | frame_1 | frame_2 | frame_3 |
| --- | ---: | ---: | ---: |
| `prob>=0.5` 行范围 | 193..402（210 行） | 193..402（210） | 194..402（209） |
| `prob>=0.8` 行范围 | 196..402（207） | 196..402（207） | 197..402（206） |
| **高概率但被掩码丢掉的行数** | **142** | **148** | **140** |

v=220–290（**6.4–18.3 m**）逐行 `max prob = 0.991–0.997`，
最终掩码在这些行上是 **0 px**。**不是模型没信号，是后处理删了。**

## 2. 根因链：四道筛子依次删远场

逐级回放（frame_1，默认参数）：

| 步骤 | 像素 | 行范围 |
| --- | ---: | --- |
| 0 raw argmax | 10,705 | 193..402 |
| 1 morph_close | 10,732 | 193..402 |
| 2 temporal_gate | 10,732 | 193..402 |
| 3 constrain_line_to_road | 1,532 | 193..400 |
| **4 filter_line_shape** | **1,392** | **291..400** ← 远场整条删除 |
| 5 appearance_gate | 158 | 292..353 |
| 7 predict（final） | 514 | 291..399 |

三道筛子的规则与失效方式：

1. **`filter_line_shape`**（`segmentation.py:185`）：
   `area >= 150` 或 `(long>=20 & short>=2 & long>=2.5*short)`。
   远场线在 536×403 下只有 **1 px 宽**（`short_side=1`），
   面积约 125 px（`<150`）→ **两条判据同时失败**。
2. **`appearance_gate_line`**：即使面积门槛放低让远场进掩码，
   这一步仍删掉 82%（1517 → 272 px）。远场漆线在透视下与沥青混色，
   绝对亮度对比不足。
3. **`gate_line_candidates`**（`segmentation.py:628`）：
   `learned_frac < 0.5` 的候选（即主要来自 classic-CV 臂）必须
   `bbox_aspect >= 2.5`，否则记 `blob` 丢弃。**轴对齐 bbox 对斜线失效**：
   一条 27 m 的斜向细线，bbox 可能是 69×138（aspect 2.00）→ 判 blob。

**第三道是可复现的代码缺陷**（旋转相关的形状判据被当成旋转不变的"细长度"用）。

## 3. 单因子验证：只调 `BEAMNG_LINE_SHAPE_AREA`

现有研究开关，无代码改动，`BEAMNG_LINE_SHAPE_AREA` 150→60→30→15：

| 设置 | 真实道路掩码 | marking |
| --- | --- | --- |
| 150（默认） | 435–521 px，行 **291..399** | 1 条，1.2–1.3 m |
| 60 | 563–665 px，行 **193..399** | 1 条，1.2–1.3 m |
| 30 | 同 60 | 同 60 |
| 15 | 同 60 | 同 60 |

known_line 合成帧回归哨兵（3 目录，设置全不变）：
`761 / 945 / 812 px`，`marks=3`，`span_max=7.0 / 12.9 / 8.4 m`。

**掩码层恢复了远场（行范围 291→193），但 marking 仍是 1 条 1.3 m**——
说明后面还有第二、第三道坎。`AREA=60` 下 `_mask_to_markings` 实际产出：

| # | kind | 世界跨度 | bbox aspect | PCA 长细比 | learned | lat | gate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | solid | **25.4 m** | 1.11 | 1.78 | 0.00 | −7.98 | DROP blob |
| 1 | solid | **26.8 m** | 2.00 | **23.28** | 0.00 | +3.25 | DROP blob |
| 2 | thin | 24.7 m | 1.53 | 2.59 | 0.00 | −10.30 | DROP blob |
| 3 | unknown | 1.2 m | 1.06 | 3.93 | 0.00 | +2.04 | DROP blob |
| 4 | unknown | 1.2 m | 1.22 | 4.56 | 0.68 | +1.09 | **KEEP** |
| 5 | unknown | 1.2 m | 1.14 | 10.79 | 0.00 | +0.18 | DROP blob |

`gate_line_candidates`：`kept=1, dropped={'blob': 5}`。

**两条 25–27 m、lat +3.0 m 附近的真线被 bbox 判据删掉，
留下的偏偏是 1.2 m 碎段。**

## 4. 旋转不变判据的可分性（预注册依据）

对每条候选的像素点云做 PCA（旋转不变），`sqrt(λ1/λ2)`：

| 类别 | PCA 长细比 | 折线长度 |
| --- | ---: | ---: |
| 25–34 m 真线（#1，lat +3.0） | **23.3 / 29.6 / 32.8** | 26.8–33.8 m |
| 远场无支撑 blob（#0/#2） | 1.78 / 2.15 / 2.59 | 24.7–25.4 m |
| 1.2 m 碎段（#3/#5） | 3.9–13.9 | 1.2–1.3 m |

**分离很干净**：真线 PCA ≥23，伪 blob ≤2.6，碎段长度 ≤1.3 m。
因此"PCA≥8 且折线长度≥3 m"能同时放行真线、拒绝另两类——
阈值不是猜的，见预注册
`T16_REALROAD_FARFIELD_GATE_PREREG_20261119.md`。

## 5. 口径与不确定性（如实）

- **逐级回放的第 5 步与最终 `predict` 像素数不一致**（158 vs 514）：
  我的复现用 `gate_mode="stripped"`，生产路径的 `line_gate_road`
  可能不同。**行范围结论不依赖这个复现**——它由 §3 的 `AREA` 扫描
  （291→193）独立确认。
- **单一出生点**：118 帧全部来自同一次放置（车未移动），
  只证明该出生点的可视标线范围，不是全图统计。
- **无真值**：本项不声称"被删的两条就是本车道边界"。
  lat +3.0 m 与 `plc target` 的 `line_lat=1.13` 不在同一位置，
  哪条是自车边界需要后续自洽判据（见预注册 §3），不靠肉眼断言。
- **不改代码行为**：本轮只加诊断打印（`fsd_drive.py::_print_placement_diag`
  四个字段）+ 只读脚本；六次运行均手动 `taskkill /T /F`，BeamNG 归零。

## 6. 本轮明确不做什么

- **不放宽起步门**（`_sensor_lane_is_centered` / `lane_paired`）：
  它与本缺陷无关，是最后一道正确拦截。
- **不为了分数调 `LANE_BOUNDARY_SPAN_M`（1.5 m）**：
  缺陷在提取与候选门，不在配对门槛；碎段即使放行也组不成边界。
- **不把 118 帧诊断数据写进训练池或评测池**。
- **不声称闭环可用**：目前仍是一步未动。

## 7. 产物与复现

- 日志：`out_t16_west_drops.log`、`out_t16_west_probe.log`、
  `pairing_probe_west_20261119.jsonl`、`pairing_probe_west_frames_20261119.jsonl`
- 帧（诊断，不进池）：`probe_frames_west_20261119/`（119 帧）
- 只读脚本：`analyze_pairing_probe.py`、`replay_realroad_marks.py`、
  `diag_components_realroad.py`、`diag_prob_profile.py`、
  `diag_postprocess_stages.py`、`diag_shape_area_sweep.py`、
  `diag_extractor_stage.py`、`diag_candidate_elongation.py`、
  `diag_row_to_distance.py`

```pwsh
# 采集（需 BeamNG；只放置不驾驶，手动 taskkill）
.\.venv\Scripts\python.exe scripts\m5_fsd_drive.py --runtime tech `
    --map west_coast_usa --speed 7 --seconds 60 `
    --seg-model logs\m5_seg\seg_model_matbal_redesign_R0_s42_r1\best.pt `
    --pairing-probe-out I:\projects\tmp_stage3p\pairing_probe_west_frames_20261119.jsonl `
    --pairing-probe-frames-dir I:\projects\tmp_stage3p\probe_frames_west_20261119

# 离线（无引擎）
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\diag_prob_profile.py `
    --frames-dir I:\projects\tmp_stage3p\probe_frames_west_20261119 `
    --model logs\m5_seg\seg_model_matbal_redesign_R0_s42_r1\best.pt
```
