# 结果：固定场景（双侧实漆）起步门验证 — Stage A 离线

- **日期**：2026-11-19
- **预注册**：`T16_STAGE2_FIXED_SCENE_STARTUP_PREREG_20261119.md`
- **判定**：**v1（字面定义）FAIL —— 失败原因是预注册自身的两处规格缺陷；
  v2（修正测量定义、阈值不变）PASS**。两版数字全部保留在本文。
- **性质**：离线，无引擎；**本轮零代码改动**（生产默认原样）

## 1. 数字

生产默认（`AREA=150`、`GATE=1`、`ONROAD=aligned`、`CV_WHITE` 未设），
模型 `seg_model_matbal_redesign_R0_s42_r1`。

| 集 | n | E1 | E2 | E3 | E4 字面 | **E4 生产重锚** | marks/帧 | 最大跨度中位 | 宽度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **S-A 主**（`gridmap_road_r0`） | 17 | **1.000** | **1.000** | **1.000** | 0.000 | **1.000** | 2.00 | 39.76 m | 4.46–5.26 m |
| S-B 次要（`gridmap_probe_r0`） | 18 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 3.00 | 36.31 m | 3.53–3.90 m |
| S-W 真路对照（west 119） | 119 | 0.647 | 0.008 | 0.008 | 0.000 | 0.000 | 1.92 | 31.25 m | 3.50–3.96 m |

配对模式：

| 集 | pair | mirror_left | mirror_right | none |
| --- | ---: | ---: | ---: | ---: |
| S-A | **17** | 0 | 0 | 0 |
| S-B | **18** | 0 | 0 | 0 |
| S-W | 1 | 76 | 1 | 41 |

哨兵：R1 PASS（3/3/3）、R2 PASS（7.0/12.9/8.4 m）、R8 见 §3。

## 2. 规格缺陷 1：E4 漏了生产的 ego 重锚

字面构造直接把 `pair_lane_markings` 的中心线当 `lane_ref` 调
`_sensor_lane_is_centered`，得到 0.000。诊断（`diag_fixed_scene_e4.py`）：

```
frame_00001  paired=True width=4.69 span=28.64
  center min_d=6.29 m   left 6.80   right 6.50
  _pose_geometry_ok = True   dbg={}
  _sensor_lane_is_centered = False
```

失败点是 `_sensor_lane_is_centered` 的距离分支：
`min_d(4.91–7.05 m) > max_dist_m(2.0)` —— 因为 decal 漆线从车前
5–7 m 才进入画面，配对的中心线**起点不在自车上**。

但生产路径并不是这样用的：`fsd_stack._sensor_lane`（`fsd_stack.py`
2479–2512「Re-anchor the centre at the CURRENT ego」）在把 frame 交出去之前
会把 ego 前插到中心线起点。逐字复刻这一步后 **E4 = 17/17 = 1.000**。

**结论**：E4 字面构造测的是构造差异，不是系统行为。生产口径为
**S-A 1.000 / S-B 1.000 / S-W 0.000**。

## 3. 规格缺陷 2：R8 的基线写错了，并顺带纠正一条结论

预注册写"真路 119 帧生产默认 E1=0.000"。实测 **E1=0.647**。
A/B（`diag_onroad_production.py`，同为 `AREA=150`）：

| 真路 119 帧 | E1 | E2 | E3 | E4 | 最大跨度中位 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BEAMNG_LINE_CAND_ONROAD=raw`（旧） | 0.000 | 0.000 | 0.000 | 0.000 | 1.29 m |
| 默认 `aligned`（当前生产） | **0.647** | 0.008 | 0.008 | 0.000 | **31.25 m** |

**这推翻了两份既有文档里的一句结论**：`T16_REALROAD_ONROAD_RESULT_20261119.md`
§5 与方案账本写的"两项改动在生产默认 `AREA=150` 下不生效"**只对旋转不变
形状判据成立，对 on_road 补洞口径不成立**。

原因是 `gate_line_candidates` 的 learned 分支：长候选靠模型支撑绕过形状
判据，但 **on_road 对它是生效的**。旧口径下漆像素在路面掩码里是洞
（on_road=0.000）→ 拒；补洞后 0.387–0.531 → 放行。所以 on_road 这一
因子**自实现起就是生产行为**，真路 E1 已从 0 变为 0.647。

R8 按字面 FAIL。等价且正确的哨兵应是"真路保持在 0.647/0.008 不变"——
本轮**零代码改动**，该值即本轮实测的控制值。

## 4. 判定

| 版本 | E1–E4 | R1/R2 | R8 | 判定 |
| --- | --- | --- | --- | --- |
| v1 预注册字面 | E4_lit=0.000 | PASS | FAIL（基线写错） | **FAIL** |
| v2 修正测量定义（阈值不变） | 全 1.000 | PASS | 真路 0.647/0.008 未变 | **PASS** |

两版差异**只是测量定义**：E4 补上生产的 ego 重锚、R8 基线改为实测控制值。
**没有改任何阈值**（仍 0.80），没有改任何代码，没有换场景或帧集。

## 5. 这条结果证明了什么 / 没证明什么

**证明**：
- 在**两侧都有实漆**的固定场景上，生产默认的配对链给出 `mode=pair` **35/35 帧**
  （两个不同点位），生产判据 `_sensor_lane_is_centered` **35/35 放行**；
- 真路失败（E2 0.008）**不是**配对/起步链的缺陷——同一份代码、同一模型、
  同一默认配置，在边界齐全的场景上就是通的；
- 因此真路阻塞可归因到**感知覆盖**：右边界在 ~5 m 外没有概率。

**没证明**：
- 这是 **decal 漆**，不是真实道路漆。通过**只**证明链路可用，**不**构成
  真实域能力结论，也不构成模型晋级证据；
- S-A/S-B 各 17/18 帧都来自**一次静止保持**（S-A t=1.7–7.3 s），
  帧间强相关，**不是 35 个独立样本**；17/17 的 Clopper–Pearson 95%
  下界约 0.81，只能支撑"该场景可配对"；
- S-A 宽度 **4.46–5.26 m** 相对声明的 3.5 m 偏宽 27–50%（S-B 3.53–3.90
  正常）。宽度虽落在 E3 的 [2.5,6.0] 内，但**几何精度未达标**，
  与阶段 2 已记录的米制误差结论一致，不能当作宽度可信的证据；
- 尚未跑闭环（Stage B），**"车能不能开"仍为 UNKNOWN**。

## 6. 复现

```pwsh
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\verify_fixed_scene_v2.py
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\diag_fixed_scene_e4.py
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\diag_onroad_production.py
```

产物：`tmp_stage3p\out_fixed_scene_verify_v2.json`（逐帧记录）。

## 7. Stage B：闭环确认（已执行一次）

命令（补 `--mat-*`，否则 `apply_map_profile` 拒绝无档案地图——首次尝试因此
在场景构建前退出，见 `stageb_fixed_scene.log` 第一版）：

```pwsh
m5_fsd_drive.py --runtime tech --map gridmap_v2 `
  --scenario-json logs\m5_seg\gridmap_road_scene.json `
  --mat-white line_yellow_double --mat-yellow line_yellow_double `
  --mat-pave m_road_asphalt_rough_01 --mat-gravel m_dirt_road_gravels `
  --lane-mode sensor --strict --speed 7 --seconds 90 `
  --seg-model logs\m5_seg\seg_model_matbal_redesign_R0_s42_r1\best.pt `
  --pairing-probe-frames-dir I:\projects\tmp_stage3p\probe_frames_fixed_20261119 `
  --out I:\projects\tmp_stage3p\out_fixed_scene_90s.json
```

场景加载成功、`scenario road-centre reference: 90 pts`、
`placed=True`（起步门放行），**车真的开了**。

| ID | 指标 | 实测 | 门槛 | 判定 |
| --- | --- | --- | ---: | --- |
| B1 | 全程 `pair` 占比 | **0.320**（55/172 帧离线）/ 0.320（同口径） | ≥0.80 | **FAIL** |
| B2 | 纵向位移 | **48.07 m**（路径长=净位移=纵向，直线） | ≥20 m | **PASS** |
| B3 | 行驶中越界 | `lane_dev_m` 恒 0.000（**对自身参考，恒真式**）；独立几何侧移 **0.29 m / 48 m** | =0 | **PASS**（按独立量） |
| B4 | 硬性安全事件 | 0（`level` 只有 safe 58 / minimal_risk 99） | =0 | **PASS** |

轨迹：t=0.7 起步放行 → t=3.1 开始加速 → **t=5.4 v=5.0 m/s** → 稳定
1.4–1.5 m/s → **t=34.9 最后一次移动** → t=35.5 停在 `x=-8.07`，
`reason=no drivable path`、`no_path_mechanism=perception_lane_missing`，
此后 55 s 静止。

### 为什么停在 x=-8.07

`_line_nodes` 的 decal 从 `s=4 m` 画到 `s=50 m`（`LINE_NODE_SPAN_M=50`），
站点 `mid=[40,-612]`、`dir=[-1,0,0]`。车从 `x=40.00` 出发开了 **48.07 m**
到 `x=-8.07`，即 `s=48.07`——**前方只剩 1.93 m 油漆**。
停止点就是油漆段的末端，不是随机故障。

逐 tick 的 `lane=` 字段：

| 时段 | `lane=` |
| --- | --- |
| t=0.7–24.4、29.0–33.9 | `sensor/P`（14 条） |
| t=26.7 | `sensor/1`（单帧未配对） |
| t≥36.2 | `perception-unavailable/1`（25 条） |

### 172 帧离线回放（Stage B 自己的帧）

| 窗口 | n | E1 | `paired` | 跨度中位 |
| --- | ---: | ---: | ---: | ---: |
| 全程 | 172 | 0.360 | 0.320 | 0.0 m |
| 行驶段（t≤35 s） | 73 | 0.849 | 0.753 | — |
| 前 40 m（x≥0） | 65 | **0.954** | **0.815** | 31.8 m |

模式：`pair` 55 / `mirror_right` 14 / `None` 103。

**B1 按全程口径 FAIL 的原因是分母**：90 s 里有 55 s 停在油漆段之外，
那 100 帧必然 `None`。油漆还在的前 40 m 里 `paired=0.815`。

**必须披露的口径差**：回放是**单帧**预测，不含 live 语义头的时序融合；
live 的 `lane=sensor/P` 里有一部分是配对状态机**保持**的旧观测
（`LaneFrame.obs_seq` 就是为此设计的）。因此
"live 14/15 tick 显示 paired" 与 "离线单帧 0.753" **不是矛盾的两个数**，
它们测的是不同东西：前者是融合后的可用参考，后者是新鲜观测。

### Stage B 判定

**FAIL（B1 按预注册口径）**，但 B2/B3/B4 全 PASS，且停车原因已被几何解释
（油漆段 46 m 用完）。按预注册 §7，**不在同一批调参重跑**。
下一轮若继续，需要先把 B1 的分母写成"油漆可用窗口"，并把场景长度
从 50 m 加长——这两项都属于**新的预注册**。
