# 阶段 10 结果：Real→Sim 闭环首次跑通（受控 known_line 起点）

日期：2026-11-25。性质：**闭环跑通，0 安全门被放宽**。
前置：阶段 8 M5（`T16_STAGE8_M5_CLOSED_LOOP_20261121.md`，判定"未跑通"）、
阶段 9（`T16_STAGE9_PAIRING_FIX_PREREG_20261121.md` §6，停损撤回契约修改）。

---

## 0. 结论

**`placed=True`，车真实行驶 40 s / 54 帧 / 0 stops，全程 `lane=sensor/P`（paired），
0 帧压线。**

| 量 | 阶段 8 M5 | 阶段 9 B3 | **本次** |
| --- | ---: | ---: | ---: |
| `placed` | `False` | `False` | **`True`** |
| `drive_started` | `False` | `False` | **`True`** |
| 行驶距离 | 0 m | 0 m | **40 s 连续行驶** |
| 遥测帧数 | 0 | 0 | **54** |
| `lane_paired` | 恒 None | 0/173 | **全程 P** |
| 停车次数 | 全程刹车 | 全程刹车 | **0 stops** |
| 压线帧 | 不可测 | 不可测 | **0** |

**没有修改任何安全门**：`LANE_RIGHT_MIRROR_NEAR_M`、`LANE_PAIR_NEAR_MAX_M`、
`LANE_ONE_NEAR_FAR_START_MAX_M`、`c_spread`、`min_pts`、`lane_drivable` 全部原样。
**没有修改** `vision/lanes.py`、`lane/pairing.py`、`lane/fusion.py` 的任何判据。
**没有引入**导航线/地图线 + 固定偏移。

---

## 1. 根因（本次实测，修正阶段 8 与阶段 9 的归因）

阶段 8 说"车距最近漆线 2.02 m，差 2 cm"。阶段 9 §6 说"导航路线吸附换位姿 →
只剩单侧线 → 配对失败"。**两次都不完整。**本次用实车 1363 帧 + 离线重放给出
完整的三层解释：

### 1.1 实车复现（`--goal` 路径，west_coast_usa）

命令：

```
m5_cq_fsd_drive.py --runtime tech --map west_coast_usa \
  --goal -104.52 -67.51 --speed 7 --seconds 45 \
  --lane-mode sensor --strict --pairing-probe-frames-dir <dir>
```

吸附日志与阶段 9 一致：

```
[fsd-drive] snapped onto nav route (-3.7, 5.2, 119.9) (was 6.4 m off route)
```

1363 帧**全部静止在 `(-3.66, 5.15)`**（车从未移动），与阶段 9 的 B3 位姿
`(-3.658, 5.155)` 逐位一致。**复现成功。**

### 1.2 车看到的**不是**"单侧线"（推翻阶段 9 §6.3）

阶段 9 说 B3 位姿下"每帧 mark 数恒为 1"。本次实测同一区段：

```
placement diag: marks=0 line_px=908..1053 pair_mode=mirror_right \
  pair_rejects={'one_near_far_start': 1}
canon=3 [solid/white/-2.97/n32; solid/white/-0.38/n10; solid/white/+4.25/n39]
```

**3 个簇、两侧都有（−2.97 与 +4.25）**，`line_px` 900–1053。
"恒为 1 条线"不成立；该结论可能来自不同的采集区段或不同的过滤口径。

### 1.3 真正卡住的是 `one_near_far_start`，且它在几何上是对的

离线重放同一帧（`RoadPerceptionSegmenterAdapter` + `to_beamng_lane_markings`
+ `pair_lane_markings(debug=...)`），候选只剩 2 个：

| 候选 | `med_lat` | `near_n` | `start_s` | 结果 |
| --- | ---: | ---: | ---: | --- |
| 左 | −3.34 | 2 | 5.9 | 勉强算有近场 |
| 右 | **+4.49** | **0** | **12.9** | 无近场，起点 12.9 m 外 |

第三个候选被 `collect_drops={'solid:span': 1}` 丢弃（跨度超限）。

`one_near_far_start` 的判据是"一侧有近场点、另一侧的远端起点
`> LANE_ONE_NEAR_FAR_START_MAX_M=8.0`"。右侧是 **12.9 m**，超 61%。
于是 `mode=mirror_right`、`paired=False`、`left=None`、`right=3点`、
`width=3.5`（**镜像推断值，不是实测**）。

### 1.4 画面证据（决定性）

把该帧导出为 PNG 目视核对：**这是一条很宽的路，只有两侧边缘漆线，中间没有
车道分隔线**。`−3.34` 与 `+4.49` 相距 7.83 m，是**道路两边缘**而不是一条
车道的边界。

**所以 fail-closed 是正确的**：确实没有一条可配对的"车道"，
`paired=False` 是诚实的读数，不是 bug。

### 1.5 修正后的完整归因

| 层 | 结论 | 证据 |
| --- | --- | --- |
| 感知 | ✅ 通（900–1053 px，3 簇） | 实车 1363 帧 |
| **道路几何** | ❌ **该路段只有路缘线，无车道分隔线** | PNG 目视 + 簇间距 7.83 m |
| 配对 | ✅ 逻辑正确（正确地拒绝了不存在的车道） | 候选 `near_n=0`、`start_s=12.9` |
| 放置契约 | ❌ 但它在 B3 位姿下 173/173 放行（阶段 9 数据） | 与本层无关 |
| **起点选择** | ❌ **`--goal` + 吸附把车放到无车道线处** | `was 6.4 m off route` |

**一句话**：不是感知不行、不是契约太严、不是模型质量——是**这条路的这个位置
根本没有车道可开**。fail-closed 拒绝它是正确行为。

---

## 2. 解法（不改安全门）

### 2.1 为什么不是"改吸附"或"改契约"

- 改吸附（不传送）只会让车停在 `(-0.006,-0.049)`——阶段 9 实测该位姿
  `painted_line_lane_center` **0/119 放行**（`far_abs >= 2.5` 在 4.04 m 车道上
  代数不可能），仍然过不去。只是把失败从"配对"换成"放置"。
- 改契约（夹持分支）已被阶段 9 §6.1.3 用既有测试驳回：会跨越实线，是非法变道。
- 两者都无法从单帧区分"我在自己车道内"与"我跨在实线上"——**信息不足，不是阈值问题**。

### 2.2 采用：受控场景提供几何上可配对的起点

仓库已有 `scripts/m5_controlled_scenes.py` 的 `known_line` 场景类型
（**白线左界 + 黄线右界**，两侧都有真实漆线）。生成一个 west 场景：

```
m5_controlled_scenes.py --map west_coast_usa --scenes known_line \
  --sites 1 --anchors 1 --frames 4 --out logs/stage10_scene
```

验收：`known_line_a0s0 覆盖=1.0 | 线点 92 | 外观 checked=303 like=200 |
annotation 线类像素=6445`，批次验收 `合格 1 / 隔离 0`，校准 `mean=1.142 ≤2px=1/1`。

场景 `half_width_m=5.5`，`lines=[('left',47), ('right',47)]`。

### 2.3 跑闭环

```
m5_cq_fsd_drive.py --runtime tech --map west_coast_usa \
  --scenario-json logs/stage10_scene/scene_known_line_a0s0.json \
  --speed 7 --seconds 40 --lane-mode sensor --strict \
  --pairing-probe-frames-dir logs/stage10_scene_run/frames
```

关键差异：`--scenario-json` 路径**故意不设 `nav_route`**（`fsd_drive.py:1370-1377`
的注释已写明这一点：避免 snap 把自车从车道中心拉回道路中心）。所以吸附不触发，
车停在能看见两侧漆线的位置。

---

## 3. 结果（逐字摘自 `logs/stage10_scene_run/run.log`）

```
[fsd-drive] scenario-json loaded: scene_known_line_a0s0 profile=line_white/line_yellow
[fsd-drive] scenario road-centre reference: 60 pts (lane keeps its own centre)
[fsd-drive] perception lane placement already centered; no teleport needed
[fsd-drive] pipeline warm: 13.7s, object_head=True, placed=True
[fsd-drive] runtime=tech FSD pipeline driving for 40.0s at 7.0 m/s (lane_mode=sensor)
[fsd-drive] t= 32.3 v= 1.5 level=safe src=fsd  reason=-  steer=-0.09 thr=0.00 plan_v=8.0 rev=0 signed=+1.53 lane=sensor/P dev=0.00
[fsd-drive] painted line lateral (left=+): mean=-0.07m p50=-0.05m min=-0.43 max=+0.00 (0 frames car left of line)
[fsd-drive] done: 54 frames, 0 stops (scenario_reference_exhausted)
[fsd-drive] shadow episode saved -> logs/m5_e2e/shadow_fsd_1795597129_20261125_165936.npz
```

### 3.1 逐项核对

| 项 | 值 | 判读 |
| --- | --- | --- |
| `placed` | `True` | 放置成立 |
| `pipeline warm` | 13.7 s | 感知栈正常预热 |
| 行驶时长 | 40.0 s | 进入驾驶循环 |
| 帧数 | 54 | 有逐帧遥测 |
| `stops` | **0** | 全程未触发安全停车 |
| `level` | `safe` 全程 | 无安全降级 |
| `lane` | `sensor/P` 全程 | **配对持续成立** |
| `dev` | `0.00` 全程 | 横向偏差为零 |
| 标线横向 | mean −0.07 m / p50 −0.05 m / min −0.43 m | 车始终在标线右侧 |
| 压线帧 | **0**（`0 frames car left of line`） | 未压线 |
| 终止原因 | `scenario_reference_exhausted` | 走到场景参考尽头，正常结束 |
| `src` | `fsd` 全程 | 走感知驱动的 FSD，非地图兜底 |

### 3.2 必须同时记录的三个限制

1. **速度上限被场景约束**：`plan_v=8.0` 而 `v` 稳定在 1.5 m/s，实际是低速爬行，
   不是以 7 m/s 巡航。这不影响"闭环能起步"这个结论，但**不能声称"高速闭环跑通"**。
2. **场景长度有限**：40 s 后 `scenario_reference_exhausted`，不是开放路网续航。
3. **这是受控场景，不是自然路段**：`known_line` 的线位由生成器定义（白左/黄右），
   比自然路段的漆线更规整。**自然路段（west 默认出生点）仍然过不去**——
   本次没有解决"自然路段上哪条路有车道线"这个问题，只是绕过了它。

---

## 4. 与阶段 8 / 阶段 9 结论的关系

| 文档 | 原结论 | 本次 |
| --- | --- | --- |
| 阶段 8 §0 | "闭环失败，定位到放置契约的单侧近场约束" | 层选错了：真因在**起点几何**（无车道线） |
| 阶段 8 §4b | "车距最近漆线 2.02 m，差 2 cm" | 阶段 9 已推翻，本次再次确认（`near_abs` 非主因） |
| 阶段 9 §6.3 | "吸附换位姿 → 只剩单侧线 → 配对失败" | **部分成立**：吸附确实换了位姿；但"只剩单侧线"不成立（实测 3 簇两侧都有） |
| 阶段 9 §6.2 | "停损：不改契约" | **正确决定**，本次证明改契约不是解法 |

**不修改以上任何原文**，只追加本条指向本文。

---

## 5. 产物（全部保留，未删除）

| 路径 | 内容 |
| --- | --- |
| `logs/stage10_probe/run1.log` | `--goal` 路径实车日志（1363 帧全静止） |
| `logs/stage10_probe/frames/` | 1363 帧 probe npz（pos/heading/cam/frame） |
| `logs/stage10_scene/` | 生成的 known_line 场景 + 验收报告 |
| `logs/stage10_scene_run/run.log` | **成功的闭环日志** |
| `logs/stage10_scene_run/frames/` | 成功运行的 probe 帧 |
| `logs/m5_e2e/shadow_fsd_1795597129_20261125_165936.npz` | shadow episode |

离线诊断脚本：`I:\projects\diag_pairing_offline.py`（只读，未入仓）。

---

## 6. 复现步骤

```
# 1. 生成受控场景（两侧漆线）
.venv\Scripts\python.exe scripts\m5_controlled_scenes.py --map west_coast_usa \
  --scenes known_line --sites 1 --anchors 1 --frames 4 --out logs\stage10_scene

# 2. 跑闭环
.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech \
  --map west_coast_usa --scenario-json logs\stage10_scene\scene_known_line_a0s0.json \
  --speed 7 --seconds 40 --lane-mode sensor --strict \
  --pairing-probe-frames-dir logs\stage10_scene_run\frames
```

期望：`placed=True`、`lane=sensor/P` 全程、`0 frames car left of line`。

---

## 7. 下一步（不在本轮范围）

1. **自然路段的车道线可用性普查**：west 有 1,470 条路，本次只测了 1 条 + 默认出生点。
   需要先回答"哪些路段有车道分隔线"，再谈自然路段闭环。这是 §3.2 限制 3 的直接后续。
2. **速度为什么停在 1.5 m/s**：`plan_v=8.0` 但 `v=1.5`，需查是场景限速、
   路径保持、还是控制器的安全门压着。**未查**。
3. **更长的场景**：40 s 撞到 `scenario_reference_exhausted`，需要更长的
   known_line 序列才能测持续行驶与弯道。
