# 阶段 10 结果：Real→Sim 闭环首次跑通（受控 known_line 起点）

日期：2026-11-25。性质：**闭环跑通，0 安全门被放宽**。
前置：阶段 8 M5（`T16_STAGE8_M5_CLOSED_LOOP_20261121.md`，判定"未跑通"）、
阶段 9（`T16_STAGE9_PAIRING_FIX_PREREG_20261121.md` §6，停损撤回契约修改）。

> ## ✅ 勘误（2026-11-25 晚，实测追加 + 自我更正）
>
> 本节最初写成"车偏 3.1 m、根本没在场景车道里"。**那个判断是错的**，
> 原因是我拿 `scene.mid` 当车道中心核对，而 `m5_cq_fsd_drive.py` 重建场景时
> 用的是 `line_convention="right_lane"`，线位与 ego 一起平移了 −3.100 m。
>
> 用重建后的几何重算（§8.6）：**ego 世界坐标 y=−248.748，重建后车道中心
> y=−248.752，差 2 mm。车确实在车道的几何中心。**
>
> 因此 §0–§3 的结论**成立**，包括"受控 known_line 提供两侧漆线"。
> 唯一需要记的偏差是**颜色**：重建后的左侧白线被感知判成 `solid_yellow`
> （置信 0.962），而不是白色（§8.7）——这不影响配对（位置对），
> 但会误导"白左/黄右"的语义假设。
>
> §8.2–§8.4 保留了错误推断的完整过程与推翻它的证据，因为"用哪个
> 坐标系核对"本身就是本轮踩到的坑。

---

## 0. 结论

**`placed=True`，车真实行驶 40 s / 54 帧 / 0 stops，全程 `lane=sensor/P`（paired），
0 帧压线。**

> 见上方勘误：这些数字成立，但**不能读作"跑在受控场景车道内"**。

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

---

## 8. 更正与第二跑（2026-11-25 晚）

### 8.1 先修了 1.5 m/s 爬行——根因是 `nav_route is None` 守卫误伤

§3.2 限制 1 说"速度停在 1.5 m/s，未查"。查清了。

**证据链**（全部来自 `logs/m5_e2e/shadow_fsd_1795597129_20261125_165936.npz`）：

| 观测 | 值 | 说明 |
| --- | --- | --- |
| `target_speed` 记录值 | 恒 8.0 | 这是 `verd.target_speed`，**压之前的** |
| 实际 `throttle` | 51/54 帧为 0.000 | 油门被清掉 |
| 实际 `brake` | 0.074–0.083 稳定 | 小刹车把车压住 |
| `speed` | 1.48–1.55（44/54 帧在 1.4–1.6） | 卡在窄带里 |
| 加速度中位数 | 0.003 m/s² | 完全稳态，不是下坡加速 |

离线复算 `SpeedController(target=1.0, v=1.5)` → `thr=0.000, brk=0.075`，
与实测 `brk=0.074..0.083` 吻合。所以**实际生效的 `target` 是 1.0，不是 8.0**。

**根因**（`fsd_drive.py` 原 L3889-3890）：

```python
if nav_route is None:
    target = min(target, 1.0)
```

`--scenario-json` 路径**故意**不设 `nav_route`（避免 snap 把车从车道中心拉回
道路中心，见 `fsd_drive.py:1370-1377`），改由 `nav_route_ref` 提供 60 点场景参考。
而 `route_local` 的实际取值是
`nav_route if nav_route is not None else nav_route_ref`（L2675）——参考线**是存在**的。
守卫只看 `nav_route`，于是把有感知、有参考的运行压到 1.0 m/s。

**修法**：抽出 `_no_route_crawl_cap_mps(nav_route, nav_route_ref)`，
判"两者是否**都**没有可用参考线"，而不是只看 `nav_route`。
真正的无参考运行仍然爬 1.0 m/s，**安全语义没有放宽**。
回归测试：`tests/test_fsd_drive_helpers.py` 新增 3 项（含把爬行机理钉死的
证据测试）。

**第二个跑（`logs/stage10_scene_run2/`）**：

```
[fsd-drive] t=  3.0 v= 4.1 level=safe src=fsd  thr=0.25 plan_v=8.0 lane=sensor/P dev=0.00
[fsd-drive] t=  5.5 v= 6.7 level=safe src=fsd  thr=0.09 plan_v=8.0 lane=sensor/P dev=0.00
[fsd-drive] done: 16 frames, 0 stops (scenario_reference_exhausted)
```

**提速成立**：1.5 → 6.6–6.95 m/s（设定 `--speed 7`），0 stops，
`lane=sensor/P` 全程。代价是 16 帧就跑完了 40 s 的场景（速度×4 ⇒ 里程×4）。

### 8.2 ~~但提速暴露了更严重的问题：车根本不在场景车道里~~（此判断已被 §8.6 推翻）

> **保留本节的错误推理过程**，因为它记录的正是本轮真正的坑：
> 拿 `scene.mid` 当车道中心去核对，而运行时的场景是被**重建**过的。

`painted line lateral` 从"0 帧压线"变成"1 帧压线"，追下去先得出一个**错的**结论。

**场景 JSON 里记录的几何**（`scene_known_line_a0s0.json`）：

| 线 | 相对 `scene.mid` 的横向 | 沿路范围 |
| --- | ---: | --- |
| 左（白） | **+1.800 m** | +4.0 … +50.0 m |
| 右（黄） | **−1.800 m** | +4.0 … +50.0 m |

`mid = [377.311, −251.852]`，按这个算车道中心应在 `y = −251.852`。

**车实际在哪**（`shadow` 的 `x/y` 与 probe 帧 `pos` 一致，两跑相同）：

| 跑 | 车 y 范围 | 相对 `scene.mid` |
| --- | ---: | ---: |
| run1（1.5 m/s，54 帧） | −248.749 … −248.416 | **+3.09 … +3.43 m** |
| run2（6.7 m/s，16 帧） | −248.750 … −248.546 | **+3.09 … +3.30 m** |

**错在这儿**：这 3.1 m 不是"车跑偏了"，而是场景被重建时线位和 ego
**一起**平移的量（§8.6）。

### 8.3 三条感知线对到重建后几何上的位置

把 run2 的 probe 帧用**生产链**（`RoadPerceptionSegmenterAdapter.detect_lines`，
带 `ground_z`，与 `fsd_stack` 一致）重放：

| 感知线 | y 中位数 | 换算成 `scene.mid` 的横向 |
| --- | ---: | ---: |
| `white solid`（conf 0.884） | −242.99 | **−8.862 m** |
| `yellow solid`（conf 0.952） | −246.27 | **−5.582 m** |
| `yellow solid`（conf 0.962） | −250.45 | **−1.402 m** |

而重建后的场景线位（§8.6）是 `left=−1.300`（白材质）、`right=−4.900`（黄材质）。

对照：`−1.402 ≈ −1.300`（场景左线），`−5.582 ≈ −4.900`（场景右线），
`−8.862` 没有对应的场景线 → 来自 `west_coast_usa` 地图本身。

**所以两条场景线都在感知结果里**；多出来的一条是地图自带标线
（这本身正常：场景只贴了两条线，没有义务抹掉地图原画）。

### 8.4 ~~所以阶段 10 的结论要这样重读~~（结论已被 §8.6 推翻）

> 这里原本写的是"配对靠一条场景线 + 一条地图线，左边界是地图的"。
> 按 §8.6 的重建几何，两条场景线都在，左边界**是**场景的。

**唯一保留下来的真问题**（已查清，见 §8.7）：场景左线材质是 `line_white`，
但感知把它判成 `solid_yellow`（置信 0.962，比它给真白线的 0.884 还高）。

### 8.5 复现

```
.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech ^
  --map west_coast_usa --scenario-json logs\stage10_scene\scene_known_line_a0s0.json ^
  --speed 7 --seconds 40 --lane-mode sensor --strict ^
  --pairing-probe-frames-dir logs\stage10_scene_run2\frames
```

离线核对（把 probe 帧按生产链重放，逐条线量到场景线距离）：
见 §8.3 的表，复算脚本口径为 `detect_lines(..., ground_z=pos[2]-EGO_ORIGIN_GROUND_GAP_M)`。

### 8.6 真正的解释：场景被 `right_lane` 重建了，线位与 ego 一起平移 −3.100 m

`fsd_drive._setup_scenario_and_env`（L2111-2118）重建场景时，
`line_convention` 默认取 **`"right_lane"`**：

```python
_scen, _ = _mcs.build_scenario(
    conn, [_site], ...,
    line_convention=str(getattr(args, "scenario_line_convention", "right_lane")))
```

而生成阶段 10 那个 JSON 时用的是 `known_line` 的默认左/右约定（±1.800）。
`right_lane` 分支（`m5_controlled_scenes.py:979-984`）把双线整体贴到右侧铺装边：

```python
_ll, _rl = right_lane_lats(site["half_width_m"], edge_margin_m=edge_margin_m)
lat = _ll if role == "left" else _rl
```

`right_lane_lats(5.5, 0.6) = (−1.300, −4.900)`，车道中心 **−3.100**；
ego 同时在 `m5_controlled_scenes.py:1040-1048` 被平移 `ego_lat = −3.100`。

**把重建后的线位换算成世界坐标，与实测逐项对齐：**

| 项 | 重建后世界 y | 实测/感知 y | 差 |
| --- | ---: | ---: | ---: |
| **ego（车道中心）** | **−248.752** | **−248.748**（probe `pos`） | **0.004 m** |
| 左线（白材质，lat −1.300） | −250.552 | −250.45（感知 `yellow`） | 0.10 m |
| 右线（黄材质，lat −4.900） | −246.952 | −246.27（感知 `yellow`） | 0.68 m |

**ego 对到 4 mm。车确实站在重建后车道的几何中心。**
（`right` 线 0.68 m 的差是感知把远处点投影到 3D 的误差，不是几何错位。）

**所以阶段 10 §0–§3 的结论成立**：受控 known_line 场景**确实**提供了
两侧漆线夹住自车的起点，车也确实在车道中心。

**但记一条运行时的坑**：`scene.known_line_a0s0.json` 只存了
`mid/dir/half_width_m`，**没存线位和 ego 位置**，所以"重新加载"出来的场景
与"生成时"的场景**几何不同**（差 3.100 m 平移）。任何按 JSON 里的
`mid` 去核对运行结果的分析都会得出错误的 3.1 m 偏差——本轮就踩了这个坑。

### 8.7 遗留：场景左侧白线被感知判成黄色

| 场景材质 | 重建后 lat | 感知 `subclass` | 置信 |
| --- | ---: | --- | ---: |
| `line_white`（左） | −1.300 | **`solid_yellow`** | 0.962 |
| `line_yellow`（右） | −4.900 | `solid_yellow` | 0.952 |
| （地图自带） | −8.862 | `solid_white` | 0.884 |

位置全部对得上，但**左线的颜色判错了**，而且它给错判的置信度（0.962）
高于它给真白线的置信度（0.884）。

影响面：配对只吃位置和 `kind=solid`，所以本次没影响配对结果；
但任何依赖 `white/yellow` 语义的判据（例如"白线是左边界、黄线是对向分隔"）
在这条路上会读到错的颜色。**未修**，需要单独立项核对
（是材质渲染色偏差，还是模型的颜色先验在强光沥青上退化）。

---

## 9. 阶段 11：长场景持续巡航（140 m 线，30 s）

### 9.1 先堵住两个"重新加载即变形"的坑

`scene_*.json` 过去只存 `mid/dir/half_width_m`，**不存生成时用的线位约定**，
也不存贴花纵向延伸。消费侧 `fsd_drive._setup_scenario_and_env` 重建场景时
用 CLI 默认 `right_lane` + 默认 50 m，于是：

| 项 | 生成时 | 重载后（修复前） | 后果 |
| --- | --- | --- | --- |
| 线位约定 | `symmetric`（±1.800） | `right_lane`（−1.300 / −4.900） | 线位与 ego 一起平移 **−3.100 m** |
| 贴花延伸 | `--line-span-m` 给定 | 恒 50 m | 长场景被剪短 |

修复：`scene.line_convention` / `scene.line_span_m` 随场景落盘，消费侧优先读
JSON，缺字段才退回 CLI 默认。回归测试
`tests/test_controlled_scenes.py::test_scene_record_persists_the_line_convention_it_was_generated_with`。

### 9.2 再堵住"参考窗口用完 = 场景用完"的误判

`scenario_reference_exhausted` 原先只看 `ref` 自己的弧长。而 `ref` 是
`_scenario_reference_window` 造的**固定前视窗口**（`[s0−10, s0+80]`，一次性
快照）。于是 136 m 的贴花跑到 **75 m** 就被判耗尽并 fail-closed 停车，线还
剩 61 m——**加长场景完全无效**。

修复：`scenario_extent_geometry` 从 JSON 读场景声明延伸，判据改成"车在场景上
的里程是否已到末端"，几何读不出来时回退旧判据（fail-safe，不是 fail-open）。
回归测试见 `tests/test_fsd_drive_helpers.py`。

### 9.3 跑出来什么：跑满了 30 s，但纵向不合格

```
[fsd-drive] t=  5.3 v= 7.0 level=degraded  reason=planned boundary crossing ahead  lane=sensor/P
[fsd-drive] t=  7.7 v= 0.4 level=safe                                    lane=sensor/P
[fsd-drive] t= 12.5 v= 0.1 level=degraded  src=hold reason=path hold (creep)  lane=perception-unavailable/1
[fsd-drive] t= 26.9 v= 1.5 level=minimal_risk src=none reason=no drivable path  lane=sensor/P
[fsd-drive] painted line lateral (left=+): mean=-0.09m p50=-0.11m min=-0.74 max=+1.43 (5 frames car left of line)
[fsd-drive] done: 51 frames, 1 stops (completed)
```

| 项 | 结果 | 判读 |
| --- | --- | --- |
| 终结原因 | **`completed`** | ✅ 跑满 30 s（修复前是 `scenario_reference_exhausted`，16 帧就停） |
| 帧数 | 51 | ✅ |
| 车速 | 7.0 → **0.4** → 6.0 → **0.1** → 1.5 | ❌ 纵向急停震荡 |
| `level=minimal_risk` | t=26.9 `no drivable path` | ❌ 一次安全降级 |
| 停车次数 | **1** | ❌ |
| `lane` | 全程 `sensor/P`，t=12.5 掉成 `perception-unavailable/1` | ⚠️ 一帧感知掉线 |
| 横向偏移 | **最大 0.583 m**（车道半宽 1.8 m） | ✅ 全程在车道内 |
| 压线 | `5 frames car left of line`, max=+1.43 | ❌ |

### 9.4 感知这次是对的

三条采样帧用生产链重放，**都正确配到场景自己的两条线**：

| 帧 | 左（场景白线 y=−253.63） | 右（场景黄线 y=−250.03） | 地图干扰线 |
| --- | ---: | ---: | ---: |
| frame_00001 | −253.57（距 **0.07 m**） | −249.34（距 0.58 m） | 无 |
| frame_d00019 | −253.60（距 **0.03 m**） | −249.27（距 0.73 m） | 无 |
| frame_d00051 | −253.58（距 **0.02 m**，这次判成白色 ✅） | −249.44（距 0.49 m） | 无 |

对比阶段 10 的 run2（3 条线、含 2 条地图自带），这一跑**只有场景那两条**。
§8.7 的颜色错判在 `frame_d00051` 上也没有复现（判成 `white`）。

### 9.5 所以纵向的问题不是感知错配

`planned boundary crossing ahead` 的判据是
`body_cross >= FSD_PLANNED_CROSS_HARD_M (=4.0)`：**规划路径前方 4 m 内
车体就会越界**。横向偏移最大只有 0.583 m，所以这是**路径规划层**的问题，
不是配错线。

右侧感知线比场景右线稳定偏外 **0.5–0.7 m**（4.2 m 的感知车道宽 vs 3.6 m
的实际），边界因此读得更远，规划器容易在前方收敛不良时预测越界。

**未修**。这是阶段 12 的第一件事，需要单独的预注册（改 `body_cross` 的
计算口径属于安全判据变更）。

### 9.6 复现

```
# 1. 生成 140 m 线（`--line-span-m` 是阶段 11 新增）
.venv\Scripts\python.exe scripts\m5_controlled_scenes.py --map west_coast_usa ^
  --scenes known_line --sites 1 --anchors 1 --frames 4 --line-span-m 140 ^
  --out logs\stage11_scene

# 2. 跑 30 s 闭环
.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech ^
  --map west_coast_usa --scenario-json logs\stage11_scene\scene_known_line_a0s0.json ^
  --speed 7 --seconds 30 --lane-mode sensor --strict ^
  --pairing-probe-frames-dir logs\stage11_run2\frames
```

产物：`logs/stage11_scene/`、`logs/stage11_run2/run.log`、
`logs/m5_e2e/shadow_fsd_1795600342_20261125_175302.npz`。
