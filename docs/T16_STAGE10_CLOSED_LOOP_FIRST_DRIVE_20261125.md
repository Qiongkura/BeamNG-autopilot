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

---

## 10. 阶段 11 续：右线偏移定性 + 自然路段首轮筛选（2026-11-25）

### 10.1 右线 0.5–0.7 m 偏移：是相机外参，不是模型、不是渲染

**结论先行**：偏移的成因是**live 推理路径没有加载已经标定好的相机横向外参
`cam_dx_off = −0.328 m`**，不是分割模型看错，也不是 DecalRoad 渲染偏了。

#### 证据链（全部同层取证，不跨层心算）

(a) **模型 mask 与真实漆面在像素里逐点吻合**。把 `CQRoadSemanticHead` 的
`lane_line_mask` 质心，与 HSV 黄色漆面质心放在同一行带里比：

| 帧 | 场景真值线投影 u | 黄漆质心 u | 模型 mask 质心 u |
| --- | ---: | ---: | ---: |
| frame_00001 | 382.0 | 428.0 (+46.0 px) | 428.0 (+46.0 px) |
| frame_d00019 | 446.1 | 468.0 (+21.9 px) | 468.0 (+21.9 px) |

模型与漆面**完全一致**（差 0 px）。所以"模型看错位置"被否掉。

(b) **漆面相对场景 JSON 声明的节点线位存在恒定的横向平移**。三帧、3–22 m
全程一致：

| 帧 | 黄漆 vs 声明右线 |
| --- | ---: |
| frame_00001 | −0.471 m |
| frame_d00019 | −0.469 m |
| frame_d00045 | −0.437 m |

偏移在纵向 3–35 m 上几乎不随距离变化 → 是**纯横向平移量**，不是航向误差、
不是坡度、不是地面高度假设。

(c) **反投影往返的横向残差**（真实 3D 线位 → 像素 → 按 `z = ego z` 反投影回
地面）：

| 侧 | 横向残差中位 | 说明 |
| --- | ---: | --- |
| 左（白） | +0.000 m（±0.076 全程） | 左线本来就准 |
| 右（黄） | −0.166 m（−0.09…−0.24） | 右线系统偏外 |

(d) **扫相机横向外参，两侧残差同时归零**。把 `CameraModel.offset[0]` 加上
`dx`、`offset[2]` 加上 `dz` 后重测（左线用白色薄亮掩码，右线用黄色掩码，
都限制在 3–14 m 且横向距真值线 0.45 m 内）：

| `dx` | `dz` | 左线残差 | 右线残差 |
| ---: | ---: | ---: | ---: |
| 0（当前 live） | 0 | −0.222 | −0.410 |
| −0.328 | 0 | +0.096 | −0.116 |
| **−0.328** | **−0.062** | **+0.019** | **−0.027** |

一个横向量 + 一个纵向量把**两侧一起**解释到噪声内。`−0.062` 恰好等于该帧
贴花相对 ego 的 z 差（`scene.lines[].nodes` z − `ego z`），是地面平面取
`ego z` 而非贴花 z 的已知残差。

(e) **`cam_dx_off` 不是临时拟合出来的数**。它是预注册、多起点、留一姿态
8 折全部通过的标定参数：`docs/T16_CALIBRATION_STAGE3M_RESULT_20261113.md`
记录 `cam_dx_off = −0.316310`（8 折极差 0.0087 m、三起点极差 0.0023 m），
`logs/m5_seg/proving_pool/S1/noon_clear/manifest.json` 冻结值
`−0.327857`、`gz_off = +0.340021`。

(f) **live 路径从未引用它**。`grep -rn cam_dx_off beamng_autopilot/ scripts/m5_cq_fsd_drive.py`
只命中标定脚本与 manifest，**运行时构造 `CameraModel` 的三处
（`vision/projection.default_camera`、`vision/detection.live_camera_model`、
`vision/ring.CameraMount.camera_model`）都不含这一项**。

#### 为什么这条**没有**当成"顺手修掉"

接入 `cam_dx_off` 会改变感知输出的几何——所有横向判断、配对宽度、
`body_cross`、压线判定都会跟着平移 0.33 m。按本项目纪律，这属于**感知几何
变更**，必须先预注册再改，不能在诊断阶段直接改生产路径。§10.1 交付的是
"成因定位到具体参数 + 该参数已有 8 折验证"，把它交给阶段 12 决策。

#### 一个必须记下的取证教训

我一开始拿 `scene.mid` 静态坐标去减运行时 ego，得出"车偏 3.1 m，不在车道里"，
后来发现 `_setup_scenario_and_env` 会用 `right_lane` 重建场景（整体平移
−3.100 m），重算后是 4 mm。这次的右线偏移同样差点被误判成"模型不准"。
**规则：差异归因必须把运行时真正进入计算函数的两个对象同层 dump 出来比，
禁止拿上游配置/静态文件去减下游实测观测。**

#### 一处必须撤回的测量

中途我用"白色亮像素占比"判断真值线是否落在漆面上，得出 `frame_00001` 左线
99%、右线 94% 的"落在漆上"结论——**该测量无效**：白色阈值把路面和天空
一起算进去了（单帧 14 万白像素）。撤回这条，只保留 (a) 的黄色漆面证据
（黄像素 1300–2200/帧，是干净信号）。白色通道目前没有可靠的分割口径，
这本身是阶段 12 的一个待办。

### 10.2 自然路段：先做单帧辨线，再花 30 s 实跑

阶段 11 的第一个自然路段候选（`east_coast_usa` spawn_gate `roadlike=0.827`）
实跑结果是 **51/56 帧停车、全程 `perception-unavailable`**。这说明
spawn_gate 的"像路"评分与"有可配对漆线"**不是一回事**——前者是像素统计
（绿色/暗色/路面占比），后者需要真的检出两条可配对的漆线。

因此新增两个脚本，把"挑点"和"判线"分开：

- `scripts/m5_natural_site_screen.py` — 从 road network 按铺装半宽、连续长度、
  曲率、路口宽度突变筛连续段（纯几何，离线可测）；
- `scripts/m5_natural_lane_probe.py` — 传送 → 拍一帧 → 跑**生产链**
  （`CQRoadSemanticHead` → `to_beamng_lane_markings` → `pair_lane_markings`）→
  报 `paired`。一次启动可测十来个点，比每点实跑 30 s 便宜一个量级。

**踩到的坑**：`roadnet` 的 node 索引在重建后不稳定——
`logs/labeling/east_coast_spawn_gate_scan.json` 里 node 25906 是
`(843.75, −733.01)`，当前 build 的 node 25906 是 `(395.62, −183.99)`。
按 node 号跨会话复用会传送到完全不相干的位置（那次的帧是纯陡坡+树，
`markings=0`）。探针因此加了 `--xyh x,y,heading_deg`，直接喂扫描表坐标。

#### 首轮筛选结果（`east_coast_usa`，8 个 spawn_gate 通过点）

| 标记 | x, y | roadlike | markings | paired | 宽度 |
| --- | --- | ---: | ---: | --- | ---: |
| xy0 | 843.75, −733.01 | 0.827 | 0 | ✗ | – |
| xy1 | −463.98, −361.82 | 0.801 | 2 | ✗ | – |
| xy2 | −510.03, −727.57 | 0.721 | 0 | ✗ | – |
| xy3 | −730.33, 187.78 | 0.680 | 3 | ✗ | – |
| xy4 | −17.44, −795.07 | 0.676 | 2 | ✗ | – |
| **xy5** | **348.11, 729.73** | 0.671 | 2 | **✓** | 3.50 m |
| **xy6** | **−163.23, 920.46** | 0.664 | 3 | **✓** | 5.04 m |
| xy7 | 159.91, 560.49 | 0.618 | 1 | ✗ | – |

`xy5` / `xy6` 的帧目视确认是**真实双车道公路**（`xy5` 单黄实线+两侧白边线，
`xy6` 双黄实线+左侧白边线）。`roadlike` 与 `paired` 的排序**不相关**
（最高的 0.827 反而 marks=0，两个通过的排在第 6、7 位）。

#### 两个通过点实跑 30 s 的结果：都不合格，但失败点不同

**`xy5`（348.11, 729.73）**：起步即有 `obstacle_veto=True`、`n_obstacle: 1`，
t=4.9 起 `no drivable path`，**52/56 帧停车**。起点被护栏/树木占据。

**`xy6`（−163.23, 920.46）**：`placed=True`、`perception lane placement already
centered`，**前 17 s 全程 `lane=sensor/P`**（自然路段上第一次持续配对），
但纵向被压死：

```
 t     x        y       v    tgt  thr   brk
 9.0  -163.10   921.16  0.23  6.00  0.00  1.00
10.5  -163.40   921.22  0.02  3.00  0.20  0.60
12.1  -163.40   921.22  0.00  1.00  0.00  1.00
15.4  -163.40   921.22  0.02  1.00  0.27  0.13
20.3  -164.15   921.41  1.36  1.00  0.00  0.13
25.2  -167.90   922.26  0.50  0.00  0.00  1.00
```

`target_speed` 从第 0 帧的 6.0 逐帧降到 1.0、再降到 0，`brake=1.0` 占 42/56
帧，**30 s 总共只走了 4.97 m**。`target_speed` 分布：
`{0.0: 26 帧, 1.0: 25 帧, 2.0/3.0/4.0/5.0/6.0 各 1 帧}`。

`1.0` 这个值对应 `safety_monitor.py` 的 `min_risk_speed * 0.5`
（`min_risk_speed = 2.0`），来自 `lane boundary recovery` 或
`stationary recentre creep` 两条**只改速度、不改 `reason`** 的静默限速；
`0.0` 来自 `obstacle_risk` 的 `target_speed_cap`。两者叠加把车按在原地。

#### 本轮诚实结论

- ✅ 自然路段的**单帧配对**已经打通（2/8 点，且目视为真双车道）；
- ✅ 自然路段上出现了**持续 17 s 的 `lane=sensor/P`**（此前只在人造场景里有过）；
- ❌ 30 s 持续巡航**仍未达成**：`placed=True` 有、配对有，但纵向被静默限速
  压到 0，车没走起来；
- ❌ 收手条件（≥1 条自然路段 `placed=True` + ≥20 s 连续 + `lane=sensor/P`
  + 0 stops）**未满足**。

### 10.3 阶段 12 待办（不在本轮改动）

1. **`cam_dx_off` 接入的预注册**：把 `−0.328 m` 横向外参和地面平面 z 修正
   引入运行时 `CameraModel` 的构造路径（三处），预注册验收口径为"左/右线
   反投影残差同时进 ±0.10 m"。**会平移所有横向判断，必须预注册**。
2. **纵向静默限速的可观测性**：`lane boundary recovery` /
   `stationary recentre creep` 现在只降 `target_speed` 不写 `reason`，
   实跑日志里看不到是谁在压。先加可观测再谈是否调参。
3. **`body_cross` 口径**（承 §9.5）：`FSD_PLANNED_CROSS_HARD_M = 4.0` 在车体
   只偏 0.583 m 时触发降级，需单独预注册。
4. **白色漆线的可靠分割口径**：本轮发现白色阈值会把路面/天空算进来，
   §10.1 的白色残差用的是"薄亮+低饱和+距真值线 0.45 m 内"的窄口径，
   不能用于生产判定。

### 10.4 复现

```
# 单帧辨线（一次启动测多点）
.venv\Scripts\python.exe scripts\m5_natural_lane_probe.py --map east_coast_usa ^
  --xyh "348.11,729.73,-2.9450;-163.23,920.46,2.9404" --out logs\natural_probe_run2

# 自然路段闭环
.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech ^
  --map east_coast_usa --teleport -163.23 920.46 168.45 ^
  --lane-mode sensor --strict --speed 7 --seconds 30 --out logs\stage11_natural_run3
```

产物：`logs/natural_probe_run2/probe.json`（+ `xy*.png`）、
`logs/stage11_natural_run1..3/run.log`、
`logs/m5_e2e/shadow_fsd_1795603247_*.npz`（xy5）、
`logs/m5_e2e/shadow_fsd_1795603416_*.npz`（xy6）。

---

## 11. 阶段 12 起步：纵向限速归因 + `cam_dx_off` A/B（2026-11-25）

### 11.1 纵向限速可观测性（零行为变更）

**问题**：逐帧 `target` 是十几道独立 `min` 叠出来的，日志只打 `plan_v`
（规划速度），所以 xy6 实跑里 `target` 从 6.0 掉到 0、车 30 s 只走 4.97 m
时，看不出是哪一道闸压下来的——排查只能读源码反推。

**补法**：`_SpeedCap(float)`。候选值在 `min` 里包一层来源标签，内建 `min`
选中的那一份自带 `.who`：

```python
target = min(_SpeedCap(verd.target_speed, "monitor"), _SpeedCap(plan_speed, "plan"),
             _SpeedCap(float(args.speed), "args_speed"), _SpeedCap(dqn_cap, "dqn"))
...
target = min(target, _SpeedCap(cap if not force_stop else 0.0, "clearance"))
```

判据**仍然是 `min` 本身**，没有手写等价物——NaN 传播、平局取先出现者都是
`min` 自己的语义。逐帧 `hist` 新增 `speed_cap`，控制台新增
`plan_v=6.0/cap=1.0:clearance`。

**等价性验证**：完整 11 道 min 链、6 万组随机输入（含 `0.0 / -1.0 / inf /
nan / 1e9`），`repr(float(新)) == repr(旧)` **0 处不一致**。
`tests/test_speed_cap_attribution.py` 锁住这条性质。

**零债务**：`max_func_lines 2534 → 2534`。

**它立刻起了作用**——A 对照基线里直接读出限速来源分布：
`plan 21 / monitor 20 / dqn 6 / minimal 6 / stale_tick 1`。

### 11.2 `--cam-dx-off`：显式对照开关（默认 0.0）

Stage 3M 标定的共享横向安装偏移 `−0.327857 m` 从未进入 live 路径。补上
开关，但**默认 0.0**：它一开就整体平移 0.33 m，配对宽度 / `body_cross` /
压线判定全跟着走，只能当测量杠杆。

链路：`scripts/m5_fsd_drive.py --cam-dx-off` → `fsd_drive` →
`FSDStack` → `build_camera_ring_provider` → `TechCameraRingProvider` →
`CameraMount.camera_model(cam_dx_off=...)` → `shift_mount_offset()`。

默认路径不分配、不改写共享 mount 常量（`tests/test_cam_dx_off_switch.py`）。

### 11.3 对照 A：140 m 受控 `known_line` 长场景

同场景同参数各跑 30 s，只差 `--cam-dx-off`：

```
.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech ^
  --map west_coast_usa --scenario-json logs\stage11_scene\scene_known_line_a0s0.json ^
  --speed 7 --seconds 30 --lane-mode sensor --strict ^
  [--cam-dx-off=-0.327857] --out logs\ab_cam_dx\A_off0.json
```

| 指标 | `off=0.0` | `off=−0.328` | 方向 |
| --- | ---: | ---: | --- |
| 帧数 | 54 | 54 | — |
| 平均速度 m/s | 2.416 | 2.769 | ↑ |
| 中位速度 m/s | 1.513 | 1.683 | ↑ |
| 最大速度 m/s | 7.123 | 7.195 | — |
| 行驶距离 m | 73.88 | 84.46 | ↑ |
| `brake≥0.5` 帧 | 12 | 8 | ↓ 好 |
| `speed<0.2` 帧 | 10 | 8 | ↓ 好 |
| **压线帧** | **0** | **0** | 都不压线 |
| `|lane_dev|` 均值 m | **0.016** | **0.282** | **↑ 17 倍，变差** |
| `|lane_dev|` 最大 m | **0.088** | **2.395** | **变差** |
| `pair_width` 均值 m | 2.850 | 3.119 | 向真值 3.60 靠近 |
| `pair_width` 中位 m | 2.850 | 2.955 | 同上 |
| **`lane_paired` 帧** | **54/54** | **37/54** | **↓ 配对崩了** |

限速来源分布：

| `off=0.0` | `off=−0.328` |
| --- | --- |
| `plan 21 / monitor 20 / dqn 6 / minimal 6 / stale_tick 1` | `plan 21 / monitor 17 / dqn 11 / minimal 4 / stale_tick 1` |

**结论（否定）**：横向外参确实把感知车道宽从 2.85 m 推向真值 3.60 m
（+0.27 m），说明"右线读偏外"这个定性是对的；但**代价是配对稳定性和横向
精度**——配对帧 54→37，`|lane_dev|` 均值 0.016→0.282 m、最大 2.395 m。

所以 `cam_dx_off = −0.328` **不能直接当默认值**。它修正了一个方向的偏差，
却把几何整体平移了 0.33 m，配对窗口（`LANE_PAIR_*`）和 `body_cross` 都是
按旧几何标定的。下一步要么把偏移并入配对门限一起重标，要么把"横向"与
"垂向"分开验证（§10.1(d) 显示 `(−0.328, −0.062)` 才同时归零两侧）。

压线帧两臂都是 0，说明**压线不是这个偏移造成的**——§9.5 的 5 帧压线属于
路径规划层的 `body_cross` 口径问题，与本实验无关。

### 11.4 对照 B：`east_coast_usa` 自然路段 xy6

同一 spawn、同参数各跑 30 s，只差 `--cam-dx-off`：

```
.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech ^
  --map east_coast_usa --teleport -163.23 920.46 168.45 ^
  --lane-mode sensor --strict --speed 7 --seconds 30 ^
  [--cam-dx-off=-0.327857] --out logs\ab_cam_dx\B_off0.json
```

| 指标 | `off=0.0` | `off=−0.328` | 方向 |
| --- | ---: | ---: | --- |
| 帧数 | 43 | 42 | — |
| 平均速度 m/s | 0.228 | 0.056 | ↓ 更差 |
| 中位速度 m/s | 0.003 | 0.010 | — |
| 最大速度 m/s | 2.511 | 1.230 | ↓ |
| 行驶距离 m | 6.56 | 2.02 | ↓ 更差 |
| `brake≥0.5` 帧 | 37 | 40 | ↓ |
| `speed<0.2` 帧 | 36 | 39 | ↓ |
| **`painted_body_cross` 帧** | **14** | **32** | **↓ 翻倍，更差** |
| **`lane_paired` 帧** | **22/43** | **41/42** | **↑ 明显变好** |
| `|lane_dev|` 均值 m | 0.000 | 0.018 | 略差 |
| `pair_width` 均值 m | 4.367 | 3.500 | ↓ 收窄 0.87 m |

限速来源分布：

| `off=0.0` | `off=−0.328` |
| --- | --- |
| `minimal 18 / body_cross 14 / plan 7 / dqn 3 / monitor 1` | `body_cross 32 / plan 8 / dqn 2` |

`effective_rule` 分布：

| `off=0.0` | `off=−0.328` |
| --- | --- |
| `no_drivable_path 20 / None 19 / obstacle_risk 2 / lane_boundary_recovery 1 / path_hold 1` | `None 42`（全部为空） |

**结论（否定）**：xy6 在**两臂都没有**达到 ≥20 s 连续巡航、0 停车。

**纵向被压的真正触发者不是 `obstacle_risk`**，而是
**`body_cross`（规划路径越界强制停车）**——`off=0.0` 14 帧、`off=−0.328`
32 帧，占全部压速帧的 33% / 76%。`obstacle_risk` 全程只有 **2 帧**
（frame 1、17），`risk_kind=braking_obstacle`、`risk_closest_m` 0.68 / 0.03 m、
`min_ttc` 0.37 / 5.22 s，随后自行解除。

逐帧链路（`off=0.0` 前 12 帧）：

| 帧 | v m/s | `speed_cap` | `effective_rule` |
| ---: | ---: | --- | --- |
| 0 | 0.34 | monitor | lane_boundary_recovery |
| 1 | 1.44 | body_cross | obstacle_risk |
| 2 | 2.51 | body_cross | — |
| 3 | 0.11 | body_cross | — |
| 4 | 0.00 | dqn | — |
| 5–11 | ≈0.00 | body_cross / plan | — |

即：起步 2 帧后就被 `body_cross` 按住，之后一直起不来。

**横向外参的作用方向与受控场景相反**：在 xy6 上它把配对从 22/43 提到
41/42、把感知车道宽从 4.37 m 收到 3.50 m（更接近真实双车道），但**边界
随之向里收，规划路径更容易蹭到边界**，`body_cross` 反而翻倍。

**两臂失败的原因不同**：
- `off=0.0`：`no_drivable_path`（20 帧）先把车按住，`body_cross` 接着按住；
- `off=−0.328`：`no_drivable_path` 完全消失，但 `body_cross` 独占 76%。

`risk_n_roadside` 全程 41–64（护栏/树/杆），`n_tracks=120`——这条路两侧
杂物极密，`no_drivable_path` 与 `body_cross` 都在这种密环境下触发。

**未采集到的**：逐帧遥测只落 `risk_n_braking` / `risk_n_roadside` /
`risk_closest_m` / `risk_kind` 这类计数与距离，**没有单个障碍物的世界坐标**，
所以"触发障碍的坐标"这一项本轮无法给出——需要单独给
`assess_obstacles` 的返回加坐标落盘，属于下一步。

### 11.5 结论与下一步

1. `cam_dx_off = −0.328` **不能当默认值**：受控场景里它修宽度却毁配对与
   横向精度（配对 54→37，`|lane_dev|` 0.016→0.282 m）；自然路段里它修配对
   却让 `body_cross` 翻倍（14→32）。
2. 它证明的是一件事：**横向外参确实是宽度偏差的来源**（两臂都把感知宽度
   推向真值），但**不能单独改**——配对门限、`body_cross`、压线判定都按旧
   几何标定，必须一起重标。
3. **阶段 12 的第一优先级变成 `body_cross`**，不是 `obstacle_risk`。
   §9.5 的压线问题、xy6 的起步压死，都是同一个 `FSD_PLANNED_CROSS_HARD_M`
   口径问题。改它属于安全判据变更，需要单独预注册。
4. 纵向归因字段（`speed_cap`）已经落地，后续任何"车不走"的现场都能一眼
   看出是谁压的。

---

## 12. 阶段 12 取证：`painted_body_cross` 是真实压线，不是误报（2026-11-26）

### 12.1 先纠正我自己的一个归因错误

§11.4 把 xy6 的纵向压死笼统写成 "`body_cross`（规划路径越界强制停车）"，
把两件事混成了一件。查代码与遥测后确认是**两个不同的闸**：

| 闸 | 代码位置 | 判据 | 对照 B 里的实际帧数 |
| --- | --- | --- | --- |
| `FSD_PLANNED_CROSS_HARD_M` | `safety_monitor` | 规划路径前方 4 m 内车体越界 | **0**（两臂 `effective_rule` 从无 `planned_boundary_crossing`） |
| `painted_body_cross` | `fsd_drive.py:2909-2938` | 车体四角对 `_plmarks` 里任一 `_mlat > 0.1` 的漆线做 `_clat > 0.05` | **14 / 32** |

实测对齐：`painted_body_cross == 1` 的帧索引集合与 `speed_cap == "body_cross"`
**完全相同**（`off0` 14/14、`off328` 32/32）。所以压死 xy6 的是
`painted_body_cross`，`FSD_PLANNED_CROSS_HARD_M` 全程没参与。

### 12.2 离线复现：车体是真的压在线上了

新增 `scripts/m5_painted_body_cross_diag.py`。它用 shadow episode 里逐帧的
RGB + 位姿 + 语义 label（2 = line）重跑 `painted_line_markings`，然后**照着
生产代码的 `break` 语义**（命中第一条就停）复算触发判定。

`off=-0.328`（`xy6`，前 5 个触发帧）：

| 帧 | 命中 mark | `_mlat` | 线到车体中心最近距离 | 判定 |
| ---: | ---: | ---: | ---: | --- |
| 0 | #0 | +0.255 | **0.001 m** | 真实压线 |
| 3 | #0 | +0.433 | **0.007 m** | 真实压线 |
| 4 | #0 | +0.573 | 0.075 m | 真实压线 |
| 6 | #0 | +0.504 | 0.088 m | 真实压线 |
| 7 | #0 | +0.524 | 0.046 m | 真实压线 |

`off=0.0`（同场景）：

| 帧 | 命中 mark | `_mlat` | 线到车体中心最近距离 | 判定 |
| ---: | ---: | ---: | ---: | --- |
| 1 | #0 | +0.824 | 0.362 m | 真实压线 |
| 2 | #0 | +1.363 | 0.824 m | 真实压线 |
| 3 | #0 | +1.529 | 0.902 m | 尚未压到车身 |
| 5 | #0 | +1.483 | 0.849 m | 真实压线 |
| 6 | #0 | +1.496 | 0.848 m | 真实压线 |

**`off=-0.328` 把车体中心到线的距离从 0.85 m 压到 0.001 m。** 这不是误报，
是**真的开在线上了**——`force_stop` 拦住它是对的。

（诊断脚本第一版漏了生产代码的 `break`，让后面的 mark 覆盖了真正生效的
那条，一度读出 m。修正命中顺序后结论翻转：生效的始终是 `mark#0`，即最近的
那条真实车道线。）

### 12.3 对照 A 掉配对的真实原因

17 个未配对帧的 `pair_width_m` 全是 **3.5**、`pair_conf` 在 0.505–0.570
（门限 `LANE_MIN_CONF=0.3`）、`span` 6.46–11.50（门限
`LANE_PAIRED_VISION_MIN_SPAN_M=6.0`）——**没有一道门限被顶爆**。

真正的差别在参考稳定性：

| | `off=0.0` | `off=-0.328` |
| --- | --- | --- |
| `ref_stability_reason` | 54/54 "paired and stable for N ticks" | 13 帧 "unpaired reference (single edge / divider / hold)"、6 帧 "no measurable reference"、3 帧 "not yet stable (1/2 ticks)" |
| `lane_sel` | sensor 54 | sensor 48 / perception-unavailable 6 |

即：0.33 m 平移**没有让配对失败**，而是让感知更频繁地退化成**单边参考**
（另一侧的线读不到了）。单边参考下 `lane_dev` 只能做小幅修正，横向精度随之
从 0.016 m 掉到 0.282 m——与 §11.3 的观测一致。

### 12.4 阶段 12 的靶子

**靶子是 `painted_body_cross`，不是 `FSD_PLANNED_CROSS_HARD_M`。**

而 §12.2 已经证明 xy6 上的触发是**真实压线**，所以最小改动方案**不是放宽
阈值**，而是让车在被 `force_stop` 按住之前能**向内回正**——现在 `force_stop`
只把 `target` 置 0，车停在原地无法转向脱困，形成死锁。

预注册草案见 `docs/T16_STAGE12_PAINTED_BODY_CROSS_PREREG_20261126.md`。

### 12.5 更正：§12.2 的"真实压线"结论作废

§12.2 的结论**是错的**，作废。诊断脚本第一版自己手写了横向数学，而不是
调用生产函数，导致三处硬伤：

1. **符号反了**：`d = polyline - point` 算的是"线相对车"，生产
   `_boundary_lateral` 算的是"角点相对线"（`cross(切线, 点-线)`），两者
   **符号相反**。实测：线沿 +x、点在线的左侧 1 m，生产返回 **+1.0**，
   脚本返回 **−1.0**。
2. **把 25 m 外的线当当前压线**：用 25 m 内折线点对车头轴线的横向最小值
   做判据，线在车前方 3.55 m 处横向 0.09 m 也会被读成"压线"。
3. **两臂相机模型不一致**：`cam_dx_off=0` 时回退 `default_camera`，而不是
   生产 Tech 链用的 `CameraMount.camera_model`。

修正后（`scripts/m5_painted_body_cross_diag.py` 改为**全部调用生产函数**
`footprint_corners` / `_boundary_lateral` / `painted_line_markings`）：

| 臂 | 帧 | 生效 mark | `_mlat` | 四角最大 `_clat` | 线在车体系 fwd | 车体压线？ |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `off=-0.328` | 0 | #0 | +0.266 | +1.275 | **+3.55 … +15.07** | **否** |
| `off=-0.328` | 3 | #0 | +0.394 | +1.448 | **+3.55 … +15.07** | **否** |
| `off=-0.328` | 4 | #0 | +0.498 | +1.238 | **+3.55 … +15.51** | **否** |
| `off=-0.328` | 6 | #0 | +0.478 | +1.494 | **+3.55 … +15.51** | **否** |
| `off=-0.328` | 7 | #0 | +0.588 | +1.499 | **+3.55 … +24.13** | **否** |
| `off=0.0` | 1 | #0 | +0.801 | +1.326 | **+3.55 … +23.03** | **否** |
| `off=0.0` | 2 | #0 | +1.226 | +1.343 | **+3.55 … +22.03** | **否** |
| `off=0.0` | 3 | #0 | +1.338 | +1.320 | **+3.55 … +24.13** | **否** |
| `off=0.0` | 5 | #0 | +1.312 | +1.365 | **+3.57 … +23.03** | **否** |
| `off=0.0` | 6 | #0 | +1.279 | +1.357 | **+3.55 … +21.12** | **否** |

**两臂 10/10 帧，`_plmarks` 最近的点都在车前方 3.55 m 之外**（车身半长
`HALF_LENGTH_M = 2.20 m`）。车体一次都没有压在线上。

`_clat > 0.05` 之所以恒为真，是因为前左角（`footprint_corners` 的
`corner0`）相对这条**前方**的线永远在左侧，`_clat` 读到 +1.24…+1.50。
这是"角点在这条线的哪一侧"的度量，**不是"车体是否压线"的度量**。

### 12.6 结论：`painted_body_cross` 是独立于 `cam_dx_off` 的既有误报缺陷

- **与 `cam_dx_off` 无关**：不开外参（`off=0.0`）同样 10/10 误报。
- **根因**：判据只看"车体四角相对漆线的符号侧"，不校验漆线是否落在**车身
  纵向范围内**（`|fwd| <= HALF_LENGTH_M`）。任何一条在前方延伸的车道线，
  只要在车的左侧，就会让前左角 `_clat > 0.05` 恒成立。
- **后果**：xy6 上 14/32 帧被误停，`force_stop` 把车按死在原地。

§12.4 的"靶子是 `painted_body_cross`，不是 `FSD_PLANNED_CROSS_HARD_M`"这一
条仍然成立；但**改法不是脱困蠕动，而是收紧 `painted_body_cross` 的判据**。
§12.6 结尾原先推荐的"只在线落在车身纵向范围内时才触发"**已被否决**——
见 §12.7。

### 12.7 更正（v3）：根因是近端横切锯齿，不是"线在车前"

§12.5/§12.6 把根因写成"判据不校验漆线是否落在车身纵向范围内"，据此
提出的 `|fwd| <= HALF_LENGTH_M` 前置条件**是错的**，受控实测否决：

| 用例 | 场景 | 生产判据 |
| --- | --- | --- |
| A | 线贯穿车身（fwd −20…+20, left=+0.5） | **触发** |
| B | 车体真骑在线上，但只看得见前方（fwd +3.55…+20） | **不触发** |
| C | 线在左前 2.5 m，车未压线 | 不触发 |

用例 B 是关键：前视相机看不见车底，`_boundary_lateral` 的最近点落在折线
起点之外就返回 `cov=False`。**真实的骑线情形本来就判不出来**，再加
`|fwd| <= HALF_LENGTH_M` 只会把这个闸变成永久失明。

真正的根因在**折线近端**：反投影把同一距离上的底部像素横向铺开后，主轴
排序把它们交织成一段段近乎横切的锯齿。`boundary_lateral` 选中这些段，
于是车角到它们的**纵向**间距被当成横向越线。

`off=-0.328` 帧 0 的 `mark#0`（36 点，fwd ∈ [+3.55, +25.36]）：

- 前 12 点 fwd 只跨 0.43 m，left 在 −0.093…+0.263 之间反复摆
- 每个锯齿段与车头 `|cos|` = 0.05…0.38
- 从第 29 点（fwd > 6.8）起才干净，`cos` 稳定在 0.98 以上

于是：

```
corner0 body(fwd=+2.20, left=+0.90) _clat=+1.275 cov=True  命中段 cos=0.087
corner2 body(fwd=-2.20, left=+0.90) _clat=+5.659 cov=True  同一段 cos=0.087
```

`corner2` 的 +5.659 ≈ 它到锯齿段的**纵向**距离 3.55−(−2.20) = 5.75。

**全量统计（32 个触发帧）：命中段 `|cos|` 中位数 0.135、最大 0.384，
`|cos| < 0.5` 占 100%，无一沿路走向。**

反向对照：把帧 0 的折线换成一条**完全干净**、平行于车身的直线，
四个角全部 `cov=False`、**一帧都不触发**。所以锯齿不是"放大器"，
而是误报发生的唯一原因。

### 12.8 修复与实车结果（阶段 12）

修复：`painted_body_cross` 的命中段必须沿行驶方向
（`_nearest_seg_along_cos(seg, fwd) >= 0.5`），否则该角点不算命中。
**只加条件，不放宽任何既有阈值。**

离线（生产函数复算，两臂全 42 帧）：

| 臂 | 旧触发 | 新触发 | 全帧新增误触发 |
| --- | ---: | ---: | ---: |
| `xy6 off=0.0` | 14/14 | **0/14** | 0 |
| `xy6 off=-0.328` | 32/32 | **0/32** | 0 |

实车：

| 指标 | xy6 基线 | xy6 修复后 | known_line 基线 | known_line 修复后 |
| --- | ---: | ---: | ---: | ---: |
| `painted_body_cross` | 14 | **0** | 0 | **0** |
| `speed_cap=="body_cross"` | 14 | **0** | 0 | **0** |
| `lane_paired` | 22/43 | 7/55 | 54/54 | 19/19 |
| 停车帧（<0.2） | 36/43 | 47/55 | 10/54 | **1/19** |
| 最高速度 m/s | 2.511 | 3.298 | 7.12 | 8.34 |

**xy6 仍未达到 ≥20 s 巡航、0 停车**，而且停车帧反而上升。原因是车
**终于开出了感知范围**：帧 0-5 在基线里被 `body_cross` 按住，修复后正常
加速到 2.58 m/s、帧 7 达到 3.30 m/s（基线全程最高 2.51）；帧 8 起
`lane_paired` 掉到 0，`no_drivable_path` 接管 47 帧。这是 xy6 段本身的
感知/规划问题，与本修复无关（`body_cross` 与 `painted_body_cross` 都已归零）。

known_line 的 19 帧 vs 基线 54 帧**不是同一段路**（本次 40 s 因
`scenario_reference_exhausted` 提前结束），只作方向参考，不做同比。

### 12.9 遗留

1. **前视盲区导致真实骑线漏报**（§12.7 用例 B）。这是"前视单帧几何推断"
   的固有上限，需要多帧累积或鸟瞰投影，属后续阶段。
2. **`_order_world_polyline` 近端锯齿**影响所有漆线消费者，本阶段只在
   `painted_body_cross` 这一个消费点加了走向判据。
3. `MIN_SEG_COS` 不得下调到 0.3 以下（0.2 时会重新出现 1-2 帧误报）。

预注册与完整方案见 `docs/T16_STAGE12_PAINTED_BODY_CROSS_PREREG_20261126.md`。
