# CQ 闭环首跑失败诊断（2026-11-18）

> **性质**：**失败记录 + 根因定位**。按纪律，失败证据必须保留，不得美化。
>
> **结论：CQ 挂到 T16 闭环后完全无法驱动——三张地图（west/east/utah）
> 全部 `perception-unavailable`，车辆全程踩刹车、零位移。**
>
> **根因不是接线 bug，也不是地图选错，而是「评测集与闭环域完全不重叠」**：
> 57/57 个评测目录**全部是 `known_line` 合成场景**，从未在真实游戏道路上
> 验证过 CQ。闭环跑的是真实道路，CQ 的原生输出 `canon` 直接是 0。
>
> **责任矩阵已用 T16 同图对照锁定（§3.5）**：T16 在三张地图 100% 的 tick
> 都有标线像素（中位 60–543 px）并算出 placement target（18/17 次），
> CQ 只有 54%/0% 的 tick 有像素、target 合计 2 次。
> **域漂移在 CQ，不在闭环、不在出生点。**
>
> **但六个 run 都没有完成起步（§3.6）**：起步门要求 `lane_paired`，
> 161 个诊断 tick 全为 0，`src` 161/161 是 `perception-unavailable`。
> 这是**独立于模型的一层阻塞**：真实道路标线在 `_collect_candidates`
> 被成批拒掉，sensor 侧从未产生过 `LaneFrame`，任何 `--seconds` 都无效。

## 1. 事实：跑起来了，但车一步没动

启动命令（`--seconds 20` 冒烟）：

```pwsh
.\.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech \
    --map west_coast_usa --speed 7 --seconds 20 \
    --cq-model data\road_perception_models\cq_fast_s42\best.pt \
    --out I:\projects\tmp_stage3p\out_cq_smoke_20s.json
```

- **游戏正常启动**：`BeamNG.tech.x64` 9 个进程，主进程 4.2 GB。
- **CQ 模型正常挂载**：
  `HydraNet 语义感知已切换至 CQRoadSemanticHead: ... (backbone=resnet18, long_side=512)`
- **但感知持续判不可用**，每帧循环：

```
[fsd-drive] placement diag: src=perception-unavailable paired=None
            paired_meta=0 line_px=111 marks=0 body_cross=0.00
            centered=False lane_dev=None pair_mode=none pair_rejects=None
[fsd-drive] plc target=None dbg={'reason': 'min_pts(0<4)'}
[fsd-drive] painted-line placement unavailable; src=perception-unavailable
            lane_pts=0 canon=1 [solid/yellow/+12.93/n7]; holding brake
[fsd-drive] placement not ready; stopped, refreshing perception
```

**车全程 `holding brake`，零位移。** 脚本没有按 `--seconds 20` 退出，
在 `placement not ready` 里无限循环，被我手动终止。

## 2. 关键观测：`canon` 有 2 条线，但 `marks=0`

这两个数来自**两条独立的转换路径**，闭环走的是旧路径：

| 量 | 来源 | 实测 |
| --- | --- | --- |
| `canon=N` | `sem.meta["markings"]`（CQ 原生矢量化） | **1–2 条** |
| `marks=N` | `painted_line_markings(sem, ...)`（T16 旧路径） | **0 条** |
| `lane_pts` | `out.lane_ref` | 0 |

旧路径 `beamng_autopilot/vision/lanes.py:752` 读 `sem.masks["line"]`，
而 `CQRoadSemanticHead` 在 `beamng_bridge.py:204` 把它设成
`perc.lane_line_mask`（**只含纵向车道边界，剔除斑马线/箭头**），
再走 `_mask_to_markings`（`lanes.py:196`，`min_area=30 / min_height=18`）。

## 3. 根因：不是接线 bug，是场景分布不匹配

### 3.1 离线复现：同一路径能出 94 条，不是 0

`diag_marks_zero.py` 在 12 个 `known_line` 目录 × 36 帧上跑同一路径：

```
帧 36 / line_px 54,280
旧闭环路径 marks: 94
新矢量化路径 marks: 127
连通组件数: 102
丢弃原因: R:small_h 7 / R:small_area 2 / L:small_h 1   （仅 10 个）
```

**旧路径在离线数据上完全正常**（平均 2.6 条/帧）。
所以 `marks=0` **不是 `_mask_to_markings` 的 bug**。

### 3.2 闭环与离线的差异：标线像素少 10 倍

| | 离线 `known_line` | 闭环（italy 默认图） |
| --- | --- | --- |
| `line_px` / 帧 | **~1,500**（54,280 / 36） | **109–208** |
| 检出标线数 | 2–3 条/帧 | 1–2 条（`canon`） |
| 标线横向位置 | ±1.8 m 附近 | **+9 ~ +14 m（全在左侧远处）** |

**闭环的标线像素只有离线的 1/10**，且检出的两条线都在车左侧 9–14 米外
——这不是车道边界的位置。

### 3.3 决定性证据：**评测集 57/57 全是 `known_line` 合成场景**

**本项最重要的发现，推翻了前两节的假设。**

57 个有路面评测目录，按场景类型：

| 项 | 数量 | 占比 |
| --- | ---: | ---: |
| 含 `known_line`（专门画了标线的合成场景） | **57** | **100.0%** |
| 不含 `known_line`（真实游戏道路） | **0** | **0.0%** |

**评测集与闭环域完全不重叠。** 我在
`T16_CQ_METRIC_COMPARISON_20261118.md` 测到的近带 0.226 m，
以及全部分箱结果，**全部来自"专门为标线测试搭建的 decal 场景"**，
从未在真实游戏道路上验证过。

按地图分布（同 57 目录）：

| 地图 | 目录数 | 占比 |
| --- | ---: | ---: |
| **west_coast_usa** | **31** | **43.7%** |
| utah | 21 | 29.6% |
| east_coast_usa | 17 | 23.9% |
| italy | 2 | 2.8% |

### 3.4 三地图闭环对照（全部失败，机制相同）

为排除"地图选错"这一解释，用同一个模型 `cq_fast_s42` 跑三个地图：

| 地图 | 行数 | `line_px=0` 次数 | `line_px>0` 次数 | **`canon>0`（原生输出）** | `plc target` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `west_coast_usa` | ~90 | 多次 | 多次（109–208 px） | **1–2 条**（+9~+14 m） | 无 |
| `east_coast_usa` | 141 | 16 | 11 | **0 次** | 1 次（`line_lat=-3.79`, shift 2.5） |
| `utah` | 53 | 13 | **0** | **0 次** | 0 次 |

**关键：`canon` 是 CQ 的原生矢量化输出（`meta["markings"]`），
不经过 T16 的 `_mask_to_markings`。三个地图里 `canon>0` 基本为零。**

- **west**：只在 +9~+14 m 左侧捡到 1–2 条黄线（不是车道边界位置）；
- **east**：`canon` 全 0，仅一帧 `marks=2` 但 `line_lat=-3.79 m`
  （车被刷在路外，`shift` 被限到 2.5）；
- **utah**：`line_px>0` **零次**，彻底无输出。

**"跑的是只占 3% 的 italy 所以失败"不成立**——
`west_coast_usa` 是数据里占比最大（43.7%）的地图，同样失败。

### 3.5 T16 同图对照（责任矩阵，本项的判定性实验）

同一三张地图、同一 camera 参数（536×403）、同一 `--speed 7 --seconds 60`，
把模型换成 T16 `R0_s42_r1`（`scripts/m5_fsd_drive.py`，`lane-mode sensor --strict` 同约定）。

统计口径：`diag` = `placement diag` 行数（每 20 tick 一条）；
`px>0率` = 其中 `line_px>0` 的占比；`px中位` = 有像素 tick 的中位数；
`marks>0`/`canon>0`/`target` = 出现次数（`canon` = 各自语义头原生 `meta["markings"]`）。

| run | diag | px>0率 | **px中位** | marks>0 | canon>0 | **target** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CQ west | 45 | 100% | 152 | 4 | 39（+9~+14 m 错位） | **0** |
| CQ east | 37 | **54%** | 30 | 25 | **0** | 2 |
| CQ utah | 14 | **0%** | **0** | 0 | **0** | **0** |
| T16 west | 20 | 100% | **543** | 20 | 2（+1.11/−3.96 正确位） | **18** |
| T16 east | 19 | 100% | **60** | 1 | 0 | **17** |
| T16 utah | 26 | 100% | **152** | 0 | 4 | 1 |

**判定（对应预设的两分支）：**

1. **「T16 也 `line_px=0` → 出生点问题」被否掉**：T16 在三张地图的
   **每一个**诊断 tick 都有标线像素（100%），中位 60–543 px。
2. **「T16 能检出、CQ 不能 → 锁定 CQ 域漂移」成立**：
   - utah：T16 中位 152 px，**CQ 为 0 px**（全盲）；
   - east：T16 100% tick 有像素，**CQ 只有 54%**（中位 30 vs 60 px）；
   - west：两者都有像素，但 CQ 的原生 `canon` 落在 +9~+14 m（非车道位置），
     T16 落在 **+1.11 / −3.96 m（正确车道边界位）**；
   - **placement target**：T16 在 west/east 各算出 18/17 次，
     CQ 合计 2 次（0/2/0）。
3. **新增事实（如实）**：**六个 run 里没有任何一个完成 placement 起步**——
   连 T16 也是 `holding for the paired confirmation frame`（west 16 次 fits）。
   出生点横向偏移（`line_lat` −2.75~−3.96 m，`shift` 顶到 2.5 上限）在
   east/utah 两边都出现。所以本轮只判定"感知层"，**不判定"能开多远"**。
   **原推断"60 s 可能不够"已被 §3.6 推翻**：六个 run 的 161 个诊断 tick 里
   `lane_paired` 全为 0，加时长不可能改变结果。

**结论锁定：CQ 在真实游戏道路存在域漂移**——与 §3.3 的
"57/57 评测目录全是 `known_line`"互为因果：评测没覆盖的域，模型就没学过。

### 3.6 起步门是**结构性**不可达，不是超时（修正 §3.5 的原推断）

复核六份日志的 161 个 `placement diag` tick：

| 量 | 结果 |
| --- | --- |
| `paired=True` | **0 / 161（六跑全零）** |
| `src` | **161/161 全是 `perception-unavailable`** |
| `align_dbg`（`pose fits` 行） | **`{}` 空字典** |

三处代码把这条链钉死：

1. `fsd_drive.py:968` `_sensor_lane_is_centered` 第一行：
   `if src not in PLACEMENT_LANE_SRCS: return False` ——
   `perception-unavailable` 直接出局，"已居中"永远不成立。
2. `fsd_drive.py:923` `_pose_needs_alignment` 同一处早退，**且不写 `dbg`** ——
   所以 `pose fits the lane ({})` 这条日志**不代表位姿通过了几何校验**，
   只代表"没有车道帧可判"。west 的 18 次 `fits` 因此不是"差一帧确认"，
   是**判据根本没运行**。
3. `pairing.py:1242-1245`：`_collect_candidates` 返回空时置
   `mode="none"`。west 每个 tick 都有 `marks=1`，`canon` 曾出现 2 条
   （`thin/white/+1.11/n39`、`dashed/yellow/−3.96/n40`），位置与车道边界一致，
   **却零候选**。

**结论：问题不在"等得不够久"。** 加长 `--seconds` 不会改变任何一行。
真实断点是 **`_collect_candidates` 把真实游戏道路上的标线成批拒掉**，
`sensor` 侧从来没产生过 `LaneFrame`，于是两个起步判据都在第一行返回 False，
刹车永远不释放。而 `painted_line` 路径虽然算出了 `plc target`
（west 18 次，`line_lat≈1.12–1.15`，只差 0.36–0.39 m），
**它的结果只用于打印和 teleport 提示，不参与放行判定**。

**下一步的最小实验**：`_collect_candidates` 已经记录了
`debug["collect_drops"]`（按 `<kind>:<reason>` 计数，`pairing.py:302-321`），
但 diag 行没有打印它。给 `_print_placement_diag` 补 `marking_count` /
`collect_drops` / `collect_stats` 三个字段，跑一次 90 s 的 T16 west，
就能把"被哪条过滤器拒掉"变成具名事实，再决定是修缺陷还是承认能力缺口。
**在拿到这个具名原因之前，不调任何门槛。**

> **2026-11-19 已执行，结果见 `T16_REALROAD_STARTUP_BLOCKER_20261119.md`。**
> 具名结果：130/130 tick `mode=none`，标线跨度中位 **1.12–1.34 m**
> （门槛 1.5 m）；真实道路帧离线回放证明模型线概率覆盖到 ~18 m，
> 是**后处理三道筛子**（`filter_line_shape` / `appearance_gate_line` /
> 候选门的 bbox 长宽比）把远场删掉。**仍不调门槛**，按
> `T16_REALROAD_FARFIELD_GATE_PREREG_20261119.md` 的单因子判据执行。

### 3.7 分辨率假说已排除（本项做过验证）

我曾假设 536×403（闭环）vs 192×144（训练）的分辨率差异是原因。**已用实验排除**：

同一帧 `known_line` 图像缩放到三种尺寸，跑 `cq_fast_s42`：

| 输入尺寸 | `lane_px` | `road_px` | `instances` |
| --- | ---: | ---: | ---: |
| 192 × 144 | 776 | 9,643 | 2 |
| 320 × 240 | 2,171 | 26,728 | 2 |
| **536 × 403** | **6,049** | **75,392** | **2** |

**536×403 下 `lane_px` 比 192×144 多 7.8 倍，`instances` 都是 2。**
分辨率不是原因，模型在大图上工作正常——**前提是画面里确实有 `known_line` 那种标线。**

**这与 §3.3 完全吻合：模型不是在"看不清"，是画面里的道路标线与训练分布不同。**

## 5. 这一跑推翻了什么

### 5.1 推翻了"CQ 米制精度 0.226 m 可直接上车"的推论

我在 `T16_CQ_METRIC_COMPARISON_20261118.md` 测到的近带 0.226 m，
是在 **`known_line` 合成场景、192×144 分辨率**上测的。

**而 57/57 个评测目录全是 `known_line`（§3.3）。**
闭环跑的是真实游戏道路——**两类场景从未在同一把尺子下比较过。**

**那个数字不能外推到闭环。** 这不是精度不够，是**域不一致**。

### 5.2 推翻了"实车在环是充分必要条件已具备"的判断

上游文档说"你的严谨评估已经证明了 CQ 近场精度达标，这就具备了上车的全部充分必要条件"。

**实测：三张地图（west / east / utah），车一步没动。**

### 5.3 推翻了"换地图就能通"的假设（本项自己提出又自己否掉）

我一度认为"italy 只占 3%"是原因。**三图对照否掉了它**：
数据占比最大的 `west_coast_usa`（43.7%）同样失败，
`utah`（29.6%）连 `line_px>0` 都是零次。

## 6. 现在的真实阻塞（重新定位）

**不是"模型不会开车"，是"没有在真实游戏道路上验证过"这块空白。**

| 层 | 状态 | 证据 |
| --- | --- | --- |
| CQ 在 `known_line` 合成场景 | **已验证可用**（近带 0.226 m，身份 0.993） | 本会话前序测量 |
| CQ 在真实游戏道路（闭环） | **零输出**（`canon=0`, `line_px=0`） | §3.4 三图对照 |
| T16 在闭环 | 历史上有过（91% 白线塌陷，但能跑） | `ROAD_PERCEPTION_RESULT_20261118.md` |
| 时序滤波 | 未做 | — |

**必须先补的缺口：一个"真实游戏道路 + 有标线真值"的评测集。**
没有它，任何"CQ 能不能开车"的判断都缺依据。

## 7. 下一步（按成本从低到高，都可执行）

1. **【最便宜，可立刻做】用 T16 模型跑同样三张地图做对照**：
   如果 T16 能在闭环里跑起来、CQ 不能，那就锁定了"CQ 在真实游戏道路失效"。
   如果 T16 也不能，那是**闭环/出生点/场景本身**的问题，与模型无关。
   **这一步能把责任边界彻底划清。**
2. **【中成本】用 `--scenario-json` 构建 decal 标线场景**：
   让闭环道路的标线与 CQ 训练分布一致。这样能跑通，但**只证明了
   "已知场景能跑"，不证明跨域**。
3. **【高成本，但真需要】采集一批真实游戏道路帧 + 标线真值**，
   补进评测集，重新测 CQ 的米制精度。
4. **【架构层】让闭环走 CQ 原生路径**：
   `meta["markings"]` 是 CQ 的强项，但闭环的 `painted_line_markings`
   不读它。这是接线问题，**不是本次失败的主因**（`canon` 本身就是 0）。

## 8. 纪律与产物

- **失败证据完整保留**：CQ 三图 `out_cq_smoke_20s.log` / `out_cq_east.log` /
  `out_cq_utah.log`，T16 三图 `out_t16_west.log` / `out_t16_east.log` /
  `out_t16_utah.log`，未删除、未修改。
- **如实记录"车一步没动"**，不包装成"部分成功"。
- **不声称闭环验证通过**。
- **自己提出的假说自己否掉**（分辨率 §3.7、地图占比 §5.3、
  "60 s 可能不够" §3.6），不因为好听就留下。
- **不改代码**：只新增诊断脚本 `diag_marks_zero.py`。
- **手动终止进程**：三轮脚本均未按 `--seconds` 退出，
  用 `taskkill /PID <pid> /T /F` 终止，已确认 BeamNG 进程归零。
- **未提交、未推送**。

## 9. 复现

```pwsh
# CQ 三图闭环（每轮均无法自行退出，需手动 taskkill /T /F）
foreach($m in 'west_coast_usa','east_coast_usa','utah'){
  .\.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech `
      --map $m --speed 7 --seconds 60 `
      --cq-model data\road_perception_models\cq_fast_s42\best.pt
}

# T16 同图对照（责任矩阵用；--seg-model 显式指定 R0_s42_r1）
foreach($m in 'west_coast_usa','east_coast_usa','utah'){
  .\.venv\Scripts\python.exe scripts\m5_fsd_drive.py --runtime tech `
      --map $m --speed 7 --seconds 60 `
      --seg-model logs\m5_seg\seg_model_matbal_redesign_R0_s42_r1\best.pt
}

# 离线诊断（不需游戏）
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\diag_marks_zero.py
```
