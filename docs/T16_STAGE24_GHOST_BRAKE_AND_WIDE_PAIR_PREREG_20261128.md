# 阶段 23B/24：幽灵刹车与宽配对（2026-11-28，只读取证 + 预注册）

本文件是**预注册**。阶段 23B 只取证、不改代码；修法在阶段 24，
其判据以本文件冻结的取证结果为准。

## 0. 缘起

用户实测「走歪 + 乱刹车」。阶段 23A 已修完控制时效（tick 400 → 197 ms，
`no_control_slack` 归零），本轮处理剩下两条感知/决策缺陷。

数据：`logs/stage16/xy6_40s_nodqn.json`（71 帧 / 40.2 s / 123.2 m）。

## 1. 红线

1. **零安全语义变更**：不动 `RISK_*`、`HYSTERESIS_*`、`STALE_*`。
2. 阶段 24 的修法必须是**几何/证据正确性**修复，不得靠放宽阈值。
   任何"把门槛调松一点"的提议一律否决。
3. 感知不可用时合法降级只有：刹停、保持当前航向直行、落到路面安全点。
4. **有铺装路面时，土肩不得算作道路。**
5. 不许把「导航线/地图线 + 固定偏移」引入横向定位。横向参考只能来自感知。
6. 不 `git push`、不动模型权重、不碰跟踪器、不改 `temporal.py`。
7. 一个提交 = 一个模块。

---

## 2. 缺陷 F：幽灵刹车（22/71 帧）

### 2.1 取证

`reason == "obstacle stopping distance"` 共 **22 帧**，全部 `level=safe`，
车速 1.15–6.34 m/s（**车在正常行驶中被限速**，不是停车帧的附带现象）。

同帧字段：

| 字段 | 值 |
|---|---|
| `risk_kind` | `braking_obstacle`（22/22） |
| `risk_n_braking` | **1–3** |
| `risk_n_roadside` | **34–77** |
| `risk_n_unknown` | 0 |
| `risk_closest_m` | **0.02–0.09 m**（部分帧 0.22 / 0.54） |
| `min_ttc` | **0.01–0.11 s**（部分 0.86 / 1.41） |
| `n_object_obstacles` | **0**（22/22） |
| `closest_obs_m` | 999 或 9.0–11.2 m |
| `body_cov_observed_frac` | **0.0**（22/22） |
| `body_cov_status` | `unknown`（22/22） |

### 2.2 分支定位

`obstacle_risk.py:552-563` 的两条 `RISK_BRAKING` 入口：

```python
elif closing > RISK_MIN_CLOSING_MPS and ttc is not None \
        and ttc <= float(ttc_brake_s):
    kind = RISK_BRAKING
    why = f"closing, ttc {ttc:.2f}s"
elif treat_in_corridor:
    kind = RISK_BRAKING
    why = "stopping-distance bound"
```

实测 `min_ttc` 低到 0.01 s 且 `risk_closest_m` 0.02 m，说明走的是**第一条**
（`closing > 0.5 m/s` 且 `ttc ≤ 3.0 s`）。要同时满足「距离 0.02 m」与
「closing > 0.5 m/s」，那个 track 必须几乎贴着车且相对速度为正。

`_contradicted()`（只保护 `RISK_HARD_COLLISION` 分支）**不参与**这两条。
Antigravity 的这条纠正已独立复核成立。

### 2.3 待证假设（阶段 23B 的任务）

`_inside_ego`（`obstacle_risk.py:309-340`）只排除**中心点**落在
`|along| ≤ EGO_SELF_ALONG_M = 1.0` 且 `|lateral| ≤ HALF_WIDTH_M + EGO_SELF_MARGIN_M = 1.5`
窗口内的 track。

假设 **F-H1**：肇事 track 是车身/地面点云的聚类，其**中心**落在
1.0 m 窗口之外（例如 along = 1.2–2.0 m，仍在 `HALF_LENGTH_M = 2.20 m`
的车身范围内），于是逃过 `_inside_ego`，而 `ttc` 用 0.02 m 的 gap 算出 0.01 s。

~~假设 F-H2：`body_cov_observed_frac = 0.0` 是断链~~ **撤销**。
`body_cov_observed_frac = 0.0` / `body_cov_status = unknown` 是
**已记录的预期行为**，不是缺陷：`safety_monitor.py:1143-1161` 的
`_body_coverage_gate` docstring 写明，前视单相机最近可见地面在自车中心
前方约 **2.4 m**，车体矩形基本全盲，`BODY_COV_MIN_OBS_FRAC` 会拒掉这种
样本并如实发布 `observed_frac`。所以它不能用来反驳贴脸 track——
但这**不等于**那条证据链坏了，只是这条路由本就不覆盖该情形。

**结论**：F-H1 必须靠 `risk_debug` 的 `along_m` 直接证据来定，不能靠
`body_cov` 侧推。

### 2.4 23B 取证要求（只读，不改算法）

在遥测里新增一个**只读诊断块** `risk_debug`，仅当 `risk_n_braking > 0`
时发布，每条 `RISK_BRAKING` 障碍记录：

```
(track_id, category, along_m, lateral_m, vx, vy, closing_mps, ttc_s,
 frames_seen, confirmed, why, x, y)
```

外加 `body_cov_observed_frac` 的计算输入
（`body_cov_checked / observed / footprint / low_s` 现有四字段的中间量）。

这是**遥测新增**，不参与任何决策，不改 `assess_obstacles` 的返回。

### 2.5 判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| F-I | 22 帧的 `RISK_BRAKING` 障碍 `along_m` 分布 | 报出 p50 / p90 / max |
| F-II | 其中 `along_m < HALF_LENGTH_M (2.20)` 的占比 | 报出数值；这是 F-H1 的直接检验 |
| F-III | 其中 `category` 为车身边缘/地面类的占比 | 报出数值 |
| F-IV | F-H1 是否成立（`along_m < 2.20` 且 gap ≈ 0.02） | 布尔判定 + 数值证据 |
| F-V | 新增 `risk_debug` 不改变任何决策 | 改前/改后同一日志 `risk_kind` / `min_ttc` / `risk_closest_m` 逐帧相同 |

---

## 3. 缺陷 G：宽配对（`pair_width_m` 均值 4.64 m，真值 3.5 m）

### 3.1 取证：按配对模式切开，缺陷只在一支

`lane_pair_debug.mode` × `result.inferred` × `pair_width_m`：

| `mode` | 帧数 | `inferred` | 宽度 |
|---|---|---|---|
| **`pair`** | **46** | **False** | **全部 ≥ 4.0 m**（均值 4.64，max 6.47） |
| `centre_line_own_lane` | 21 | True | **全部恰好 3.5** |
| `mirror_right` | 3 | True | 3.5 |
| `mirror_left` | 1 | True | 3.5 |

**46 个宽帧全部是 `mode=pair` 的真配对**（两侧 `left_kind/right_kind` 均为
`solid`）。25 个推算帧（单侧黄线 / 镜像）宽度全部恰好 3.5 m，**没有缺陷**。

所以缺陷 G 只在「两侧都看到实线时的配对选择」这一支，与单侧黄线无关。

### 3.2 逐帧候选（`lane_pair_debug.cands`，`+ = 左`）

| 帧 | `mode` | 配对宽 | 被选中的两条 | 同时存在的更远候选 |
|---|---|---|---|---|
| 0 | pair | 4.10 | 白 `-3.24`（span 8.1）+ 黄 **`+0.56`**（span 34.9） | — |
| 1 | centre | 3.50 | L `-3.21` + 中心线，`right_kind=None`，`inferred=True` | 黄 `+2.96`（span 24.0, score 0.97），**被拒** |
| 2 | pair | 4.35 | 白 `-2.95` + 黄 **`+0.77`**（span 8.9） | 黄 `+3.58`（span 24.9, score 0.964） |
| 3 | pair | 4.41 | 白 `-2.96` + 黄 **`+0.92`**（span 7.3） | 黄 `+3.40`（span 27.2, score 0.961） |
| 4 | pair | 4.68 | 白 `-3.16` + 黄 **`+0.82`**（span 6.3） | 黄 `+2.63`（span 27.5, score 0.958） |
| 5 | centre | 3.50 | L `-3.37`（span 25.6）+ 中心线，`right_kind=None`，`inferred=True` | 黄 `+0.81`（span **1.8**），**被拒** |

### 3.3 机制假设（已按 §3.1 收窄）

**G-H1**：`med_lat ≈ +0.5…+0.9` 的那条黄线是**道路中心双黄线的近侧**，
不是本车道右线。它与左侧白线配对得到 4.1–4.7 m，横向跨到对向车道。
真正的本车道右线在 `+2.6…+3.6`（span 24–27 m，score 0.96–0.97）。

**G-H2**：配对在「近侧黄线 + 左白线」（宽 4.1–4.7，偏离 0.6–1.2 m）
与「远端黄线 + 左白线」（宽约 6.5 m 以上，偏离更大）之间，
选了前者——两个都不是 3.5 m，说明**评分里没有"必须落在车道宽度带内"
这一项**，只是就近配对。

~~G-H3（span 1.8 m 的候选被选中）~~ **撤销**：第 5 帧实测
`pair_rejects = {'one_near_far_start': 1}`、`result.right_kind = None`、
`inferred = True`——那条 1.8 m 的候选**被拒了**，宽度 3.5 是从中心线
**推算**出来的，不是配对结果。我把它当成"被选中的短候选"读错了。

### 3.4 为什么不能简单地禁掉单侧黄线 / 拉宽宽度带

1. 单侧黄线那 21 帧（`centre_line_own_lane`）宽度恰好 3.5 m、conf 0.83、
   span p50 34.5 m，是**健康**的。禁掉会让它们变 `no_drivable_path` 急停。
2. `mirror_*` 4 帧同样宽度 3.5 m，原理正确。
3. 所以修法是**在 `mode=pair` 这一支里选对右侧线**，不是禁用或放宽。

### 3.5 23B 取证要求（只读）

1. 对 `mode=pair` 且 `pair_width_m ≥ 4.0` 的帧，导出 `road_mask` 叠加
   全部 `cands`（含未被选中的），标出被选中的两条。**至少 6 帧**，
   覆盖 §3.2 的表。
2. 导出配对评分函数的**逐项分数**（宽度惩罚 / 跨度 / 置信度 / 颜色），
   解释为什么 `+0.56`（宽 4.1）赢过 `+2.96`（宽 6.3）。
3. 报出「被选中的右侧候选」与「其右侧更远候选」的 `med_lat` 差分布。
4. 确认 `pair_rejects` 的每个键在 46 个 `pair` 帧上的分布
   （`one_near_far_start` / `far_kind` / …），找出阻止正确配对的判据。

### 3.6 判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| G-I | `mode=pair` 帧的 `pair_width_m` p50 | 报出；真值 3.5，当前 4.71 |
| G-II | `mode=centre_line_own_lane` / `mirror_*` 的宽度 | **必须仍全部 = 3.5**（不许被本阶段影响） |
| G-III | 选中的右侧候选与其右侧更远候选的 `med_lat` 差 | 报出分布 |
| G-IV | `pair_rejects` 各键的帧数分布 | 报出；定位是哪条判据在挡正确配对 |
| G-V | 取证新增字段不改任何配对决策 | 改前/改后 `pair_width_m` 逐帧相同 |
| G-VI | 25 个推算帧在阶段 24 修后仍为 3.5 m | 阶段 24 验收，不许变 `no_drivable_path` |

---

## 4. 不做

1. **不动 `HYSTERESIS_*`**（阶段 23A §6 已述：arc 切换是被迫，非迟滞不足）。
2. **不动 `RISK_*` 任何常量**。幽灵刹车的修法只能是几何/证据层面的，
   不许靠放宽 `RISK_TTC_BRAKE_S` / `RISK_MIN_CLOSING_MPS` /
   `RISK_CONTACT_BAND_M`。
3. **不动 `_inside_ego` 的窗口常量**去"顺手扩大"——那是放宽安全过滤。
   若 F-H1 成立，正确修法是用**车身覆盖/足迹**判定（`body_cov_*` 那条链
   已经存在），而不是把窗口从 1.0 m 调到 3.0 m。
4. **不禁止单侧黄线**（§3.3）。
5. **不动 `temporal.py`、`obstacle_risk.py` 的分支顺序**（阶段 23A 已证
   顺序是正确的：走廊门在前救了 2026-09-20 的 144/144 停车）。

---

## 5. 阶段划分

- **23B（本轮）**：只读取证。新增 `risk_debug` 遥测块与配对候选导出，
  跑一次实车，产出 §2.5 / §3.5 的数值。**不改任何决策逻辑。**
- **24（下一轮）**：按取证结果修几何，预注册另立文件。

## 6. 变更记录

- 2026-11-28 首版。F 与 G 的数字取自 `xy6_40s_nodqn.json`。
- 2026-11-28 **收窄缺陷 G**。按 `lane_pair_debug.mode` 切开后发现：
  46 个宽帧**全部**是 `mode=pair` 的真配对；25 个推算帧
  （`centre_line_own_lane` 21 + `mirror_*` 4）宽度**恰好 3.5 m**，健康。
  原先「宽配对来自单侧黄线」的推断是错的，已改写 §3.1/§3.3。
  同时撤销 G-H3：第 5 帧那条 span 1.8 m 的候选是被 `pair_rejects`
  `one_near_far_start` **拒掉**的，宽度 3.5 是 `inferred=True` 推算值，
  不是配对结果——首版把它读成「短候选被选中」是错的。
