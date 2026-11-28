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

### 2.0 符号约定（本文件第一版写反了，以本节为准）

`lane/pairing.py:779-783`：

```python
left_pool  = [c for c in cands if _cand_side(c) > 0.08]
right_pool = [c for c in cands if _cand_side(c) < -0.08]
```

`_cand_side`（L577-589）返回 `proj[:,1]` 的近场中位数，与
`left = np.array([-fwd[1], fwd[0]])` 同号。**所以 `+` 是自车左侧，
`-` 是自车右侧。**

`xy6` 的 `heading_rad = 2.9426`（168.6°，朝西偏南），美式靠右行驶。据此：

| `med_lat` | 身份 |
|---|---|
| `-3.24 … -2.95`（白） | **本车道右侧白边线** |
| `+0.56 … +0.92`（黄） | **本车道左侧中心黄线** |
| `+2.63 … +3.58`（黄） | **跨过中心黄线后的对向车道外侧**——绝不可作本车道边界 |

第一版把这三条全写反了（称 `-3.24` 为「左侧白线」、称 `+2.6..+3.6`
为「真正的本车道右线」）。**按第一版修会把车拉向对向车道。**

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
| `risk_closest_m` | 0.02–0.09 m（部分 0.22 / 0.54）→ **见 §2.2，不是威胁距离** |
| `min_ttc` | 0.01–0.11 s → **同上，被污染** |
| `n_object_obstacles` | **0**（22/22） |
| `closest_obs_m` | 999 或 9.0–11.2 m |
| `body_cov_observed_frac` | **0.0**（22/22） |
| `body_cov_status` | `unknown`（22/22） |

### 2.2 `risk_closest_m` / `min_ttc` 被 `RISK_ROADSIDE` 污染（本轮新发现）

`obstacle_risk.py:576-579`：

```python
out.items.append(item)
out.closest_m = min(out.closest_m, gap)          # 不分类别
if ttc is not None:
    out.min_ttc_s = (ttc if out.min_ttc_s is None
                     else min(out.min_ttc_s, ttc))   # 不分类别
```

`min()` 在**所有**类别上生效，包括 `RISK_ROADSIDE`。所以
`risk_closest_m = 0.02 m`、`min_ttc = 0.01 s` **不是**那个
`RISK_BRAKING` 障碍的距离/TTC——是路侧树/路缘在车旁掠过时的读数。
第一版据此推断「走的是 `closing > 0.5 and ttc <= 3.0` 那条分支」，
**前提就是脏的**。

### 2.3 分支可达性实测（推翻第一版 F-H1）

用真 `TrackedObject` + `assess_obstacles` 直接探（`pos=0`，`heading=0`，
`ego_speed=3.0`）：

| 输入 | `kind` | `why` |
|---|---|---|
| 走廊内 `gap=1.5 / 2.0 / 2.5` | `hard_collision` | `inside contact band` |
| 走廊内 `gap=3.5` | **`braking_obstacle`** | `closing, ttc 1.17s` |
| 走廊内 `gap=5.0 / 8.0`（`matches=1`） | `unknown` | `unconfirmed (1 frame(s))` |
| 走廊外 `lat=2.0…5.0` + 横向速度 | `unknown` | `intrude=True` |

**结论**：`RISK_BRAKING` 只在 `contact_m > 3.0`（接触带之外）时可达。
走廊内 `gap < 2.2` 的目标 100% 被 `hard_collision` 截获，走不到
`RISK_BRAKING`。所以第一版的 **F-H1（`along < 2.20` 且 `gap ≈ 0.02`
的贴脸聚类被算成 `RISK_BRAKING`）在代码路径上不可能成立**——已撤销。

### 2.4 待证假设（收窄为二选一）

**F-H1a**：走廊外但 `predicted_intrusion=True` 的路侧噪点。
L475/L556 用**当前**车门旁的纵向投影 `gap` 去算 `ttc` 与
`ttc_speed_cap`，而不是用它**真正进入走廊处**的弧长。车旁 5 m 的树在
横向速度下被判"将侵入"，然后用 0.02 m 级的旁向 gap 算出 0.01 s TTC。

**F-H1b**：走廊内 `3.0 < gap <= stop_gap_m` 的 `frames_seen=1` 单帧
未确认噪点。它因 `gap <= stop_gap_m` 跳过 `unconfirmed` 分支
（L548）直落 `RISK_BRAKING`。

注意 `_contradicted()` 仍**不参与**这两条分支——Antigravity 的这条
纠正与第一版一致，已独立复核成立。

### 2.5 23B 取证要求（只读，不改算法）

在遥测里新增一个**只读诊断块** `risk_debug`，仅当 `risk_n_braking > 0`
时发布，每条 `RISK_BRAKING` 障碍记录：

```
(track_id, category, gap, lateral, contact_m, ego_along_m, ego_lat_m,
 in_corridor, predicted_intrusion, frames_seen, lost, confirmed,
 vx, vy, closing, ttc, cap, why, grid_occ)
```

外加一个只统计 `RISK_BRAKING` / `RISK_HARD_COLLISION` 的威胁最近距离
（`threat_closest_m`），把 §2.2 的污染与真实威胁分开。

这是**遥测新增**，不参与任何决策，不改 `assess_obstacles` 的返回。

### 2.6 判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| F-I | 22 帧的 `RISK_BRAKING` 障碍 `in_corridor` / `predicted_intrusion` 分布 | 报出；直接区分 F-H1a 与 F-H1b |
| F-II | `contact_m` 分布 | 必须全部 `> 3.0`（否则说明分支定位错了） |
| F-III | `frames_seen` / `confirmed` 分布 | 检验 F-H1b |
| F-IV | `threat_closest_m` 与 `risk_closest_m` 的差值 | 报出；量化 §2.2 的污染幅度 |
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

### 3.2 逐帧候选（`lane_pair_debug.cands`，符号见 §2.0：**`+` = 左**）

| 帧 | `mode` | 配对宽 | 被选中的两条 | 同时存在的更远候选 |
|---|---|---|---|---|
| 0 | pair | 4.10 | **右**白 `-3.24`（span 8.1）+ **左**黄 `+0.56`（span 34.9） | — |
| 1 | centre | 3.50 | 右白 `-3.21` + 中心线，`right_kind=None`，`inferred=True` | 黄 `+2.96`（span 24.0）**在左侧 3 m 外**，被拒（正确） |
| 2 | pair | 4.35 | 右白 `-2.95` + 左黄 `+0.77`（span 8.9） | 黄 `+3.58`（span 24.9）**对向车道外侧** |
| 3 | pair | 4.41 | 右白 `-2.96` + 左黄 `+0.92`（span 7.3） | 黄 `+3.40`（span 27.2）**对向车道外侧** |
| 4 | pair | 4.68 | 右白 `-3.16` + 左黄 `+0.82`（span 6.3） | 黄 `+2.63`（span 27.5）**对向车道外侧** |
| 5 | centre | 3.50 | 右白 `-3.37`（span 25.6）+ 中心线，`inferred=True` | 黄 `+0.81`（span 1.8），被 `one_near_far_start` 拒 |

`-2.95…-3.24` 是**右**边线、`+0.56…+0.92` 是**左**中心黄线，两者配对
得到的 4.1–4.7 m 是「中心黄线到右侧白边线」的**物理宽度**，本身可能
就是对的（该路段含窄路肩实测近场宽度 p50 约 4.2–4.4 m）。
`+2.6…+3.6` 那一族在**左侧 3 m 外**，是对向车道外侧，**不是**本车道边界。

### 3.3 机制假设（已按 §3.1 / §2.0 收窄并改写）

**G-H1（撤销第一版）**：第一版说「选错了右侧线，真正的右线在
`+2.6..+3.6`」。**符号反了，且结论也反了**——按那个修法会把本车道
边界选成对向车道边界，把车拉向对向车道。

**G-H2（新，待 23B 证实）**：`pair_width_m` 的膨胀**不在近场**。
46 个 `mode=pair` 帧实测：

| 量 | p25 | p50 | p75 | max |
|---|---|---|---|---|
| `pair_width_m` | 4.76 | **5.17** | 5.79 | 6.47 |
| `pair_width_spread` | 0.79 | **1.91** | 3.20 | 5.10 |

即宽度本身离散度极大（spread 中位数 1.91 m、最坏 5.10 m），说明
`_resolve_pair_world_geometry`（`pairing.py:926-928`）取**全重叠段
（远至 35 m）中位数**时，远端透视发散站点把 `width` 和远端中心折线
一起拉偏了。**不是选错了线，是用远端发散站点定了宽度。**

**G-H3（新，待 23B 证实）**：46 个 `mode=pair` 帧的获胜对颜色分布
（按 `left_med`/`right_med` 最近的候选取色）：

| 组合 | 帧数 |
|---|---|
| `(yellow, white)` | 32 |
| **`(yellow, yellow)`** | **14** |

那 14 帧为 **22, 23, 25, 26, 27, 29, 30, 49, 50, 51, 52, 53, 54, 55**。
右侧那条在 `-2.0…-2.5 m`，色度上应是白线却被判成黄线并通过了
`_yellow_right_ok`（`pairing.py:783`）。这是**右侧色度误判**，
与 G-H2 是两个独立机制。

~~G-H3（span 1.8 m 的候选被选中）~~ **撤销**（第一版即已撤销）：第 5 帧
`pair_rejects = {'one_near_far_start': 1}`、`right_kind=None`、
`inferred=True`——那条 1.8 m 候选被拒了，宽度 3.5 是从中心线推算的。

### 3.4 为什么不能简单地禁掉单侧黄线 / 拉宽宽度带

1. 单侧黄线那 21 帧（`centre_line_own_lane`）宽度恰好 3.5 m、conf 0.83、
   span p50 34.5 m，是**健康**的。禁掉会让它们变 `no_drivable_path` 急停。
2. `mirror_*` 4 帧同样宽度 3.5 m，原理正确。
3. 所以修法只在 `mode=pair` 这一支：**按近场宽度一致性裁剪远端发散站点，
   并用近场宽度定 `width`**——而不是换一条线，更不是禁用黄线。

### 3.5 23B 取证要求（只读）

1. 对 `mode=pair` 且 `pair_width_m >= 4.0` 的帧，导出 `road_mask` 叠加
   全部 `cands`（含未选中的），标出获胜对。**至少 6 帧**，覆盖 §3.2 的表。
2. 导出 `_best_vision_pair` 的近场宽度序列与
   `_resolve_pair_world_geometry` 每个站点的宽度，逐站点看远端发散。
3. 报出 `pair_width_spread` 的分布，以及裁剪远端站点后 `width` 的变化。
4. 核查那 14 个 `(yellow, yellow)` 帧：右侧候选的实际像素颜色、
   `_yellow_right_ok` 的通过理由。**脚本必须直接 `import` 生产函数，
   严禁手抄投影/色度公式。**

### 3.6 判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| G-I | 近场宽度（`stations <= 8 m`）与 `pair_width_m` 的分布差 | 报出；这是 G-H2 的直接检验 |
| G-II | `mode=centre_line_own_lane` / `mirror_*` 的宽度 | **必须仍全部 = 3.5**（不许被本阶段影响） |
| G-III | `pair_width_spread` 分布 + 裁剪远端后的 `width` | 报出 |
| G-IV | 14 个 `(yellow, yellow)` 帧的右侧候选真实颜色 | 逐帧报出；检验 G-H3 |
| G-V | 取证新增字段不改任何配对决策 | 改前/改后 `pair_width_m` 逐帧相同 |
| G-VI | 25 个推算帧在阶段 24 修后仍为 3.5 m | 阶段 24 验收，不许变 `no_drivable_path` |

---

## 4. 不做

1. **不动 `HYSTERESIS_*`**（阶段 23A §6 已述：arc 切换是被迫，非迟滞不足）。
2. **不动 `RISK_*` 任何常量**。幽灵刹车的修法只能是几何/证据层面的，
   不许靠放宽 `RISK_TTC_BRAKE_S` / `RISK_MIN_CLOSING_MPS` /
   `RISK_CONTACT_BAND_M`。
3. **不用 `body_cov_*` 判车身足迹**。第一版曾提议用它，但
   `body_cov_observed_frac` 恒 0 是**已记录的预期行为**：
   `safety_monitor.py:1143-1161` 写明前视单相机最近可见地面在自车中心
   前方约 2.4 m，车体矩形全盲，`BODY_COV_MIN_OBS_FRAC` 会拒掉该样本。
   它不覆盖车体，自然不能当车身足迹的证据。**这条提议与 §2 自相矛盾，
   已删除。**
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
- 2026-11-28 **Antigravity 复核后的大幅纠偏（三处均为我的实质性错误）**：
  1. **符号全反**。`pairing.py:779-783` 的 `left_pool = _cand_side > 0.08`
     证明 **`+` 是左**。首版把 `-3.24` 称「左侧白线」、把 `+2.6..+3.6`
     称「真正的本车道右线」——**两处都反**，且按那个修法会把本车道边界
     选成对向车道外侧，把车拉向对向车道。新增 §2.0 钉住符号约定，
     重写 §3.2/§3.3。
  2. **F-H1 在代码路径上不可达**。真 `TrackedObject` 探针实测：走廊内
     `gap=1.5/2.0/2.5` 全部落 `hard_collision`，`gap=3.5` 才是
     `braking_obstacle`，`gap=5.0/8.0` 是 `unknown`。`RISK_BRAKING` 只在
     `contact_m > 3.0` 时可达，贴脸聚类走不到。撤销 F-H1，改为
     F-H1a（走廊外 `predicted_intrusion` 用当前 `gap` 算 TTC）与
     F-H1b（`3.0 < gap <= stop_gap_m` 的单帧未确认噪点）二选一。
  3. **`risk_closest_m` / `min_ttc` 被 `RISK_ROADSIDE` 污染**。
     `obstacle_risk.py:576-579` 的 `min()` 不分类别，34–77 个路侧杂物的
     0.02 m 读数污染了遥测。首版据此推断分支归属，前提就是脏的。
     新增 `threat_closest_m`（只统计 `RISK_BRAKING`/`RISK_HARD_COLLISION`）。
  4. **G 的机制改写**：宽度膨胀不在近场（`stations<=8m` 宽 p50 4.41 m），
     而在 `_resolve_pair_world_geometry` 取全重叠段中位数、远端透视发散
     （`pair_width_spread` p50 1.73 / max 5.10 m）；另有 14 帧
     `(yellow, yellow)` 疑似右侧色度误判。修法是裁剪远端发散站点，
     不是换线。
  5. 删除 §4 第 3 条自相矛盾的 `body_cov_*` 提法。
