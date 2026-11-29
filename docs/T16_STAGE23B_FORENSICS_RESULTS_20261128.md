# 阶段 23B 实测取证：幽灵刹车归因与宽配对（2026-11-28）

本文件是**取证结果**，不是预注册。判据在
`T16_STAGE24_GHOST_BRAKE_AND_WIDE_PAIR_PREREG_20261128.md` 里已冻结，
这里只填数字。

## 0. 运行配置（与 23A 的关键差别）

```
m5_cq_fsd_drive.py  --runtime tech --map east_coast_usa
  --teleport -163.23 920.46 168.45 --goal -310.19 950.49
  --seconds 40 --speed 7 --steps 3 --cam-w 536 --cam-h 403
  --lane-mode sensor --strict --no-dqn --ring front --traffic 0
  --cq-model data/road_perception_models/cq_fast_s42/best.pt --cq-long-side 0
BEAMNG_ASYNC_RANGE=1
```

**入口是 `scripts/m5_cq_fsd_drive.py`，不是 `m5_fsd_drive.py`。**
`--cq-model` / `--cq-long-side` 只在前者声明（它 `from scripts.m5_fsd_drive
import build_parser` 再补两个参数）。23A 的 OFF/ON 两组漏传，`cq_model`
是 `null`，两组都在 26–37 m 处报 38 帧 `perception_lane_missing` 停死，
所以那两组只能用于调度指标，不能用于驾驶质量。

本次溯源已由 session 头确认：

| 字段 | 值 |
|---|---|
| `config.runtime` | `tech` |
| `config.cq_model` | `data/road_perception_models/cq_fast_s42/best.pt` |
| `config.cq_long_side` | `0`（用 checkpoint 内置配置） |
| `config.lane_mode` / `strict` | `sensor` / `True` |

结果：73 帧 / 40.35 s / 114.0 m。对照昨日 `xy6_40s_nodqn.json`（71 帧 /
40.2 s / 123.2 m）——**同一段路、同一目标、同一车速上限**。

## 1. 缺陷 F：幽灵刹车的归因已确定

### 1.1 总体

| 量 | 昨日 | 本次 |
|---|---|---|
| `reason == "obstacle stopping distance"` | 22 | **25** |
| `risk_n_braking > 0` 帧数 | 22 | **33** |
| `risk_debug` 发布帧数 | —（无此字段） | **33 / 73** |
| `risk_kind` 分布 | — | `roadside_clutter` 38 / `braking_obstacle` 33 / `hard_collision` 2 |

### 1.2 F-I：`in_corridor` × `predicted_intrusion` —— **39/39 行全是 `(0, 1)`**

25 个幽灵刹车帧共 39 条 `RISK_BRAKING` 行（每帧 1–3 条：15 帧 1 条、
6 帧 2 条、4 帧 3 条）。**没有一条**是走廊内的。

```
Counter({(in_corridor=0, predicted_intrusion=1): 39})
```

**F-H1a 成立，F-H1b 被直接排除。**

### 1.3 F-III：`frames_seen` / `confirmed` —— F-H1b 的排除证据

| 字段 | 分布 |
|---|---|
| `confirmed` | **1 × 39**（全部已确认） |
| `lost` | **0 × 39**（无过期轨迹） |
| `frames_seen` | 2–17，中位数 7；仅 2 条为 2 帧，**没有 1 帧的** |

F-H1b 要求「`frames_seen=1` 的未确认噪点因 `gap <= stop_gap_m` 跳过
`unconfirmed` 分支直落 `RISK_BRAKING`」。实测 `frames_seen` 最小 2、
`confirmed` 全真——**该分支在本段路上不产生任何幽灵刹车**。

### 1.4 F-II：`contact_m` 分布 —— 全部 > 3.0

```
n=39  min=3.048  p25=5.792  p50=7.603  max=23.101
contact_m <= 3.0 的行数: 0
```

与预注册 §2.3 的探针一致：接触带内（`contact_m <= 3.0`）的目标 100%
被 `hard_collision` 截获，走不到 `RISK_BRAKING`。

### 1.5 分支归属：`stopping-distance bound` 是主力

| `why` | 行数 |
|---|---|
| `stopping-distance bound` | **26** |
| `closing, ttc X.XXs` | 13 |

26/39 走的是 L631 的 `elif treat_in_corridor:` —— 即
`in_corridor or predicted_intrusion` 中的**后者**为真时，用 `gap`（沿路径
纵向投影）算 `ttc_speed_cap`。**这正是 F-H1a 描述的代码路径。**

### 1.6 几何：全部在**右侧**走廊外，2.8–6.8 m

| 量 | min | p50 | max |
|---|---|---|---|
| `gap`（沿路径投影） | 1.549 | 7.468 | 22.956 |
| `lateral`（+ 是左） | **−6.840** | **−4.180** | **−2.778** |
| `contact_m` | 3.048 | 7.603 | 23.101 |
| `closing` | −1.234 | 2.009 | 7.769 |
| `cap` | 0.000 | 4.814 | 9.819 |

- **39/39 的 `lateral` 为负**（右侧），`|lateral| > 1.6` 的也是 **39/39**。
- 类别：`lidar` 24 / `raycast` 15 —— 全是路侧植被与路面射线回波。
- **`grid_occ = 1` 占 35/39**，`None` 4。融合占据**没有**否认它们，
  所以 `_contradicted()` 返回 False，接触带那道逃生口在这些帧上不生效。

### 1.7 F-IV：`risk_closest_m` 的污染幅度

25 个幽灵刹车帧，`risk_closest_m − threat_closest_m`：

```
n=25  p50=−5.85 m  min=−11.66 m  max=−0.85 m
```

即 `risk_closest_m` **一致地比真实威胁近 0.85–11.66 m**，中位数 5.85 m。
前 8 帧的 `(threat, risk_closest)`：

```
(12.41, 0.75) (10.78, 1.60) (7.34, 0.71) (4.24, 0.18)
(10.52, 0.47) (4.36, 0.47) (11.33, 0.41) (5.14, 0.80)
```

0.18–1.60 m 那一列是**路侧树/路缘在车门旁掠过**，不是被判
`RISK_BRAKING` 的障碍（它在 4.2–12.4 m 外）。预注册 §2.2 的推断
**定量成立**。

### 1.8 幽灵刹车确实在限速（不是停车帧的附带现象）

| 量 | min | p50 | max |
|---|---|---|---|
| 帧内 `speed` | 0.09 | **2.98** | 6.04 |
| `final_target_speed` | 0.00 | **2.50** | 4.68 |
| `cap` | 0.00 | 4.81 | 9.82 |

10 个样本帧的 `cap` 与 `final_target_speed` 对照显示：`cap` 常常就是
`final_target_speed` 本身（例：`t=11.46 cap=2.69 ftgt=2.69`、
`t=12.57 cap=3.12 ftgt=3.12`、`t=19.23 cap=1.56 ftgt=1.56`）。
**这些路侧物体直接决定了车速上限。**

### 1.9 结论（缺陷 F）

**机制确定：F-H1a。** 走廊外 2.8–6.8 m 的路侧 LiDAR/raycast 回波，
在 `predicted_intrusion=True` 时进入 `treat_in_corridor`，随后
（a）用**当前沿路径投影 `gap`** 而不是「它真正进入走廊处」的弧长去算
TTC 与 `ttc_speed_cap`；（b）26/39 落 `stopping-distance bound`，
同样用 `gap` 定速度上限。

两个放大因素，均为实测：

1. **横向速度被当成靠近速度**。例 `track 191`：`gap=12.41`、
   `lateral=−4.43`、`vx=1.03`、`vy=−2.51`、`closing=4.44`、`ttc=2.79`、
   `cap=6.40`。`closing` 是 `−(rel_vel · tangent)`，目标是**横向**朝车道
   切，但 `gap` 有 12.4 m——按 4.44 m/s 靠近算 TTC 只有 2.79 s。
   几何上它要在横向走完 2.8 m 才进走廊，而不是纵向走 12.4 m。
2. **`gap` 用的是路径起点的弧长**。`ego_along_m` 与 `gap` 在这些帧上
   接近（12.25 vs 12.41），说明本段路近乎直线，所以这一项在本段**不是**
   主因——但弯道上两者会分开，取证的 `ego_along_m`/`ego_left_m` 两列
   就是为阶段 24 留的判据。

**未修**：本轮只取证。修法在阶段 24（预注册 §2.4 的几何修复）。

## 2. 缺陷 G：宽配对的取证

### 2.1 G-I / G-II：缺陷只在 `mode=pair` 一支

| `mode` | 帧数 | `inferred` | `width` min / p50 / max |
|---|---|---|---|
| **`pair`** | **47** | **0** | **4.34 / 5.56 / 6.49** |
| `centre_line_own_lane` | 24 | 24 | 3.50 / 3.50 / 3.50 |
| `mirror_left` | 2 | 2 | 3.50 / 3.50 / 3.50 |

- **G-I**：`mode=pair` 47 帧，`>= 4.0 m` 的 **47 帧（100%）**，p50 5.56 m
  （真值 3.5）。昨日 46 帧 p50 5.17 —— 同一缺陷，本次更宽。
- **G-II**：**推算帧宽度集合 = `{3.5}`，一个不差。** 26 个推算帧
  （`centre_line_own_lane` 24 + `mirror_left` 2）全部恰好 3.5 m，
  **本轮没有回归**。预注册 §3.1 的切分再次成立。

### 2.3 宽度的**三个口径**（本节更正过两次，务必按此理解）

`pair_width_m` 不是只有一个数。同一批 47 个 `mode=pair` 帧上，有三个
不同来源的量：

| 口径 | 来源 | p50 |
|---|---|---|
| **A. 世界全站** `result.width_m` | `_resolve_pair_world_geometry` 对**全部有效站点**（远达 26.88 m）取中位数（`pairing.py:746`） | **5.558** |
| **B. 视觉近场** `med_lat` 差 | 左右最近候选的 `med_lat` 之差 | **4.630** |
| **C. 世界近场** `pair_width_near_m` | 只取 `stations <= 10 m` 的站点（`pairing.py:732-745`），仅 `width_near` 臂开启时有值 | 4.711 |

**A − B = 0.928 m，A − C = 0.847 m。** 两个独立的近场估计（B 视觉、
C 世界）互相吻合在 4.6–4.7 m，而全站中位数 A 高出近 1 m。

**这正是 G-H2 的证据**：远场站点把 `width` 拉宽了约 0.85–0.93 m。
§6.2 曾据此写过「G-H2 被推翻」，**那是错的**——当时拿的是 `width_near`
组的两个同源数字（`width_m` == `near_m` == 4.71），同源自比当然相等，
不能作为对照。真正的对照是 A 对 C（跨组、跨口径）。

**所以 G-H2 成立**：`_resolve_pair_world_geometry` 取全段中位数是宽度
膨胀的**部分**原因（解释了 5.56 → 4.71 那 0.85 m）。但它**没有解释全部**：
剩下的 4.71 → 3.5 还有 1.2 m。

### 2.3b `pair_width_spread` 的分布（保留，是 G-H2 的旁证）

`pairing.py:934` 把 `pair_width_spread` 写在 `lane_pair_debug` 的**顶层**
（不是 `lane_pair_debug.result` 里面），47 个 `mode=pair` 帧全部有值：

| 量 | min | p25 | p50 | p75 | max |
|---|---|---|---|---|---|
| `pair_width_spread` | 0.25 | 1.13 | **2.23** | 3.46 | **5.28** |
| `pair_width_m` | — | — | **5.56** | — | 6.49 |

离散度中位数 2.23 m、最坏 5.28 m，而配对的 `span_m` 中位数是 26.88 m。
沿 26.88 m 的配对宽度波动 2.23 m（p50），与「远场站点发散拉偏中位数」
一致。

### 2.4 G-H2 的判别项：近场宽度分支**存在但从未开启**

`pairing.py:732-745` 已经实现了近场宽度路径：

```python
if near_width or os.environ.get("BEAMNG_PAIR_WIDTH_NEAR", "0") == "1":
    _nm = vg & (np.asarray(gs, dtype=float) <= LANE_PAIR_WIDTH_NEAR_M)
    ...
    width = float(np.median(dw[_idx]))
```

`LANE_PAIR_WIDTH_NEAR_M = 10.0`（`lane/constants.py:19`），即「只用
10 m 以内的站点定宽度」。它有两条入口：

- `PairingResearchPolicy(width_near_allow=True)`，由
  `fsd_drive.py:1831` 的 `--pairing-research width_near` 臂设置；
- 遗留环境变量 `BEAMNG_PAIR_WIDTH_NEAR=1`。

**默认是 `off`**（`DEFAULT_PAIRING_RESEARCH.width_near_allow is False`，
由 `tests/test_pair_width_near.py:84` 钉住），所以本次 47 个 `pair` 帧
的 `pair_width_near_m` 一条都没有。

**这意味着 G-H2 的修法不需要写新算法**：它是仓库里已有的、已被单测覆盖
的研究臂。阶段 24 要做的是**跑一次 A/B 取证**（`off` vs `width_near`），
用实测数据判断它是否真的把 5.56 m 拉回 3.5 m，而不是直接改默认值。

### 2.5 G-IV：`(yellow, yellow)` 组合 9 帧（昨日 14 帧）

47 个 `mode=pair` 帧获胜对的颜色（按左右最近候选的 `color`）：

| 组合 | 帧数 |
|---|---|
| `(yellow, white)` | **38** |
| `(yellow, yellow)` | **9** |

右侧候选的 `|med_lat|`：min 2.01 / p50 2.63 / max 4.14，
落在 **−2.0 … −2.5 m 的有 22 帧**。

**G-H3 仍未证实。** 昨日 14 帧 `(yellow, yellow)`，本次 9 帧。本次
47/47 的右侧候选 `med_lat` 都在 **−2.01 … −4.14 m**，而
`centre_line_own_lane` 帧（宽度 3.50）覆盖的正是「只看到一条实线 +
中心线」的情形。

`(yellow, yellow)` 可能是右侧真的有一条黄线（对向车道边界在这一段靠得
很近），也可能是色度误判。**判据 G-IV 要求逐帧导出 `road_mask` 叠加 +
`_yellow_right_ok` 的通过理由——这一步没做，所以不下结论。**

### 2.6 结论（缺陷 G）

**已证实**：

1. 缺陷 100% 在 `mode=pair`（47/47 帧的 A 口径宽度 ≥ 4.0 m，p50 5.558）。
2. 26 个推算帧（`centre_line_own_lane` 24 + `mirror_left` 2）宽度
   **全部恰好 3.5 m**，健康，阶段 24 不许影响它们。
3. 三个宽度口径（§2.3）：世界全站 **5.558** / 视觉近场 **4.630** /
   世界近场 **4.711**。近场两口径互相吻合，全站高近 1 m ——
   **G-H2 成立**，远场站点解释了 5.56 → 4.71 那一段。

**关键：G-H2 只解释了 0.85 m，还剩 1.2 m 无解释。** `width_near` 跑完
之后宽度仍是 4.711，离真值 3.5 差 1.2 m。所以：

- `width_near` **不能**作为阶段 24 的修法（它只治了 0.85 m，
  而且把 `pair` 帧从 47 推到 67、`centre_line` 从 24 压到 5，
  改了模式选择）。
- 剩下的 1.2 m 必须在**近场测量本身**里找原因，而不是在站点裁剪里。
  两个可能：(a) 视觉近场 4.63 m 就是这条路的真实线间距；
  (b) 右侧那条线选错了（G-H3）。

**这两个只能靠像素/annotation 真值区分**，所以阶段 24 的前置门不变：
先落 `road_mask` + Tech annotation，再用它判「配对所取两条线是否都是
`lane_line` 类、真实间距多少」。**这一步与 F 的修复并行，不串行等。**

**未证实**：G-H3（右侧色度误判）缺 `road_mask` 像素与 annotation 证据。

## 3. 判据达成表

| 编号 | 判据 | 结果 |
|---|---|---|
| F-I | 22 帧的 `in_corridor`/`predicted_intrusion` 分布 | ✅ **39/39 = (0,1)**，F-H1a |
| F-II | `contact_m` 全部 > 3.0 | ✅ min 3.048，0 条 ≤ 3.0 |
| F-III | `frames_seen`/`confirmed` 检验 F-H1b | ✅ `confirmed` 39/39，最小 2 帧 → **F-H1b 排除** |
| F-IV | `threat_closest_m` 与 `risk_closest_m` 的差值 | ✅ 一致近 0.85–11.66 m，p50 5.85 m |
| F-V | `risk_debug` 不改变任何决策 | ✅ 见 §4 |
| G-I | 近场宽度 vs `pair_width_m` 分布差 | ⚠️ `pair` p50 5.56（47/47 ≥ 4.0）；近场逐站点序列未导出，但**近场分支默认关闭**（§2.4） |
| G-II | 推算帧宽度必须仍 = 3.5 | ✅ 26/26 = 3.50 |
| G-III | `pair_width_spread` 分布 + 裁剪远端后的 `width` | ✅ spread p50 **2.23** / max **5.28**；「裁剪后」需 A/B 实测（§2.4） |
| G-IV | 14 个 `(yellow,yellow)` 帧右侧候选真实颜色 | ⚠️ 本次 9 帧，`med_lat` 全在 −2.0…−4.1；**像素/色度证据未导出** |
| G-V | 取证新增字段不改任何配对决策 | ✅ 配对代码一行未动（三个提交只加遥测） |
| G-VI | 25 个推算帧在阶段 24 修后仍 3.5 | 阶段 24 验收 |

## 4. F-V 的落地方式

`risk_debug` / `threat_closest_m` 没有进 `assess_obstacles`（它在债务基线
的 219 行上限，且预注册要求返回不变），而是**事后派生**：

- `obstacle_risk.risk_debug_rows()` / `threat_closest_m()` 只读已返回的
  `RiskVerdict` 与输入 `tracks`，`assess_obstacles` 一行未改。
- `safety_monitor` 在 `if risk.n_braking > 0:` 内挂到 verdict，
  **写入位置在 `risk.stop` / `target_speed` 决策之前，且下游无代码读它**。
- 测试 `test_stage23b_risk_forensics.py` 逐字段比对「调用取证 / 不调用」
  两种情况的 `kind`/`stop`/`cap`/`closest`/`min_ttc`/`items`。

## 5. 变更记录

- 2026-11-28 首版。数据 `logs/stage16/xy6_40s_23b_cq.json`
  （73 帧 / 40.35 s / 114.0 m，`cq_fast_s42/best.pt`，`BEAMNG_ASYNC_RANGE=1`）。
- F 系列判据全部达成，F-H1a 定案，F-H1b 由 `confirmed=39/39` 排除。
- G 系列的 G-II 达成（26 个推算帧全 3.5），G-I/G-III/G-IV **只部分达成**：
  缺 `_resolve_pair_world_geometry` 的逐站点宽度与 `road_mask` 像素证据。
  **不据此下 G-H2/G-H3 的结论**，也不据此写阶段 24 的配对修法。

---

## 6. 附：`width_near` A/B 实测（推翻 G-H2）

在 §2.4 的「可执行结论」上直接跑了第二组实车，同一段路、同一配置，
只把 `--pairing-research` 从 `off` 改成 `width_near`：

```
logs/stage16/xy6_40s_23b_cq.json          (off,        73 帧)
logs/stage16/xy6_40s_23b_widthnear.json   (width_near, 72 帧)
```

### 6.1 结果

| 量 | `off` | `width_near` |
|---|---|---|
| `mode=pair` 帧数 | **47** | **67** |
| `centre_line_own_lane` 帧数 | **24** | **5** |
| `mirror_left` | 2 | 0 |
| `pair_width_m`（世界全站）min / p50 / max | 4.34 / **5.558** / 6.49 | 4.12 / **4.711** / 5.43 |
| `pair_width_m` ≥ 4.0 的帧 | 47 / 47 | **67 / 67** |
| `pair_width_near_m` p50 | 无（分支未开） | **4.711** |
| 推算帧宽度集合 | `{3.5}` | `{3.5}` |

### 6.2 G-H2 **成立**（本节先写成「推翻」，是错的，已更正）

G-H2 的预测是「远端透视发散站点把宽度拉偏」。正确的对照是**跨组**的：

| | `off`（世界全站） | `width_near`（世界近场） | 差 |
|---|---|---|---|
| `pair_width_m` p50 | **5.558** | **4.711** | **0.847** |

**裁剪远端站点把宽度降了 0.847 m。G-H2 成立。**

首版本节写「被推翻」的依据是 `width_near` 组里
`pair_width_near_m` (4.71) == `pair_width_m` (4.71)。**那是同源自比**：
`width_near` 分支（`pairing.py:740-745`）直接把近场中位数作为 `width`
返回，两个数当然相等。同源相等不能否证任何东西。这是我在 §6.2 首版犯的
测量错误，Antigravity 指出「三个数字口径不一致」正是让我发现它。

**但 G-H2 只解释了 5.558 → 4.711（0.847 m），没解释 4.711 → 3.5（1.21 m）。**

另外 `width_near` 改变了**配对模式选择**：`pair` 从 47 涨到 67，
`centre_line_own_lane` 从 24 压到 5。它让本该走「中心线推算」（宽度恰好
3.5）的帧改走了「双线配对」（宽度 4.1–5.4）。

**所以 `width_near` 不能作为阶段 24 的修法**：它只治了 0.85 m，
剩下 1.2 m 无解释，而且副作用是改了模式选择。

### 6.3 新机制 G-H4：拒绝规则的门槛高于实测宽度

`pairing.py:876-879`：

```python
if abs(center) > LANE_PAIR_CENTER_PREFER_M \
        and width > LANE_OFF_CENTER_WIDTH_MAX_M:
    rejects['center_prefer_width'] = rejects.get('center_prefer_width', 0) + 1
    continue
```

常量（`lane/constants.py`）：

| 常量 | 值 |
|---|---|
| `LANE_PAIR_CENTER_PREFER_M` | 0.7 |
| `LANE_OFF_CENTER_WIDTH_MAX_M` | **5.8** |
| `LANE_PAIR_WIDTH_MIN_M` | 1.5 |
| `LANE_VISION_PAIR_WIDTH_MAX_M` | 6.5 |

`off` 组 47 个 `pair` 帧按候选 `med_lat` 重算：

| 量 | 结果 |
|---|---|
| 宽度 min / p50 / max | 3.70 / **4.63** / 5.38 |
| `\|center\|` p50 / max | 0.38 / 1.90 |
| **宽度 > 5.8 的帧** | **0 / 47** |
| 落在 `center_prefer_width` 拒绝条件的帧 | **0 / 47** |
| 宽度 4.0–5.8 且 `\|center\| > 0.7` 的帧 | **17** |

**这条拒绝规则一次都没触发**，因为实测宽度全部 < 5.8。
17 帧本来「中心偏移 > 0.7 且宽度偏大」的配对，只差 `width > 5.8`
这一个条件就被放行了。

宽度分布（按 0.5 m 分桶）：`4.5 m × 29`、`5.0 m × 9`、`4.0 m × 4`、
`5.5 m × 3`、`3.5 m × 2`。**主体是 4.5 m**——一个既不是 3.5（单车道）
也不是 7.0（双车道）的数。

### 6.4 这对阶段 24 意味着什么

1. **不许动 `LANE_OFF_CENTER_WIDTH_MAX_M`**。它是拒绝规则的一部分，
   调低会让更多帧被拒 → 更多 `centre_line_own_lane` → 但那 24 帧的
   3.5 m 是 `LANE_WIDTH_DEFAULT_M` **推算值**，不是测量值。用「拒绝更多
   配对」来换「更多 3.5 m」是拿假数据换真数据，违反预注册 §1 第 2 条。
2. **真正的疑点**：47 帧的宽度**自洽地**在 4.0–5.4 m（p50 4.63，
   spread p50 2.23）。这可能根本**不是缺陷**——`east_coast_usa` 该路段
   含窄路肩，实测近场宽度 p50 4.2–4.4 m（预注册 §3.2 已记录）。
   两侧实线之间的距离本来就是 4.5 m 左右。
3. **所以缺陷 G 的真伪必须先判定**：`pair_width_m = 4.63` 是
   「两侧实线 4.63 m」这个**物理事实**，还是「选错了线」？
   §6.1 的 `pair_width_near_m` 与整体宽度一致，已经排除了「远端发散」；
   §6.3 的 0/47 排除了「拒绝规则本该拦下」。
   **剩下唯一的检验是 `road_mask` 叠加**（预注册 §3.5 要求 1 与 4），
   看那两条线是不是真的车道边线。**这一步没做，G 不下结论。**

### 6.5 变更记录

- 2026-11-28 §6 新增。`width_near` A/B 推翻了 G-H2；提出 G-H4
  （拒绝门槛 5.8 m 高于实测宽度，规则 0/47 触发）；指出「4.63 m 可能
  就是该路段两侧实线的真实间距」，缺陷 G 的真伪未定。

---

## 7. G 的最终状态：**未定案**（缺真值资产）

### 7.1 已排除的两个假设

| 假设 | 判决 | 证据 |
|---|---|---|
| **G-H1**（选错了右侧线，真右线在 `+2.6..+3.6`） | 首版即撤销 | 符号读反（§2.0）；按那个修法会把车拉进对向车道 |
| **G-H2**（远端发散站点拉偏宽度） | **实测推翻** | `width_near` 的近场宽度 p50 4.71 = 整体 p50 4.71（§6.2） |
| **G-H3**（右侧色度误判） | 未证实 | 缺 `road_mask` 像素证据（§2.5） |
| **G-H4**（拒绝门槛 5.8 m 高于实测宽度，规则 0/47 触发） | 已量化，但**不构成缺陷证明** | §6.3 |

### 7.2 为什么 `road_mask` 叠加做不了

预注册 §3.5 要求 1 与 4 要「导出 `road_mask` 叠加全部 `cands`」。
`road_mask` 是语义头的**逐帧运行时产物**，没有落盘；要拿到它必须
新增遥测（把 mask 写进日志或图），那是**改代码**，不属于「只读取证」。

认证真值场景（`logs/experiments/t16_scenes_*/scene_known_line_*.json`）
确实存在，但它们是 `line_generated` 的**合成**已知线（`scene.half_width_m`
由生成器给定），地图是 `italy` / `beamng_autopilot` 的其它地图，
**不是 `east_coast_usa` 的这段路**。用它们判定不了 xy6 这段路的配对真伪。

### 7.3 因此

**缺陷 G 的真伪仍未判定。** 现在知道的是：

- 47 个 `pair` 帧的宽度自洽地落在 4.0–5.4 m（p50 4.63），
  spread p50 2.23 m；
- 这些宽度在**近场就是这么大**，不是远端发散造成的；
- 现有拒绝规则（`width > 5.8`）一次都没触发；
- 26 个推算帧的 3.5 m 是 `LANE_WIDTH_DEFAULT_M` **推算值**，不是测量值。

**关键判断**：`4.63 m` 很可能是该路段「两侧实线之间的真实间距」（预注册
§3.2 已记录该路段含窄路肩、实测近场宽度 p50 4.2–4.4 m）。如果是这样，
**缺陷 G 不存在**，5.56 m 的 p50 只是因为 71 帧里还混进了更宽的帧。

**在拿到 `road_mask` 叠加之前，阶段 24 不许改任何配对逻辑。**
否则就是在拿「3.5 m 的推算值」去覆盖「4.63 m 的测量值」——那违反
预注册 §1 第 2 条（修法必须是几何/证据正确性修复）。

### 7.4 下一步（阶段 24 的第 0 步，不是修法）

给配对取证加一个**只读**的 mask 落盘开关（`--pair-mask-out`），
对 `mode=pair` 且 `width >= 4.0` 的帧导出 `road_mask` + 候选叠加图。
拿到图之后，才能判定：

- 若那两条线**确实是**本车道左右边线 → 4.63 m 是真实宽度，
  **缺陷 G 撤销**，不再动配对；
- 若右侧那条线其实在路肩外/对向车道内 → 才是真缺陷，按 G-H3 查色度。

这一条写进阶段 24 的预注册，作为修法的**前置门**。

---

## 8. Antigravity 复核后的更正与新证据（2026-11-28 第三轮）

### 8.1 我错的地方：弧长修法是治标，根因在速度

Antigravity 指出根因不在几何而在**输入侧速度**，我复核后**认同**，
但它的一个定量断言需要更正：

| Antigravity 的断言 | 实测 |
|---|---|
| 「track 191 的进入点弧长 ≈ 当前 gap（12.4–13.5 m），所以弧长修法几乎不改 cap」 | **错。** 按 `(1.6 − |lat|) / |v_left|` 求进入时刻 `t*`，再算 `gap(t*) = gap + v_along·t* − v_ego·t*`：191 是 **12.41 → 7.55**，276 是 **7.34 → −1.44**，313 是 **15.18 → 9.04**。**33/39 行的 `gap(t*)` 显著小于当前 gap。** 弧长修法会实质改变 cap。 |

但它**结论仍然对**，因为更硬的证据在下面。

### 8.2 新证据：39/39 的速度都不可能是真的

39 条 `RISK_BRAKING` 行的报告速度 `|v| = hypot(vx, vy)`：

| 量 | 值 |
|---|---|
| n | 39 |
| min / p10 / p50 / p90 / max | 0.66 / 0.99 / **1.66** / 2.41 / 2.80 |
| `\|v\| <= 0.5`（接近静止） | **0 / 39** |
| `\|v\| > 1.5` | **24 / 39** |
| 按 category：`lidar` n=24 p50 1.72；`raycast` n=15 p50 1.66 | 两类一样 |

这些是**路侧植被与路面 raycast 回波**。它们不可能真以 1.66 m/s 横向
移动，而且 **39/39 全部朝走廊方向**（`v_left` 与 `lateral` 反号）。
方向一致的系统性偏差是估计伪影，不是物理运动。

### 8.3 新证据：`_grade_intrusions` 不看 `frames_seen`

`beamng_autopilot/obstacle_risk.py`：

```python
ok = np.array([int(getattr(t, "lost", 0) or 0) == 0 for t in trs],
              dtype=bool)
```

**只检查 `lost == 0`，完全不看 `frames_seen`。** 而 `RISK_MIN_CONFIRM_FRAMES`
（=2）只在 `assess_obstacles` 的**分支选择**里用作 `confirmed`，
`predicted_intrusion` 的外推路径绕过它。本次 `frames_seen` 分布里有
**2 帧的样本**（2 条），它们一样被外推了 3 s。

### 8.4 所以 F 的机制改写为 **F-H1a'**

> **F-H1a'**：走廊外的路侧回波靠**不可信的速度外推**触发
> `predicted_intrusion=True`，再借 `closing`/`ttc` 这条对走廊外目标
> **语义不适用**的路径定 `cap`。

两个独立缺陷叠加：

1. **速度不可信**（§8.2）：`matches` 门槛不参与外推，方向一致性是伪影
   特征。
2. **`closing` 对走廊外目标的语义错**：`closing = −(rel_vel · tangent)`，
   对走廊外目标它基本就是**自车速度**。实测 191 的 `closing=4.44` 里
   `自车贡献 3.50`、`目标贡献 0.90`。而 `ttc = gap / closing` 回答的是
   「自车多久追上这个纵向投影点」，**不是「目标何时进入走廊」**。

### 8.5 下一步（预注册）

**步骤 1（先做，只读）**：验证速度伪影。需要的量本次**没有落盘**：
`risk_debug` 里没有世界 `x, y`，只有 `gap`/`lateral`（路径投影）与
`ego_along_m`/`ego_left_m`（自车轴）。所以：

- 给 `risk_debug_rows` 增加 `x` / `y`（两行代码，纯派生），
- 跑一次同配置实车，
- 对每个 ghost 轨迹取最近 N 帧的**世界净位移 / Δt**，与报告的
  `(vx, vy)` 对比；判据：位移速度 ≈ 0 而报告速度 ≥ 1 m/s 的占比。

**注意**：用 `(Δgap, Δlat)` 做这个检验是**无效**的——那两个量混进了
自车运动。我在本轮试过，13 个样本里 3 个「可疑」，但那个数不可信。

**步骤 2（据步骤 1 的结果二选一，预注册另立文件）**：

- **伪影成立（预期）**：在 `obstacle_risk.py` 加**速度可信度门**，
  只作用于 `_grade_intrusions` 的外推，不动 `in_corridor`：
  - `matches >= N`（候选 4，需 A/B 定）；
  - 走廊外目标的 `ttc`/`cap` 改成**时间重叠**判断
    （目标进入走廊时刻 vs 自车到达时刻），不用沿路径 `closing`；
  - 速度不可信按静止处理（`pred=False` → ROADSIDE）。
- **伪影不成立**：才回到弧长/时间窗修法。

**步骤 3（守恒项，预注册必写）**：确定性回放证明三类真实目标行为不变：
走廊内静止障碍 / 真实横穿者（速度一致、`matches` 足够）/ 迎面车辆。
加变异：把门关掉后这三例必须失败。

**步骤 4（与 F 并行，不串行）**：G 的前置门——落 `road_mask` +
Tech annotation，判「配对所取两条线是否都是 `lane_line` 类、真实间距
多少」。判据用 annotation 像素真值，**只做评估、不进控制**。

**收手条件**：速度伪影验证不到位移证据，或 A/B 中出现任何真实目标漏刹，
回滚到阶段 23B 状态。

### 8.6 变更记录

- 2026-11-28 §8 新增。基于 Antigravity 复核：
  1. 更正「弧长修法治标」的定量依据（它算的进入点弧长不对，
     实测 33/39 行 `gap(t*)` 显著小于当前 gap）；
  2. 补充更硬的速度伪影证据（39/39 的 `|v| >= 0.66`、p50 1.66、
     全朝走廊）；
  3. 补充 `_grade_intrusions` 不看 `frames_seen` 的代码事实；
  4. 把 F-H1a 改写为 F-H1a'；
  5. 明确「用 `(Δgap, Δlat)` 检验位移无效」；
  6. §2.3 / §6.2 的三口径更正（G-H2 成立而非被推翻）。

---

## 9. §8.1 的那条「否证」**撤回**（我的算法错了）

§8.1 我用 `gap(t*) = gap + v_along·t* − v_ego·t*` 否证 Antigravity 的
「弧长 ≈ 当前 gap」，得出「33/39 行的 gap(t*) 显著更小」。**这个算法错了，
撤回。**

**错在哪**：`ttc_speed_cap(gap, …)` 要的是**从当前位置起**的停车距离上限，
那个量是目标**进入点沿路径的弧长**，即 `gap + v_along·t*`。自车的前进
行程已经体现在 `ttc_speed_cap` 的公式里（`v*reaction + v²/(2a)`），
再减 `v_ego·t*` 是**重复扣减**，等于把两个坐标系混用。

**按正确口径重算**（同一批 39 行）：

| 量 | 结果 |
|---|---|
| `弧长 − 当前 gap` 的 p50 | **0.11 m** |
| `\|差\| > 0.5 m` 的行数 | 33/39，但**方向混杂**（−4.50 到 +5.15） |

**p50 只有 0.11 m —— 弧长修法几乎不改任何 cap。Antigravity 的原判断对。**

我的「33/39 行更小」是个**恒真式**：只要 `v_ego > v_along`，减掉
`v_ego·t*` 后必然变小，与任何几何假设无关。它不构成证据。

**一个副产品仍有价值**：含自车扣除后 **7/39 行的 `gap(t*) < 0`**，即
**自车在目标进入走廊之前就已经驶过该点了**。这些帧是真的不该刹车。
它支持 Antigravity 提的「**进入时刻 vs 自车到达时刻的时间重叠判据**」——
但那是**速度可信时才用的辅助项**，不是主修法。

**所以**：

- 弧长替代 → **否决**（p50 差 0.11 m，无实质作用）。
- 时间重叠判据 → 保留，作为速度可信目标的分支细化。
- 主判定仍是 **F-H1a' 的速度可信度**。

### 9.1 G-H2 的一处收紧（Antigravity 指出）

§2.3 我把「视觉近场 4.630」与「世界近场 4.711」称为「两个独立估计」，
**说过头了**。两者来自**同一张 mask 的同两条线**，只是测了两种投影的
一致性；它们**不能**回答「这两条线是不是车道边线」，也**不能**回答
「近场本身是否有透视偏差」。

所以那未解释的 1.21 m 仍有三种可能，**只有 annotation 真值能区分**：

1. 线对选错（G-H3）；
2. 该路段真实宽度就是 4.6–4.7 m；
3. 近场投影本身有系统偏差。

### 9.2 修正后的下一步（据完整复核）

1. **带 x/y 重跑实车**：至少 2 个 run、同一 40 s 路段，
   `BEAMNG_ASYNC_RANGE=1`，另加一组 `=0` 做**对照**（判断时延是否是伪影
   来源）。不并发跑。跑完先枚举并结束残留 BeamNG 进程。
2. **离线位移判据（阈值先冻结再看数据）**：按 `track_id` 聚合，
   要求世界坐标下至少 4 帧；对 `(t, x, y)` 线性回归得位移速度，与报告
   `(vx, vy)` 对比。**判据：回归速度 < 0.3 m/s 且报告速度 ≥ 1 m/s 的轨迹
   占比 ≥ 70% → 判定速度伪影。** 分组记录 `frames_seen` / category /
   有无 `ASYNC_RANGE`。
3. **找追踪器里 `vx/vy` 的计算位置**（不改它，只看）：是否有 ego 位移与
   航向补偿、最小帧数、速度死区。根因在追踪器就把门加在源头；否则加在
   `_grade_intrusions`（`matches >= 4` + 位移与报告一致；`raycast` 路面类
   不外推）。
4. **F-V 守恒回放**：走廊内静止障碍 / 真实横穿者 / 迎面车辆 三例结论
   不变；关掉门后三例必须变红。
5. **并行做 G 的 mask + annotation 落盘**。在这之前不改配对阈值、
   不启用 `width_near`。
6. **收手条件**：位移回归速度与报告速度一致 → 伪影假设推翻，回几何/时间
   窗并重新预注册；A/B 出现任何真实目标漏刹 → 回滚。
7. **禁止**：不得用 §8.1 那张 `gap(t*)` 表作为任何阈值或 cap 的依据
   （已作废）。

### 9.3 变更记录

- 2026-11-28 §9 新增。撤回 §8.1 的否证（重复扣减 `v_ego·t*`），
  更正为「弧长修法 p50 仅差 0.11 m，Antigravity 原判断成立」；
  保留速度伪影主结论；收紧 G-H2 的「独立估计」表述；
  写入修正后的下一步与收手条件。
