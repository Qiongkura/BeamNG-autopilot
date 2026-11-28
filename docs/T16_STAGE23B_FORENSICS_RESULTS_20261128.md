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

### 2.3 G-III（更正）：`pair_width_spread` 其实**有**，p50 2.23 m

首版本节写的是「本次遥测无 `spread` 字段，未取证」——**读错了字段层级**。
`pairing.py:934` 把 `pair_width_spread` 写在 `lane_pair_debug` 的**顶层**
（不是 `lane_pair_debug.result` 里面），47 个 `mode=pair` 帧全部有值：

| 量 | min | p25 | p50 | p75 | max |
|---|---|---|---|---|---|
| `pair_width_spread` | 0.25 | 1.13 | **2.23** | 3.46 | **5.28** |
| `pair_width_m` | — | — | **5.56** | — | 6.49 |

离散度中位数 2.23 m、最坏 5.28 m，而配对的 `span_m` 中位数是 26.88 m。
**这与 G-H2 一致**：`_resolve_pair_world_geometry` 在
`return geom, float(np.median(dw[vg]))`（`pairing.py:746`）里对**全部
有效站点**（`vg`，远达 26.88 m）取中位数，远端透视发散站点把宽度和
远端中心折线一起拉偏。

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

1. 缺陷 100% 在 `mode=pair`（47/47 帧宽度 ≥ 4.0 m，p50 5.56）。
2. 26 个推算帧（`centre_line_own_lane` 24 + `mirror_left` 2）宽度
   **全部恰好 3.5 m**，健康，阶段 24 不许影响它们。
3. `pair_width_spread` p50 **2.23 m**、max 5.28 m，而 `span_m`
   p50 26.88 m —— 远场发散足以解释宽度膨胀（G-H2）。

**可执行结论**：`width_near` 研究臂已存在、默认关闭、有单测。
阶段 24 的第一步是**跑 A/B**（`--pairing-research off` vs `width_near`，
同段路同配置），看 `pair_width_m` 的 p50 是否从 5.56 回到 3.5 附近，
且 26 个推算帧不受影响（G-VI）。**拿到那组数字之前不改默认值。**

**未证实**：G-H3（右侧色度误判）缺 `road_mask` 叠加与
`_yellow_right_ok` 的通过理由，不下结论。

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
| `pair_width_m` min / p50 / max | 4.34 / **5.56** / 6.49 | 4.12 / **4.71** / 5.43 |
| `pair_width_m` ≥ 4.0 的帧 | 47 / 47 | **67 / 67** |
| `pair_width_near_m` p50 | 无（分支未开） | **4.71** |
| 推算帧宽度集合 | `{3.5}` | `{3.5}` |

### 6.2 G-H2 被推翻

G-H2 的预测是「远端透视发散站点把宽度拉偏，只用近场站点定宽度即可
恢复到 3.5 m 附近」。实测：

1. **`pair_width_near_m` 的 p50 = 4.71，与整体 `pair_width_m` 的
   p50 = 4.71 完全相同。** 近场站点**本身**就是 4.71 m 宽——
   远场发散不是主因。
2. 即使只看近场，**67/67 帧仍然 ≥ 4.0 m**，离真值 3.5 还差 1.2 m。
3. 更糟的是 `width_near` 改变了**配对模式选择**：`pair` 从 47 涨到 67，
   `centre_line_own_lane` 从 24 压到 5。它不只是改宽度，它让本该走
   「中心线推算」（宽度恰好 3.5）的帧改走了「双线配对」（宽度 4.1–5.4）。

**所以 `width_near` 不能作为阶段 24 的修法。**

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
