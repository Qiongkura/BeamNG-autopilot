# 阶段 34 r3 归因更正：不是融合自锁，是经典 CV 兜底 + 右缘色度误判

> 日期：2026-12-01。**本文更正 `T16_STAGE34_LIVE_20261201.md` §1/§3.2/§3.3/§7 的归因。**
> 那份文档里的「融合层镜像自锁」结论**是错的**，已由 Antigravity 141 步独立核查
> 与我的复现共同推翻。不重写 `e638c96` 历史（其后已有三个已验证提交且 37 个
> 提交未推送），以本文为准。

## 1. 我错在哪

### 1.1 第一版（已被我自己推翻）

「r3 的 49% PU 是 `conf 0.29 < LANE_MIN_CONF` 的合法 fail-closed」。
→ 实测 34 个带 vision 的 PU 帧，conf 是 `0.29 / 0.381 / 0.5 / 0.645 / 0.654 / 0.655`
混杂，高置信度帧同样判 PU。**该假设作废。**

### 1.2 第二版（已被 Antigravity 推翻）

「`_vision_mirror_keeps_reference` 用 0.6 m 容差把 vision 镜像永久绑定在未配对
LiDAR 走廊上，31/36 帧归因于此」。

→ **不存在这个自锁。** 我按这个假设写了完整修复（state 连续帧计数 + 层级释放）,
写完跑测试发现**第 3 帧起 vision 就赢了**——说明这个几何下 hold 本来就能自愈,
我加的逻辑是多余的。已整体 `git checkout` 撤销，工作树无残留。

逐帧复核（`s34_live_r3`）：

| i | vision | chosen | 解释 |
|---|---|---|---|
| 26 | unusable | lidar | 走廊在位 |
| 27 | **usable, paired, conf 0.654** | lidar | hold 第 1 帧 |
| 28 | **usable, paired, conf 0.655** | lidar | hold 第 2 帧 |
| 29 | usable, paired, conf 0.800 | **vision** | hold 第 3 帧切换 |
| 36 | usable, paired, conf 0.645 | lidar | 孤立 1 帧（35/37 不可用）|
| 44 | usable, paired, conf 0.639 | lidar | hold 第 2 帧，45 掉空 |
| 54 | usable, paired, conf 0.636 | **vision** | hold 第 3 帧切换 |

`LANE_FUSION_HOLD_FRAMES = 3` 精确吻合。**这是设计中的抗闪跳窗口，不是自锁。**

那 27 帧 unusable 里，**25 帧因 `_cap_mirror_conf` 钳到 0.29、2 帧为 None**，
根本进不了 `_select_lane_source` 的任何视觉分支——谈不上被镜像容差否决。

## 2. 真实机制（三条叠加）

### 2.1 四趟实车全程在跑经典 CV，从未用过分割模型

**实测**（这条是本轮最重要的发现）：

| 检查 | 结果 |
|---|---|
| `s33_live_r1/r2/r3`、`s34_live_r1/r2/r3` 的 `session.json` `seg_model` | **全部 `None`** |
| `logs/m5_seg/seg_model/best.pt`（`default_model_path` 指向） | **不存在** |
| `logs/stage16/s34_mask_r3/*_line.npy` | **14/14 全零**（`sum=0, max=0`） |
| `logs/m5_seg/` 下已训练的 checkpoint | v14_utah_line、v15_foldA/B/C、ablation_A1 等多个**存在** |

即：所有实车验收的感知都来自经典 CV 兜底，**学习到的分割头一次也没上过场**。
过去所有阶段（含 s33/s34）的 PU / 配对数 / 边界质量，都是**经典 CV 的成绩**。

**这不等于「模型没用」**——模型从未被加载，无法据此评价模型。但也意味着
「PU 49% 是模型感知能力不足」这类说法没有依据，因为根本没有模型参与。

### 2.2 白色右边缘确实存在，但被色度误判成 yellow

同一坐标（车停在 `(-186.35, 924.76)`）在 r3 里，−1.3~−1.8 m 的**本车道右边缘
被检出 20 次**：

| 帧 | near_med | 检出颜色 | 结果 |
|---|---|---|---|
| i=12 | −1.37 | **white** | `sensor` 成功 |
| i=29 | −1.63 | **white** | `sensor` 成功 |
| i=67 | −1.57 | **white** | `sensor` 成功 |
| i=70 | −1.39 | **white** | `sensor` 成功（`centre_line_own_lane`）|
| i=71 | −1.54 | **white** | `sensor` 成功 |
| i=17/18 | −1.37 / −1.28 | **yellow** | 被 `_yellow_right_ok` 拒（需 ≤ −1.5）|
| i=48 | −1.45 | **yellow** | 同上被拒 |
| i=59 | −1.41 | **yellow** | 同上被拒 |
| i=27/28/36/44 | −1.61~−1.68 | yellow | **通过**（≤ −1.5）|

**同一条物理线，被检出为 white 的 5 帧全部成功，被标成 yellow 的帧在 −1.28~−1.45
时因差 0.05–0.22 m 够不到 −1.5 门槛而失败。** 这解释了「同一位置时好时坏」：
成败取决于检测抖动的横向落点，而不是路况本身。

颜色来自 `lanes.py:689` `_chain_color` 的比例投票（链上足够比例像素落在 HSV
黄色先验内即判 yellow）。**这个误判在像素级尚未验证**（见 §4）。

### 2.3 r3 整趟偏右 0.7–0.8 m，导致左侧单边镜像被钳

r3 在 i=10–13 跑到 `y=924.45..924.76`（同路线 r1/r2 更靠左）。U-34-2 把左回正
舵角钳在 ±0.15 后，车停在偏右位置，左边界落在 `+3.20..+3.65 m`，单侧左镜像中心
`1.75 m > LANE_VISION_MIRROR_CENTER_MAX_M = 1.0` → `_cap_mirror_conf` 钳到 0.29
→ `lane_frame_usable` 判否。

**这一环的拒绝是正确的**：左侧 3.5 m 的线镜像出的中心偏左 1.75 m，不该用于定车道。

## 3. 结论修正

| 项 | 原结论（错）| 更正 |
|---|---|---|
| r3 49% PU 根因 | 融合层镜像自锁 | 经典 CV 兜底 + 右缘色度误判 + 偏右停滞 |
| 阶段 35 头号项 | 打破 `_vision_mirror_keeps_reference` 自锁 | **撤销**；改为「装回已过门的分割模型做单因子对照」 |
| `lane_frame_usable` / `LANE_SHORT_PAIRED_SPAN_M` | 疑似过严，该放宽 | **不改**。那 4 帧 `usable` 本就是 `True`，早已走通短配对分支 |
| `_single_mirror_frame` 的 `left_kind=None` | 疑似用不上短配对通道 | **不改**。它产 `paired=False`，走的是 2.0/3.0 m 门槛，与 6.0 m 无关 |

**不许为迁就经典 CV 放宽** `_cap_mirror_conf`、`LANE_VISION_MIRROR_CENTER_MAX_M`、
`LANE_PAIRED_VISION_MIN_SPAN_M`、`_yellow_right_ok`（Antigravity 明令）。

## 4. 未验证 / 明确不声称

- **色度误判的像素级证据尚未取得。** 目前只有 telemetry 层面的颜色标签差异，
  没有对 `s34_mask_r3` 对应帧做 HSV 复核。在拿到之前不得声称「是 HSV 先验误判」，
  只能说「检出颜色在同一位置的帧间不一致」。
- **模型装回后 PU 是否下降未知。** 没有任何一次实车带过 `--seg-model`。
- **s33 r3 的 4% 与 s34 r3 的 49% 差异**：两趟都无模型，但 s33 r3 有 14 帧
  `centre_line_own_lane`、s34 r3 只有 5 帧。差异来源仍未完全归因。

## 5. 下一步（按 Antigravity 裁定顺序）

1. 本文作为独立 `docs:` 提交（含 `INDEX.md`）。
2. **审计「为什么默认路径没有 checkpoint」**：确认 `logs/m5_seg/` 下哪个已过门
   checkpoint 应承担 `--seg-model`，或说明为何未部署到 `logs/m5_seg/seg_model/best.pt`。
3. 「带部署模型 vs 无模型经典 CV」单因子对照，看 `unknown:kind` 与右缘错色是否消失。
4. 横向控制「误差收敛但 `steer_pre_authority` 恒定 −0.42」（r3 i=19–23）单独立项。
5. `no drivable path` 滑行出铺装（r2 i=13，0.291 m @ 0.095 m/s）单独立项。
