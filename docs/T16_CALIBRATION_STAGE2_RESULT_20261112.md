# T16 独立物理标定 Stage 2 结果（4 站，2026-11-12/13）

> 预注册：`T16_CALIBRATION_STAGE2_PREREG_20261112.md`。本文记录
> Stage 2 live（4 站 × 12 姿态 × 4 视角 × 2 帧 = 384 帧）与联合拟合。
> 产物只写 `logs/m5_seg/calibration_live/` 与
> `proving_diagnostics/`；**不写池、不重导出、不改门禁/阈值/模型、
> 不训练/评测/晋级**。文中的 `NOT_IDENTIFIED` 是预注册判据下的标签，
> 不是“真实相机不可标定”。

## 1. 结论摘要

- **采集成功**：4 站（S1/S2/S3/P）各一个 attempt，各 **96 帧**，
  全部 `EVIDENCE_READY`；TOD 读回 `12:00:00` 匹配，天气读回
  `null`（无雨/雾预设，按项目口径即 clear），`engine_gone=true`、
  `ownership_verified=true`。单实例串行，站间无并发。
- **可用样本 360 个**（每站 90）：每站每视角仍有 **12 个有效姿态**；
  每站丢弃 6 个 `cal_roll` 线位样本（右线 p00–p03/p08、左线 p04，
  `insufficient_measurements`），`cal_roll` 仍有 18 个线位样本/站，
  高于预注册下限 16。丢弃是预注册允许的“漆像素不足”路径，已计数。
- **按预注册判据：`NOT_IDENTIFIED`，`reason=site_holdout`**。
  留一站 4 折中位 **0.0704–0.0720 m**（判据 ≤0.05）、最大
  **2.5632–2.5782 m**（判据 ≤0.10），全部不通过。
- 全数据 9 参数拟合：中位 **0.07147 m**、最大 **2.57778 m**，
  条件数 **7.439**。按视角：`cal_high` 0.0495/0.1311、
  `cal_roll` **0.3076/2.5778**、`front_main` 0.0746/0.3507、
  `front_narrow` 0.0748/0.3435。
- 留一姿态组：中位 0.0577–0.3619 m、最大 0.1466–4.6596 m，
  五组最大全部 >0.10；留一视角：`cal_high` 0.047/0.138，
  `cal_roll` 1.177/9.579，`front_main` 0.153/0.574，
  `front_narrow` 0.131/0.541。
- `fx` 剖面 ±5% 比值：`cal_high` 0.27/1.15、`cal_roll` 1.02/1.21、
  `front_main` 0.43/1.20、`front_narrow` 0.30/1.19，**均 <2×**；
  且多个视角在 0.9–0.95× 处残差反而低于联合拟合值（非单调）。
- **主因是 `cal_roll` 的 +2 m 右线样本**：p09–p11（18 m、横向 +2 m、
  yaw −6/0/+6°）的测量值随深度从约 +0.7 m 漂到 +2.1 m；联合
  最小二乘把 `fx_cal_roll` 推到 **395.36（+25.0%，上界）**、
  `cx_cal_roll` 推到 289.98，仍留下 2.5 m 残差。这些大残差主导
  cost，污染共享 `gz` 与前视角。
- **事后三视角诊断（非预注册，排除 `cal_roll`）**：全数据中位
  **0.02084 m**、最大 **0.08975 m**；留一站四折中位
  **0.0151–0.0223 m**、最大 **0.0437–0.0950 m**，四折全部满足
  ≤0.05/≤0.10；但留姿态最大仍有 0.1039/0.1127 m（>0.10），
  `front_main`/`front_narrow` 的 ±5% 剖面仅 1.16–1.52×（<2），
  因此同判据下仍是 `NOT_IDENTIFIED`（`pose_holdout`）。
- **边界**：R-5 仍 `UNKNOWN`；P4 未进入；`training_qualified=false`；
  默认门禁/阈值/模型/池不变。本次没有建立“相机内参已标定”，也没有
  把右线偏移归因为内参误差。

## 2. 执行与证据

| 站点 | attempt | 帧数 | 状态 | 环境读回 | 清理 |
| --- | --- | ---: | --- | --- | --- |
| S1 | `attempt_ero9d3nk` | 96 | `EVIDENCE_READY` | TOD 12:00:00 匹配；weather null | `engine_gone` / `ownership_verified` |
| S2 | `attempt_k1afd4pa` | 96 | `EVIDENCE_READY` | 同上 | 同上 |
| S3 | `attempt_9jli0kgd` | 96 | `EVIDENCE_READY` | 同上 | 同上 |
| P | `attempt_y0nh683y` | 96 | `EVIDENCE_READY` | 同上 | 同上 |

- 场景/站点：`gridmap_v2` + `proving_lane`；每站 `--site` 独立
  attempt、独占 manifest/result、逐帧 SHA-256 清单。
- 姿态：10/14/18/26 m × 横向 0 × yaw 0，加 18 m × 横向
  {−2,0,+2} m × yaw {−6,0,+6}°，去重后 12 个；每姿态每视角 2 帧，
  落稳 0.6 s。
- 视角：`front_main`（65°）、`front_narrow`（35°）、`cal_high`
  （65°，z=2.2 m，pitch −8°）、`cal_roll`（65°，roll +12°）。
  `cal_high`/`cal_roll` 只存在于 `CALIBRATION_RING`，不进入生产
  八相机环。
- 采集命令形式（编排器 `--laterals/--yaws` 必须用空格分隔）：

  ```
  .venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
    --site S1 --roles front_main front_narrow cal_high cal_roll \
    --stations 10 14 18 26 --laterals -2 0 2 --yaws -6 0 6 \
    --frames-per-pose 2 --settle-s 0.6 --timeout-s 1800
  ```

  S1 曾因把编排器参数写成 `--laterals=-2,0,2` 被 argparse 当成单个
  字符串而拒绝（exit 2，无 attempt 目录）；改为空格形式后成功。
  失败命令不产生证据目录，未覆盖任何历史 attempt。

## 3. 方法（预注册冻结）

- 主模型 9 参数：每视角独立 `fx_v`、`cx_v`（4×2），共享
  `gz_off`；固定 `fy=fx`、`cy=201.5`，offset/pitch/roll 用保存的
  声明基。
- 主判据：留一站点（3 站拟合、第 4 站预测）；次判据：留一姿态组；
  视角留出只检验共享 `gz`，不作为独立内参判据；`fx` 剖面在 ±5%
  处残差至少 2×；参数稳定性 `fx` 极差 ≤5%、`cx` ≤2 px、
  `gz` ≤0.05 m，且不得贴边。
- 判定顺序：缺帧/缺视角/覆盖不足 → `UNKNOWN`；留一站超限 →
  `NOT_IDENTIFIED/site_holdout`；贴边/姿态/剖面 → `NOT_IDENTIFIED`；
  `cal_roll` 未单独豁免。
- **求解器实现说明（不改判据）**：数值最小二乘对中位数残差在
  `1e-12` 容差下会跑满迭代，最初两次启动在写出 JSON 前中止。
  最终运行使用 warm start、主拟合 `tol=1e-9/max_nfev=1200`，
  剖面 `tol=1e-6/max_nfev=200`；剖面按预注册 §4.4 只重拟合
  “该视角 `cx` + 共享 `gz`”，只用该视角样本。设置记录在 JSON 的
  `solver` 字段。模型、判据、阈值、样本预算均未改动。

## 4. 预注册结果（四视角）

### 4.1 全数据拟合

| 参数 | 拟合值 | 声明值/中心 | 偏差 |
| --- | ---: | ---: | ---: |
| `fx_cal_high` | 327.036 | 316.29 | +3.40% |
| `cx_cal_high` | 276.313 | 268 | +8.31 px |
| `fx_cal_roll` | **395.364** | 316.29 | **+25.0%（上界）** |
| `cx_cal_roll` | 289.980 | 268 | +21.98 px |
| `fx_front_main` | 340.898 | 316.29 | +7.78% |
| `cx_front_main` | 277.926 | 268 | +9.93 px |
| `fx_front_narrow` | 676.169 | 639.08 | +5.80% |
| `cx_front_narrow` | 285.021 | 268 | +17.02 px |
| `gz_off` | +0.2126 m | – | – |

残差中位 **0.07147 m**、最大 **2.57778 m**，条件数 **7.439**；
全数据解本身无贴边，但 `cal_roll` 已顶到 `+25%` 上界。

按视角（同一 joint 解）：

| 视角 | 中位 | 最大 |
| --- | ---: | ---: |
| `cal_high` | 0.0495 | 0.1311 |
| `cal_roll` | **0.3076** | **2.5778** |
| `front_main` | 0.0746 | 0.3507 |
| `front_narrow` | 0.0748 | 0.3435 |

### 4.2 留一站（主判据）

| 留出站 | 中位 | 最大 | 折内贴边 |
| --- | ---: | ---: | --- |
| P | 0.0707 | 2.5718 | `fx_cal_roll` |
| S1 | 0.0720 | 2.5632 | `fx_cal_roll` |
| S2 | 0.0717 | 2.5686 | `fx_cal_roll` |
| S3 | 0.0704 | 2.5782 | `fx_cal_roll` |

四折中位均 >0.05、最大均 >0.10，主判据失败；四折 `cal_roll` 的
`fx` 都贴 +25% 上界。

### 4.3 留一姿态组

| 留出组 | 中位 | 最大 | 折内贴边 |
| --- | ---: | ---: | --- |
| 横向 +2 m | 0.0709 | 2.8165 | `cx_cal_roll` |
| 横向 −2 m | 0.1779 | 1.2701 | `fx_cal_roll` |
| yaw +6° | 0.3619 | 4.6596 | – |
| yaw −6° | 0.1982 | 2.5305 | `fx_cal_roll` |
| 中心（0 m/0°） | 0.0577 | 0.1466 | `fx_cal_roll` |

五组最大全部 >0.10；中心组中位 0.0577 也 >0.05。

### 4.4 留一视角（仅诊断）

| 留出视角 | 中位 | 最大 | 说明 |
| --- | ---: | ---: | --- |
| `cal_high` | 0.0470 | 0.1380 | 其余三视角可较好预测 |
| `cal_roll` | 1.1768 | 9.5788 | 自身参数放开仍拟合不了 |
| `front_main` | 0.1529 | 0.5744 | 独立 `cx` 不可由其他视角预测 |
| `front_narrow` | 0.1305 | 0.5406 | 同上 |

与 Stage 1 一致：留一视角不能作为独立内参的识别判据，只用于观察
共享 `gz`；本表不作为内参成功/失败证据。

### 4.5 参数稳定性

| 指标 | 值 | 预注册门 |
| --- | ---: | --- |
| `fx_cal_high` 极差 | 0.288 | ≤5% 均值 |
| `fx_cal_roll` 极差 | **7.2e-6** | 贴边值，无意义 |
| `fx_front_main` 极差 | 0.514 | ≤5% 均值 |
| `fx_front_narrow` 极差 | 1.134 | ≤5% 均值 |
| `cx` 极差 | 0.026–0.196 px | ≤2 px |
| `gz` 极差 | **0.00156 m** | ≤0.05 m |

数值上 `fx/cx/gz` 极差都小，`site_stability.stable=true`；但
`fx_cal_roll` 在四折都停在 +25% 上界，按 §4.5“任何参数不得贴边”
**不算稳定**。`bound` 在留一站/留姿态折中为 true。

### 4.6 `fx` 剖面（±5%）

| 视角 | 0.95× | 1.05× | 是否 ≥2× |
| --- | ---: | ---: | --- |
| `cal_high` | 0.27 | 1.15 | 否 |
| `cal_roll` | 1.02 | 1.21 | 否 |
| `front_main` | 0.43 | 1.20 | 否 |
| `front_narrow` | 0.30 | 1.19 | 否 |

剖面非单调：`cal_high`/`front_main`/`front_narrow` 在 0.90–0.95×
处残差反而低于联合拟合值。这说明联合解不是各视角的局部最优，
共享 `gz` 与 `cal_roll` 的大残差把解拖离了单视角脊底；不能据此
声称 `fx` 已被识别。

### 4.7 判定

```
verdict = NOT_IDENTIFIED
reason  = site_holdout
```

判据在看到结果前冻结；`cal_roll` 的异常没有触发任何事后豁免或
阈值调整。

## 5. 诊断（事后，不参与判定）

### 5.1 `cal_roll` +2 m 样本

- 每站丢弃的 6 个 `cal_roll` 线位样本完全相同：右线 p00–p03/p08、
  左线 p04；这是 roll 后贴边/出画的系统性几何，不是某站偶发。
- 保留下来的 p09–p11 右线样本（18 m、横向 +2 m）测量值随节点深度
  单调漂移：声明参数下 p09 右线节点中位从 **+0.70 m（近）到
  +2.07 m（远）**；同一姿态左线也有 −1.79～−0.29 m 的漂移。
- 联合拟合把 `fx_cal_roll` 推到 395.36（+25% 上界）、`cx` 推到
  289.98，p09 右线残差仍约 2.56 m；四个站几乎相同（2.563–2.578），
  说明是视角/姿态几何问题，不是站点差异。
- 这些样本在最小二乘里权重大，直接导致 cost 39.15；而排除横向
  +2 m 组的某个折 cost 只有 0.098（中位约 0.02 m），差距来自
  少量大残差，不是整批数据都坏。

### 5.2 roll 基对齐检查

对 p10/p11 的 `cal_roll` 帧，把左右线节点按不同 roll 角投影，
统计漆像素到投影线的距离：

| 假设 | p10 落在 5 px 内 | p11 落在 5 px 内 |
| --- | ---: | ---: |
| 实际 `mount_up`（roll +12° 安装基） | 0.264 | 0.243 |
| 水平（roll 0） | 0.000 | 0.006 |
| 反向 roll | 0.000 | 0.000 |

实际安装基明显优于水平/反向，**没有发现简单的 roll 符号接反**。
但细扫不同 roll 角时峰值随姿态在 −24°/+12°/+6° 间变化，说明该
对齐指标受两条线与视线角共同影响，不能据此反推精确 roll 角；
只能说明坏样本不是“±12° 一翻转就能修好”的符号错误。

### 5.3 三视角诊断（非预注册）

排除 `cal_roll`，只用 `front_main + front_narrow + cal_high`
（288 样本，四站）重跑同一模型/判据：

| 指标 | 结果 |
| --- | --- |
| 全数据中位/最大 | **0.02084 / 0.08975 m** |
| 条件数 | 7.621 |
| `fx_front_main` / `cx` | 309.052 / 276.699 |
| `fx_front_narrow` / `cx` | 629.334 / 283.025 |
| `fx_cal_high` / `cx` | 312.865 / 276.205 |
| `gz_off` | +0.3160 m |
| 留一站 P / S1 / S2 / S3 | 中位 0.0223/0.0212/0.0203/0.0151；最大 0.0464/0.0950/0.0917/0.0437 |
| 留一姿态最大 | 0.0551–0.1127（lat_pos 0.1127、lat_neg 0.1039 超 0.10） |
| `gz` 跨折极差 | 0.00211 m |
| `fx` 剖面 ±5% | `cal_high` 2.40/2.95；`front_main` 1.34/1.16；`front_narrow` 1.43/1.52 |
| 判定 | `NOT_IDENTIFIED`，`reason=pose_holdout` |

这张表说明：**跨站点留出本身在排除 `cal_roll` 后是成立的**
（四折全部 ≤0.05/≤0.10），剩余失败点是两组姿态最大残差略超
0.10 m，以及前视角 `fx` 剖面未到 2×。它不能改写四视角预注册
判定，也不能当作“标定通过”。

## 6. 已经建立 / 没有建立

### 6.1 已经建立

1. 四站、四视角、每站 96 帧的 live 采集与证据链可复现：
   单实例、TOD/天气读回、逐帧 SHA-256、engine 清理都通过。
2. 在预注册的四视角模型与判据下，Stage 2 **不通过**，主判据是
   留一站（中位 >0.05、最大 >0.10），不是“帧数不够/覆盖不足”。
3. `cal_roll` 的 +2 m 右线样本是主要污染源：四站同一姿态同一
   漂移，联合解把其 `fx` 顶到上界，仍留 2.5 m 残差。
4. 排除 `cal_roll` 后，三视角的留一站四折可以做到中位
   0.015–0.022 m、最大 0.044–0.095 m；跨站点部分不是根本障碍。
5. 共享 `gz` 在四折数值上稳定（0.0016 m），但这是在一个
   `cal_roll` 贴边解上的稳定，不能当作独立物理高度证据。

### 6.2 没有建立

- 没有建立“相机 `fx/cx/gz` 已标定”：四视角判据未过，三视角也
  只差一点但未过姿态/剖面。
- 没有建立 `cal_roll` 的准确安装角；只排除了简单符号反转。
- 没有竖直标靶/已知高度目标，`gz` 仍与 `cx`、pitch、地面定义
  相关；鱼眼仍未标定（本轮未用）。
- 没有把右线偏移归因为内参误差；R-5 仍 `UNKNOWN`。
- 没有改任何门禁、标签、池、模型或训练结论。

## 7. 下一步（建议，未执行）

1. **先修 `cal_roll` 测量，而不是放宽判据**：对 +2 m 横向姿态
   增加显式可见性/近场掩膜，或按预注册规则排除“线在画面边缘”
   的样本；在修好前，`cal_roll` 不应再作为独立约束参与联合拟合。
2. **Stage 2b 预注册**：用 `front_main + front_narrow + cal_high`
   为主模型，明确姿态最大残差 0.10 m 与 `fx` 剖面 2× 仍不变；
   若要纳入 `cal_roll`，先证明其测量在 +2 m 姿态可重复。
3. **优先补独立几何约束**：`cal_high` 已显示价值（三视角中
   `cal_high` 留出 0.0105/0.0559 m、剖面 2.4×），下一步应加
   已知高度/竖直目标，而不是继续堆同型地面线站点。
4. 任何新实验都必须另立预注册；本文的 `NOT_IDENTIFIED` 不能
   被事后三视角结果覆盖。

## 8. 产物与复现

- 预注册：`T16_CALIBRATION_STAGE2_PREREG_20261112.md`
- 采集：`logs/m5_seg/calibration_live/<attempt>/`（4 站，gitignored）
- 拟合（预注册，四视角）：
  `logs/m5_seg/proving_diagnostics/calibration_stage2_fit_20261112.json`
- 拟合（事后诊断，三视角）：
  `logs/m5_seg/proving_diagnostics/calibration_stage2_fit_noroll_20261112.json`
- 两个 JSON 的 `git_head` 均为 `320406c`，`tool_sha256` 均为
  `1b014f82…`；`solver` 记录主/剖面容差与 warm start。
- 复现：

  ```
  .venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
    --attempts logs/m5_seg/calibration_live/attempt_ero9d3nk \
               logs/m5_seg/calibration_live/attempt_k1afd4pa \
               logs/m5_seg/calibration_live/attempt_9jli0kgd \
               logs/m5_seg/calibration_live/attempt_y0nh683y \
    --roles front_main front_narrow cal_high cal_roll \
    --out logs/m5_seg/proving_diagnostics/calibration_stage2_fit_20261112.json

  .venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
    --attempts <同上四站> --roles front_main front_narrow cal_high \
    --out logs/m5_seg/proving_diagnostics/calibration_stage2_fit_noroll_20261112.json
  ```

  拟合只读 attempt，不启动引擎；工具拒绝写池/采集/训练目录。
- 采集 attempt 的历史失败/空批未删除、未重写；本轮没有新增失败批。

## 9. 边界

- 仍是地面漆线目标，不是三维标定板；`gz` 与 `cx`/pitch 的相关性
  只能被削弱，不能被完全分离。
- 只采 `noon_clear` 一个时段；天气 clear = 无雨/雾预设，不是
  云量/光照的独立测量。
- 鱼眼未参与；若要标定鱼眼，需单独的畸变模型预注册。
- `NOT_IDENTIFIED` 是预注册判据下的结论；事后三视角的“接近通过”
  只用于定位主因和下一步，不改 verdict、不作为门禁/标签/训练依据。
- 即使将来某轮通过，也只说明“这批地面上相机-渲染线位一致”，
  不自动修 R-5、标签、门禁或池；任何门禁/标签变更需另立预注册
  并由用户确认。
