# T16 独立物理标定 Stage 2b 结果（4 站，2026-11-13）

> 预注册：`T16_CALIBRATION_STAGE2B_PREREG_20261113.md`。本文记录
> Stage 2b 的两次 live：首采 `cal_low=(0,1.5,0.8)` 被车体遮挡，
> fail-closed 判 `UNKNOWN/missing_roles:cal_low`；按 §3.3 勘误把
> `cal_low` 移到前保险杠外 `(0,2.6,0.8)` 后重采，按预注册判
> **`NOT_IDENTIFIED/site_holdout`**。两次都只写
> `calibration_live/` 与 `proving_diagnostics/`；**不写池、不重导出、
> 不改门禁/阈值/模型、不训练/评测/晋级**。`NOT_IDENTIFIED` 是冻结
> 判据下的标签，不是“相机不可标定”。

## 1. 结论摘要

- **首采（几何错误）**：4 站 × 144 帧 = 576 帧，全部
  `EVIDENCE_READY`；但 `cal_low` 相机位于引擎盖/车体内部，漆像素
  **0–2**。拟合工具 fail-closed：
  `verdict=UNKNOWN`，`reason=missing_roles:cal_low`。这不是判据
  失败，是安装位置实现错误；旧 attempt 与 JSON 保留。
- **重采（修正几何）**：`cal_low=(0,2.6,0.8)`、pitch −6°；4 站 ×
  144 帧 = **576 帧**，全部 `EVIDENCE_READY`，`cal_low` 每站约
  **8970–8984** 漆像素。可用 **384 个线位样本**（每站 96，四视角
  各 12 姿态，无丢弃）。
- **重采预注册判定：`NOT_IDENTIFIED`，`reason=site_holdout`**。
  全数据中位 **0.08232 m**、最大 **3.28413 m**，条件数 **9.737**；
  留一站 P/S1/S2/S3 中位 **0.0834/0.0879/0.0840/0.0759 m**
  （判据 ≤0.05），最大 **3.2751/3.2854/3.2752/3.2614 m**
  （判据 ≤0.10）。
- 留姿态：中位 0.0307–0.2460 m，最大 0.5699–3.5139 m；
  除 center 外各组中位 >0.05，五组最大全部 >0.10。
- `fx` 剖面 ±5%：`cal_high` 0.33/1.89、`cal_low` 1.15/1.32、
  `front_main` 0.41/1.16、`front_narrow` 0.30/1.12，**均 <2×**；
  `cal_low` 剖面几乎平（1.0–1.44）。
- **主因仍是 +2 m 右线**：`cal_low` 在 p09–p11（18 m、横向 +2 m、
  yaw −6/0/+6°）的右线样本出现**双峰关联**——近节点中位约
  **−2.3 m**、远节点约 **+2.7 m**，四站几乎相同。全数据按视角：
  `cal_low` 中位 **0.2558 m**、最大 **3.2841 m**；其余三视角中位
  0.036–0.082 m、最大 0.148–0.393 m。
- **边界**：R-5 仍 `UNKNOWN`；P4 未进入；`training_qualified=false`；
  没有建立 `fx/cx/gz` 标定，也没有把右线偏移归因为内参误差。

## 2. 执行与证据

### 2.1 首采（被遮挡的 `cal_low`）

| 站点 | attempt | 帧数 | 状态 | `cal_low` 漆像素 |
| --- | --- | ---: | --- | ---: |
| S1 | `attempt_7fha3fzm` | 144 | `EVIDENCE_READY` | 0 |
| S2 | `attempt_gqo5p911` | 144 | `EVIDENCE_READY` | 0 |
| S3 | `attempt_lxjsvrmp` | 144 | `EVIDENCE_READY` | 0 |
| P | `attempt_rcq0tv17` | 144 | `EVIDENCE_READY` | 2 |

- 四站均单实例、TOD 12:00 匹配、engine 已清理、
  `ownership_verified=true`。
- `frame_000_cal_low_00.npz` 可复核：画面为车体/引擎盖，无地面线。
- fail-closed 拟合（修复后）：
  `verdict=UNKNOWN`、`reason=missing_roles:cal_low`，288 个三视角
  样本；该 JSON 保留为
  `calibration_stage2b_fit_20261113_firstrun_unknown.json`。
- 修复前的工具版本曾把缺失视角静默丢掉并输出三视角
  `NOT_IDENTIFIED`（`..._occluded.json`）；该文件只作为工具缺陷
  证据保留，**不是 Stage 2b 判定**。

### 2.2 重采（修正几何）

| 站点 | attempt | 帧数 | 状态 | `cal_low` 漆像素 |
| --- | --- | ---: | --- | ---: |
| S1 | `attempt_4pm5i328` | 144 | `EVIDENCE_READY` | 8970 |
| S2 | `attempt_5esd99go` | 144 | `EVIDENCE_READY` | 8970 |
| S3 | `attempt_mxfm5rse` | 144 | `EVIDENCE_READY` | 8964 |
| P | `attempt_k4h909hk` | 144 | `EVIDENCE_READY` | 8984 |

- 几何：`cal_low` offset `(0,2.6,0.8)`、pitch −6°、vfov 65°；
  只进 `CALIBRATION_RING`，生产 `CAMERA_RING` 仍为 8 个。
- 四站均 `EVIDENCE_READY`、TOD 12:00 匹配、天气 clear 读回
  （无雨/雾预设）、engine 已清理。
- 每站 12 姿态 × 4 视角 × 3 帧；每姿态/线位 3 帧中位，
  无 `insufficient_measurements` 丢弃（`load.errors=0`）。
- 可用样本 384（4 站 × 96）；每站每视角 12 个有效姿态。

## 3. 方法（预注册冻结）

- 主模型 9 参数：每视角独立 `fx_v`、`cx_v`（4×2），共享
  `gz_off`；固定 `fy=fx`、`cy=201.5`，offset/pitch/roll 用保存的
  声明基。
- 主判据：留一站点 4 折；次判据：留一姿态组五组；视角留出只作
  共享 `gz` 诊断；`fx` 剖面 ±5% 处 ≥2×；参数稳定
  `fx` 极差 ≤5%、`cx` ≤2 px、`gz` ≤0.05 m，且不得贴边；
  每站/视角 ≥8 姿态、≥16 线位样本。
- 判定顺序：缺视角/覆盖不足 → `UNKNOWN`；留一站超限 →
  `NOT_IDENTIFIED/site_holdout`；其余超限/贴边 → `NOT_IDENTIFIED`。
- 求解器：warm start；主拟合 `tol=1e-9/max_nfev=1200`；剖面
  `tol=1e-6/max_nfev=200`，逐视角只重拟合 `cx+gz`。这些是求解器
  设置，不是判据；记录在 JSON `solver`。
- 首采遮挡后的唯一设计修正是 `cal_low` 的安装位置（§3.3 勘误），
  发生在重采前；模型、判据、样本预算、姿态、帧数均未改。

## 4. 预注册结果（重采）

### 4.1 全数据拟合

| 参数 | 拟合值 | 声明值/中心 | 偏差 |
| --- | ---: | ---: | ---: |
| `fx_cal_high` | 328.692 | 316.29 | +3.92% |
| `cx_cal_high` | 276.301 | 268 | +8.30 px |
| `fx_cal_low` | 336.704 | 316.29 | +6.45% |
| `cx_cal_low` | 271.368 | 268 | +3.37 px |
| `fx_front_main` | 344.701 | 316.29 | +8.98% |
| `cx_front_main` | 277.938 | 268 | +9.94 px |
| `fx_front_narrow` | 682.246 | 639.08 | +6.75% |
| `cx_front_narrow` | 285.125 | 268 | +17.13 px |
| `gz_off` | +0.2030 m | – | – |

残差中位 **0.08232 m**、最大 **3.28413 m**，条件数 **9.737**；
全数据解无贴边。

按视角（同一 joint 解）：

| 视角 | 中位 | 最大 |
| --- | ---: | ---: |
| `cal_high` | 0.0360 | 0.1482 |
| `cal_low` | **0.2558** | **3.2841** |
| `front_main` | 0.0807 | 0.3929 |
| `front_narrow` | 0.0819 | 0.3862 |

### 4.2 留一站（主判据）

| 留出站 | 中位 | 最大 | 折内贴边 |
| --- | ---: | ---: | --- |
| P | 0.0834 | 3.2751 | – |
| S1 | 0.0879 | 3.2854 | – |
| S2 | 0.0840 | 3.2752 | – |
| S3 | 0.0759 | 3.2614 | – |

四折中位均 >0.05、最大均 >3.26，主判据失败。

### 4.3 留一姿态组

| 留出组 | 中位 | 最大 |
| --- | ---: | ---: |
| 横向 +2 m | 0.0307 | 3.5139 |
| 横向 −2 m | 0.1639 | 0.5699 |
| yaw +6° | 0.2460 | 3.3057 |
| yaw −6° | 0.2366 | 3.0919 |
| 中心（0 m/0°） | 0.0790 | 0.6303 |

五组最大全部 >0.10；除横向 +2 m 组外，中位均 >0.05。

### 4.4 留一视角（仅诊断）

| 留出视角 | 中位 | 最大 |
| --- | ---: | ---: |
| `cal_high` | 0.6477 | 0.8205 |
| `cal_low` | 1.6275 | 2.7258 |
| `front_main` | 1.4164 | 1.9344 |
| `front_narrow` | 0.1390 | 0.5491 |

与 Stage 1/2 一致：独立 `fx/cx` 不能由其他视角预测，本表不作为
内参识别判据。

### 4.5 参数稳定性（跨 4 个留一站折）

| 指标 | 极差 | 相对均值 | 预注册门 |
| --- | ---: | ---: | --- |
| `fx_cal_high` | 0.564 | 0.17% | ≤5% 均值 |
| `fx_cal_low` | 1.168 | 0.35% | ≤5% 均值 |
| `fx_front_main` | 1.046 | 0.30% | ≤5% 均值 |
| `fx_front_narrow` | 3.032 | 0.44% | ≤5% 均值 |
| `cx` | 0.0177–0.1662 px | – | ≤2 px |
| `gz` | **0.00345 m** | – | ≤0.05 m |

`site_stability.stable=true`，四折无贴边；但留一站残差本身失败，
稳定性数值不能当作识别证据。注意：`partial_identification` 里的
`param_ranges` 是**留一姿态折**的范围（如 `front_narrow` 97.18），
不是稳定性门的输入；本表只读 `site_stability`。

### 4.6 `fx` 剖面（±5%）

| 视角 | 0.95× | 1.05× | 是否 ≥2× |
| --- | ---: | ---: | --- |
| `cal_high` | 0.33 | 1.89 | 否 |
| `cal_low` | 1.15 | 1.32 | 否 |
| `front_main` | 0.41 | 1.16 | 否 |
| `front_narrow` | 0.30 | 1.12 | 否 |

`cal_high`/`front_main`/`front_narrow` 在 0.95× 处残差反而低于
联合拟合值；`cal_low` 在 ±20% 内都接近 1.0–1.44×，说明它的 `fx`
没有被这套数据约束住，且联合解被其大残差拖离各视角局部最优。

### 4.7 判定

```
verdict = NOT_IDENTIFIED
reason  = site_holdout
```

## 5. 诊断（事后，不参与判定）

`cal_low` 的 p09 右线样本（S1，18 m、横向 +2 m、yaw −6°）在声明
参数下：

- 投影节点 `u/v` 从近端 `(522,233)` 到远端 `(300,183)`；
- 近端节点 0–2 的横向中位约 **−2.26/−2.34/−2.34 m**；
- 远端节点 3–7 的横向中位约 **+2.69…+2.74 m**；
- 同一姿态左线也有 −1.37～−0.63 m 的漂移。

这是**双峰/错误漆像素关联**，不是单一的相机基偏差：近端半径较大
（`RADIUS_M=1.6` 在 5 m 处可达上限 80 px）会把另一条线或边缘漆
像素纳入。四个站同一姿态几乎相同（3.201–3.284 m），排除站点
差异。该机制与 Stage 2 `cal_roll` 的 +2 m 失败同型；`cal_low`
没有解决它，只是把同样的近场关联问题换了一个机位。

`cal_low` 的低机位/高度多样性本身没有错：修正后漆像素约 8970，
画面可见两条线；失败发生在**近场 +2 m 的测量关联**，不是“低机位
看不到线”。

## 6. 已经建立 / 没有建立

### 6.1 已经建立

1. Stage 2b 的两次 live 证据链完整：首采遮挡 → fail-closed
   `UNKNOWN`；修正几何后 576 帧、384 样本、四站
   `EVIDENCE_READY`。
2. 在预注册的四视角模型与判据下，Stage 2b **不通过**：主判据
   留一站中位 0.0759–0.0879 m、最大 3.26–3.29 m。
3. `cal_low` 的 +2 m 右线样本是主要污染源：双峰关联、四站一致、
   全数据 `cal_low` 中位 0.2558 m、最大 3.2841 m。
4. 去掉该污染前的三视角（Stage 2 事后诊断）可以做到留一站
   0.0151–0.0223/0.0437–0.0950 m；说明跨站点几何本身不是根本
   障碍，**测量关联**才是。
5. 工具已 fail-closed：声明视角零样本必须是 `UNKNOWN`，不会静默
   降级成少视角 `NOT_IDENTIFIED`。

### 6.2 没有建立

- 没有建立 `fx/cx/gz` 标定：四视角判据未过，`cal_low` 的 `fx`
  剖面几乎平。
- 没有修复 `cal_low` 的近场关联，也没有修复 `cal_roll`；两者都
  只是被记录为不可用/被排除。
- 没有竖直标靶/已知高度目标；`cal_low` 的高度多样性没有转化为
  可用的独立高度约束。
- 没有改变 R-5：右线偏移的物理来源仍 `UNKNOWN`。
- 没有改门禁、标签、池、模型或训练结论。

## 7. 下一步（建议，未执行）

1. **先修测量关联，再谈标定**：对 +2 m 姿态增加预注册的
   “可见性/单峰性”门（节点距画面边缘 ≥N px、每个节点的漆像素
   横向 MAD ≤阈值、同一线位跨节点不得出现双峰/跳变）；不合格
   姿态在拟合前丢弃并计数，而不是拟合后再剔除。
2. **Stage 2c 预注册**：在 `cal_high`+`front_main`+`front_narrow`
   基线上，只有在上述门通过后才纳入 `cal_low`；判据仍为
   0.05/0.10/2×/5%/2 px/0.05 m，不得放宽。
3. **独立高度目标**：`cal_low`/`cal_high` 只能削弱 `gz/pitch`
   相关；若要在物理上分离，需要已知高度的竖直标靶，而不是继续
   增加同型地面线视角。
4. 任何新实验另立预注册；本结果不能被三视角诊断或首采
   `UNKNOWN` 覆盖。

## 8. 产物与复现

- 预注册：`T16_CALIBRATION_STAGE2B_PREREG_20261113.md`
- 首采 attempts：`attempt_7fha3fzm`、`attempt_gqo5p911`、
  `attempt_lxjsvrmp`、`attempt_rcq0tv17`（遮挡，保留）
- 重采 attempts：`attempt_4pm5i328`、`attempt_5esd99go`、
  `attempt_mxfm5rse`、`attempt_k4h909hk`
- 拟合：
  - `calibration_stage2b_fit_20261113.json`（重采，预注册判定）
  - `calibration_stage2b_fit_20261113_firstrun_unknown.json`
    （首采 fail-closed `UNKNOWN`）
  - `calibration_stage2b_fit_20261113_occluded.json`
    （工具缺陷前的三视角输出，仅证据）
- 复现（重采）：

  ```
  .venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
    --site S1 --roles front_main front_narrow cal_high cal_low \
    --stations 10 14 18 26 --laterals -2 0 2 --yaws -6 0 6 \
    --frames-per-pose 3 --settle-s 0.6 --timeout-s 1800
  # S2/S3/P 同命令，--site 改为对应站点

  .venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
    --attempts logs/m5_seg/calibration_live/attempt_4pm5i328 \
               logs/m5_seg/calibration_live/attempt_5esd99go \
               logs/m5_seg/calibration_live/attempt_mxfm5rse \
               logs/m5_seg/calibration_live/attempt_k4h909hk \
    --roles front_main front_narrow cal_high cal_low \
    --prereg docs/T16_CALIBRATION_STAGE2B_PREREG_20261113.md \
    --out logs/m5_seg/proving_diagnostics/calibration_stage2b_fit_20261113.json
  ```

  拟合只读 attempt，不启动引擎；工具拒绝写池/采集/训练目录。

## 9. 边界

- 仍是地面漆线目标，没有已验证的竖直标靶/已知高度目标；
  `cal_low` 只是低机位，不是三维标定板。
- 只采 `noon_clear` 一个时段；天气 clear = 无雨/雾预设，不是
  云量/光照的独立测量。
- `cal_low` 的 +2 m 关联问题未修复；`cal_roll` 仍未修复；两者都
  不能当作“已标定”。
- `NOT_IDENTIFIED` 是预注册判据下的结论；首采 `UNKNOWN` 与
  三视角诊断只用于定位主因，不改 verdict、不作为门禁/标签/
  训练依据。
- 即使将来某轮通过，也只说明“这批地面上相机-渲染线位一致”，
  不自动修 R-5、标签、门禁或池。
