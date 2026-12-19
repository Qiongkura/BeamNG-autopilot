# BeamNG-autopilot（BeamNG自动驾驶）

<div align="center">

**中文** | [English](README.en.md)

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Star](https://img.shields.io/github/stars/Qiongkura/BeamNG-autopilot.svg)](https://github.com/Qiongkura/BeamNG-autopilot/stargazers)
[![Issues](https://img.shields.io/github/issues/Qiongkura/BeamNG-autopilot.svg)](https://github.com/Qiongkura/BeamNG-autopilot/issues)

</div>

基于 BeamNG.tech 与 BeamNGpy 的自动驾驶仿真研究项目，覆盖车道线识别、障碍感知、路径规划和车辆控制。

> [!IMPORTANT]
> 当前开发以 **BeamNG.tech** 为主。Steam 版已暂停适配更新，部分功能仅在 Tech 环境可用。

## 项目进展 · 2026-12-19

**[基于语义分割的车道线检测与评估](docs/paper/lane_marking/README.md)** 研究两个相关问题。没有漆线时，模型会不会把路肩当作车道线？有漆线时，旁边的路肩会不会让模型漏检？

| 方向 | 当前结果与进度 |
| --- | --- |
| 仿真对照 | 原有三个 U-Net 模型在 20 个站点的 117 组配对画面上，加入浅色路肩后，无漆边缘带的误报密度平均上升 **15.28 个百分点**，真线像素召回率平均下降 **6.33 个百分点**。另一套装置的 8 个站点复现了两个方向。 |
| 跨网络对照 | 用相同输入和更新预算从头训练 U-Net 和 SegFormer-B0，各 3 个种子。在仿真开发集上，B0 的标线 IoU 为 **52.78%**，U-Net 为 **44.10%**。[实验脚本](scripts/t16_lane_study/) · [训练约定](scripts/t16_lane_study/TRAIN.md) |
| 实拍验证 | **两套主要实拍样本上的排名反转**。RLMD 主集 700 张，U-Net 与 B0 的 IoU 分别为 **12.67% 和 8.56%**。A2D2 的 528 张分别为 **30.56% 和 20.86%**。含补充集共计分 2,655 张，均未用于训练或选模。[取样规则](scripts/t16_lane_study/SAMPLE.md) |
| 路缘取样 | A2D2 的原图半径为 36 像素时，横竖扫并集有 **49.12%** 的近带位置只被竖扫选中。覆盖率和模型误报差分别报告。[方向复核](scripts/t16_lane_study/DIRECTION.md) |
| 驾驶验证 | 12 月 18 日的 Tech 低速试验在第 6 帧触发倒退判据，`strict-v2` 判定为 **FAIL**。车辆已制动，后续动态试验暂停。研究权重未替换驾驶模型。[控制安全与验收规则](docs/CONTROL_SAFETY_20261218.md) |

[安装与使用](#安装与使用) · [分割模型](#学习式路面标线分割m5-b) · [运行 FSD 栈](#运行-fsd-栈) · [文档索引](docs/INDEX.md)

<details>
<summary>2026 年 10 月至 11 月的开发记录与历史验收口径</summary>

> **2026-10-09 开发与实测**：无人标注的 Tech 数据生成、独立准入与后台真实训练已走通有限配方；两轮候选未通过质量门，未替换驾驶模型。strict 驾驶仍有车体压线和控制超时，不能以流程跑通代替安全验收。详见 [本轮开发与实测记录](docs/T16_DEVELOPMENT_RESULT_20261009.md) 和 [执行协议](docs/T16_RUNTIME_LEARNING_REPAIR_20261009.md)。

> **T17 后续开发**：学习式标线组件扫描、距离感知逐样本计时/源时间、安全检查点几何回放已接入；3351 项离线测试与深度离线通过，两个 Tech 诊断的 70 帧生产判定回放一致。同步/现有异步条件仍有跨感知边界和 deadline 违反，默认开关及驾驶模型未晋级。完整覆盖、UNKNOWN、时延和停车分类见 [T17 开发实测报告](docs/T17_DEVELOPMENT_RESULT_20261009.md)。

> **2026-10-11 复核与驾驶正确性修复**：传感器同源回放（T18）、E5 起点位姿预注册 A/B 已完成并如实收口；项目遍历复核复现两个 P0 缺陷并已修复——只读诊断不再改变安全场景选择，最终发送前新增时效重判（过期控制按既有硬停契约收尾，发送年龄以下界记录）。可靠驾驶与自主学习收益仍未成立；完整判断见 [复核与下一阶段方案](docs/PROJECT_NEXT_DEVELOPMENT_REVIEW_20261011.md)、[E5 A/B 结果](docs/T16_E5_AB_RESULT_20261011.md) 和 [修复记录](docs/T16_SCENE_AND_SEND_GATE_FIX_20261011.md)。

> **2026-11-06 试车场采集与模型状态**
>
> 1. **主线已从"驾驶"切到"标线识别 + 试车场数据闭环"**。11-02 的
>    [标线识别收口](docs/T16_LINE_RECOGNITION_CLOSEOUT_20261102.md) 明确：
>    "顶尖"目标未达成，接受 **0.45 平台**并收口——认证池 71 族 / 214 帧 / 四图，
>    固定 4 折宏平均 **0.446–0.454**，最弱折 A 仅 0.23–0.29；8 个训练侧杠杆全部证伪，
>    四图锚点库存耗尽。
> 2. **双种子 SSL 集成 0.539246**（逐折 A 0.5048 / B 0.6897 / C 0.4232 / W 0.4312），
>    部署路径可复现，但**只作显式开关 `--seg-model2`，未改默认**（见
>    [交接](docs/T16_HANDOFF_20261104.md)）。
> 3. **试车场（GridMap）驾驶已打通**：29.44 m / vmax 7.01 m/s / 3 次安全停车 /
>    0 次 `reject=side`（见 [驾驶修复](docs/T16_PROVING_GROUND_DRIVE_FIX_20261105.md)）。
> 4. **12 格条件实验 PASS 2 / FAIL 10**：noon_clear、noon_fog 通过；低照度 9 格
>    全部 `no_markings`，正午雨天 `none`——感知是**光照/域限制**，不是配对门
>    （见 [条件结果](docs/T16_PROVING_GROUND_CONDITIONS_RESULT_20261105.md)）。
> 5. **采集 4/36 格，但其中 4 格是静止废数据**：`S1/{dawn_clear,dawn_rain,dawn_fog,noon_clear}`
>    共 1848 帧，实测**行驶帧 0、位移 ≤0.0007 m、独立位姿仅 1 个**——车从未出放置阶段
>    （模型在低照度看不见线 → 严格放置死锁）。只有 `S1/noon_rain`（51 帧）真正开动过。
> 6. **导出 pilot 51/51 被拒；右线残差根因 UNKNOWN**。先前“相机/位姿已排除、
>    唯一为渲染输入”的断言及左右优先级不同的说法已撤回；拟合偏置改善门禁
>    的结果也不是独立标定证明。见 [诊断与更正](docs/T16_PROVING_RIGHTLINE_ATTRIB_20261106.md)。
> 7. **暂停批量采集及训练**：先修复环境/位姿/数据来源链，并以冻结协议进行独立
>    标定与对象级对照；不降门、不应用拟合偏置、不删除已采集证据。
>
> 实验报告按系列和预注册配对整理在[文档索引](docs/INDEX.md)。

> **2026-10-20 验收口径（历史，仍适用于驾驶栈）**
>
> 1. **驾驶验收门未通过**：strict 闭环验收 4 次 **0/4**（stall 0.93–1.00，120 s 只走
>    0.9–14.5 m，见 [论文](docs/paper/paper.md) §V-A）；三次合格的 E5 运行静止/低速
>    占比 **92.6%**（[状态复核](docs/PROJECT_STATUS_RECHECK_20261011.md)）。下文 8–9 月的
>    「PASS / 0 压线 / 0 上草」是 `m5_fsd_benchmark.py` 的 **scorecard 口径**
>    （单场景、非 strict 验收门），不能读成 strict 自动驾驶可靠。
> 2. **感知车道可用率有四个不同口径**（11% / 23.5% / 45.1% / 78–93%），分别来自
>    不同 checkpoint 与不同日期；引用时必须带 `--seg-model` 与日期，见 2026-09-10 节的
>    IMPORTANT 注。
> 3. **部署模型**：代码默认 `logs/m5_seg/seg_model/best.pt`（2026-09-13，长期 champion）。
>    `default_model_path()` 的「按地图专家」分支 `seg_model/by_map/<map>/best.pt`
>    **目录不存在**，永远回退 base。10 月的 t16 系列候选**全部未晋级、未部署**；
>    文中 v8 / v12 / v13b 是 9 月的历史选型，不是当前默认。
> 4. **学习收益未建立**：10 月跨池配对 30 组 25 负、从未 `candidate_better`；合格线帧
>    总量 ≈42 帧，唯一封存 held-out 已于 10-06 一次性消费。
> 5. **横向参考默认已合规**（2026-10-20）：`m5_fsd_drive` / `m5_shadow_drive` 的
>    `--lane-mode` 默认 `sensor`、`--strict` 默认开；`map`/`auto`/`--no-strict`
>    必须显式加 `--allow-legacy-map-lane`，且那一轮结果不得用于验收。

</details>

## 功能

| 功能 | 说明 |
| --- | --- |
| M1 循迹闭环 | Pure Pursuit + PID 控制，车辆沿预录轨迹自动行驶 |
| M2 视觉感知 | 相机标定、轮胎印条带检测、路径投影，提供转向特征 |
| M3 端到端模仿学习 | DAVE-2 风格 CNN 模型，单帧图像直接预测转向角 |
| M4 决策层 | DQN 离散动作（巡航/减速/变道/超车），基于 Stable-Baselines3 |
| M5 游戏内自动驾驶助手 | 通过热键激活，沿游戏内置导航路线自动行驶，带实时 HUD |
| M5 视觉避障 | YOLOv8n 前视检测 + 地面反投影，与场景/射线障碍融合绕行 |
| 学习式路面分割 | 轻量 UNet 模型，区分背景/路面/标线，替代传统 CV 阈值方法 |
| 实时遥测与可视化 | 遥测 HUD、仪表盘、决策层可视化、鸟瞰图等 |
| **M6 FSD 结构栈** | 参考特斯拉 FSD（AI Day 2021/2022）：环视相机环 → 多任务 HydraNet 感知头 → BEV/占用向量空间 → 分层规划 → 安全监控与仲裁 → 影子录制 → 端到端骨架（详见下文「FSD 结构栈」） |

## FSD 结构栈（参考特斯拉全自动驾驶 FSD 架构）

数据采集不急于规模化，重点是把**结构和代码对齐特斯拉 FSD** 的分层数据流。

> **FSD 底层拟真要求（硬性规定）**：车道保持/道路边界必须 100% 来自感知
> （语义分割 + LiDAR → BEV），地图/导航只负责"去哪"，感知不可用时降级停车
> 而不是骑地图中线。完整规则与代码落点见 **`docs/fsd_realism.md`**，
> 用 `--lane-mode sensor --strict` 进入 FSD 拟真驾驶模式。
方向严格参照 FSD（AI Day 2021/2022）公开架构：**环视多相机 → 共享视觉骨干 →
BEV/向量空间 → 占用 → 规划 → 安全 → 影子数据闭环**。现有规则驾驶（M5，
94.6% 山地路线完成度）始终作为执行层保留，FSD 栈以并行包落地、逐步切换。

```
相机环(8) ─► HydraNet 多任务头 ─► BEV 占用 / 向量空间 ─► 分层规划
   ▲              │                      │                    │
   │         语义/目标/交通灯/            │             轨迹+速度剖面
   │         车道拓扑(共享帧)             │                    │
   └──── 时序融合 + 目标追踪 ◄────────────┘             安全监控+仲裁
                                                              │
                        影子录制 ◄── 真实驾驶闭环 ◄────────────┘
```

### 1) 环视多相机（`beamng_autopilot/vision/ring.py`）

- 8 个相机挂载，对齐 FSD 相机布局：前主 / 前窄(长焦) / 前鱼眼(侧盲区) /
  B 柱左·右 / 后视镜左·右 / 后尾。
- 每个挂载 = 固定外参标定 + 内参（`CameraModel`），运行时只喂整车 6-DOF 位姿。
- Tech 侧 `beamng_autopilot_tech.providers.TechCameraRingProvider` 在
  BeamNG.tech 上创建 8 路 beamngpy `Camera` 传感器（含 GPU prepass 预热与
  黑帧重试）；Steam 回退为单前视。

### 2) HydraNet 多任务感知头（`beamng_autopilot/vision/hydra.py`、`heads/`）

单个共享帧分发给多个任务头，每个头输出统一 `TaskOutput`，失败头被隔离：
- 语义头：学习式 UNet → 路面/标线掩码 + 车道路面落地（`SemanticHead`）
- 目标头：YOLO → 世界坐标系障碍 + 像素框（`ObjectHead`）
- 交通灯头：HSV 红/黄/绿检测，紧凑度 + 单色优势门控，免疫琥珀色大范围偏色
  （`TrafficSignalHead`）
- 车道拓扑头：左/右邻车道存在性与可穿越性（实线/护墙=不可并线）（`LaneTopologyHead`）

### 3) BEV 占用 / 向量空间（`occupancy.py`、`bev_fusion.py`、`temporal.py`）

- `OccupancyGrid`：车身系网格，每个 cell 含占用/可行驶/障碍/高度/来源计数；
  相机掩码经地面反投影（`project_road_mask_to_grid`）写入可行驶，LiDAR/射线
  灌入障碍；`query_path_cost` 供轨迹打分。
- `BEVFeatureMap`：FSD 向量空间——各路相机反投影证据经 log-odds 融合成
  obstacle/drivable/lane/sign 语义通道，预留 attention 权重接口（未来学习式
  交叉注意力）。
- 时序融合：`TemporalOccupancyFilter`（EMA，正向证据增高、空帧只衰减）让
  单帧 LiDAR 抖动不产生幻影墙、也不抹掉真实墙；`WorldObjectTracker` 跨帧
  匹配目标并估计速度。

### 4) 分层规划（`beamng_autopilot/planning/`）

- `scene.py`：规划读取的统一场景快照（占用 + 车道/路线参考 + 规则）。
- `trajectory.py`：候选轨迹扇（单车模型弧线 + 车道偏移），物理曲率上界，
  不走回头路。
- `constraints.py`：碰撞 / 曲率 / 车道对齐成本；`corridor_free_band` 空间
  连通门控——仅当前方横向带真被连续堵死才判无路（散射路边柱不再误杀候选）。
- `local_route.py`：导航路线的车头局部窗口——按弧长取 ego 前方 40m 路线、
  禁止倒着走线；Catmull-Rom 重采样把路网折线圆角化（发卡弯不再被裁成
  直段）；`map_lane_edges` 按圆角道路中心线给出车道参考，修掉「压中线
  误判」与圆角出口尖点。
- `speed_profile.py`：沿轨迹每点最大速度——曲率公式改为真曲率
  `2*|cross|/(n1*n2*(n1+n2))`（与采样步长无关）+ 12m 前瞻刹车带 +
  弯道速度上限（`COMFORT_LAT` 收紧到 2.0 m/s²）；轨迹与速度一起规划。
- `selector.py`：best-of-N 择优并附带速度剖面。
- `intent.py`：从导航路线推断路口意图（直行/左转/右转/U 型）与建议车速。
- `arbiter.py`：FSD 轨迹 vs 规则兜底仲裁——FSD 无路时降级到规则路径慢开，
  不再瞬态死停。

### 5) 路网导航路线（`roadnet.py`、`fsd_stack.py`）

- `RoadNetwork`：查询 DecalRoad 中心线构建路网图；**交叉路口缝合**
  （近邻节点建边）把碎片化路网连通，A* 才能跨路口导航（此前 start/goal
  往往落在不同连通分量，A* 直接返回 None）。
- `m5_fsd_drive.py` 优先用 road-graph A* 生成沿路线（并 snap 到最近路网
  节点），不再用单点 `core_groundMarkers.setPath` 的**直线插值**——那种
  直线会横穿路面/车辆/建筑导致逆行、压线与撞墙。
- `choose_plan_route`：当 map route 前方被占用而感知车道（BEV 可行驶
  中线）前方通畅时，计划沿感知车道走——避免「路线直穿墙还把车往墙上推」。

### 5) 安全监控与仲裁（`safety_monitor.py`、`control/reverse_guard.py`、`control/reverse_maneuver.py`）

- `SafetyMonitor`：影子健康 + 最小风险策略——对比轨迹与占用、检查车道保持、
  监测传感器/规划时效，输出 Safe / Degraded / MinimalRisk 与目标车速；
  尊重走廊连通门控。
- `ReverseGuard`：FSD 驾驶永不倒车——沿车头前进速度分量为负即刹车，
  滞后释放（撞墙弹回后防止「无脑倒车」）。
- `ReverseManeuver`：与「永不倒车」互补的**受控有界倒车**——检测到前方
  无路、后方有空间时才挂 R 挡倒出死胡同，按距离/时间/后向净空限制单次
  倒车（默认最多 1.5m / 2.5s / -0.4m/s），停下后重新规划前进；溜坡失控
  （低于 -3.0m/s）立即终止整个 maneuver；纯状态机可离线单测。

### 5b) 安全降级链：路径保持 / 越界分级 / 障碍风险 / 候选滞回（2026-09-19）

实施方案第一、二轮落地在四个纯逻辑模块上，全部先有单测再接进实车循环：

- **有限时长 PATH_HOLD**（`safety_monitor.PathHold`）：某帧没有可驾驶路径时，
  在窗口内复用**上一条已通过校验**的轨迹，而不是立即全停。宽限 0.3s 保持原
  目标速度，0.3–0.8s 降到最小风险蠕行速度，超时即清除并 fail-closed 停车
  （阈值在 `config.FSD_PATH_HOLD_*`）。复用前按**当前**场景重校验：车身当前
  压线 / 保持轨迹压线 / 占用阻塞任一命中即拒绝。`fsd_drive` 只在「判定可驾驶 +
  传感器新鲜 + 感知来源」时 offer（规则/地图兜底与陈旧帧永不入缓存），任务
  结束时 path-hold 帧数与 safe-stop 帧数**分开统计**。过期后只有新的已验证
  轨迹能让车重新走起来（重新起步确认）。
- **current/planned 越界拆分**（`vehicle_body.first_boundary_crossing_detail`
  → `constraints.body_lane_cross_detail_m`）：当前车身压线仍然立即停车（收敛
  恢复例外不变）；只有**规划扫掠**的远端越界（首次越界 ≥ `FSD_PLANNED_CROSS_HARD_M`
  4m）改为限速 4m/s 等下一帧重规划。verdict 带 `body_cross_current /
  body_cross_planned / first_crossing_distance_m / crossing_path_index /
  crossing_boundary_side`。`boundary_confidence` 有意留空——现有边界没有置信度。
- **障碍物风险分级**（`obstacle_risk.py`）：把「有障碍」升级为「多紧急」——
  `hard_collision`（接触带内，不等确认）/`braking_obstacle`/`roadside_clutter`
  （走廊外，只在预测侵入走廊时才参与）/`unknown`（走廊内但未连续两帧确认，
  不给限速）。限速取停距上界 `sqrt(2a(gap-margin-closing*reaction))`，静态障碍
  的 TTC 来自**自车运动**而非臆造目标速度。作为独立后置层套在核心判定之后，
  因此降级分支和被复用的 hold 帧同样受约束（测试固定：hold 被接触带障碍拦停）。
- **转向整形**（阶段 D3，`control/steering.py`）：在既有的一阶速率限制之上加了
  **二阶（jerk）限制**与**小幅反向抑制**——请求方向在窗口内翻转超过允许次数、且请求
  与已施加角都在小的 trim 带内时，保持轮角并让速率归零，这正是「几厘米幅度、每秒数次
  的反向抖动」；大幅命令永不被抑制，`force=True` 可整体绕过（限幅器不得延误安全动作）。
  遥测每帧输出 `steer_rate` / `steer_jerk` / `steer_rev` / `steer_supp`。
- **速度加权转向混合**（阶段 D2，`control/blend.py`）：Pure Pursuit + 曲率前馈仍是底，
  **默认关闭**；开启（`BEAMNG_STEER_BLEND=1`）后按速度在两个端点间插值加入横向/航向
  误差反馈——横向增益随速度**下降**（0.12→0.05 /m，低速小偏差好修、高速晚拉正是画龙
  的原因），航向增益随速度**上升**（0.35→0.60 /rad，高速需要尽早摆正车头）。两个误差
  都按「方向盘该怎么做」取值（正=右转），测量对象是规划器发布的那条轨迹，不是地图线
  或偏移常量。遥测每帧输出各项与调度权重（`steer_blend`）。
- **纵向计划合成与整形**（阶段 D4，`planning/longitudinal.py`）：把「道路曲率 / 横向
  加速度 / 障碍 TTC / 感知置信度」合成到**一个**目标（取最紧的上限，再按最弱置信度
  **只降不升**缩放；缺证据=不惩罚——没有车道包络就停车不是合法降级），并用**加速度 +
  加速度变化率（jerk）**双重限幅把参考速度整形到目标，不冲过头、坏 dt 不产出 NaN。
  不复算已有公式：曲率用 `speed_profile.COMFORT_LAT`、障碍用 `obstacle_risk.ttc_speed_cap`。
  默认关闭（`BEAMNG_LONG_PLAN=1` 开启），紧急分支（force_stop / 硬停）在其上层，
  舒适整形不可能延误安全动作；遥测输出各项与整形后的参考（`long_plan`）。
- **显式驾驶模式**（阶段 D5，`control/drive_mode.py`）：把起步 / 低速对准 / 巡航 / 弯道
  入口 / 障碍制动 / 受控停车 / 恢复七种情形显式化，各带自己的策略——起步降低转向权限
  （0.6，避免起步瞬间猛打方向）、受控停车与障碍制动**禁止油门**（踏板不再互抢）、恢复段
  以 ≤1.5 m/s 蠕行；升级立即生效、降级需等 dwell 窗口；「感知不可用时的停止」算停车不算
  恢复（恢复需要感知，不只是命令解除）。默认关闭（`BEAMNG_DRIVE_MODES=1` 开启），
  遥测每帧输出 `drive_mode` / `mode_why` / `mode_switches`。
- **候选轨迹滞回**（`planning/hysteresis.py`）：路径代价在噪声级别的两个候选不再
  隔帧轮流获胜。保留条件严格——被保留的候选必须**本帧仍被约束层接受**，切换
  只在「无前值 / 前值不再可行 / 调用方判定紧急 / 未满足 dwell(0.7s) / 前值代价
  暴涨 / 新候选便宜超过 margin」时发生；`meta["hysteresis"]` 输出 switch /
  reason / age / 计数。
- **分割像素概率与双门控**（阶段 E1，`vision/seg_probs.py` + `vision/segmentation.py` +
  `vision/heads/semantic.py`）：不再只用 argmax——`Segmenter.predict_with_probs()` 用**同一次
  前向**同时给出掩码与逐类概率，`gate_masks()` 施加方案要的双门控：线概率过阈值**且**
  该像素处在**路面上下文**中（上下文是 max-filter 后的路面概率，因为白漆本来就不是沥青，
  在像素处门控会抹掉每条真标线）。路面掩码改为软阈值，50/50 边界像素不再翻转可行驶掩码；
  模型没有的通道报 None 而非伪造零值。接线在语义头、**默认关闭**（`BEAMNG_SEG_PROB_GATE=1`
  开启），且只做“减像素”：作用于**当前帧**掩码、在时序证据融合**之前**，因此 E3 的丢线
  续航不受影响；黄色先验作为额外线源同样必须过路面上下文门控。遥测输出门控统计
  （`seg_gate`：两级门控前后像素数、线概率与路面上下文均值）。
- **近/中/远分区阈值**（阶段 E2，`vision/seg_zones.py`）：同一阈值服务全图会两难——严到
  挡住近场假线，就会丢掉规划需要的远处若隐若现的真标线；松到留住远线，路缘杂物就会钻到
  车头下。分区按图像的**行**划分（相机正是在行上看到距离）：近区阈值最严、历史保持最短；
  中区平衡；远区阈值最松，但**必须有时序历史支持**——这是方案「允许更宽松候选，但必须满足
  几何连续性」在时序侧可执行的一半（几何一致性属 E4）。没有历史掩码时保留远区候选但计入
  `far_unconfirmed`（未知 ≠ 被否证）。开关 `BEAMNG_SEG_ZONES=1`（默认关闭），遥测输出
  `seg_gate_zones`（逐区阈值/保持时长/是否要求历史/前后像素数）与 `seg_gate_mode`。
- **数据集划分与采样**（阶段 E7，`vision/dataset_split.py` + `m5_train_seg.py` / `m5_eval_seg.py`）：
  按**地图/场景组**划分（run 名承载场景，元数据带地图时用地图限定），验证集取每组**时间尾部**，
  相邻帧不会跨边泄漏；划分结果会被**审计**——`leak_check` 报告跨边帧与骑跨组、`coverage_digest`
  报告每个地图的训练/验证帧数，没有验证帧的组合会被点名。`--weak-line-oversample N` 把淡线/
  远场带（`--weak-line-low/high` 的标线占比区间）训练帧额外重复 N 次，是**增补**而非替换
  （早期"只留密集帧"的实验让模型变差）。hard negative 由评估脚本产出：逐帧统计「预测为标线
  而标签不是」的像素占比，`--hard-neg-out` 写出最差 N 帧的清单（含分数与来源 run）；训练侧
  尚未自动消费该清单——增补会改变模型学到的东西，属需要显式实验的决定，不做静默默认。
- **车道/标线评估指标**（阶段 E6，`lane/metrics.py` + `scripts/m5_lane_metrics.py`）：不再只看
  `val_mIoU`——指标按「允许知道什么」分成两半：**观测类**（paired_rate / in_lane_rate /
  line_lat_std / 车道宽均值与标准差 / future 1s、2s 压线率，从遥测自身算出）与**参考类**
  （false_pair_rate / false_boundary_rate / line_lat 误差 / 近中远分区召回，需要标签）。
  没有标签时参考类输出 `None`、报告写 `n/a (no labels)`；而观测类若该次运行根本没记录则写
  `n/a (no data)`——两种缺失必须可区分。用预测给自己打分正是 E6 要防的失效模式（README 里
  v13b 的教训：line IoU 0.02 的模型拿到 85% 的"召回"）。`false_boundary_rate` 只在**发布了
  边界**的帧上统计，弃权不被记功也不被记过。用法：
  `python scripts/m5_lane_metrics.py --hist logs/<run>.json [--labels gt.json]`。
- **标线证据来源置信度**（`vision/line_evidence.py`，E3）：世界坐标累积 + ego 位姿
  补偿本就在跑，本轮补上**双置信度**——`current_confidence`（支持格中被本帧刷新
  的比例）与 `history_confidence`（保持证据的强度×衰减），以及从**最后一次真正
  看到标线**起算的 `since_observation_s` / `expired`；连续丢线超过 `MAX_AGE_S`
  明确失效，而不是只靠逐格衰减。
- **控制与感知解耦**（阶段 A2/A4，`fsd_drive.py` + `control/substep.py`）：感知+规划
  tick 保持约 2 Hz 的自然周期，两次 tick 之间以 `FSD_CONTROL_SUBSTEP_HZ`（15 Hz，
  方案给的 10–20 Hz 带内）重发控制指令——用最新位姿/车速重跑 PurePursuit 与
  速度控制器（转向限幅、曲率前馈、踏板限速沿用 tick 的参数，只是以子步 dt 执行）。
  子步**从不规划、也看不到新传感器数据**，所以它授权不了任何 tick 没有授权的东西：
  只在「缓存计划过期」或「接触带障碍风险」时刹停，车身已经压线时**交回**给下一个
  tick（收敛恢复规则只属于安全监控器）。`BEAMNG_CONTROL_SUBSTEP=0` 可关闭（A/B 与
  回退）；遥测记录子步累计数与实际控制指令频率。
  重感知线程化（`LatestJobRunner`，latest-wins 单槽、不等待、超时只计数、异常只记在
  结果上）：**纯 CPU 的感知头**（UNet 语义 / YOLO 目标）可放后台，tick 立即返回最新
  可用输出，输出年龄从其**来源帧**起算。两个上限：strict 模式下语义头**必须同步**
  （它是横向安全输入，陈旧即 fail-closed 停车），整条路径**默认关闭**，用
  `BEAMNG_ASYNC_HEADS=1` 开启——把 YOLO 挪出 tick 会改变「NPC 同 tick 进入 BEV」这一
  被测试固定的契约，属需要实车 A/B 的决定。LiDAR 保持同步：它的读取在 `io_lock` 下
  访问共享连接，解耦需要先把 provider 拆成「加锁取点 + 无锁聚类」
  已拆分：`RangeProvider.range_split` 声明两阶段协议，`fetch()` 只在 `io_lock` 内做
  连接读取（LiDAR poll + Lua fan），`process()` 在**不持锁**的情况下做全部 CPU 工作
  （掩码/降采样/地面剔除/聚类融合），`scan()` 恒等于 `process(fetch(...))`（等价性有
  测试固定）。栈侧锁内取点留在 tick 线程、聚类交给 worker，结果落地前服务运动补偿
  的缓存扫描，采纳时以**取点时刻**记龄（诚实包含处理延迟）。

遥测新增（每帧）：`path_hold_active/phase/age_s`、`body_cross_current/planned`、
`first_cross_m/cross_idx/cross_side`、`risk_kind/min_ttc/risk_closest_m`、
`cand_switch/cand_reason/cand_age_s/cand_n_switch`、
`line_conf_current/line_conf_history/line_ev_age_s/line_ev_expired`；
结束汇总分别打印 path-hold 帧数、safe-stop 帧数与候选切换次数。

> [!IMPORTANT]
> 这些阈值（0.3/0.8s、4m、0.7s dwell、2.5m/s² 制动、15Hz 控制子步）沿用实施方案
> 的初始带，**尚未经过 Tech 实车标定**；方案要求的验收指标（无意义停车 −50%、
> steering jerk −30%、`candidate_switch_count` −50%、控制周期 P95 ≤150ms）需要
> 同路线前后基线对照，由 `m5_fsd_benchmark.py` 场景 + 新增遥测字段
> （`substeps` / `path_hold_*` / `cand_*` / `min_ttc`）产出，属下一轮实车工作。
> 控制子步只用 `logs/` 之外无副作用的方式回退：`BEAMNG_CONTROL_SUBSTEP=0`。

**2026-09-21 可靠性修订**：软减速不再遮蔽后续硬停，默认速度平滑与最终踏板受统一
硬约束；strict 兜底路径重新通过约束层。修正车道配对投影、走廊必要几何和验收证据
统计，并对标线提取做等价批投影降耗。实验开关、模型与标定参数未提升为新默认。
实现、离线验证、旧报告更正及尚未完成的 Tech 验收见
[第四轮升级报告](docs/REPORT_20260921_round4.md)。

**2026-09-21 横向实测修订**（[第五轮报告](docs/REPORT_20260921_round5.md)）：

- 实车实测确认了“停在中线上→感知只能读到整条路→侧向门控正确拒绝→永久停车”的互锁，
  以及“接受的感知车道可能又宽又偏、中心已在路面右缘之外”的隐患。
- 新增 `lane.reference.own_lane_beside_divider`：把落在导航线上的长实/虚线判为分隔线，
  本车道中心取其右侧半车道；新增“已接受车道的中心必须落在实测可行驶路面上”的门槛。
  感知车道可用率实测 **6.6% → 78–93%**。
- 障碍风险层：自车矩形内的检测不再判为障碍；接触带停车需要佐证（融合占用或运动目标），
  否则只给停距上界爬行帽。地形 LiDAR 幽灵目标不再永久停车。
- 新增逐帧横向审计遥测（`lane_side_off_m`、`pair_*`、`lane_drivable`、`risk_n_*`）与
  单帧横向真值探针 `scripts/m5_lateral_scene_probe.py`。
- 横向残差强化学习接进驾驶回路：`rl/lateral_runtime.py` + `BEAMNG_LATERAL_RL=1`
  （默认关；残差 ±0.5 m、衰减、每次移位后由安全监控复核，被拒即放弃）。
- **仍未解决**：`no_stall` 失败（停车帧 83–88%）、横向测量覆盖率、E2E 候选全部被拒。
  2026-10 复测（三次合格 E5 运行）为静止/低速 **92.6%**，见
  [状态复核](docs/PROJECT_STATUS_RECHECK_20261011.md)。详见第五轮报告的完成度审计。

### 6) 真实驾驶闭环（`fsd_stack.py`、`scripts/m5_fsd_drive.py`）

- `FSDStack`：一条可调用完整管线——相机环 → HydraNet → 时序占用 → 分层
  规划（带速度剖面）→ 控制提示；teleport 后 `reset_temporal()` 防止旧占用
  泄漏成幻影墙；BEV 可行驶空间中线作为车道参考（相机车道不可用回退导航路线）。
- `m5_fsd_drive.py`：实车 FSD 模式驾驶——FSDStack 规划 → 安全监控仲裁 →
  PurePursuit 转向 + SpeedController 纵向，仲裁含规则兜底与反向防护；
  兜底路径强制使用世界坐标（避免车身系参考把车甩进墙）。
  **确定性控制时序**：每 tick 先 `pause()` 仿真，感知+规划完成后按
  `step(45)`（0.75s 仿真突发）推进——FSD tick 要 1.4~7s 墙钟，若不停仿真
  车会用上一帧控制盲跑数秒（首帧约 9m，直接错过发卡弯）；首帧转向 dt
  从 0 改为 1.5s，首帧即可打方向。
  **弯道能力**：低速转向上限提到 0.55、曲率前馈 `near_m=1.5 / max_ff=0.40`
  （小转向时附加、满打方向时禁用）、弯前 12m 内有 <15m 弯时计划速度降为
  `sqrt(1.3*R)`、`v > plan_speed + 0.8` 时硬刹、横摆阻尼只在小转向生效；
  爬坡辅助窗口 3.5s，避免坡底停顿被误判为 stuck/倒车。

### 7) 影子录制 + 端到端骨架（`recording.py`、`neural/`）

- `ShadowRecorder` / `EpisodeDataset`：每次驾驶录制（真值控制、影子预测、
  BEV 栅格、轨迹）对齐成 .npz 数据，产出 `(bev_raster, action)` 训练对。
- `E2ENet`：FSD v12 形状的端到端骨架——BEV → 轨迹 + 动作，前向/反向/
  合成训练闭环均已打通；真实影子数据已训练 temporal 多模态 CNN（val 0.0599，
  `logs/m5_e2e/best_temporal.pt`），批量回放报告见 `logs/m5_e2e/report.json`。

### 8) 实车验证记录（FSD 模式，压缩）

| 版本 | 场景 | 关键结果 |
| --- | --- | --- |
| fix56（08-27） | 山地发卡弯 75s | 全程 safe，0 倒车/卡死，首弯干净通过（修复控制时序 + 首帧转向） |
| opt14（08-28） | 山地 290m 30s | safe，速度 3.8~6.9 m/s，未压线/未上草（修复车道门控、转向振荡、护栏、安全重生） |
| opt23/opt24（08-28） | 完整路线 + 三修复 | 0 卡死 / 0 急刹，完整到终点（plan 限幅 + corridor-open + 弯前 governor 40° 门控 + 踏板限幅） |
| opt26（08-28） | 城镇 118.6m + 山地 284m | 均 0 压线 / 0 上草 / 0 倒车（路口转向门控；城镇目标需为路上的点） |
| opt32/35/42（08-28） | 终点停车回正 | 停车车道中央（中线右 2.28m）、车头偏差 0.6°（trim_backtrack + 低速回正 + 停后归零） |
| lane-mode 对比（08-28） | map / auto / sensor | sensor 感知车道质量不足（压线 18 次）；护栏兜底有效；感知质量是 FSD 车道参考的真正瓶颈 |

### 实车验证已知注意

- LiDAR 隔帧复用已带 egomotion 运动补偿：复用框按自身位移外推，动态障碍（来车）不再滞后整帧。
- 城镇路线目标必须是 road-graph 上的点，否则 A* 尾段是跨草地的直线（上草是路线问题而非控制问题）。
- 逐轮详细日志保留在 `logs/`（`fsd_eval_*.json` / `fsd_town_*.json`），此处不再展开。

### 运行 FSD 栈

```pwsh
# 1) 环视相机会采（需 Tech，游戏运行中）
.venv\Scripts\python.exe scripts\m5_ring_probe.py --runtime tech --attach

# 2) 单次完整感知+规划 tick（HydraNet → BEV → planner）
.venv\Scripts\python.exe scripts\m5_fsd_stack_probe.py --runtime tech --attach

# 3) 分层规划候选评分可视化
.venv\Scripts\python.exe scripts\m5_planning_probe.py --runtime tech --attach

# 4) 真实驾驶（FSD 模式，带安全监控 + 仲裁 + 反向防护）
#    2026-10-20 起 --lane-mode 默认 sensor、--strict 默认开（铁律）：
#    感知拿不到车道就降级停车，不再回退地图车道。要诊断旧行为必须显式
#    加 --allow-legacy-map-lane，那一轮的结果不得用于验收。
#    先按本次路线设置目标坐标 $goalX、$goalY 和新的遥测文件路径 $run。
.venv\Scripts\python.exe scripts\m5_fsd_drive.py --runtime tech --attach `
    --seconds 30 --speed 6 --teleport 729.6 763.9 45 --goal $goalX $goalY --out $run

# 5) 影子录制一集（规则开 + FSD 栈影子预测）
.venv\Scripts\python.exe scripts\m5_shadow_drive.py --runtime tech `
    --attach --seconds 15 --drive
```

严格控制要求可核验的 Tech 测距与感知结果。默认验收使用 `strict-v2`，分别报告记录完整性、行为和路线完成度。故障停车不能算作到达。详见[控制安全与回归](docs/CONTROL_SAFETY_20261218.md)。

## 架构设计

项目采用分层模块化设计：

- **感知层**（`beamng_autopilot/perception.py`、`vision/`）：融合场景、射线、视觉障碍数据，提供环境感知。
- **决策层**（`beamng_autopilot/planner.py`）：局部路径规划与避障决策。
- **控制层**（`beamng_autopilot/control/`）：Pure Pursuit 路径跟踪、PID 速度控制、档位管理、人机交接。
- **运行时**（`beamng_autopilot/runtime.py`）：Steam/Tech 双运行时适配，惰性导入 Tech 专属功能。
- **可视化**（`beamng_autopilot/hud.py`、`telemetry.py`、`visionview.py`）：实时遥测与感知叠加。

## 📦 环境依赖

```bash
BeamNG.drive 0.39+（Steam 版；BeamNG.tech 可选增强）
Python 3.10 + venv（--system-site-packages）
GPU 显存 6GB 以上（YOLO 检测 + HUD 可视化需要）
```

## 安装与使用

1. **安装 BeamNG.drive**：通过 Steam 安装 0.39+ 版本。
2. **创建虚拟环境**：
   ```pwsh
   python -m venv --system-site-packages .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **环境自检**（首次使用前建议运行）：
   ```pwsh
   .venv\Scripts\python.exe scripts\m5_env_check.py
   ```
4. **启动游戏**（或通过控制台启动）：
   ```pwsh
   .venv\Scripts\python.exe scripts\launch_game.py --runtime steam
   ```
5. **运行自动驾驶助手**：
   ```pwsh
   # 附着到已运行的游戏
   .venv\Scripts\python.exe scripts\m5_autopilot.py --attach
   # 或自动启动游戏并加载地图
   .venv\Scripts\python.exe scripts\m5_autopilot.py
   ```
6. **使用图形控制台**：双击项目根目录的 `启动自动驾驶.vbs` 或手动运行：
   ```pwsh
   .venv\Scripts\python.exe scripts\m5_launcher.py
   ```

抓帧性能对比探针（可选，需游戏窗口位于主屏；dxcam 需自行 `pip install dxcam`）：

```pwsh
.venv\Scripts\python.exe scripts\bench_grab_screen.py
```

## 学习式路面/标线分割（M5-B）

> **Annotation 使用边界**：专用 `m5_collect_seg.py` 已默认开启 RGB + annotation；
> 仅用于训练标签和离线评测，不给驾驶模型、规划器或丢线兜底提供答案。
> 新采集帧保留 `colour` / `label`、对齐的 `annotation`、原分辨率
> `annotation_raw` 及 `label_source`；run 元数据记录调色板和逐帧标线像素数。
> `annotation_review_required=true` 表示仍需抽查地图材质映射及 RGB/标签对齐，
> 有标线像素不等于标注完整；没有标线像素也可能是正常无标线路段。
> 采集器会在 Tech 会话开始时读取 `get_annotations()` 的活动调色板，避免把
> 当前 italy 中的天空色误当成路面色；离线旧工具仍保留静态兼容调色板。
> 旧 shadow 录像中的模型预测标签不能冒充独立真值。
> 请在其他控车/采集任务退出后独占采集；不要用 `--no-step` 当作不控车模式。
> 建议先用 `--runtime tech --frames 20 --segments 1` 小批检查，再采集与训练；
> 使用新的 run 名，脚本拒绝覆盖已有目录。启用标签不会自动训练或替换驾驶模型。


传统 CV 颜色阈值在 Tech 真渲染帧上失效（实测标线 recall 1.5%、边界误差
0.8-1.0m）。替代方案：用 BeamNG.tech 的 annotation 像素真值训练轻量 UNet
（背景 / 路面 / 标线 3 类），推理只吃 RGB 帧，Steam / Tech 通用。

```pwsh
# 1. 采集训练数据（Tech 实例运行中，AI 沿路行驶自动采集）
.venv\Scripts\python.exe scripts\m5_collect_seg.py --frames 500

# 2. 训练（可多个 run 一起训；增强 + 类别加权已内置）
.venv\Scripts\python.exe scripts\m5_train_seg.py --runs logs\m5_seg\run_* `
    --epochs 60 --lr 5e-4 --out logs\m5_seg\seg_model

# 推荐（v10 起）：只保留标线密集帧 + 每个 run 各取尾部做验证。
# 全局时间尾部分割会让"拼接后最后几个稀疏 run"主导验证集、line IoU 失真；
# 标线稀疏帧（无标线路段）混进训练只会稀释 line 监督。
.venv\Scripts\python.exe scripts\m5_train_seg.py `
    --runs logs\m5_seg\run_dense_* --min-line-frac 0.003 `
    --split per-run --epochs 60 --out logs\m5_seg\seg_model

# 中断后续训（每轮自动落盘 checkpoint_last.pt，不会白训）
.venv\Scripts\python.exe scripts\m5_train_seg.py --runs logs\m5_seg\run_* `
    --epochs 60 --lr 5e-4 --out logs\m5_seg\seg_model `
    --resume logs\m5_seg\seg_model\checkpoint_last.pt

# 3. 离线评估（无需游戏，直接验证模型）
.venv\Scripts\python.exe scripts\m5_eval_seg.py --runs logs\m5_seg\run_* `
    --model logs\m5_seg\seg_model\best.pt --save
#    除总体指标外还会按 run 分组报告 line IoU / 标线像素占比，
#    一眼看出哪类路段弱、哪个 run 是劣质稀疏数据；训练占用 GPU 时
#    追加 --device cpu 避免互抢。

# 4. 实车真值对比（CV vs 学习式，需 Tech 实例）
.venv\Scripts\python.exe scripts\m5_lane_truth_probe.py --frames 60 --drive
.venv\Scripts\python.exe scripts\m5_lane_truth_probe.py --frames 60 --drive `
    --model logs\m5_seg\seg_model\best.pt
```

模型就绪后 `m5_autopilot.py` 和 `m5_lane_state_view.py` 会自动加载
`logs/m5_seg/seg_model/best.pt`（或用 `--seg-model <路径>` 指定），
加载失败自动回退经典 CV。

### 训练可视化（看板 / 实时监控 / 历史台账）

三个只读面板：不占训练 GPU、不写候选目录、关掉不影响训练。

- **双击入口**（仓库根目录）：`启动训练看板.vbs` 把最近一轮渲染成一张自包含
  HTML 并打开浏览器；`启动训练监控.vbs` 起实时 12 图监控（可见控制台，Ctrl+C
  停）——它**默认跟随最新一轮**：开了新训练不用重启，出现更新的一轮时页面自己
  清空重画；`启动训练台账.vbs` 把**所有轮**扫成一张历史台账（谁在什么时候训了
  什么、训了多少、末轮数字、硬门判定）。看板自动挑 `logs/experiments/` 下最新的
  那一轮，也可用 `--run-id` 指定；台账不挑轮次。
- 命令行等价写法：

```pwsh
# 看板：最近一轮 → 自包含 HTML（7 视图：总览/曲线/探针/任务/对比/覆盖/资源闭环）
.venv\Scripts\python.exe scripts\m5_training_view.py dashboard
# 实时监控（12 图，Loss/Accuracy/梯度范数/学习率/直方图/显存功耗利用率…）
# 不给 --run-id 就一直跟着最新一轮走（开新训练不用重启；--run-id 则是钉住）
.venv\Scripts\python.exe scripts\m5_training_view.py monitor --port 8760
# 历史台账：全仓训练 run + 硬门判定（扫 ~300 个 run 约几秒）
.venv\Scripts\python.exe scripts\m5_training_view.py history
# 只列候选 run，不渲染不起服务
.venv\Scripts\python.exe scripts\m5_training_view.py list
```

看板读 `events.jsonl`（实验循环每轮都写）；**实时监控的逐 step 指标只在训练带
`--metrics-run <run_id>` 时才写**，没带的 run 只能看看板。台账读
`train_hist.json` + `decision_*.json`，**只列事实、不做排行**（各 run 的数据集、
划分、epoch 数都不同，跨 family 比大小没有意义），缺列一律写"缺列"而不是 0，
缺列原因按产物自报的字段（如 `line_ignored_frames`）。底层命令
（`m5_seg_dashboard.py render/watch`、`m5_train_monitor.py serve/snapshot/demo/
probe/status`、`m5_training_history.py render/list`）与全部选项见
`docs/TRAINING_MONITOR_20260924.md`。

## 双运行时（Steam / Tech）可并行开发

**开发前提（2026-08 起）：优先基于 BeamNG.tech 研发**。感知以真传感器
（Camera / LiDAR）与 annotation 像素真值为准，学习数据从 Tech 采集；
Steam 兼容路径（窗口截屏、Lua 射线、经典 CV 回退、YOLO 2D 反投影）只
保底不坏、不再投入，统一留给后期下放适配。下面的双运行时机制保持不变，
仅作为运行选择使用。

核心代码库保持 Steam 版兼容、可开源；BeamNG.tech 专属能力放在独立包
`beamng_autopilot_tech/`，只在检测到 Tech 时惰性导入，普通玩家直接使用
开源仓库不会受到影响。

- `BEAMNG_RUNTIME=auto|steam|tech`，默认 `auto`：连接后根据 BeamNGpy
  的 `tech_enabled()` 自动选择。
- `BEAMNG_TECH_HOME` 指向 Tech 安装目录；Steam 仍使用 `BEAMNG_HOME`。
- `BEAMNG_TECH_USER` 指向 Tech 用户目录，默认 `...\BeamNG.drive\0.38`，
  与 Steam 的 `0.39` 分开，避免两个版本互相污染存档/设置。
- `BEAMNG_PORT` 可选，默认 `64256`；Tech 默认用 `47000`
  （`BEAMNG_TECH_PORT` 可覆盖）。**端口与运行时绑定**：Steam 始终
  `64256`、Tech 默认 `47000`，两套实例可并行，启动器/助手/探针按所选
  运行时自动对应端口（`config.runtime_port(mode)`），无需手动改端口。
  Tech 端口刻意低于系统临时端口起点（49152）：Windows 上
  Hyper-V/WSL/HNS 会动态保留 62000-64449 段，落在其中的端口会让引擎
  绑定报 WSAEACCES（RPC 起不来，表现为"启动后无响应"）。
- 启动/主流程入口（`launch_game.py` / `m5_launcher.py` /
  `m5_autopilot.py` / `m5_e2e_test.py` / `m5_drive_test.py`）、M1-M3
  采集标定脚本（`m1_smoke_test.py` / `m1_record_track.py` /
  `m1_follow_track.py` / `m1_calibrate_heading.py` / `m2_capture.py` /
  `m2_calibrate_camera.py` / `m3_collect_bc.py` / `m3_drive_bc.py`）以及
  M5 探针/验证脚本（`m5_nav_route_test.py` / `m5_obstacle_test.py` /
  `m5_twitch_verify.py` / `m5_vision_probe.py` / `m5_loop_probe.py`）均
  支持 `--runtime auto|steam|tech`；启动器界面左侧设置区也有同一个
  “运行时”下拉框。启动前 `auto` 优先选 Tech（本机存在 Tech 安装目录
  时），否则退回 Steam。
- 运行状态/控制/感知探针（`m5_probe_state.py` / `m5_probe_elec.py` /
  `m5_ctrl_probe.py` / `m5_handover_test.py` / `m5_emergency_stop.py` /
  `m5_steer_sign_probe.py` / `m5_perception_probe.py` /
  `m5_route_scan_probe.py`）同样支持 `--runtime auto|steam|tech`。
- Steam 路径：现有窗口截屏 + Lua 射线/场景/车辆感知，不需要 Tech 授权。
- Tech 路径：`beamng_autopilot_tech.providers` 惰性创建 beamngpy
  `Camera` / `Lidar` 传感器。
- `diag_*`、`m5_wall_*`、`m5_live_wall_probe*.py`、
  `m5_live_route_probe.py` 等纯诊断探针保持 Steam 语义，不走双运行时
  分派；它们只用于 Steam 版排障。
- 开源发布时可整体不包含 `beamng_autopilot_tech/`；核心模块不在顶层
  导入它。

```pwsh
.venv\Scripts\python.exe scripts\launch_game.py --runtime steam
.venv\Scripts\python.exe scripts\launch_game.py --runtime tech
.venv\Scripts\python.exe scripts\m5_autopilot.py --runtime auto --attach
```

## M2 结论（视觉感知）

- 相机方案：早期 Steam 版未激活 tech 时只能用 `set_relative_camera` + PrintWindow 截屏（1064x772）。现在 BeamNG.tech 授权已生效，FSD 栈已用 beamngpy 真传感器（Camera / LiDAR / IMU）采集与感知（`beamng_autopilot_tech/providers.py`）。
- 地图先验下，轮胎印条带检测保真度很高：4m 处 r=+0.93（平均误差 0.21m），6m r=+0.90（0.25m），12m r=+0.91（0.75m）。
- 横向偏移差 drift(12m−4m) 与转向输入相关 r=+0.79，说明"远处点偏左/偏右"确实是有效转向特征。
- 但纯视觉无先验（中心播种 + 时间追踪）在 2.4fps 低帧率下不可靠：lat12 与转向相关 r≈−0.33，弯道中会锁到阴影/其他深色特征。
- 结论：手工特征上限低，且依赖精确标定 → 转向 M3 神经网络端到端模仿学习。

## M3 模仿学习（BC）

- 采集：`scripts/m3_collect_bc.py` 高频截屏 + 专家（Pure Pursuit）转向/油门/刹车标签；帧先于指令抓取，保证图像与标签对齐。
- 训练：`scripts/m3_train_bc.py` DAVE-2 CNN（200x66 RGB -> steer），时间序 80/20 划分，监控 val MAE / R²，自动保存最优模型与曲线。
- 推理：`scripts/m3_drive_bc.py` 加载模型实车闭环驾驶，PID 维持目标速度。
- PoC：用 M2 的 229 帧（2.4fps）跑通全流程，val MAE=0.048，但模型退化为常数预测（R²≈0）——帧率太低、转向标签几乎全是 0，必须用 M3 高频采集（目标 ≥10fps、多弯道、多圈）才有训练价值。

## 运行

```pwsh
# 冒烟测试：连接游戏直行 3 秒
.venv\Scripts\python.exe scripts\m1_smoke_test.py

# 录制轨迹：AI 沿闭环跑，保存参考轨迹
.venv\Scripts\python.exe scripts\m1_record_track.py

# 循迹：Pure Pursuit 沿轨迹自动跑 2 圈
.venv\Scripts\python.exe scripts\m1_follow_track.py --track data\track_smallgrid.npz

# M3 高频采集（BC 训练数据）
.venv\Scripts\python.exe scripts\m3_collect_bc.py --track data\track_smallgrid.npz --speed 8.0 --laps 3

# M3 训练
.venv\Scripts\python.exe scripts\m3_train_bc.py --runs logs\m3_bc\20260811_* --epochs 60 --out logs\m3_bc\bc_steer

# M3 实车推理（BC 驾驶）
.venv\Scripts\python.exe scripts\m3_drive_bc.py --model logs\m3_bc\bc_steer.pt --track data\track_smallgrid.npz --speed 8.0 --duration 180

# M5 视觉探针（验证检测效果）
.venv\Scripts\python.exe scripts\m5_vision_probe.py --attach --show
```

## ⚙️ 配置说明

| 配置项 | 说明 | 默认 |
| --- | --- | --- |
| `BEAMNG_HOME` | BeamNG.drive 安装目录（Steam 版） | 自动检测 |
| `BEAMNG_USER` | BeamNG.drive 用户数据目录 | `%LOCALAPPDATA%\BeamNG.drive\<版本>` |
| `BEAMNG_RUNTIME` | 运行时选择：`auto`/`steam`/`tech` | `auto` |
| `BEAMNG_TECH_HOME` | BeamNG.tech 安装目录 | 无（需手动设置） |
| `BEAMNG_TECH_USER` | BeamNG.tech 用户数据目录 | `...\BeamNG.drive\0.38` |
| `BEAMNG_PORT` | 连接端口 | `64256` |
| `--speed` | 巡航速度（m/s） | `10` |
| `--vision-conf` | YOLO 置信度阈值 | `0.35` |
| `--vision-rate` | 视觉扫描频率（Hz） | `3` |
| `--seg-model` | 语义分割模型路径 | 自动加载最佳模型 |

## 🧪 测试

项目提供多种测试与验证脚本：

- **环境自检**：`.venv\Scripts\python.exe scripts\m5_env_check.py`
- **离线回归验证**：`.venv\Scripts\python.exe scripts\m5_offline_validate.py`
- **端到端测试**（需游戏运行）：`.venv\Scripts\python.exe scripts\m5_e2e_test.py --attach`
- **实车驾驶测试**（需游戏运行）：`.venv\Scripts\python.exe scripts\m5_drive_test.py --speed 6 --run 10`
- **GUI 冒烟测试**：`.venv\Scripts\python.exe scripts\m5_gui_smoke.py`
- **各类诊断探针**：`diag_*.py`、`m5_*_probe.py` 等脚本用于特定功能验证

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建你的功能分支 (`git checkout -b feature/xxx`)
3. 提交你的修改 (`git commit -m 'feat: 新增xxx功能'`)
4. 推送到分支 (`git push origin feature/xxx`)
5. 打开 Pull Request

## 📄 许可证

本项目采用 [MIT](LICENSE) 许可证。

## 📮 联系方式

- GitHub：https://github.com/Qiongkura
- 微信：Qiongkura

## 已知问题与限制






### FSD 结构栈现状

> 下表记录的是**单个缺陷是否在该次实车运行中复现**（修复证据），**不是整体验收
> 状态**。整体 strict 验收在 2026-10 仍是 0/4（见文首「验收口径」）。

| 问题 | 影响 | 优先级 | 状态 |
| --- | --- | --- | --- |
| **第一发卡弯入弯偏晚（此前最大表现缺口）** | 先直行冲到弯心外侧，再靠倒车+重规划回路线 | 高 | ✅ 已解决（确定性控制时序 + 首帧转向 + 弯前 governor，fix56 实车干净通过） |
| **重生/传送可能埋到地下** | 固定高度 teleport 在较高地形把车埋进地下 | 高 | ✅ 已解决（`safe_teleport` 先垂直射线量真实地面再放置并复查，`load_scenario` 自动抬升，任意地图生效） |
| **无导航路线直行上草地** | 游戏重启后无路线，直线参考把车带到草地蠕动 | 高 | ✅ 已解决（无路线限速 1 m/s；地图真实左右边缘护栏：越界即降速，不允许在路上之外行驶） |
| **传感器车道误检带偏（假左弯）** | 车道线被路边杂物带偏 55°，生成假大弯撞墙 | 高 | ✅ 已解决（sensor lane 与导航方向差 >35° 即拒绝，回退地图车道） |
| **高速转向振荡（左右晃）** | 7~8 m/s 下控制滞后，车头 ±20° 摆动撞墙 | 高 | ✅ 已解决（车头偏离导航 >12° 自动降速收敛） |
| **坡道/撞墙后倒车滚回数米** | 反向溜坡、重复倒车 | 高 | ✅ 已解决（`ReverseManeuver` 有界倒车 + R 挡油门门控，fix56 全程 0 次倒车） |
| **FSD 栈默认不驱动、仅供验证** | `m5_fsd_drive` 是独立验证入口，`AutopilotSession` 仍走 M5 规则驾驶 | 中 | FSD 栈与旧路径并行，尚未切换为主驾驶 |
| **多任务头是「结构对齐」非「共训练」** | 各 head 仍调用原有独立算法，未真正共享一个训练过的骨干 | 中 | 目标仅对齐 HydraNet 数据流形状 |
| **路口几何误读蠕行** | 路口圆角局部半径 R~3m 触发弯前 governor，plan 锁 1.97 m/s 爬行 5s+ | 高 | ✅ 已解决（governor 改按 12m 前瞻真实累计转向 ≥40° 门控，`_route_turn_deg` 按段航向差求和，opt24 实车确认：无持续蠕行） |
| **起步/重启油门冲击** | 重规划后 0→0.8 油门一步给满，速度每帧跳 >1.5 m/s | 高 | ✅ 已解决（`rate_limit_pedal` 对最终踏板限幅 0.8-1.2/s，安全分支绕过，opt24 实车确认：跳变 13→4 帧） |
| **路口/终点 plan 速度跳变（卡死-重启）** | LiDAR 杂波使 plan 在 1.0↔6.0 逐帧跳，急刹后全油门重启，路口卡死 | 高 | ✅ 已解决（plan 限幅 + 弧长投影 + corridor-open 障碍下限，opt23 实车 0 卡死） |
| **速度节流轻微振荡** | 加速→轻刹→再加速，不影响安全但观感差 | 中 | ✅ 已缓解（目标速度 ramp + 滞回 + 下坡 governor 提前柔介入，opt14 实车 0 刹停、速度 3.8~6.9 m/s） |
| **FSD tick 慢** | 感知规划 tick 曾 1.4~7s，实车一顿一顿 | 中 | ✅ 已缓解（实时模式 ~2Hz 连续控制、无暂停卡顿；warm-up + 只抓前视 + LiDAR 每 3 tick 轮询 + 扫描范围 120→80m / 聚类半径 40→30m + 向量化 + 密度 12→8 / 点数 6000→4500，opt24 实车确认：total p90 364ms / >300ms 42 帧）；2026-10 复测 tick **377–432ms**、跨感知 deadline 违反仍在（T17/T18） |
| **长测覆盖** | 山地 284m 完整路线 + 城镇 118.6m 连续道路 | 中 | ⚠️ 口径限定：opt26 的「0 压线 / 0 上草 / 0 倒车」是 scorecard 口径；strict 验收门 4 次 **0/4**、stall 92.6%（2026-10），多场景长测继续 |
| **端到端已训练（影子数据）** | temporal 多模态 CNN（RGB+分割+BEV+速度 → 轨迹+动作） | 中 | ✅ val 0.0599（`best_temporal.pt`），批量回放报告 + 最差帧截图可查；实车闭环后续 |


### 感知车道连续性：瓶颈与被排除的修法（2026-09-10）

城镇场景最近几轮的安全指标（`crossC`/`crossR`/`off_road`/`reversing`/`stuck`）
**全为 0**，但这是靠**失败关闭蠕行**换来的（速度中位数 0.57 m/s、stall 47–79 帧），
不是真正的车道保持。根因是感知车道连续性：strict 模式下只有约 **11%** 的帧拿到
感知车道（`lane_sel=sensor`；这是 **2026-09-10 口径**，checkpoint 见下节，
2026-09-21 在 v13b 上同一指标为 23.5%）。

> [!IMPORTANT]
> **本节数字必须标明用的是哪个 checkpoint。** 城镇场景在
> `m5_fsd_benchmark.py` 里指定 `seg_model_v13b/best.pt`；离线审计若用
> `Segmenter()` 的默认（`seg_model/best.pt`）会得到完全不同的结论——
> 默认模型近场召回 19.6%/2.2%（左/右），v13b 是 80.2%/80.8%。早期版本的
> 本节曾把默认模型的数字当成城镇现实，据此得出"右侧边界检不出、修法在分割侧"
> 的错误结论，已更正。跑 `scripts/m5_lane_continuity.py` 请显式带
> `--seg-model logs/m5_seg/seg_model_v13b/best.pt`。

用正确 checkpoint（v13b）在最新一轮城镇影子集（217 帧）上量到：

| 指标 | v13b（城镇实际使用） | 默认 `seg_model/best.pt` |
| --- | --- | --- |
| 近场召回 左/右 | **80.2% / 80.8%** | 19.6% / 2.2% |
| 配成双侧本车道 | 14.8% | 33.6% |
| strict `lane_sel=sensor` | 23.5% | 45.1% |
| 线上实测 `lane_paired` | 11% | — |

两点结论：

1. **右侧检出缺口不存在，也不是数据问题。** v13b 左右近场召回对称（80.8% vs
   80.2%）；训练标注本身也是右侧更多（采集 run 的 `R:near` 195.8 px/帧 vs
   `L:near` 165.3 px/帧）。之前那个 "2.2%" 是**用错 checkpoint 的假象**。
2. **换对模型后，离线与线上基本一致**（14.8% vs 11%），所谓"离线 45% / 线上 11%
   的差口"大部分也随错误模型一起消失了。

用正确模型后，瓶颈落在**掩码下游**。已在 v13b 下用 GT 逐项量化（判据：一个被丢
连通域/标线的自身像素有多大比例落在 `label==2` 上，`gt` 列即该比例）：

| 提取器丢弃项 | 数量 | `gt` | 其中真漆画 |
| --- | --- | --- | --- |
| `R:small_h` | 567 | 65% | 481 |
| `L:small_h` | 394 | 65% | 329 |
| `small_area`（L/R） | 185 | 54–56% | 139 |
| `too_sparse`（L/R） | 107 | 54–55% | 86 |
| `too_wide`（L/R） | 26 | 58–60% | 23 |

| 候选门控丢弃项 | 数量 | `gt` | 其中真漆画 |
| --- | --- | --- | --- |
| **`unknown:kind`** | 105 | 54% | **70** |
| `solid:side` | 35 | **0%** | **0** |
| `thin:side` | 31 | **0%** | **0** |
| `dashed:side` | 10 | 0% | 0 |

结论：

1. **侧向门控完全正确**——`*:side` 那些标线的像素 GT 占比是 0%，不是漆画。
2. **提取器与 `unknown` 分类丢掉的确实是真漆画**，但**全是短碎片**：被丢的
   `unknown` 标线世界跨度 `p50 = 0.60 m`、`p90 = 1.21 m`；`small_h` 是
   `w_p50=17, h_p50=5` 的稠密小团。它们**不携带车道边界几何**。
3. 曾试过"允许世界空间上是细长线的 `unknown` 进入候选"，但**实验无效**：最新一集
   328 条 `unknown` 里只有 9 条跨度 ≥4 m、**0 条**通过细长判据，等于什么都没放进去
   （配对率 20.8%→20.8% 因此不构成证据）。

所以真正的缺口不是"过滤器太严"，而是：**城镇帧的 `line` 标注本身由短块组成**。
直接测 GT 连通域形状（同一预处理后，area≥30）：每帧 **p50 17 个连通域**（p90 26），
高 `h` 中位数仅 **7 px**，**只有 23.8% 能过提取器的 `h≥18` 且宽度合规门**。
也就是说"80% 召回的掩码 → 短碎片"不是提取器的 bug：提取器的那几道形状守卫是按
**连续长标线**设计的，而城镇的 `line` 类是虚线短划与短白块（斑马线/停止线/箭头等）
的集合。

由此得到完整因果链与缺失能力：**缺的是一个把同侧、同向的短片段归并成一条边界
（虚线恢复）的阶段**。只有长条状标线能存活到候选池，而存活下来的长条大多根本
不是漆画（侧向门控那 76 条的 GT 占比是 0%），于是配对永远凑不齐两侧。

**该阶段已实现**（`vision/lanes.py::recover_dashed_boundaries` +
`group_world_fragments`，接线在 `Segmenter.detect_lines`）。做法：把掩码连通域
按世界空间方向一致（`|cos| ≥ 0.94`）、横向共线（`≤ 0.45 m`）、纵向连续
（间隙 `≤ 8 m`）归并成链，链被合并成**一条长边界**再进候选池。

实测（3 集 654 帧，v13b，`scripts/m5_lane_continuity.py`）：

| | 配成双侧本车道 | `lane_sel=sensor` | 配对中心 lat |
| --- | --- | --- | --- |
| 归并前 | 20.8% | 45.1% | −0.75（p50，样机口径） |
| 归并后（初值 gap8/lat0.45） | 43.0% | 55.5% | −0.74 ~ −0.95 |
| **归并后（扫描后 gap12/lat0.60）** | **45.6%** | **59.5%** | −0.76 ~ −0.98 |

参数扫描（最新一集 217 帧）：`lat_tol_m` 0.45→0.60 单独带来 +2.8pt 配对率，
再加 `gap_max_m` 8→12 共 +3.7pt。放宽这两个是**有理由的**：检测间隙本就比物理虚线
间隙宽（漏掉一个短划很正常），而弯道上一条虚线的相邻短划用直线拟合时**本就不共线**，
0.45 m 会拒掉真实合并。放宽后配对中心仍在车道内（−0.95 → −0.98 m），是正收益而非
放噪声。

关键点：归并出的边界**本身足够长**，所以它是**凭自身几何合法地**跨过
`LANE_PAIRED_VISION_MIN_SPAN_M = 6.0`，**跨度门槛没有被降低**（见下）。

接线时有一个已量的坑：归并必须只吃**学习掩码**，不能吃
`white_mask = 学习 ∪ 经典CV亮线`。CV 并集里的纹理亮边不是漆画，会污染分组——
喂并集只有 23.9% 配对率，喂学习掩码才有 43.0%。经典 CV 通路仍按 AGENTS.md 保持
"只保底不新增功能"。

**以下四条早期"已排除"的修法要分清状态：**

1. ~~放开标线提取守卫~~：**结论作废**（错误 checkpoint 下测的），但上表显示守卫丢掉的
   是真漆画的短碎片，重测的意义有限。
2. ~~放开候选门控~~：**已用 v13b 重测并判定正确**——`*:side` 的 GT 占比为 0%。
3. 怪分割模型：**不成立**——v13b 召回 73–81% 且左右对称，训练标注也不缺右侧。
4. 时序延续（last-good hold）：掉线是**长时缺失**而非抖动——最新一轮 16 段、
   185 帧、共 101.6 秒，**最长一段 35.6 秒**，1 秒以内的缺口总计只有 0.3 秒。
   结论保留（与 checkpoint 无关）。

`lane_frame_usable` 的 `LANE_PAIRED_VISION_MIN_SPAN_M = 6.0` 门槛**不能降**——
3.2 m 的短配对可以在"每个点都离车很近"的同时让中心偏离导航路线好几米，正是
runs 42/47/52 把车拽偏的原因（`m5_offline_validate.py` 的 `lane-guard` 检查）。
实测过降低它的后果：放行帧中位中心落到 −1.44 m（车道内 82%），但**反面就是 18%
不在车道内**——聚合指标不能否证一条为尾部风险存在的守卫，故已撤回。该门现已补上
缺失的单元测试（`tests/test_lane_fusion.py`）。


### 分割模型的（地图 × checkpoint）矩阵（2026-09-11）

"可跑不同地图"目前的真实状态：**每个地图用哪个分割模型没有定论，而且线上默认用的
不是最好的那个**。用 `scripts/m5_eval_seg.py` 在全部 13 个采集集上离线评出矩阵
（line IoU，越高越好；`run_sanity_check` 只有 20 帧无标线，忽略）：

| 数据集 | v8 | v12（=**当前部署默认**） | v13b |
| --- | --- | --- | --- |
| run_20260815_010127 | **0.1926** | 0.0774 | 0.0057 |
| run_20260830_152448（山区） | **0.2092** | 0.1313 | 0.0208 |
| run_20260830_192743 | **0.1992** | 0.1296 | 0.0224 |
| run_20260901_160311 | **0.0758** | 0.0443 | 0.0084 |
| run_20260901_160826 | **0.2385** | 0.0878 | 0.0147 |
| run_20260901_161340 | **0.2046** | 0.0954 | 0.0182 |
| run_bridge（桥） | **0.3402** | 0.2122 | 0.0474 |
| run_current_1830 | **0.3031** | 0.1509 | 0.0313 |
| run_diverse1 | **0.1923** | 0.0911 | 0.0128 |
| run_diverse2 | **0.2362** | 0.0773 | 0.0090 |
| run_extra1 | **0.2005** | 0.0692 | 0.0081 |
| run_navroute_town（城镇） | **0.0922** | 0.0387 | 0.0109 |
| **总体** | **0.2227** | 0.1186 | 0.0195 |

**v8 在每一个数据集上都最高**；而线上部署的 `seg_model/best.pt` **与
`seg_model_v12/best.pt` 字节相同（md5 一致）**，也就是默认就是 v12。

但**不能据此直接换回 v8**，因为城镇的 v13b pin 依据的是**另一套指标**——用户手工
标注的容差召回（v13b 85.1% / v12 71.6% / v8 43.4%，见 `m4_eval_manual_gate.py`）。
**两套指标的结论是相反的**：v8 在标注 GT 的 line IoU 上最好，v13b 在人工笔画的容差
召回上最好。这个矛盾没有被解决，只是被"按场景 pin 模型"绕过去了——而 mountain
场景**没有 pin**，于是静默使用默认（v12）。

为此本轮补了两件事（不改任何模型选择）：

1. `Segmenter.model_path` 记录**实际加载**的 checkpoint；`fsd_drive` 在**未 pin**
   时也会打印 `segmentation model (UNPINNED default): <path>`——以前不传
   `--seg-model` 就什么都不打印，一个地图被评在哪个模型上无从追溯。
2. 补了 `default_model_path()` 与 `Segmenter.model_path` 的确定性单测。

**裁决结果（2026-09-11 离线完成）**：两套掩码指标在**两个域上都倒挂**，而且倒挂方向一致：

| 域 | 指标 | v8 | v12 | v13b |
| --- | --- | --- | --- | --- |
| 城镇 | 标注 GT line IoU | **0.0922** | 0.0387 | 0.0109 |
| 城镇 | 人工笔画容差召回 | 43.4% | 71.6% | **85.1%** |
| 山区 | 标注 GT line IoU | **0.2092** | 0.1313 | 0.0208 |
| 山区 | 人工笔画容差召回 | 44.5% | 70.7% | **72.9%** |

**关键反例**：v13b 在山区 line IoU 仅 **0.0208**（近乎失效），人工容差召回却给 **72.9%**。
一个把近乎失明的模型评为 72.9% 的指标**不能作为选型判据**——它只测召回、不罚过度预测，
并系统性偏向在该人工标注上训练过的模型。**因此人工门禁降级为 sanity check，选型以
标注 GT 的 line IoU 为准。**

第三方证据是**任务指标**（895 帧钉住城镇 episode，配对率 + 中心是否在本车道）：

| 模型 | 配对率 | 中心 lat 均值 | 中心在本车道 |
| --- | --- | --- | --- |
| v8 | 5.3% | −0.639 | **68.1%** |
| v12 | 4.6% | +0.083 | 22.0% |
| **v13b** | **26.0%** | −0.212 | 28.8% |

**任务指标也是分裂的**：v13b 给得多但位置偏，v8 给得少但位置对。**没有任何一个 checkpoint
在两个轴上都好**——所以"换指标"解决不了选型，真正缺的是一个兼顾两者的模型（重训/域平衡，
属"可深度学习"轴）。

**本轮据此落地的改动**：给 `mountain` **显式 pin 上 v8**（此前无 pin，静默使用与 v12 字节相同的
默认模型；按客观指标 v8 在本域 0.2092 ≫ v12 0.1313）。城镇维持 v13b pin（其配对可用率 26%
是当前行车所必需），**部署默认仍为 v12 未提升为 v8**——因为任务指标显示 v8 的配对率只有 5.3%，
全局提升会让未 pin 的场景可行驶性骤降。两处 pin 及理由均已写进各自的场景注册表注释。

> **2026-10-20 更正**：上面这段是 **2026-09-10 的选型记录**。当前代码的默认权重是
> `logs/m5_seg/seg_model/best.pt`（2026-09-13），不是 v12 也不是 v8；见文首「验收口径」第 3 条。



### 车身包络权威（2026-09-10）

- 车体矩形只有一处权威：`config.EGO_HALF_LENGTH_M` / `EGO_HALF_WIDTH_M`
  （2.2 x 0.9 m，etk800），由 `beamng_autopilot/vehicle_body.py` 统一投影。
  候选可行性（`planning/constraints.py`）、`safety_monitor.py` 与
  `scripts/m5_fsd_drive.py` 的车身越线/越界判定共用同一个矩形，不再各自写死。
- 检测走廊同样只由这一处派生：`vehicle_body.CORRIDOR_HALF_WIDTH_M`
  （`HALF_WIDTH_M + CORRIDOR_MARGIN_M(0.7) = 1.6 m`）被 `safety_monitor`
  的避障缓行走廊和 `fsd_stack` 的前向/路径净空直接引用；`speed_profile`
  的 2.0 m 仍是"共享走廊 + 纵向刹车带 0.4 m"。任何模块都不得再自造第二套车宽。
- 计划路径的车身检查按 ≤0.73 m 插值姿态**扫掠**（原来只在路点处盖一次矩形），
  两个路点之间被边界戳到的偏航车身不再漏检。
- 横向权威不变：车在车道内的位置只来自感知标线/边界；感知不可用只有
  刹停 / 保持航向 / 落到路面安全点，不用地图线加偏移。
- 越界指标与终点姿态对齐同样只认感知（2026-09-10）：
  `fsd_drive._perception_off_road_m` 把车体四角对所有**本帧感知到的**车道
  边界取最差越出量（没有边界=未知=0，绝不回退地图；旧的 nav 中线 +
  DecalRoad 道路边缘 `road_off` 已删除）。终点停靠段的回正爬行只跟感知到的
  本车道方向（`painted` / `sensor_lane`），来自导航切线的 `route` 兜底
  不再驱动转向，缺感知就保持刹车 —— telemetry 的 `end_dir_src` 可查。
  终点直行停止参考替换掉规划路径后会**重跑一遍车身/占用安全契约**，
  不通过就退回已批准的规划路径（telemetry `end_rejected`）。


### 离线评测与数据工具（2026-08-30）

- **FSD 基准判分（2026-09-05）**：`scripts/m5_fsd_benchmark.py`——场景注册表
  （mountain 山地发卡弯 / town / free）+ `eval.score_run` 硬指标裁决
  （0 压线 / 0 出右缘 / 0 上路外 / 0 倒车 / 0 卡死，goal 场景 8m 内到点），
  驱动走 `beamng_autopilot.fsd_drive.run`，产出
  `logs/fsd_benchmark/scorecard_*.json`；`--score` 可离线重判。判分带
  `settle_s=3.0` 起步收敛窗（teleport 后语义头预热 + 感知落位不算驾驶）。
  **首个 PASS（scorecard 口径，非 strict 验收门）**：mountain 场景 184.2m，0 压中线 / 0 上路外 / 0 倒车 /
  0 卡死，终点保持距 goal 5.1m；`line_lat` 均值 +0.23m（全程本车道）；
  tick p50 123ms / p90 271ms（相机环收缩为 front_main 后）。
  **多场景 PASS（2026-09-05，scorecard 口径）**：mountain 184.2m + town 89.1m 双场景
  全零违规（0 压线 / 0 上草 / 0 倒车 / 0 卡死），town 终点保持距 goal
  5.1m。**M4 DQN 决策层落地（2026-09-05）**：`beamng_autopilot/rl/`——
  gym 风格 `DecisionSpeedEnv`（离散 cruise/ease/slow 目标速度决策，
  offline 跟车仿真与实车同观测契约）、`DQNRuntime` 把已训 SB3 DQN 接进
  FSD 驾驶决策层（只允许降低 plan 目标速度，转向与安全层保持权威；
  `--dqn-model/--no-dqn`，遥测 dqn_act/dqn_ms）。
  `scripts/m4_train_dqn.py --steps 150000` 离线训练+评估闭环完成：
  策略 12 回合**零碰撞**（reward 95.4）vs 永远巡航基线 100% 碰撞
  （reward 36.4），模型+报告在 `logs/m4_dqn/`。
  **LiDAR 逐类分类（2026-09-05）**：`perception.classify_lidar_obstacle`
  按几何特征给聚类标记 tree（细长+高）/ guardrail（低矮长条）/
  wall（大面高墙），类别进 label（category 保持 lidar 供下游过滤），
  遥测导出逐类计数与最近距离（cls_tree/cls_guardrail/cls_wall + *_d）。
  town 实车（224 帧，带 NPC）：guardrail 224 帧（峰值 20 簇、最近
  3.44m）、wall 221 帧（峰值 17、最近 2.66m）、tree 27 帧（最近
  9.42m）；同轮 dqn_act 223/224 帧在环（cruise/slow 决策）、
  bc_steer 224/224 帧、YOLO 54 帧检出 NPC——四条感知/决策链路同一
  实车轮次在环的直接证据。**两项后续优化已落地**：① 感知优先路宽——
  `occupancy.drivable_half_width_m` 从 BEV 可行驶栅格实测路宽（2-14m
  带内横向跨度百分位，证据门控），DecalRoad 边缘内收时以感知测量取代
  map 先验（road_off 与 lat_left/lat_right 一致外扩修正），town 假
  off-road 156 帧 → 0；② DQN 观测分布匹配——offline env 加入常值
  路缘杂波（closest_obs 3-10m）与 60-120 跟踪簇，重训 150k 后碰撞率
  0.083（可复现）且实车 dqn_act 恢复 cruise 主导。剩余已知项：NPC
  遭遇段 monitor 'grazes obstacle' 裕量偏紧（0.75m 间隙被判 graze 而
  停车），属安全裕量调参，待单独一轮。
  **DAVE-2 BC 已接入仲裁链**：`neural/bc_runtime.py` 加载 M3
  checkpoint，`steer_to_path` 把转向预测 roll out 成恒曲率弧，
  safety monitor 逐帧核验后按 fsd → e2e → bc → rule 排序参与仲裁
  （`--bc-model/--no-bc`，遥测 bc/bc_steer/bc_ms）。**YOLO 交通验证**：
  `--traffic N` 沿路线右侧路缘停 NPC 车（beamngpy vehicles API，
  先清理旧 NPC），town 实跑中 YOLO 110/221 帧稳定检出并在 NPC 后
  1.3m 保持安全停车——感知→融合→规划→控制的完整闭环得到实车验证。
  同轮修复：栈侧路线速度剖面的坏 import（`from .speed_profile` 指向
  不存在的模块，从未运行过——warn-once 诊断揪出）、路线 snap 用 A*
  首段图对角线当朝向（78° 斜向出生）、倒车脱困油门在草地上推不动车
  （0.06 → 有界爬升 0.45）、压线容差随规划速度收紧（0.35m @低速 →
  0.2m @6m/s）。
  **运行时契约收紧（2026-09-10）**：E2E/BC 学习路径进入仲裁前统一过
  `planning.validate_learned_path`（有限值/前向/横向/倒步/曲率），不通过
  只记 `e2e_reject`/`bc_reject` 遥测并禁用该候选，安全监控仍是最终权威；
  DQN checkpoint 校验观测形状、动作映射、归一化与决策 dt，训练侧同时落
  `.meta.json`，不匹配 fail-closed 禁用，运行日志与遥测同步带出
  `dqn_contract_*` 状态；影子 episode 写 schema + 模态标签 + git/模型权重
  provenance，数据集拒绝未知 schema，并暴露 episode 版本/provenance 供
  训练前审计。

- `m5_e2e_probe.py --data <dir> --weights <ckpt>`：批量回放评测，输出动作误差 /
  接管率 / 轨迹误差到 `logs/m5_e2e/report.json`，并把最差 Top-N 帧截图存到
  `logs/m5_e2e/worst/`（直接定位模型失效场景）。
- `m5_train_e2e.py --drop-takeover-ge 0.5 --dedup`：训练前自动剔除回放中高接管率
  的坏集；`--dedup` 跳过连续近似重复帧，缩短训练并减少过拟合。
- `m5_collect_seg.py --town`：限定城镇标线密集区采集分割真值
  （`--area-center / --area-radius` 可自定义区域）。

- 真值抽检（2026-09-01）：山区/沿海路段约一半帧没有任何标线像素（line 类
  稀疏），line IoU 0.33 的瓶颈主要是**数据构成**而非模型；城镇采集
  （`--town`，900 帧 / 60.9 万标线像素 / 677 每帧）已补上标线密集段。

- 车道侧与录制（2026-09-02/03）：`m5_fsd_drive` 起步/重启落**右车道**（不再从
  路线中线起步）；2026-09-03 起起步定位改为**纯感知**：语义头 warm 后投影漆画
  线，把车放到"标线右侧 1.5m=本车道中心"，彻底删除路线中线+偏移常量
  （`SNAP_LANE_OFFSET_M`），感知不可见才留在路面安全点。录制（`m5_shadow_drive`）
  用同样规则 + map_lane 右车道参考 + lane_center 候选，标签不再骑中线；
  `fsd_drive` 在线**漆画线横向指标**（`line_lat`，每帧投影语义标线报车在标线
  哪侧，结束汇总）。`m5_autopilot --fsd` 可把 FSD 分层规划作为转向前端（规则
  路径兜底，默认关闭）。2026-09-03 终点刹停同样改为**纯感知**：最后 20m 的
  横向参考来自漆画线投影（本车道中心），感知不可见时**不加任何地图/导航线横向
  拉拽**，只保持当前航向直行刹停；标线在终点段闪烁/消失时会短时沿用**最近一次
  感知到的本车道中心**（≤2s 且车仍在该线附近）继续横向收敛，telemetry 新增
  `end_ref`（live-perception / last-good-hold / straight-hold）可区分是哪一种。
  `m5_fsd_drive` 驾驶路径已无「导航线+偏移」残留（唯一保留的 `right_offset`
  在旧 M5 规则驾驶 `LocalPlanner` 里，作为兼容兜底，FSD 栈不使用）。
- 稳态标线修正（2026-09-03）：新增 `PaintedLineLateralCorrector`
  （`vision/lanes.py`）——行驶中每个 tick 复用语义标线反投影，把近端 12m
  转向路径按"感知本车道中心"限速拉正（死区 5cm / 限幅 1.0m / 速率 1.2m/s，
  感知掉线先 hold 2s 再衰减），遥测新增 `plc_shift/plc_desired`；全链路
  仍是纯感知横向，无导航线/地图线偏移。
- PLC 激活门控（2026-09-04）：`PaintedLineLateralCorrector` 增加策略门控
  （`vision/lanes.py::painted_line_correction_active`）——只在感知标线可信、
  当前不是规则来源兜底帧、且未进入终点停靠段的帧才介入，门控状态写入
  telemetry 并接进 `m5_fsd_drive` 的 engage 判定，避免在感知漂移/兜底帧
  里把车往错误方向拉。
- 分割训练流水线（2026-09-04）：断点续训落地（每轮自动落盘
  `checkpoint_last.pt`，`--resume` 可从中断轮次续训，不再白跑 2h+）、
  实时日志改进、`torch.amp.GradScaler` API 清理弃用告警。
- 分割模型 v8 真实泛化（2026-09-04）：在 **7 个从未参与训练的 run**
  （3832 帧，山区/沿海同域）上 held-out line IoU **0.5396**（近场 0.5626，
  各 run 0.27-0.74）——v8 的泛化其实是健康的；此前"v8 只有
  0.2218"是对它**训练见过**的 run_bridge/run_navroute_town 的误读，
  不是 held-out。（2026-10-20 更正：当前部署默认**不是** v8，见文首验收口径。）
- 分割模型 v9 退步原因（2026-09-04）：v9（10 run / 6532 帧全量混合）在
  完全未见的城镇+桥上 held-out（925 帧）上 line IoU 仅 **0.110**，且对
  同域 run 也系统性低于 v8——**混入大量标线稀疏 run（line 像素占比
  ~0.0006-0.0025）会教模型"标线很稀有"，line 召回全面掉档**；v9 仅作
  记录，不部署。
- 分割模型 v10 实验（2026-09-04）：改用 `--min-line-frac 0.003` 只保留
  标线密集帧（1253 帧）+ `--split per-run` 公平验证，epoch 18 时城镇+桥上
  held-out line IoU **0.1214**，略高于 v9 但远低于 v8 同域值——结论：
  过滤方向收益有限，**域外（小镇/桥上）泛化瓶颈在数据域不够，不在过滤**；
  （本轮训练在 ep 26 提前停止，val mIoU **0.8084** 为当时最优，held-out
  结论以 ep 18 检查为准）。下一步把小镇数据纳入训练、另行采集真正全新
  held-out。部署目录保的是 `seg_model/best.pt`（2026-09-13），不是 v8。
- 评估工具（2026-09-04）：`m5_eval_seg.py` 按 run 分组输出 line IoU /
  近场 / 标线像素占比，`m5_train_seg.py` 新增 `--min-line-frac` 帧过滤与
  `--split per-run` 验证划分（避免稀疏 run 主导验证集），均有单测。
- `m5_pipeline.py --cycles N --dedup --drop-takeover-ge 0.5`：录 → 训 → 回放评测
  一键循环，报告自动落盘。

- 实验记录（2026-08-31）：`--line-morph`（分割标线形态扰动）、`--dedup` 与
  `--drop-takeover-ge`（E2E）在离线指标上目前均为**负优化**（v7 标线
  line IoU 0.33→0.03；E2E v2/v3 接管率 ≥ 默认全量 v1），故默认关闭/不用，
  保留为数据量增大后的消融选项。


### 架构层面

| 问题 | 影响 | 优先级 | 状态 |
| --- | --- | --- | --- |
| **`planner.py` 单文件 2790 行** | 可维护性极差 | 高 | ✅ 已拆分为 `planner/` 包（6 个子模块） |
| **`lane.py` 1500 行** | 维护困难 | 高 | ✅ 已拆分为 `lane/` 包（6 个子模块） |
| **`m5_autopilot.py` 主循环 2516 行** | 脚本不可测试、不可复用 | 高 | ✅ 已拆分为 `autopilot.py`（AutopilotSession 类）+ 薄脚本 |
| **53 处裸 `except Exception`** | 真实错误被掩盖 | 中 | ✅ 已清理（6 个模块，140 行改动） |

#### 重构方案

**`planner.py` → `planner/` 包** ✅ 已完成：

```
beamng_autopilot/planner/
├── __init__.py      # re-export LocalPlanner，保持外部 import 不变
├── constants.py     # 53 个魔数常量 + _MapLaneBoundary 类
├── geometry.py      # 18 个纯数学函数（曲率、投影、距离）
├── obstacles.py     # 14 个障碍物几何/分类/碰撞检测函数
├── solid.py         # 5 个实线检测/噪声过滤/禁止穿越函数
└── core.py          # LocalPlanner 类 + creep_speed
```

**`lane.py` → `lane/` 包** ✅ 已完成：

```
beamng_autopilot/lane/
├── __init__.py      # re-export pair_lane_markings, LaneTracker 等
├── constants.py     # 55 个车道追踪常量
├── pairing.py       # 19 个视觉标线配对函数
├── lidar.py         # LiDAR 射线走廊估算
├── fusion.py        # 视觉 + LiDAR 传感器融合
└── tracking.py      # LaneTracker 类 + 帧间跟踪/稳定性检查
```

**`m5_autopilot.py` → 薄脚本 + 库** ✅ 已完成：

```
beamng_autopilot/
├── autopilot.py     # AutopilotSession 类：主循环、状态机、遥测（从脚本提取）
├── hud.py           # 已有，保持不变
└── hotkeys.py       # 已有，保持不变

scripts/
└── m5_autopilot.py  # 薄入口：解析参数、创建 AutopilotSession、run()
```

脚本只保留 ~100 行的参数解析和组装逻辑，核心循环移入 `beamng_autopilot/autopilot.py` 作为可测试的类。

**执行节奏**：建议按 planner → lane → autopilot 的顺序分三个 PR 逐步拆分，每个 PR 独立可回滚。

### 感知与视觉

| 问题 | 影响 | 优先级 |
| --- | --- | --- |
| **传统 CV 阈值在 Tech 真渲染帧上几乎失效**：标线 recall 仅 1.5%，边界误差 0.8-1.0m | 没有学习式分割模型时，Steam 回退路径的车道检测基本不可用 | 已缓解（有 UNet 回退） |
| **学习式分割模型泛化能力未验证**：当前 UNet 仅在 italy/smallgrid 两个地图上训练 | 换地图可能需要重新采集训练数据 | 中 |
| **视觉检测依赖游戏窗口实时画面**：窗口最小化或被遮挡时降级为无视觉模式 | 多任务切换时自动驾驶功能失效 | 中 |
| **LiDAR 聚类有 117-139ms 延迟**：360 点云的体素降采样 + 聚类管线耗时较长 | 高速场景下障碍物更新可能滞后 | 低 |

### 决策与规划

| 问题 | 影响 | 优先级 |
| --- | --- | --- |
| **超车决策基于规则状态机**：`OvertakeStateMachine` 的阈值（1.5s 持续、0.4s 确认）是硬编码的 | 不同道路场景下超车行为可能过于保守或过于激进 | 中 |
| **A* 路径规划网格分辨率固定 0.5m**：`GRID_RES = 0.5`，网格范围 55m × 40m | 密集场景下计算量大；稀疏场景下精度浪费 | 低 |
| **实线检测的噪声过滤参数多且脆弱**：`SOLID_*` 系列有 12 个常量，用于过滤误检 | 换地图或光照变化后可能需要重新调参 | 中 |
| **PurePursuit 预瞄自适应** | `find_target`/`steering` 现接受 `speed=`，内部走 `adaptive_lookahead`（向后兼容，不传仍用固定值） | 高速 S 弯/缓弯转向平稳 | ✅ 已接线（API + 测试）；rule/FSD 驾驶循环此前已手动设置 lookahead |

### 模仿学习（M3）

| 问题 | 影响 | 优先级 |
| --- | --- | --- |
| **低帧率（<10fps）下训练效果有限**：早期 PoC 仅 2.4fps、229 帧，模型退化为常数预测 | 需要高频采集（≥10fps）+ 多弯道多圈数据才有训练价值 | 已缓解（Tech 采集可达 7fps） |
| **单地图训练的模型泛化差**：`bc_tech_smallgrid.pt` 仅在 smallgrid 上验证 | 换地图或换车型后模型可能失效 | 中 |
| **缺乏闭环评估指标**：目前只有 val MAE / R²，没有实际驾驶中的横向偏差、碰撞率等指标 | 无法量化模型在真实驾驶中的表现 | 中 |

### 决策层（M4）

| 问题 | 影响 | 优先级 |
| --- | --- | --- |
| **DQN 训练尚未完成**：离线验证基于规则基线，没有真正的 RL 策略 | M4 功能名存实亡 | 低（当前优先 M5） |

### 运行时与工程

| 问题 | 影响 | 优先级 |
| --- | --- | --- |
| **双运行时的 Tech 路径未经 CI 测试**：Tech 专属功能（annotation、LiDAR）只能在有 Tech 授权的机器上手动验证 | 回归测试覆盖不完整 | 中 |
| **缺少类型注解**：虽然使用了 `from __future__ import annotations`，但多数函数缺少参数和返回值类型标注 | IDE 补全和静态检查效果差 | 低 |
| **日志体系不统一**：部分模块用 `print`，部分用 `logging`，遥测走 JSON 文件 | 排障时信息分散，难以聚合分析 | 低 |

## 与相关项目的关系

- [BeamNG.drive](https://beamng.com/)：物理仿真驾驶游戏平台
- [BeamNGpy](https://github.com/BeamNG/BeamNGpy)：BeamNG.drive 的 Python API
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)：实时目标检测框架
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)：强化学习算法库
- [DAVE-2](https://arxiv.org/abs/1604.07316)：端到端自动驾驶神经网络架构
