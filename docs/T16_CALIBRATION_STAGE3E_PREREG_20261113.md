# T16 独立物理标定 Stage 3e 预注册：受光朝向下的网格/材质蓝色可见面（2026-11-13）

> 状态：**预注册，先于实现/采集。** 本文写定时尚未执行 Stage 3e
> live；不得用 Stage 3d 的 `attempt_mz5n_pcx` 或 Stage 3a/3b/3c
> 的帧做参数选择、门限调整或补判。
>
> 背景：Stage 3d 已证明网格材质观测的几何部分正确（预测轮廓与
> 渲染容器端面重合），但 `target_yaw=-90` 把容器较窄的波纹端面
> 转向相机，且该面处于背光侧；预注册 HSV 蓝色观测只捕捉到高光
> 小块，49 帧 IoU 仅 0.044–0.108，47 帧无可用蓝色连通区。
> Stage 3e 的唯一变化是**把目标朝向改回 Stage 3c 的受光侧面
> （`yaw=0`）**，观测定义、遮挡规则、残差、拟合结构和全部门限
> 保持不变。

## 1. 数据边界

- 必须使用**全新 attempt**；Stage 3e 的目标门、拟合、`fx` 剖面
  和留出判定只使用该 attempt 的帧；
- 不得复用 Stage 3d `attempt_mz5n_pcx`、Stage 3c
  `attempt_54jon60x`、Stage 3b `attempt_72m_i6m1`、Stage 3a
  `attempt_0ttarst8` 或更早批次的帧；
- 不得用旧帧挑选姿态、朝向、阈值或残差权重；Stage 3d 的诊断
  只用于确定“朝向是唯一变化”，不用于调参；
- 失败 attempt、帧清单、日志和诊断产物全部保留，不删除、
  不覆盖、不重导出。

## 2. 目标与物理朝向

- 资产：`modular_01_blue`；DAE
  `art/shapes/objects/modular_container/modular_01_blue.dae`，
  SHA-256 `62cb911e2209027e4133c85af4a4268e9d105a23a7e056cb0a9730ca04e562ff`；
- 只使用 `Mesh_3424-mesh` 与 `Mesh_3981-mesh`；排除
  `Mesh_3171-mesh`（lod_vertcol）与 `Mesh_013-mesh`（碰撞）；
- AABB 与 Stage 3b/3c/3d 相同：
  min `(-1.670008, -1.281938, -0.07112306)` m，
  max `(1.670004, 1.282496, 2.650644)` m；
- **`target_yaw_deg=0.0`**（`panel_pose` 的默认朝向，即 Stage 3c
  使用的受光侧面朝向）；目标位于 `station_m=35`、`lateral_m=0`；
- 目标只进入训练残差，不进入留出验证。

> 与 Stage 3d 的唯一实验变量是 `target_yaw`：`-90` → `0`。
> 不改变资产、网格、材质规则、相机、姿态、帧数、观测或门限。

## 3. 观测定义（与 Stage 3d 相同）

- 蓝色材质：`si_metal_roof-material`；
- 侧壁规则：`abs(world_normal_z) <= 0.5`（排除顶面）；
- 每帧由 `target_bbox` 的 8 角点恢复目标位姿，将网格变换到世界
  坐标；按声明相机中心做背面剔除；
- 所有参与几何（含深色框架）进入逐像素最近前向深度缓冲；
  只有最近片元为蓝色时该像素才记为蓝色；
- 预测蓝色面积 `<300 px` → 该帧 `invalid_predicted_area`；
- 网格缺失、SHA 不符、解析失败 → `invalid_mesh`，该帧不通过；
- 观测仍为最大蓝色连通区；`<300 px` → `no_target`；
- 目标门仍为每帧 **IoU ≥0.55**；每姿态/视角 **2/3** 帧通过；
  每视角 **≥6/8** 个姿态；每站 **≥24** 帧目标样本。

## 4. 残差与拟合（不变）

- 代表帧：通过帧中观测蓝色面积最接近中位数的帧；
- 四段轮廓弧的对称 Chamfer 距离，按 `r*(depth/fx)` 转米；
- 目标残差权重仍为 0.5；无效样本仍按 4 × 10 m 固定惩罚；
- 九参数结构不变：每视角 `fx/cx` + 共享 `gz_off`；
- 主拟合、站点/姿态留出、`fx` ±5% 剖面、`fx` 极差 ≤5%、
  `cx` ≤2 px、`gz` ≤0.05 m、无贴边等判据全部不变；
- 单站可行性即使全部通过，也只判
  **`UNKNOWN/single_site_target_feasibility`**，不产生
  `CALIBRATED_STAGE3`；
- 四站确认必须另行预注册。

## 5. 采集设计

- 站点 S1；`noon_clear`；TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- 目标：`--target-kind panel --target-asset modular_01_blue`
  `--target-yaw 0`；
- **全新 attempt**；单实例、帧清单 SHA-256、engine 清理、
  `EVIDENCE_READY` 等门禁沿用既有协议；
- 采集前确认无 BeamNG 进程；采集后必须 `engine_gone=true`、
  `ownership_verified=true`；
- 天气读回若仍为 `null`，记录为“未独立读回 clear”，不冒充
  已验证。

## 6. 判据与 verdict

数值门不变：

- 目标可行性：0.55、2/3、6/8、24 帧；
- 主拟合：留一站 4 折全部中位 ≤0.05 m、最大 ≤0.10 m；
  留一姿态 5 组全部中位 ≤0.05 m、最大 ≤0.10 m；每视角 ±5%
  `fx` 剖面 ≥2×；`fx` 极差 ≤5% 均值、`cx` ≤2 px、
  `gz` ≤0.05 m、无贴边；每站/视角 ≥8 姿态、≥16 线位样本；
  目标可行性门通过。

判定顺序：

1. 采集不 `EVIDENCE_READY` → `UNKNOWN`，不产生目标样本；
2. 网格/SHA 不匹配或目标门失败 →
   **`UNKNOWN/target_not_usable`**，不拟合、不扩四站；
3. 目标门通过但单站拟合任一主判据失败 → `NOT_IDENTIFIED`
   （贴边则 `NOT_IDENTIFIED/bound`）；
4. 单站拟合全部通过 → `UNKNOWN/single_site_target_feasibility`；
5. 只有另行预注册的四站确认全部通过，才允许
   `CALIBRATED_STAGE3`。

不得因为 Stage 3e 的朝向与 Stage 3c 相同，就把结果当成 Stage 3c
的“重判”；观测定义不同（网格材质 vs AABB 面），且数据是全新
attempt。也不得把单站结果写成 `CALIBRATED`。

## 7. 预期与失败解释

- **目标门通过**：说明在受光朝向下，网格蓝色材质观测能与颜色
  观测达到 0.55；随后按第 6 节进入单站九参数拟合；
- **目标门仍失败**：说明网格材质/颜色观测在该朝向下仍不可用，
  按 `UNKNOWN/target_not_usable` 记录；不放宽 0.55，不挑帧，
  不用 Stage 3c/3d 帧补判；
- **目标门通过但拟合失败**：结论是“该靶面/该残差仍不足以识别
  内参”，不是“相机不可标定”；
- **单站全过**：只说明 S1 单站可行，必须另起四站确认；
- 网格读取失败/SHA 不符：`UNKNOWN`，保留失败 attempt。

## 8. 实现与代码边界

Stage 3d 已实现网格材质观测、深度遮挡、目标门、残差与拟合
接线；Stage 3e 只改变采集参数 `--target-yaw 0`，预计**不需要
新增代码**。若执行前发现需要改代码，必须先改本文并说明理由，
不得在 live 后修改观测定义或门限。

执行命令（采集前检查无 BeamNG 进程）：

```
.venv\Scripts\python.exe scripts\m5_calibration_capture.py --run \
  --site S1 --roles front_main front_narrow cal_high cal_low \
  --stations 8 10 14 18 22 26 --laterals -2 0 2 --yaws 0 \
  --frames-per-pose 3 --target --target-kind panel \
  --target-asset modular_01_blue --target-yaw 0
```

拟合/目标门：

```
.venv\Scripts\python.exe scripts\m5_calibration_multiview_fit.py \
  --attempt <新 attempt> --out <诊断 JSON> --target \
  --target-measurement mesh_material --target-asset modular_01_blue
```

## 9. 边界

- 本文的“蓝色可见面”仍是资产网格上的
  `si_metal_roof` 侧壁片元，不是 AABB 面，也不是人工标注/
  纹理颜色分类；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 目标门/拟合失败均为有效证据，保留 attempt、帧清单和日志；
  不删除失败/隔离记录，不重写历史。
