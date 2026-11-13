# T16 独立物理标定 Stage 3f 预注册：均匀蓝色立方靶面（2026-11-13）

> 状态：**预注册，先于实现/采集。** 本文写定时尚未执行 Stage 3f
> live；不得用 Stage 3a/3b/3c/3d/3e 的帧做参数选择、门限调整或
> 补判。
>
> 授权边界：用户已明确允许**用 BeamNG 自带 `cube_1m.dae` +
> 自带蓝色实例色**构造均匀靶面；不新增外部 DAE/材质文件，不引入
> 域外资产。若实例色/材质在渲染中不生效，按
> **`UNKNOWN/target_not_usable`** 记录，不用白色靶面、AABB 面或
> 旧帧替代。

## 1. 背景与唯一变化

Stage 3c/3d/3e 已证明：

- AABB 可见面与网格蓝色材质面都不是均匀蓝色表面；
- `modular_01_blue` 的波纹暗部/深色框架/背光面使预测面积系统性
  大于观测 1.25–1.42 倍，IoU 中位 0.517–0.538，最高 0.566；
- 同靶面的朝向/阈值微调已到边界，继续只会对旧帧调参。

Stage 3f 的唯一变化是**更换靶面几何/外观**：用自带 1 m 立方体
按固定比例缩放为 3.2 m × 0.4 m × 2.6 m 的均匀蓝色板，正面为
平整矩形，不含波纹、框架、开口或贴图纹理。相机、站点、姿态、
帧数、观测流程、残差、拟合结构和全部门限不变。

## 2. 资产与几何

- 形状：`art/shapes/material_preview/cube_1m.dae`（BeamNG 自带）；
- DAE SHA-256：
  `8beb3183a2cdbd8ff83bef45519e2c0cb81c395d71e4427f82c132a8b7e81122`；
- 几何：`cube_1m_c70_001-mesh`，12 个三角面，单一材质
  `BlankWhite-material`；DAE 局部坐标 x/y ∈ [-0.5, 0.5]，
  z ∈ [0, 1]；
- 场景缩放：`scale=(3.2, 0.4, 2.6)`；
- 缩放后局部 AABB：
  min `(-1.6, -0.2, 0.0)` m，
  max `(1.6, 0.2, 2.6)` m；
- 朝向：`target_yaw_deg=0`（与 Stage 3c/3e 相同的受光侧面朝向）；
  正面为 3.2 m 宽 × 2.6 m 高的平整矩形；
- 位置：`station_m=35`、`lateral_m=0`，底面置于地面；
- 颜色：在 `ScenarioObject` 上设置
  `instanceColor="0 0 1 1"`、`useInstanceRenderData=true`；
  这是 BeamNG 自带的实例色机制，不新增材质文件；
- 目标只进入训练残差，不进入留出验证。

> 若 `instanceColor`/`useInstanceRenderData` 在该 TSStatic 上不生效，
> 立方体会渲染为白色，蓝色观测为空；该情况按第 7 节判
> `UNKNOWN/target_not_usable`，不把白色靶面当成蓝色靶面，也不
> 改用 AABB 面。

## 3. 观测定义

- 网格：读取上述 DAE 的 12 个三角面，按 `scale=(3.2,0.4,2.6)`
  缩放；材质 `BlankWhite-material` 视为靶面（渲染侧由实例色着色）；
- 所有面均可计入蓝色（`abs(world_normal_z) <= 1.0`），因为整个
  立方体都是同一蓝色外观；
- 每帧由 `target_bbox` 的 8 角点恢复目标位姿，将缩放后的网格变换
  到世界坐标；按声明相机中心做背面剔除；
- 所有参与几何进入逐像素最近前向深度缓冲（当前场景仅有该目标，
  仍保留 z-buffer 规则）；最近片元为靶面材质时记为蓝色；
- 预测蓝色面积 `<300 px` → `invalid_predicted_area`；
- 网格缺失、SHA 不符、解析失败 → `invalid_mesh`；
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
- 目标：`--target-kind panel`
  `--target-asset uniform_blue_panel_v1 --target-yaw 0`；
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
2. 实例色/材质未生效（无蓝色连通区）、网格/SHA 不匹配或目标门
   失败 → **`UNKNOWN/target_not_usable`**，不拟合、不扩四站；
3. 目标门通过但单站拟合任一主判据失败 → `NOT_IDENTIFIED`
   （贴边则 `NOT_IDENTIFIED/bound`）；
4. 单站拟合全部通过 → `UNKNOWN/single_site_target_feasibility`；
5. 只有另行预注册的四站确认全部通过，才允许
   `CALIBRATED_STAGE3`。

不得因为 Stage 3f 的靶面是“为标定构造的”就把它称为计量级
标定板；通过只说明该均匀靶面/该批数据可行，不说明相机不可
标定或已标定。

## 7. 预期与失败解释

- **目标门通过**：说明均匀蓝色表面能提供稳定观测；随后按第 6 节
  进入单站九参数拟合；
- **目标门仍失败**：说明即使均匀靶面也不能与颜色观测达到 0.55；
  按 `UNKNOWN/target_not_usable` 记录；不放宽 0.55，不挑帧，
  不用 Stage 3a–3e 帧补判；
- **实例色未生效**：立方体渲染为白色、蓝色连通区为空；这是
  资产/材质机制失败，不是相机或几何失败；保留 attempt 和诊断
  帧，不用白色靶面继续；
- **目标门通过但拟合失败**：结论是“该靶面/该残差仍不足以识别
  内参”，不是“相机不可标定”；
- **单站全过**：只说明 S1 单站可行，必须另起四站确认。

## 8. 实现与代码边界

预计改动：

- `scripts/m5_vertical_target.py`：
  - `PANEL_ASSETS["uniform_blue_panel_v1"]`：shape、scale、min/max、
    DAE 包内路径/SHA、几何名、材质、实例色、法向上限；
  - `load_panel_mesh`：对非单位缩放资产应用 `mesh_scale`；
  - `panel_pose/panel_corners` 继续只用缩放后的 min/max；
- `scripts/m5_controlled_scenes.py`：
  - panel 分支把 `scale` 传给 `ScenarioObject`，并传
    `instanceColor`/`useInstanceRenderData`；
- `scripts/m5_calibration_multiview_fit.py`：
  - `_target_constants` 从已加载网格读取材质/几何/法向上限，
    不硬编码 `modular_01_blue` 的值；
- `tests/test_vertical_target.py`、`tests/test_calibration_live.py`：
  - 立方体缩放/AABB/材质/全蓝面、合成 IoU、目标门路径；
- 采集/拟合命令与 Stage 3e 相同，只换 `--target-asset` 和
  `--target-yaw 0`。

若实现中发现需要改变本文的资产、缩放、朝向、观测或门限，必须
先改本文并说明理由；不得在 live 后修改。

## 9. 边界

- 这是用户明确授权的“自带 cube + 自带蓝色实例色”靶面，不是
  外部 DAE/材质，也不是人工标注；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 目标门/拟合失败均为有效证据，保留 attempt、帧清单和日志；
  不删除失败/隔离记录，不重写历史。
