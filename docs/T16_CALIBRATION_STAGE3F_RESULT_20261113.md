# T16 独立物理标定 Stage 3f S1 可行性结果（2026-11-13）

> 状态：**采集 `EVIDENCE_READY`；目标门 `UNKNOWN/target_not_usable`。**
> 96/96 帧 `target_present=true`（声明 bbox），但渲染帧中**没有
> 目标**：抽检帧蓝色像素为 **0**，最大蓝色连通区不存在；96/96 帧
> 判 `no_target`。**未进入拟合、未扩四站、未产生
> `CALIBRATED_STAGE3`；0.55 未放宽。**
>
> 数据边界：本结果使用**全新 attempt** `attempt__upryfe4`；
> Stage 3a/3b/3c/3d/3e 的帧均未进入本次目标门、拟合、profile 或
> 留出判定。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt__upryfe4`
- 站点 S1；8 姿态 × 4 视角 × 3 帧 = **96 帧**；全新 attempt；
- 目标：`uniform_blue_panel_v1`，`kind=panel`、`station_m=35`、
  `lateral_m=0`、`yaw_deg=0`；
- 资产：`art/shapes/material_preview/cube_1m.dae`，
  `scale=(3.2, 0.4, 2.6)`，`instanceColor="0 0 1 1"`，
  `useInstanceRenderData=true`；
- 采集结果：`status=EVIDENCE_READY`、`reasons=[]`、`frame_count=96`、
  `saved=96`、`engine_gone=true`、`ownership_verified=true`；
- 96/96 帧 `target_present=true`（声明值；来自已知 bbox，不是
  视觉检测）；TOD 读回 `12:00:00`；
- 采集前后均无 BeamNG 进程残留。

## 2. 目标门（失败）

预注册：`T16_CALIBRATION_STAGE3F_PREREG_20261113.md`。
观测：缩放后的立方体网格、逐像素深度遮挡、最大蓝色连通区；
门限仍为 IoU ≥0.55、2/3 帧、6/8 姿态、24 帧。

| 视角 | 姿态尝试 | 接受姿态 | 可用目标帧 | IoU 中位 |
| --- | ---: | ---: | ---: | ---: |
| front_main | 8 | 0 | 0 | — |
| front_narrow | 8 | 0 | 0 | — |
| cal_high | 8 | 0 | 0 | — |
| cal_low | 8 | 0 | 0 | — |

- 总可用目标帧 **0**（要求每站 ≥24）；
- 每视角接受姿态 **0/8**（要求每视角 ≥6/8）；
- 帧级拒绝：`no_target=96`；行级：`insufficient_target_frames=32`；
- 抽检 `frame_000_front_main_00`、`frame_003_front_main_00`、
  `frame_005_front_narrow_00`：蓝色像素均为 **0**；
- 判定：**`UNKNOWN/target_not_usable`**，不进入拟合。

## 3. 诊断：目标未渲染

- 采集帧画面只有道路、车道线和天空；在声明 bbox 对应位置
  （18 m 站点、距靶面约 17 m，预测约 59×48 px）**看不到立方体**，
  也没有白色/灰色方块；
- 蓝色像素为 0，说明不是“渲染成白色”导致颜色门失败，而是目标
  对象没有以可见方式出现（或材质完全不可见）；
- 网格侧证据正常：DAE SHA 校验通过、12 个三角面、缩放后 AABB
  `(-1.6,-0.2,0)…(1.6,0.2,2.6)` 与声明 bbox 一致；预测掩码本应是
  3.2 m × 2.6 m 的矩形；
- 因此失败点在**场景对象/资产渲染**，不是相机投影、网格解析或
  目标门实现。

可能的边界（不在本批事后调参）：

1. `art/shapes/material_preview/cube_1m.dae` 是材质编辑器预览
   资产，可能未被游戏场景资源系统作为可渲染 TSStatic 加载；
2. 其 `BlankWhite-material` / `instanceColor` /
   `useInstanceRenderData` 组合在该 TSStatic 上未生效；
3. 若对象实际加载，缩放原点/可见性也可能与声明 bbox 不符。

本批不能区分 1/2/3；需要下一批用**已知可加载的自带 cube**（例如
`art/shapes/common/s_BAT_test_cube.dae`）和显式资产可见性检查
来隔离。不得把“声明 bbox 存在”当成“目标已渲染”。

## 4. 影响与下一步

- Stage 3a `UNKNOWN/target_not_usable`、Stage 3b
  `NOT_IDENTIFIED/bound`、Stage 2c `NOT_IDENTIFIED/site_holdout`、
  Stage 3c/3d/3e `UNKNOWN/target_not_usable` 均保留；
- 本次不产生新的拟合结论；`full_fit.status=not_run_target_gate`、
  `target_fit=null`；
- 未扩四站、未产生 `CALIBRATED_STAGE3`；
- R-5 仍 `UNKNOWN`；`training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不挑帧，
  不用旧帧补判，不复用 `attempt__upryfe4` 调参；
- 若继续，下一份预注册应：
  - 换用 `art/shapes/common/s_BAT_test_cube.dae`（自带、可加载的
    测试立方体），保持 `scale=(1.6,0.2,1.3)` 得到同样的
    3.2×0.4×2.6 靶面；
  - 在场景中显式检查对象是否出现（至少 3/4 角色检出蓝色
    连通区 ≥300 px），未出现则判 `UNKNOWN/target_not_usable`，
    不跑满 96 帧；
  - 若该 cube 仍不可见/不可着色，则“自带 cube + 实例蓝色”路径
    不可行，需要重新决定是否新增本地 DAE/材质（当前未授权）。

## 5. 产物与代码

- 采集：`logs/m5_seg/calibration_live/attempt__upryfe4/`（保留）
- 目标门/拟合 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3f_s1_feasibility_20261113.json`
  （`target_fit=null`、`full_fit.status=not_run_target_gate`）
- 诊断帧：
  `logs/m5_seg/proving_diagnostics/stage3f_diag_frame_003_front_main_00.png`
- 代码：
  - `f203905`：均匀蓝色立方靶面资产与缩放网格
  - `11d7038`：靶面场景传递缩放与实例蓝色
  - `d623c2f`：目标门元数据跟随所加载靶面网格
- 预注册：`a7d8b6e`

> 证据边界：本结果证明“`cube_1m.dae` + 实例蓝色在该场景中
> 没有产生可见目标，目标门 0 帧通过”，不证明均匀蓝色靶面
> 不可行，也不证明相机不可标定。失败 attempt、帧清单和诊断帧
> 均保留，不删除、不覆盖。
