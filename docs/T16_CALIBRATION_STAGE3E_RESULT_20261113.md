# T16 独立物理标定 Stage 3e S1 可行性结果（2026-11-13）

> 状态：**采集 `EVIDENCE_READY`；目标门 `UNKNOWN/target_not_usable`。**
> 96 帧全部有蓝色连通区（无 `no_target`），**87 帧低于 0.55、
> 9 帧达到 0.55**；9 帧分属 4 个姿态，每视角最多 `front_main`
> 3/8，`cal_low` 1/8，`front_narrow`/`cal_high` 0/8；总可用目标帧
> 9/24。**未进入拟合、未扩四站、未产生 `CALIBRATED_STAGE3`；
> 0.55 未放宽。**
>
> 数据边界：本结果使用**全新 attempt** `attempt_2vl46zu7`；
> Stage 3a/3b/3c/3d 的帧均未进入本次目标门、拟合、profile 或
> 留出判定。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_2vl46zu7`
- 站点 S1；8 姿态 × 4 视角 × 3 帧 = **96 帧**；全新 attempt；
- 目标：`modular_01_blue`，`station_m=35`、`lateral_m=0`、
  `kind=panel`、**`yaw_deg=0`**（受光侧面朝向，与 Stage 3c 相同）；
- 采集结果：`status=EVIDENCE_READY`、`reasons=[]`、`frame_count=96`、
  `saved=96`、`engine_gone=true`、`ownership_verified=true`；
- 96/96 帧 `target_present=true`；TOD 读回 `12:00:00`、
  `tod_matches=true`；`weather_after=null`（沿用既有边界）；
- 采集前后均无 BeamNG 进程残留。

## 2. 网格与目标门（失败）

预注册：`T16_CALIBRATION_STAGE3E_PREREG_20261113.md`。
观测与 Stage 3d 相同：`si_metal_roof-material` 且
`abs(world_normal_z) <= 0.5` 的网格片元，逐帧深度遮挡后取
最大蓝色连通区；门限仍为 IoU ≥0.55、2/3 帧、6/8 姿态、
24 帧。

| 视角 | 姿态尝试 | 接受姿态 | 可用目标帧 | IoU 中位（全部尝试） |
| --- | ---: | ---: | ---: | ---: |
| front_main | 8 | 3 | 7 | 0.5268 |
| front_narrow | 8 | 0 | 0 | 0.5210 |
| cal_high | 8 | 0 | 0 | 0.5169 |
| cal_low | 8 | 1 | 2 | 0.5379 |

- 总可用目标帧 **9**（要求每站 ≥24）；
- 每视角接受姿态：`front_main` 3/8、`cal_low` 1/8、
  `front_narrow` 0/8、`cal_high` 0/8（要求每视角 ≥6/8）；
- 拒绝计数（JSON 行级聚合）：`target_iou=84`、
  `insufficient_target_frames=28`；按帧级统计 **87 帧低于
  0.55、9 帧通过**（通过行内另有 3 帧未过 0.55，未计入行级
  `target_iou` 计数）；
- **没有 `no_target`**——所有帧的蓝色连通区均 ≥300 px；
- 87 帧 IoU 分布（按姿态/视角尝试）：
  - `front_main` 17 帧：0.5148–0.5467，中位 0.5268；
  - `front_narrow` 24 帧：0.5031–0.5464，中位 0.5210；
  - `cal_high` 24 帧：0.4857–0.5490，中位 0.5169；
  - `cal_low` 22 帧：0.5190–0.5487，中位 0.5379；
- 通过的 9 帧：
  - `front_main` pose 1：0.5624/0.5629；
  - `front_main` pose 3：0.5660/0.5599/0.5598；
  - `front_main` pose 7：0.5568/0.5595；
  - `cal_low` pose 7：0.5506/0.5564；
- 预测蓝色面积 **1312–76557 px**，观测 **991–53743 px**；
  预测通常是观测的 **1.25–1.42 倍**；
- 判定：**`UNKNOWN/target_not_usable`**，不进入拟合。

## 3. 诊断：颜色检测已恢复，面积仍系统性偏大

- `yaw=0` 使朝向受光侧面后，96/96 帧都能检出 ≥300 px 的蓝色
  连通区；Stage 3d 的 47 帧 `no_target` 消失。说明朝向修正有效，
  颜色观测不再退化；
- 但 IoU 仍集中在 0.50–0.55，预测面积系统性大于观测
  **25%–42%**。代表帧 `frame_005_front_narrow_00`（26 m 站点，
  距靶面约 9 m）预测 76557 px、观测 53743 px，IoU 0.513；
  观测蓝区大部分落在预测内，但预测多出约 1.4 倍面积；
- 这与 Stage 3c 的结论同源：网格蓝色材质面包含波纹钢板的暗部/
  被框架遮挡的边缘，渲染后并不都呈现为可检出的蓝色；观测只
  覆盖其中较亮、较纯的部分。网格轮廓本身与目标位置一致，
  不是投影反向或定位错误；
- Stage 3c（同一朝向、AABB 可见面）只有 3 帧通过（0.5537–
  0.5543）；Stage 3e 把观测换成网格材质后提高到 9 帧、最高
  0.566，但仍是同一量级的“面积比”缺口，没有跨过 6/8 与 24 帧。

诊断图（只读，不进池）：
`logs/m5_seg/proving_diagnostics/stage3e_diag_frame_005_front_narrow_00.png`、
`.../stage3e_diag_frame_003_front_main_00.png`。

## 4. 影响与下一步

- Stage 3a `UNKNOWN/target_not_usable`、Stage 3b
  `NOT_IDENTIFIED/bound`、Stage 2c `NOT_IDENTIFIED/site_holdout`、
  Stage 3c `UNKNOWN/target_not_usable`、Stage 3d
  `UNKNOWN/target_not_usable` 均保留；
- 本次不产生新的拟合结论；`full_fit.status=not_run_target_gate`、
  `target_fit=null`；
- 未扩四站、未产生 `CALIBRATED_STAGE3`；
- R-5 仍 `UNKNOWN`；`training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不挑帧，
  不用 Stage 3a/3b/3c/3d 帧补判，不复用 `attempt_2vl46zu7`
  调参；
- **不再做同靶面的朝向/阈值微调**：Stage 3c/3d/3e 已覆盖
  AABB 面、背光端面、受光侧面与网格材质观测，缺口稳定在
  面积比 0.50–0.57。继续换朝向或放宽颜色阈值只会变成对旧帧
  调参；
- 若继续，下一份预注册应换一个**蓝色覆盖完整、表面均匀**的
  靶面（或独立的已知高度几何激励），仍保持 0.55 与
  0.05/0.10/2×/5%/2 px/0.05 m；需要新资产/新场景与新 attempt，
  不能复用本批帧。

## 5. 产物与代码

- 采集：`logs/m5_seg/calibration_live/attempt_2vl46zu7/`（保留）
- 目标门/拟合 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3e_s1_feasibility_20261113.json`
  （`target_fit=null`、`full_fit.status=not_run_target_gate`）
- 诊断图：
  `logs/m5_seg/proving_diagnostics/stage3e_diag_frame_005_front_narrow_00.png`、
  `stage3e_diag_frame_003_front_main_00.png`
- 预注册：`6d09a73`（`T16_CALIBRATION_STAGE3E_PREREG_20261113.md`）
- 复用 Stage 3d 已提交的网格/材质目标门与拟合接线
  （`83b551d`/`4db0edb`/`6b59eb7`），本阶段无新增代码。

> 证据边界：本结果证明“在受光朝向下，网格蓝色材质掩码与颜色
> 观测的 IoU 中位约 0.52、最高 0.566，仍达不到 6/8 与 24 帧的
> 0.55 门”，不证明相机不可标定，也不证明其他均匀蓝色靶面不可
> 用。失败 attempt、帧清单和诊断图均保留，不删除、不覆盖。
