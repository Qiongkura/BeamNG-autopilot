# T16 独立物理标定 Stage 3c S1 可行性结果（2026-11-13）

> 状态：**采集 `EVIDENCE_READY`；目标门 `UNKNOWN/target_not_usable`。**
> 96 帧全部 `target_present`，但可见面掩码与最大蓝色连通区的 IoU
> 只有约 0.51–0.554；仅 `cal_low` 的 1/8 姿态、3 帧通过 0.55，
> 每视角 6/8 与每站 24 帧均未达到。**未进入拟合、未扩四站、
> 未产生 `CALIBRATED_STAGE3`；0.55 未放宽。**
>
> 数据边界：本结果使用**全新 attempt** `attempt_54jon60x`；Stage 3a
> （`attempt_0ttarst8`）与 Stage 3b（`attempt_72m_i6m1` 等）的帧
> 未进入本次目标门、拟合或判定。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_54jon60x`
- 站点 S1；8 姿态 × 4 视角 × 3 帧 = **96 帧**；全新 attempt；
- 目标：`modular_01_blue` 静态容器，
  `station_m=35`、`lateral_m=0`、`kind=panel`；
- 采集结果：`status=EVIDENCE_READY`、`reasons=[]`、`frame_count=96`、
  `saved=96`、`engine_gone=true`、`ownership_verified=true`；
- 96/96 帧 `target_present=true`；角色为 `front_main`、
  `front_narrow`、`cal_high`、`cal_low`；
- 环境：TOD 读回 `12:00:00`、`tod_matches=true`；
  `weather_after=None`（只读回 TOD，天气未独立读回，沿用既有边界）；
- 采集结束后无 BeamNG 进程残留（`engine_gone=true`，进程检查为空）。

## 2. 预注册目标门（失败）

预注册：`T16_CALIBRATION_STAGE3C_PREREG_20261113.md`。
观测为最大蓝色连通区掩码，预测为**只投影朝向相机的 AABB 可见面**
并光栅化的掩码；门限仍为 IoU ≥0.55。

| 视角 | 姿态尝试 | 接受姿态 | 可用目标帧 | IoU 中位 |
| --- | ---: | ---: | ---: | ---: |
| front_main | 8 | 0 | 0 | — |
| front_narrow | 8 | 0 | 0 | — |
| cal_high | 8 | 0 | 0 | — |
| cal_low | 8 | 1 | 3 | 0.5541 |

- 总可用目标帧 **3**（要求每站 ≥24）；
- 每视角接受姿态：`front_main` 0/8、`front_narrow` 0/8、
  `cal_high` 0/8、`cal_low` 1/8（要求每视角 ≥6/8）；
- 拒绝计数：`target_iou=93`、`insufficient_target_frames=31`；
- 唯一接受行是 `cal_low` 的 pose 7（18 m × 横向 +2 m），
  3 帧 IoU 为 0.5537–0.5543，刚好越过 0.55；该行只有 3 帧，
  不能补足 24 帧或 6/8 姿态；
- 判定：**`UNKNOWN/target_not_usable`**，不进入拟合。

> `cal_low` 的 3 帧是预注册门内的通过帧，不是事后挑帧；但单行
> 通过不改变整站/整视角门失败的事实，也不用于拟合。

## 3. 诊断：为什么 0.55 没过

对代表帧直接比较预测掩码与观测掩码（不改变门限，不作补判）：

| 帧 | 可见面 | 预测面积 | 观测面积 | 交集 | IoU | 交集/观测 | 交集/预测 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `frame_000_front_main_00` | left | 1584 | 992 | 881 | 0.5198 | 0.8881 | 0.5562 |
| `frame_003_front_main_00` | left | 4681 | 2895 | 2687 | 0.5496 | 0.9282 | 0.5740 |
| `frame_006_front_main_00` | rear+left | 4705 | 2807 | 2575 | 0.5216 | 0.9173 | 0.5473 |
| `frame_007_cal_low_00` | front+left | 5618 | 3486 | 3246 | 0.5541 | 0.9312 | 0.5778 |

- 观测蓝区 **89%–93%** 落在预测可见面内，说明可见面选择/投影方向
  没有反过来或整体错位；失败不是“看不到靶面”。
- 预测面积是观测面积的 **1.6–1.7 倍**；观测蓝区只覆盖 AABB 可见面
  的约 60%。这与 Stage 3b 包围框 IoU 0.63 的量级一致：AABB 面包含
  深色框架/边缘/非蓝色部分，蓝色涂装只占其中一部分。
- 代表帧的观测蓝区相对预测框还有约 5–9 px 的中心偏移，但
  `inter/obs` 仍高；主因是“蓝面小于 AABB 面”，不是相机投影
  整体反向或目标不可见。
- 因此 Stage 3b 的 0.632–0.638 不能当作“蓝面与 AABB 面毫米级
  一致”；它主要反映矩形面积比。Stage 3c 的掩码 IoU 把这个
  差异暴露出来，按预注册判 `target_not_usable`，不降门。

诊断图（只读，不进池）：
`logs/m5_seg/proving_diagnostics/stage3c_visible_face_overlay_20261113.png`
（红=预测可见面轮廓，绿=观测蓝色轮廓；两帧分别为 18 m 正面与
18 m +2 m `cal_low`）。

## 4. 影响与下一步

- Stage 3a `UNKNOWN/target_not_usable`、Stage 3b
  `NOT_IDENTIFIED/bound`、Stage 2c `NOT_IDENTIFIED/site_holdout`
  均保留；Stage 3c 本次不产生新的拟合结论；
- 未扩四站、未产生 `CALIBRATED_STAGE3`；
- R-5 仍 `UNKNOWN`；`training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不拿本批
  `cal_low` 的 3 帧去凑门，不用 Stage 3a/3b 帧补判；
- 若继续，下一份预注册应把可见面定义从**AABB 面**改为
  **网格/材质上的蓝色可见面**（只投影蓝色材质三角形/面片），
  或换一个蓝色表面覆盖完整 AABB 面的靶面；并重新采集 S1。
  这需要新的预注册和新数据，不能复用 `attempt_54jon60x`；
- 本失败只说明“AABB 可见面不是蓝色涂装面的可用代理”，不说明
  相机不可标定，也不说明 Stage 3 路线整体不可行。

## 5. 产物与代码

- 采集：`logs/m5_seg/calibration_live/attempt_54jon60x/`（保留）
- 目标门/拟合 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3c_s1_feasibility_20261113.json`
  （`target_fit=null`、`full_fit.status=not_run_target_gate`）
- 诊断图：
  `logs/m5_seg/proving_diagnostics/stage3c_visible_face_overlay_20261113.png`
- 代码：
  - `2710086`：可见面投影、掩码 IoU、轮廓弧残差
  - `427dd3d`：Stage 3c 目标门与拟合接线
- 合成测试：靶面六面可见性、掩码光栅化/IoU、轮廓弧零残差与
  平移响应、退化输入、目标门 2/3/6/8/24 路径、`load_attempt`
  可见面 schema；T16 regression PASS。

> 证据边界：本结果证明“AABB 可见面掩码与蓝色连通区的 IoU 在
> S1 达不到 0.55”，不证明相机不可标定，也不证明蓝色靶面在其他
> 定义下不可用。失败 attempt、帧清单和诊断图均保留，不删除、
> 不覆盖。
