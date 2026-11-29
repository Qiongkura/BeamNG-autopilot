# T16 独立物理标定 Stage 3o 预注册：四站同协议复现（2026-11-14）

> 状态：**预注册，先于 Stage 3o live。** 本文写定时尚未执行
> Stage 3o 采集；不得用 Stage 3a–3n 的任何帧做本阶段判定、
> 调参或补判。Stage 3n 的 verdict 保持
> `NOT_IDENTIFIED/site_holdout` 不变。
>
> 依据：`T16_CALIBRATION_STAGE3N_DIAGNOSTIC_20261114.md` 的只读
> 诊断。Stage 3n 的唯一失败是 S3 留出折 `cal_low` p2（14 m）
> 目标宽度 0.1162 m > 0.10 m；诊断表明这是整数 bbox 跨站舍入
> （S3 与其他三站差 2 px）触发噪声底，几何/参数系统跨站一致
> （pose 5 残差四站一致到 1e-4 m）。本阶段回答：**该失败是
> 瞬态舍入，还是确定性的噪声底触发？**

## 1. 目标与边界

- 用四个**全新**站点 attempt（S1、S2、S3、P，各 96 帧）按与
  Stage 3n **完全相同**的协议、模型和判据做一次独立复现；
- 复现不是重跑：Stage 3n 的帧与本阶段的帧互不进入对方判定；
- 全部判据通过才记 `CALIBRATED_STAGE3`；该 verdict 只表示
  **相机几何标定四站确认**，不表示 R-5 右线偏移来源已解决；
- **不放宽、不收紧任何门**：0.55 目标门、2/3 帧、6/8 姿态、
  ≥24 目标帧、LOSO 0.05/0.10、±5% 剖面两侧 ≥2×、5% `fx`、
  2 px `cx`、0.05 m `gz`/`cam_dx`、判定因子无贴边，全部与
  Stage 3n 相同；
- 不新增人工标注、不消费池、不训练/评测/晋级模型、不触碰
  最终集；
- 失败 attempt、帧、日志全部保留，不删除、不覆盖、不重导出；
- 四站**串行**采集，单实例；站间不并发启动 BeamNG。

## 2. 数据

与 Stage 3n 完全相同：

- 站点：S1、S2、S3、P（`gridmap_v2` + `proving_lane`，
  平地 50 m 走廊），`noon_clear`，TOD `12:00`；
- 每站一个独立 attempt，四站串行；
- 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0；4 视角
  `front_main`、`front_narrow`、`cal_high`、`cal_low`；
  每姿态每视角 3 帧，落稳 0.6 s；
- 预算：4 站 × 96 帧 = **384 帧**；
- 目标：`local_blue_panel_v1`，station 35 m、lateral 0、yaw 0；
  mod SHA-256 `f957f1b7…d41ef5`、DAE SHA-256 `3079263b…b32b`；
- 采集门禁沿用：单实例、帧清单 SHA-256、`EVIDENCE_READY`、
  `engine_gone=true`、`ownership_verified=true`、
  `target_materials.response=ok`、TOD 匹配；
- 数据隔离与失败处理与 Stage 3n 预注册 §2.2 相同（操作性
  失败可重试一次；目标门失败不重试，整阶段 `UNKNOWN`）；
- 本阶段**不实现新观测/新模型代码**：判定路径完全复用
  `m5_calibration_multiview_fit.py --four-site`
  （提交 `ea2f3b3`、`13a7920`、`cfd6eeb`）。

## 3. 模型与判据（与 Stage 3n 逐字相同）

- 10 参数：每视角 `fx/cx`（8）+ 共享 `gz_off`（1）+
  共享 `cam_dx_off`（1）；四站共用，不引入每站自由度；
- 残差：目标宽/高/中心 u（权重 0.5，判定用未加权米制）+
  `front_main`、`front_narrow`、`cal_high` 中心线；
  `cal_low`/±2 m 只验证；
- 多起点：声明 `fx`、0.95×、1.05×，`cam_dx_off` 三次均从 0；
- 4 折留一站点（每折独立多起点，无 warm start 泄漏）；
- 每站独立 10 参数拟合 + 站间/折间参数极差；
- 联合 `fx` 剖面（判定因子 0.95/1.00/1.05 无贴边）；
- 判定顺序与 Stage 3n 预注册 §5 相同：数据/目标门失败 →
  `UNKNOWN`；贴边 → `NOT_IDENTIFIED/bound`；LOSO 目标失败 →
  `NOT_IDENTIFIED/site_holdout`；剖面 <2× →
  `NOT_IDENTIFIED/fx_ridge`；稳定性失败 →
  `NOT_IDENTIFIED/site_stability`；多起点失败 →
  `NOT_IDENTIFIED/multistart_unstable`；全部通过 →
  **`CALIBRATED_STAGE3`**。

## 4. 预注册的失败解释（先于 live 冻结）

- **复现通过**：Stage 3n 的 S3 p2 失败是瞬态整数舍入，
  四站确认成立；
- **复现失败于同类单格**（中位 ≤0.05 但最大 >0.10，且失败
  分量是 1–2 px 级的目标宽/高）：结论是**整数 bbox 跨站舍入
  噪声底绑定 0.10 m LOSO 最大门**，两次独立批次证据成立；
  下一阶段（Stage 3p）必须预注册观测重设计（连续边缘 + 显式
  处理掩膜边 vs 几何边的模糊相关偏差），不能删格、不能把
  0.10 改成 0.12、不能用本批帧补判；
- **复现失败于系统性模式**（如 pose 级、四站同向的大残差）：
  结论是模型/观测存在未建模系统偏差，按分量记录，不调参救；
- **目标门/数据门失败**：按 Stage 3n 规则记 `UNKNOWN`；
- 任何情况下不得把 Stage 3n 的 −0.3068 m 或本阶段结果用作
  运行时标定。

## 5. 诊断输出（只报，不进判据）

在全新 batch 上，用只读脚本额外计算并报告（只写
`proving_diagnostics/` 日志，不写池、不改判定路径）：

1. 每个（姿态，视角）格的**逐帧整数 bbox 宽/高**与跨站极差
   ——直接检验诊断 §2 的噪声底是否复现；
2. **50% 蓝色度连续边缘**的跨站极差（诊断 §3 的定义原样
   冻结：连通域内部带平均的 `(B − max(R,G))/255` 轮廓，
   背景窗 ±(4–8) px、对比度守卫 0.05、50% 线性插值穿越）；
3. 若 Stage 3o 判 `NOT_IDENTIFIED/site_holdout`，以上两项
   就是 Stage 3p 观测重设计的预注册设计证据；
4. 这些输出不进入任何判定，也不因它们的存在而改动 §3 的
   任何判据。

## 6. 采集命令（授权后执行）

每站一次，串行；示例 S1，S2/S3/P 只改 `--site`：

```
.venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
  --site S1 \
  --roles front_main front_narrow cal_high cal_low \
  --stations 8 10 14 18 22 26 --laterals 0 -2 2 --yaws 0 \
  --frames-per-pose 3 --settle-s 0.6 \
  --target --target-kind panel --target-asset local_blue_panel_v1 \
  --target-station 35 --target-lateral 0 --target-yaw 0
```

- 每站启动前确认无已有 BeamNG 进程；任一站未
  `EVIDENCE_READY` 就停止后续站点，不并发；
- 采集只写 `logs/m5_seg/calibration_live/`；
- 四站完成后运行：

```
.venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
  --attempts <S1> <S2> <S3> <P> \
  --target --target-measurement mesh_size --target-primary \
  --target-shared-dx --four-site \
  --out logs/m5_seg/proving_diagnostics/calibration_stage3o_fit_20261114.json
```

- 在用户明确授权 live 前，本文不启动任何 BeamNG。

## 7. 边界

- 本阶段是**复现**，不是模型/观测变更：判定路径代码为零改动，
  判据与 Stage 3n 逐字相同；
- 连续边缘诊断输出不改变任何判据，不产生任何 verdict 影响；
- Stage 3a–3n 的 verdict、帧和日志保留，不回写、不重导出；
- `CALIBRATED_STAGE3` 不等于 R-5 解决、`training_qualified=true`、
  P4 进入或运行时参数可用。
