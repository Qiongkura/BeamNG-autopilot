# T16 真值链复核 Stage 4a 预注册：标定相机下的线偏移/跨度/C 残差（2026-11-14）

> 状态：**预注册，先于 Stage 4a live。** 本文冻结复核的数据、
> 测量口径、判据与 R-5 分类规则；判据在看到任何 Stage 4a
> 结果之前冻结。Stage 3p 的 `CALIBRATED_STAGE3` 是本复核的
> 前提；本复核**不改标签、不改门、不选残差协议**（协议选择
> 是看到本复核证据后的另一个预注册）。

## 1. 目标与问题

P4 入口链第 2 步（`TRANSITION_20261107.md` 步骤 2）：**标定通过后
重测左/右线偏移、跨度和 C 残差；若仍有稳定偏移，再查 DecalRoad
材质/纹理/放置**。Stage 3p 首次提供了独立于车道线的四站相机
几何（`CALIBRATED_STAGE3/four_site_confirmation`），使反投影
偏移第一次可以归因：

- **R-5（右线偏移物理来源）**：A1 审计在相机未识别下拟合
  `rendered_lat = −0.349 + 1.211·node_lat`，把声明位置
  （左 +0.9、右 −2.7，左正）映到渲染 +0.74/−3.62，即右线
  反投影偏移 ~−0.92 m、左线 ~−0.16 m——当时无法区分相机
  误差与线放置误差；
- 本复核用**冻结的 Stage 3p 相机常数**（不重拟合）重测：
  右线偏移是否消失（相机误差已解释）、保持常数（放置偏移）、
  或随距离/横向变化（未解释）；同时量化左线偏移、跨度和
  C 残差。

## 2. 冻结的相机常数（Stage 3p，不重拟合）

来自 `logs/m5_seg/proving_diagnostics/calibration_stage3p_fit_20261114.json`
的 `full_fit.params`（判 `CALIBRATED_STAGE3/four_site_confirmation`）：

| 参数 | 值 |
| --- | ---: |
| `fx_front_main` / `cx_front_main` | 306.4100 / 267.4209 |
| `fx_front_narrow` / `cx_front_narrow` | 630.7328 / 266.5735 |
| `fx_cal_high` / `cx_cal_high` | 311.0699 / 267.5313 |
| `fx_cal_low` / `cx_cal_low` | 309.1277 / 267.0668 |
| `gz_off` | 0.340021 |
| `cam_dx_off` | −0.327857 |

复核全程使用这组常数；任何拟合/重估都使本复核无效。

## 3. 数据（全新，无靶板）

- 站点 S1、S2、S3、P 各一个**全新** attempt，`noon_clear`、
  TOD 12:00，`gridmap_v2` + `proving_lane`；
- **无目标面板**（车道线是唯一被测物，避免 35 m 处面板遮挡
  远段节点）；
- 姿态 = Stage 2 线位集（12 姿态）：站点 10/14/18/26 m ×
  横向 −2/0/+2 m × 偏航 −6/0/+6°（去重 12 个）；
- 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 每姿态每视角 2 帧，落稳 0.6 s → 96 帧/站，共 **384 帧**；
- 采集门禁沿用（单实例、帧清单 SHA-256、`EVIDENCE_READY`、
  `engine_gone`、`ownership_verified`、TOD 匹配）；串行；
- 不复用 Stage 3a–3p 帧（面板 batch 的线被拟合吸附且远段
  被遮）；操作性失败可重试一次，测量门失败按既有规则记录。

## 4. 测量口径（冻结）

全部线值从原始帧按**冻结相机**重算（`measure(sample, params)`
路径），不用采集时的声明相机值：

1. **线横向偏移**：对每条线（left=+0.9、right=−2.7 声明，
   左正）× 视角 × 站点 × 姿态：
   `offset = 线横向测量值(冻结相机) − 声明节点横向`，
   按节点距车辆的距离分带汇总（near ≤10 m、mid 10–20 m、
   far >20 m）；
2. **跨度**：同站位同帧内 `left_lat − right_lat`（测量）与
   声明跨度 3.6 m 之差；
3. **C 残差**：协议 C 的中心线距离（`d_center`，分割模型
   中心线 vs 漆像素），按既有残差协议机具适配到本 batch；
   **只记录不立门**（C 的中心线由同一批漆像素拟合，自证
   风险，P1 审计结论不变）；
4. **近场伪迹审计**：`|offset| > 0.5 m` 的样本逐条列出
   （姿态/视角/距离/符号）——即 Stage 2b/2c/3n/3o 记录的
   近场右线双峰；按下面 §5 的冻结规则排除出分类统计。

## 5. 判据（冻结）

### 5.1 R-5 分类（右线）

对每站计算**非伪迹样本**（`|offset| ≤ 0.5 m`）的中位与最大：
四站全部满足才归类：

- **`camera_explained`**：四站中位 ≤0.05 m 且四站最大 ≤0.15 m
  → 先前 ~−0.92 m 反投影偏移由相机模型误差解释，标定后消失；
- **`constant_placement_offset`**：四站中位 ∈ (0.05, 0.20]、
  符号一致、四站中位极差 ≤0.05 m、最大 ≤0.30 m → 渲染/放置
  的常数偏移，量级与符号如实记录；
- **`unexplained`**：其余任何情况 → 下一步审计 DecalRoad
  放置/材质，不得先假定"渲染 bug"。

左线用同一规则单独记录（R-5 只指右线）。

### 5.2 跨度

每站 `|span_measured − 3.6|` 中位 ≤0.05 m 且最大 ≤0.15 m →
跨度一致；否则如实记录差异并按深度分带定位。

### 5.3 C 残差与伪迹

- C 残差只记录（左/右、分带），不设门、不立协议；
- 伪迹审计只记录（数量、距离带、符号分布），不进分类。

### 5.4 本复核不决定的事

- 残差协议 A/B/C 的选择：看到本复核证据后**另立预注册**；
- 任何标签/门/池资格变更：仍按 P1 约束冻结；
- 标定参数：全程冻结，不因复核结果调整。

## 6. 实现边界（另提交，不与本文混提）

- `scripts/m5_truth_chain_review.py`（新，只读分析）：
  加载 Stage 4a 四站 attempt，按冻结相机重算线值
  （复用标定测量路径 `measure(sample, params)`）、声明节点
  来自 `probe.built.json`，输出 §4 全部口径与 §5 分类；
  C 残差复用残差协议机具的 C 测量（适配 calibration 型
  attempt）；
- 采集侧零改动（`m5_calibration_capture.py` 不带 `--target`
  即为无靶板线位采集）；
- 输出 JSON 只写 `proving_diagnostics/`。

## 7. 采集命令（授权后执行）

每站一次，串行；示例 S1（S2/S3/P 只改 `--site`）：

```
.venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
  --site S1 \
  --roles front_main front_narrow cal_high cal_low \
  --stations 10 14 18 26 --laterals -2 0 2 --yaws -6 0 6 \
  --frames-per-pose 2 --settle-s 0.6
```

（无 `--target`：车道线是唯一被测物。）

分析：

```
.venv/Scripts/python.exe scripts/m5_truth_chain_review.py \
  --attempts <S1> <S2> <S3> <P> \
  --params logs/m5_seg/proving_diagnostics/calibration_stage3p_fit_20261114.json \
  --out logs/m5_seg/proving_diagnostics/truth_chain_review_20261114.json
```

## 8. 边界

- 本复核不产生任何训练/评测/晋级动作；P4 入口链第 3 步
  （数据资格化）必须等本复核 + 残差协议预注册完成；
- Stage 3a–3p 的 verdict、帧和日志保留，不回写、不重导出；
- **live 授权待申请**：本文冻结后向用户申请 §7 的四站采集与
  分析；未获明确授权前不启动 BeamNG。
