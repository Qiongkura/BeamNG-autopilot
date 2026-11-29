# T16 残差协议 C 测量预注册（2026-11-12）

> 状态：**预注册，先于实现与运行**。本文件只定义“到线中心线/按线宽
> 归一化”的离线测量，不定义新的通过门，不重导出、不改池状态、
> 不训练/评测/晋级、不改默认门禁。C 是否成为正式协议，需看到本测量
> 分布后另行预注册阈值并取得确认。

## 1. 背景与问题

P1 已证明当前 272 帧池是米制门池：像素门只保留 102/272 帧，
170/272 不满足原像素门；两种门测的都是真值点到**最近漆像素边缘**
的距离，受线宽、双线、掩码边缘影响，不能直接回答“几何是否真的错”。
P2 已证明相机与右线真值定义在离线数据内自洽；P3 显示 808 个拒帧中
714 个主因是组件不可用。

C 的目标：把残差从“到最近漆像素边缘”改为“到局部漆带中心线”，
并用线宽归一化，量化当前池的几何误差中还有多少不是线宽/边缘造成。
本预注册只做测量，不把 C 直接套成门。

## 2. 数据（冻结）

- 40 格矩阵（S1/S2/S3 各 12 + P 4），当前 `capture.json.attempt`
  指向的 `EVIDENCE_READY` attempt，27 帧/格，共 1080 帧。
- 每帧使用 `probe.built.json` 的左右线 `truth_points`；只取
  `5 m ≤ depth ≤ 25 m`、可投影且落在图像内的点。
- 相机与来源绑定复用 `scripts/m5_residual_protocol_compare.py` 的
  `_load_cell`（含 `validate_attempt_binding`、`verify_attempt_frames`）。
- 不读取池 manifest 作为测量输入；不重导出。

## 3. 中心线估计（冻结）

对每个真值点投影 `q=(u,v)`：

1. 用导出器同一 `paint_mask(rgb)` 得到漆像素；取距 `q` 最近的漆像素
   `p0`。若 40 px 内没有漆像素 → `unknown`。
2. 取距 `p0` 欧氏距离 `≤40 px` 的漆像素集合 `S`；若 `|S|<20`，
   扩到 `≤80 px`；仍 `<20` → `unknown`。
3. 对 `S` 的像素坐标做 PCA，取主方向 `t`（单位向量）与法向 `n`；
   中心线 = 过 `S` 质心、方向 `t` 的直线。
4. `d_center_px = |(q - centroid) · n|`。
5. 线宽：把 `S` 投影到 `n`，`width_px = p95 - p5`；
   `half_width_px = max(width_px/2, 0.5)`。
6. `d_center_m = d_center_px * depth / fx`。
7. `norm = d_center_px / half_width_px`。
8. `inside_paint = d_center_px <= half_width_px`（仅报告，不判门）。

同时保留原口径：
- `dmin_px` = 到最近漆像素距离；
- `dmin_m = dmin_px * depth / fx`。

`dmin` 与 `d_center` 的差近似为线宽/边缘效应；两者都记录，便于审计。

## 4. 判据

**C 本轮没有通过/失败门**。每帧每 role 输出：

- `status = measured | unknown`；
- `n_points`、`n_measured`、`n_unknown`；
- `d_center_px/ m/ norm` 的 median、max、p90；
- `dmin_px/ m` 的 median、max；
- `width_px` 的 median；
- `inside_paint_ratio`。

不把 `inside_paint` 或 `norm` 与任何阈值比较；不产生“合格帧数”。
若未来要立 C 门，必须在新预注册中冻结阈值，不能沿用本轮结果反推。

## 5. 聚合

- 总体、按 role（left/right）、weather（clear/rain/fog）、TOD、站点、格。
- 每格 27 帧，输出 measured/unknown 帧数与上述分位数。
- 与 P1 的 `dmin` 对照：同一帧的 `d_center - dmin` 中位数/最大值，
  仅用于说明线宽/边缘效应，不改变 P1 结论。

## 6. 运行与产物

- 实现：`scripts/m5_residual_c_centerline.py`（只读）。
- 命令：

  ```
  .venv/Scripts/python.exe scripts/m5_residual_c_centerline.py --all
  ```

- 产物：`logs/m5_seg/proving_diagnostics/c_centerline_residual_<timestamp>.json`
  （gitignored），含 schema、脚本 SHA-256、git HEAD、逐帧测量、聚合。
- 工具拒绝把 `--out` 写进 `proving_pool` / `proving_capture`。
- 不写池、不重导出、不改 manifest。

## 7. 边界

- 中心线是**图像局部 PCA 估计**，不是人工标注或引擎真值；双线/弯道/
  遮挡/近邻其他漆可能使估计偏移，`unknown` 不记通过。
- 不证明引擎实际渲染对象；不重新裁决右线偏移（P2 R-5 仍
  `not_adjudicated_offline`）。
- 不定义 C 门、不改变当前 A/B 待决状态、不改变池状态。
- 不训练、不评测、不消费最终集、不晋级模型。
