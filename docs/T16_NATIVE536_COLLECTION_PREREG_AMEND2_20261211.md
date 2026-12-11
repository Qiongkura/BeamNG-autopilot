# 原生 536×403 训练集采集预注册 · 修订 2（2026-12-11）

> 状态：**已预注册，未执行**。本修订承接修订 1
> （`docs/T16_NATIVE536_COLLECTION_PREREG_AMEND1_20261211.md`），只解决
> 修订 1 执行后暴露的四个问题；冲突处以本文件为准，未提及处修订 1 与
> 原预注册继续有效。
> 触发（证据见修订 1 A6）：训练 5 趟位姿去重后 1909 帧，sunny 1025 /
> shadow 286 / 144 条道路，但段级 shadow 只有 1/4；验证 4 趟 228 保留中
> 182 帧无标线、shadow 0；A4.2 `m5_seg_dataset_audit.py` 对原始采集目录
> 返回 `REFUSED`（`credential ROAD=unknown`），且原始目录直接签发凭证会把
> 未过滤帧与 `LINE` 通道风险带进训练。
> 审阅：Antigravity 对话 `ddd8ac15-0841-4618-add2-c2eca298677f`；审阅批准
> 冻结当前 5 趟基础池，并授权按本修订执行定向补采、验证折修订、清洗导出
> 与凭证签发。**仍不授权训练、3 seed 或替换部署权重。**

## B1. 冻结训练基础池（不再重审、不改旧帧）

- 冻结 5 趟原始目录：`run_native536_pool_west_a`、`west_b`、`east_a`、
  `east_b`、`east_c`；原始 3324 帧，池审计保留 1932，0.5 m/2° 位姿去重
  后 **1909** 帧（sunny 1025 / shadow 286 / mixed 598，144 条道路）。
  该集合与 1932 帧的逐帧清单以 `logs/experiments/shadow_fix/
  native536_pool_audit_train5.json` 为准。
- `west_a` 保留 115 帧 < AMEND1 A3 的“单次运行 ≥150”，属 `stall-attempts`
  修复前的历史卡死段（段 2 的 720 次尝试 0 落盘）；**正式登记豁免**，
  以 `west` 合计 507 帧与总池 ≥1000 为准。不重采、不拆分、不补帧。
- 基础池冻结后不因后续补采重跑审计而改判；补采只追加，不替换、不删除
  任何已冻结帧。
- 原始采集目录**只读**：后续任何清洗、凭证签发、导出都在新目录树进行。

## B2. 训练侧定向树荫补采（east_coast_usa）

- 目的：在不移动 40% 段阈值的前提下，补足 ≥4 个真 shadow 段。
- 区域限定：为 `scripts/m5_collect_seg.py` 增加
  `--area-center X,Y --area-radius R`（只改变随机节点采样范围，不改探针、
  落盘、位姿或分类判据）。`--segments 6 --frames-per-seg 60`（落盘上限；
  其余参数沿用 A2：`--probe-tries 10`、`--stall-attempts 90`、
  `--warmup-s 4.0`、`--min-dist-m 8.0`、`--rate 4.0 --speed 8.0`；
  **不开** `--probe-allow-no-line`）。
- 区域选择：用基础池 shadow 帧的 `pos` 找高密度簇，区域中心落在
  `east_coast_usa` 树荫密集路段；选点必须同时满足既有审计远离规则：
  距冻结 holdout ≥80 m、距记录趟 `s51_x236_frames` ≥100 m、距 east 测试框
  ≥150 m；且不包含任何已冻结训练帧的 `road_id` 采样起点冲突区域。
  区域中心/半径/排除检查写入运行 meta 与本修订的 provenance。
- 补采 1–2 趟（预计 `native536_pool_east_shadow_a/b`，seed 20261223/
  20261224）。段级分类只用池审计保留帧，按冻结的 40% 规则判定；不把
  mixed 段改判 shadow、不挑段、不挑帧、不移动阈值。
- 若 2 趟后 shadow 段仍 <4，**停止并报告**；继续补采需另一次审阅批准。

## B3. 验证采集协议修订（两折）

验证总量仍为 150–200 帧，`sunny ≥60`、`shadow ≥60`、`no_line ≤20%`，
按段分层抽，不按帧随机抽。两折合并计数：

1. **跨图有线晴天折（italy + utah）**：关闭 `--probe-allow-no-line`，
   只采有标线公路（左半幅探针不变）。italy/utah 各 2 段×80 落盘上限；
   现有 italy_a/b、utah_a/b 目录中只保留通过池审计的**有线**帧进入
   该折；无标线帧不进入验证（不是删除原始目录，而是在导出清单中排除）。
   若某图有线帧不足，按 A2 参数重采一次，仍不足则停止报告。
2. **同图隔离树影折（east_coast_usa，必要时 west_coast_usa）**：
   - 在 `east`（或 `west`）选一块与**全部训练帧**（基础池 + B2 补采）
     空间距离 ≥500 m、且 `road_id` 与训练池交集为空的独立区域；
   - 用同一 `--area-center/--area-radius` 限定采样，2 段×80 落盘上限，
     探针要求有标线（不开 `--probe-allow-no-line`），优先树荫密集路段；
   - 该折只用于验证，不参与训练、不参与阈值标定。
- **跨 split 硬检**：`audit_native536_pool.py` 增加训练↔验证检查并输出：
  每验证帧到全部训练帧的最小距离、训练/验证 `road_id` 交集大小；
  要求最小距离 ≥500 m 且交集为空，否则该验证帧剔除并在审计 JSON 记录。
- 若两折合计仍凑不满配额，停止并报告；不移动 40%/20%/≥60 判据、不把
  训练图帧混入验证。

## B4. 清洗导出与 `annotation.json` 凭证签发

- 原始目录只读；导出脚本把**通过池审计的保留帧**复制/硬链接到新目录树
  `logs/m5_seg/curated_native536_20261211/{train,val}/<run>/`，逐帧保留
  原 `colour/label/annotation/annotation_raw`、`palette_version`、
  `label_source`、原始 run 名与帧号 provenance。
- 形状断言：导出逐帧 `colour (403,536,3)`、`label (403,536)`、
  `annotation_raw (806,1076,3)`，`bad=0` 才继续。
- **ROAD 凭证**：对导出帧用运行 `meta.json` 的实时 palette 调
  `road_truth_quality(label, annotation_raw, palette)`；要求每帧
  `bad == []` 且 `sky_checked is True`，否则该帧不导出。全目录通过后签发
  `annotation.json` 的 `channels.ROAD.status="measured"`
  （`truth_contract="v1"`，含 generator/asset/run/camera/labels/report
  六块 provenance）。**不得**在原始采集目录自签 `ROAD=measured`，
  **不得**修改 `credentials.py` 或让读取器跳过 `meta.json`。
- **LINE 凭证**：只有同时通过以下两项核验的目录才可签
  `channels.LINE.status="measured"`：
  1. 自动外观一致性（逐帧，先于人工）：令 `luma = 0.299R+0.587G+0.114B`，
     `sat = (max-min)/max`（max>0）。对 label 中 LINE 类像素与 ROAD 类像素：
     `paint_like = fraction(luma >= 90 或 sat >= 0.35)`（LINE 像素内）；
     要求 `paint_like >= 0.60` **且**（`median(luma_line) >=
     median(luma_road) + 10` 或 `median(sat_line) >=
     median(sat_road) + 0.10`）。`LINE` 像素为 0 的帧不适用本项，
     记为无标线帧；不适用帧不参与分母。不通过的帧剔除出导出并记录
     文件名与数值。目录级要求：所有导出帧中满足本项的 LINE 帧比例
     `>= 0.95`。
  2. 分层人工抽检：按地图×光照（sunny/shadow/mixed）分层抽 ≥12 帧/层，
     拼图目检 LINE 标注与真实漆线一致；在 `annotation.json` 记录
     `reviewer`、`reviewed_at`、抽检帧清单与覆盖率（抽检帧/该层导出帧）。
     任一层目检不通过则 `LINE.status="unknown"`，目录不得进入训练。
  任一不满足则 `LINE.status="unknown"`，该目录不得进入训练（全量纯
  536 训练会把 class 2 置 255，等于零标线监督）。
- `annotation.json` 的 schema 参照既有 `clean_retrain_runs_B.json` 的
  `truth_contract="v1"` / `channels` 规范，不新造字段口径。

## B5. 最终准入审计（收手点）

对**导出并签发凭证后的清洗目录**运行：

```
.venv\Scripts\python.exe scripts\m5_seg_dataset_audit.py \
  --runs <curated_train_dirs> <curated_val_dirs> \
  --dev-group <val_group> --digest-scan
```

收手条件（全部满足才回传审阅）：

- `verdict: PASS`：`bad_road_frames=0`、`paint_valid_frames > 0` 且通道
  覆盖达标、`group_overlap=0`、`content_overlap=0`；
- 训练：位姿去重 ≥1000、sunny/shadow 帧各 ≥250、段级 ≥4 sunny 且
  ≥4 shadow、0 泄漏、拼图无骑线；
- 验证：150–200 帧、sunny ≥60、shadow ≥60、no_line ≤20%、
  训练↔验证 ≥500 m 且 `road_id` 交集为空、0 泄漏、拼图无骑线；
- 形状断言 `bad=0`；`git rev-parse HEAD`、审计 JSON、拼图路径一并留档。

完成以上后停止，等待批准再修 `scripts/m5_train_seg.py` 边角并启动
3 seed。**不训练、不替换部署权重**（部署哈希保持
`fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`）。

## B6. 本修订仍不授权

- 不改 `s57_async2v2_prereg.json`、s57 三条判据、趟次/顺序/2.0 Hz/
  阈值/模型。
- 不修改 `beamng_autopilot/`、`scripts/m5_train_seg.py`（训练器边角修复
  另获批准后再做）。
- 不移动 `40%` 段阈值、`20%` 无标线上限、`≥60` 验证配额、`≥1000`
  训练下限；不挑段/挑帧；不把隔离批次或旧 270 帧混入。
- 不碰 `tech.key`、不回拨时钟、不绕许可。

## B7. provenance

- 审阅：Antigravity `ddd8ac15-0841-4618-add2-c2eca298677f`
  （2026-12-11，批准冻结基础池并按本修订推进）。
- 基础池审计：`logs/experiments/shadow_fix/native536_pool_audit_train5.json`；
  验证审计：`native536_pool_audit_val4.json`；数据集审计阻断：
  `native536_dataset_audit_train5.json`。
- 起始 HEAD：`65f64e2`（AMEND1 结果提交；代码门禁仍为 `acafac1` 的
  pytest 5144 passed / offline / debt / docs PASS）。
- 新增代码：`m5_collect_seg.py --area-center/--area-radius`（仅采样范围，
  不改探针/落盘判据）与 `audit_native536_pool.py` 跨 split ≥500 m /
  `road_id` 交集硬检；两者完成时各带单测与全门禁。
