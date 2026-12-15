# 原生 536×403 C2 独立真值审计结果（2026-12-15）

> 状态：**只读诊断基线结果，永久不构成晋级/部署依据**。按冻结预注册
> `docs/T16_NATIVE536_C2_TRUTH_AUDIT_PREREG_20261215.md`（SHA256
> `903fecf4e8c4026cefa89918d99208e2b7c978204c186edf83f1734c59656f0c`）
> 在隔离目录 `logs/experiments/native536_c2_truth_audit/audit_20261215_193254/`
> 生成 43 帧确定性引擎真值 `T_i`、overlay 与四份历史模型只读基线。
> 未修改任何判据/阈值/评估器/部署权重/Round-1/Round-2 产物；旧冻结评估器
> `scripts/m5_native536_3seed_eval.py` SHA256 `da526668…168f09` 未变，
> deployed 权重 `fb643d5a…d47e22` 运行前后校验未变。本文只报告事实，
> 不定义新 C2 通过/失败阈值。

## 1. 结论摘要

- 43 帧真值 `T_i` 全部有效，无 UNKNOWN：固定 60 格带内真值格数
  **min 27、median 60、max 60、mean 50.163**；43 帧每帧仅由 1 条
  `DecalRoad` 贡献。
- 旧 C2 复现与冻结 Round-2 逐帧完全一致：deployed 0、s42_last 4、
  s1337_last 7、s2026_last 6，共 **17 份**失败记录，cells 与缺失格
  坐标均与冻结 `summary.json` 一致。
- **17 份旧 C2 失败记录共 57 个“候选相对 deployed 缺失格”，全部位于引擎
  真值铺装之外（`missing_in_truth=0`、`missing_outside_truth=57`）**。
  即旧 C2 失败的是“候选没有复现 deployed 在铺装外的预测格”，并非漏掉
  真值路面；旧 C2 相对 deployed 的口径会把 deployed 的铺装外扩张当作
  参考。
- 带内真值覆盖（主指标 `paved_coverage`）四模型均较高但并非满分：
  deployed mean 0.9748 / min 0.6216；三个 Round-2 `last` mean 0.9957 /
  min 0.9333。`truth_missing` 总数 deployed 53、三个 Round-2 `last`
  各 11（集中在帧 0/1/30/34）。
- 带内铺装外扩张 `paved_outside` 四模型均存在：deployed 总 370（max 30
  格/帧），Round-2 三个 `last` 344–349（max 28 格/帧）；`road_outside`
  与 `paved_outside` 数值相同。与 f56/grass 联报见 §5，不设新阈值。

## 2. 输入与 provenance

- 预注册：`docs/T16_NATIVE536_C2_TRUTH_AUDIT_PREREG_20261215.md`
  SHA256 `903fecf4e8c4026cefa89918d99208e2b7c978204c186edf83f1734c59656f0c`。
- 提取脚本：`scripts/m5_extract_road_geometry.py`（commit `7155a7d`）
  SHA256 `d7b431462bd01f8aed352c486051b058fd19ea79abd47bfc38e3c4ac8cbd978b`。
- 审计脚本：`scripts/m5_native536_c2_truth_audit.py`（commit `7155a7d`）
  SHA256 `9009317044363ae081a47781bdcafc63968ea0d3f17985ac0b1d49d6c989861e`。
- 几何快照：`logs/experiments/native536_c2_truth/road_geometry_east_coast_usa.json`
  - 文件 SHA256 `8b2941523128c32858f58258d771df71aee0d22a0e68569b39e4a42ad3c0f003`；
  - `schema=native536-road-geometry-v1`、`map=east_coast_usa`、
    `map_source=session.get_current().level`；
  - 来源 `scenario.get_road_network(include_edges=True, drivable_only=True)`；
  - 提取时间 `2026-12-15T11:30:40.620015+00:00`，`BeamNG.tech.v0.38.5.0`，
    `beamngpy 1.35.1`，snapshot content SHA256
    `3ea56f5175dd5ced893b1535526fdeab603dc2e0d704c8688b06ae32a8c478da`；
  - 409 条路、35,435 行边、有限边界行 35,435、sanitize 0；解析有效四边形
    **35,026**、分链 409、跳过损坏行 0、跳过退化 0。
- C2 输入帧：`s51_x236` 43 帧，identity SHA256
  `8327aac36622b5de6a846cb649e16d8444c516971c96f1ceb36c044044ed0795`；
  完整 69 帧 identity SHA256
  `e29c0ff71c92db3df4d9707d1900df52aceba192af3d7e9fb7624e6af5618e31`。
- 历史模型（只读）：
  - deployed：`fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`；
  - s42_last：`8112a1b08fb18c17ced94b6f80f86abc42035c655ad68dd7bfc7f0b6eaf35125`；
  - s1337_last：`222444ec428cb2bbca03b58db09f9449e38a1c922f91e958bce531e698ae20fd`；
  - s2026_last：`020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e`。
- 冻结 Round-2 摘要：`logs/experiments/native536_round2_3seed/eval_20261215_155243/summary.json`
  SHA256 `8a733f91ef5ce7f45b480d8731a7011033ca4ca2ff24b772609eed2dc2970cc6`。

输出产物（`logs/experiments/native536_c2_truth_audit/audit_20261215_193254/`）：

- `summary.json` SHA256 `15910091455e1fe96ce87512c344c5b7037d169850ee46a513df28946e5b38c0`；
- `summary.md` SHA256 `9458a95c3478b2fc94aa0b7baba10f0fb1c96b0909e3e0daa0df501ae92f06ff`；
- `run_identity.json` SHA256 `1bbbd514f057d31d05f3c9aeaa53c1155e22a674d784da9a14a539e9c1a150c7`；
- `truth_manifest.json` SHA256 `174bdc521a16e9a83377948b0b33f0e527cfae8b0192d56bef6ecd26d91ba84b`
  （`manifest_sha256=05b750b09bb917dbcc3172da601508081ac35dad16f67160c774798cc005da82`）；
- `truth_overlays/frame_dXXXXX.png` 43 张、`c2_fail_truth_overlays/<model>_f<frame>.png`
  17 张，逐张 SHA 与路径均记录在 `truth_manifest.json` / `summary.json`。
- 说明：先在 `audit_20261215_193114/` 完成一次运行；发现 `run_identity.geometry`
  未带出快照内的游戏版本/提取时间等预注册 §2 要求字段后，仅补齐元数据字段
  并以新目录重跑得到 `audit_20261215_193254/`。算法、阈值、输入、结果数值
  完全一致；旧目录保留不改。

## 3. 43 帧真值 `T_i`（固定 60 格带）

`|T_i|` 逐帧：帧 0/1/2 与 20–36、41–45 均为 60；其余如下：

| frame | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 37 | 39 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `|T_i|` | 37 | 28 | 27 | 28 | 29 | 32 | 32 | 32 | 32 | 32 | 33 | 40 | 41 | 41 | 42 | 45 | 56 | 50 |

- 帧 6 为最小值 27（相机近右侧边线，带内仅覆盖较窄右侧铺装）；
  帧 3/38/40 按冻结 `C2_FRAMES` 排除。
- 抽检 overlay：帧 0/6/15 的原图左右路缘投影与 BEV 真值格子形状一致，
  真值包含右侧铺装至路缘、不向右侧土肩/草坡扩张。

## 4. 历史模型只读基线（43 帧，带 B）

| model | paved_cov mean/min | road_cov mean | paved_outside total/max | road_outside total | truth_missing total | road_cells min/max | 旧 C2 bad |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| deployed | 0.9748 / 0.6216 | 0.9690 | 370 / 30 | 370 | 53 | 46 / 60 | 0 |
| s42_last | 0.9957 / 0.9333 | 0.9911 | 349 / 28 | 349 | 11 | 50 / 60 | 4 |
| s1337_last | 0.9957 / 0.9333 | 0.9915 | 344 / 28 | 344 | 11 | 49 / 60 | 7 |
| s2026_last | 0.9957 / 0.9333 | 0.9907 | 346 / 28 | 346 | 11 | 49 / 60 | 6 |

- `paved_coverage = |C_i^{paved} ∩ T_i| / |T_i|`，主真值覆盖率；
  `road_coverage` 为 class 1 只读列。
- `paved_outside = |C_i^{paved} \ T_i|`，主铺装外扩张；
  `truth_missing = |T_i \ C_i^{paved}|`。逐帧四模型全部数值
  （含 `paved_coverage`、`paved_outside`、`road_coverage`、`road_outside`、
  `truth_missing`、旧 `road_cells`/`old_drop`）在 `summary.json` 的
  `models.<name>.c2.<frame>` 中。
- deployed 的 `truth_missing=53` 分布于帧 0(2)、1(2)、2(1)、4(14)、5(2)、
  27(6)、30(4)、34(3)、39(5)、44(1)、45(13)；帧 4 覆盖率最低 0.6216。
- Round-2 三个 `last` 的 `truth_missing=11` 均位于帧 0(2)、1(2)、30(4)、
  34(3)；最低覆盖率 0.9333（帧 30），最高 1.0。
- 四模型 `road_outside` 与 `paved_outside` 逐帧相同（本次 43 帧中
  `C^{paved}` 的 class 2 只读扩展未增加带外格）。

## 5. 旧 C2 17 份失败核验与 f56/grass 联报

### 5.1 17 份旧失败逐帧核验

| model | frame | cells/deployed | missing | in truth | outside truth |
| --- | ---: | --- | ---: | ---: | ---: |
| s42_last | 6 | 53/56 | 3 | 0 | 3 |
| s42_last | 13 | 52/55 | 4 | 0 | 4 |
| s42_last | 14 | 52/55 | 4 | 0 | 4 |
| s42_last | 15 | 56/60 | 4 | 0 | 4 |
| s1337_last | 6 | 53/56 | 3 | 0 | 3 |
| s1337_last | 8 | 49/52 | 3 | 0 | 3 |
| s1337_last | 11 | 53/56 | 3 | 0 | 3 |
| s1337_last | 12 | 53/56 | 3 | 0 | 3 |
| s1337_last | 13 | 51/55 | 4 | 0 | 4 |
| s1337_last | 14 | 51/55 | 4 | 0 | 4 |
| s1337_last | 15 | 57/60 | 3 | 0 | 3 |
| s2026_last | 6 | 53/56 | 3 | 0 | 3 |
| s2026_last | 8 | 49/52 | 3 | 0 | 3 |
| s2026_last | 11 | 53/56 | 3 | 0 | 3 |
| s2026_last | 12 | 53/56 | 3 | 0 | 3 |
| s2026_last | 13 | 51/55 | 4 | 0 | 4 |
| s2026_last | 15 | 57/60 | 3 | 0 | 3 |

- 合计 17 条、57 个缺失格：**in truth 0、outside truth 57**。
- 逐格坐标（`row/col/fwd/lat/in_truth`）在 `summary.json`
  `models.<name>.failure_verification[].missing_cells_detail`；
  每份失败帧的真值核验 overlay 在 `c2_fail_truth_overlays/`。
- 旧 C2 复现（绝对 ≥36 与相对 deployed 跌落 ≤2 格）与冻结 Round-2
  逐帧 cells/reason/缺失坐标一致，证明基线投影无漂移。

### 5.2 带外监控 f56/grass 联报（44–68 帧）

| model | own_median | right_half_median | grass_max | f56 own/right/grass | paved_outside total/max |
| --- | ---: | ---: | ---: | --- | --- |
| deployed | 0.4833 | 0.2667 | 0.1400 | 0.4833/0.2667/0.0800 | 370/30 |
| s42_last | 1.0000 | 1.0000 | 0.1800 | 1.0000/1.0000/0.1400 | 349/28 |
| s1337_last | 1.0000 | 1.0000 | 0.1800 | 1.0000/1.0000/0.1400 | 344/28 |
| s2026_last | 1.0000 | 1.0000 | 0.1800 | 1.0000/1.0000/0.1400 | 346/28 |

deployed 的 f56/grass 已通过冻结 band 参考校验；其余模型按本审计联报，
不引入新阈值、不改变 Round-3 已记录的 `f56_no_regression` 判定。

## 6. 解释、边界与下一步

- **对旧 C2 的解释**：旧 C2 以 deployed 为相对参照且只计道路格数，17 份
  失败全部是候选少复现了 deployed 在引擎真值铺装之外的格子；同时四模型
  自身在带内都有 `paved_outside`，说明仅比较“相对 deployed 少不少”既会
  惩罚不复现误报的模型，也无法约束铺装外扩张。
- **未来新 C2 方向（尚未冻结）**：需另行预注册基于独立 `T_i` 的绝对
  `paved_coverage` 下限、`paved_outside` 上限/相对预算与 `truth_missing`
  上限，并保留 `|C_i^{road}|>=36` 与 f56/grass 带外联报；本轮不提出或
  冻结任何数值阈值，不修改评估器，不重写 Round-1/Round-2 结论。
- **限制**：真值为 `DecalRoad` 二维 xy 铺装四边形投影到冻结 60×60 BEV
  网格的结果，不涉及 z 起伏或遮挡；依赖保存的 `(pos, heading, cam)`；
  仅覆盖 `east_coast_usa` 的 s51 43 帧；未做同位姿 Tech Annotation
  交叉重渲染（提案中列为可选，非主真值）。`truth_overlays` 与
  `c2_fail_truth_overlays` 为审计产物，严禁进入训练池或逐帧修补。
- **边界**：不部署、不实车、不宣称动态闭环；不启动 Round-4 训练；
  下一步按 Antigravity 指示转入 P1 提案修订、全局排斥登记 JSON/SHA 与
  资产 A/B Pilot 预注册（见 `docs/T16_NATIVE536_P1_HOLDOUT_PROPOSAL_20261215.md`），
  完成后再收手送审。
