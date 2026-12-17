# T16 s51 pair 几何铺站与远场延伸设计提案（2026-12-17）

> 状态：**设计提案，未实施生产修改，未冻结**。本轮只提交只读探针脚本/测试
> （提交 `afead3e`）与本提案文档。`diagnostic_only=true`、
> `promotion_eligible=false`、`no_threshold_changes=true`、
> `human_line_signoff=false`。冻结 Round-2 仍为 `promotion_pass=false`
> （C2/C3 失败结论不变）；未连接游戏、未采集、未训练、未 Round-4、未部署或
> 在线驾驶；未修改 `beamng_autopilot/lane/pairing.py`、任何阈值/模型/
> 冻结预注册/registry/Asset A/B/冻结评估产物。获批前不实施 Stage 1 生产改动。

## 1. 背景与问题

上一阶段只读诊断（提交 `6ab7676`、文档 `8b63431`，
`docs/T16_NATIVE536_S51_SPAN_ROOTCAUSE_20261217.md`）拆解了 `s51_x236`
的 `17.93 → 9.98–10.09 m` 聚合 pair span 变化：根因是候选模型把 24 帧
`centre_line_own_lane` 转为 `pair`，而新增的短右边线与约 34 m 黄线配对后，
`span_m` 被较短右边线限制在 ~10 m；并暴露出 pair 帧内部的次级截短：

- 生产 `_pair_world_geometry` 把较长的黄线（~35 m）作为参考弧，在整条参考弧上
  按 `station_step=1.5 m`、`max_stations=18` 铺站（约 2 m 间距），再对较短
  白边做最近点匹配和 `[0.5, len-0.5]` keep 过滤；
- 因而 18 个站点中只有约 5 个落在短边重叠区间，pair 中心折线弧长中位仅
  7.45–7.82 m，`span_m - center_arc_m` 中位约 2.3–2.7 m（87–92% 帧
  gap > 1 m）；
- `lane_frame_usable` 下游的铺装门在中心点数 `n < 3` 时视为 ungated
  （s51 各模型/证据臂有 1–7 帧）；这些帧并非通过门，只是没有检查。

本提案分三阶段：**Stage 1** 先做零语义风险的“重叠区间内均匀铺站”，回收
几何站点损失并消除 `n<3` ungated；**Stage 2** 对 s51 右白边做人工/代理视觉
抽检以确认证据边界；**Stage 3** 另行设计“近场双边实测 + 远场实测黄线按近场
实测宽延伸”的远场方案。Stage 3 在本提案只做设计，不进入生产实现。

## 2. 不可变安全/数据红线

以下内容在本提案中全部保持不变，Stage 1 实现也不得触碰：

- 不修改或绕过 BeamNG.tech 许可、`tech.key`、时钟/许可校验；不输出/存储
  `tech.key` 内容；不发送续期邮件；公开仓库不得包含 `tech.key`/`*.key`。
- 不连接游戏、不采集、不训练、不做 Round-4/规模采集、不部署/实车/在线驾驶
  或晋级，除非另有明确连续的授权；不选择 checkpoint。
- 不放宽 C1–C4、安全、真值质量、驾驶或任何评估阈值；不修改
  `BODY_COV_MIN_OBS_FRAC`、`LANE_BOUNDARY_MAX_JAGGEDNESS`、
  `REF_STABILITY_LIMITED_STEER=0.15`、`ref_side_flips`；不增加
  heading-road-bearing 回拉；不用地图/导航中心线 + 固定偏移做横向控制。
- 不修改冻结结果/模型/旧预注册/`s57_async2v2_prereg.json`；不在评估后加
  训练臂；eval frames/neighbors 永不进训练；不回收 `s51_x236`/`P_fold`
  neighbors；Asset A 在 Round-4 最终确认前不用于任何探索评估/调参/模型选择；
  Asset B（尤其 jungle stop-loss 数据）不并入训练。
- 只读诊断不改变模型/阈值/结论；系统/Antigravity 审查或 hook 不是人工授权
  或 LINE signoff；代理视觉复核必须保持 `human_line_signoff=false`。
- 遵循 AGENTS.md：横向参考必须来自感知；合法降级仅制动/保持航向/安全道路
  点；漆线可信度高于路缘/墙/栅栏且来源真实感知；非土路不把土当道路；严格
  FSD 不反向/不越线；不确定即 fail-closed；不修改运行时生成的
  `logs/`、`weights/`、`.yolo/`、`probe_out.txt`、`probe_route.json`。

## 3. 只读探针实现与冻结证据

实现（均已提交 `afead3e`，纯单元测试不加载权重/不导入分割栈/不连接游戏）：

| 文件 | SHA256 |
| --- | --- |
| `scripts/m5_native536_pairing_geometry_probe.py` | `bddfec2635ab88294561dbbfa3d9567fb26e09764cf8161ff25fb7f107b68ea4` |
| `tests/test_native536_pairing_geometry_probe.py` | `556b09d7c32ee0f0caf3a252da045c864b72e0036c25637ee480d78da5721427` |

探针为 `native536-pairing-geometry-probe-v1`，`diagnostic_only=true`、
`promotion_eligible=false`、`no_threshold_changes=true`、
`human_line_signoff=false`。它在进程内用
`patched_pair_world_geometry` 临时替换 `pairing._pair_world_geometry`，并在
`finally` 恢复原函数；按帧顺序重放 `SemanticHead`（保留 temporal
`LineEvidenceAccumulator`）→ 生产 `pair_lane_markings` → `lane_frame_usable`
→ 铺装门，覆盖 4 个冻结模型 × `evidence_on/evidence_off` ×
`baseline/overlap_uniform`。8 个 baseline 锚点在重放前逐项校验，不一致即
`EvalIncomplete` fail-closed；运行输出目录：

`logs/experiments/native536_pairing_geometry_probe/probe_20261217_185037/`

| 产物 | SHA256 |
| --- | --- |
| `summary.json` | `6255a36c5be766253218b5c998e32b3b2631876ff40366f746fe4c652fd133fc` |
| `run_identity.json` | `782ff7ad83cd68633d96fc65c612ebd85180037bc8eefd5f99eb3be61000c0d7` |
| `report.md` | `2c00d1aeb7a67abf0dcaaa835d84c9a4a803171ebaef6c3253eb0966f7e861e9` |
| `evidence_manifest.json` | `75cf9687b26073d60e26b2efd752277a62341955b23a7d4291c9fd2fc35f1c98` |
| `overlays/deployed_sheet.png` | `4f2190fc9672fe2e089e2296bdce39222868c896f3ef1c59a1f28c3f88b23e02` |
| `overlays/s42_last_sheet.png` | `409a91bf934247d632fee4cf4cc998dd65182060d43d8384f2f4b161ed887c83` |

`summary.json` 保存全部逐帧行；`run_identity.json` 保存探针/全部源模块/4 个
模型/69 帧逐文件与 trace 的 SHA256 及环境覆盖；`evidence_manifest.json` 保存
输出字节大小与 SHA256。本轮全量验证
`pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`：
`EXIT:0`，`5404 passed, 1 skipped, 21 warnings in 3242.44s (0:54:02)`，
`m5_offline_validate.py ALL PASS`，技术债棘轮 `OK - 没有新增债务`，
文档索引 `OK`；提交范围检查（脚本/测试提交）为
`RESULT: OK - 每个提交只动一个模块`。

## 4. Stage 1：重叠区间内均匀铺站

### 4.1 算法规格（只改站点布置，不改任何门/阈值/语义）

保留生产 `_pair_world_geometry` 的全部预处理与配对规则：

1. 两边界 `world` 去第三维，`_order_as_chains` 排序；按弧长选较长边为
   `ref`，另一边为 `other`；
2. `ref = _resample_polyline(ref, station_step)`（默认 1.5 m），保留原有
   顶点数上限与弧长插值语义；
3. 最终站点仍用原 `other` 的原始折线做最近线段匹配，仍调用
   `_monotone_match`，仍用严格 `keep = (other_pos >= 0.5) &
   (other_pos <= len(other) - 0.5)`；
4. `pair_lane_markings` 的选对、评分、mode fallback、宽度/中心 gate、
   `span_m` 计算、`lane_frame_usable` 与铺装门阈值均不改；
5. 唯一变化：在 `ref` 上以
   `dense_step = max(0.10, min(0.25, station_step / 6.0))`（1.5 m 时
   0.25 m）重采样加密网格，匹配到 `other` 后找出满足
   `other_pos` 在 `[0.5 - eps, len(other) - 0.5 + eps]` 的连续密集区间
   （`RUN_BOUNDARY_EPS_M = 1e-6` 仅用于吸收刚体旋转造成的浮点边界误差；
   采样区间两端再内缩 `eps` 后，最终仍走生产严格 keep 检查，不放松
   0.5 m margin）；每个有效区间至少两个密集采样点；
6. 站点预算按 `allocate_run_counts` 分配到有效重叠区间：
   - 单区间：`max(3, min(max_stations, round(L / station_step) + 1))`；
   - 多区间：每区间至少 2 站；若 `len(runs) * 2 > max_stations` 则
     fail-closed 回退；若自然目标总和不超过上限直接用目标；否则每区间先
     2 站，剩余预算按区间长度降序（相同长度按较前索引）分配；
7. 最终仍对原 `other` 做一次最近线段匹配、单调匹配、严格 keep，并按
   `_assemble_geometry` 排序；不改变站数上限 18。

### 4.2 Fail-closed 护栏（全部回退到精确 legacy 几何）

为满足“改站点不得改变既有安全契约”，探针实现并离线验证了以下护栏；它们
是 Stage 1 提案的一部分，不是探针私货：

1. **空间尺度护栏（dense sawtooth/skeleton）**：在 PCA 主轴上计算
   `_spatial_extent`（旋转/平移不变）；若 `ref` 的空间跨度
   `< other` 的空间跨度（加 `1e-9` 数值容差），说明高顶点密度锯齿/骨架
   仅因弧长被混叠拉长而当选参考边，直接回退 legacy 站网。现有
   `test_a_dense_sawtooth_source_does_not_survive_pairing` 夹具下新算法与
   legacy 逐数组一致，`right_jag/center_jag < 0.45` 契约保持；新增纯测
   `test_overlap_uniform_falls_back_for_dense_sawtooth_reference` 覆盖。
2. **分支保持护栏（世界系 vs 车体系）**：先计算 legacy 几何；若 legacy
   有效站点 `< 3`（生产中 `_resolve_pair_world_geometry` 会返回 `None`
   并走车体系重建），直接返回精确 legacy 几何，绝不让更密网格把这些帧
   新切到世界系分支。纯测
   `test_overlap_uniform_preserves_legacy_world_branch` 断言数组一致且
   legacy valid `< 3`。
3. **安全回退护栏**：无有效重叠区间、密集区间退化、单区间过短无法内缩、
   多区间预算不足、`dense/ref` 退化、新几何有效站点 `< 3` 时，均返回精确
   legacy 站网几何。
4. **中心弧长单调护栏**：比较新/legacy 几何按 `valid & s >= 0` 保留的
   中心折线弧长；若新几何严格更短（超过 `1e-9`），返回 legacy 几何，
   保证任何 pair 帧的中心弧长不缩短。

### 4.3 离线对比结果（`probe_20261217_185037`）

8 个模型/证据臂全部满足：`present/pair/usable/paired/two_sided` 与 baseline
零变化（全部变化列表长度 0/0/0/0/0/0）；`decision_identical=true`；无新
ungated 帧；无新增 `pass→reject` 或 `reject→pass`；各臂 reject 数不变；
新增 checked 帧全部为 baseline 的 `n<3` ungated 帧且全部 pass。中心弧长
逐帧最小变化为 `0.0`（护栏保证不缩短）。

| 模型 | 证据臂 | pair 中心弧长中位 m（base→unif） | 弧长差 min/med/max m | 中心点中位（base→unif） | 宽度中位 m（base→unif） | 宽度绝对差 med/max m | gap 中位 m（base→unif） | gap>1m（base→unif） | 门 checked/pass/reject（base→unif） | ungated（base→unif） |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| deployed | evidence_on | 7.7226→9.1834 | 0.0/1.4067/2.9979 | 6→7 | 4.5696→4.5627 | 0.0286/0.0964 | 2.5004→1.2044 | 23→17 | 58/47/11→59/48/11 | 1→0 |
| deployed | evidence_off | 7.4531→8.8062 | 0.0/1.2630/2.9980 | 6→7 | 4.5911→4.5937 | 0.0224/0.0912 | 2.2327→1.0798 | 22→17 | 57/47/10→58/48/10 | 1→0 |
| s42_last | evidence_on | 7.7172→8.6151 | 0.0/1.0337/3.7669 | 5→7 | 4.5954→4.5799 | 0.0210/0.3559 | 2.3482→1.2414 | 44→37 | 57/57/0→61/61/0 | 4→0 |
| s42_last | evidence_off | 7.8271→8.6211 | 0.0/1.2117/3.7674 | 5→7 | 4.6110→4.6150 | 0.0153/0.3559 | 2.4046→1.0312 | 43→33 | 56/56/0→61/61/0 | 5→0 |
| s1337_last | evidence_on | 7.4487→8.5867 | 0.0/1.5024/3.7626 | 5→7 | 4.6028→4.5876 | 0.0262/0.3557 | 2.7245→1.1296 | 46→39 | 55/55/0→61/61/0 | 6→0 |
| s1337_last | evidence_off | 6.4756→8.5586 | 0.0/0.9240/3.7632 | 5→7 | 4.6034→4.6267 | 0.0184/0.3558 | 2.4333→1.1489 | 45→41 | 54/54/0→60/60/0 | 6→0 |
| s2026_last | evidence_on | 7.8178→8.8140 | 0.0/1.3310/3.2695 | 5→7 | 4.6031→4.6172 | 0.0222/0.2248 | 2.3505→1.1521 | 46→40 | 56/56/0→61/61/0 | 5→0 |
| s2026_last | evidence_off | 7.7807→8.8153 | 0.0/1.2215/3.0878 | 5→7 | 4.6126→4.6209 | 0.0301/0.1901 | 2.3760→1.1670 | 44→36 | 54/54/0→61/61/0 | 7→0 |

新增 checked 帧（此前全部为 ungated，变体全部 pass）：

| 模型/臂 | 新增 checked 帧 |
| --- | --- |
| deployed / evidence_on | 2 |
| deployed / evidence_off | 2 |
| s42_last / evidence_on | 51, 59, 62, 68 |
| s42_last / evidence_off | 51, 52, 61, 66, 68 |
| s1337_last / evidence_on | 48, 51, 56, 59, 62, 68 |
| s1337_last / evidence_off | 51, 58, 59, 63, 66, 68 |
| s2026_last / evidence_on | 48, 50, 51, 58, 68 |
| s2026_last / evidence_off | 51, 54, 58, 59, 60, 66, 68 |

解释与边界：

- 恢复不是把 `span_m` 或中心弧长变成相等：0.5 m 两端 keep margin、最近点
  投影和短边可见长度仍在，因此 gap 中位仍约 1.0–1.2 m；
- 宽度中位变化很小（各臂宽度绝对差中位 0.015–0.030 m），个别帧最大变化
  0.356 m，来自较短重叠区间内站点采样变化；没有改变宽度/中心门的结果；
- 新 checked 帧在 s51 上全部 pass，消除了这 69 帧上的 `n<3` ungated；
  这不是对任意道路/其他 clip 的泛化保证；
- 仅 `s51_x236` 69 个移动帧、4 个冻结模型、2 个证据臂，不是冻结 Round-2
  评估重跑，也不改变其 `promotion_pass=false` 结论。

### 4.4 现有测试契约的显式更新（不隐藏）

在不修改 `tests/test_lane_pairing.py` 的情况下运行旧测试，全部通过；把
原型 monkeypatch 进 `pairing._pair_world_geometry` 后运行该文件，除
`test_world_pair_projection_matches_scalar_oracle` 的 12 个参数化用例外
其余全部通过。这 12 个例外都只在最后一行旧断言失败：

```python
assert not valid.all(), "clamped endpoints are not a two-sided read"
```

原因是旧夹具的 legacy 站网在端点产生被夹到短边端点的无效站点，而
overlap-uniform 只输出重叠区间内部站点，因此该夹具所有输出站点都有效；
标量 oracle 的匹配点/valid mask/center 中点等价性全部保持。Stage 1 实现
获批后**显式更新这一测试契约**（不是放宽安全阈值）：

- 保留 oracle 等价断言：每个输出站点的 `matched_right` 等于最近线段
  oracle、`valid == covered`、`center == 0.5*(left+right)`、`valid.any()`；
- 删除“夹具上必须至少有一个被夹端点站点”的旧布局断言，改为显式安全断言：
  “任何被夹到端点的站点永不被标记 valid；所有输出站点若存在，其匹配位置
  必须位于 `[0.5, len(other)-0.5]` 内才 valid”；
- 另加一个部分重叠/legacy fallback 夹具，确认 legacy 站网中存在的被夹端点
  仍为 `valid=False`，防止把“不再产生端点站”误写成“端点夹取变有效”；
- 保留并扩展旋转/平移等变测试（含站点正好落在 0.5 m 边界上的等长双线
  12°/45°/90°/180° 参数化），验证 `RUN_BOUNDARY_EPS_M` 与 PCA 空间尺度
  判定不破坏等变性。

## 5. Stage 2：s51 右白边视觉抽检（只记录观察，不作签认）

探针在 `s42_last`（候选）与 `deployed` 的 `evidence_on` 上渲染了帧
`40, 46, 50, 55, 60, 64, 68` 的叠加图：

- 图例：右白绿、黄线黄、左白蓝、中心白青、lane center 洋红；标注 mode 与
  `span_m`；图内声明仅叠加辅助；
- 文件：`overlays/s42_last_f40.png`…`f68.png`、`deployed_f40.png`…`f68.png`
  及两张 contact sheet（SHA256 见第 3 节与 `report.md`）；
- 代理视觉复核（**不是人工签认**，`human_line_signoff=false`）：在抽检帧上，
  `s42_last` 选中的绿色右白边大体沿画面右侧可见的连续白色路面边线走行；
  `deployed` 多帧缺少被选中的右侧白边，仅走单边 `centre_line_own_lane`
  （span 约 21–40 m）。画面右侧草坡上存在独立黄色误检碎片，但它们没有被
  选为右边线。
- 无像素级真值：s51 没有像素 GT 标注，上述只是视觉描述，不能作为像素精度、
  训练标签、部署依据或人工 LINE 签认；也不据此断言候选在所有场景为真阳性。

## 6. Stage 3：远场延伸设计（仅设计，不在本轮实现）

目标：当一对边界具备“近场双边实测 + 一侧远场实测长线”时，在**不回写
实测字段**的前提下，沿实测长线用近场实测宽度构造远场延伸中心/边界，用来
减少“短边截断长边”带来的中心弧长缺口；不引入地图/导航中心线，不使用固定
默认宽。

### 6.1 触发与几何构造

- 仅考虑 `two_sided_measured` 且近场重叠区间同时有左右实测边界的 pair 帧；
  近场宽度必须来自同一帧实测重叠站点（如现有 `near_width` 语义的实测宽度
  统计），禁止用 `LANE_WIDTH_DEFAULT_M` 或历史 EMA 宽度伪装成实测宽；
- 取更长实测边界（例如黄色中心线）作为延伸基底：沿其已实测弧段与局部切线
  方向前进，仅在短边测量终止之后、且仍在长边实测端点之内延伸；绝不越过长
  边实测末端、不凭空延长长边；
- 远场侧边/中心偏移由“近场实测宽度”在局部法向上得到（按近场宽度的实测
  几何关系偏移），不假设固定宽度、不套用地图/导航中心线或固定偏移控制；
- 起点必须与短边实测终点连续（或按实测重叠端点连续对齐），保持单调弧长、
  不反向、不跨越实测边界。

### 6.2 Fail-closed 条件

以下任一情况不生成延伸（保持当前实测结果）：

- 近场不是双边实测，或近场宽度不可用/非有限/越界，或宽度离散度/不一致性
  超过后续预注册门槛（门槛须另行预注册，不在本提案冻结数值）；
- 长边没有足够实测弧段、末端附近切线/曲率退化、无法可靠定义局部法向；
- 短边终点之后存在实测矛盾边界（例如另一条实测边线、缺口未闭合）、延伸会
  自交、与实测边界交叉或越过长边实测末端；
- 任何几何/数值退化或消费者要求未满足。

### 6.3 数据模型、权限与离线影子验证

- **分离来源**：延伸结果必须是独立字段/结构（例如 `far_extension` 元数据
  与独立点集），记录长边来源、短边终止位置、所用实测近场宽度、延伸端点、
  生成原因与失败原因；绝不静默改写 `span_m`、`center`、`left/right`、
  `width` 或 `paired`；
- `two_sided_measured` 仍只由真实双边实测决定；延伸部分带
  `inferred/extension` 来源标记，默认不获得 steering authority、不参与
  宽度学习、不污染 history/EMA/conf；严格 FSD 下不确定即不采用；
- 铺装门只对实测中心前缀采样，延伸部分不得增加门覆盖/改变 gate 结果；
  消费者审计清单至少覆盖 `select_lane_reference`、`fsd_stack` 宽度学习、
  `reference` 跟踪/控制、铺装门与日志/回放，逐项确认后才允许讨论是否接入；
- 先做离线 shadow 原型，只在开发/已分析诊断片段上统计：延伸前后中心弧长、
  实测重合段宽差、端点横向/航向连续性、与独立感知的一致性、铺装门只读实测
  前缀结果、15 Hz substep 延迟；不得用冻结 holdout/Asset A 做探索调参或
  模型选择，不得以新阈值直接上线；任何门槛/接入须另立预注册与安全评审。

## 7. 实施步骤、验收门与请求审批

### 7.1 Stage 1 实施（获批后）

1. 仅修改 `beamng_autopilot/lane/pairing.py`（与同提交的
   `tests/test_lane_pairing.py` 测试），实现第 4.1–4.2 节算法与护栏；
   不触碰模型、常量阈值、其他模块或数据；
2. 新增/更新测试（全部纯单测，不加载网络/游戏）：
   - 短边重叠恢复/弧长增加、中心点为左右中点、站点严格位于 margin 内；
   - 旋转/平移等变、确定性与参考方向保持；
   - 退化输入、短于 2*margin 的短边、无重叠区间回退 legacy；
   - `allocate_run_counts` 单/多区间、上限、floor、tie 确定性；
   - dense sawtooth 空间尺度护栏（与 legacy 逐数组一致且 jaggedness 达标）；
   - legacy valid<3 分支保持护栏（返回 legacy 精确几何）；
   - 中心弧长单调护栏（更短则回退 legacy）；
   - 标量 oracle 契约显式更新（第 4.4 节）；
   - `tests/test_native536_pairing_geometry_probe.py` 的读只报告/锚点/
      provenance 契约继续通过。
3. 离线验收（使用同一 `probe_20261217_185037` 输入/模型/环境，对生产修改
   后 `_pair_world_geometry` 跑同一重放对比）：要求与探针 `overlap_uniform`
   逐帧结果一致或同等级；8 臂 `mode/span/usable/present/paired/two_sided`
   变化均为 0；逐帧中心弧长变化 `>= 0`；无新 ungated、无 pass→reject、
   reject 数不变、新增 checked 全部 pass；宽度统计与探针表一致/无门结果变化；
4. `pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`
   全绿；`scripts/check_commit_scope.py --last 1` 为 OK；文档单独提交并
   通过索引检查；送 Antigravity 审查后再决定是否合并/进入下一阶段；
5. 不修改任何阈值常量、模型权重、冻结 Round-2 评估/预注册或数据；不训练、
   不连接游戏、不部署。

### 7.2 审批请求

请审批 **仅 Stage 1** 的生产实现范围（`pairing.py` + 对应测试 + 离线复验），
或要求调整算法/护栏/测试契约；Stage 2 只扩展示意抽检，Stage 3 须另立
版本化原型/提案，不在本轮启动。后续 Antigravity 建议的排除域 schema
（`s2026_last` `P_fold/night_clear` C3）与 `s57` 15 Hz 延迟 profiling 暂不
并行启动，待本提案收口后按优先级另批。

## 8. 本轮不做

- 不修改生产 `pairing.py`；不实现远场延伸生产代码或接入任何消费者；
- 不修改模型/阈值/安全门/冻结评估/预注册/Asset A/B；
- 不采集、不训练、不 Round-4、不部署/实车/在线驾驶；
- 不选择 checkpoint、不改变冻结 Round-2 结论；
- 不做像素真值声明、不替代人工 LINE signoff；
- 不用地图/导航中心线 + 固定偏移，不放宽 0.5 m margin。
