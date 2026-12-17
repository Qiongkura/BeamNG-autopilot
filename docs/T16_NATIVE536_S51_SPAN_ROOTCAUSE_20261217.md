# s51_x236 短 pair span 离线只读根因诊断（2026-12-17）

> 状态：**仅离线只读诊断，不改变任何安全/评估阈值、冻结预注册、模型权重、
> registry 或 Asset A/B 数据**。`diagnostic_only=true`、`promotion_eligible=false`、
> `no_threshold_changes=true`、`human_line_signoff=false`。未连接游戏、未采集、
> 未训练、未 Round-4、未部署，也不构成人工 LINE 签认或部署依据。冻结 Round-2
> 仍为 `promotion_pass=false`（C2/C3 失败结论不变），本诊断不选择 checkpoint。

## 1. 任务与版本化实现

按用户选择的提案 A，在前一阶段主线离线诊断
（`docs/T16_NATIVE536_MAINLINE_OFFLINE_DIAG_20261217.md`）发现“候选把
`centre_line_own_lane` 帧转为 `pair`、全帧 `span` 中位由约 17.9 m 降至
约 10.0 m”之后，对 `s51_x236` 的 69 个移动帧做只读根因拆解：

1. 重放 `deployed` 与三份冻结 Round-2 `checkpoint_last.pt` 经生产
   `SemanticHead -> pair_lane_markings -> lane_frame_usable` 链路；
2. 保留每帧最终 marking 清单、左右候选池、配对选中的左右边界及其投影
   区间，精确拆出 `span_m` 由哪条边截断；
3. 按 mode 构成、mode 转移、same-mode 匹配帧、左右边 span 与中心折线
   长度做定量归因；
4. 同时报告 `evidence_on`（主表）与 `evidence_off`（敏感性）。

实现：`scripts/m5_native536_s51_span_rootcause.py`（提交 `6ab7676`，工作区
SHA256 `538a91f83e353ee60fb9635fb3c53f1388f478ae6e1cd94a65d06e08b2c39564`），
纯单元测试 `tests/test_native536_s51_span_rootcause.py`（工作区 SHA256
`64c44757ca18058e5c9a3f32a25fe1bc218fd2ab3e889ace95f7feec9affb0de`；不加载权重、
不导入分割模型栈、不连接游戏）。脚本复用前序诊断的冻结输入/模型校验与只读
回放口径，并直接调用生产配对内部函数做只读分解；任何 canonical `span_m`
与分解结果不一致都会 fail-closed。

- 运行输出（本地产物，logs 下不入库）：
  `logs/experiments/native536_s51_span_rootcause/rootcause_20261217_170837/`
- 产物：`summary.json`、`run_identity.json`、`report.md`、`evidence_manifest.json`。
- 运行环境解析：`protocol=v8`、`merge_final_enabled=true`、
  `appearance_gate_enabled=true`、`lat_max_m=5.5`、`dilate_px=0`，无额外
  `BEAMNG_*` 原始环境覆盖。
- 全量验证：`pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`
  返回码 0：`5393 passed, 1 skipped, 21 warnings in 2306.65s`；
  `m5_offline_validate.py` ALL PASS；技术债棘轮 `OK - 没有新增债务`；
  文档索引检查 `OK`。提交前 `scripts/check_commit_scope.py --last 1` 为
  `RESULT: OK - 每个提交只动一个模块`。

## 2. 冻结输入与模型 SHA256（已校验）

| 输入 | 路径 | SHA256 |
| --- | --- | --- |
| 冻结 Round-2 评估摘要 | `logs/experiments/native536_round2_3seed/eval_20261215_155243/summary.json` | `8a733f91ef5ce7f45b480d8731a7011033ca4ca2ff24b772609eed2dc2970cc6` |
| `s51_x236` 69 帧聚合 | `logs/experiments/s51_x236_frames/frame_d00001.npz` … `frame_d00069.npz` | `e29c0ff71c92db3df4d9707d1900df52aceba192af3d7e9fb7624e6af5618e31` |
| `s51` trace | `logs/stage16/s51_x236_frames_trace/track_trace.jsonl`（69 行） | `310455d49e9711ba2af27c8a4e20c223f9c7ca4666ad560d42b2f773548e2526` |
| `deployed` | `logs/m5_seg/seg_model/best.pt` | `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22` |
| `s42_last` | `logs/experiments/native536_round2_3seed/seed42/checkpoint_last.pt` | `8112a1b08fb18c17ced94b6f80f86abc42035c655ad68dd7bfc7f0b6eaf35125` |
| `s1337_last` | `logs/experiments/native536_round2_3seed/seed1337/checkpoint_last.pt` | `222444ec428cb2bbca03b58db09f9449e38a1c922f91e958bce531e698ae20fd` |
| `s2026_last` | `logs/experiments/native536_round2_3seed/seed2026/checkpoint_last.pt` | `020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e` |

所有源模块（诊断脚本、前序主线诊断、Round-2 诊断、冻结评估脚本、
`segmentation.py`、`semantic.py`、`lanes.py`、`line_scope.py`、
`line_evidence.py`、`yellow_line_mask.py`、`pairing.py`、`tracking.py`、
`reference.py`、`constants.py`、`occupancy.py`、`geometry.py`）、4 个模型、
`s51` 69 个逐文件与 trace 的 SHA256 均记录在 `evidence_manifest.json` /
`run_identity.json`。

## 3. 核心结论

**`17.9 → 10.0 m` 的聚合中位 span 下降不是同一配对路径被截短，而是
mode 构成变化与“短右边线限制 pair 重叠”的组合：**

1. **deployed 的 `pair` 本来就在约 10 m 量级**：deployed 自己的 25 帧
   `pair` span 中位为 `10.59 m`，候选的 `pair` 中位为
   `9.96–9.98 m`；在双方都为 `pair` 的同一批帧上，候选/deployed span
   比值中位为 `1.045–1.057`（候选略长，**没有同 mode 缩短**）。
2. **deployed 的高聚合中位来自 25 帧单边中心线推断**：`centre_line_own_lane`
   span 中位 `34.18 m`；三个候选各自把其中 **24 帧**转成 `pair`；候选最终
   `centre_line_own_lane` 帧数为 1/3/3（s1337/s2026 另有 2 帧
   `pair -> centre_line_own_lane`）。
3. **候选新增了短右边线，pair span 被较短边限制**：24 个
   `centre_line_own_lane -> pair` 帧中，候选大多保留约 `34.17 m` 的
   黄色中心线作为左边，同时新增约 `5–10 m`（中位 `9.95–9.96 m`）的
   白色右边线；生产配对 `span_m = min(l.end_s, r.end_s) -
   max(0, l.start_s, r.start_s)` 取两边投影重叠，故被右边线截断。
   24/24 帧的 primary limiter 均为 right。
4. **deployed 在这些帧没有合格近场右边界**：24 个转移帧中 deployed 的
   右候选池为空 `17–18/24`；其余 `6–7/24` 仅有 `near_n=0`、约
   `9.1–9.7 m` 远的 far-only 白色碎片，被生产 `one_near_far_start`
   门拒绝。候选的右边线在 `24/24` 帧有近场支持（`near_n>=2`，起始中位
   约 `5.09 m`），因此可配对。
5. **无像素真值**：候选的 line mask 像素中位更高（`6488–6755` vs
   `5318`），全 69 帧中带任意右侧白色标线的帧为 `67/69` vs deployed
   `46/69`；这只说明模型提取的候选不同，不能据此判定该新增右边线是
   真阳性或假阳性，也不构成像素精度结论。

## 4. 数据表

### 4.1 `evidence_on` mode 构成与 span

| 模型 | present | pair n | pair span 中位 m | centre n | centre span 中位 m | mirror n | 全 present span 中位 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deployed | 59 | 25 | 10.59 | 25 | 34.18 | 9 | 17.93 |
| s42_last | 61 | 50 | 9.96 | 1 | 40.52 | 10 | 10.09 |
| s1337_last | 61 | 52 | 9.96 | 3 | 34.18 | 6 | 9.98 |
| s2026_last | 61 | 53 | 9.98 | 3 | 40.52 | 5 | 10.04 |

### 4.2 mode 转移（相对 deployed）

| 候选 | `centre_line->pair` | 同 pair 帧 | 同 pair span 比值中位 | 候选中 `pair->centre_line_own_lane` | `mirror_left->pair` |
| --- | ---: | ---: | ---: | ---: | ---: |
| s42_last | 24 | 20 | 1.057 | 0 | 5 |
| s1337_last | 24 | 22 | 1.046 | 2 | 5 |
| s2026_last | 24 | 23 | 1.045 | 2 | 5 |

### 4.3 `centre_line_own_lane -> pair` 转移细节（每候选 24 帧）

| 候选 | deployed span 中位 m | 候选左 span 中位 m | 候选右 span 中位 m | 候选 pair span 中位 m | 右起始中位 m | 左 kind/color | 右 kind/color | right limiter | deployed 右池为空 | deployed far-only 拒绝 | 候选右 near_n>=2 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: |
| s42_last | 34.18 | 34.17 | 9.95 | 9.95 | 5.09 | solid/yellow(22), thin/white(2) | dashed/white(1), solid/white(22), thin/white(1) | 24 | 17/24 | `one_near_far_start`(7) | 24/24 |
| s1337_last | 34.18 | 34.17 | 9.95 | 9.95 | 5.09 | solid/yellow(22), thin/white(2) | dashed/white(4), solid/white(18), thin/white(2) | 24 | 18/24 | `one_near_far_start`(6) | 24/24 |
| s2026_last | 34.18 | 34.17 | 9.96 | 9.96 | 5.09 | solid/white(1), solid/yellow(21), thin/white(2) | dashed/white(1), solid/white(21), thin/white(2) | 24 | 17/24 | `one_near_far_start`(7) | 24/24 |

### 4.4 全部 pair 帧的 span 分解与限制边

| 模型 | pair 帧 | 左 span 中位 m | 右 span 中位 m | 重叠中位 m | 较短边计数 | 主要限制边计数 | 重叠==`span_m` | 中心折线弧长中位 m | `span-center>1 m` |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| deployed | 25 | 20.48 | 10.59 | 10.59 | right(25) | right(25) | 25/25 | 7.72 | 23/25 |
| s42_last | 50 | 34.16 | 9.96 | 9.96 | left(1), right(49) | left(1), right(49) | 50/50 | 7.72 | 44/50 |
| s1337_last | 52 | 34.16 | 9.96 | 9.96 | left(1), right(51) | left(1), right(51) | 52/52 | 7.45 | 46/52 |
| s2026_last | 53 | 34.16 | 9.98 | 9.98 | left(1), right(52) | left(1), right(52) | 53/53 | 7.82 | 46/53 |

补充：`span_m` 每帧都等于候选投影重叠（上表 `overlap==span_m` 全满）。
世界系几何匹配后实际中心折线可短于 `span_m`（长参考边铺 18 个站点、再按
重叠 keep 过滤；中位差约 2.3–2.7 m，约 87–92% 的 pair 帧短于 1 m 以上）。
这是短 pair 内部的次级截短，**不是**聚合 `17.9 → 10.0 m` 的原因；本诊断
不修改站点/配对阈值，仅作为下游需要面对的碎片化描述。

### 4.5 `evidence_off` 敏感性

| 模型 | 全 present span 中位 m | pair n | pair span 中位 m | centre n | centre span 中位 m | `centre->pair` | 同 pair 比值中位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deployed | 17.82 | 25 | 10.56 | 24 | 34.18 | — | — |
| s42_last | 9.98 | 53 | 9.96 | 1 | 40.71 | 23 | 1.052 |
| s1337_last | 9.96 | 53 | 9.95 | 2 | 29.74 | 24 | 1.054 |
| s2026_last | 10.05 | 53 | 9.99 | 1 | 40.71 | 23 | 1.051 |

方向一致：aggregate 下降由中心线 → pair 的 mode 转移驱动，同 mode pair
span 不塌缩，pair 限制边为短右边线。

### 4.6 marking 与像素描述（无像素 GT）

- `evidence_on` line mask 像素中位：deployed `5318`，候选
  `6488 / 6532 / 6755`。
- 含任意右侧白色标线候选的帧（全 69）：deployed `46/69`，候选均 `67/69`。
- 转移帧中 deployed 的右候选池为空或仅有 far-only 白碎片；候选新增的是
  带近场支持的白色右边线（kind 以 solid/white 为主，少量 dashed/thin）。
- 这些是提取后候选/掩码的描述统计；s51 没有像素级真值标注，不能据此
  断言新增边线在像素意义上为真阳性或假阳性。

## 5. 结论、边界与停止点

- 根因是**可解释的 mode 构成与几何截断**，而非候选把原有 pair 变短：
  候选（C1 `1.0000` 的 Round-2 `last`）在 s51 上增加了近场右侧白色边线，
  使原先只能走 34.18 m 单边 `centre_line_own_lane` 的帧变成 ~10 m 双边
  `pair`；pair 的 `span_m` 由左右重叠决定并被较短的右边线限制。
- 本诊断不改变任何安全/评估判据、阈值、模型权重、冻结预注册
  （含 `s57_async2v2_prereg.json`）、registry 或 Asset A/B 原始/curated
  数据；未采集、未训练、未 Round-4、未部署或实车/在线驾驶；不选择
  checkpoint，也不把本结果作为部署或晋级依据。
- 当前停在本提案收口点，待用户/Antigravity 审阅；后续方向（如进一步
  探究右边线检测/片段合并、s57 性能或排除域 schema）须另立版本化提案，
  不在本诊断中擅自修改生产阈值或模型。

## 6. 证据产物 SHA256

目录：`logs/experiments/native536_s51_span_rootcause/rootcause_20261217_170837/`

| 文件 | SHA256 |
| --- | --- |
| `evidence_manifest.json` | `7f9708bccbb395e8a1a087aaf786072bfd0990570f5eb1bf2e858af92edcbca0` |
| `report.md` | `4222ff35b6c0dd0810e8b38c337f8a7e882bbb8065cfa75eb86be5c4cd1c45de` |
| `summary.json` | `0c13a805e07b4c179f961f11a117db3be0673c87efb36c2cc0dcbe9a4b96b7c7` |
| `run_identity.json` | `63aa535286cacd3a18cbf665ab549634637f46b02cc5b162cef7bb0d576b6730` |

`run_identity.json` 记录诊断脚本与全部源模块 SHA256、4 个模型、`s51`
69 个逐文件与 trace 的 SHA256 及运行环境；`evidence_manifest.json` 记录
`report.md`、`summary.json`、`run_identity.json` 的字节大小与 SHA256。
