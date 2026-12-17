# 原生 536×403 主线只读诊断：s51_x236 下游转化与 s57 耗时/短停拆解（2026-12-17）

> 状态：**仅离线只读诊断，不改变任何安全/评估阈值、冻结预注册、模型权重、registry 或
> Asset A/B 数据**。`diagnostic_only=true`、`promotion_eligible=false`、
> `no_threshold_changes=true`、`human_line_signoff=false`。未连接游戏、未采集、未训练、
> 未 Round-4、未部署，也不构成人工 LINE 签认或部署依据。Asset A 仍为 `eval-only` 锁定，
> Asset B 仍为 `STOP-LOSS / NOT FOR TRAINING`（干净 208 帧归档不动）。

## 1. 任务与版本化实现

按 Antigravity 路径 3，一次性完成两项离线诊断：

1. 用 `logs/experiments/s51_x236_frames` 的 69 个移动帧，对 `deployed` 与三份冻结
   Round-2 `checkpoint_last.pt` 做生产配对链路与 `drivable` 证据对照，检验冻结 C1
   `1.0000` 路面恢复是否转化为下游可用感知车道；
2. 从四份冻结 `s57_async2v2_*` 遥测拆解逐帧耗时、规划耗时、控制速率与短停原因，
   定量区分分割/感知空洞、规划视界短停与控制速率瓶颈。

实现：`scripts/m5_native536_mainline_offline_diag.py`（提交 `3244f83`，工作区 SHA256
`8c7e2e4f81effa1f4dd9d56a0019ad29c62b859e113b0f39febbb02d520bfaf1`），对应纯单元测试
`tests/test_native536_mainline_offline_diag.py`（不加载权重、不导入分割模型栈、不连接游戏）。
诊断复用已提交的 `m5_native536_round2_diagnostics.py` 中的只读回放与 s57 基线拆解函数。

- 运行输出（本地产物，logs 下不入库）：
  `logs/experiments/native536_mainline_offline_diag/diag_20261217_160725/`
- 产物：`summary.json`、`run_identity.json`、`s51_report.md`、`s57_report.md`、
  `evidence_manifest.json`（逐文件 SHA256）。
- 全量离线验证：`pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`
  返回码 0：`5386 passed, 1 skipped`；`m5_offline_validate.py` 全部 PASS；技术债棘轮
  `OK - 没有新增债务`；文档索引检查 `OK`。提交前已按模块检查通过
  `scripts/check_commit_scope.py --last 1`。

## 2. 冻结输入与模型 SHA256（均已校验）

| 输入 | 路径 | SHA256 |
| --- | --- | --- |
| 冻结 Round-2 评估摘要 | `logs/experiments/native536_round2_3seed/eval_20261215_155243/summary.json` | `8a733f91ef5ce7f45b480d8731a7011033ca4ca2ff24b772609eed2dc2970cc6` |
| `s51_x236` 69 帧聚合 | `logs/experiments/s51_x236_frames/frame_d00001.npz` … `frame_d00069.npz` | `e29c0ff71c92db3df4d9707d1900df52aceba192af3d7e9fb7624e6af5618e31` |
| `s51` trace | `logs/stage16/s51_x236_frames_trace/track_trace.jsonl`（69 行） | `310455d49e9711ba2af27c8a4e20c223f9c7ca4666ad560d42b2f773548e2526` |
| `s57 off_r1`（75 帧） | `logs/stage16/s57_async2v2_off_r1` | `d706e954c43f3e657d87e7a9ae58ef26199bdac408d737302f21c133a1e7f4ab` |
| `s57 on_r1`（72 帧） | `logs/stage16/s57_async2v2_on_r1` | `11ddeb71308527fdcb89e813612e78867f297b0d0994e0b063b363dead688cca` |
| `s57 off_r2`（74 帧） | `logs/stage16/s57_async2v2_off_r2` | `66f5ac851fafc7e495127b65fe47c34dedff5c53123b0cba92143f9258b9b3b9` |
| `s57 on_r2`（74 帧） | `logs/stage16/s57_async2v2_on_r2` | `49144f25a2e3078cf56e58724dd0f237d27d7ba01855e6720c89c873aeaba9e9` |
| s57 旧基线参考 | `logs/experiments/shadow_fix/s57_offline_decomp.json` | `8ead9d77e5afb953540881a5bffbc1caf43d0dff35ea785eadcc251e86842a52` |
| `deployed` | `logs/m5_seg/seg_model/best.pt` | `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22` |
| `s42_last` | `logs/experiments/native536_round2_3seed/seed42/checkpoint_last.pt` | `8112a1b08fb18c17ced94b6f80f86abc42035c655ad68dd7bfc7f0b6eaf35125` |
| `s1337_last` | `logs/experiments/native536_round2_3seed/seed1337/checkpoint_last.pt` | `222444ec428cb2bbca03b58db09f9449e38a1c922f91e958bce531e698ae20fd` |
| `s2026_last` | `logs/experiments/native536_round2_3seed/seed2026/checkpoint_last.pt` | `020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e` |

所有源文件（诊断脚本、Round-2 诊断脚本、冻结评估脚本、`SemanticHead`/配对/参考/
occupancy/geometry 等模块及 `fsd_drive.py`/`fsd_stack.py`）SHA256 与 `s51` 69 个逐文件
SHA256 均见 `evidence_manifest.json`；运行环境、模型和输入路径见 `run_identity.json`。

## 3. s51_x236：C1 `1.0000` 的下游转化

### 3.1 冻结 C1/C4 事实（只读引用）

| 模型 | C1 帧 | C1 min | C1 mean | <0.6 帧 | ==1.0 帧 | C1 pass | C4 pass |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| deployed | 25 | 0.3833 | 0.4840 | 23 | 0 | false | — |
| s42_last | 25 | 1.0000 | 1.0000 | 0 | 25 | true | true |
| s1337_last | 25 | 1.0000 | 1.0000 | 0 | 25 | true | true |
| s2026_last | 25 | 1.0000 | 1.0000 | 0 | 25 | true | true |

C4 三对 `mean_a=mean_b=1.0`、`abs_diff=0.0`、`pass=true`；冻结 Round-2 仍为
`promotion_pass=false`，既有 C2/C3 失败结论不变。

### 3.2 生产配对链路（69 帧原始位姿回放）

主表为生产默认 `SemanticHead(enable_evidence=True)`；`evidence_off` 作为旧离线配对协议敏感性。
`frame_present` 表示 `pair_lane_markings` 返回了车道帧；`usable` 为 `lane_frame_usable`。
所有模型 `markings_present=69`（标线检测均存在），瓶颈在配对/门控而非标线缺失。

**evidence_on（主表）**

| 模型 | present | paired | two-sided | usable | span 中位 m | road px 中位 | line px 中位 | road_plane c1 检查/通过 | 未门控 present |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deployed | 59 | 50 | 25 | 59 | 17.93 | 66,143 | 5,318 | 58/47 | 1 |
| s42_last | 61 | 51 | 50 | 61 | 10.09 | 80,952 | 6,488 | 57/57 | 4 |
| s1337_last | 61 | 55 | 52 | 61 | 9.98 | 80,716 | 6,532 | 55/55 | 6 |
| s2026_last | 61 | 56 | 53 | 61 | 10.04 | 80,615 | 6,755 | 56/56 | 5 |

**evidence_off（敏感性）**

| 模型 | present | paired | two-sided | usable | span 中位 m | road px 中位 | line px 中位 | road_plane c1 检查/通过 | 未门控 present |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deployed | 58 | 49 | 25 | 58 | 17.82 | 66,143 | 5,064 | 57/47 | 1 |
| s42_last | 61 | 54 | 53 | 61 | 9.98 | 80,952 | 6,189 | 56/56 | 5 |
| s1337_last | 60 | 55 | 53 | 60 | 9.96 | 80,716 | 6,228 | 54/54 | 6 |
| s2026_last | 61 | 54 | 53 | 61 | 10.05 | 80,615 | 6,550 | 54/54 | 7 |

补充观察：

- 模式构成发生明显迁移：`evidence_on` 下 deployed 为 `pair 25 / centre_line_own_lane 25 /
  mirror_left 5 / mirror_right 4`；三个候选约为 `pair 50–53 / centre_line 0–3 /
  mirror_left 0–5 / mirror_right 5`。部署模型的长距离推断中心线车道几乎消失，候选主要产出
  短的双边 `pair` 碎片（span 中位由约 17.8–17.9 m 降至约 10.0 m）。
- 相对 deployed 的帧级翻转（`evidence_on`）：present +2/-0（三候选均）；paired
  +6/-5、+6/-1、+6/-0；two-sided +30/-5、+30/-3、+30/-2；usable 均 +2/-0（59 → 61）。
  `evidence_off` 下 usable +3/-0（s42/s2026）或 +3/-1（s1337），paired +8 并伴随 2–3 帧
  丢失；方向一致。
- **未门控/样本不足**：候选在 `road_plane_eval` 有 4–7 个 present 帧因实际观测中心样本
  `n=2`（少于闸门要求的 3 个观测样本）而 `checked=false`，不能用“100% 通过”覆盖；
  evidence_off 下为 5–7 个。候选所有已检查帧均通过路面闸门（road_plane 55–57/55–57、
  production_plane 54–56/54–56）；deployed 在 `production_plane` 为 53/58（road_plane 47/58），
  存在真实被拒帧。`production_plane` 与 `road_plane_eval` 的未门控清单略有差异（见 summary）。
- 像素面积：候选 road_px 中位约 80.6–81.0k vs deployed 66.1k，line_px 约 6.2–6.8k vs
  5.1–5.3k。**s51 没有像素级真值标注，面积增大只能作描述证据，不能当作像素精度或
  真阳性率提升，也不能据此替换权重。**
- `c1` 与 `c12`（road | line）在本回放的已检查帧上通过集合一致（`fail_to_pass` 为 0），
  见 `summary.json` 逐模型 `c1_vs_c12` 字段。

### 3.3 结论（s51）

1. 冻结 C1 的 `1.0000` 是真实的 C1 沥青占比恢复，但**只部分转化为下游可用感知车道**：
   `usable` 仅从 deployed 的 58–59/69 增至 60–61/69（+2～3 帧），paired 仅小幅增加
   （evidence_on 50→51–56），two-sided 翻倍（25→50–53）。
2. 候选产出从长距离中心线推断转向短距离双边配对，span 中位下降约 44%，下游必须面对
   **短碎片/更频繁重建**，不能把 C1 `1.0000` 读作“完整可用车道已恢复”。
3. 路面闸门的 `100%` 是**较小且变化的检查分母**：每个候选有 4–7 个 present 帧因中心观测
   样本不足未进入检查；此外 s51 无像素真值。这些事实都限制该结果不能作为部署或晋级依据。

## 4. s57_async2v2：逐帧耗时、规划耗时与停走拆解

四趟遥测共 295 帧，旧 `s57_offline_decomp.json` 交叉复算结果为 `matches_existing=true`、
无 mismatch。

### 4.1 耗时与控制节奏

| trip | 帧 | frame total 中位 ms | tick total 中位 ms | gap 中位 | ring 中位 | range 中位 | plan 中位 | wall 中位/p90/max ms | control interval 中位 s | cmd gap 中位 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| off_r1 | 75 | 395.8 | 322.5 | 64.2 | 114.5 | 199.8 | 10.2 | 343.7/413.2/456.5 | 0.515 | 0.516 |
| on_r1 | 72 | 350.9 | 263.4 | 85.3 | 119.0 | 108.8 | 45.0 | 284.8/342.6/394.4 | 0.516 | 0.485 |
| off_r2 | 74 | 405.0 | 335.6 | 67.8 | 110.4 | 195.4 | 9.6 | 358.4/403.8/473.4 | 0.515 | 0.531 |
| on_r2 | 74 | 334.7 | 248.6 | 90.5 | 110.1 | 108.3 | 20.8 | 269.4/317.0/354.5 | 0.516 | 0.515 |

`tick_ms.plan` 按 `plan_src`（全部帧中位 ms；括号为帧数）：

| trip | perception-curve | nav_round |
| --- | --- | --- |
| off_r1 | 10.1（71） | 31.95（4） |
| on_r1 | 41.85（58） | 52.80（14） |
| off_r2 | 9.00（67） | 35.30（7） |
| on_r2 | 19.45（68） | 41.05（6） |

- 四趟 `ctrl_rate_hz` 全为 `2.0`；主循环 `control_interval_s` 中位 0.515–0.516 s
  （最大 0.579 s），`cmd_gap_s` 中位 0.485–0.531 s（最大 0.609–0.688 s）。
- `tick_wall_ms` 最大 354.5–473.4 ms，**无任何帧超过 500 ms**；`budget_skips` 全为空
  （0 帧），`watchdog_braked` 全 false（0 帧）。
- 移动帧（`final_stop=false`）实际执行 substeps：off_r1 15/132（0.114）、on_r1 83/372
  （0.223）、off_r2 28/204（0.137）、on_r2 54/276（0.196）；即标称 15 Hz 子步只有 11%–22%
  在移动帧执行。所有 `final_stop` 帧执行 0 个子步、shortfall=8，跳过原因均为
  `control_not_eligible`（59/26/49/40 帧）。
- `on` 臂的 `perception-curve` 规划中位比 `off` 臂高（r1 10.1→41.85 ms，r2 9.00→19.45 ms），
  同时 `range` 中位由约 195–200 ms 降至约 108–109 ms、tick total 下降；两臂是不同运行轨迹，
  仅作同协议 2×2 观察，不做因果归因。

### 4.2 最终停车帧的互斥原因分类（`final_stop`，共 174 帧）

分类规则：`source=refused_short_stop` 归入 `planning_horizon_short_stop`；
`reason=no drivable path` 且 `lane_drivable.reason` 为 `centre off observed pavement` /
`not enough observed samples` 归入 `perception_pavement_gate_void`；否则无路径且配对缺失/
未配对归入 `perception_lane_pair_absent`；`planned vehicle body crosses lane boundary` 归入
`hard_rule_planned_body_cross`。

| trip | final_stop | lane pair absent | pavement gate void | planning horizon short stop | body cross |
| --- | ---: | ---: | ---: | ---: | ---: |
| off_r1 | 59 | 47 | 8 | 0 | 4 |
| on_r1 | 26 | 0 | 25 | 1 | 0 |
| off_r2 | 49 | 0 | 48 | 1 | 0 |
| on_r2 | 40 | 0 | 38 | 2 | 0 |
| **合计** | **174** | **47（27.0%）** | **119（68.4%）** | **4（2.3%）** | **4（2.3%）** |

- 166/174（95.4%）的 `final_stop` 帧为 `no drivable path`，全部落在 lane pair absent（47）
  与 pavement gate void（119）两类；不存在落入 `control_not_eligible` 或其他控制失败的
  停车原因。
- 两个可区分机制：off_r1 以未配对/配对缺失为主（47 帧），on/off_r2 及 on_r2 以有车道但
  `lane_drivable` 路面观测闸门撤销为主（25/48/38 帧）。
- 物理低速/静止区间（仅作诊断的报告切分：`speed <= 0.5 m/s`，不是控制/评估阈值）：
  63/75（84.0%）、36/72（50.0%）、51/74（68.9%）、44/74（59.5%）；合计 194/295 帧。
  长停区间包括 off_r1 frames 12–61（26.19 s，配对缺失/边界规则）与 65–74（4.87 s，
  gate void）；on_r1 54–71（9.04 s，gate void）；off_r2 29–73（23.47 s，gate void）；
  on_r2 39–73（18.09 s，gate void）。

### 4.3 规划视界短停（`refused_short_stop`，共 4 帧）

| trip/frame | t s | v m/s | remaining arc m | required stop m | deficit m | max stoppable m/s | lane span m | paired | drivable frac/reason | plan src | tick total/plan ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| on_r1 18 | 10.465 | 5.681 | 8.393 | 8.943 | 0.550 | 5.468 | 4.51 | 1 | 1.000/— | perception-curve | 256.0/34.9 |
| off_r2 22 | 12.952 | 5.381 | 5.381 | 8.175 | 2.794 | 4.142 | 5.00 | 1 | 1.000/— | perception-curve | 375.8/34.2 |
| on_r2 18 | 10.416 | 6.015 | 7.958 | 9.841 | 1.883 | 5.294 | 3.98 | 1 | 1.000/— | perception-curve | 286.2/47.2 |
| on_r2 37 | 20.948 | 5.917 | 8.008 | 9.573 | 1.565 | 5.314 | 5.52 | 1 | 0.500/centre off observed pavement | perception-curve | 260.1/23.6 |

- 4 帧总占比仅 2.3%，全部速度 5.38–6.02 m/s，剩余路径 5.38–8.39 m 小于停车模型所需
  8.18–9.84 m（deficit 0.55–2.79 m），且对应车道 span 仅 3.98–5.52 m；on_r2 第 37 帧同时
  处于 `path hold (creep)` 且路面闸门 frac=0.5。
- 事件后果：on_r1 第 18 帧和 on_r2 第 18 帧随后出现短暂低速（约 20–21 / 20–22 帧）并恢复
  行驶；off_r2 第 22 帧和 on_r2 第 37 帧随后进入长时间 no-drivable-path 静止区间
  （off_r2 23.47 s、on_r2 18.09 s，且后段均为 gate void）。因此短路径只是少量独立事件，
  不是长停的主要原因。

### 4.4 综合判定（s57）

- **主因是分割/感知空洞（两类合计 166/174 = 95.4% 的停车命令帧）**：
  off_r1 主要是标线配对缺失/未配对（lane pair absent 47）；其余三趟主要是有车道后
  路面观测闸门无法确认中心在已观测可行驶路面上（gate void 119，占全部停帧 68.4%）。
- **规划视界短停是独立的小分支（4 帧，2.3%）**：短车道 span（3.98–5.52 m）导致
  remaining arc 不足，在 5.4–6.0 m/s 速度下触发 `refused_short_stop`；其中 2 次随后
  转为长时间 gate void 停走，2 次短暂减速后恢复。
- **控制速率瓶颈可定量观测但不是遥测归因的停车触发原因**：2 Hz 主 tick、移动帧仅
  11%–22% 的标称 15 Hz 子步执行、cmd gap 中位约 0.5 s；但无 tick wall >500 ms、无
  budget skip、无 watchdog 制动，所有 `final_stop` 决策都带明确 perception/short-stop/
  hard-rule 来源。控制速率/子步不足是规划耗时与停走状态的结果约束，不能用它替代上述
  感知空洞与视界短停来归因。

## 5. 影响、边界与停止点

- 两项诊断均为**只读结论**：未修改 `C1–C4` 判据、任何安全/驾驶阈值、资产权重、冻结
  预注册、`exclusion_registry_v6.json`、Asset A/B 数据或 `s57_async2v2_prereg.json`；
  未采集、未训练、未 Round-4、未部署、未实车/在线驾驶。
- 结论直接提交用户与 Antigravity 审阅；不据此自动进入模型选择、改门槛、扩采或新预注册
  冻结。当前仍停在 Asset B 支线收口的状态，待审阅后再决定是否另立版本化提案。

## 6. 证据产物 SHA256

目录：`logs/experiments/native536_mainline_offline_diag/diag_20261217_160725/`

| 文件 | SHA256 |
| --- | --- |
| `evidence_manifest.json` | `d785d9e7362a03e141780cddeb9c2884cb8b52e15d3072adfc28a75486683250` |
| `summary.json` | `9b0f1360f105b2823a6b015cd2b6da6c22a54f20101c851e6e2e2eacaf5734ec` |
| `run_identity.json` | `c431dc66a4b353e7851f6acaeeda50b96aec0942f6efc8919f694dad18a4d1e2` |
| `s51_report.md` | `17db0f7bfda72a95e027b8b608c890f35b596cb504e28af0ac40f62f88d3a616` |
| `s57_report.md` | `ec34b93ea7c31efe14f0e6314df5fdf48875b953faf8f7ba4f22c761befeacf8` |

`evidence_manifest.json` 内含版本化诊断脚本、所有源模块、4 个模型、`s51` 69 个逐文件、
trace、4 份 s57 遥测与 s57 参考文件的完整 SHA256，以及上述产物的字节大小与 SHA256。
