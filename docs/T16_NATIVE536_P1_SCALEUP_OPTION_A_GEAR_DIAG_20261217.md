# T16 Native536 P1 Scaleup Option A — Johnson Valley `gear R/N` 只读诊断（2026-12-17）

> 状态：按 Antigravity 推荐的路径 1 做只读实机诊断，**未发现应修改预筛/采集
> 脚本的探针复位或方向缺陷**；根因是 BeamNG 内置 AI 在
> `drive_in_lane=true` + `span` 下对 Johnson Valley 这 4 条双向标线沙漠路
> 找不到合法 SCC 目标边，AI 自行 `disabled`。因此 0/8 失败结论不变，仍按
> fail-closed 停在新预注册冻结前；未改代码/冻结脚本/registry、未采集、未训练、
> 未 Round-4、未部署。以下均为只读诊断，不构成人工 LINE 签认
> （`human_line_signoff=false`）。

## 1. 诊断触发与范围

前一阶段 Option A（复用干净 Asset B 208 帧，仅补一条非 Italy 低光路线）在 v6
registry 上完成全部非 Italy 几何合格道路的 prescreen-v2 三段只读预筛，8/8
候选均未通过全部硬门；Antigravity 复核建议（路径 1）只针对 `johnson_valley`
其余 4 条 `road0` 正常的双向标线路（`39899`、`39904`、`39897`、`39828`）
排查 `start` 挂 `R`、`mid/end` 卡 `N` 是否属于探针挂挡/复位或
`start_direction` 交互缺陷。

- 只读数据/报告来源：
  `logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/`
- 本次新增只读诊断目录（全部在 `logs/`，未写入数据集帧）：
  `logs/experiments/native536_p1/gear_diag_20261217/`
- 诊断对象：仅上述 4 条 Johnson Valley 候选路，使用既有锁定 `start`/
  `drive_in_lane=true` 契约；所有尝试均为只读，未保存 RGB/annotation/训练帧。

## 2. 诊断结论（根因）

**根因不是档位复位或方向缺陷，而是 BeamNG AI 自身在合法车道图上的路径目标
生成失败。**

1. 在强制顺序
   `drive_in_lane(True)` → `set_speed(8.0, mode="limit")` → `set_mode("span")`
   下，AI 在 `stateChanged()` 后的第一次更新里初始化 `span` 路线：调用
   `getMapEdges()`，其内部先取 `currentSCC = mapData:scc(wpFore)`，
   再只收集两端都位于该强连通分量（SCC）内的边；当 `keySetLen == 0` 时返回
   `nil`，`ai.lua` 调用
   `warningAIDisabled("No available target with selected characteristics")`，
   并将 `M.mode = 'disabled'`。AI 随即不再输出油门/转向。
2. 车辆在此之后停在 `R`/`N` 并非探针复位缺陷：`_stop_ai_and_hold()` 在
   arcade 模式下以刹车/驻车制动停住车辆时，车辆可能处于 `R` 挡（这是既有
   `gearbox.py` 记录的 arcade R 锁存现象）；AI 被自身 `disabled` 后不会再把
   档位挂到 `D`，于是记录到 `start` 的 `R` 与 `mid/end` 的 `N`。即使强制切到
   realistic 并将档位钉在 `D`（`forward_gear_input()`），在
   `drive_in_lane=true` + `span` 下车辆也只以约 `1.96 m/s` 怠速蠕行，AI 仍
   未输出行驶油门，证明档位不是阻断原因。
3. **把 `drive_in_lane(True)` 挪到 `set_mode("span")` 之后再调用会“能开动”，
   但不是合规修复**：实测此时 `ai.mode=span` 且以约 `6.94 m/s` 行驶，但轨迹
   与 `drive_in_lane=False` 版本逐点几乎一致（同样 8 s 约 `47.6 m`，位置差
   <0.1 m）；因为 `span` 的目标边字典已经按 `driveInLaneFlag=false` 建好，
   后续再置 true 不会重建本段合法车道目标图，不能视为 `drive_in_lane=true`
   契约通过，已作为反例拒绝。

## 3. 实机证据摘要

所有诊断均用 `--runtime tech`、`etk800`、低光环境
`19:30 / sunny_evening / headlights=2 / quality_mode=lowlight` 的只读实机会话
（仅 `gear_diag6.py` 用于四路复核，沿用同配置）。

| 诊断脚本 | 关键观察 |
| --- | --- |
| `gear_diag.py` | 39899 start 原始顺序：`before_ai` 读回 `gear=R`、`arcade`；`set_mode("span")` 后 AI 不驱动，轮询落到 `N`，8 s 内位移 0；随后 `forward_gear_input` 钉 realistic `D` 时 `drive_in_lane=true` 只有约 `1.96 m/s` 蠕行 |
| `gear_diag2.log` | 39899 start：`arcade lane=false` 8 s 位移 `51.90 m`（约 7 m/s）；`arcade lane=true` 位移 `0.00 m` 且停在 `N`；`realistic lane=false` `57.32 m`；`realistic lane=true` 仅 `17.04 m`（蠕行约 1.96 m/s） |
| `gear_diag3.log` | 39899 start 在 `lane=true` 下，中心线/右偏 2 m/左偏 2 m 全部约 `15.2–15.5 m / 8 s`、约 `1.96 m/s`；`lane=false` `47.57 m / 8 s`；`late_lane`（`set_mode` 后再 `drive_in_lane(True)`）也是 `47.57 m` 且轨迹与 `lane=false` 一致；39913 同样出现 `lane=true` 蠕行 `15.18 m` vs `lane=false` `28.0 m`（该路段后续停车属另一因素） |
| `gear_diag4.log` | 在 39899 start 直接读 `ai.mode`：`lane=true` + 规定顺序时 `right_after_set` 即为 `disabled`，1 s/4 s 后仍 `disabled` 且无 `route`；`lane=false` 或 `lane=true late` 均保持 `span` 并可驱动 |
| `gear_diag5.log` | 通过临时 Lua `guihooks.message` 只读 spy 捕获到唯一 AI 警告：`No available target with selected characteristics`；同一时刻 `ai.mode=disabled` |
| `gear_diag6.log` / `diag6_results.json` | 4 条双向路 × 3 段（start/mid/end，`+1`）+ 每路 `-1` 起点反向，共 **16/16** 次均 `ai_mode=disabled`、捕获同一警告；`gear` 为 `N` 或 `R`，1 s 位移 0.02–1.03 m（仅锁存 R 时滑移） |

`gear_diag6` 逐路结果：

| road_id | 检查段数（含 start reverse） | `ai.mode` | 捕获警告 |
| --- | ---: | --- | --- |
| `39899` | 4 | 全部 `disabled` | 全部 `No available target with selected characteristics` |
| `39904` | 4 | 全部 `disabled` | 同上 |
| `39897` | 4 | 全部 `disabled` | 同上 |
| `39828` | 4 | 全部 `disabled` | 同上 |

## 4. 架构判定与为什么不做脚本修改

- BeamNG 源码证据（本机 Tech 0.38.5.0）：
  - `lua/vehicle/ai.lua` 的 `span` 模式首次规划调用
    `getMapEdges(M.cutOffDrivability or 0, wpFore)`；`driveInLaneFlag=true`
    时 `getMapEdges` 仅接受 `currentSCC` 内边，`keySetLen == 0` 返回空；
  - 随后 `warningAIDisabled("No available target with selected characteristics")`
    直接把 AI `mode` 置 `disabled`；
  - `lua/common/graphpath.lua` 的 `Graphpath:scc(v)` 返回从 `v` 可达的强连通
    分量；Johnson Valley 这 4 条路的候选起点/方向在合法车道有向图中均没有
    可用的 SCC 目标边。
- 这是**路网/游戏 AI 车道图限制**，不是探针 `teleport` 后档位复位或
  `start_direction` 逻辑缺陷；在保持既有 `drive_in_lane=true`（有标线双向
  路段强制）与 `span` 契约不变的前提下，脚本侧没有合法规避方式。
- 改脚本把 `drive_in_lane(true)` 放到 `set_mode("span")` 之后会绕过合法车道
  目标图（轨迹与 `lane=false` 等价），属于放水/伪满足契约，明确拒绝。
- 因此不修改 `scripts/m5_native536_p1_scaleup_prescreen_v2.py`、护栏、采集器、
  导出器或 registry；既有 0/8 证据与 v6 状态保持不变。

## 5. 对 0/8 结论的影响与停止点

- Option A 的非 Italy 几何合格候选合计 8 条：
  - `industrial 30384`、`small_island 27773`、`jungle_rock_island 49504`、
    `johnson_valley 39913`：既有硬门失败（见 T16 预筛文档）；
  - `johnson_valley 39899/39904/39897/39828`：本文确认在
    `drive_in_lane=true` 下 BeamNG AI 无合法 SCC 目标边，AI 立即
    `disabled`，无法进入合规行驶/三段采样。
- 因此 **v6 非 Italy 无可用候选**（0/8），按 fail-closed 停在**新预注册
  冻结前**：`reserved_targets.status=not_configured`，无新预注册冻结、无
  采集/训练/Round-4/部署/实车或在线驾驶；旧冻结脚本、旧 registry 与
  Asset A/B 原始/curated 数据字节未改。

## 6. 只读诊断产物与 SHA256

目录：`logs/experiments/native536_p1/gear_diag_20261217/`

| 文件 | SHA256 |
| --- | --- |
| `gear_diag.py` | `0011b5867523275284e10e38b6b21fc2076eeca66dfe87c893c67cb115faebf7` |
| `gear_diag.log` | `0e93395ac65a80b8494618bbcba464bd91cd69a3611e3f427c62be10e58a1f57` |
| `gear_diag2.py` | `0efb05e1d0443e6a4b7d696505e39fe7a3c6fb2222cad492ca436d41f8d48498` |
| `gear_diag2.log` | `997c49d2732e31bad5f867426bb48be435cc1835638624b21cec170dfd7bc3db` |
| `gear_diag3.py` | `9edbea3d1e4085a3a745e7741d864ade9d9f0e9082106dcd6d861a4c3516e648` |
| `gear_diag3.log` | `6d04d66dd8cdb5f4b9b75062bb3f6b9ec36fb4fb4aa73f0389eb9c797ff2efc2` |
| `gear_diag4.py` | `3a1f8505f75190a3399e83bc12f24724493aabae51f384fdaa22ce7ebc54951c` |
| `gear_diag4.log` | `601c895a261efed9585a200562e43a97a3a16ab4dba5ff938b074188a9dfc277` |
| `gear_diag5.py` | `450328c83d363423575df02603995198583540dcd2aee72f469fb81a7088f63f` |
| `gear_diag5.log` | `3145485d7cd8369a426a85561a29f285801a1f04f215dc8295f189cf92456657` |
| `gear_diag6.py` | `a82a664ea85c6d5ab60c3469f92189c56c2e494a897aea9197bf6031d4345473` |
| `gear_diag6.log` | `0696417dbd8fa2b282f0326af62438aa17294347d83ce6a32e2acfc7a4e96858` |
| `diag6_results.json` | `fbafe8f22ce2ca338031b71b70ba045a44852ae6a51a7d18840698554b2ea381` |
| `diagnosis_summary.json` | `bcbd123b9fa2edd4e8a055cda6f92fd4aa181d3c6a5d159547d37a6b6af1c56c` |

前置冻结输入/脚本哈希继续沿用
`docs/T16_NATIVE536_P1_SCALEUP_OPTION_A_PRESCREEN_20261217.md`；本次不修改
其中任何脚本或 registry。

## 7. 下一步

按 Antigravity 复核时的三条零放宽路径，路径 1 已得出“路网/游戏 AI 车道图
限制、非探针缺陷”的结论；请用户/Antigravity 在以下方向中决定：

1. 接受 0/8 事实，直接收口 Asset B 支线（路径 3：保留 Asset A eval-only
   与 Asset B STOP-LOSS 归档，转向 `s51_x236`、`s57` 等主线离线诊断）；
2. 若坚持建多图 Asset B，另行审阅排除域规则拆分提案（路径 2），不在地图
   规则未审阅前放宽 `drive_in_lane=true` 或 500 m/零 `road_id` 防泄漏红线；
3. 若拟使用其他地图或改变有标线路线驱动契约，先另立预注册修订并送审，
   不在本诊断中擅自变更路线/门槛。
