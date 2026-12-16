# T16 原生 536×403 P1 Pilot-2 预注册修订 1（2026-12-16）

> 状态：**Pilot-2 正式采集前修订并冻结**。本修订只修正锁定起点与
> 采集输出路径，继承原预注册的全部阈值、守卫、审计口径与边界声明，
> 不放宽任何门、不改目标道路/分层/天气/车灯/帧数，不授权放量/训练/
> Round-4/部署/资产冻结。原预注册
> `docs/T16_NATIVE536_P1_PILOT2_PREREG_20261216.md`
> （SHA256 `b51db713a5a5e44dcc98857ab2225f94063d7726c075254156d8a67ce1fbd009`）
> 字节不改，保留为历史记录。

## 1. 修订原因（失败证据如实归档）

按原预注册执行首个 Pilot-2 预检 run：map=`industrial`，目标
`A_lowlight_dawn_night`（road 30348，原锁定起点 6363/+1）。采集保存
8/8 帧，但：
- frame 0 `road_id_live=30348`；frame 1–2 `road_id_live=30151`；
  frame 3–7 `road_id_live=30205`，`route_road_id_ok=false`；
- 仅 1/8 帧 `eligible`，`driving_state_issues=[]`、warmup 29.49 m、
  车灯 off/on 增量验证通过，但路线驶离目标 road_id，审计必然
  `route_road_id_ok=false` 且阻塞格不可得。
- 失败输出原样保留在
  `logs/experiments/native536_p1/pilot2_20261216/industrial/`，未纳入
  正式 Pilot-2 统计，未删除/改写；不得作为可用资产帧。

根因：BeamNG AI `span` 模式首次目标边随机，在路口可能驶入支路；
原 prescreen drive gate 只校验 warmup/位移，未校验行驶中 `road_id`
保持在目标道路；原锁定起点距分支路口过近（industrial 30348 起点前方
43.6 m 处即有 30151/30205 分支节点，collector 约 94 m 轨迹必经过）。
修复：
- commit `8bb7b13`：prescreen 新增行驶阶段 `road_id_live` 采样与
  `drive:route_road_id_mismatch` 硬门；
- 重跑只读 prescreen v2（5 目标仍全部硬门通过、`route_road_id_ok=true`、
  跨目标校验通过、目检通过），仅把锁定起点移动到同一 target road 上
  前方至少 126 m（industrial）/ 319 m（hirochi）/ 780 m（jungle 49500）
  无分支路段；目标 road_id、asset、stratum、TOD、weather、headlights、
  frames 均不变。

## 2. 修订后的冻结输入

- 预筛最终选择报告 v2：
  `logs/experiments/native536_p1/prescreen_20261215/final_selection_v2.json`
  SHA256 `eb92506e0adad427fc03ad8ec2fe0cc479fca800329d6b50a20326fc4c7c65ff`。
- 合并前验证报告 v2：
  `logs/experiments/native536_p1/prescreen_20261215/final_verify_v2/probes_report.json`
  SHA256 `7db4f0e7dcfe55343ee08e453d4a4a7f5aa4fd01a2625059134453a27fcc0a2f`。
- 目检 JSON v2（仅代理只读目检，不构成人工 LINE 签认）：
  `logs/experiments/native536_p1/prescreen_20261215/final_visual_review_v2.json`
  SHA256 `9f43d1f26e88341b732d9f927678c5c241bd9cf4bc2e86dca927c2c8f5a0c83f`。
- 预筛脚本（含 road_id 硬门）：
  `scripts/m5_native536_p1_prescreen.py`
  SHA256 `e8c3d9d2ab20414302f2d99333a1800be73a8a0bb57d995d4e81892a9bb8b3e3`。
- 预留目标规格 v2b：
  `logs/experiments/native536_p1/reserved_targets_v2b.json`
  SHA256 `140abb4ab592cd5eb62584bc4349a031fd3faeafdd97447ff70dc786aa1ee083`。
- 全局排斥登记 v2b（同 10 集合 13,665 帧记录；reserved locked/validation
  passed；新增锁定起点与 prescreen v2 SHA）：
  `logs/experiments/native536_p1/exclusion_registry_v2b.json`
  SHA256 `9c0d84265f56c44785a77d1fd65394fe795f8a60a946296a637dde27caafa183`
  （sidecar `.sha256`）。
- 采集器与审计器 SHA 同原预注册，未改动：
  `scripts/m5_native536_p1_pilot_collect_v2.py`
  `c11f9d876c7ce3ec9d783111d442d7a5bae03033cbb763e36d1c741e8469c930`；
  `scripts/m5_native536_p1_pilot_audit.py`
  `f04b0e5238426a98a12d7e77d44c26b613b62c3b7b84e9a7eaa93eb75da62d82`；
  registry builder
  `scripts/m5_native536_p1_exclusion_registry.py`
  `dd083be3ea609d3159791808cbf4cf89ce44231ae7399c34d8cc4d1e75cd2841`。

### 2.1 锁定起点变更表（其余字段同原预注册）

| target id | map | road_id | 原 start | 新 start (node/dir) | 新起点 xy | 说明 |
| --- | --- | ---: | --- | --- | --- | --- |
| `A_lowlight_dawn_night` | industrial | 30348 | 6363 / +1 | **6355 / +1** | (-139.766, -261.047) | 前方 126.4 m 无其他道路节点 <5 m |
| `A_day_clear_concrete` | hirochi_raceway | 23155 | 1184 / +1 | **1113 / +1** | (-375.793, 195.243) | 前方 319.3 m 无其他道路节点 <5 m |
| `A_right_dirt_shoulder` | small_island | 27782 | 353 / +1 | 353 / +1（不变） | (-337.08, -1.629) | 前方 283.5 m 无分支 |
| `A_dappled_tree_shadow` | jungle_rock_island | 49514 | 3371 / +1 | 3371 / +1（不变） | (231.827, 730.16) | 前方 1161.5 m 无分支 |
| `B_dark_lowlight_train` | jungle_rock_island | 49500 | 14873 / +1 | **14903 / +1** | (-16.26, -685.566) | 前方 780.6 m 无其他道路节点 <5 m |

### 2.2 prescreen v2 冻结证据摘要

| target id | route_road_id_ok | road_frac | road_luma_p50 | bg_luma_p50 | line_px | warmup m | 两步位移 m | 车灯增量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `A_lowlight_dawn_night` | true | 0.371259 | 32.886 | 8.275 | 991 | 31.39 | 8.90, 9.13 | 23.886 |
| `A_day_clear_concrete` | true | 0.422586 | 130.213 | 166.760 | 2148 | 34.32 | 9.08, 9.01 | — |
| `A_right_dirt_shoulder` | true | 0.320641 | 158.740 | 166.646 | 0 | 46.06 | 8.77, 8.90 | — |
| `A_dappled_tree_shadow` | true | 0.349561 | 153.996 | 49.532 | 0 | 44.51 | 8.86, 8.86 | — |
| `B_dark_lowlight_train` | true | 0.348501 | 24.185 | 0.000 | 1576 | 39.74 | 8.68, 9.02 | 21.886 |

## 3. 修订后的逐图 plan 与输出路径

4 份 plan 仍各锁定 `exclusion_registry_v2b.json` 的 SHA
`9c0d8426…afa183`，每图一进程顺序执行；cell 定义、帧数、TOD/
weather/headlights/quality_mode/non_blocking 与原预注册 7 格/48 帧完全
相同。

| run / map | plan 路径 | SHA256 |
| --- | --- | --- |
| `industrial` | `logs/experiments/native536_p1/pilot2b_plan_industrial.json` | `ea15cfe2721421c8eb1abeb1c540127786b202b40840fd60a3e5a9fdbbc5dd27` |
| `hirochi_raceway` | `logs/experiments/native536_p1/pilot2b_plan_hirochi_raceway.json` | `f3316bcadec6301876206d20961767c1e22e83fe6ef2549dba028e2e48b87387` |
| `small_island` | `logs/experiments/native536_p1/pilot2b_plan_small_island.json` | `19fadbdc5b4294cbc767f3b581629e72ef9ac6175a850696eaff6c3eb79e55d3` |
| `jungle_rock_island` | `logs/experiments/native536_p1/pilot2b_plan_jungle_rock_island.json` | `a2276b2ace3a6a8af88a7226880b00c6dd1a8dc6ec23439cf0aae39915fae554` |

正式采集输出固定写入
`logs/experiments/native536_p1/pilot2_20261216_v2/<map>/`（目录已存在即
拒绝运行；不覆盖原失败预检目录 `pilot2_20261216/`）。审计输出固定写入
`logs/experiments/native536_p1/pilot2_audit_20261216_v2/`，命令同原预注册
但 `--pilot-dir`/`--plan` 替换为上述 v2 目录与 `pilot2b_plan_*.json`，
`--registry` 替换为 `exclusion_registry_v2b.json`。

## 4. 继承条款

原预注册 §3（环境/车灯/front_main 相机/冻结真值质量阈值/驱动与起步
守卫）、§4（审计口径、验收、止损）与 §5（边界声明）全部继续有效，
不放宽任何阈值或上限；L2 两格仍为非阻塞诊断；任何阻塞格不达标按
止损报告，不补采、不换路、不挑 seed、不把失败帧计入可用帧。
