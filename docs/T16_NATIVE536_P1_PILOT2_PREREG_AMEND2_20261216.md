# T16 原生 536×403 P1 Pilot-2 预注册修订 2（2026-12-16）

> 状态：**Pilot-2 正式采集前修订并冻结**。本修订只修正锁定路线/起点
> 及输出路径，继承原预注册与修订 1 的全部阈值、守卫、审计口径与边界
> 声明，不放宽任何门、不改分层/TOD/天气/车灯/帧数，不授权放量/训练/
> Round-4/部署/资产冻结。原预注册
> `docs/T16_NATIVE536_P1_PILOT2_PREREG_20261216.md`
> （SHA256 `b51db713a5a5e44dcc98857ab2225f94063d7726c075254156d8a67ce1fbd009`）
> 与修订 1
> `docs/T16_NATIVE536_P1_PILOT2_PREREG_AMEND1_20261216.md`
> （SHA256 `10a572e6959257d40a976b2e8f946a38f0a8971a461c73d22a04bd74f5c32336`）
> 字节不改，保留为历史记录。

## 1. 修订原因（失败证据如实归档）

1. **修订 1 起点 industrial 30348 / 6355,+1 采集预检 fail-closed**：
   `logs/experiments/native536_p1/pilot2_20261216_v2/industrial/`
   保存 0 帧，cell 状态 `pose_probe_failed`；环境/车灯/驱动读回正常
   （warmup 28.96 m、gear D、车灯增量 23.886），但 `_pose_probe`
   返回 `ok=false, road_frac=0.3748, line_px=0, line_px_all=718,
   line_x=null`，即标线全部位于画面右侧，左半幅无可用标线；输出保持
   字节不改，未纳入正式 Pilot-2。
2. **只读预筛 v3 在 industrial 30348 / 6344,-1 仍不稳定**：
   `logs/experiments/native536_p1/prescreen_20261215/final_verify_v3_parts/industrial/probes_report.json`
   显示 `route_road_ok=false`：step 0–18 位于 30348，step 19–30 驶入
   30104；warmup 仅 10.67 m、无 ≥8 m 两步位移，gates 含
   `drive:route_road_id_mismatch`。只读 AI 图诊断（`mapData.graph` 快照
   4608 条有向邻接/2304 个无向边，`span` 随机目标边）表明该起点存在
   22/4608 个风险目标：20 条前向短路径目标（距起点约 7–86 m，提前
   `route done` 后重规划可能折返/驶入路口）与 2 条 `target==source`
   特殊回退（targetLink 位于车后，触发 U-turn）。该起点不得继续作为
   正式锁定起点。
3. **只读候选 industrial 30120 / 2657,+1**：低光 prescreen 指标与路线
   通过（road_frac 0.4097、line_px 1459、车灯增量 22.886、route_ok
   true），但两次诊断 `_pose_probe` 均 `ok=false, line_px=0,
   line_px_all=510/1670`（标线在右侧），不能通过采集器 pose 门；
   30120 其他安全起点同样出现右侧标线，故放弃。
4. **最终 industrial 低光替换目标 30346 / 6547,+1**（road_id 由 30348
   改为 30346，同为 industrial 官方新图既有 road_id；几何发现为
   `geometry_ok`，折线长 872.957 m）：
   - 只读 prescreen `test_ind_30346_6547_out`：gates 全通过
     `[]`，route_road_id_ok=true（全部读回 30346），warmup 30.01 m，
     两步位移 8.63/8.88 m，road_frac 0.360408，road_luma_p50 35.886，
     bg_luma_p50 4.286，line_px 0，off/on 车灯路面亮度增量 29.701。
   - `_pose_probe`：`ok=true, road_frac=0.3644, line_px=0,
     line_px_all=0`（无标线铺装路允许项通过）。
   - AI 图模拟：非特殊目标全部首跳沿 30346 前进；115 m 内无目标道路
     切换；无 `target==source` U-turn（targetLink 位于前方 30346）；
     仅 4/4608 条前向短路径条目（目标节点 DR324_18/DR324_19，分别为
     源点前 66.9/91.5 m，重复计 2）且源点距起点约 14.1 m；其余
     4604/4608 条目稳定保持在 30346，不再有 30348 起点的 U-turn 或
     路口折返风险。
   - 目检：夜景暗天空/暗灌木背景 + 车灯照亮的铺装沥青路面（有裂纹、
     无施划中线）；属于提案 §3.1 低光/暗背景层的暗背景低光铺装路段，
     且资产 B 的 49500 低光格仍保留低光有线帧。代理只读目检记录见
     `final_visual_review_v4.json`（不构成人工 LINE 签认）。
5. **jungle_rock_island 49500 起点由修订 1 的 14903,+1 改为 14623,-1**
   （road_id 49500 不变）：采集器 pose 诊断显示 14903,+1 为
   `ok=false, road_frac=0.3616, line_px=0, line_px_all=1578`（标线在
   右侧）；14623,-1 为 `ok=true, road_frac=0.3895, line_px=680,
   line_px_all=680, line_x=0.325`（左半幅可见标线）。
6. **v4 只读预筛瞬态与归档**：首次 v4 jungle 进程在 dappled 格出现瞬态
   初始倒档（`gear=R`、warmup 6.39 m、无位移），按门 fail-closed，原始
   分报告保留于
   `prescreen_20261215/final_verify_v4_parts/jungle_rock_island/`，
   对应部分合并报告保留于
   `prescreen_20261215/final_verify_v4_partial_gearR/`，未删除/改写；
   随后全新进程重跑将同一 spec/起点重测通过（gear D、warmup 46.63 m、
   位移 8.74/8.86 m），分报告存于
   `final_verify_v4_parts/jungle_rock_island_rerun1/`，正式合并 v4 采用
   该通过分报告。此均为只读预筛诊断，不是 Pilot-2 正式采集，不涉及
   Pilot-2 补采或挑 seed。

## 2. 修订后的冻结输入

- 合并前逐图预筛报告 v4：
  `logs/experiments/native536_p1/prescreen_20261215/final_verify_v4/probes_report.json`
  SHA256 `5694e9dbeba37520fc5e27cbccb6578624d0ae4111dd334146f41844ec825a21`。
- 目检 JSON v4（仅代理只读目检）：
  `logs/experiments/native536_p1/prescreen_20261215/final_visual_review_v4.json`
  SHA256 `22a2b61f98b2893c538ba4174ea7609253607c4ac6db3fce2534d289f7b662ef`。
- 最终预筛选择报告 v4（5 目标全部 selected、硬门通过、跨目标校验
  `passed=true`）：
  `logs/experiments/native536_p1/prescreen_20261215/final_selection_v4.json`
  SHA256 `b7c2dab5e45fe5dad6d3ecc92fc9f6fffe5c7f6bd4d77ca393f66f15ab82bcd5`。
- 预留目标规格 v2c：
  `logs/experiments/native536_p1/reserved_targets_v2c.json`
  SHA256 `ec46ba8a8c8efff26f05aa39b42b2e74a39761681a3455cb33cd0b34d1ae5b94`。
- 全局排斥登记 v2c（10 集合 13,665 帧记录不变；reserved locked/
  validation passed；industrial 目标 road_id=30346，其余同 v2b）：
  `logs/experiments/native536_p1/exclusion_registry_v2c.json`
  SHA256 `f67a6420ec12ea640f805a1398849100d21a71d83c3f1832e34648d46dbe903a`
  （sidecar `.sha256`）。
- 预筛脚本（未改动）：
  `scripts/m5_native536_p1_prescreen.py`
  SHA256 `e8c3d9d2ab20414302f2d99333a1800be73a8a0bb57d995d4e81892a9bb8b3e3`。
- 采集器/审计器/登记构建器 SHA 同原预注册，未改动：
  `scripts/m5_native536_p1_pilot_collect_v2.py`
  `c11f9d876c7ce3ec9d783111d442d7a5bae03033cbb763e36d1c741e8469c930`；
  `scripts/m5_native536_p1_pilot_audit.py`
  `f04b0e5238426a98a12d7e77d44c26b613b62c3b7b84e9a7eaa93eb75da62d82`；
  `scripts/m5_native536_p1_exclusion_registry.py`
  `dd083be3ea609d3159791808cbf4cf89ce44231ae7399c34d8cc4d1e75cd2841`。

### 2.1 锁定路线/起点变更表（其余字段同原预注册）

| target id | map | road_id | 修订 1 锁定 start | 修订 2 锁定 start | 说明 |
| --- | --- | ---: | --- | --- | --- |
| `A_lowlight_dawn_night` | industrial | **30346**（原 30348） | 6355 / +1 | **6547 / +1** | 新 industrial road；geometry_ok，prescreen/pose/路线全通过；无标线暗背景铺装路 |
| `A_day_clear_concrete` | hirochi_raceway | 23155 | 1113 / +1 | 1113 / +1（不变） | pose_probe 通过（line_px 316, line_px_all 6421, line_x 0.119） |
| `A_right_dirt_shoulder` | small_island | 27782 | 353 / +1 | 353 / +1（不变） | pose_probe 通过（line_px 0, line_px_all 0, road_frac 0.3205） |
| `A_dappled_tree_shadow` | jungle_rock_island | 49514 | 3371 / +1 | 3371 / +1（不变） | pose_probe 通过（line_px 0, line_px_all 0, road_frac 0.3593） |
| `B_dark_lowlight_train` | jungle_rock_island | 49500 | 14903 / +1 | **14623 / -1** | 原起点 pose 标线在右；新起点 pose 左半幅有标线（line_px 680, line_x 0.325） |

### 2.2 prescreen v4 冻结证据摘要

| target id | route_road_id_ok | road_frac | road_luma_p50 | bg_luma_p50 | line_px | warmup m | 两步位移 m | 车灯增量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `A_lowlight_dawn_night` | true | 0.361445 | 35.587 | 4.245 | 0 | 28.96 | 8.64, 8.88 | 29.587 |
| `A_day_clear_concrete` | true | 0.392481 | 130.327 | 165.646 | 6620 | 37.21 | 9.09, 8.43 | — |
| `A_right_dirt_shoulder` | true | 0.320701 | 158.740 | 166.646 | 0 | 46.23 | 8.64, 8.91 | — |
| `A_dappled_tree_shadow` | true | 0.353464 | 187.110 | 53.626 | 0 | 46.63 | 8.74, 8.86 | — |
| `B_dark_lowlight_train` | true | 0.358686 | 23.772 | 0.587 | 615 | 35.61 | 8.76, 8.88 | 23.473 |

## 3. 修订后的逐图 plan 与输出路径

4 份 plan 均锁定 `exclusion_registry_v2c.json` 的 SHA
`f67a6420ec12ea640f805a1398849100d21a71d83c3f1832e34648d46dbe903a`，
每图一独立进程顺序执行；cell 定义、帧数、TOD/weather/headlights/
quality_mode/non_blocking 与原预注册 7 格/48 帧完全相同。

| run / map | plan 路径 | SHA256 |
| --- | --- | --- |
| `industrial` | `logs/experiments/native536_p1/pilot2c_plan_industrial.json` | `9efb97bfb7e0038e3f34f3b7590146083613dec4eb8a3d752900eca06a054928` |
| `hirochi_raceway` | `logs/experiments/native536_p1/pilot2c_plan_hirochi_raceway.json` | `5e2b4f392187929e960b179f77d2883cbcd1264488ef997dea7bb7911805f72b` |
| `small_island` | `logs/experiments/native536_p1/pilot2c_plan_small_island.json` | `5169686261932da3d2b10eb2dd80111870cf4d585012e921c172ccb2cba06e14` |
| `jungle_rock_island` | `logs/experiments/native536_p1/pilot2c_plan_jungle_rock_island.json` | `e36e085f62b8d362c44e02ee67351068cbe0fa7a5e99f79155afc15bf14aa005` |

正式采集输出固定写入
`logs/experiments/native536_p1/pilot2_20261216_v3/<map>/`（目录已存在即
拒绝运行；不覆盖原失败预检目录 `pilot2_20261216/` 与
`pilot2_20261216_v2/`）。每图命令固定为：

```
.venv/Scripts/python.exe scripts/m5_native536_p1_pilot_collect_v2.py
  --registry logs/experiments/native536_p1/exclusion_registry_v2c.json
  --registry-sha256 f67a6420ec12ea640f805a1398849100d21a71d83c3f1832e34648d46dbe903a
  --plan <对应 pilot2c_plan_*.json>
  --out-dir logs/experiments/native536_p1/pilot2_20261216_v3/<map>
  --launch --runtime tech --warmup-s 8.0 --speed 8.0 --rate 4.0
  --min-dist-m 8.0
```

四图按 industrial → hirochi_raceway → small_island → jungle_rock_island
严格顺序执行（不并发重负载；图间等待前一游戏进程退出）。审计输出固定
写入 `logs/experiments/native536_p1/pilot2_audit_20261216_v3/`，审计命令
同原预注册但 `--pilot-dir` 替换为上述 v3 输出目录、`--plan` 替换为
`pilot2c_plan_*.json`、`--registry` 替换为
`exclusion_registry_v2c.json`。

## 4. 继承条款

原预注册 §3（环境/车灯/front_main 相机/冻结真值质量阈值/驱动与起步
守卫）、§4（审计口径、验收、止损）与 §5（边界声明）及修订 1 的继承
条款全部继续有效，不放宽任何阈值或上限；L2 两格仍为非阻塞诊断；
任何阻塞格不达标按止损报告，不补采、不换路、不挑 seed、不把失败帧
计入可用帧。`pilot_20261215/`、`pilot2_20261216/`、
`pilot2_20261216_v2/` 保留原字节不改。
