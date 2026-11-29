# 预注册：固定场景（双侧实漆）起步门验证

- **ID**：`T16_STAGE2_FIXED_SCENE_STARTUP_PREREG_20261119`
- **日期**：2026-11-19
- **状态**：Stage A 已执行 → **v1 字面 FAIL（两处规格缺陷：E4 构造、R8 基线）/
  v2 修正测量定义后 PASS**；Stage B 已执行一次 → **FAIL（B1 0.320 < 0.80，
  B2/B3/B4 PASS）**，停车原因 = 油漆段 46 m 用完。
  结果与缺陷说明见 `T16_STAGE2_FIXED_SCENE_STARTUP_RESULT_20261119.md`
- **修订（2026-11-19，事后）**：本文 §4 的 E4 构造与 §5 的 R8 基线均被实测
  证伪为**测量规格错误**（非阈值问题）：
  ① E4 漏了生产 `fsd_stack._sensor_lane` 的 ego 重锚；
  ② R8 基线 0.000 是 on_road 因子落地**之前**的值，生产现值是 0.647/0.008。
  两处修订都只改"怎么测"，阈值 0.80 一个没动；v1 与 v2 的数字都保留。
- **上游**：`T16_REALROAD_ONROAD_RESULT_20261119.md` §3–§5
  （真实道路出生点只有左侧边界 → `mirror_left` → `paired=False` → 永不起步）
- **性质**：**单因子——出生场景**。模型、后处理、配对门、起步门、环境变量
  **全部保持生产默认**，不改一行代码。

## 1. 问题与假设

真实道路起点 `west_coast_usa` 默认出生点上，右边界在 ~5 m 外模型没有概率
（右半 `prob>=0.8` 只覆盖 v=332..402），单侧边界按设计不能配对，
起步门因此结构性不可达。**这与后处理无关，是该场景的边界配置问题。**

**假设（单因子）**：把出生场景换成**两侧都有实漆**的固定场景后，
在生产默认下 `pair_lane_markings` 能给出 `paired=True`，生产判据
`_sensor_lane_is_centered` 能放行。**若能放行，则证明配对/起步链本身无缺陷，
真实道路的失败可归因于感知覆盖；若不能，则缺陷在配对/起步链。**

## 2. 场景（为什么是这一个）

**`logs/m5_seg/gridmap_road_scene.json`**，`map=gridmap_v2`：

| 字段 | 值 |
| --- | --- |
| 场景类型 | `proving_lane`（双侧 decal 实漆） |
| `mid` / `dir` | `[40, -612, 100]` / `[-1, 0, 0]` |
| `half_width_m` | 3.5（车道 3.5 m） |
| `edge_margin` | 0.6 |
| 落点 | gridmap_v2 既有道路 `ai_city_h_612`（**沥青路面**，非空地） |

选它的理由，全部是**场景属性**，不看结果：

1. **双侧实漆**：`lines` 声明 `left` + `right` 两条 decal，不是单侧；
2. **沥青底**：落在既有 map 道路上；空地版（`mid=[500,500]`）是浅色地面，
   经典白漆臂会污染，不能作为干净对照（2026-11-04 已记录）；
3. **可复现**：有 JSON 声明，`--scenario-json` 能重新构建同一场景；
4. **相机一致**：536×403 / fov 65 / offset(0,1.5,1.4)，与闭环同参数。

**独立旁证（非判据）**：2026-11-04 同场景 `gridmap_road_r0` 用**旧模型**
已 `placed=True`、`pair 18/18`、`width_m 3.535–3.74`（声明 3.5）。

## 3. 帧集与样本量（诚实披露）

| 集 | 目录 | n | 位姿 | 说明 |
| --- | --- | ---: | --- | --- |
| **S-A（主）** | `logs/m5_seg/gridmap_road_r0.frames` | 17 | 恒为 `(40.00,-610.90,100.14)`，heading π | 静止保持 5.6 s |
| S-B（次要，描述性） | `logs/m5_seg/gridmap_probe_r0.frames` | 18 | 恒为 `(1.10,0.00,100.14)` | 场景 JSON 未识别，**不参与判定** |
| S-W（真路对照） | `tmp_stage3p/probe_frames_west_20261119` | 119 | 静止 20 s | 生产默认下的真路基线 |

**样本量限制（写死，结论里必须重复）**：17 帧来自**一次静止保持**
（t=1.7–7.3 s），帧间高度相关，**不是 17 个独立样本**。
17/17 的 Clopper–Pearson 95% 下界约 0.81，只够支撑
"该场景在当前配置下可配对"，**不足以支撑场景族泛化**。

## 4. 终点（S-A 为主，阈值预先固定）

| 终点 | 定义 | 门槛 |
| --- | --- | ---: |
| E1 | ≥1 条候选世界跨度 ≥15 m | ≥0.80 |
| E2 | `pair_lane_markings(...).paired == True` | **≥0.80** |
| E3 | 宽度 ∈[2.5,6.0] m 且近带 `|center_lat| ≤2.0 m` | ≥0.80 |
| E4 | 生产判据 `_sensor_lane_is_centered`（`lane_src_sel="sensor"`） | **≥0.80** |

E1–E4 与 `T16_REALROAD_*` 两轮**完全同定义、同阈值**，便于横向比较。
判定只对 S-A 生效；S-B 与 S-W 只作描述与对照。

## 5. 回归哨兵（任一失败 → 本批判 FAIL）

| ID | 哨兵 | 基线 |
| --- | --- | --- |
| R1/R2 | known_line 3 目录 marks / span_max | 3/3/3，7.0/12.9/8.4 m |
| R8 | **真路 119 帧在同样生产默认下** | E1=0.000、E2=0.000（与 2026-11-19 结果一致） |
| R9（描述性） | S-A 上 `GATE=legacy` + `ONROAD=raw` 与默认的逐帧差异数 | 仅报告，不判失败 |

R8 的作用：证明固定场景的通过**不是**靠放松任何全局判据换来的
（真路必须仍然 0）。

## 6. 闭环确认（Stage B，仅在 Stage A PASS 后执行一次）

```pwsh
.\.venv\Scripts\python.exe scripts\m5_fsd_drive.py --runtime tech `
    --map gridmap_v2 --scenario-json logs\m5_seg\gridmap_road_scene.json `
    --lane-mode sensor --strict --speed 7 --seconds 90 `
    --seg-model logs\m5_seg\seg_model_matbal_redesign_R0_s42_r1\best.pt `
    --pairing-probe-frames-dir I:\projects\tmp_stage3p\probe_frames_fixed_20261119 `
    --out I:\projects\tmp_stage3p\out_fixed_scene_90s.json
```

- **启动前检查 BeamNG 进程数必须为 0**；单实例，绝不并发。
- 手动终止条件：跑满 90 s，或连续 15 s 无前进。

| ID | 指标 | 门槛 |
| --- | --- | ---: |
| B1 | `pair_mode=pair` 的诊断 tick 占比 | ≥0.80 |
| B2 | 纵向位移 | ≥20 m |
| B3 | 行驶中 `|lane_dev|` 越界（>1.0 m）tick | =0 |
| B4 | 硬性安全事件（碰撞/驶出路面） | =0 |

任一失败 → 记 FAIL，**不在同一批调参重试**。

## 7. 判定

- **PASS（A）**：E1–E4 全 ≥0.80 且 R1/R2/R8 不变 → 允许执行**一次** Stage B。
- **FAIL（A）**：任一未达标 → 记录数字，回到配对/起步链定位；不调阈值。
- **UNKNOWN**：帧不可用（相机/位姿缺失）→ 报 UNKNOWN，不用近似值充数。

## 8. 明确不做

- 不声称这是真实道路结果：decal 漆 ≠ 真实漆，通过**只**证明链路可用。
- 不改 `LANE_BOUNDARY_SPAN_M`、`_sensor_lane_is_centered`、任何配对门。
- 不把 `AREA=60`（`T16_REALROAD_*` 的实验条件）带进本轮——本轮是生产默认。
- 不训练、不新增标注、不读最终集、不晋级模型、不把诊断帧写入任何池。
- 不在同一批里为了达标而更换场景或帧集。
