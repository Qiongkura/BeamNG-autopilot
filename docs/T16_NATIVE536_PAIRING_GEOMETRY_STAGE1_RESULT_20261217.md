# T16 s51 pair 几何铺站 Stage 1 实施与离线复验结果（2026-12-17）

> 状态：**Stage 1 生产实现已提交并通过离线复验与全量回归**，仅限设计提案
> `T16_NATIVE536_PAIRING_GEOMETRY_PROPOSAL_20261217.md` 批准的 Stage 1 范围。
> 本记录是离线工程/诊断证据，`diagnostic_only=true`、`promotion_eligible=false`、
> `human_line_signoff=false`；不是部署、实车、在线驾驶、训练或人工 LINE 签认。
> 冻结 Round-2 结论仍为 `promotion_pass=false`；未修改任何阈值/模型/数据/
> 冻结预注册/评估产物；未启动 Stage 2 或 Stage 3 生产代码。

## 1. 提交与文件指纹

- 生产提交：`20bd3989e4ed4141676d1183137ab6cebef56d09`
  `feat(native536): implement overlap-uniform pair geometry`
- 该提交只包含一个模块及其测试（`check_commit_scope.py --last 1` = `OK`）：

| 文件 | SHA256 |
| --- | --- |
| `beamng_autopilot/lane/pairing.py` | `49958e0e9e0aff31f90d02e31e22eed5c0c0eb60e4c3a3fc5df47749abf53020` |
| `tests/test_lane_pairing.py` | `30d89ab8e93debe8aecf0e0051063e21b69308829401ea459cd98d04eea1f12c` |
| `tests/test_native536_pairing_geometry_probe.py` | `a561253bf15f2842fd53496e34cc309bef830d2972e9eb2cd483754133282216` |

未修改 `scripts/m5_native536_pairing_geometry_probe.py`、其纯测试、冻结探针输出
`logs/experiments/native536_pairing_geometry_probe/probe_20261217_185037/`
或任何 `BASELINE_ANCHORS`；也未修改模型权重、训练数据、Asset A/B、
`BODY_COV_MIN_OBS_FRAC`、`LANE_BOUNDARY_MAX_JAGGEDNESS`、
`REF_STABILITY_LIMITED_STEER=0.15`、`ref_side_flips` 或其他阈值/常量。

## 2. 实现要点（仅 Stage 1）

- 在 `pairing.py` 新增重叠区间均匀铺站实现，并保留原实现为
  `_pair_world_geometry_legacy` 精确 fallback；所有护栏失败均返回 legacy 结果：
  退化输入、legacy `valid < 3` 分支保持、空间尺度（PCA extent）、绕行比
  `raw_ref_arc / max(ref_extent,1e-6) > 2.0`、无有效 run/预算不足、短边
  `[0.5, len-0.5]` 内有效站不足 3、以及 `kept & s>=0` 中心弧长相对 legacy
  变短时的单调性护栏。
- 检测边界容差 `_PAIR_OVERLAP_RUN_EPS_M=1e-6` 与站点端点内缩
  `_PAIR_OVERLAP_STATION_INSET_M=1e-4` 分离（不改变 0.5 m keep margin）。
- 性能优化：legacy 预处理/最近线段匹配只构造一次，把已排序边界、重采样参考
  弧与 other 线段预计算数组复用于 overlap-uniform 路径；dense 最近与最终站点
  匹配使用分块二维坐标算术并共用 prepared 数组，不改变任何判定公式。
- 按提案 §4.4 显式更新/新增纯单元测试：标量 oracle 契约改为“clamped 端点
  永不为 valid”，新增短边弧长恢复、等变、legacy 分支保持、clamped fallback、
  dense sawtooth 精确回退、winding 护栏回退、run 预算分配测试。probe 测试中
  的 recovery baseline 改为 `_pair_world_geometry_legacy`，冻结探针脚本与
  锚点未改。

## 3. 离线复验（8 臂逐帧等价 + 时延）

复验使用同一冻结探针输入/模型/重放顺序，对生产 `_pair_world_geometry`
运行 `pair_lane_markings -> lane_frame_usable`，并与冻结
`probe_20261217_185037/summary.json`
（SHA256 `6255a36c5be766253218b5c998e32b3b2631876ff40366f746fe4c652fd133fc`）
的 `overlap_uniform` 与 `baseline` 逐帧比较。输出目录：

`logs/experiments/native536_pairing_stage1_verify/verify_20261217_202611/`

| 产物 | SHA256 |
| --- | --- |
| `verification.json` | `1421f5b2d7d28712a97e2a9e48aeb985fbec36f54fedc1b9e05e757f97aab39f` |
| `verification.md` | `a4c214758719d9a5a81b84a5b88e1599adbec0a0ff7e38d714e8c2fd51839b35` |
| `manifest.json` | `389c41363003be03ea7dd17751010de9aa34f619618fe3aac1c287a2df9e23b4` |

### 3.1 等价性与门结果（8 臂全部通过）

四模型 × `evidence_on/off` 对齐结果：

- 8/8 臂 `field_diffs = 0`：`mode / frame_present / paired / two_sided /
  usable / span_m / gate_checked / gate_pass / gate_reject / gate_n /
  center_n` 与冻结探针 `overlap_uniform` 行字段完全相同；
  `decision_changes = 0`；
- 8/8 臂 `new_ungated_frames = []`、`pass_to_reject = []`；
  `reject count` 与 baseline 相同（deployed on/off 11/10、其余 0）；
- 8/8 臂新增 checked 帧数分别为 deployed on 1 / off 1，s42_last on 4 / off 5，
  s1337_last on 6 / off 6，s2026_last on 5 / off 7；新增 checked 帧全部
  `gate_pass=true`（`newly_checked_all_pass=true`）；
- 逐帧 `min_center_arc_delta_vs_base_m = 0.0`（无中心弧长缩短）；
- 与冻结探针 `overlap_uniform` 行的最大差：中心弧长 `0.0002 m`（2×1e-4 m
  站点内缩造成，验收阈值 `<= 2e-4 m`），宽度 `0.0–0.0001 m`
  （验收阈值 `<= 2e-4 m`）。

### 3.2 时延（同文件复验环境）

| 指标 | legacy | production |
| --- | ---: | ---: |
| 40 m ref × 300-vertex thin other，median | 0.9885 ms | 2.9699 ms |
| p95 | 1.1672 ms | 3.4065 ms |
| max | 1.9124 ms | 4.3029 ms |
| valid stations | 6 | 10 |

- 压力夹具验收：目标 median `<= 3 ms`，硬停止 `> 3.5 ms`；实测
  `2.9699 ms`，`hard_gate_pass=true`（单次 max 受共享桌面瞬时噪声影响为
  4.3029 ms，硬门按 median 判定）。
- s51 真实重放中 8 臂 geometry 调用（每臂 34–64 次）median `1.2796–1.3882 ms`，
  p95 `1.6251–1.9671 ms`；所有臂压力/真实帧均记录在 `verification.json`。

## 4. Stage 3 设计缺口备忘（仅记录，未实现）

后续如提出 Stage 3 远场延伸原型，必须先在版本化预注册/评审中解决以下四点，
不得直接接线：

1. **延伸基底侧别确认**：必须确认所选长边（如黄线）是自身车道一侧，且其局部
   法向指向与近场实测中心一致的一侧；不得把对向/相邻车道线或角色不明的线
   当作延伸基底。
2. **显式长度/曲率上限**：预注册最大延伸弧长与累计航向变化 cutoff（独立于
   现有 station/budget 常量），超限即 fail-closed；不得用无界外推或固定默认宽。
3. **可行驶/占据域单侧截断**：延伸点与中心须按铺装/可行驶区域与占据栅格
   单侧截断，禁止在非铺装或障碍物内发布虚拟点；截断后剩余有效弧不足则不发布。
4. **消费者权限契约**：在接入前逐项书面确认 PurePursuit/横向参考、速度规划、
   宽度学习/EMA、铺装门、日志/回放等消费者对 `far_extension` 元数据的读取
   权限字段（默认不获得 steering authority，不参与宽度学习/EMA/conf）。

上述四项仍是设计待办，本轮未修改 `pairing.py` 之外任何 Stage 3 代码，也未
新增投影/地图/导航中心线或固定偏移控制。

## 5. 全量回归与收口

- 全量验证命令：`pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`
- 结果（日志 `logs/experiments/gate_20261217_202919.log`，SHA256
  `605a6a68cf6f032088251d7b5ff851e84c2caee5ecf4e70b6344c7b8e8e71127`）：
  `5415 passed, 1 skipped, 21 warnings`（pytest 46:19），
  `m5_offline_validate.py` `RESULT: ALL PASS`，技术债棘轮 `OK - 没有新增债务`，
  文档索引（新增本文前）`590 篇 / 无引用 54 篇 / 已配对 252 篇` fresh；
  最终 `RESULT: pytest=PASS offline_validate=PASS debt=PASS docs_index=PASS`。
- 本文写入后已用 `scripts/m5_docs_index.py --write` 重新生成 `docs/INDEX.md`，
  并另做独立 docs 提交；未改变任何代码/测试/模型/阈值/冻结评估结论。
- 收手状态：Stage 1 生产实现、离线复验、全量回归、文档与索引均完成；工作区
  干净后送 Antigravity 审查。不启动 Stage 2/3、不部署、不连接游戏、不训练、
  不 Round-4、不实车/在线驾驶。
