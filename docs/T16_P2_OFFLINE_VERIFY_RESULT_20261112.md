# T16 P2 离线独立核实结果（2026-11-12）

> 预注册：`T16_P2_OFFLINE_VERIFY_PREREG_20261112.md`。本轮只做不依赖
> live 的只读核实：相机模型、右线真值定义、场景/构建几何。未启动
> BeamNG，未读写训练池，未训练/评测/晋级模型，未改变默认门禁、残差
> 协议或池状态。

## 1. 结论摘要

- 40/40 格、1080 帧完成离线核实；无必检项 UNKNOWN。
- **相机模型 40/40 全过**：npz 中保存的 `cam` 与 536×403
  `front_main` 逐项一致；内参、基正交、像素往返、世界点手算投影、
  地面往返全部在冻结阈值内。最大像素往返误差 `1.49e-11 px`，最大
  手算投影差 `0`，最大地面往返误差 `1.14e-13 m`。
- **右线真值定义 40/40 全过（R-1～R-4）**：左右线各 47 节点、46 个
  真值点，横向位置与 `right_lane_lats` 一致，间距 3.6 m，节点/真值
  与生成函数逐点一致；两线宽度 0.225 m、同材质。R-5 按预注册不裁决，
  40/40 输出 `not_adjudicated_offline`。
- **场景/构建 40/40 通过 S-1～S-4、S-3-flat、S-6**：站点规格、节点/
  真值生成、帧清单 SHA-256、来源身份与环境读回均一致。
- **S-5 有 14/40 格 FAIL**：全部是 `frame_00024.npz` 的实际航向偏差
  超出冻结的 `|dyaw|≤2.05°`，实测 2.0507–2.0554°，最大超界
  0.0054°；里程/横向抖动/单调性均通过。按预注册不放宽阈值，故这
  14 格不记 PASS，整体 P2 不记 PASS。
- **池清单只读核对 40/40 一致**：池 manifest 的当前 attempt 路径、
  built/capture/attempt_result SHA-256、`source_frames=27`、`kept`
  计数逐格对应；合计 **kept 272、源帧 1080**，与既有记录一致。
- 总体：**26 PASS / 14 FAIL / 0 UNKNOWN**（R-5 的 40 个 UNKNOWN 是
  明确的非目标，不计入 PASS/FAIL）。结论是“相机与生成侧真值在离线
  数据内自洽”，**不是**“引擎实际渲染对象已独立确认”，也不改变右线
  渲染偏移的 UNKNOWN。

## 2. 数据与运行

- 数据：预注册 40 格矩阵（S1/S2/S3 各 12 格 + P 4 格），每格当前
  `capture.json.attempt` 指向的 `EVIDENCE_READY` attempt，共 1080 帧。
- 输入：`probe.built.json`、`probe.json`、`attempt_manifest.json`、
  `attempt_result.json`、`capture.json`、`probe.frames/frame_*.npz`、
  `logs/m5_seg/proving_sites/<site>.json`。
- 工具：`scripts/m5_p2_offline_verify.py`（只读；拒绝把 `--out` 写入
  `proving_pool` / `proving_capture`）。
- 命令：

  ```
  .venv/Scripts/python.exe scripts/m5_p2_offline_verify.py --all \
      --out logs/m5_seg/proving_diagnostics/p2_offline_verify_20261112_v3.json
  ```

- 正式产物：`p2_offline_verify_20261112_v3.json`（gitignored）。
  `v1`/`v2` 保留未删，见 §6；正式结果以 v3 为准。

## 3. 相机模型（CAM-1～CAM-7）

40/40 格、1080 帧全部 PASS。逐格检查 27 帧；每帧对 92 个 built 真值
点做投影/地面往返，其中相机前方可投影点 66,960 个，车后点 32,400 个
（按预注册固定：背后点无针孔投影定义，只计数，不判 PASS/FAIL）。

| 项 | 结果 | 最大误差/说明 |
| --- | --- | --- |
| CAM-1 图像/相机尺寸 | 40/40 PASS | 全部 `403×536`，`cam.width/height=536/403` |
| CAM-2 模型身份 | 40/40 PASS | `offset=[0,1.5,1.4]`、`fwd_local=[0,0.99939083,-0.0348995]`、`up_local=[0,0,1]`、`fov=65`，逐项 `≤1e-9` |
| CAM-3 内参 | 40/40 PASS | `fx=316.2916437891743`，`fy=fx`，`cx=268`，`cy=201.5` |
| CAM-4 基正交 | 40/40 PASS | 两两点积/范数偏差 `≤1e-9` |
| CAM-5 像素往返 | 40/40 PASS | 4×4 网格 × {5,10,25} m，最大 `1.49e-11 px` |
| CAM-6 手算投影一致 | 40/40 PASS | 全部可投影真值点，最大 `0 px` |
| CAM-7 地面往返 | 40/40 PASS | 最大 `1.14e-13 m` |

这证明：保存的相机对象、其内参与投影实现三者自洽；不证明真实相机
标定、镜头畸变、引擎渲染读回或遮挡。`cam` 是从 npz 反序列化得到的，
没有用默认模型替换后比较。

## 4. 右线真值定义（R-1～R-5）

| 项 | 结果 | 说明 |
| --- | --- | --- |
| R-1 角色 | 40/40 PASS | built 恰好 `left`/`right` 各一条，id 后缀与 role 一致 |
| R-2 横向位置 | 40/40 PASS | 与 `right_lane_lats(half=3.5, edge_margin)` 一致；间距 3.6 m |
| R-3 节点/真值 | 40/40 PASS | 每线 47 节点（s=4..50，步长 1 m，跨度 46 m），46 真值点；与 `_line_nodes`/`_line_truth` 逐点 `≤1e-9` |
| R-4 渲染属性 | 40/40 PASS | 两线 `width_m=0.225`、同材质；`priority=30`、`drivability=1` 仅报告 |
| R-5 图像空间偏移 | 40/40 `not_adjudicated_offline` | 单相机离线反投影不能区分线宽/材质/遮挡与真实横向偏移；保持 UNKNOWN |

各站实际线位：

| 站点 | edge margin | 左线 lateral | 右线 lateral |
| --- | ---: | ---: | ---: |
| S1 | 0.8 | +0.9 | −2.7 |
| S2 | 1.0 | +1.1 | −2.5 |
| S3 | 1.2 | +1.3 | −2.3 |
| P | 0.6 | +0.7 | −2.9 |

**一个需要记录的事实**：本批采集命令把白/黄两线材质都显式覆盖为
`line_yellow_double`（`scripts/m5_proving_capture.py` 的
`--mat-white/--mat-yellow`），因此两线同材质不是 P2 工具造成的，也
不是生成侧 `SCENES["proving_lane"]` 的 white/yellow 声明。几何真值
仍然按左右 role 和横向位置定义，R-2/R-3 不受影响；但离线图像里不能
靠颜色区分左右线，这进一步限制了任何基于单帧颜色的右线归因，R-5
继续 UNKNOWN。

## 5. 场景与构建几何（S-1～S-6）

| 项 | 结果 | 说明 |
| --- | --- | --- |
| S-1 站点规格 | 40/40 PASS | `proving_lane`/`gridmap_v2`；`mid/dir/half_width_m=3.5/length_m=50/slope/curve` 与 `SITES`/`PROVING_LANE_LENGTH_M` 一致；edge margin 与 capture/manifest 一致 |
| S-2 构建节点 | 40/40 PASS | 与 `_line_nodes(site_scene, lateral)` 逐点 `≤1e-9`；47 节点、s=4..50、步长 1 m、跨度 46 m |
| S-3 真值点 | 40/40 PASS | 与 `_line_truth` 逐点 `≤1e-9`；46 点、`class=2`、role 正确 |
| S-3-flat 平地 | 40/40 PASS | built z 跨度 0.0 m（阈值 ≤0.05 m） |
| S-4 帧清单 | 40/40 PASS | `saved=stations=27`，step/span/jitter 与声明一致；帧名清单一致，逐帧 SHA-256 全匹配 |
| S-5 帧位姿 | **26 PASS / 14 FAIL** | 里程 s=4..30（±0.05 m）、`|lat|≤0.26 m`、单调性均通过；14 格在 `frame_00024` 的 `|dyaw|` 超 2.05° |
| S-6 来源身份 | 40/40 PASS | capture 的 site/cell/tod/weather_preset/split 与 manifest 一致；`EVIDENCE_READY`；`env.valid` 且 TOD/天气读回匹配；attempt environment 与 capture 一致 |

### 5.1 S-5 的 14 个 FAIL

`frame_00024.npz` 是排序后的第 25 帧（对应站点里程 s≈28 m）。各格
实测航向偏差：

| 格 | `|dyaw|` |
| --- | ---: |
| S1/dawn_fog | 2.052929° |
| S1/noon_fog | 2.051924° |
| S1/dusk_clear | 2.050676° |
| S1/night_fog | 2.051322° |
| S2/noon_clear | 2.051127° |
| S2/noon_rain | 2.055411° |
| S2/dusk_rain | 2.051870° |
| S2/dusk_fog | 2.051004° |
| S2/night_clear | 2.051169° |
| S3/noon_clear | 2.051391° |
| S3/noon_fog | 2.050995° |
| S3/dusk_fog | 2.051538° |
| S3/night_rain | 2.050999° |
| S3/night_fog | 2.053388° |

冻结阈值是 `≤2.05°`；超界量 0.0007–0.0054°，不是阈值定义或单位
错误，而是实际帧位姿与站点方向的偏差。采集侧声明 `yaw_jitter_deg=2.0`，
但 `probe.json` 只保存抖动设置和逐帧文件哈希，没有保存每帧**指令
航向**；因此离线无法区分“采样恰为 +2.0° 后落稳时又转了 0.05°”与
“实际采样超过 2.0°”。本轮**不**改阈值、不挑选帧、不把超界帧记为
PASS；这些格保持 FAIL，直到有 live 的指令/实际航向读回或重新采集。

其余 26 格 S-5 通过；4 个 P holdout 格全部通过 S-5（P/noon_clear、
P/noon_rain、P/dusk_clear、P/night_clear）。

## 6. 版本与池清单核对

- `v1`（`p2_offline_verify_20261112_v1.json`）先跑，发现
  `attempt_manifest.json` 的天气字段名是 `weather_preset`，工具误读
  `weather`，导致 25 个雨/雾格 S-6 假 FAIL。修正字段名后重跑得到
  `v2`；v1/v2 的唯一差异就是这 25 个 S-6，v1 保留未删，作为执行
  偏差记录。
- 提交后复核发现 R-4 对“两线都缺 `width_m`/`material`”会空集通过；
  实际数据字段齐全，但工具不应允许缺失字段记 PASS。收紧后重跑得到
  `v3`；v2/v3 逐格逐项状态 **0 处差异**，v2 保留未删。v3 的
  `script_sha256` 与提交后的工具文件一致，作为正式产物。
- 池清单只读核对（不参与判据）：40/40 格的
  `frames_source.path` 指向当前 attempt 的 `probe.frames`，
  `built_source.path/sha256`、`capture_source.sha256`、
  `frames_source.attempt_result_sha256` 均匹配；`source_frames=27`、
  `kept == len(frames)` 逐格成立。合计 kept 272、源帧 1080，与
  `T16_PROVING_CAPTURE_STEP4_RESULT_20261112.md` 一致。
- 该核对只证明池 manifest 与当前 attempt 的身份/计数一致，不改变
  P1 的结论：当前池仍是米制残差门池，不是像素门池；本 P2 不重算
  残差、不改池状态。

## 7. 判读

1. **相机链路在离线数据内是自洽的**：保存的 `cam` 就是声明的
   front-main 模型，内参和投影数学没有发现漂移。后续若出现图像空间
   偏差，不能再归因于“保存的相机对象不是采集相机”或“内参算错”。
2. **右线几何真值与生成定义一致**：右线不是另一条线或另一个横向
   位置；47 节点/46 真值点、3.6 m 间距、0.225 m 宽度均可复现。
   这仍不能证明引擎渲染了同一对象，也不能裁决图像空间偏移。
3. **S-5 的小超界是当前唯一未通过的必检项**。它不影响相机/右线
   定义结论，但按冻结预注册必须如实记 FAIL；在这些格上做训练或
   评测前，应先解决“指令航向 vs 实际航向”的可追溯性。
4. **整体不记 PASS**。26/40 格全过、14/40 格仅因 S-5 超界失败；
   R-5 是明确的非目标，不是失败。不能把“相机/右线通过”扩大为
   “P2 全部完成”。
5. **右线渲染偏移仍为 UNKNOWN**。本结果不提供偏置、不授权修正、
   不改变 `T16_PROVING_RIGHTLINE_ATTRIB_20261106.md` 的裁决；要推进
   仍需 live 的对象分离对照（左线-only、移动右线节点等）。

## 8. 边界

- 只验证离线数据内自洽：不验证真实相机标定、镜头畸变、引擎渲染
  读回、对象身份、遮挡或材质实际外观。
- built 节点/真值是生成侧声明，不是引擎读回；S-2/S-3 证明“声明与
  生成函数一致”，不证明“引擎实际画了同一对象”。
- S-3-flat 只适用于当前四个平地站点；未来有合法地形的站点必须
  重新预注册，不能沿用 ≤0.05 m。
- 不重算像素/米制残差门；不改变 P1 的协议待决状态；不训练、不
  评测、不消费最终集、不晋级模型。
- 失败/隔离证据保留；v1、v2、v3 诊断产物均保留，不覆盖历史
  attempt。

## 9. 产物与复现

- 工具：`scripts/m5_p2_offline_verify.py`
- 测试：`tests/test_p2_offline_verify.py`（14 项）
- 正式诊断：`logs/m5_seg/proving_diagnostics/p2_offline_verify_20261112_v3.json`
- 执行偏差记录：`p2_offline_verify_20261112_v1.json`（S-6 字段名）、
  `p2_offline_verify_20261112_v2.json`（R-4 收紧前）
- 复现：

  ```
  .venv/Scripts/python.exe scripts/m5_p2_offline_verify.py --all
  ```

  默认写到 `logs/m5_seg/proving_diagnostics/p2_offline_verify_*.json`；
  `--out` 指向池或采集目录会被拒绝。

