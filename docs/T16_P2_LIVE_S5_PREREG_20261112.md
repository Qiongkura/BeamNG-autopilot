# T16 P2 live：S-5 指令航向 vs 实际航向复核预注册（2026-11-12）

> 状态：**预注册，先于运行**。本实验只回答“14 个 S-5 FAIL 格的
> `frame_00024` 实际航向偏差，是否可由冻结的指令抖动 + 落稳漂移解释”。
> 不改变 S-5 阈值、不改 P2 结论、不重导出、不写池、不训练/评测/
> 晋级；不把 live 结果当作新门。

## 1. 背景

P2 离线核实（`T16_P2_OFFLINE_VERIFY_RESULT_20261112.md`）发现 14/40
格在 `frame_00024`（排序后第 25 帧，站点里程 `s=28 m`）的
`|dyaw|=2.0507–2.0554°`，超过冻结阈值 `≤2.05°`。离线帧只保存实际
`heading`，没有保存每站**指令航向**；因此无法区分：

- 指令本身仍在 ±2.0° 内，实际航向因落稳/物理转动多出约 0.1°；
- 指令已超出 ±2.0°，阈值定义或单位有问题。

冻结的 `kinematic_capture` 使用固定种子 `20261106`，每站依次抽取
`lat ~ U(-0.25,0.25)`、`dyaw ~ U(-2.0,2.0)`。复算得到第 25 站
（索引 24，`s=28 m`）的指令为：

```
lat = +0.123806 m
dyaw = +1.953280°
```

本实验用 live 复现该站，记录实际航向，并与该指令值比较。

## 2. 目标与判据

**目标**：对 P2 的 14 个 S-5 FAIL 格，逐格 live 复现 27 帧运动学采集，
检查 `frame_00024` 的：

1. 实际站点里程 `s` 与 `28.0 m` 的偏差 `|Δs| ≤ 0.05 m`；
2. 实际横向 `lat` 与指令 `+0.123806 m` 的偏差 `|Δlat| ≤ 0.26 m`；
3. 实际航向相对站点方向的 `dyaw`，与指令 `+1.953280°` 的差
   `|Δcmd| = |actual_dyaw - commanded_dyaw|`。

**判据（仅描述，不改门）**：

- 若 14/14 格都满足 `|Δs|≤0.05 m`、`|Δlat|≤0.26 m` 且
  `|Δcmd|≤0.15°` → 记 `COMMAND_CONSISTENT`：S-5 的小超界可由
  落稳漂移解释，指令没有超出 ±2.0°。
- 任一格 `|Δcmd|>0.15°` → 记 `COMMAND_DRIFT_EXCEEDED`，逐格列出；
  不猜测原因。
- 帧数不足 27、帧清单/环境读回无效、引擎清理未确认 → 该格
  `UNKNOWN`，不记通过。
- **无论结果如何，P2 离线 S-5 的 14 个 FAIL 状态不变**；本实验不
  修改 `YAW_JITTER_MAX_DEG=2.05`，也不把任何格改记为 PASS。

`0.15°` 是预注册的解释带宽，不是新门：它约为冻结阈值余量
（2.05−1.953=0.097°）的 1.5 倍，用于区分“正常落稳漂移”与“指令/执行
异常”。该数值在看到本轮 live 数据前冻结。

## 3. 目标格（14 个，来自 P2 v3）

| 站点 | 格 | 离线 `|dyaw|` |
| --- | --- | ---: |
| S1 | dawn_fog | 2.052929° |
| S1 | noon_fog | 2.051924° |
| S1 | dusk_clear | 2.050676° |
| S1 | night_fog | 2.051322° |
| S2 | noon_clear | 2.051127° |
| S2 | noon_rain | 2.055411° |
| S2 | dusk_rain | 2.051870° |
| S2 | dusk_fog | 2.051004° |
| S2 | night_clear | 2.051169° |
| S3 | noon_clear | 2.051391° |
| S3 | noon_fog | 2.050995° |
| S3 | dusk_fog | 2.051538° |
| S3 | night_rain | 2.050999° |
| S3 | night_fog | 2.053388° |

不增加、不替换格；不因 live 结果挑选帧。

## 4. live 方法

- 使用与正式采集相同的 `scripts/m5_pairing_probe.py` 运动学参数：
  `--kinematic-capture --kinematic-step-m 1.0 --kinematic-span-m 30.0
  --kinematic-lateral-jitter 0.25 --kinematic-yaw-jitter 2.0
  --kinematic-settle-s 0.6`，场景/材质/线约定与 `m5_proving_capture.
  capture_cmd` 完全一致。
- 每格启动**全新引擎实例**；启动前必须明确读到 BeamNG 进程集合为空，
  否则停止整批。跑完按 `probe.json` 记录的 `engine_pid` 清理，并再次
  确认引擎集合为空；清理未确认 → 停止整批。
- 输出只写
  `logs/m5_seg/proving_diagnostics/p2_live_s5_20261112/<site>_<cell>/`，
  不写 `proving_capture` / `proving_pool`，不改 `capture.json`。
- 每格超时 900 s；超时按进程树强杀并记 `UNKNOWN`。
- 不使用 `--reclaim`，不触碰任何历史 attempt。

## 5. 分析

- 读取每格 `probe.frames/frame_*.npz`，按文件名排序；要求恰好 27 帧。
- 用站点 `mid/dir` 计算每帧 `s`、`lat`、`dyaw`（与 P2 S-5 同公式）。
- 读取 `probe.json` 的 `environment`，要求 `valid=true` 且
  `tod_matches/weather_matches=true`，否则该格 `UNKNOWN`。
- 检查 `frame_00024.npz`（索引 24）存在；若不存在，按实际 `s=28.0`
  找帧并记录，但判据仍要求索引 24。
- 指令序列由冻结代码/种子复算，并在测试中钉住第 25 站值；live 工具
  不修改 `m5_pairing_probe.py`。
- 聚合输出每格：`actual_s`、`actual_lat`、`actual_dyaw`、
  `commanded_dyaw`、`delta_cmd`、帧数、环境、清理状态。
- 正式产物：`logs/m5_seg/proving_diagnostics/p2_live_s5_20261112_v1.json`
  （gitignored），含脚本 SHA-256、git HEAD、逐格记录。

## 6. 边界

- 本实验只解释 S-5 的指令/实际差，不证明引擎物理模型正确，也不证明
  其他帧/其他格没有抖动。
- 不改变 P2 的 26 PASS / 14 FAIL 记录；不改变残差协议 A/B/C 状态；
  不改变右线 R-5 UNKNOWN；不写池、不训练、不评测、不晋级。
- 若 live 复现的 `frame_00024` 实际 `s` 不是 28 m，或帧数不是 27，
  该格记 `UNKNOWN`，不能用“其他帧看起来正常”替代。
- 结果写入 `T16_P2_LIVE_S5_RESULT_20261112.md`；未跑或中断也如实记录。
