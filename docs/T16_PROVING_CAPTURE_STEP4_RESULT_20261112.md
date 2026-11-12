# T16 试车场 40 格采集 + 导出（§10 第 4 步，2026-11-12）

> **审计更正**：导出代码实际使用米制折算残差，而非原预注册/A1 的左线
> 像素残差门；正式批准未在仓库内找到。后续对照审计
> `T16_RESIDUAL_GATE_AUDIT_20261112.md` 已量化：保持其他门禁不变，
> 像素门只会保留 102/272 帧；本批 272 帧中 170 帧不满足像素门，
> P holdout 27 帧全部不满足。旧版重导出还存在同名隔离帧覆盖风险，
> 历史是否发生覆盖尚未核实。下文关于门限未改、全部旧证据保留及物理
> 上限的断言以此更正为准；详见 `T16_EXPORT_EVIDENCE_AUDIT_20261112.md`。

## 1. 目的与范围

关闭 `TRANSITION_20261107.md` §10 第 4 步：把预注册
`T16_PROVING_CAPTURE_PREREG_20261105.md` 的 40 格矩阵（S1/S2/S3 各 12 格 +
P 4 个留出格）按当前采集门重跑一遍，并用新帧重导出。

- 不新增人工标注；
- 不降门、不改预注册门限；
- 旧 attempt、旧 pool 产物全部保留（`stale/`）；
- 本批只做采集/导出，不训练、不晋级模型。

## 2. 命令与执行

```
.venv\Scripts\python.exe scripts/m5_proving_capture.py --build-sites
.venv\Scripts\python.exe scripts/m5_proving_capture.py --run-site --site S2 --reclaim
.venv\Scripts\python.exe scripts/m5_proving_capture.py --run-all --reclaim
# 逐格导出（--built 取该格当前 attempt 的 probe.built.json）
.venv\Scripts\python.exe scripts/m5_proving_export.py --site <site> --cell <cell> \
    --built logs/m5_seg/proving_capture/<site>/<cell>/<attempt>/probe.built.json --force
```

- `--build-sites` 重建的 site JSON 含 `scene.length_m=50.0`（§6.3）；
- 全量采集 40 格顺序执行，单实例；每格结束按 PID 差集清理引擎；
- S2 先单独跑 12 格验证采集门，确认产出/清理后再跑全量。

## 3. 采集结果

- **40/40 格 `status=ok`**，每格 27 帧（门限 ≥20）；
- **40/40 `env.valid=true`**：TOD 请求与读回一致、天气独立读回匹配；
- **40/40 最新 attempt 全合规**：
  `ownership_verified=true`、`engine_cleanup_ok=true`、
  `engine_sweep_ok=true`、`engine_gone=true`、
  `frame_verification.valid=true`、`attempt_result.status=EVIDENCE_READY`；
- 采集结束后无 BeamNG 进程残留（`Get-Process BeamNG*` 计数 0）；
- S2 单独验证轮：12/12 `ok`、27 帧/格、清理字段全 True。

历史 attempt 中 17 个不合规记录（11-07～11-10，含 1 个
`ownership_unverified`）按“失败/隔离证据保留”原样未动；本批没有新增
不合规 attempt。

## 4. 导出结果

40/40 格重导出成功（`--force`；旧 npz/manifest 移入 `stale/`，不删除）。

执行偏差：首轮批量导出时，格清单由 Windows 文本模式写入，行尾 `\r`
被 bash 读进 `--built` 路径，40 格全部立即失败（未写任何产物）；用
`tr -d '\r'` 清理清单后重跑 39 格成功（S1/dawn_rain 已先单独导出验证）。
最终 40/40 均有新 manifest。

- 总入池：**272 帧**（train 245 + P holdout 27）；
- 全部 manifest：`schema=proving_pool_v2`、`pool_status=pilot`、
  `training_qualified=false`；
- 每格 manifest 的 `frames_source` 指向本轮 `capture.json` 的同一个
  `attempt_*`，逐格核对 0 处不一致。

| 站点 | 格 | kept | rejected |
| --- | --- | ---: | ---: |
| S1 | dawn_clear | 18 | 9 |
| S1 | dawn_fog | 0 | 27 |
| S1 | dawn_rain | 0 | 27 |
| S1 | dusk_clear | 1 | 26 |
| S1 | dusk_fog | 0 | 27 |
| S1 | dusk_rain | 0 | 27 |
| S1 | night_clear | 8 | 19 |
| S1 | night_fog | 0 | 27 |
| S1 | night_rain | 0 | 27 |
| S1 | noon_clear | 18 | 9 |
| S1 | noon_fog | 0 | 27 |
| S1 | noon_rain | 16 | 11 |
| S2 | dawn_clear | 25 | 2 |
| S2 | dawn_fog | 0 | 27 |
| S2 | dawn_rain | 0 | 27 |
| S2 | dusk_clear | 8 | 19 |
| S2 | dusk_fog | 0 | 27 |
| S2 | dusk_rain | 0 | 27 |
| S2 | night_clear | 10 | 17 |
| S2 | night_fog | 0 | 27 |
| S2 | night_rain | 0 | 27 |
| S2 | noon_clear | 27 | 0 |
| S2 | noon_fog | 0 | 27 |
| S2 | noon_rain | 25 | 2 |
| S3 | dawn_clear | 22 | 5 |
| S3 | dawn_fog | 0 | 27 |
| S3 | dawn_rain | 0 | 27 |
| S3 | dusk_clear | 5 | 22 |
| S3 | dusk_fog | 0 | 27 |
| S3 | dusk_rain | 0 | 27 |
| S3 | night_clear | 8 | 19 |
| S3 | night_fog | 0 | 27 |
| S3 | night_rain | 0 | 27 |
| S3 | noon_clear | 27 | 0 |
| S3 | noon_fog | 0 | 27 |
| S3 | noon_rain | 27 | 0 |
| P | dusk_clear | 0 | 27 |
| P | night_clear | 3 | 24 |
| P | noon_clear | 12 | 15 |
| P | noon_rain | 12 | 15 |

## 5. 判读与边界

1. **导出产出的结构与旧池一致**：clear 与 noon_rain 有帧入池，fog/rain
   几乎全拒。主拒因仍是低照度下漆色连通域纵向跨度不足
   （`*_component_span_or_missing`），与
   `T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md` §31 的结论一致：
   这是低照度物理可见性上限，不是本轮采集/门禁回归。
2. **本批没有改变训练结论**。V2 混练实验（9 站 × 5 格、737 帧）已在
   2026-11-11 完成两 seed × 四折，结论是原域无增益（中位 −2.2pp）、
   P 折 +2.5pp < +5pp 门，`training_qualified` 保持 false（见
   `T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md` §43）。本批 40 格
   重采不重开第 6 步，也不据此训练。
3. **V2 训练集未受影响**：`logs/m5_seg/trainset_t16v2/` 是自包含副本，
   manifest 逐帧保留 `source_sha256`；旧 pool 产物在 `stale/` 保留。
4. **统计边界**：每格只跑一轮，不能给方差/稳定率；这是采集与导出
   证据，不是驾驶能力结论。

## 6. 产物

- 采集：`logs/m5_seg/proving_capture/<site>/<cell>/attempt_*/`
- 采集汇总：`logs/m5_seg/proving_capture/<site>/<cell>/capture.json`
- 采集批日志：`logs/m5_seg/proving_capture_runall_20261112.log`
- 池：`logs/m5_seg/proving_pool/<site>/<cell>/manifest.json`
- 旧池证据：`logs/m5_seg/proving_pool/<site>/<cell>/stale/`
- 导出批日志：`logs/m5_seg/proving_export_runall_20261112.log`

运行时产物在 `logs/`（gitignored），本文只记录结果与路径。
