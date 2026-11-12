# T16 试车场静止条件实验：§6.4 复核（2026-11-12）

## 1. 目的与判据

`TRANSITION_20261107.md` §6.4 要求重算 12 格条件矩阵，并补上旧评分器缺的
两件事：

1. **请求时刻 vs 引擎读回**（容差 60s），不一致 → UNKNOWN；
2. **天气独立读回**（`core_weather.getCurrentWeatherPreset()`），查询失败或
   与请求不符 → UNKNOWN；clear 的引擎状态允许是 nil，但必须记录查询成功
   （`weather_readback_ok=1`）。

门限、配置、模型 pin 全部沿用预注册，未调整：

- `true_rate ≥ 0.80`、`cert_both ≥ 0.80`、`ticks ≥ 8`；
- `BEAMNG_CV_WHITE=0`、`BEAMNG_LINE_MERGE=0`、`BEAMNG_PAIR_WIDTH_NEAR=1`；
- 场景 `logs/m5_seg/gridmap_scene.json`，模型
  `logs/m5_seg/seg_model_v28_sslA/best.pt`。

## 2. 采样协议修正

预注册 §2 要求“每格 12 tick（静止、无 goal）”。旧 runner 实际带默认 goal、
只跑 1s；本轮回溯发现两处实现错误并修正：

- 探针的 `--no-goal` 是 `BooleanOptionalAction` 且 `default=True`，**显式传
  `--no-goal` 会把它设成 False**（反而生成 60m goal）。修正为不传该 flag，
  只给 `--drive-seconds 12.0`（`36470d4`）。
- 探针调用 drive 时用 `capture_output=True`，BeamNG 继承管道后 `run()` 会等到
  超时；改为 stdout/stderr 直接写 `.run.log`（`36470d4`）。runner 也改成文件
  重定向并在每格结束后按 PID 差集清理引擎（`21c9d07`）。

实测 12 格车速最大 0.021 m/s，车辆保持在生成点（例如 dawn_clear 首末
`pos=[501.1, 500.0, 100.14]`），符合“静止”口径；每格 12 tick。

## 3. 结果

命令：

```
.venv\\Scripts\\python.exe scripts/m5_proving_conditions.py --run \
    --out-dir logs/m5_seg/proving_conditions_recheck_v4_20261112
.venv\\Scripts\\python.exe scripts/m5_proving_conditions.py --score \
    --out-dir logs/m5_seg/proving_conditions_recheck_v4_20261112
```

聚合：**PASS 6 / FAIL 6 / UNKNOWN 0**。

| 格 | 结果 | ticks | true | true_rate | cert_both | modes | TOD 请求/读回 | 天气请求/读回 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| dawn_clear | **PASS** | 12 | 12 | 1.000 | 1.000 | pair 12 | 06:30 / 06:29:59 | clear / nil（查询成功） |
| dawn_rain | **PASS** | 12 | 12 | 1.000 | 0.917 | pair 12 | 06:30 / 06:29:59 | rainy / rainy |
| dawn_fog | FAIL | 12 | 0 | 0.000 | 0.000 | none 12 | 06:30 / 06:29:59 | foggy_morning / foggy_morning |
| noon_clear | **PASS** | 12 | 12 | 1.000 | 1.000 | pair 12 | 12:00 / 12:00:00 | clear / nil（查询成功） |
| noon_rain | FAIL | 12 | 0 | 0.000 | 0.000 | none 12 | 12:00 / 12:00:00 | rainy / rainy |
| noon_fog | **PASS** | 12 | 12 | 1.000 | 1.000 | pair 12 | 12:00 / 12:00:00 | foggy_morning / foggy_morning |
| dusk_clear | **PASS** | 12 | 12 | 1.000 | 1.000 | pair 12 | 18:30 / 18:30:00 | clear / nil（查询成功） |
| dusk_rain | FAIL | 12 | 0 | 0.000 | 0.000 | no_markings 12 | 18:30 / 18:30:00 | rainy / rainy |
| dusk_fog | FAIL | 12 | 0 | 0.000 | 0.000 | none 12 | 18:30 / 18:30:00 | foggy_morning / foggy_morning |
| night_clear | **PASS** | 12 | 12 | 1.000 | 1.000 | pair 12 | 21:30 / 21:30:00 | clear / nil（查询成功） |
| night_rain | FAIL | 12 | 0 | 0.000 | 0.000 | no_markings 12 | 21:30 / 21:30:00 | rainy / rainy |
| night_fog | FAIL | 12 | 0 | 0.000 | 0.000 | none 12 | 21:30 / 21:30:00 | foggy_morning / foggy_morning |

**环境证据**：12/12 TOD 请求与读回一致（最大偏差 1s）；12/12 天气查询成功，
rain/fog 读回精确等于请求，clear 的 nil 均带 `weather_readback_ok=1`。
因此本轮没有 UNKNOWN。

## 4. 与旧表的关系

- 旧 12 格产物在**新判据**下全部 UNKNOWN（旧日志没有 `weather_readback_ok`，
  天气只有请求回声）；旧表 `PASS 2 / FAIL 10` 只能当历史结果，不能继续引用。
- 本轮不是“旧结果 + 新评分器重算”，而是按预注册静止口径**重跑**：
  - 旧 `dawn/dusk/night_clear` 的 FAIL 在本轮变为 PASS；
  - 旧 `dawn_rain` FAIL → 本轮 PASS；
  - `noon_clear`、`noon_fog` 维持 PASS；
  - `noon_rain`、`dusk_rain`、`night_rain`、`dawn_fog`、`dusk_fog`、
    `night_fog` 维持 FAIL。
- 差异的主要解释：旧 runner 带默认 goal/1s，多个格在放置阶段就失败
  （`placement not ready`），旧表把“放置失败/无标线”当成了感知失败；本轮
  无 goal、12s，车静止在生成点，放置链路有机会完成。旧结论“低照度 9 格
  全废”不成立为“低照度必然不可用”——**clear 的四个时刻本轮都 PASS**。

## 5. 判读与边界

- `clear`：dawn/noon/dusk/night 全部 12/12 `pair`，cert_both=1.0；在当前
  受控场地与模型 pin 下，低照度本身不是硬边界。
- `rain`：只有 dawn_rain PASS（cert 0.917），noon/dusk/night_rain 全 0，
  modes 为 `none`/`no_markings`；雨水预设与光照的交互仍需专门数据。
- `fog`：只有 noon_fog PASS；dawn/dusk/night_fog 全 0（modes `none`）。
  雾天不是单调随照度变化，不能只用“越暗越差”解释。
- **统计边界**：预注册只要求每格 1 轮，本轮没有重复，**不能**给出方差或
  稳定率；6/6 只是这一轮的结果。要声称稳定能力，需按预注册同配置重复。
- **能力边界**：这是静止放置/感知实验，不是驾驶能力；不能外推为
  “夜间/雨天可自动驾驶”。

## 6. 产物

- `logs/m5_seg/proving_conditions_recheck_v4_20261112/conditions_table.json`
- 每格 `.json`、`.jsonl`、`.run.log`、`.probe.log`、`.frames/`
- `run_manifest.json`（命令、git HEAD `36470d4`、配置、门限）
- 旧 12 格产物仍在 `logs/m5_seg/proving_conditions/`，未覆盖、未删除。

运行时产物在 `logs/`（gitignored），本文只记录结果与路径。
