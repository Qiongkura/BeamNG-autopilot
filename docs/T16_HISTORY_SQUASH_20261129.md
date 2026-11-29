# 历史压缩与推送记录（2026-11-29）

## 1. 做了什么

把 `fix/round3-hardening-20260921` 上 **485 个未推送提交**压缩为 **22 个**，
每个提交只动一个模块（符合 `AGENTS.md`「提交纪律」与
`scripts/check_commit_scope.py` 的可执行规则）。

| 项 | 前 | 后 |
|---|---|---|
| 提交数（相对 origin） | 485 | **22** |
| 文件改动 | 434 | 434 |
| 树哈希 | `4423703b…` | **`4423703b…`（完全一致）** |

**树哈希逐位相同**，说明压缩只重写了历史，没有改变任何文件内容。

## 2. 为什么可以安全压缩

| 前提 | 验证 |
|---|---|
| 485 个提交全线性、0 个 merge commit | `git rev-list --merges --count` = 0 |
| `origin/fix/round3-hardening-20260921` 是严格祖先 | `git merge-base --is-ancestor` = YES |
| 推送无需 force | 实际推送 `f0549c8..40d7ae8`，快进 |

因为是快进推送，**GitHub 上原有的 485 个提交对象仍然可达**（由备份分支保护），
没有发生任何历史丢失。

## 3. 文档里的 SHA 引用不会断

本仓库文档大量按短 SHA 引用提交（如 `74f8cca`、`e784119`、`d3c400f`）。
统计：**485 个提交中有 109 个被文档引用，共 153 处**。

压缩会重写这些 SHA。为保住引用，压缩前先建备份分支并推到远端：

```
c497a6b4a7bb5bf8c2c7c7d26d40c018b61f6c73  refs/heads/backup/pre-squash-1129
```

**`backup/pre-squash-1129` 指向压缩前的原始 tip**，所有旧 SHA 在 GitHub 上
依然可达，文档里的引用可以正常追溯。

## 4. 22 个压缩提交

按依赖顺序（底层模块在前，文档最后）：

| # | 提交 | 模块 | 文件 |
|---|---|---|---|
| 1 | `94d5044` | `road_perception` | 13 |
| 2 | `b04fc73` | `beamng_autopilot/vision` | 5 |
| 3 | `522ad89` | `beamng_autopilot/drive` | 5 |
| 4 | `81314e7` | `beamng_autopilot/planner` | 4 |
| 5 | `bcec0fa` | `beamng_autopilot/lane` | 2 |
| 6 | `14aa0a9` | `beamng_autopilot/planning` | 2 |
| 7 | `a628ddf` | `beamng_autopilot/occupancy.py` | 1 |
| 8 | `7fa3f59` | `beamng_autopilot/vehicle_body.py` | 1 |
| 9 | `fae22c8` | `beamng_autopilot/temporal.py` | 1 |
| 10 | `8eba2d0` | `beamng_autopilot/obstacle_risk.py` | 1 |
| 11 | `c27a363` | `beamng_autopilot/safety_monitor.py` | 1 |
| 12 | `1c635cd` | `beamng_autopilot/runtime.py` | 1 |
| 13 | `ac6eb72` | `beamng_autopilot/fsd_stack.py` | 1 |
| 14 | `f291abe` | `beamng_autopilot/fsd_drive.py` | 1 |
| 15 | `bf77132` | `beamng_autopilot_tech` | 1 |
| 16 | `0a1b8a8` | `assets` | 1 |
| 17 | `6a43e57` | 启动训练总览面板.vbs | 1 |
| 18 | `40d7ae8` | 启动道路标线识别工作台.vbs | 1 |
| 19 | `f62e121` | `AGENTS.md` | 1 |
| 20 | `ada6876` | `scripts` | 68 |
| 21 | `1104c04` | `tests` | 94 |
| 22 | `fac189a` | `docs` | 228 |

## 5. 压缩后的门禁

| 检查 | 结果 |
|---|---|
| `git diff backup/pre-squash-1129 HEAD` | **空**（树完全一致） |
| `check_commit_scope.py`（22 个提交） | **OK - 每个提交只动一个模块** |
| `m5_debt_meter.py --check` | OK - 没有新增债务 |
| `m5_docs_index.py --check` | OK：528 篇 |
| `w_body_near` / `REASON_REJOIN` | 各 0 处（回滚保留） |
| `temporal.py` 相对 `b8ce95b` | 无改动（约束遵守） |

## 6. 待决定：`main` 分支

`main` 是分叉的老线，与本次工作无关：

| | 数 |
|---|---|
| `origin/main` 独有 | 186 |
| 本地 `main` 独有 | 18 |
| `fix/round3-hardening` 独有 | 662 |

本地 `main` 领先远端 18 个提交（`175a8b0`..`21c32ab`，均为 round-3 时期的
早期工作）。**未推送**，等你决定是否合并、推送或废弃。
