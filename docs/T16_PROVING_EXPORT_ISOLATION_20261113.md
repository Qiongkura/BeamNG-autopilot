# T16 导出隔离证据与残差门口径（2026-11-13）

> 范围：`scripts/m5_proving_export.py` 与其测试。本文记录
> 2026-11-13 的隔离修复和残差门口径审计；**不重导出、不改历史
> manifest/隔离文件/训练池、不改门限判定**。

## 1. 风险

### 1.1 同名拒帧覆盖隔离证据

旧导出把拒帧直接写到 `pool/<site>/<cell>/quarantine/<帧名>`。
不同 attempt 常使用相同的 `frame_*.npz` 名称；重复导出同一格时，
同名拒帧可能覆盖既有失败证据。旧 manifest 也不一定记录唯一
路径，事后无法判断是否发生过覆盖。

### 1.2 像素门与米制门不一致

导出 manifest 曾记录像素残差阈值（1.0/2.0 px），而代码实际用
米制残差（0.080/0.160 m）判定。两者不是已验证的等价口径；
按像素门审计会误判“为什么这帧被拒/没被拒”。

## 2. 已实施的隔离修复（commit `13f2bd3`）

### 2.1 每次导出唯一隔离目录

- 每个格导出时创建
  `quarantine/export_<随机后缀>/`（`tempfile.mkdtemp`）；
- 拒帧写入该目录，manifest 的 `rejections[].quarantine_file`
  保存**相对格目录**的路径；
- 同一 attempt 重复导出、不同 attempt 同名帧，都会落到不同
  目录，不覆盖；
- `--force` 只把格目录顶层的旧 `*.npz` 和 `manifest.json` 移入
  `stale/`，不会移动或删除 `quarantine/`；历史隔离文件原地保留。

### 2.2 stale 目录不碰撞

`stale/` 归档目录也用 `tempfile.mkdtemp` 创建（时间前缀 + 随机
后缀），同一秒内多次 `--force` 不会合并/覆盖。

### 2.3 测试覆盖

`tests/test_proving_export.py` 共 35 项通过（2026-11-15 复核；本文
初稿写 34 项，其后 `ab3d41f` 的 Stage 4c 门协议新增 1 项），其中：

- `test_export_refuses_overwrite_and_force_preserves_quarantine`：
  无 `--force` 拒绝覆盖；`--force` 后历史 quarantine 字节不变；
- `test_repeated_export_preserves_same_named_quarantine_and_stale`：
  跨 attempt 同名拒帧得到 3 个不同路径，历史
  `quarantine/frame_00000.npz` 保留，`stale/` 两次归档不碰撞；
- `test_export_cell_writes_pool_with_provenance`：manifest 记录
  实际米制门、像素门“仅诊断”、协议状态；
- `test_export_refuses_bad_frame_manifest_before_touching_pool`：
  帧清单无效时在写池前拒绝。

## 3. 残差门的当前实际口径

### 3.1 判定用米制

代码实际判定：

```
left_residual_med_max_m = 0.080
left_residual_max_m     = 0.160
```

像素残差（`left_residual_med_px`、`left_residual_max_px`）只写入
`metrics` 供审计，**不参与** `reasons`/`ok`。manifest 的
`gates` 明确记录：

```
left_residual_med_max_m: 0.080
left_residual_max_m: 0.160
left_residual_method: pixel_distance_times_depth_over_fx
left_residual_pixel_thresholds_diagnostic_only: {median_px: 1.0, max_px: 2.0}
left_residual_protocol_status: pixel_to_metric_approval_unverified
```

### 3.2 不能声称符合原像素门

“米制门 = 原像素门”的换算/审批没有被验证。当前状态是
**未解决**：

- 不把像素阈值当判定依据；
- 不因米制门通过就声称原像素门通过；
- 不修改历史导出判定来“对齐”像素门；
- 若协议 owner 要求恢复像素门或批准换算，需另立预注册并
  重跑对照，不能在本轮静默改门。

## 4. 历史证据边界

- 本次修复只影响**修复后**的新导出；没有重导出任何历史 attempt。
- 无法从现有产物推断过去是否发生过同名覆盖；不能声称“历史
  隔离证据完整”，也不能删除/重写任何 `quarantine/`、
  `stale/` 或旧 `manifest.json`。
- 训练池未重建、未消费；`training_qualified=false` 不变。
- 现有池/manifest 的判定仍按当时米制门执行；本文不追溯修改。

## 5. 结论

- 隔离覆盖风险已在**新导出路径**上消除：每次导出唯一目录、
  manifest 记录相对路径、`--force` 不碰 quarantine。
- 像素门/米制门不一致已**显式记录**，不再伪装成同一口径；
  协议状态保持 `pixel_to_metric_approval_unverified`。
- 历史是否发生覆盖仍 `UNKNOWN`；不重导出、不删除证据。
