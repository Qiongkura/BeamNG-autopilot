# m5_fsd_drive 收尾残留 9 个进程：根因与修复

> 日期：2026-12-01。Antigravity 裁定「这次不再顺延」。
> 关联：`T16_STAGE34_LIVE_20261201.md` §7、`T16_STAGE13_SIDE_GATE_NO_ROUTE_PREREG_20261126.md:234`。

## 1. 现象

每次 `m5_fsd_drive` 实车跑完，`session.json` 里都是：

```json
"cleanup": {"closed": false, "killed": [],
            "still_running": [4236, 8364, 12432, ...],
            "unverified": [{"pid": 4236, "why": "ownership unproven: no owned process handle"}, ...],
            "reason": "仍在运行：[...]（GPU 仍在被占用，后续计时会被污染）"}
```

三趟 s34 实车，每趟恰好 **9 个 PID**、PID 各不相同、`killed` 恒为空。
这个漏已经反复出现过：2026-10-05 采集侧（9 个实例）、2026-10-06 驾驶侧
（验收轮 9 个）、2026-11-26 阶段 13（实跑后打红资源门）。

## 2. 根因：两层都不做事

### 2.1 `connector.close()` 只断连接，从不关进程

`beamngpy` 的 `BeamNGpy.close()` 会 `quit_beamng()` 再
`kill_process_tree(self.process)`——**`self.process` 就是它自己 spawn 的 Popen
句柄**，这是唯一可信的所有权证明。但 `BeamNGConnector.close()` 因为
「`bng.close()` 在 attach 模式也会退出用户的游戏」，把整个方法写成了无条件
`bng.disconnect()`：

```python
# 修复前
with self.io_lock:
    self.bng.disconnect()      # 只掉 socket，游戏继续跑
```

于是**即使是自己起的游戏，也永远不关**。

### 2.2 `close_started_game()` 是空桩，永不动手

`experiments/collection.py:229` 的 `_owned_started_pids` 是第一行就把所有候选
丢进 `unverified` 的桩：

```python
def _owned_started_pids(started, images, launched_after):
    """Legacy timestamp filter; it does NOT prove process ownership."""
    return [], [{"pid": pid, "why": "ownership unproven: no owned process handle"}
                for pid in started]
```

注释说得对——PID 差集 + 创建时间确实不能证明归属。但它把「不能证明」直接
固化成「永不动手」，而 `close_started_game` 的 `closed` 又恒为 `False`。
**两层叠加的结果**：既没有关，报告里也读不出「关了没证明」还是「真的没关」。

## 3. 修复

### 3.1 所有权来自 Popen 句柄（`connector.py`）

`open()` 记录 beamngpy 是否真的 spawn 了进程：

```python
self.owns_process = getattr(self.bng, "process", None) is not None
```

`close()` 据此分流，并**返回**结果而不是悄悄吞掉：

| 场景 | 行为 | 返回 |
|---|---|---|
| attach 已有游戏 | `bng.disconnect()`，绝不碰用户的会话 | `{"closed": None}` |
| 自己起的游戏 | `bng.close()`（quit → `kill_process_tree`） | `{"closed": True}` |
| 自己起的、关失败 | 记日志、不上抛 | `{"closed": False, "reason": ...}` |

**这不是放宽任何安全门**：`owns_process` 只认 `bng.process`，也就是 beamngpy
自己持有的 Popen 句柄——比 PID 差集和创建时间**更严格**，它从物理上不可能
指向别人的进程。G06 的拒绝理由（PID 复用、用户并发开游戏）在这里不成立。

### 3.2 报告如实（`fsd_drive.py`）

```python
_close_rec = conn.close() or {"closed": None}
_run_record["connector_close"] = _close_rec
```

`close_started_game` 仍然保留，作为**残留核对**：它现在报告的是「还有没有
东西在跑」，而不是含糊的 `closed=False`。两个字段并列，报告能区分：

- `connector_close.closed=True` + `still_running=[]` → 真的关干净了
- `connector_close.closed=True` + `still_running=[...]` → 关了主进程，子进程还在
- `connector_close.closed=False` → 关的动作本身失败了（有 `reason`）
- `connector_close.closed=None` → attach 模式，本来就不该关

## 4. 为什么不改 `close_started_game` 的 `closed` 语义

试过把 `closed` 改成「没有新进程在跑」，被既有 7 个用例否掉：
`test_cleanup_waits_for_authoritative_exit_after_taskkill` 与
`test_vanished_child_is_not_killed_or_treated_as_live_unverified` 明确要求
「进程自己消失了」也**不算 closed**——因为 `closed` 的意思是「我们终结了它」，
不是「它不在了」。改成前者会变成另一种误导。所以修在根上（连接层），
`closed` 语义保持不动。

## 5. 验证

| 项 | 结果 |
|---|---|
| 新增连接层用例 | 4 个（attach 不退、自己起才 kill、kill 失败要报、所有权来自 Popen） |
| 变异验证 | 回滚 `connector.py` → 4/4 变红；恢复 → 全绿 |
| `fsd_drive` 接线用例 | `test_fsd_drive_records_the_connector_close_verdict` |
| 债务棘轮 | OK（`except_exception` 331，未增长） |
| 既有用例 | `test_fsd_drive_cleanup_closes_the_game_it_started` 仍绿 |

## 6. 遗留

- 本轮修复**没有实车验证**（下次实车才看得到 `connector_close.closed=True`
  与 `still_running=[]`）。在拿到实证之前，不得声称「残留问题已解决」，
  只能说「根因已修、离线证据齐全」。
- `T16_AUTONOMOUS_LEARNING_ROADMAP_20260927.md:593` 与
  `T16_E4_SECOND_MAP_RESULT_20261007.md:61` 记的是采集侧的人工善后，
  采集入口是否也走 `BeamNGConnector` 需要在下次采集后核对一次。
