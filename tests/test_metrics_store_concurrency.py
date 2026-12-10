"""并发写入的回归测试：多线程同时 append，seq 必须唯一且连续。

复现的缺陷（2026-12-10）：``MetricsStore.append`` 没有锁，而
``SystemSampler`` 的后台采样线程与训练主线程会同时写同一个
``metrics.jsonl``。两条记录从同一个文件尾分配 ``seq``，前端按 seq 去重就会
丢记录；实测 30 次两线程并发写，24 次出现重复序号。本测试把该场景固定下来。
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamng_autopilot.experiments.metrics import MetricsStore


def test_concurrent_appends_get_unique_contiguous_seq(tmp_path):
    store = MetricsStore(tmp_path / "run")
    n_threads, per_thread = 4, 40
    errors: list[BaseException] = []

    def write(kind: str) -> None:
        try:
            for i in range(per_thread):
                store.append({"kind": kind, "i": i, "pad": "x" * 200})
        except BaseException as exc:        # noqa: BLE001 - 线程异常要带回主线程
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(f"k{t}",))
               for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    recs, problems = store.read()
    assert problems == []
    total = n_threads * per_thread
    assert len(recs) == total
    seqs = [r["seq"] for r in recs]
    assert seqs == list(range(1, total + 1)), (
        f"{len(seqs) - len(set(seqs))} duplicate seq values")
