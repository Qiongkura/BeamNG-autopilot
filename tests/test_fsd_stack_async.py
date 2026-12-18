"""Async heavy heads (plan phase A4): perception overruns must not block.

The load-bearing contract: a slow semantic/YOLO head costs FRESHNESS, not
control cadence - ``FSDStack.tick`` never waits for a head, serves the
newest available output, and reports its honest age.  Strict mode keeps
the semantic lane synchronous, because a stale semantic fail-closes the
car there (the same rule the tick-budget governor already enforces).
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import beamng_autopilot.fsd_stack as fs
from beamng_autopilot.fsd_stack import (
    ASYNC_HEAD_TIMEOUT_S,
    FSDStack,
    FSDTick,
    _async_allowed,
)


@pytest.fixture(autouse=True)
def _enable_async(monkeypatch):
    """The async worker path is opt-in; these tests exercise it.

    Two switches on purpose: the heads (object/semantic) and the LiDAR
    clustering shared ``ASYNC_HEADS_ENABLED`` until stage 23A, and turning
    that one on also moved the semantic head - whose staleness fail-closes
    the car.  They are separate now, so a test wanting both must say so.
    """
    monkeypatch.setattr(fs, "ASYNC_HEADS_ENABLED", True)
    monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", True)
from beamng_autopilot.vision.hydra import HydraNet, TaskOutput


class _StubRange:
    def scan(self, pos):
        from beamng_autopilot.perception import Obstacle
        from beamng_autopilot.runtime import RangeSample
        return RangeSample(
            obstacles=[Obstacle(x=6.0, y=0.0, half_w=1.0, half_h=1.0,
                                category="lidar")],
            ray_hits=[(6.0, -1.0), (6.0, 1.0)])


class _StubRing:
    role = "front_main"

    def grab_ring(self):
        from beamng_autopilot.vision.projection import CameraModel
        model = CameraModel(np.array([0.0, 1.0, 1.4]),
                            np.array([0.0, 0.9999, -0.02]),
                            np.array([0.0, 0.02, 0.9999]), 65.0, 160, 120)
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        return {"front_main": (frame, model)}

    def close(self):
        return None


class _StubConn:
    def get_state(self):
        class S:
            pos = np.array([0.0, 0.0, 0.0])
            heading = 0.0
            speed = 5.0
        return S()


class _SlowHead:
    """A head that takes far longer than a control tick (like UNet/YOLO)."""

    def __init__(self, name: str, seconds: float, boom: bool = False):
        self.name = name
        self.seconds = float(seconds)
        self.boom = bool(boom)
        self.runs = 0

    def run(self, ctx):
        self.runs += 1
        time.sleep(self.seconds)
        if self.boom:
            raise RuntimeError("head exploded")
        h, w = ctx.frame_rgb.shape[:2]
        return TaskOutput(masks={"road": np.ones((h, w), dtype=bool)},
                          meta={"markings": [1], "slow_head": self.name})


def _stack(*heads) -> FSDStack:
    st = FSDStack.__new__(FSDStack)
    st.conn = _StubConn()
    st.ring = _StubRing()
    st.mode = "tech-stub"
    st.range_prov = _StubRange()
    st.hydra = HydraNet()
    for head in heads:
        st.hydra.add(head)
    from beamng_autopilot.planning import Constraints
    st.constraints = Constraints(w_collision=5.0, w_curvature=0.5,
                                 w_lane_align=1.0)
    st.grid_n, st.grid_res = 60, 0.5
    st._head_workers = {}
    st._head_async = set()
    # reset_temporal() touches these on a __new__-built stub
    st._lane_fusion_state = {}
    st.tracker = None
    st.fmap = None
    st._last_range = None
    st._last_range_t = 0.0
    st._range_skip = 0
    st._lane_ref_prev = None
    st._lane_ref_hold_t = 0.0
    return st


# ---------------------------------------------------------------------------
# eligibility
# ---------------------------------------------------------------------------

def test_object_head_is_async_in_both_modes() -> None:
    assert _async_allowed("object", strict=True)
    assert _async_allowed("object", strict=False)


def test_semantic_head_is_synchronous_in_strict_mode() -> None:
    """Strict mode's lateral input may never be served from a worker.

    A stale semantic lane reads as "stale sensor" and fail-closes the
    car, which is exactly what the budget governor refuses to cause.
    """
    assert not _async_allowed("semantic", strict=True)
    assert _async_allowed("semantic", strict=False)


def test_other_heads_stay_synchronous() -> None:
    assert not _async_allowed("traffic", strict=False)
    assert not _async_allowed("topology", strict=False)


def test_async_is_off_by_default(monkeypatch) -> None:
    """Default OFF: a behaviour-changing default needs live evidence."""
    monkeypatch.setattr(fs, "ASYNC_HEADS_ENABLED", False)
    monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", False)
    assert not _async_allowed("object", strict=False)
    assert not _async_allowed("semantic", strict=False)


# ---------------------------------------------------------------------------
# the tick never waits
# ---------------------------------------------------------------------------

def test_slow_head_does_not_block_the_tick() -> None:
    slow = _SlowHead("object", 0.4)
    st = _stack(slow)
    t0 = time.perf_counter()
    out1 = st.tick()
    first = time.perf_counter() - t0
    assert isinstance(out1, FSDTick)
    assert first < 0.25, f"tick waited for the slow head: {first:.3f}s"
    # first tick has no output yet - honest "unknown", not a fake age
    assert out1.meta["head_age_s"]["object"] is None
    # a second tick still does not wait, and now reports the age
    t1 = time.perf_counter()
    out2 = st.tick()
    assert time.perf_counter() - t1 < 0.25
    assert "object" in out2.meta.get("head_async", [])
    # once the job lands, a later tick adopts it
    assert st._head_workers["object"].join(timeout=3.0)
    out3 = st.tick()
    assert "object" in out3.head_outputs
    assert out3.meta["head_age_s"]["object"] is not None


def test_async_head_failure_degrades_without_stopping_the_tick() -> None:
    boom = _SlowHead("object", 0.0, boom=True)
    st = _stack(boom)
    st.tick()
    assert st._head_workers["object"].join(timeout=3.0)
    out = st.tick()
    assert isinstance(out, FSDTick)
    assert "head exploded" in str(st.hydra.errors.get("object", ""))
    # the head stays due each tick, so it is re-submitted and fails again
    assert st._head_workers["object"].errors >= 1


def test_worker_health_is_published_for_telemetry() -> None:
    slow = _SlowHead("object", 0.05)
    st = _stack(slow)
    st.tick()
    assert st._head_workers["object"].join(timeout=3.0)
    out = st.tick()
    digest = out.meta.get("head_worker", {}).get("object")
    assert digest is not None
    assert digest["submitted"] >= 1
    assert digest["completed"] >= 1
    assert ASYNC_HEAD_TIMEOUT_S > 0.0


def test_async_head_failure_message_is_published() -> None:
    """The age says a head went stale; only the message says WHY.

    2026-09-20 town runs: the object head's age climbed to 113 s and the
    telemetry could not tell a crashed head from a merely slow one.
    """
    boom = _SlowHead("object", 0.0, boom=True)
    st = _stack(boom)
    st.tick()
    assert st._head_workers["object"].join(timeout=3.0)
    out = st.tick()
    assert "head exploded" in str(
        out.meta.get("head_errors", {}).get("object", ""))


def test_sync_head_failure_message_is_published(monkeypatch) -> None:
    """The synchronous path records the same message, in the same tick."""
    monkeypatch.setattr(fs, "ASYNC_HEADS_ENABLED", False)
    monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", False)
    st = _stack(_SlowHead("object", 0.0, boom=True))
    out = st.tick()
    assert "head exploded" in str(
        out.meta.get("head_errors", {}).get("object", ""))


def test_strict_mode_keeps_semantic_synchronous_and_creates_no_worker() -> None:
    sem = _SlowHead("semantic", 0.0)
    st = _stack(sem, _SlowHead("object", 0.0))
    st.strict_sensor = True
    st.tick()
    assert "semantic" not in st._head_workers, \
        "strict semantic lane must stay synchronous"
    assert "object" in st._head_workers
    st._head_workers["object"].join(timeout=3.0)


def test_teleport_drops_a_pre_teleport_async_result() -> None:
    """A result computed at the old pose must never be adopted."""
    slow = _SlowHead("object", 0.2)
    st = _stack(slow)
    st.tick()
    assert st._head_workers["object"].join(timeout=3.0)
    st.reset_temporal()
    out = st.tick()
    # the pre-teleport result was drained, so this tick serves none of it
    assert out.meta["head_age_s"]["object"] is None


class _StatefulSlowHead(_SlowHead):
    """Writes internal state at the END of a slow run (teleport race)."""

    def __init__(self):
        super().__init__("object", 0.)
        self.state = None
        self.resets = 0
        self.started = threading.Event()
        self.finish_old = threading.Event()
        self.start_states = []

    def run(self, ctx):
        self.runs += 1
        self.start_states.append(self.state)
        if self.runs == 1:
            self.started.set()
            assert self.finish_old.wait(5.)
            self.state = "stale-pose"
        h, w = ctx.frame_rgb.shape[:2]
        return TaskOutput(masks={"road": np.ones((h, w), dtype=bool)},
                          meta={"slow_head": self.name})

    def reset(self):
        self.resets += 1
        self.state = "reset"


@pytest.mark.parametrize("finish_during_poll", [False, True])
def test_teleport_while_running_and_pending_drops_both(monkeypatch, finish_during_poll) -> None:
    """The running job cannot be killed, but neither job may land.

    The runner's generation fence drops the old result; the pending job
    is discarded outright; a head whose slow run writes internal state
    is reset again before its next post-teleport output is accepted.
    """
    slow = _StatefulSlowHead()
    st = _stack(slow)
    st.object_every_n = 1
    st.tick()
    assert slow.started.wait(3.)
    runner = st._head_workers["object"]
    assert runner.busy
    pending_token = runner.submit(lambda: "pending-old-pose")
    assert runner.has_pending
    assert "object" in st._last_heads or runner.busy

    st.reset_temporal()
    assert not runner.has_pending
    assert st._last_heads == {}
    assert getattr(st, "_range_job_t", 0.0) == 0.0
    # The head was reset immediately, but the old run can still write;
    # the tick while it is busy serves nothing.
    assert st.tick().meta["head_age_s"]["object"] is None
    assert runner.busy
    poll = runner.poll

    def finish():
        slow.finish_old.set()
        assert runner.join(timeout=3.)
        assert slow.state == "stale-pose"
        assert runner.discarded == 1
        assert poll() is None

    with monkeypatch.context() as staged:
        if finish_during_poll:
            # Complete between the first reset check and head dispatch.
            staged.setattr(runner, "poll", finish)
        else:
            finish()
        out = st.tick()
    assert runner.join(timeout=3.)
    assert slow.start_states == [None, "reset"]
    assert slow.state == "reset"
    assert out.meta["head_age_s"]["object"] is None
    assert runner.discarded == 1
    assert runner.poll().ok
    assert pending_token > 0


# ---------------------------------------------------------------------------
# range split (LiDAR fetch/cluster decoupling, plan A4)
# ---------------------------------------------------------------------------

class _SplitRange:
    """RangeProvider stub with the two-phase split and a slow CPU half."""

    range_split = True

    def __init__(self, cpu_seconds: float = 0.4):
        self.cpu_seconds = float(cpu_seconds)
        self.fetches = 0
        self.processes = 0

    def _points(self):
        from beamng_autopilot.perception import Obstacle
        from beamng_autopilot.runtime import RangeSample
        return RangeSample(
            obstacles=[Obstacle(x=6.0, y=0.0, half_w=1.0, half_h=1.0,
                                category="lidar")],
            ray_hits=[(6.0, -1.0), (6.0, 1.0)])

    def fetch(self, pos, ego_vid=None, radius: float = 55.0):
        self.fetches += 1
        return {"pos": np.asarray(pos, dtype=float).copy()}

    def process(self, payload, pos, ego_vid=None,
                radius: float = 55.0):
        self.processes += 1
        time.sleep(self.cpu_seconds)
        return self._points()

    def scan(self, pos, ego_vid=None, radius: float = 55.0):
        return self._points()


def test_async_range_does_not_block_the_tick() -> None:
    """A 400 ms clustering must not cost the tick 400 ms - from the 2nd tick.

    阶段 23A：第一帧必须同步付一次完整扫描（``_range_async_step`` 在
    ``_last_range is None`` 时无缓存可服务，返回 None 会让调用方 raise）。
    这是有意的、一次性的代价：开局那一帧本来也没有"上一帧的结果"可用。
    从第二帧起聚类进 worker，tick 不再等它。
    """
    prov = _SplitRange(cpu_seconds=0.4)
    st = _stack(_SlowHead("object", 0.0))
    st.range_prov = prov
    out0 = st.tick()                     # first sample: synchronous by design
    assert out0.meta["range_sched"]["state"] == "first_sample"
    assert out0.ray_hits, "首帧必须拿到样本"
    t0 = time.perf_counter()
    out = st.tick()
    took = time.perf_counter() - t0
    assert took < 0.3, f"tick waited for the clustering: {took:.3f}s"
    assert out.meta.get("range_async") == 1
    assert prov.fetches == 1, "首帧的 scan() 不计 fetch；这一帧必须 fetch 一次"
    assert prov.processes == 1, "首帧同步 process 一次，第二帧的进 worker"
    # the worker result lands and a later tick adopts it
    assert st._range_worker.join(timeout=5.0)
    out2 = st.tick()
    assert out2.ray_hits == [(6.0, -1.0), (6.0, 1.0)]
    assert out2.meta["range_age_s"] is not None


@pytest.mark.parametrize("skip", [0, 1])
def test_sync_range_age_includes_scan_latency_and_forced_scan_latency(monkeypatch, skip):
    from beamng_autopilot.runtime import RangeSample

    clock = [1000.0]
    monkeypatch.setattr(fs.time, "time", lambda: clock[0])
    monkeypatch.setattr(fs, "ASYNC_HEADS_ENABLED", False)
    monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", False)
    st = _stack()
    monkeypatch.setattr(fs, "SCHED_KEEPALIVE_ENABLED", True)
    st._range_skip = skip
    st._last_range = RangeSample()
    st._last_range_t = 998.0

    def scan(pos):
        clock[0] += 0.7
        return RangeSample(ray_hits=[(6, 0)], meta={"source_poll_started_t": 1000.0})

    st.range_prov.scan = scan
    out = st.tick()
    assert st._last_range_t == 1000.0
    assert out.meta["range_age_s"] == pytest.approx(0.7)
    assert out.meta["range_timing"]["source_poll_started_t"] == 1000.0
    assert out.meta["range_age_basis"] == "poll_start_proxy"
    if skip:
        assert out.meta["range_sched"]["state"] == "keepalive_forced"


def test_async_range_source_time_precedes_slow_fetch_and_worker_queue(monkeypatch):
    from types import SimpleNamespace
    from beamng_autopilot.runtime import RangeSample

    clock = [1000.0]
    monkeypatch.setattr(fs.time, "time", lambda: clock[0])
    sample = RangeSample(meta={"source_poll_started_t": 1000.0})

    class Runner:
        busy = False
        result = None

        def poll(self):
            result, self.result = self.result, None
            return result

        def submit(self, *args):
            self.busy = True

    runner = Runner()
    st = _stack()
    st._range_worker = runner
    st.range_prov = _SplitRange(0)
    # 阶段 23A：首帧同步播种缓存，之后才走 runner（在 1000.0 提交）。
    st._last_range = sample
    st._last_range_t = 1000.0

    def fetch(pos):
        clock[0] += 0.5
        return {"pos": pos}

    st.range_prov.fetch = fetch
    _, _, sched = st._range_async_step(np.zeros(3), None, 1000, [])
    assert sched["state"] == "async_submitted"
    assert st._range_job_t == 1000.0  # Before half a second of IO.
    clock[0] += 0.7  # Worker compute and queue waiting.
    runner.result = SimpleNamespace(ok=True, value=sample, duration_s=0.4)
    result, _, sched = st._range_async_step(np.zeros(3), None, 1000, [])
    assert result is sample
    assert st._last_range_t == 1000.0
    assert sched["age_s"] == pytest.approx(1.2)


def test_motion_compensation_retains_source_metadata_without_sharing_top_level():
    from beamng_autopilot.runtime import RangeSample

    sample = RangeSample(meta={"source_poll_started_t": 1000, "process_ms": 40})
    compensated = fs.compensate_range_motion(sample, 0.5)
    assert compensated.meta == sample.meta
    compensated.meta["process_ms"] = 99
    assert sample.meta["process_ms"] == 40


def test_range_worker_health_is_published_for_telemetry() -> None:
    """A wedged clustering worker must be visible, not only its age.

    ``range_age_s`` is what trips the stale verdict; without the runner's
    busy / in_flight_s / submitted counters, a worker stuck in flight for
    a whole run looks exactly like one that is merely slow.
    """
    prov = _SplitRange(cpu_seconds=0.05)
    st = _stack(_SlowHead("object", 0.0))
    st.range_prov = prov
    st.tick()                            # 阶段 23A：首帧同步播种缓存
    out = st.tick()                      # 这一帧才提交给 worker
    digest = out.meta.get("range_worker")
    assert digest is not None
    assert digest["submitted"] >= 1
    assert "in_flight_s" in digest
    assert st._range_worker.join(timeout=5.0)


def test_async_range_serves_the_cached_scan_while_clustering() -> None:
    """Between scans the tick keeps a usable range sample (no starvation)."""
    prov = _SplitRange(cpu_seconds=0.05)
    st = _stack(_SlowHead("object", 0.0))
    st.range_prov = prov
    st.tick()
    assert st._range_worker.join(timeout=5.0)
    out = st.tick()                     # adopts the finished scan
    assert out.ray_hits
    out_next = st.tick()                # next job in flight -> cached
    assert out_next.ray_hits is not None


def test_async_range_worker_is_drained_on_teleport() -> None:
    prov = _SplitRange(cpu_seconds=0.2)
    st = _stack(_SlowHead("object", 0.0))
    st.range_prov = prov
    st.tick()                            # 首帧同步播种（阶段 23A）
    assert st._range_worker.join(timeout=5.0)
    st.reset_temporal()
    out = st.tick()
    # The pre-teleport cloud was dropped, so this tick has no cached sample
    # to age.  阶段 23A：teleport 后既没有缓存、又必须产出非 None 的
    # 样本，所以它落在 ``first_sample``（同步扫一次），age 是新扫的 0.0，
    # 而不是改前的 None。被丢掉的是**传送前**的云，这一点没变。
    assert out.meta["range_sched"]["state"] == "first_sample"
    assert out.meta["range_age_s"] == pytest.approx(0.0, abs=0.2)
    assert out.ray_hits


def test_teleport_while_range_worker_runs_never_starves_the_tick() -> None:
    """Dropping the cache while a fenced worker runs must not yield None.

    The old generation's clustering still occupies the worker.  The cache
    is location-bound and was cleared, so the tick must take one
    synchronous scan at the NEW pose instead of serving (or waiting for)
    the old cloud.
    """
    prov = _SplitRange(cpu_seconds=0.35)
    st = _stack(_SlowHead("object", 0.0))
    st.range_prov = prov
    st.tick()                            # first sample, synchronous
    st.tick()                            # submit the slow clustering
    worker = st._range_worker
    assert worker.busy
    st.reset_temporal()
    assert not worker.has_pending
    out = st.tick()
    assert out.ray_hits
    assert out.meta["range_sched"]["state"] == "first_sample"
    assert worker.join(timeout=5.0)
    assert worker.discarded == 1
    assert worker.poll() is None
    assert st.tick().ray_hits


def test_the_head_switch_alone_does_not_turn_range_async_on(monkeypatch) -> None:
    """阶段 23A：两个开关分开了——开 head 总闸不再顺带搬走 range。

    以前这个用例写的是「``ASYNC_HEADS_ENABLED=False`` 则 range 不同步」，
    但那时 range 与 head 共用一个布尔。现在 range 有自己的开关：head 总闸
    开着、range 开关关着，range 必须仍走同步路径。
    """
    monkeypatch.setattr(fs, "ASYNC_HEADS_ENABLED", True)
    monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", False)
    prov = _SplitRange(cpu_seconds=0.0)
    st = _stack(_SlowHead("object", 0.0))
    st.range_prov = prov
    out = st.tick()
    assert out.meta.get("range_async") is None, (
        "head 总闸把 range 一起搬走了——两个开关必须独立")
    assert prov.fetches == 0
    assert not hasattr(st, "_range_worker")


def test_range_switch_alone_does_not_turn_async_heads_on(monkeypatch) -> None:
    """反向也成立：range 开关开着，object/semantic 的判定不受影响。"""
    monkeypatch.setattr(fs, "ASYNC_HEADS_ENABLED", False)
    monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", True)
    assert fs._async_allowed("object", strict=False) is False
    assert fs._async_allowed("semantic", strict=False) is False


def test_async_adoption_keeps_job_source_and_actual_finish_time(monkeypatch):
    from beamng_autopilot.workers import JobResult

    class Clock:
        value = 1000.0

        def __call__(self):
            return self.value

    class Runner:
        def __init__(self, *args, **kwargs):
            self.token = 0
            self.busy = False
            self.result = None

        def poll(self):
            result, self.result = self.result, None
            return result

        def submit(self, fn, *args):
            self.token += 1
            self.job = (fn, args)
            self.busy = True
            return self.token

        def complete(self):
            fn, args = self.job
            self.result = JobResult(value=fn(*args), token=self.token,
                                    started_at=0.0, finished_at=0.25)
            self.busy = False

        def in_flight_s(self):
            return 0.0

        def digest(self):
            return {}

    clock = Clock()
    monkeypatch.setattr(fs.time, "time", clock)
    monkeypatch.setattr(fs, "LatestJobRunner", Runner)
    st = _stack(_SlowHead("object", 0.0))
    first = st.tick()
    assert first.meta["head_sched"]["object"]["result_available"] is False
    assert first.meta["perception_ms"]["heads_async_dispatch"] is not None
    worker = st._head_workers["object"]
    clock.value = 1000.25
    worker.complete()
    clock.value = 1001.0
    adopted = st.tick()
    rec = adopted.meta["head_sched"]["object"]
    assert rec["state"] == "async_adopted"
    assert rec["source_seq"] == 0
    assert rec["source_t"] == 1000.0
    assert rec["eligible_t"] == 1000.0
    assert rec["dispatch_t"] == 1000.0
    assert rec["finish_t"] == 1000.25
    assert rec["attempt_eligible_t"] == 1001.0
    assert rec["publish_t"] == 1001.0
    assert rec["attempt_source_seq"] == 1
    assert rec["attempt_dispatch_t"] == 1001.0
    assert rec["result_seq"] == 1
    assert rec["result_available"] is True
    assert adopted.meta["head_age_s"]["object"] == 1.0
    clock.value = 1001.25
    reused = st.tick().meta["head_sched"]["object"]
    assert reused["source_seq"] == 0 and reused["source_t"] == 1000.0
    assert reused["publish_t"] == 1001.0
    assert len(st._head_job_traces["object"]) == 1
    clock.value = 1001.5
    worker.complete()
    clock.value = 1002.0
    newer = st.tick().meta["head_sched"]["object"]
    assert newer["source_seq"] == 1 and newer["source_t"] == 1001.0
    assert newer["finish_t"] == 1001.5
    assert newer["result_seq"] == 2


@pytest.mark.parametrize("value", [None, OSError("first scan lost")])
def test_range_first_failure_is_preserved_without_fabricating_a_timestamp(monkeypatch, value):
    st = _stack()

    def scan(pos):
        if isinstance(value, Exception):
            raise value
        return value

    st.range_prov.scan = scan
    out = st.tick()
    assert out.errors["range"] == ("first scan lost" if value else "no range sample")
    assert out.snapshot.errors["range"] == out.meta["range_fault"]
    assert out.meta["range_seq"] == 0
    assert out.snapshot.range_age_s is None
    assert out.meta["range_source_mono"] is None


def _received(t, *, wall=False, lidar=True, lua=True):
    from beamng_autopilot.runtime import RangeSample

    sample = _SplitRange()._points() if wall else RangeSample()
    sample.meta = {
        "schema": "range-timing-v1", "source_poll_started_t": t,
        "source_started_t": {"lidar": t, "lua": t}, "fetch_finished_t": t,
        "source_valid": {"lidar": lidar, "lua": lua}, "finite_cloud_points": int(lidar),
        "scan_radius_m": 55., "lua_fan": {"ok": lua},
        "source_errors": {} if lua else {"lua": "lost"}}
    return sample


@pytest.mark.parametrize("mode", ["sync", "forced", "async"])
def test_range_stays_stopped_until_new_observation_and_never_loses_wall(monkeypatch, mode):
    now = [1000.]
    monkeypatch.setattr(fs.time, "time", lambda: now[0])
    monkeypatch.setattr(fs.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(fs, "SCHED_KEEPALIVE_ENABLED", True)
    monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", mode == "async")
    st = _stack()
    provider = st.range_prov = _SplitRange()
    provider.range_source_receipts = True
    provider.scan = lambda pos: _received(now[0], wall=True)
    first = st.tick()
    assert first.meta["range_seq"] == 1
    assert first.ray_hits
    now[0] += fs.RANGE_KEEPALIVE_S + .1
    if mode == "forced":
        st._range_skip = 4
    provider.scan = lambda pos: _received(now[0], lidar=False, lua=False)
    provider.fetch = lambda pos: provider.scan(pos)
    provider.process = lambda payload, pos: payload
    bad = st.tick()
    assert bad.snapshot.errors["range"] == "no valid range source"
    assert bad.meta["range_seq"] == 1
    assert bad.meta["range_rejected"]["source_errors"]["lua"] == "lost"
    assert bad.ray_hits == first.ray_hits
    assert bad.meta["range_source_mono"] == 1000.
    assert st._last_range_t == 1000.
    if mode == "async":
        assert bad.meta["range_sched"]["submitted"]
        assert st._range_worker.join(timeout=2.)
    now[0] += .1
    provider.scan = lambda pos: _received(now[0], wall=True)
    recovered = st.tick()
    if mode == "async":
        # A *submission* alone is never a recovery.
        assert recovered.meta["range_seq"] == 1
        assert "range" in recovered.errors
        assert st._range_worker.join(timeout=2.)
        now[0] += .1
        provider.scan = lambda pos: _received(now[0])
        recovered = st.tick()
    assert recovered.ray_hits == first.ray_hits
    assert recovered.meta["range_seq"] == 2
    assert "range" not in recovered.errors
    if mode == "async":
        assert st._range_worker.join(timeout=2.)
    now[0] += .1
    provider.scan = lambda pos: _received(now[0])
    clear = st.tick()
    assert not clear.ray_hits
    assert clear.meta["range_seq"] == 3
    assert "range" not in clear.errors
    if mode == "async":
        assert st._range_worker.join(timeout=2.)


def test_range_source_replay_future_late_single_and_worker_fault_do_not_get_a_vote(monkeypatch):
    from types import SimpleNamespace

    st = _stack()
    st.range_prov = _SplitRange()
    st.range_prov.range_source_receipts = True
    now = [1000.]
    monkeypatch.setattr(fs.time, "time", lambda: now[0])
    monkeypatch.setattr(fs.time, "monotonic", lambda: now[0])
    original = st._adopt_range(_received(1000., wall=True), 1000., 1000.)
    for sample in [_received(1000.), _received(999.), _received(1001.)]:
        with pytest.raises(ValueError, match="out-of-order"):
            st._adopt_range(sample, 1000., 1000.)
    now[0] = 1004.
    for sample in [_received(1001.), _received(1004., lua=False),
                   _received(1004., lidar=False)]:
        with pytest.raises(ValueError):
            st._adopt_range(sample, sample.meta["source_poll_started_t"], 1001.)
    result = SimpleNamespace(ok=False, error="worker failed")
    st._range_worker = SimpleNamespace(poll=lambda: result, busy=True)
    rng, err, sched = st._range_async_step(np.zeros(3), None, 1004., [])
    assert err == "worker failed" and not sched["adopted"]
    assert rng.ray_hits == original.ray_hits and st._last_range is original
    assert st._range_seq == 1 and st._last_range_mono == 1000.


def test_teleport_resets_provider_tracking_even_without_async_worker():
    stack = _stack()
    resets = []
    stack.range_prov.reset_tracking = lambda: resets.append(True)
    stack.reset_temporal()
    assert resets == [True]
