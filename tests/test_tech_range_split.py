"""Tech LiDAR range split: locked fetch, unlocked clustering (plan A4).

The contract that lets the heavy half run on a worker thread: ``fetch``
touches the connection (under ``io_lock``), ``process`` never does, and
``scan`` stays exactly ``process(fetch(...))`` so the threading boundary
is not a behaviour change.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

import beamng_autopilot_tech.providers as prov
from beamng_autopilot.perception import LidarClusterTracker, Obstacle
from beamng_autopilot_tech.providers import TechRangeProvider


class _FakeLidar:
    """Duck-typed LiDAR sensor: ``poll`` returns a synthetic cloud."""

    def __init__(self, cloud: np.ndarray) -> None:
        self.cloud = cloud
        self.polls = 0

    def poll(self):
        self.polls += 1
        return {"pointCloud": self.cloud}

    def remove(self):
        return None


def _cloud() -> np.ndarray:
    """Points exercising every branch: far, near, on-car, and a NaN row."""
    pts = [
        (10.0, 0.5, 0.0),      # corridor hit
        (12.0, -1.0, 0.4),     # corridor hit
        (20.0, 8.0, 0.1),      # outside the 55 m/4 m window? no: inside
        (1.5, 0.2, 0.3),       # near field (1-2.5 m)
        (0.5, 0.0, 0.2),       # on the car footprint
        (30.0, 0.0, 0.0),
        (31.0, 0.6, 0.0),
        (32.0, -0.6, 0.0),
        (np.nan, 0.0, 0.0),    # dropped by the finite filter in fetch
        (33.0, 1.2, 0.0),
    ]
    return np.asarray(pts, dtype=float)


def _provider(cloud: np.ndarray | None = None) -> TechRangeProvider:
    p = TechRangeProvider.__new__(TechRangeProvider)
    p.conn = SimpleNamespace(io_lock=threading.Lock(), bng=None,
                             vehicle=SimpleNamespace(state={"dir": [1.0, 0.0, 0.0]}))
    p.lidar = _FakeLidar(_cloud() if cloud is None else cloud)
    p._ego_half_len, p._ego_half_w = 2.2, 0.9
    p._lidar_tracker = LidarClusterTracker()
    p.name = "test_lidar"
    return p


@pytest.fixture(autouse=True)
def _stub_lua(monkeypatch):
    """Stub the Lua/scenario fan and record the lock state it saw."""
    seen: dict = {}

    def _stub(bng, ego_vid, pos, radius=55.0, **kwargs):
        seen["locked_during_lua"] = p_lock.locked()
        kwargs["raycast_status"].update(ok=True, rays_returned=2)
        return [], [(9.0, 0.4), (9.0, -0.4)]

    p_lock = threading.Lock()
    monkeypatch.setattr(prov, "scan_obstacles_all", _stub)
    return seen


def test_fetch_reads_under_the_lock_and_lua_sees_it(monkeypatch) -> None:
    seen: dict = {}

    def _stub(bng, ego_vid, pos, radius=55.0, **kwargs):
        seen["locked"] = prov_lock.locked()
        kwargs["raycast_status"].update(ok=True, rays_returned=1)
        return [], [(9.0, 0.4)]

    prov_lock = threading.Lock()
    monkeypatch.setattr(prov, "scan_obstacles_all", _stub)
    p = _provider()
    p.conn.io_lock = prov_lock
    payload = p.fetch((0.0, 0.0, 0.0))
    assert seen["locked"] is True, "connection reads must hold io_lock"
    assert prov_lock.locked() is False, "fetch must release the lock"
    assert payload.cloud.shape[1] == 3
    assert np.isfinite(payload.cloud).all(), "fetch drops NaN rows"


def test_process_never_holds_the_lock(monkeypatch) -> None:
    """The CPU half must run with the connector lock FREE.

    Proved by taking the lock for the whole ``process`` call from another
    thread: a locked acquisition inside process would block forever, so
    the test would time out instead of passing.
    """
    p = _provider()
    payload = p.fetch((0.0, 0.0, 0.0))
    holder = threading.Thread(
        target=lambda: p.conn.io_lock.acquire(), daemon=True)
    holder.start()
    holder.join(timeout=1.0)
    assert p.conn.io_lock.locked() is True      # held by the other thread
    done: dict = {}

    def _run():
        done["sample"] = p.process(payload, (0.0, 0.0, 0.0))
    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=5.0)
    assert not worker.is_alive(), "process blocked on the connection lock"
    assert done["sample"] is not None
    p.conn.io_lock.release()


def test_clustering_happens_only_in_process(monkeypatch) -> None:
    calls: list = []
    real = prov.lidar_obstacles

    def _spy(*args, **kwargs):
        calls.append(len(args[0]))
        return real(*args, **kwargs)

    monkeypatch.setattr(prov, "lidar_obstacles", _spy)
    p = _provider()
    payload = p.fetch((0.0, 0.0, 0.0))
    assert calls == [], "fetch must not cluster"
    p.process(payload, (0.0, 0.0, 0.0))
    assert calls and calls[0] >= 4, "process clusters the cloud"


def test_scan_equals_process_of_fetch() -> None:
    """The split is a threading boundary, not a behaviour change."""
    a = _provider()
    b = _provider()
    sync = a.scan((0.0, 0.0, 0.0))
    split = b.process(b.fetch((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))
    assert sync.ray_hits == split.ray_hits
    assert len(sync.obstacles) == len(split.obstacles)
    for ob_a, ob_b in zip(sync.obstacles, split.obstacles):
        assert (ob_a.x, ob_a.y) == pytest.approx((ob_b.x, ob_b.y))
        assert ob_a.category == ob_b.category


def test_fetch_failure_yields_a_usable_empty_payload(monkeypatch) -> None:
    class _Boom:
        def poll(self):
            raise RuntimeError("lidar gone")

    p = _provider()
    p.lidar = _Boom()
    payload = p.fetch((0.0, 0.0, 0.0))
    assert payload is not None
    assert len(payload.cloud) == 0
    sample = p.process(payload, (0.0, 0.0, 0.0))
    assert sample is not None            # Lua hits still flow through


def test_base_provider_declares_no_split() -> None:
    from beamng_autopilot.runtime import RangeProvider
    assert RangeProvider.range_split is False
    assert TechRangeProvider.range_split is True


def test_sample_timing_separates_io_cpu_and_retains_each_source_error(monkeypatch):
    class Clock:
        value = 100.0

        def read(self):
            return self.value

    clock = Clock()
    monkeypatch.setattr(prov.time, "time", clock.read)
    monkeypatch.setattr(prov.time, "perf_counter", clock.read)
    p = _provider()

    def poll():
        clock.value += 0.2
        return {"pointCloud": _cloud()}

    def lua(*args, **kwargs):
        clock.value += 0.3
        kwargs["raycast_status"].update(ok=True, rays_returned=1)
        return [], [(9.0, 0.4)]

    def cluster(*args, **kwargs):
        clock.value += 0.4
        return []

    p.lidar.poll = poll
    monkeypatch.setattr(prov, "scan_obstacles_all", lua)
    monkeypatch.setattr(prov, "lidar_obstacles", cluster)
    payload = p.fetch((0, 0, 0))
    clock.value += 0.6  # Worker queue delay is not poll/CPU compute.
    sample = p.process(payload, (0, 0, 0))
    assert sample.meta["source_poll_started_t"] == 100.0
    assert sample.meta["sensor_capture_t"] is None
    assert sample.meta["age_basis"] == "poll_start_proxy"
    assert sample.meta["lidar_poll_ms"] == pytest.approx(200)
    assert sample.meta["lua_poll_ms"] == pytest.approx(300)
    assert sample.meta["fetch_ms"] == pytest.approx(500)
    assert sample.meta["process_ms"] == pytest.approx(400)
    assert sample.meta["process_started_t"] - sample.meta["fetch_finished_t"] == pytest.approx(0.6)
    assert "process_ms" not in payload.meta  # Payload diagnostics are immutable.
    sample.meta["source_errors"]["later"] = "not shared"
    assert not payload.meta["source_errors"]

    def bad_poll():
        raise RuntimeError("lidar gone")

    p.lidar.poll = bad_poll
    failed = p.scan((0, 0, 0))
    assert failed.meta["source_errors"] == {"lidar": "lidar gone"}
    assert failed.ray_hits == [(9.0, 0.4)]  # Successful Lua must not erase error.


@pytest.mark.parametrize("has_hits", [False, True])
def test_off_axis_returns_skip_full_cloud_downsample_with_lua(monkeypatch, has_hits):
    cloud = np.asarray([(1.2, .6, 0), (1.3, .6, .7), (1.4, .6, .8), (1.5, .6, .9),
                        (10, 2, 0), (11, 2, 0), (12, 2, 0), (13, 2, 0)], float)
    p = _provider(cloud)
    p._ego_half_len = p._ego_half_w = .2
    payload = p.fetch((0, 0, 0))
    payload.ray_hits = [(9., .4)] if has_hits else []
    seen = []
    def downsample(points):
        seen.append(points.copy())
        return points
    monkeypatch.setattr(prov, "downsample_cloud", downsample)
    monkeypatch.setattr(prov, "_local_ground_z", lambda points, *args: np.zeros(len(points)))
    monkeypatch.setattr(prov, "lidar_obstacles", lambda *a, **k: [Obstacle(10., 2., .5, .5)])
    sample = p.process(payload, (0, 0, 0))
    assert len(seen) == (1 if has_hits else 2)
    np.testing.assert_array_equal(seen[-1], cloud[:4])
    expected_far = [(9., .4)] if has_hits else [(float(x), float(y)) for x, y, _ in cloud[4:]]
    assert sample.ray_hits == expected_far + [(1.3, .6), (1.4, .6), (1.5, .6)]
    assert sample.obstacles[0].x == 10 and sample.obstacles[0].y == 2
    assert sample.meta["corridor_downsampled"] is (not has_hits)


@pytest.mark.parametrize("angle", [0., 1.2, -2.5])
def test_measured_extents_preserve_the_asymmetric_bumpers(angle):
    pos = np.asarray([781., 735., 179.])
    f = np.asarray([np.cos(angle), np.sin(angle), 0.])
    right = np.array([f[1], -f[0], 0.])
    box = {end + "_bottom_" + side: pos + f * x + right * y
           for end, x in [("front", 2.059), ("rear", -2.607)]
           for side, y in [("left", -1.), ("right", 1.)]}
    p = _provider()
    p.conn.vehicle.state.update(pos=pos, dir=f)
    p.conn.vehicle.get_bbox = lambda: box
    extents = p._ego_extents()
    assert extents == pytest.approx((2.059, 2.607, 1.))
    p._ego_front_m, p._ego_rear_m, p._ego_half_w = extents
    p._ego_half_len = sum(extents[:2]) / 2
    p.lidar = _FakeLidar(np.array([pos + f * x + [0., 0., .7]
                                  for x in [2.01, 2.15, -2.65, -2.89]]))
    raw = p.fetch(pos)
    assert raw.meta["ego_front_m"] == pytest.approx(2.059)
    assert raw.meta["ego_rear_m"] == pytest.approx(2.607)
    result = p.process(raw, pos)
    assert result.meta["lidar_bumper_m"] == pytest.approx(.091)
    assert result.ray_hits[:-1] == raw.ray_hits
    assert result.ray_hits[-1] == pytest.approx((pos + 2.15 * f)[:2])


@pytest.mark.parametrize("z, expected", [(0., None), (.4, .384)])
def test_replay_uses_measured_nose_even_beyond_padding_before_radial_cut(z, expected):
    p = _provider(np.array([[2.443, 0., z]]))
    raw = p.fetch([0., 0., .17])
    raw.meta.update(ego_front_m=2.059, ego_rear_m=2.607)
    sample = p.process(raw, [0., 0., .17])
    if expected is None:
        assert sample.ray_hits == raw.ray_hits
    else:
        assert sample.meta["lidar_bumper_m"] == pytest.approx(expected)


def test_unmeasured_or_off_vehicle_bbox_is_not_a_valid_calibration():
    p = _provider()
    p.conn.vehicle.state.update(pos=[1., 2., 3.])
    p.conn.vehicle.get_bbox = lambda: {f"{end}_bottom_{side}": [x, y, 0.]
        for end, x in (("front", 12.), ("rear", 8.))
        for side, y in (("left", 3.), ("right", 1.))}
    with pytest.raises(ValueError):
        p._ego_extents()


@pytest.mark.parametrize("grade", [-.12, 0., .12])
@pytest.mark.parametrize("lua", [[], [(15.5, 0.), (6., 5.)]])
def test_unrelated_lua_return_cannot_erase_a_raised_wall_or_promote_road(grade, lua):
    from beamng_autopilot.planner.obstacles import forward_clearance_m

    pos = (0., 0., .17)
    x = np.linspace(2.5, 22., 12000)
    road = np.column_stack((x, np.zeros_like(x), grade * x))
    # A single return behind thousands of road points survives even when
    # the road point in that same XY cell came first.
    for z in [None, .39]:
        cloud = road if z is None else np.vstack([road, (5.706, 0., grade * 5.706 + z)])
        p = _provider(cloud)
        p.conn.vehicle.state["dir"][2] = grade
        raw = p.fetch(pos)
        raw.ray_hits = list(lua)
        result = p.process(raw, pos)
        value = forward_clearance_m(result.ray_hits, pos, (1., 0.))
        assert value == pytest.approx((15.5 if lua else np.inf) if z is None else 5.706)
        assert result.ray_hits[:len(lua)] == lua
        assert raw.ray_hits == lua
        assert result.meta["lidar_corridor_points"] == int(z is not None)


def test_lidar_only_wall_face_without_ground_and_no_lua_replacement():
    pos = (0., 0., .17)
    cloud = np.asarray([(5.706, y, z) for y in np.linspace(-1., 1., 201)
                        for z in np.linspace(.75, 1.8, 53)])
    p = _provider(cloud)
    sample = p.scan(pos)
    assert 1 < sample.meta["lidar_corridor_points"] < 40
    assert sample.ray_hits[:2] == [(9., .4), (9., -.4)]
    assert min(x for x, _ in sample.ray_hits) == pytest.approx(5.706)


@pytest.mark.parametrize("source,expected", [(100., 100.), (None, 103.),
                                            (float("nan"), 103.), (104., 103.), (True, 103.)])
def test_tracker_timestamp_has_explicit_source_or_fallback(monkeypatch, source, expected):
    p = _provider()
    payload = p.fetch((0, 0, 0))
    payload.meta["source_poll_started_t"] = source
    times = []
    p._lidar_tracker = SimpleNamespace(update=lambda boxes, t: times.append(t))
    monkeypatch.setattr(prov.time, "time", lambda: 103.)
    monkeypatch.setattr(prov, "lidar_obstacles", lambda *a, **k: [])
    result = p.process(payload, (0, 0, 0))
    assert times == [expected]
    assert result.meta["tracker_timestamp_t"] == expected
    assert result.meta["tracker_time_basis"] == (
        "poll_start_proxy" if source == 100. else "processing_time_fallback")


def test_tracker_velocity_uses_poll_interval_despite_changing_processing_delay(monkeypatch):
    p = _provider()
    clock = [100.2]
    x = [10.]
    monkeypatch.setattr(prov.time, "time", lambda: clock[0])
    monkeypatch.setattr(prov, "lidar_obstacles", lambda *a, **k: [Obstacle(x[0], 5., .5, .5)])
    payload = p.fetch((0, 0, 0))
    payload.meta["source_poll_started_t"] = 100.
    first = p.process(payload, (0, 0, 0))
    assert first.obstacles[0].velocity is None
    clock[0], x[0] = 101.4, 12.
    payload.meta["source_poll_started_t"] = 100.5
    second = p.process(payload, (0, 0, 0))
    # Two metres / .5s, with the existing .5 EMA gain; completion dt=1.2s
    # would miss the tracker's <=1s velocity update window entirely.
    np.testing.assert_allclose(second.obstacles[0].velocity, [2., 0.])


def test_opt_in_capture_happens_once_and_disarm_prevents_later_fetch(monkeypatch, tmp_path):
    from beamng_autopilot.experiments import range_replay
    p = _provider()
    calls = []
    def save(directory, payload, **kwargs):
        calls.append((directory, payload, kwargs))
        assert not p.conn.io_lock.locked()
        return {"status": "captured", "points": len(payload.cloud)}
    monkeypatch.setattr(range_replay, "write_replay", save)
    p.fetch((0, 0, 0))
    assert not calls  # Normal driving defaults off.
    p.arm_replay_capture(tmp_path / "capture")
    p.fetch((0, 0, 0))
    p.fetch((0, 0, 0))
    assert len(calls) == 1 and p.disarm_replay_capture()["status"] == "captured"
    p.arm_replay_capture(tmp_path / "pending")
    assert p.disarm_replay_capture() == {"status": "pending"}
    p.fetch((0, 0, 0))
    assert len(calls) == 1


def test_failed_capture_is_not_retried_or_reported_success(monkeypatch, tmp_path):
    from beamng_autopilot.experiments import range_replay
    p = _provider()
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise OSError("disk full")
    monkeypatch.setattr(range_replay, "write_replay", fail)
    p.arm_replay_capture(tmp_path / "capture")
    p.fetch((0, 0, 0))
    p.fetch((0, 0, 0))
    assert calls == [1]
    assert p.disarm_replay_capture() == {"status": "failed", "reason": "disk full"}


def test_disarm_waits_for_async_diagnostic_write(monkeypatch, tmp_path):
    from beamng_autopilot.experiments import range_replay
    p = _provider()
    writing, release, finished = threading.Event(), threading.Event(), threading.Event()
    def save(*args, **kwargs):
        writing.set()
        assert release.wait(5.)
        return {"status": "captured"}
    monkeypatch.setattr(range_replay, "write_replay", save)
    p.arm_replay_capture(tmp_path / "capture")
    worker = threading.Thread(target=lambda: p.fetch((0, 0, 0)))
    worker.start()
    assert writing.wait(5.)
    result = []
    def disarm():
        result.append(p.disarm_replay_capture())
        finished.set()
    stopper = threading.Thread(target=disarm)
    stopper.start()
    assert not finished.is_set()
    release.set()
    worker.join(5.)
    stopper.join(5.)
    assert not worker.is_alive() and not stopper.is_alive()
    assert result == [{"status": "captured"}]


@pytest.mark.parametrize("empty", [True, False])
def test_capture_stays_pending_for_empty_cloud_or_source_error(monkeypatch, tmp_path, empty):
    from beamng_autopilot.experiments import range_replay
    p = _provider(np.empty((0, 3))) if empty else _provider()
    if not empty:
        def fail(*args, **kwargs):
            raise RuntimeError("lua unavailable")
        monkeypatch.setattr(prov, "scan_obstacles_all", fail)
    monkeypatch.setattr(range_replay, "write_replay", lambda *a, **k: pytest.fail("invalid capture"))
    p.arm_replay_capture(tmp_path / "capture")
    p.fetch((0, 0, 0))
    assert p.disarm_replay_capture() == {"status": "pending"}


@pytest.mark.parametrize("reply,ok", [
    ("[]", True), ("{}", True), ("", False), ("null", False),
    ("broken", False), ('[{"x": 0}]', False), (OSError("lost link"), False),
])
def test_tech_distinguishes_empty_fan_and_swallowed_lua_failure(monkeypatch, reply, ok):
    from beamng_autopilot import perception
    from beamng_autopilot.runtime import range_quality

    def request(*a, **kw):
        if isinstance(reply, Exception):
            raise reply
        return reply

    def fan(bng, ego_vid, pos, **kw):
        return perception.scan_obstacles_raycast(bng, pos, **kw)

    monkeypatch.setattr(prov, "scan_obstacles_all", fan)
    p = _provider()
    p.conn.bng = SimpleNamespace(queue_lua_command=request)
    sample = p.scan((0., 0., 0.))
    assert sample.meta["source_valid"] == {"lua": ok, "lidar": True}
    assert set(sample.meta["source_started_t"]) == {"lidar", "lua"}
    assert sample.meta["lua_fan"]["ok"] is ok
    assert ("lua" in sample.meta["source_errors"]) is (not ok)
    assert range_quality(sample).state == ("valid" if ok else "single")


@pytest.mark.parametrize("points", [None, [], [1, 2, 3], [[1., 2.]], [[1., 2., np.nan]]])
def test_tech_no_usable_cloud_plus_bad_fan_cannot_clear_road(monkeypatch, points):
    from beamng_autopilot.runtime import range_quality

    p = _provider()
    p.lidar.poll = lambda: {"pointCloud": points}

    def failed(*a, **kw):
        raise OSError("fan lost")

    monkeypatch.setattr(prov, "scan_obstacles_all", failed)
    sample = p.scan((0., 0., 0.))
    assert sample.meta["finite_cloud_points"] == 0
    assert not range_quality(sample).usable
    assert sample.meta["source_errors"]["lua"] == "fan lost"


def test_fusion_error_retires_only_the_cloud_receipt(monkeypatch):
    from beamng_autopilot.runtime import range_quality

    p = _provider()
    payload = p.fetch((0., 0., 0.))

    def fail(*a, **kw):
        raise RuntimeError("bad clusters")

    monkeypatch.setattr(prov, "lidar_obstacles", fail)
    sample = p.process(payload, (0., 0., 0.))
    assert sample.meta["source_errors"]["lidar_fusion"] == "bad clusters"
    assert range_quality(sample).reason == "lua"
    assert payload.meta["source_valid"] == {"lidar": True, "lua": True}


def test_hits_without_a_successful_fan_receipt_cannot_clear_a_wall(monkeypatch):
    from beamng_autopilot.runtime import range_quality

    monkeypatch.setattr(prov, "scan_obstacles_all", lambda *a, **kw: ([], [(10., 3.)]))
    sample = _provider().scan((0., 0., 0.))
    assert sample.meta["source_errors"]["lua"] == "missing raycast receipt"
    assert range_quality(sample).state == "single"


def test_teleport_fences_delayed_and_inflight_lidar_tracker_updates(monkeypatch):
    p = _provider()
    payload = p.fetch((0., 0., 0.))
    old = p._lidar_tracker

    def finish_old(*args, **kwargs):
        p.reset_tracking()  # reset between accepting a job and its final write
        return [Obstacle(6., 0., .4, .4)]

    monkeypatch.setattr(prov, "lidar_obstacles", finish_old)
    assert p.process(payload, (0., 0., 0.)).obstacles
    assert len(old._tracks) == 1 and p._lidar_tracker._tracks == []
    with pytest.raises(ValueError, match="predates pose reset"):
        p.process(payload, (0., 0., 0.))
    monkeypatch.setattr(prov, "lidar_obstacles", lambda *a, **k: [Obstacle(6.5, 0., .4, .4)])
    current = p.scan((0., 0., 0.))
    assert len(p._lidar_tracker._tracks) == 1
    assert current.obstacles[0].velocity is None


@pytest.mark.parametrize("heading", [0., .72, -1.55])
@pytest.mark.parametrize("along, across, height, clearance", [
    (2.3, .65, .7, .1), (2.3, -.65, .7, .1), (2.4, .8, .7, .2),
    (2.3, 0., .0, None), (2.1, 0., .8, None), (2.2, 0., .7, None),
    (2.3, 1., .8, None), (-2.3, 0., .8, None)])
def test_front_padding_keeps_above_ground_contacts_only(heading, along, across, height, clearance):
    pos = np.asarray([37., -5., 9.])
    cs, sn = np.cos(heading), np.sin(heading)
    # An uphill road rises by more than the ground filter's threshold at
    # the nose. Test against the direction of the vehicle, not a level road.
    point = pos + [along * cs - across * sn, along * sn + across * cs, .2 * along + height]
    p = _provider(np.asarray([point]))
    p.conn.vehicle.state["dir"] = [cs, sn, .2]
    raw = p.fetch(pos)
    sample = p.process(raw, pos)
    assert "lidar_bumper_m" not in raw.meta
    if clearance is None:
        assert "lidar_bumper_m" not in sample.meta
        assert sample.ray_hits == [(9., .4), (9., -.4)]
    else:
        assert sample.meta["lidar_bumper_m"] == pytest.approx(clearance)
        assert sample.ray_hits[-1] == pytest.approx(point[:2])
        assert all(abs(ob.x - point[0]) > 1. for ob in sample.obstacles)


def test_ground_return_at_same_xy_cannot_hide_a_post_in_the_front_margin():
    p = _provider(np.asarray([(2.31, .7, z) for z in (0., .05, .7, 1.)] + [(2.25, -.6, .8)]))
    sample = p.scan((0., 0., 0.))
    assert sample.meta["lidar_bumper_m"] == pytest.approx(.05)
    assert sample.ray_hits[-1] == pytest.approx((2.25, -.6))


@pytest.mark.parametrize("grade", [-.2, 0., .2])
@pytest.mark.parametrize("height, detected", [
    (0., False), (.34, False), (.351, True), (.4, True), (.51, True),
    (.53, True), (prov.LIDAR_MAX_HEIGHT_M + .05, False),
])
def test_front_margin_height_is_relative_to_road_not_vehicle_origin(grade, height, detected):
    # etk800 origin is 17 cm above pavement. Pick a non-zero world Z.
    pos = (0., 0., 9.17)
    road = 9. + grade * 2.3
    p = _provider(np.asarray([(2.3, .5, road), (2.3, .5, road + height)]))
    p.conn.vehicle.state["dir"] = [1., 0., grade]
    sample = p.scan(pos)
    if detected:
        assert sample.meta["lidar_bumper_m"] == pytest.approx(.1)
        assert sample.ray_hits[-1] == pytest.approx((2.3, .5))
    else:
        assert "lidar_bumper_m" not in sample.meta
        assert sample.ray_hits == [(9., .4), (9., -.4)]
