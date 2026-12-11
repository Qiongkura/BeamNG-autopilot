"""Offline tests for the integrated FSDStack (stubbed ring/range)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from beamng_autopilot.fsd_stack import (
    FSDStack,
    FSDTick,
    RANGE_REUSE_MAX_PREDICT_M,
    compensate_range_motion,
    semantic_to_meta,
)
from beamng_autopilot.lane import bev_drivable_center


class _StubRange:
    def scan(self, pos):
        from beamng_autopilot.runtime import RangeSample
        from beamng_autopilot.perception import Obstacle
        return RangeSample(
            obstacles=[Obstacle(x=6.0, y=0.0, half_w=1.0, half_h=1.0,
                                category="lidar")],
            ray_hits=[(6.0, -1.0), (6.0, 1.0)])


class _CountingRange:
    """Range stub that counts how many real scans happened."""

    def __init__(self) -> None:
        self.calls = 0

    def scan(self, pos):
        self.calls += 1
        return _StubRange().scan(pos)


class _StubRing:
    role = "front_main"

    def grab_ring(self):
        import numpy as np
        from beamng_autopilot.vision.projection import CameraModel
        model = CameraModel(np.array([0.0, 1.0, 1.4]),
                            np.array([0.0, 0.9999, -0.02]),
                            np.array([0.0, 0.02, 0.9999]), 65.0, 160, 120)
        frame = np.random.default_rng(0).integers(
            40, 220, (120, 160, 3), dtype=np.uint8)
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


class _FakeSemantic:
    name = "semantic"

    def run(self, ctx):
        from beamng_autopilot.vision.hydra import TaskOutput
        h, w = ctx.frame_rgb.shape[:2]
        road = np.zeros((h, w), dtype=bool)
        road[h // 2:] = True  # "road" in the lower half
        return TaskOutput(masks={"road": road}, meta={"markings": [1, 2]})


def _stack():
    st = FSDStack.__new__(FSDStack)
    st.conn = _StubConn()
    st.ring = _StubRing()
    st.mode = "tech-stub"
    st.range_prov = _StubRange()
    from beamng_autopilot.vision.hydra import HydraNet
    st.hydra = HydraNet()
    st.hydra.add(_FakeSemantic())
    from beamng_autopilot.planning import Constraints
    st.constraints = Constraints(w_collision=5.0, w_curvature=0.5,
                                 w_lane_align=1.0)
    st.grid_n, st.grid_res = 60, 0.5
    return st


def test_fsd_tick_pipeline_runs() -> None:
    st = _stack()
    out = st.tick()
    assert isinstance(out, FSDTick)
    assert out.bev is not None and out.bev.shape == (60, 60)
    assert out.drivable is not None
    assert out.n_candidates >= 9
    assert "lane_markings" in out.meta


def test_fsd_tick_obstacle_present_in_bev() -> None:
    st = _stack()
    out = st.tick()
    # the stub LiDAR obstacle at (6, 0) should show as occupancy
    grid_occ = out.bev
    # world (6,0) -> ego (6,0) -> cell
    r = int((st.grid_n * st.grid_res * 0.5 - 6.0) / st.grid_res)
    assert 0 <= r < st.grid_n
    assert grid_occ[r, st.grid_n // 2] > 0.0


def test_fsd_tick_best_path_possible() -> None:
    st = _stack()
    out = st.tick()
    # with an obstacle at (6,0) the arc fan usually still finds a clear
    # candidate; at minimum the meta reports what happened
    assert "planner" in out.meta
    assert out.n_candidates >= 9
    # the planner meta explains the selection ("best-of-N" or
    # "no feasible candidate")
    assert out.meta["planner"]["why"] in ("best-of-N",
                                          "no feasible candidate")


def test_semantic_to_meta_flattens() -> None:
    out = semantic_to_meta({
        "semantic": type("O", (), {"meta": {"markings": [1]}})(),
        "traffic": type("O", (), {"meta": {"signal_state": "green",
                                            "signal_conf": 0.9}})(),
        "topology": type("O", (), {"meta": {"change_left": True,
                                             "change_right": False}})(),
    })
    assert out["lane_markings"] == 1
    assert out["signal_state"] == "green"
    assert out["change_left"] is True and out["change_right"] is False


def test_bev_drivable_center_returns_ahead_centerline() -> None:
    """The BEV free-space centreline now lives in ``lane.reference``."""
    from beamng_autopilot.occupancy import OccupancyGrid
    import numpy as np

    grid = OccupancyGrid(60, 60, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    # a drivable corridor centred slightly left of the ego (ego local y>0)
    drv = np.zeros((60, 60), dtype=np.uint8)
    for r in range(60):
        # front rows (small r) drivable at col 25-35; rear rows none
        if r < 40:
            drv[r, 25:36] = 1
    grid.drivable = drv.astype(np.float32)
    lane = bev_drivable_center(grid, np.array([0.0, 0.0]), 0.0)
    assert lane is not None and len(lane) >= 3
    # the centreline includes points ahead of the ego within the corridor
    ahead = lane[lane[:, 0] > 2.0]
    assert len(ahead) >= 2, f"no ahead points: {lane}"
    # the centreline's lateral spread is near the drivable corridor middle
    assert abs(float(np.median(lane[:, 1]))) < 3.0


def test_bev_drivable_center_empty_returns_none() -> None:
    from beamng_autopilot.occupancy import OccupancyGrid
    import numpy as np

    grid = OccupancyGrid(30, 30, 0.5)
    grid.origin = (0.0, 0.0)
    grid.heading = 0.0
    assert bev_drivable_center(grid, np.array([0.0, 0.0]), 0.0) is None

def test_fsd_tick_lane_ref_anchored_near_ego() -> None:
    """The drivable-centreline lane reference must be anchored at the ego
    (start within ~3 m) so the planner's shift candidates pass the
    forward-progress gate - a far-first reference started 8 m ahead and
    made every candidate infeasible (town runs 2026-08-21)."""
    st = _stack()
    out = st.tick()
    assert out.lane_ref is not None and len(out.lane_ref) >= 3
    d0 = float(np.linalg.norm(np.asarray(out.lane_ref[0], dtype=float)))
    assert d0 <= 3.0, f"lane reference not anchored: start {d0:.1f} m away"


class _CountingSemantic(_FakeSemantic):
    """Semantic stub that counts how many times it actually runs."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, ctx):
        self.calls += 1
        return super().run(ctx)


def test_fsd_tick_semantic_throttle_reuses_last_output() -> None:
    st = _stack()
    from beamng_autopilot.vision.hydra import HydraNet
    st.hydra = HydraNet()
    sem = _CountingSemantic()
    st.hydra.add(sem)
    st.semantic_every_n = 2
    st._head_skip = {}
    st._last_heads = {}
    out1 = st.tick()
    assert sem.calls == 1
    out2 = st.tick()
    assert sem.calls == 1          # second tick reuses the last output
    assert out2.head_outputs["semantic"] is out1.head_outputs["semantic"]
    out3 = st.tick()
    assert sem.calls == 2          # third tick runs the head again
    # the reused output still carries the road mask for BEV fusion
    assert "road" in out2.head_outputs["semantic"].masks


def test_fsd_tick_semantic_throttle_off_by_default() -> None:
    st = _stack()
    from beamng_autopilot.vision.hydra import HydraNet
    st.hydra = HydraNet()
    sem = _CountingSemantic()
    st.hydra.add(sem)
    st.semantic_every_n = 1
    st._head_skip = {}
    st._last_heads = {}
    st.tick()
    st.tick()
    assert sem.calls == 2          # default runs every tick


def test_stack_times_acquisition_separately_from_sync_heads(monkeypatch):
    import beamng_autopilot.fsd_stack as module

    class Clock:
        value = 1000.0

        def __call__(self):
            return self.value

    clock = Clock()
    monkeypatch.setattr(module.time, "time", clock)
    monkeypatch.setattr(module.time, "perf_counter", clock)
    monkeypatch.setattr(module, "ASYNC_HEADS_ENABLED", False)

    class Ring(_StubRing):
        def grab_ring(self):
            clock.value += 0.010
            return super().grab_ring()

    class Head(_FakeSemantic):
        def run(self, ctx):
            clock.value += 0.030
            out = super().run(ctx)
            out.meta["semantic_ms"] = {"total": 30.0}
            out.meta["segmentation_ms"] = {"road": {"total": 12.0}, "line": None}
            return out

    st = _stack()
    st.ring = Ring()
    st.hydra.add(Head())
    st.semantic_every_n = 2
    first = st.tick()
    stages = first.meta["perception_ms"]
    assert stages["camera_acquire"] == pytest.approx(10.0)
    assert stages["heads"] == pytest.approx(30.0)
    assert stages["heads_sync"] == pytest.approx(30.0)
    assert stages["heads_async_poll"] is None
    assert stages["heads_async_dispatch"] is None
    assert first.meta["tick_ms"]["ring"] == pytest.approx(40.0)
    assert first.meta["tick_ms"]["total"] == pytest.approx(40.0)
    assert first.meta["semantic_ms"] == {"total": 30.0}
    assert first.meta["segmentation_ms"]["road"]["total"] == 12.0
    assert first.meta["head_trace_clock"] == "wall_time"
    assert first.meta["head_source_clock_basis"] == "acquire_return"
    rec = first.meta["head_sched"]["semantic"]
    assert rec["source_t"] == pytest.approx(1000.010)
    second = st.tick()
    reused = second.meta["head_sched"]["semantic"]
    assert reused["source_t"] == rec["source_t"]
    assert reused["source_seq"] == rec["source_seq"]
    assert reused["result_seq"] == rec["result_seq"]
    assert reused["publish_t"] == rec["publish_t"]
    assert reused["eligible_t"] == rec["eligible_t"]
    assert reused["eligible_t"] <= reused["dispatch_t"] <= reused["finish_t"]
    assert reused["attempt_eligible_t"] > rec["eligible_t"]
    assert reused["attempt_source_seq"] != rec["attempt_source_seq"]
    assert reused["result_available"] is True
    assert "semantic_ms" not in second.meta
    assert "segmentation_ms" not in second.meta
    assert second.meta["perception_ms"]["heads_sync"] is None


def test_stack_records_failed_camera_and_head_durations(monkeypatch):
    import beamng_autopilot.fsd_stack as module

    class Clock:
        value = 100.0

        def __call__(self):
            return self.value

    clock = Clock()
    monkeypatch.setattr(module.time, "perf_counter", clock)
    monkeypatch.setattr(module, "ASYNC_HEADS_ENABLED", False)

    class BrokenRing:
        def grab_ring(self):
            clock.value += 0.025
            raise RuntimeError("camera unavailable")

    st = _stack()
    st.ring = BrokenRing()
    out = st.tick()
    assert out.meta["perception_ms"]["camera_acquire"] == pytest.approx(25.0)
    assert out.meta["perception_ms"]["heads"] is None
    assert out.errors["ring"] == "camera unavailable"

    class BrokenHead:
        name = "semantic"

        def run(self, ctx):
            clock.value += 0.040
            raise RuntimeError("head unavailable")

    st.ring = _StubRing()
    st.hydra.add(BrokenHead())
    out = st.tick()
    assert out.meta["perception_ms"]["heads_sync"] == pytest.approx(40.0)
    assert out.meta["head_sched"]["semantic"]["result_available"] is False
    assert out.meta["head_sched"]["semantic"]["result_seq"] is None


def test_fsd_tick_candidates_survive_progress_gate() -> None:
    """An ego-anchored lane reference must not silently kill the lane-shift
    candidates via the forward-progress gate.  At least the 11 arc fan plus
    the shift family should reach the selector (a couple of straight arcs
    can legitimately collide with the stub obstacle at (6, 0) and drop).
    Regression: the far-first lane reference once rejected every shift and
    left only the arcs (town runs 2026-08-21).

    The threshold moved from 12 to 11 when T05 unified the ground plane:
    the road mask is now lifted onto the ROAD plane (0.17 m below the ego
    origin) instead of the origin plane, which shrinks the drivable mask
    (measured on this stub: 198 -> 179 drivable cells, -9.6%) and can drop
    one candidate at the progress gate.  The direction is deliberate -
    the old plane was 0.17 m too high, so it claimed pavement further out
    than the sensors actually saw - and the switch
    ``BEAMNG_GEOM_GROUND_PLANE=0`` restores the old behaviour for an A/B.
    """
    st = _stack()
    out = st.tick()
    meta = out.meta.get("planner", {})
    if meta.get("n_eval") is not None:
        assert meta["n_eval"] >= 11, meta


class _CountingObject(_FakeSemantic):
    """Object stub that counts runs and returns one world obstacle."""

    name = "object"

    def __init__(self) -> None:
        self.calls = 0

    def run(self, ctx):
        self.calls += 1
        from beamng_autopilot.vision.hydra import TaskOutput
        from beamng_autopilot.perception import Obstacle
        return TaskOutput(obstacles=[Obstacle(
            x=8.0, y=0.0, half_w=0.8, half_h=0.8,
            category="vehicle")])


def _range_with_moving_car():
    from beamng_autopilot.perception import Obstacle
    from beamng_autopilot.runtime import RangeSample
    return RangeSample(
        obstacles=[
            Obstacle(x=10.0, y=0.0, half_w=1.0, half_h=2.0,
                     category="vehicle", label="car",
                     velocity=np.array([5.0, 0.0]),
                     heading=0.0,
                     axis=np.array([1.0, 0.0]),
                     half_len=2.0, half_thick=1.0,
                     vehicle_id="v0"),
            Obstacle(x=6.0, y=0.0, half_w=1.0, half_h=1.0,
                     category="lidar"),
        ],
        ray_hits=[(6.0, -1.0), (6.0, 1.0)])


class _MovingCarRange:
    """Range stub returning one moving car; counts real scans."""

    def __init__(self) -> None:
        self.calls = 0

    def scan(self, pos):
        self.calls += 1
        return _range_with_moving_car()


def test_fsd_tick_object_throttle_reuses_last_output() -> None:
    st = _stack()
    from beamng_autopilot.vision.hydra import HydraNet
    st.hydra = HydraNet()
    obj = _CountingObject()
    st.hydra.add(obj)
    st.object_every_n = 2
    st._head_skip = {}
    st._last_heads = {}
    out1 = st.tick()
    assert obj.calls == 1
    out2 = st.tick()
    assert obj.calls == 1          # second tick reuses the last output
    assert out2.head_outputs["object"] is out1.head_outputs["object"]
    out3 = st.tick()
    assert obj.calls == 2          # third tick runs the head again


def test_fsd_tick_object_obstacles_fused_into_bev() -> None:
    st = _stack()
    from beamng_autopilot.vision.hydra import HydraNet
    st.hydra = HydraNet()
    obj = _CountingObject()
    st.hydra.add(obj)
    st.object_every_n = 1
    st._head_skip = {}
    st._last_heads = {}
    out = st.tick()
    assert out.meta.get("n_object_obstacles") == 1
    # world (8,0) -> ego (8,0) -> cell index in the 60x60@0.5 grid
    r = int((st.grid_n * st.grid_res * 0.5 - 8.0) / st.grid_res)
    assert 0 <= r < st.grid_n
    assert out.bev[r, st.grid_n // 2] > 0.0


def test_fsd_tick_range_throttle_reuses_last_scan() -> None:
    """range_every_n>1 polls LiDAR every n-th tick and reuses the last
    world-frame scan in between (static walls stay valid; the temporal
    occupancy filter bridges the gap)."""
    st = _stack()
    st.range_prov = _CountingRange()
    st.range_every_n = 3
    st._range_skip = 0
    st._last_range = None
    out1 = st.tick()
    assert st.range_prov.calls == 1
    out2 = st.tick()
    assert st.range_prov.calls == 1
    assert out2.ray_hits == out1.ray_hits
    assert out2.meta.get("n_obstacles", 0) >= 1
    out3 = st.tick()
    assert st.range_prov.calls == 1
    out4 = st.tick()
    assert st.range_prov.calls == 2          # fresh scan on the 4th tick


def test_fsd_tick_budget_defers_heavy_head_then_catches_up() -> None:
    """time_budget_s caps a tick: a due heavy head is deferred to a later
    affordable tick instead of freezing the control loop, and stays due
    until it actually runs."""
    import beamng_autopilot.fsd_stack as fs

    class _FakeClock:
        """Deterministic clock: advances 1 s between calls, so the tiny
        budget is always exceeded regardless of Windows timer jitter."""

        def __init__(self) -> None:
            self.t = 1000.0

        def __call__(self) -> float:
            self.t += 1.0
            return self.t

    _real_time = fs.time.time
    fs.time.time = _FakeClock()
    st = _stack()
    from beamng_autopilot.vision.hydra import HydraNet
    st.hydra = HydraNet()
    sem = _CountingSemantic()
    st.hydra.add(sem)
    st.semantic_every_n = 2
    st._head_skip = {}
    st._last_heads = {}
    try:
        out0 = st.tick(time_budget_s=1e-12)
        assert sem.calls == 0                # deferred, not run
        assert out0.meta.get("tick_budget_skips") == ["semantic"]
        out1 = st.tick()                     # no budget: catch-up runs it
        assert sem.calls == 1
        assert out1.head_outputs["semantic"] is not None
        assert "semantic" not in st._head_retry  # retry set is cleared
    finally:
        fs.time.time = _real_time


def test_fsd_tick_equal_heavy_cadences_stagger_ticks() -> None:
    """semantic_every_n == object_every_n offsets the object head by half
    a cycle so one tick never runs both heavy heads (the stutter source)."""
    st = _stack()
    from beamng_autopilot.vision.hydra import HydraNet
    st.hydra = HydraNet()
    sem = _CountingSemantic()
    obj = _CountingObject()
    st.hydra.add(sem)
    st.hydra.add(obj)
    st.semantic_every_n = 2
    st.object_every_n = 2
    st._head_phase = {"object": 1}
    st._head_skip = {}
    st._last_heads = {}
    for _ in range(4):
        st.tick()
    # cadence 2 -> each head runs on 2 of the 4 ticks, never together
    assert sem.calls == 2
    assert obj.calls == 2


def test_compensate_range_motion_predicts_dynamic_box_ahead() -> None:
    """A moving vehicle box is shifted by its world velocity over the
    reuse gap and inflated with a small safety margin."""
    out = compensate_range_motion(_range_with_moving_car(), 1.0)
    car = [o for o in out.obstacles
           if getattr(o, "vehicle_id", None) == "v0"][0]
    assert car.x == pytest.approx(15.0, abs=1e-6)   # 10 + 5 m/s * 1 s
    assert car.y == pytest.approx(0.0, abs=1e-6)
    assert car.half_w > 1.0                          # inflated for safety
    assert car.velocity is not None                  # keep track identity


def test_compensate_range_motion_leaves_static_boxes_untouched() -> None:
    """Walls / lidar clusters have no velocity and never move."""
    out = compensate_range_motion(_range_with_moving_car(), 1.0)
    lidar = [o for o in out.obstacles if o.category == "lidar"][0]
    assert lidar.x == 6.0 and lidar.y == 0.0
    assert out.ray_hits == [(6.0, -1.0), (6.0, 1.0)]
    assert compensate_range_motion(None, 5.0) is None


def test_compensate_range_motion_caps_stale_velocity() -> None:
    """Stale/erroneous velocities cannot teleport the box absurdly far."""
    from beamng_autopilot.perception import Obstacle
    from beamng_autopilot.runtime import RangeSample
    sample = RangeSample(
        obstacles=[
            Obstacle(x=10.0, y=0.0, half_w=1.0, half_h=2.0,
                     category="vehicle",
                     velocity=np.array([40.0, 0.0]),
                     half_len=2.0, half_thick=1.0),
        ],
        ray_hits=[])
    out = compensate_range_motion(sample, 10.0)      # dt capped at 2 s
    car = out.obstacles[0]
    assert (car.x - 10.0) <= RANGE_REUSE_MAX_PREDICT_M + 1e-9


def test_fsd_tick_range_reuse_compensates_vehicle_motion() -> None:
    """A reused LiDAR scan predicts moving boxes forward instead of
    replaying the stale scan pose."""
    st = _stack()
    st.range_prov = _MovingCarRange()
    st.range_every_n = 3
    st._range_skip = 0
    st._last_range = None
    import beamng_autopilot.fsd_stack as fs
    orig = fs.compensate_range_motion
    seen: list[float] = []
    try:
        fs.compensate_range_motion = (
            lambda s, dt: (seen.append(float(dt)),
                           orig(s, dt))[1])
        out1 = st.tick()
        assert st.range_prov.calls == 1
        assert not seen                       # fresh scan: no compensation
        st._last_range_t -= 1.0               # simulate a 1 s reuse gap
        out2 = st.tick()
        assert st.range_prov.calls == 1       # reuse, no new scan
        assert len(seen) == 1 and seen[0] >= 0.99
        assert out2.ray_hits == out1.ray_hits
        assert out2.meta.get("n_obstacles", 0) >= 2
    finally:
        fs.compensate_range_motion = orig


def test_fsd_tick_produces_fused_feature_map() -> None:
    """The FSD tick also emits the persistent multi-camera BEV feature
    map: the stub LiDAR obstacle votes into the obstacle channel and the
    semantic road mask into the drivable channel."""
    st = _stack()
    out = st.tick()
    assert out.feature_map is not None
    obs = out.feature_map.get("obstacle")
    assert obs is not None and obs.shape == (60, 60)
    r = int((st.grid_n * st.grid_res * 0.5 - 6.0) / st.grid_res)
    assert 0 <= r < st.grid_n
    assert float(obs[r, st.grid_n // 2]) > 0.5
    drv = out.feature_map.get("drivable")
    assert drv is not None and drv.shape == (60, 60)
    assert float(np.asarray(drv).max()) > 0.0


def test_fsd_tick_world_object_tracks_lidar_obstacle() -> None:
    """With the tracker wired in, LiDAR/YOLO detections are matched into
    persistent world-object tracks."""
    st = _stack()
    from beamng_autopilot.temporal import WorldObjectTracker
    st.tracker = WorldObjectTracker()
    out = st.tick()
    assert len(out.tracks) >= 1
    assert out.meta.get("n_tracks") >= 1
    t = out.tracks[0]
    assert abs(float(t.x) - 6.0) < 2.0
    assert abs(float(t.y)) < 2.0


def test_fsd_tick_route_intent_from_nav_route() -> None:
    """A nav route ahead is classified into a RoutingIntent (straight vs
    turn) that lowers the plan cruise speed for an upcoming bend."""
    st = _stack()
    xs = np.linspace(0.0, 40.0, 41)
    straight = np.column_stack([xs, np.zeros_like(xs)])
    out = st.tick(route_ref=straight)
    assert out.intent is not None
    assert out.meta.get("intent") == "straight"
    # right turn ~33 deg ahead is picked up and slows the plan target
    turn = np.array([[0.0, 0.0], [3.0, 0.0], [6.0, 0.0],
                     [10.0, 0.0], [14.0, 0.0], [20.0, 0.0],
                     [30.0, -10.0], [40.0, -26.0]])
    out2 = st.tick(route_ref=turn)
    assert out2.intent is not None
    assert out2.meta.get("intent") == "right"
    assert out2.meta.get("intent_turn_deg") is not None
    assert float(out2.meta.get("intent_speed", 12.0)) < 12.0


def test_route_is_real_reaches_the_lane_side_gate(monkeypatch) -> None:
    """A caller that ran local_route must be able to say the route is fake.

    ``local_route`` returns a straight line through the ego when there is
    no route, so ``route_ref is not None`` cannot distinguish real road
    geometry from a fabricated line.  fsd_drive sets ``route_is_real``;
    the stack must forward it as ``has_nav_route`` - the flag that lets
    the lane side gate abstain instead of measuring against that line
    (stage 13: live xy6 rejected the correctly centred lane 20/55 frames).
    """
    import beamng_autopilot.fsd_stack as fs

    seen: list[bool] = []
    real = fs.select_lane_reference

    def _spy(*args, **kwargs):
        seen.append(kwargs.get("has_nav_route"))
        return real(*args, **kwargs)

    monkeypatch.setattr(fs, "select_lane_reference", _spy)

    st = _stack()
    xs = np.linspace(0.0, 40.0, 41)
    fake = np.column_stack([xs, np.zeros_like(xs)])

    st.route_is_real = False
    st.tick(route_ref=fake)
    assert seen and seen[-1] is False, "the synthetic route must abstain"

    st.route_is_real = True
    st.tick(route_ref=fake)
    assert seen[-1] is True, "a real route keeps the side gate"

    # Default (no attribute): every existing caller keeps the old behaviour.
    del st.route_is_real
    st.tick(route_ref=fake)
    assert seen[-1] is True, "absent flag must not silently skip the gate"


def test_fsd_feature_map_rebuilds_per_tick() -> None:
    """A moving ego must not retain old ego-frame fmap evidence."""
    st = _stack()
    out1 = st.tick()
    first = out1.feature_map
    # Move the stub state and return a fresh tick; the feature-map object
    # represents the current ego snapshot, not an accumulated old frame.
    st.conn.get_state = lambda: type("S", (), {
        "pos": np.array([20.0, 0.0, 0.0]),
        "heading": 0.0, "speed": 5.0})()
    out2 = st.tick()
    assert out2.feature_map is not first


def test_tick_publishes_the_planning_scene() -> None:
    """One world model per tick: the planner's Scene is published so the
    safety layer evaluates the same occupancy and lane reference, and it
    carries the tick's perception snapshot for the freshness contract."""
    st = _stack()
    out = st.tick()
    assert out.scene is not None
    assert out.scene.grid is not None
    assert out.scene.perception_snapshot is out.snapshot
    assert out.scene.meta is out.meta


def test_tick_flat_fields_are_views_of_the_canonical_world_model() -> None:
    """The legacy flat tick attributes must be read-through views onto the
    canonical snapshot / planner Scene, never a second copy.

    A consumer that reads ``tick.bev`` / ``tick.lane_left`` must get the
    exact object the planner and the safety monitor used; a divergent
    copy is how a "single world model" silently becomes two.
    """
    st = _stack()
    out = st.tick()
    assert out.snapshot is not None and out.scene is not None
    for name in ("bev", "drivable", "observed", "feature_map",
                 "lane_envelope", "frame", "cam", "head_outputs",
                 "tracks", "errors", "ray_hits"):
        assert getattr(out, name) is getattr(out.snapshot, name), name
    for name in ("lane_left", "lane_right", "intent"):
        assert getattr(out, name) is getattr(out.scene, name), name
    assert out.lane_width == out.scene.lane_width


def test_tick_views_track_a_rebound_snapshot_and_scene() -> None:
    """Re-binding the canonical objects must move the flat views with
    them - otherwise a staged pre-bind value could leak out later."""
    st = _stack()
    out = st.tick()
    bev = np.arange(9, dtype=np.float32).reshape(3, 3)
    out.snapshot = replace(out.snapshot, bev=bev)
    assert out.bev is bev
    scene = replace(out.scene, lane_width=3.25)
    out.scene = scene
    assert out.lane_width == 3.25


def test_strict_tick_marks_the_scene_strict_perception() -> None:
    """FSD realism: the published Scene carries the strict-perception
    flag, so the safety monitor fails closed instead of falling back to
    the nav route when no sensor lane exists."""
    st = _stack()
    st.lane_mode = "sensor"
    st.strict_sensor = True
    out = st.tick()
    assert out.scene is not None
    assert out.scene.strict_perception is True


def test_map_mode_scene_is_not_strict_perception() -> None:
    """The legacy map-lane compatibility mode must stay non-strict."""
    st = _stack()
    st.lane_mode = "map"
    st.strict_sensor = False
    out = st.tick()
    assert out.scene is not None
    assert out.scene.strict_perception is False


def test_strict_tick_never_seeds_lane_candidates_from_route(
        monkeypatch) -> None:
    """The strict candidate family must not use map geometry laterally.

    The nav route is valid navigation intent, but when strict perception
    has no sensor lane the planner is only allowed the ego-anchored arc
    fan.  The lateral policy must therefore return ``none`` rather than
    feeding the route into ``sample_lane_shift``.
    """
    import beamng_autopilot.fsd_stack as fs

    st = _stack()
    st.lane_mode = "sensor"
    st.strict_sensor = True
    route = np.column_stack([np.linspace(0.0, 40.0, 41),
                             np.zeros(41)])
    seen = []
    original = fs.sample_lane_shift

    def _spy(reference, *args, **kwargs):
        seen.append(np.asarray(reference, dtype=float).copy())
        return original(reference, *args, **kwargs)

    monkeypatch.setattr(fs, "sample_lane_shift", _spy)
    out = st.tick(route_ref=route)
    assert out.scene is not None and out.scene.strict_perception
    assert out.meta.get("lateral_candidate_src") in (
        "sensor", "envelope", "none")
    assert not any(np.allclose(ref, route) for ref in seen)


def test_strict_tick_never_constructs_map_lane(monkeypatch) -> None:
    """Strict FSD must not build map-lane geometry at all.

    The route is navigation intent; constructing the map-prior own lane
    keeps route geometry in the lateral decision chain even when a later
    strict check discards it.
    """
    import importlib

    lr = importlib.import_module(
        "beamng_autopilot.planning.local_route")

    calls = []

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        return None

    st = _stack()
    st.lane_mode = "sensor"
    st.strict_sensor = True
    route = np.column_stack([np.linspace(0.0, 40.0, 41),
                             np.zeros(41)])
    monkeypatch.setattr(lr, "map_lane_local", _spy)
    out = st.tick(route_ref=route)
    assert calls == []
    assert out.scene is not None and out.scene.strict_perception


def test_strict_tick_without_perception_lane_has_no_route_plan(
        monkeypatch) -> None:
    """A strict scene with no perception lane must fail closed.

    The nav route remains available for intent and longitudinal planning,
    but the planner Scene must not carry it as a driving trajectory.
    """
    st = _stack()
    st.lane_mode = "sensor"
    st.strict_sensor = True
    monkeypatch.setattr(st, "_sensor_lane", lambda *args, **kwargs: None)
    route = np.column_stack([np.linspace(0.0, 40.0, 41),
                             np.zeros(41)])
    out = st.tick(route_ref=route)
    assert out.scene is not None
    assert out.scene.strict_perception
    assert out.scene.lane_ref is None
    assert out.scene.route is None
    assert out.meta.get("lateral_candidate_src") == "none"
    # No lateral authority means no published trajectory at all - not even
    # a raw kinematic arc, which carries no lane geometry either.
    assert out.best_path is None
    assert out.meta.get("plan_blocked") == "no_perception_lane"


def test_plan_blocked_authority_matches_the_arbiter() -> None:
    """The stack must accept exactly the lane sources the arbiter accepts.

    Divergence is a real failure: the arbiter reads
    ``plan_blocked="no_perception_lane"`` as "the lane itself is missing"
    and refuses the legal degradation, even when the lane was a valid
    corridor/paved perception candidate.
    """
    import beamng_autopilot.fsd_stack as fs
    from beamng_autopilot.planning.arbiter import strict_lane_unavailable

    for src in ("sensor", "corridor", "paved", "none", "map", "",
                "unavailable", None):
        assert ((not fs._lane_authorizes_plan(src))
                == strict_lane_unavailable(True, "", src)), src


def test_corridor_and_paved_are_not_labelled_no_perception_lane(
        monkeypatch) -> None:
    """A blocked corridor/paved tick keeps its legal degradation.

    ``arbiter.strict_lane_unavailable`` accepts sensor, corridor and paved
    as perception authorities.  The stack used to publish
    ``plan_blocked="no_perception_lane"`` for every non-sensor source, and
    the arbiter then refused the fallback as if the lane were missing.
    """
    import beamng_autopilot.fsd_stack as fs
    from beamng_autopilot.lane.reference import LaneReference
    from beamng_autopilot.planning.arbiter import strict_lane_unavailable

    route = np.column_stack([np.linspace(0.0, 40.0, 41),
                             np.zeros(41)])
    for src in ("corridor", "paved"):
        st = _stack()
        st.lane_mode = "sensor"
        st.strict_sensor = True
        ref = LaneReference(
            center=route, left=route + np.array([0.0, 1.75]),
            right=route - np.array([0.0, 1.75]), width=3.5, src=src,
            strict=True, boundaries=True, two_sided=True, fresh_obs=True)
        monkeypatch.setattr(fs, "select_lane_reference",
                            lambda *args, **kwargs: ref)
        monkeypatch.setattr(fs, "select_trajectory",
                            lambda *args, **kwargs: (None, {}))
        out = st.tick(route_ref=route)
        assert out.best_path is None
        assert out.meta.get("plan_blocked") != "no_perception_lane"
        assert strict_lane_unavailable(
            True, out.meta.get("plan_blocked"), src) is False


def test_tick_freezes_the_snapshot_before_planning(monkeypatch) -> None:
    """The planner must consume the SAME perception snapshot the tick
    published - the snapshot is frozen before planning runs, so planning is
    provably a consumer of perception rather than a sibling of it."""
    import beamng_autopilot.fsd_stack as fs
    st = _stack()
    seen: dict = {}
    real = fs.select_trajectory

    def _spy(scene, fans, constraints, **kwargs):
        seen["snapshot"] = getattr(scene, "perception_snapshot", None)
        seen["bev"] = getattr(seen["snapshot"], "bev", None)
        return real(scene, fans, constraints, **kwargs)

    monkeypatch.setattr(fs, "select_trajectory", _spy)
    out = st.tick()
    assert seen["snapshot"] is out.snapshot
    assert seen["snapshot"] is not None
    # Perception was complete at planning time, not back-filled afterwards.
    assert seen["bev"] is not None
    assert seen["snapshot"].tick_id == out.snapshot.tick_id


def test_the_tick_publishes_the_reference_stability_verdict() -> None:
    """P1-2 wiring guard: the stability verdict must reach out.meta.

    A missing key here is invisible in the pure tracker tests and was
    exactly how a NameError (a local read before its assignment) silently
    removed the whole stability telemetry from four live runs.
    """
    st = _stack()
    out = st.tick()
    for key in ("ref_authority", "ref_stability_reason", "ref_side",
                "ref_lat_m", "ref_stable_ticks", "ref_side_flips",
                "ref_flip"):
        assert key in out.meta, key
    assert out.meta["ref_authority"] in ("full", "limited")


def test_published_lane_reference_tags_geometry_and_evidence():
    """发布层：几何身份 + 三个证据位必须来自**被接受的那一帧**。

    ``lane_ref_geom_id`` 是"同一参考几何"的版本号（plan §3.3-4）；空参考
    必须**不带** id——两个都不存在的参考不能看起来像"两个匹配的几何"
    （2026-09-22 实测 20 帧里 16 帧带过不存在的 id）。
    """
    from types import SimpleNamespace

    from beamng_autopilot.fsd_stack import _publish_lane_reference
    from beamng_autopilot.lane import LaneReference

    ref = LaneReference(
        center=np.column_stack([np.linspace(0.0, 10.0, 6),
                                np.full(6, -1.8)]),
        src="sensor", two_sided=True, fresh_obs=True, inferred=False,
        meta={"lane_src": "sensor", "lane_side_off_m": -1.8})
    out = SimpleNamespace(meta={})
    _publish_lane_reference(out, ref)
    assert out.lane_ref is ref.center
    assert out.meta["lane_src"] == "sensor"
    assert out.meta["lane_ref_geom_id"] == ref.geom_id
    assert out.meta["lane_ref_two_sided"] == 1
    assert out.meta["lane_ref_fresh_obs"] == 1
    assert out.meta["lane_ref_inferred"] == 0

    empty = LaneReference(center=None, src="perception-unavailable")
    out2 = SimpleNamespace(meta={})
    _publish_lane_reference(out2, empty)
    assert out2.meta["lane_ref_geom_id"] is None, "空参考不能带几何 id"
    assert out2.meta["lane_ref_two_sided"] == 0
    assert out2.lane_ref is None


def test_ref_support_digest_reads_this_ticks_boundaries_not_out_lane_left():
    """T03 支持度必须量在本帧几何上，不能读 ``out.lane_left``。

    ``out`` 每个 tick 新建，而 ``out.lane_left`` / ``out.lane_right`` 在
    ``tick`` 里比这段摘要更靠后才赋值。旧写法读 ``out.lane_left``，于是
    ``lane_left_support`` / ``lane_right_support`` 两个键从来没被算出来过
    ——``s39_live_r1`` 71/71 帧都是 ``None``，图上看是"没有证据"，实际是
    "根本没测"。这里把 ``out.lane_left`` 留空来复现那个时刻。

    若有人把参数改回 ``out.lane_left``，两个键会直接消失，本测试红。
    """
    from beamng_autopilot.fsd_stack import (
        FSDTick, _publish_ref_support)

    calls = []

    class _Evidence:
        def support_digest(self, pts, now=None, role="candidate"):
            calls.append((role, np.asarray(pts, dtype=float).copy()))
            return {"role": role, "n_points": len(pts)}

        def local_bands(self, pos, heading, now=None):
            return [{"band": "near"}]

    class _Head:
        _evidence = _Evidence()

    class _Hydra:
        _heads = {"semantic": _Head()}

    stack = type("S", (), {"hydra": _Hydra()})()
    out = FSDTick()
    out.lane_ref = np.array([[0.0, 0.0], [5.0, 0.0]])
    # The exact state _publish_ref_support sees inside tick(): the
    # publish block for lane_left has NOT run yet.
    assert out.lane_left is None

    left = np.array([[0.0, 1.75], [5.0, 1.75]])
    right = np.array([[0.0, -1.75], [5.0, -1.75]])
    _publish_ref_support(out, left, right, [0.0, 0.0, 0.0], 0.0, stack)

    roles = [c[0] for c in calls]
    assert "lane_left_boundary" in roles, roles
    assert "lane_right_boundary" in roles, roles
    # And the geometry handed over is the ARGUMENT, not out's stale None.
    by_role = {r: pts for r, pts in calls}
    assert np.array_equal(by_role["lane_left_boundary"], left)
    assert np.array_equal(by_role["lane_right_boundary"], right)
    assert out.meta["lane_left_support"]["n_points"] == 2
    assert out.meta["lane_right_support"]["n_points"] == 2
    assert out.meta["line_evidence_bands"] == [{"band": "near"}]


def test_ref_support_digest_skips_boundaries_that_do_not_exist():
    """没有那条边就不要伪造一条：缺边 = 不发布该键。"""
    from beamng_autopilot.fsd_stack import FSDTick, _publish_ref_support

    calls = []

    class _Evidence:
        def support_digest(self, pts, now=None, role="candidate"):
            calls.append(role)
            return {"role": role, "n_points": len(pts)}

    class _Head:
        _evidence = _Evidence()

    stack = type("S", (), {"hydra": type(
        "H", (), {"_heads": {"semantic": _Head()}})()})()
    out = FSDTick()
    out.lane_ref = np.array([[0.0, 0.0], [5.0, 0.0]])
    _publish_ref_support(out, None, None, [0.0, 0.0, 0.0], 0.0, stack)
    assert calls == ["lane_centre (offset from the paint by construction)"]
    assert "lane_left_support" not in out.meta
    assert "lane_right_support" not in out.meta


def test_semantic_to_meta_carries_the_extractor_drop_counts():
    """掩码→标线提取器的丢弃统计必须进遥测，且白/黄分开。

    ``_mask_to_markings`` 一直写 ``components`` / ``drops``（以
    ``"<L|R>:<reason>"`` 为键）/ ``kept`` / ``kinds``，但 ``detect_lines``
    从没把 debug dict 传进去，于是这些键**一直是空**——s40 r1 实测每个
    ``line_cand_*`` 字段都是 ``None``。"右边线不见了"因此无法区分是**提取
    阶段丢了**还是**配对阶段拒了**。

    白、黄两臂必须分开记：``_mask_to_markings`` 在入口把计数器清零，共用
    一个 dict 会让黄色臂把白色臂的丢弃数擦掉——而被擦掉的白色丢弃数正是
    要查的那一份。
    """
    head = type("O", (), {"meta": {
        "markings": [],
        "line_candidates": {
            "white_extract": {"components": 9,
                              "drops": {"R:jagged": 3},
                              "kept": 6, "kinds": {"solid": 4}},
            "yellow_extract": {"components": 2,
                               "drops": {"L:side": 1},
                               "kept": 1, "kinds": {"solid": 1}},
            "line_candidate_gate": {"gate": True, "kept": 5,
                                    "dropped": {"blob": 1}},
        },
    }})()
    out = semantic_to_meta({"semantic": head})
    assert out["line_cand_white_components"] == 9
    assert out["line_cand_white_drops"] == {"R:jagged": 3}
    assert out["line_cand_white_kept"] == 6
    assert out["line_cand_yellow_drops"] == {"L:side": 1}
    assert out["line_cand_gate"]["dropped"] == {"blob": 1}


def test_detect_lines_records_the_white_extraction_separately():
    """``detect_lines`` 必须把**分开的** debug dict 传给白色臂。

    缺陷在**调用点**，不在被调用的函数：``_mask_to_markings`` 入口清零
    计数器，所以 ``detect_lines`` 传同一个 dict 给白、黄两臂时，黄色会把
    白色的丢弃数擦掉。只测辅助函数抓不到这个（变异验证过：把两处改成
    共用一个 dict，断言辅助函数的测试仍然全绿）。所以这里从真正的入口
    跑一遍，断言白色那份在函数返回后依然存在且是独立对象。
    """
    import numpy as np

    from beamng_autopilot.vision.segmentation import Segmenter

    class _Cam:
        cx = 100.0
        cy = 100.0

        def project(self, pts, pos, heading):
            n = len(pts)
            return np.zeros(n), np.zeros(n), np.ones(n, bool)

    seg = Segmenter.__new__(Segmenter)
    seg._prev_line = None
    # BOTH arms must be live, otherwise the shared-dict mutation is
    # invisible: if the yellow arm never runs, nothing can erase the white
    # stats.  So paint one white pixel (bright, unsaturated -> white arm)
    # and one yellow pixel (H=22, S=255, V=255 -> cv_yellow, yellow arm).
    frame = np.zeros((20, 20, 3), np.uint8)
    frame[8, 8] = (255, 255, 255)          # white paint
    frame[12, 12] = (255, 255, 0)          # yellow paint (RGB)
    line_mask = np.zeros((20, 20), bool)
    line_mask[10, 10] = True               # keep the white arm's mask alive
    debug: dict = {}
    seg.detect_lines(
        frame, _Cam(), np.array([0.0, 0.0, 0.0]), 0.0,
        line_mask=line_mask,
        road_mask=np.ones((20, 20), bool),
        debug=debug)
    wsub = debug.get("white_extract")
    assert isinstance(wsub, dict), debug.keys()
    for key in ("components", "kept", "drops", "kinds"):
        assert key in wsub, f"白色臂的 {key} 没写进自己的 dict"


def test_semantic_to_meta_omits_extractor_keys_when_absent():
    """没跑提取器时不要发布这些键：缺测 ≠ 0 个丢弃。"""
    head = type("O", (), {"meta": {"markings": []}})()
    out = semantic_to_meta({"semantic": head})
    for key in ("line_cand_white_drops", "line_cand_yellow_drops",
                "line_cand_white_components", "line_cand_yellow_components",
                "line_cand_gate"):
        assert key not in out, key


def test_detect_lines_keeps_white_stats_when_the_yellow_arm_also_runs():
    """两臂都跑时，白色那份统计不能被黄色臂清零（共用 dict 的真实后果）。

    这是上一条的加强版：上一条只能证明白色臂**跑了**，不能证明它的统计
    在黄色臂之后**还在**。``_mask_to_markings`` 入口清零计数器，所以
    ``_ydbg = _wdbg`` 这种写法会让白色丢弃数消失——而它正是"右边界为什么
    不见"要查的那一份。变异验证：改成共用 dict，本测试红。
    """
    import numpy as np

    from beamng_autopilot.vision.segmentation import Segmenter

    class _Cam:
        cx = 100.0
        cy = 100.0

        def project(self, pts, pos, heading):
            n = len(pts)
            return np.zeros(n), np.zeros(n), np.ones(n, bool)

    seg = Segmenter.__new__(Segmenter)
    seg._prev_line = None
    frame = np.zeros((24, 24, 3), np.uint8)
    # 白色臂：多个亮而不饱和的像素 -> 一个真实连通域
    frame[4:9, 4:9] = (255, 255, 255)
    # 黄色臂：H≈22 的黄色块 -> cv_yellow 非空
    frame[16:21, 16:21] = (255, 200, 0)
    line_mask = np.zeros((24, 24), bool)
    line_mask[6, 6] = True
    debug: dict = {}
    seg.detect_lines(
        frame, _Cam(), np.array([0.0, 0.0, 0.0]), 0.0,
        line_mask=line_mask, road_mask=np.ones((24, 24), bool), debug=debug)
    wsub = debug["white_extract"]
    ysub = debug.get("yellow_extract")
    assert ysub is not None, "黄色臂没跑，这条测试就没意义"
    assert wsub is not ysub, "白黄两臂共用了同一个 debug dict"
    # 白色臂确实处理过连通域（不是被清空的空壳）
    assert wsub["components"] >= 1, wsub


class TestDropHeightHist:
    """What the extractor threw away, in one telemetry row (doc §8.19).

    The extractor drops 96% of its components on ``small_h`` / ``small_area``
    (measured over 1147 frames: 216k and 77k).  The open question is whether
    those were real lines.  The pair ``(reason, height bucket)`` plus a
    paint-pixel count answers it without shipping 4000 tuples per frame.
    """

    def test_a_short_component_with_real_paint_is_visible(self):
        from beamng_autopilot.fsd_stack import _drop_height_hist
        # (side, reason, w, h, area, n_px, gt_px) - a 6 px tall component
        # that still covers 40 annotated paint pixels is a line LOST.
        hist = _drop_height_hist([("L", "small_h", 2, 6, 22, 22, 40)])
        assert hist == {"small_h@4px": [1, 40]}

    def test_heights_land_in_the_right_buckets(self):
        from beamng_autopilot.fsd_stack import _drop_height_hist
        rows = [
            ("L", "small_h", 1, 0, 5, 5, 0),      # 0 -> first bucket
            ("L", "small_h", 1, 3, 5, 5, 0),      # 3 -> 0
            ("L", "small_h", 1, 4, 5, 5, 0),      # 4 -> 4
            ("L", "small_h", 1, 17, 5, 5, 0),     # 17 -> 12
            ("L", "small_h", 1, 18, 5, 5, 0),     # 18 -> 18
            ("L", "small_h", 1, 500, 5, 5, 0),    # clamp -> 32
        ]
        hist = _drop_height_hist(rows)
        assert hist == {
            "small_h@0px": [2, 0],
            "small_h@4px": [1, 0],
            "small_h@12px": [1, 0],
            "small_h@18px": [1, 0],
            "small_h@32px": [1, 0],
        }

    def test_counts_and_paint_accumulate_per_key(self):
        from beamng_autopilot.fsd_stack import _drop_height_hist
        rows = [("R", "small_area", 3, 10, 20, 20, 5),
                ("R", "small_area", 3, 11, 21, 21, 7)]
        assert _drop_height_hist(rows) == {"small_area@8px": [2, 12]}

    def test_nothing_dropped_is_none_not_an_empty_dict(self):
        from beamng_autopilot.fsd_stack import _drop_height_hist
        assert _drop_height_hist(None) is None
        assert _drop_height_hist([]) is None

    def test_a_malformed_row_is_skipped_not_fatal(self):
        from beamng_autopilot.fsd_stack import _drop_height_hist
        rows = [("L", "small_h", 1, "x", 5, 5, 0),
                ("L", "small_h", 1, 6, 5, 5, 9)]
        assert _drop_height_hist(rows) == {"small_h@4px": [1, 9]}
