"""Offline tests for temporal fusion (EMA occupancy + object tracking)."""

from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.temporal import (
    TemporalOccupancyFilter,
    TrackedObject,
    WorldObjectTracker,
)


def test_filter_smooths_single_glitch() -> None:
    f = TemporalOccupancyFilter(n=30, res=0.5, conf_bias=0.5)
    # long history of wall present
    wall = np.zeros((30, 30), dtype=np.float32)
    wall[:, 15] = 1.0
    for _ in range(8):
        f.update(wall, 0.1)
    assert f.occupied_mask(0.6)[:, 15].mean() > 0.8
    # a single frame where the wall vanishes -> filter should keep most
    # of the wall (a one-frame LiDAR miss is not "wall gone")
    f.update(np.zeros((30, 30), dtype=np.float32), 0.1)
    assert f.occupied_mask(0.6)[:, 15].mean() > 0.5
    # but sustained disappearance eventually fades it
    for _ in range(16):
        f.update(np.zeros((30, 30), dtype=np.float32), 0.1)
    assert f.occupied_mask(0.6)[:, 15].mean() < 0.3


def test_filter_remembers_through_many_frames() -> None:
    f = TemporalOccupancyFilter(n=20, res=0.5)
    blob = np.zeros((20, 20), dtype=np.float32)
    blob[5, 5] = 1.0
    f.update(blob, 0.1)
    assert f.raster()[5, 5] > 0.5


def test_tracker_associates_and_smoothes_velocity() -> None:
    tr = WorldObjectTracker(match_m=2.0, dt_default=0.1)
    # an object moving +1 m/frame in x
    tr.update([(0.0, 0.0, "car")], 0.1)
    tr.update([(1.0, 0.0, "car")], 0.1)
    active = tr.update([(2.0, 0.0, "car")], 0.1)
    assert len(active) == 1
    t = active[0]
    assert t.matches == 3
    assert t.vx > 5.0  # ~10 m/s


def test_tracker_prunes_lost() -> None:
    tr = WorldObjectTracker(max_lost=2, dt_default=0.1)
    tr.update([(0.0, 0.0, "cone")], 0.1)
    tr.update([], 0.1)
    tr.update([], 0.1)
    active = tr.update([], 0.1)
    # after 3 missed frames (lost > max_lost=2) the track is gone
    assert len(active) == 0


def test_tracker_new_detection_new_track() -> None:
    tr = WorldObjectTracker(match_m=1.0)
    active = tr.update([(10.0, 10.0, "ped")], 0.1)
    assert len(active) == 1
    assert active[0].category == "ped"


def test_tracker_multiple_objects_distinct_tracks() -> None:
    tr = WorldObjectTracker(match_m=2.0)
    tr.update([(0.0, 0.0, "a"), (10.0, 0.0, "b")], 0.1)
    n2 = tr.update([(0.5, 0.0, "a"), (10.5, 0.0, "b")], 0.1)
    assert len(n2) == 2
    ids = {t.track_id for t in n2}
    assert len(ids) == 2

# --- Association: three measured false-velocity sources ------------------
# STEP3 (2026-11-29) graded 87 roadside tracks ``braking_obstacle`` while
# the car drove past.  Their measured net/path ratio was p50 = 0.27 while
# the reported |v| was p50 = 0.98 m/s: the tracks were being handed between
# neighbouring clusters, not travelling.

def test_a_rematch_after_lost_frames_does_not_inflate_speed() -> None:
    """Velocity divides by the real gap since the last match, not one dt.

    A track unmatched for three frames really moved ``4 * dt`` worth of
    time; dividing by one ``dt`` tripled its speed.
    """
    tr = WorldObjectTracker(match_m=2.0, dt_default=0.5)
    tr.update([(0.0, 0.0, "car")], 0.5)
    tr.update([], 0.5)
    tr.update([], 0.5)
    tr.update([], 0.5)
    # 1.0 m of real motion over 2.0 s = 0.5 m/s, not 2.0 m/s
    active = tr.update([(1.0, 0.0, "car")], 0.5)
    t = active[0]
    assert t.lost == 0
    assert abs(t.vx) <= 0.6, f"one-frame dt inflated it: {t.vx}"


def test_lidar_and_raycast_are_never_the_same_track() -> None:
    """Two sources describing one hedge must not swap identity.

    A step between them is a sensor disagreement, and differencing it
    produced "motion" that the risk layer extrapolated across the road.
    """
    tr = WorldObjectTracker(match_m=3.0, dt_default=0.5)
    tr.update([(10.0, 0.0, "lidar")], 0.5)
    # 1 m away, well inside match_m, but a different source
    active = tr.update([(11.0, 0.0, "raycast")], 0.5)
    cats = sorted(t.category for t in active)
    assert cats == ["lidar", "raycast"], cats
    lidar = next(t for t in active if t.category == "lidar")
    assert lidar.matches == 1          # not re-matched
    assert lidar.vx == 0.0             # no velocity invented


def test_a_row_of_roadside_trees_does_not_produce_handoff_velocity() -> None:
    """A cluster hopping between neighbouring trunks reports no velocity.

    Reproduces r3 tid=641: the "object" bounced over 2-8 m for 19 s with a
    net displacement of 4.7 m while reporting +-2.5 m/s.
    """
    tr = WorldObjectTracker(match_m=3.0, dt_default=0.5)
    # A tree row 2.5 m apart; the cluster alternates between two of them.
    seq = [(0.0, 0.0), (2.5, 0.0), (0.0, 0.0), (2.5, 0.0), (0.0, 0.0),
           (2.5, 0.0)]
    last = None
    for x, y in seq:
        last = tr.update([(x, y, "lidar")], 0.5)
    assert len(last) == 1
    t = last[0]
    assert t.matches == len(seq)
    assert t.vx == 0.0 and t.vy == 0.0, (
        f"hand-off produced fake velocity {t.vx:.2f},{t.vy:.2f}")


def test_a_real_crossing_vehicle_keeps_its_velocity() -> None:
    """The safety side: a genuinely moving track must NOT be zeroed.

    A car crossing at a constant 4 m/s (with a slight arc, as a real
    turning vehicle has) has net/path ~ 1.0, so the oscillation gate must
    leave its velocity alone - the risk layer needs it to predict the
    intrusion.
    """
    tr = WorldObjectTracker(match_m=3.0, dt_default=0.5)
    v, dt = 4.0, 0.5
    last = None
    for i in range(7):
        x = v * dt * i
        y = 0.02 * (v * dt * i) ** 2    # gentle arc: 0.3 m over 12 m
        last = tr.update([(x, y, "lidar")], dt)
    t = last[0]
    assert t.matches == 7
    assert t.vx > 0.8 * v, f"real crossing slowed to {t.vx:.2f}"
    assert abs(t.vy) < 0.5 * v


@pytest.mark.parametrize("origin,yaw", [
    ((2., 0.), 0.), ((0., 0.), np.deg2rad(20.)),
    ((-.5, 1.), np.deg2rad(-35.)), ((0., 0.), np.pi),
])
def test_occluded_obstacle_remains_at_world_location_after_ego_motion(origin, yaw):
    from beamng_autopilot.occupancy import OccupancyGrid

    f = TemporalOccupancyFilter(n=60, res=.5)
    old = OccupancyGrid(60, 60, .5)
    new = OccupancyGrid(60, 60, .5, origin=origin, heading=yaw)
    point = (8.25, .25)
    first, last = old.world_to_cell(*point), new.world_to_cell(*point)
    assert first != last
    raw = np.zeros_like(f.occ)
    raw[first] = 1.
    f.align_pose(old.origin, old.heading)
    f.update(raw, 0.)
    f.update(raw, .25)
    f.align_pose(new.origin, new.heading)
    f.update(np.zeros_like(raw), .25)
    assert f.occupied_mask()[last]
    assert not f.occupied_mask()[first]
    assert f.occupied_mask().sum() == 1


def test_small_motion_accumulates_without_smearing_history():
    f = TemporalOccupancyFilter(n=60, res=.5)
    f.align_pose((0., 0.), 0.)
    raw = np.zeros_like(f.occ)
    raw[13, 29] = 1.
    f.update(raw, 0.)
    for i in range(1, 21):
        f.align_pose((.1 * i, 0.), 0.)
        f.update(np.zeros_like(raw), .005)
    assert f.occupied_mask().sum() == 1
    assert f.occupied_mask()[17, 29]


def test_out_of_view_invalid_and_reset_evidence_never_wraps_around():
    f = TemporalOccupancyFilter(n=20, res=.5)
    raw = np.ones_like(f.occ)
    for pose in [(100., 0.), (float("nan"), 0.), None]:
        f.align_pose((0., 0.), 0.)
        f.update(raw, 0.)
        if pose is None:
            f.clear()
        else:
            f.align_pose(pose, 0.)
        assert np.all(f.raster() == .5)
        f.align_pose((0., 0.), 0.)
        assert not np.any(f.occupied_mask())
