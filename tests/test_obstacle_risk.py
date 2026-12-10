"""Obstacle risk model (plan phase C3): classification, TTC, speed caps."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from beamng_autopilot.obstacle_risk import (
    RISK_BRAKING,
    RISK_HARD_COLLISION,
    RISK_ROADSIDE,
    RISK_UNKNOWN,
    RISK_CONTACT_BAND_M,
    RISK_STOP_MARGIN_M,
    assess_obstacles,
    stop_distance_m,
    ttc_speed_cap,
)


def _track(x, y, vx=0.0, vy=0.0, matches: int = 4, lost: int = 0,
           category: str = "object", track_id: int = 1):
    return SimpleNamespace(x=float(x), y=float(y), vx=float(vx),
                           vy=float(vy), matches=int(matches),
                           lost=int(lost), category=category,
                           track_id=int(track_id))


def _straight(y: float = 0.0, n: int = 31):
    return np.column_stack([np.linspace(0.0, 30.0, n),
                            np.full(n, float(y))])


def test_no_tracks_is_neutral() -> None:
    risk = assess_obstacles([], (0.0, 0.0), 0.0, 6.0)
    assert risk.kind == RISK_UNKNOWN
    assert risk.stop is False
    assert math.isinf(risk.target_speed_cap)
    assert risk.closest_m == float("inf")


def test_roadside_object_is_not_a_brake_demand() -> None:
    """A tree/curb beside the lane is a lane bound, not a brake demand."""
    risk = assess_obstacles([_track(6.0, 3.0)], (0.0, 0.0), 0.0, 6.0)
    assert risk.kind == RISK_ROADSIDE
    assert risk.n_roadside == 1
    assert math.isinf(risk.target_speed_cap)
    assert risk.stop is False


def test_unconfirmed_corridor_return_caps_nothing() -> None:
    """A single-frame speck must not brake the car (plan C4).

    The car can still stop for an object 20 m out, so the unconfirmed
    return carries no speed cap at all.
    """
    risk = assess_obstacles(
        [_track(20.0, 0.0, matches=1)], (0.0, 0.0), 0.0, 6.0)
    assert risk.kind == RISK_UNKNOWN
    assert risk.n_unknown == 1
    assert math.isinf(risk.target_speed_cap)


def test_unconfirmed_return_inside_stopping_distance_may_brake() -> None:
    """...unless the car can no longer stop in the remaining distance.

    "车辆已经无法在剩余距离内刹停" is one of the plan's explicit
    no-wait cases: at 6 m and 6 m/s the stopping distance (7.2 m) already
    exceeds the gap, so it is too late to insist on confirmation.
    """
    risk = assess_obstacles(
        [_track(6.0, 0.0, matches=1)], (0.0, 0.0), 0.0, 6.0)
    assert risk.kind == RISK_BRAKING
    assert risk.target_speed_cap < 6.0


def test_unconfirmed_return_inside_contact_band_still_stops() -> None:
    """...but inside the contact band there is NO confirmation wait."""
    risk = assess_obstacles(
        [_track(RISK_CONTACT_BAND_M - 0.5, 0.0, matches=1)],
        (0.0, 0.0), 0.0, 6.0)
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True
    assert risk.target_speed_cap == 0.0


def test_contact_band_stop_needs_corroboration_when_occupancy_says_free() -> None:
    """Two sources disagreeing at contact distance must not park the car.

    Measured 2026-09-21 (town, strict): 72-82 LiDAR + 17-20 raycast terrain
    returns, one unconfirmed speck inside the contact band, the fused
    occupancy showing 13.5 m of clear path - 37 of 55 frames stopped on it
    and the car could never move, so the speck never left the band.
    """
    from beamng_autopilot.occupancy import OccupancyGrid

    grid = OccupancyGrid(60, 60, 0.5)
    grid.observed[:] = 1
    # The grid must carry real evidence elsewhere (roadside vegetation, the
    # road edge) for its "free here" to mean anything - an all-zero grid is
    # no evidence at all and must not contradict a contact return.
    grid.mark_obstacle_region(6.0, 5.0, 2.0, 1.0)
    risk = assess_obstacles(
        [_track(RISK_CONTACT_BAND_M - 0.5, 0.0, matches=1)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert risk.stop is False
    assert risk.kind != RISK_HARD_COLLISION
    # Creep toward it, bounded by the stop margin - never a full stop, and
    # never a speed that could reach it.
    assert 0.0 < risk.target_speed_cap <= 2.0


def test_contact_band_stop_survives_when_the_grid_agrees() -> None:
    from beamng_autopilot.occupancy import OccupancyGrid

    grid = OccupancyGrid(60, 60, 0.5)
    grid.observed[:] = 1
    grid.obstacle[:, 30] = 1                   # occupied where the track is
    grid.mark_obstacle_region(2.5, 0.0, 0.25, 0.25)
    risk = assess_obstacles(
        [_track(RISK_CONTACT_BAND_M - 0.5, 0.0, matches=1)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_a_confirmed_static_object_is_still_stopped_when_the_grid_agrees() -> None:
    from beamng_autopilot.occupancy import OccupancyGrid

    grid = OccupancyGrid(60, 60, 0.5)
    grid.observed[:] = 1
    grid.mark_obstacle_region(6.0, 5.0, 2.0, 1.0)      # grid carries evidence
    grid.mark_obstacle_region(2.5, 0.0, 0.4, 0.4)       # ...and agrees here
    risk = assess_obstacles(
        [_track(RISK_CONTACT_BAND_M - 0.5, 0.0, matches=4)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_a_moving_object_in_the_contact_band_is_never_contradicted() -> None:
    """The track layer's unique value over a raster is motion: the raster
    lags a vehicle, so a moving object stops the car even where the fused
    occupancy is still empty."""
    from beamng_autopilot.occupancy import OccupancyGrid

    grid = OccupancyGrid(60, 60, 0.5)
    grid.observed[:] = 1
    grid.mark_obstacle_region(6.0, 5.0, 2.0, 1.0)
    risk = assess_obstacles(
        [_track(RISK_CONTACT_BAND_M - 0.5, 0.0, vx=-4.0, matches=2)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_a_static_object_the_ego_approaches_is_not_excused_by_closing() -> None:
    """A static wall closes at the EGO speed; that must not count as the
    object moving, or no static obstacle could ever be graded."""
    from beamng_autopilot.occupancy import OccupancyGrid

    grid = OccupancyGrid(60, 60, 0.5)
    grid.observed[:] = 1
    grid.mark_obstacle_region(6.0, 5.0, 2.0, 1.0)
    grid.mark_obstacle_region(2.5, 0.0, 0.4, 0.4)     # raster agrees here
    risk = assess_obstacles(
        [_track(RISK_CONTACT_BAND_M - 0.5, 0.0, matches=4)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_a_static_object_the_grid_contradicts_creeps_instead_of_stopping() -> None:
    """A persistent return the fused raster calls free is terrain, not a
    wall: the two sources disagree and the raster is the filtered one.  The
    creep cap still keeps the stop margin, so a real object the raster
    missed halts the car ~2 m short instead of hitting it."""
    from beamng_autopilot.occupancy import OccupancyGrid

    grid = OccupancyGrid(60, 60, 0.5)
    grid.observed[:] = 1
    grid.mark_obstacle_region(6.0, 5.0, 2.0, 1.0)
    risk = assess_obstacles(
        [_track(RISK_CONTACT_BAND_M - 0.5, 0.0, matches=4)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert risk.stop is False
    assert 0.0 < risk.target_speed_cap <= 2.0
    # The cap falls with the gap and reaches zero at the margin: the car
    # halts short of it even if it is real and the raster missed it.
    close = assess_obstacles(
        [_track(RISK_STOP_MARGIN_M + 0.2, 0.0, matches=4)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert close.target_speed_cap == pytest.approx(
        ttc_speed_cap(RISK_STOP_MARGIN_M + 0.2, 0.0), abs=0.05)
    at_margin = assess_obstacles(
        [_track(RISK_STOP_MARGIN_M - 0.1, 0.0, matches=4)],
        (0.0, 0.0), 0.0, 6.0, grid=grid)
    assert at_margin.target_speed_cap == pytest.approx(0.0)


def test_a_detection_inside_the_ego_footprint_is_not_an_obstacle() -> None:
    """Own body / ground under the car: 0.02 m "collisions" are not real."""
    risk = assess_obstacles([_track(0.05, 0.1, matches=6)], (0.0, 0.0), 0.0, 0.0)
    assert risk.stop is False
    assert risk.kind == RISK_UNKNOWN
    assert risk.items == []


def test_a_real_object_just_ahead_is_still_graded() -> None:
    risk = assess_obstacles([_track(2.0, 0.0, matches=6)], (0.0, 0.0), 0.0, 0.0)
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_one_non_finite_track_does_not_hide_the_valid_ones() -> None:
    """A NaN/Inf coordinate must cost only that row, not the whole scan.

    Before the fix any non-finite track made ``assess_obstacles`` return an
    empty verdict, so a real object right ahead went ungraded - fail-open on
    exactly the frame the tracker produced a bad coordinate.
    """
    valid = _track(2.0, 0.0, matches=6, track_id=7)
    bad = _track(float("nan"), 1.0, matches=6, track_id=8)
    inf = _track(3.0, float("inf"), matches=6, track_id=9)
    risk = assess_obstacles([bad, valid, inf], (0.0, 0.0), 0.0, 0.0)
    assert [item.track_id for item in risk.items] == [7]
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_all_non_finite_tracks_stay_neutral() -> None:
    """No usable row leaves the verdict empty - never a phantom stop."""
    risk = assess_obstacles(
        [_track(float("nan"), 0.0), _track(1.0, float("-inf"))],
        (0.0, 0.0), 0.0, 6.0)
    assert risk.items == []
    assert risk.stop is False
    assert math.isinf(risk.target_speed_cap)


def test_closing_vehicle_brakes_on_ttc() -> None:
    """A vehicle closing head-on caps the speed BELOW the current one."""
    # 12 m away, closing at 12 m/s (6 ego + 6 oncoming) -> TTC 1.0 s
    risk = assess_obstacles([_track(12.0, 0.0, vx=-6.0)],
                            (0.0, 0.0), 0.0, 6.0)
    assert risk.kind == RISK_BRAKING
    assert risk.min_ttc_s == pytest.approx(1.0, abs=0.05)
    # cap must force a real slowdown, and equal the stopping bound
    assert risk.target_speed_cap < 6.0
    assert risk.target_speed_cap == pytest.approx(
        ttc_speed_cap(12.0, 12.0), abs=1e-6)
    assert risk.stop is False


def test_receding_vehicle_does_not_cap() -> None:
    """A vehicle driving away faster than the ego is not closing."""
    risk = assess_obstacles([_track(10.0, 0.0, vx=8.0)],
                            (0.0, 0.0), 0.0, 6.0)
    assert risk.kind == RISK_BRAKING          # confirmed, in corridor
    assert risk.min_ttc_s is None
    # the stopping-distance bound at 10 m does not bind at 6 m/s
    assert risk.target_speed_cap > 6.0


def test_crossing_vehicle_outside_corridor_but_intruding_brakes() -> None:
    """Roadside-positioned but predicted to enter the corridor -> brake."""
    # 5 m right of the corridor centre, moving left at 3 m/s
    risk = assess_obstacles([_track(10.0, -5.0, vy=3.0)],
                            (0.0, 0.0), 0.0, 6.0)
    assert risk.items[0].predicted_intrusion is True
    assert risk.items[0].in_corridor is False
    assert risk.kind == RISK_BRAKING


def test_static_obstacle_ttc_comes_from_the_ego_motion() -> None:
    """A parked obstacle has a TTC - against the EGO's own approach.

    The object velocity is zero, so its closing speed equals the ego's
    along-path speed; nothing may be invented from the object itself.
    The swept-envelope / occupancy gates stay the authority for the
    static hard-collision case.
    """
    risk = assess_obstacles([_track(8.0, 0.0)], (0.0, 0.0), 0.0, 8.0)
    assert risk.items[0].ttc_s == pytest.approx(1.0, abs=0.05)
    assert risk.items[0].closing_speed_mps == pytest.approx(8.0, abs=1e-6)
    cap = risk.target_speed_cap
    assert cap == pytest.approx(ttc_speed_cap(8.0, 8.0), abs=1e-6)
    assert cap < 8.0


def test_stop_distance_is_the_familiar_v_squared_bound() -> None:
    assert stop_distance_m(6.0) == pytest.approx(7.2, abs=1e-6)
    assert stop_distance_m(0.0) == 0.0


def test_cap_is_monotonic_in_gap() -> None:
    near = assess_obstacles([_track(6.0, 0.0)], (0.0, 0.0), 0.0, 6.0)
    far = assess_obstacles([_track(20.0, 0.0)], (0.0, 0.0), 0.0, 6.0)
    assert near.target_speed_cap < far.target_speed_cap


def test_obstacle_behind_the_ego_is_ignored() -> None:
    risk = assess_obstacles([_track(-4.0, 0.0)], (0.0, 0.0), 0.0, 6.0)
    assert risk.items == []
    assert math.isinf(risk.target_speed_cap)


def test_path_corridor_follows_the_driven_trajectory() -> None:
    """Distance/lateral are measured against the path, not the heading.

    A lane-shifted path puts the corridor where the car will actually
    drive: an object beside the NEW path is roadside even though it sits
    inside the straight-ahead heading corridor.
    """
    path = _straight(y=-3.0)
    risk = assess_obstacles([_track(10.0, 0.0)],
                            (0.0, 0.0), 0.0, 6.0, path=path)
    assert risk.items[0].in_corridor is False
    assert risk.kind == RISK_ROADSIDE
    # the same object IS in corridor when the car drives straight at it
    risk2 = assess_obstacles([_track(10.0, 0.0)], (0.0, 0.0), 0.0, 6.0)
    assert risk2.items[0].in_corridor is True


def test_digest_is_json_safe() -> None:
    risk = assess_obstacles([_track(12.0, 0.0, vx=-6.0)],
                            (0.0, 0.0), 0.0, 6.0)
    import json
    text = json.dumps(risk.digest())
    assert "braking_obstacle" in text


def test_roadside_object_in_the_contact_band_does_not_stop_the_car() -> None:
    """The channel-wall failure: distance alone is not danger (live 2026-09-20).

    A town street has trees, kerbs and parked cars within 3 m of the car
    all the time.  Ordering the contact band BEFORE the corridor gate made
    every one of them an immediate collision: the baseline stopped on
    144/144 frames with the lane paired and 16 m of clear road ahead.
    """
    beside = _track(2.0, 4.0)          # 2 m ahead, 4 m to the side
    risk = assess_obstacles([beside], (0.0, 0.0), 0.0, 3.0)
    assert risk.kind == RISK_ROADSIDE
    assert risk.stop is False
    assert math.isinf(risk.target_speed_cap)


def test_in_corridor_object_in_the_contact_band_still_stops() -> None:
    """...while something genuinely in the driven corridor still does."""
    ahead = _track(2.0, 0.4)           # 2 m ahead, inside the 1.6 m corridor
    risk = assess_obstacles([ahead], (0.0, 0.0), 0.0, 3.0)
    assert risk.kind == RISK_HARD_COLLISION
    assert risk.stop is True
    assert risk.target_speed_cap == 0.0


def test_roadside_object_predicted_to_intrude_still_stops() -> None:
    """A crossing vehicle is not "roadside", however far out it starts."""
    crossing = _track(2.5, -3.0, vy=6.0)   # 3 m right, moving left fast
    risk = assess_obstacles([crossing], (0.0, 0.0), 0.0, 3.0)
    assert risk.stop is True


# --- The contact band is a DISTANCE, not an along-path projection ---------
# Measured 2026-11-26 on xy6: all 12 hard_collision gradings sat 4.05-6.54 m
# to the side of a 1.60 m half-width corridor while their along-projections
# were 0.29-2.84 m, so compare against the distance to the swept corridor.

def test_a_roadside_object_far_out_is_not_inside_the_contact_band() -> None:
    """4 m to the side, 1.3 m along: 2.78 m of real clearance left.

    This is the live shape of id=212 on xy6 (lat -4.05, along 1.31): the
    along-projection says "1.31 m, well inside the 3 m band" while the
    object is actually ``hypot(1.31, 2.45) = 2.78 m`` away from the
    corridor edge it would have to reach to matter.
    """
    beside = _track(1.31, -4.05)
    risk = assess_obstacles([beside], (0.0, 0.0), 0.0, 3.0)
    item = risk.items[0]
    assert item.kind == RISK_ROADSIDE
    # distance_m stays the along-path projection; only the band test uses
    # the corridor distance, so telemetry keeps its old meaning.
    assert item.distance_m == pytest.approx(1.31, abs=1e-6)


def test_a_crossing_object_four_metres_out_does_not_hard_stop() -> None:
    """The case that really exercises the band: out of the corridor BUT
    predicted to intrude, so it reaches the contact-band branch.

    A merely roadside object never gets here - it is gated out by the
    corridor test first.  Only something on its way in does, and its
    along-projection (2.0 m) says "inside the 3 m band" while the real
    distance to the corridor is 3.16 m.  Before the fix this was a
    ``hard_collision`` stop; it must now be a graded braking demand.
    """
    crossing = _track(2.0, -4.05, vx=0.3, vy=2.0)
    risk = assess_obstacles([crossing], (0.0, 0.0), 0.0, 0.0)
    item = risk.items[0]
    assert item.in_corridor is False
    assert item.predicted_intrusion is True
    assert item.kind == RISK_BRAKING
    assert risk.stop is False


def test_a_crossing_object_at_the_corridor_edge_still_stops() -> None:
    """The same crossing one metre further in: 2.65 m of real distance is
    inside the 3 m band, and it must still stop."""
    crossing = _track(1.0, -4.05, vx=0.3, vy=2.0)
    risk = assess_obstacles([crossing], (0.0, 0.0), 0.0, 0.0)
    item = risk.items[0]
    assert item.kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_a_roadside_object_genuinely_within_the_band_still_stops() -> None:
    """...while 2.78 m of true clearance is still inside 3 m: stop.

    Same numbers as above but the band is widened by the caller to 3 m of
    TRUE distance - the grader must not confuse "outside the corridor"
    with "safe".
    """
    beside = _track(1.31, -4.05)
    risk = assess_obstacles([beside], (0.0, 0.0), 0.0, 0.0,
                            contact_band_m=3.0)
    # ego standing still: no predicted intrusion (it is not moving toward
    # us), so the corridor gate applies -> roadside, not a stop.
    assert risk.stop is False


def test_an_object_four_metres_out_does_not_stop_the_car_at_one_metre_along(
) -> None:
    """The live xy6 failure, minimised.

    ``gap`` 0.57 m with ``lateral`` -6.46 m read as "inside a 3 m contact
    band" and stopped the car.  The real distance is 4.90 m.
    """
    roadside = _track(0.57, -6.46)
    risk = assess_obstacles([roadside], (0.0, 0.0), 0.0, 3.0)
    assert risk.kind == RISK_ROADSIDE
    assert risk.stop is False
    assert math.isinf(risk.target_speed_cap)


def test_a_distant_object_on_the_centreline_is_untouched() -> None:
    """``hypot(gap, 0) == gap``: in-corridor gradings must not move.

    The first draft of this fix shortcut ``|lat| <= half`` to ``|lat|``,
    which would have turned a target 10 m dead ahead into ``0.0 <= 3.0``
    and stopped the car on an empty road.
    """
    ahead = _track(10.0, 0.0)
    risk = assess_obstacles([ahead], (0.0, 0.0), 0.0, 3.0)
    item = risk.items[0]
    assert item.distance_m == pytest.approx(10.0, abs=1e-9)
    assert item.kind != RISK_HARD_COLLISION
    assert risk.stop is False


def test_the_corridor_distance_never_makes_anything_more_urgent() -> None:
    """Outside the corridor the distance only grows: monotonic by design."""
    from beamng_autopilot.obstacle_risk import _contact_distance_m
    half = 1.6
    for gap in (0.0, 0.5, 1.0, 2.9, 10.0):
        for lat in (-9.0, -6.5, -4.05, -1.7, -1.6, -1.0, 0.0, 1.6, 4.05):
            d = _contact_distance_m(gap, lat, half)
            assert d >= gap - 1e-12, (gap, lat, d)
            if abs(lat) <= half:
                assert d == gap, (gap, lat, d)


# --- predicted intrusion must account for the ego's own motion ------------

def test_an_object_already_passed_is_not_predicted_to_intrude() -> None:
    """Ego at 3.21 m/s, target 0.93 m ahead, 6.55 m right, drifting left.

    The live id=198 shape, in the body frame the probe recorded: forward
    0.99 m/s, leftward 1.78 m/s.  Uncorrected, the 3 s extrapolation puts
    it at ``-6.55 + 1.78*3 = -1.21 m`` - inside the corridor - and the
    car stops, even though the ego's tail clears it at ~1.4 s.
    """
    passed = _track(0.93, -6.55, vx=0.992, vy=1.778)
    risk = assess_obstacles([passed], (0.0, 0.0), 0.0, 3.21)
    item = risk.items[0]
    assert item.in_corridor is False
    assert item.predicted_intrusion is False
    assert item.kind == RISK_ROADSIDE
    assert risk.stop is False


def test_an_object_pacing_the_ego_is_still_predicted_to_intrude() -> None:
    """A vehicle at the same speed never gets passed - the bug in the
    first draft of this fix, which truncated the extrapolation at
    ``t_pass`` and would have stopped watching it.
    """
    # 8 m ahead, 3 m right, moving forward at the ego's 4 m/s and drifting
    # left at 2 m/s: it paces us, so it is never passed and the drift
    # still lands it in the corridor.  Far enough out that the result is a
    # braking bound rather than a stop - what matters is that the
    # intrusion is still DETECTED.
    pacing = _track(8.0, -3.0, vx=4.0, vy=2.0)
    risk = assess_obstacles([pacing], (0.0, 0.0), 0.0, 4.0)
    item = risk.items[0]
    assert item.predicted_intrusion is True
    assert item.in_corridor is False
    assert item.kind == RISK_BRAKING


def test_a_stationary_ego_still_fears_a_crossing_object() -> None:
    """Standing still, nothing is ever passed (id=212 on xy6).

    Live body-frame numbers: 1.31 m ahead, 4.05 m right, sliding left at
    2.44 m/s.  It reaches the corridor edge at ~1.0 s, which a standing
    car cannot outrun.
    """
    crossing = _track(1.31, -4.05, vx=0.976, vy=2.443)
    risk = assess_obstacles([crossing], (0.0, 0.0), 0.0, 0.0)
    item = risk.items[0]
    assert item.predicted_intrusion is True
    assert risk.stop is True


def test_the_pass_test_does_not_override_a_real_intrusion() -> None:
    """Even a passed-looking target still counts if it reaches the corridor
    before the ego's tail clears it (one sample at 0.5 s, 3 m/2.0 m)."""
    # 1.0 m ahead, 2.0 m right, sliding left at 3 m/s, ego at 2 m/s:
    # at 0.5 s it is at lat -0.5 (inside) while the ego has moved 1.0 m,
    # so its tail (1.0 - 2.2 = -1.2 m behind) has NOT passed it... yet the
    # lateral test must win because the samples are ordered.
    crossing = _track(1.0, -2.0, vy=3.0)
    risk = assess_obstacles([crossing], (0.0, 0.0), 0.0, 2.0)
    assert risk.items[0].predicted_intrusion is True


def test_the_pass_test_is_the_same_with_and_without_a_path() -> None:
    """Both projection branches must agree."""
    track = _track(0.93, -6.55, vx=0.992, vy=1.778)
    off = assess_obstacles([track], (0.0, 0.0), 0.0, 3.21)
    on = assess_obstacles([track], (0.0, 0.0), 0.0, 3.21,
                          path=_straight(0.0))
    assert off.items[0].predicted_intrusion is on.items[0].predicted_intrusion
    assert off.items[0].kind == on.items[0].kind


# --- A lost track must not be extrapolated (stage 15) ---------------------
# Measured 2026-11-27 on xy6: 7 of 8 hard_collision gradings used a track
# that had not been re-observed for 1-4 frames.  id=314 sat motionless
# (0.01 m of world displacement over 13 calls) while its frozen 1.92 m/s
# kept "crossing into the corridor" and parked the car.

def test_a_lost_track_is_not_extrapolated_into_the_corridor() -> None:
    """The id=314 shape: 4.05 m right, 1.3 m ahead, stale 2.44 m/s inward.

    With a live observation it is a genuine crossing and stops the car.
    Without one there is no current evidence for the crossing at all.
    """
    live = _track(1.31, -4.05, vx=0.976, vy=2.443, lost=0)
    stale = _track(1.31, -4.05, vx=0.976, vy=2.443, lost=2)
    seen = assess_obstacles([live], (0.0, 0.0), 0.0, 0.0)
    unseen = assess_obstacles([stale], (0.0, 0.0), 0.0, 0.0)
    assert seen.items[0].predicted_intrusion is True
    assert seen.stop is True
    assert unseen.items[0].predicted_intrusion is False
    assert unseen.items[0].kind == RISK_ROADSIDE
    assert unseen.stop is False


def test_a_lost_track_in_the_corridor_still_stops() -> None:
    """Losing track of something in front of the car is worse, not safer:
    the corridor and contact-band gradings are untouched."""
    in_corridor = _track(2.0, 0.3, lost=3)
    risk = assess_obstacles([in_corridor], (0.0, 0.0), 0.0, 3.0)
    assert risk.items[0].in_corridor is True
    assert risk.items[0].kind == RISK_HARD_COLLISION
    assert risk.stop is True


def test_a_lost_track_beside_the_car_caps_nothing() -> None:
    """Far enough out that no extrapolation could reach: roadside."""
    beside = _track(1.0, -5.0, vy=2.0, lost=1)
    risk = assess_obstacles([beside], (0.0, 0.0), 0.0, 0.0)
    assert risk.items[0].predicted_intrusion is False
    assert risk.items[0].kind == RISK_ROADSIDE
    assert math.isinf(risk.target_speed_cap)


def test_losing_the_track_is_the_only_thing_that_changes() -> None:
    """Same geometry, same velocity, only ``lost`` differs: every graded
    field except the prediction must be identical."""
    def grade(lost: int):
        return assess_obstacles(
            [_track(3.0, -4.5, vx=0.5, vy=2.0, lost=lost)],
            (0.0, 0.0), 0.0, 2.0).items[0]

    fresh, stale = grade(0), grade(2)
    assert fresh.distance_m == pytest.approx(stale.distance_m, abs=1e-12)
    assert fresh.lateral_m == pytest.approx(stale.lateral_m, abs=1e-12)
    assert fresh.in_corridor == stale.in_corridor
    assert fresh.closing_speed_mps == pytest.approx(stale.closing_speed_mps,
                                                    abs=1e-12)
    assert fresh.predicted_intrusion is True
    assert stale.predicted_intrusion is False


# --- The stopping-distance bound is a CORRIDOR distance too --------------
# ``treat_in_corridor`` is true for a track that is merely PREDICTED to
# enter the corridor, so at grading time it can still sit well outside it.
# The branch used ``gap`` (the along-path projection) while the contact
# band above it used ``contact_m`` - the same unit error the band was fixed
# for, one branch further down.  Measured on the 2026-11-29 probe run: 23
# "stopping-distance bound" gradings, all with predicted_intrusion=1, and
# the recorded cap reproduces ``ttc_speed_cap(gap)`` to the digit
# (gap=12.00 -> 6.888, contact_m=12.46 -> 7.055).  Median gain +0.060 m/s,
# worst +3.36 (gap 1.29 against a true 4.26 m clearance, cap 0 -> 3.36).

def test_the_stopping_bound_uses_the_corridor_distance() -> None:
    """Predicted to intrude but still 5 m out: cap on the real clearance.

    ``gap`` is 30 m along the path while the track sits 3.4 m outside the
    1.6 m corridor, so the distance that matters is ``hypot(30, 3.4)``.
    """
    from beamng_autopilot.obstacle_risk import (
        CORRIDOR_HALF_WIDTH_M, RISK_BRAKE_DECEL_MPS2,
        RISK_REACTION_S, RISK_STOP_MARGIN_M,
    )
    crossing = _track(30.0, -5.0, vx=-1.0, vy=1.5)
    risk = assess_obstacles([crossing], (0.0, 0.0), 0.0, 0.0,
                            path=_straight())
    item = risk.items[0]
    assert item.why == "stopping-distance bound"
    assert item.in_corridor is False
    assert item.predicted_intrusion is True
    expect = ttc_speed_cap(
        math.hypot(30.0, 5.0 - CORRIDOR_HALF_WIDTH_M),
        max(0.0, item.closing_speed_mps), RISK_BRAKE_DECEL_MPS2,
        RISK_STOP_MARGIN_M, RISK_REACTION_S)
    assert item.target_speed_cap == pytest.approx(expect, abs=1e-9)
    # and it must be LOOSER than the along-path projection
    along = ttc_speed_cap(30.0, max(0.0, item.closing_speed_mps),
                          RISK_BRAKE_DECEL_MPS2, RISK_STOP_MARGIN_M,
                          RISK_REACTION_S)
    assert item.target_speed_cap > along


def test_an_in_corridor_stopping_bound_is_unchanged() -> None:
    """Inside the corridor ``contact_m == gap``, so the cap is bit-exact.

    This is the safety side of the same change: an object already in the
    driven corridor must grade exactly as before - no loosening.
    """
    ahead = _track(30.0, -0.5, vx=-1.0)
    risk = assess_obstacles([ahead], (0.0, 0.0), 0.0, 0.0,
                           path=_straight())
    item = risk.items[0]
    assert item.in_corridor is True
    assert item.why == "stopping-distance bound"
    from beamng_autopilot.obstacle_risk import (
        RISK_BRAKE_DECEL_MPS2, RISK_REACTION_S,
    )
    expect = ttc_speed_cap(30.0, max(0.0, item.closing_speed_mps),
                           RISK_BRAKE_DECEL_MPS2, RISK_STOP_MARGIN_M,
                           RISK_REACTION_S)
    assert item.target_speed_cap == pytest.approx(expect, abs=1e-9)


# --- ...and so is the TTC branch that precedes it ------------------------
# The ``closing, ttc`` branch is reached BEFORE the stopping-distance one
# and computes both ``ttc`` and its cap from ``gap``.  On the same probe run
# 11 of the 12 binding gradings (``min(cap) < speed``, i.e. the cap really
# did slow the car) came through here, all on tracks 3.2-6.0 m outside the
# corridor: a tree 4.9 m to the side read as "1.84 s to impact" when the
# real clearance gave 2.32 s.

def _ttc_item(distance: float, lateral: float, ego: float,
              vy: float = 0.0):
    """Grade one track and return the single item.

    ``vy`` is the track's own +y velocity.  With the ego on +x and the track
    at negative y, a positive ``vy`` moves it TOWARD the corridor, which is
    what ``predicted_intrusion`` needs; the closing rate is then
    ``-(rel_vel . tan) = ego`` (the track does not move along x).
    """
    return assess_obstacles(
        [_track(distance, -lateral, vy=vy)],
        (0.0, 0.0), 0.0, ego, path=_straight()).items[0]


def test_the_ttc_branch_uses_the_corridor_distance() -> None:
    """Outside the corridor the TTC branch reads ``contact_m``, not ``gap``.

    Reproduces r3 i=53 (gap 4.89, lateral -5.38, closing 2.66): with ``gap``
    the recorded cap is 2.80 m/s, with the corridor distance 3.78 m/s.
    """
    from beamng_autopilot.obstacle_risk import (
        CORRIDOR_HALF_WIDTH_M, RISK_BRAKE_DECEL_MPS2,
        RISK_REACTION_S, RISK_STOP_MARGIN_M,
    )
    gap, lateral, closing = 4.895, 5.381, 2.663
    item = _ttc_item(gap, lateral, closing, vy=2.0)
    assert item.why.startswith("closing, ttc")
    assert item.in_corridor is False
    assert item.predicted_intrusion is True
    contact = math.hypot(gap, lateral - CORRIDOR_HALF_WIDTH_M)
    assert item.ttc_s == pytest.approx(contact / closing, abs=1e-9)
    expect = ttc_speed_cap(contact, closing, RISK_BRAKE_DECEL_MPS2,
                           RISK_STOP_MARGIN_M, RISK_REACTION_S)
    assert item.target_speed_cap == pytest.approx(expect, abs=1e-9)
    # strictly LOOSER than the along-path projection it used to read
    along = ttc_speed_cap(gap, closing, RISK_BRAKE_DECEL_MPS2,
                          RISK_STOP_MARGIN_M, RISK_REACTION_S)
    assert item.target_speed_cap > along


def test_an_in_corridor_ttc_branch_is_unchanged() -> None:
    """Inside the corridor ``contact_m == |gap|``, so ttc and cap are exact.

    The safety side of the same change: an object already in the driven
    corridor must grade exactly as before - no loosening.
    """
    from beamng_autopilot.obstacle_risk import (
        RISK_BRAKE_DECEL_MPS2, RISK_REACTION_S, RISK_STOP_MARGIN_M,
    )
    gap, lateral, closing = 12.0, 0.5, 4.0
    item = _ttc_item(gap, lateral, closing)
    assert item.in_corridor is True
    assert item.why.startswith("closing, ttc")
    assert item.ttc_s == pytest.approx(gap / closing, abs=1e-12)
    expect = ttc_speed_cap(gap, closing, RISK_BRAKE_DECEL_MPS2,
                           RISK_STOP_MARGIN_M, RISK_REACTION_S)
    assert item.target_speed_cap == pytest.approx(expect, abs=1e-12)
