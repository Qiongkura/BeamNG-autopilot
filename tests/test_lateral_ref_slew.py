"""Bounded tick-to-tick slew of the accepted own-lane reference."""

from __future__ import annotations

import numpy as np

from beamng_autopilot.planning.lateral_ref import (
    LANE_REF_RELEASE_MAX_M, LANE_REF_SLEW_HOLD_MAX_S, LANE_REF_SLEW_MAX_M,
    _reanchor_at_ego, limit_reference_slew, near_lat,
)

POS = np.array([0.0, 0.0, 0.0])
HEADING = 0.0


def _ref(lat: float, n: int = 4):
    """Straight reference beside the ego at lateral offset ``lat`` (left +)."""
    x = np.linspace(0.0, 12.0, n)
    return np.column_stack([x, np.full(n, lat)])


def test_near_lat_reads_the_side_correctly():
    assert near_lat(_ref(1.0), POS, HEADING) > 0.9
    assert near_lat(_ref(-1.0), POS, HEADING) < -0.9
    assert near_lat(None, POS, HEADING) is None


def test_first_tick_accepts_the_reference():
    ref, hold = limit_reference_slew(None, 0.0, _ref(1.0), 0.0, POS, HEADING)
    assert ref is not None and hold == 0.0


def test_small_move_is_accepted():
    prev = _ref(1.0)
    new = _ref(1.4)                      # 0.4 m step, under the 0.8 bound
    ref, hold = limit_reference_slew(prev, 0.0, new, 10.0, POS, HEADING)
    assert np.allclose(ref, new)
    assert hold == 0.0


def test_sideways_teleport_is_rejected_and_starts_a_hold():
    prev, new = _ref(1.0), _ref(-1.2)    # 2.2 m step, the measured worst case
    ref, hold = limit_reference_slew(prev, 0.0, new, 10.0, POS, HEADING)
    assert np.allclose(ref, prev)
    assert hold == 10.0


def test_hold_expires_so_a_real_change_is_not_blocked():
    prev, new = _ref(1.0), _ref(-1.2)
    held_start = 10.0
    # still inside the window -> keep holding
    ref, hold = limit_reference_slew(
        prev, held_start, new, held_start + 0.5, POS, HEADING)
    assert np.allclose(ref, prev) and hold == held_start
    # past the window -> the new reference IS accepted, but one frame must
    # not publish the whole 2.2 m step: it walks toward it a bounded step
    # at a time (a 1.9 m single-frame jump measured on s36_live_r1 i=45).
    ref, hold = limit_reference_slew(
        prev, held_start, new,
        held_start + LANE_REF_SLEW_HOLD_MAX_S + 0.1, POS, HEADING)
    assert hold == held_start                     # still ramping
    moved = near_lat(prev, POS, HEADING) - near_lat(ref, POS, HEADING)
    assert abs(moved - LANE_REF_RELEASE_MAX_M) < 1e-9    # exactly one step
    assert moved > 0.0                            # toward -1.2, not away
    # repeated ticks keep converging, one bound per tick, until the residual
    # gap falls under the normal acceptance and is published whole
    for _ in range(40):
        if hold == 0.0:
            break
        nxt, hold = limit_reference_slew(ref, hold, new, 20.0, POS, HEADING)
        step = abs(near_lat(nxt, POS, HEADING)
                   - near_lat(ref, POS, HEADING))
        if hold != 0.0:
            # still ramping -> exactly one bounded release step
            assert abs(step - LANE_REF_RELEASE_MAX_M) < 1e-9
        else:
            # residual handed to the ordinary <= LANE_REF_SLEW_MAX_M path
            assert step <= LANE_REF_SLEW_MAX_M + 1e-9
        ref = nxt
    # ...and the real change is eventually published in full
    assert np.allclose(ref, new) and hold == 0.0


def test_absent_reference_publishes_none():
    ref, hold = limit_reference_slew(_ref(1.0), 5.0, None, 6.0, POS,
                                    HEADING)
    assert ref is None and hold == 0.0


def test_bound_is_the_documented_measured_scale():
    """The bound must sit above the stable reference and below the jumps."""
    from beamng_autopilot.planning.lateral_ref import LANE_REF_SLEW_MAX_M
    assert 0.41 <= LANE_REF_SLEW_MAX_M < 2.20


# --- stage 30: a hold that makes the reference WORSE must be released ------
#
# Recorded case (s28 r3 i=5, 2026-11-30).  Between two ticks the ego moved
# 2.847 m and yawed 8.743 deg.  The previous tick's published reference was
# a right-side mirror read (`two_sided=0`, `inferred=1`); the new tick's
# paired read (`two_sided=1`) runs 1.262 m right at 20 m.  At the new pose
# the OLD polyline reads 2.062 m right, so the disagreement is 0.8004 m -
# barely over the 0.8 m bound.  Re-anchoring that old polyline (its first
# vertex has fallen behind, so it is trimmed) leaves a first vertex 1.893 m
# right and 2.656 m ahead: the published reference then disagrees with the
# live read by 0.9605 m, i.e. 0.16 m WORSE than the jump it suppresses.
# The controller chased it with +0.307 (right) steer and left the pavement.
#
# Both arrays are the RECORDED world-frame vertices from the run - do not
# regenerate them from ego-frame offsets, they will not reproduce.

R3_POS = np.array([-170.825, 922.337])
R3_HEADING = 3.1073  # 178.035 deg

#: the reference published on the PREVIOUS tick (r3 i=4), 14 vertices
R3_PREV = np.array([
    [-167.97972059994936, 922.2194373877719],
    [-172.62187868717763, 924.2931155345622],
    [-174.0729258788211, 924.4674516127338],
    [-175.5239730704646, 924.6417876909056],
    [-176.9835232624036, 924.771151453132],
    [-178.4553630910892, 924.835515402655],
    [-179.9272029197748, 924.8998793521781],
    [-181.39904274846043, 924.964243301701],
    [-182.87088257714603, 925.0286072512241],
    [-184.3427224058317, 925.0929712007472],
    [-185.8145622345173, 925.1573351502702],
    [-187.2864020632029, 925.2216990997932],
    [-188.7582418918885, 925.2860630493163],
    [-190.23008172057413, 925.3504269988393],
])

#: the fresh paired read OF THIS TICK (r3 i=5), ego-prepended, 15 vertices
R3_NEW = np.array([
    [-170.825, 922.337],
    [-177.44215569627735, 924.1529974927869],
    [-177.47348240855047, 924.1206149313628],
    [-177.89654141081948, 924.057829725609],
    [-180.32016150576015, 924.1380399092292],
    [-182.75844920350642, 924.1625784352024],
    [-185.19673690125308, 924.1871169611757],
    [-187.63502459899968, 924.2116554871488],
    [-190.06843287740247, 924.1926442400488],
    [-192.50125432124364, 924.1683953795764],
    [-194.9340757650844, 924.1441465191041],
    [-197.36689720892542, 924.1198976586318],
    [-199.7997186527663, 924.0956487981593],
    [-202.23254009660718, 924.0713999376871],
    [-204.66536154044803, 924.0471510772147],
])


def test_recorded_r3_hold_is_released_because_it_amplifies_the_jump():
    """V-30-1 on the recorded geometry: the hold must be released."""
    # preconditions that make this the recorded failure, not a lookalike
    prev_lat = near_lat(R3_PREV, R3_POS, R3_HEADING)
    new_lat = near_lat(R3_NEW, R3_POS, R3_HEADING)
    assert abs(abs(new_lat - prev_lat) - 0.8004) < 1e-3   # just over 0.8
    held = _reanchor_at_ego(R3_PREV, R3_POS, R3_HEADING)
    assert held is not None
    assert abs(np.linalg.norm(held[0] - R3_POS) - 2.656) < 1e-3
    assert abs(near_lat(held, R3_POS, R3_HEADING) - new_lat) > abs(new_lat -
                                                                 prev_lat)

    ref, hold = limit_reference_slew(
        R3_PREV, 0.0, R3_NEW, 10.0, R3_POS, R3_HEADING)
    assert hold == 0.0                       # released
    assert np.allclose(ref, R3_NEW)          # the fresh observation wins
    # V-30-1 (after errata E-30-1): 3 m near field passes through the car
    # and the first vertex sits under it.  The 20 m window is NOT the
    # criterion - it reads -1.06 / -1.45 on HEALTHY r1 frames.
    near3 = near_lat(ref, R3_POS, R3_HEADING, within_m=3.0)
    assert near3 is not None and abs(near3) < 0.05
    assert np.linalg.norm(ref[0] - R3_POS) < 0.01


def test_hold_is_the_invariant_never_worse_than_the_jump():
    """V-30-3: whatever the branch returns, its lateral disagreement with
    the new observation must not exceed the disagreement that triggered
    the hold."""
    new_lat = near_lat(R3_NEW, R3_POS, R3_HEADING)
    prev_lat = near_lat(R3_PREV, R3_POS, R3_HEADING)
    jump = abs(new_lat - prev_lat)
    ref, _hold = limit_reference_slew(
        R3_PREV, 0.0, R3_NEW, 10.0, R3_POS, R3_HEADING)
    out_lat = near_lat(ref, R3_POS, R3_HEADING)
    assert abs(out_lat - new_lat) <= jump + 1e-9


def test_hold_that_still_helps_is_kept():
    """V-30-2 / V-30-5: a real reference flip must still be held.

    Recorded s28 r1 i=40: the previous reference read 0.398 m left, the
    fresh paired read 1.458 m right, 1.0601 m apart.  Re-anchoring the
    hold brings it to ~0.50 m left, i.e. 0.96 m from the new read - it
    IMPROVES on the 1.06 m jump, so the hold must survive."""
    prev = np.array([
        [0.0, 0.0], [8.0, 0.40], [16.0, 0.80], [24.0, 1.20],
    ])
    new = np.array([
        [0.0, -1.46], [8.0, -1.60], [16.0, -1.74], [24.0, -1.88],
    ])
    ref, hold = limit_reference_slew(prev, 0.0, new, 10.0, POS, HEADING)
    assert hold == 10.0                      # still held
    assert np.allclose(ref, prev)


def test_healthy_reference_is_not_treated_as_a_jump():
    """The r1 shape: the 20 m window reads -1.06 because the reference
    bends, but its FIRST vertex sits under the car, so the 3 m near field
    is ~0.  ``_ref()`` cannot express that (it is a constant-offset
    straight line), so build the bending shape explicitly."""
    along = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
    lat = np.array([0.0, -0.55, -1.06, -1.35, -1.50])
    healthy = np.column_stack([along, lat])
    base, hold = limit_reference_slew(None, 0.0, healthy, 10.0, POS, HEADING)
    assert hold == 0.0
    assert abs(near_lat(base, POS, HEADING, within_m=3.0)) < 1e-6
    # ...while the wider window sees the bend, which is why it is not the
    # anchoring criterion
    assert near_lat(base, POS, HEADING) < -0.5


def test_hold_is_the_invariant_never_worse_than_the_jump():
    """V-30-3: whatever the branch returns, its lateral disagreement with
    the new observation must not exceed the disagreement that triggered
    the hold."""
    prev_lat = near_lat(R3_PREV, R3_POS, R3_HEADING)
    new_lat = near_lat(R3_NEW, R3_POS, R3_HEADING)
    jump = abs(new_lat - prev_lat)
    ref, _hold = limit_reference_slew(
        R3_PREV, 0.0, R3_NEW, 10.0, R3_POS, R3_HEADING)
    out_lat = near_lat(ref, R3_POS, R3_HEADING)
    assert abs(out_lat - new_lat) <= jump + 1e-9


def test_hold_that_still_helps_is_kept():
    """A real reference flip must still be held (protection not weakened).

    Recorded s28 r1 i=40: the previous reference read 0.398 m left, the
    fresh paired read 1.458 m right, 1.0601 m apart.  Re-anchoring the
    hold brings it to 0.498 m left - 0.96 m from the new read, i.e. it
    IMPROVES on the 1.06 m jump, so the hold must survive."""
    prev = np.array([
        [0.0, 0.0], [8.0, 0.30], [16.0, 0.60], [24.0, 0.90],
    ])
    new = np.array([
        [0.0, 1.46], [8.0, 1.60], [16.0, 1.74], [24.0, 1.88],
    ])
    ref, hold = limit_reference_slew(prev, 0.0, new, 10.0, POS, HEADING)
    assert hold == 10.0                     # held
    assert np.allclose(ref, prev)           # (already ahead of the ego)


def test_release_criterion_does_not_fire_without_amplification():
    """Guards the change itself: when the hold genuinely damps a jump it
    must survive, so the release condition cannot be a constant False."""
    prev = _ref(0.0)
    new = _ref(-1.2)
    ref, hold = limit_reference_slew(prev, 0.0, new, 10.0, POS, HEADING)
    assert hold == 10.0 and np.allclose(ref, prev)


def test_a_reanchor_that_lands_on_the_observation_publishes_the_fresh_geometry():
    """The expiry branch must hand over the NEW polyline once the gap is
    inside one step - not shift the stale one onto it forever.

    The trigger is measured on the whole published line, so an old read
    that bends behind the car can disagree by >0.8 m while the part of it
    ahead of the ego already sits on the new lane.  Re-anchoring drops the
    behind-the-car tail, the disagreement collapses to ~0, and the correct
    release is ``new_ref``: its shape is this tick's perception (it starts
    at the ego), whereas the held line is last tick's geometry translated.
    Without the ``step >= gap`` guard the stale shape is retransmitted on
    every tick and the hold never ends.
    """
    prev = np.array([
        [-14.0, 2.5], [-6.0, 2.0], [2.0, 0.0], [10.0, 0.0], [18.0, 0.0],
    ])
    new = np.column_stack([np.linspace(0.0, 15.0, 5), np.zeros(5)])
    # preconditions: the raw read disagrees over the bound, the re-anchored
    # one agrees to within a release step (so the guard is the branch taken)
    assert abs(near_lat(new, POS, HEADING)
               - near_lat(prev, POS, HEADING)) > LANE_REF_SLEW_MAX_M
    held = _reanchor_at_ego(prev, POS, HEADING)
    assert abs(near_lat(new, POS, HEADING)
               - near_lat(held, POS, HEADING)) < LANE_REF_RELEASE_MAX_M
    ref, hold = limit_reference_slew(
        prev, 10.0, new, 10.0 + LANE_REF_SLEW_HOLD_MAX_S + 0.1,
        POS, HEADING)
    assert hold == 0.0
    assert np.allclose(ref, new)             # fresh geometry, not a shift



# --- stage 37: a re-anchor artefact must not escalate into a teleport ------
# Recorded s37_live_r1 i=41 -> i=42 geometry (verbatim from the run's own
# geometry_probe).  The published reference at i=41 disagreed with the i=42
# observation by 2.5542 m; re-anchoring that held polyline at the i=42 pose
# drifted it 5 mm FURTHER (2.5593 m), and the old zero-tolerance release
# published the whole 2.554 m step in ONE frame - the teleport the limiter
# exists to prevent.
S37_PREV = np.array([
    [-183.892471, 925.960865], [-189.273635, 928.250584],
    [-190.908902, 928.582782], [-192.269651, 930.019573],
    [-193.708793, 931.140926],
])
S37_NEW = np.array([
    [-184.782013, 926.229567], [-193.412390, 927.442164],
    [-195.332574, 927.025616], [-197.207431, 926.788907],
])
S37_POS = np.array([-184.782013297081, 926.2295673014596, 23.37604571657721])
S37_HEADING = 2.875741577556833


def test_a_whole_lane_flip_is_never_released_in_one_frame():
    """V-37-1: a lane-width flip climbs at the bounded step, not at once."""
    prev_lat = near_lat(S37_PREV, S37_POS, S37_HEADING)
    new_lat = near_lat(S37_NEW, S37_POS, S37_HEADING)
    jump = abs(new_lat - prev_lat)
    assert 2.5 < jump < 2.6, f"recorded geometry drifted: jump={jump}"
    # inside the hold window the geometry must not move at all
    ref, hold = limit_reference_slew(
        S37_PREV, 1.0, S37_NEW, 1.5, S37_POS, S37_HEADING)
    assert hold == 1.0
    assert abs(near_lat(ref, S37_POS, S37_HEADING) - prev_lat) < 0.05
    # past the window it may move, but never more than one bounded step
    ref, hold = limit_reference_slew(
        S37_PREV, 1.0, S37_NEW, 1.0 + LANE_REF_SLEW_HOLD_MAX_S + 0.1,
        S37_POS, S37_HEADING)
    step = abs(near_lat(ref, S37_POS, S37_HEADING) - prev_lat)
    assert step <= LANE_REF_RELEASE_MAX_M + 1e-6, f"published {step} m"


def test_a_whole_lane_flip_keeps_the_hold_alive():
    """The flip is not resolved in one tick, so the hold must continue."""
    _, hold = limit_reference_slew(
        S37_PREV, 1.0, S37_NEW, 1.0 + LANE_REF_SLEW_HOLD_MAX_S + 0.1,
        S37_POS, S37_HEADING)
    assert hold == 1.0, "the bounded climb must not clear the hold"


def test_a_widened_slew_limit_stops_classifying_the_jump_as_a_flip():
    """``max_jump_m`` is part of the flip decision, not a global constant.

    ``_whole_lane_flip`` used to add the module default
    ``LANE_REF_SLEW_MAX_M`` to ``LANE_REF_RELEASE_MAX_M`` regardless of
    the ``max_jump_m`` the caller passed, so a caller that widened the
    hold threshold still classified the jump against 1.2 m.

    ``max_jump_m`` only takes effect when ``jump > max_jump_m`` (otherwise
    the limiter returns the observation immediately), so the reachable
    case is 2.4 < jump < max_jump_m + 0.4.  The recorded 2.5542 m s37 flip
    sits exactly there: at the default it is a whole-lane flip (hold kept,
    bounded climb), at ``max_jump_m=2.4`` it is an ordinary expiry and
    must be released outright with the hold cleared.
    """
    prev_lat = near_lat(S37_PREV, S37_POS, S37_HEADING)
    new_lat = near_lat(S37_NEW, S37_POS, S37_HEADING)
    jump = abs(new_lat - prev_lat)
    assert 2.4 < jump < 2.8, f"recorded geometry drifted: jump={jump}"
    expire = 1.0 + LANE_REF_SLEW_HOLD_MAX_S + 0.1
    # Default threshold: bounded climb, hold survives.
    _, hold = limit_reference_slew(
        S37_PREV, 1.0, S37_NEW, expire, S37_POS, S37_HEADING)
    assert hold == 1.0
    # Widened to 2.4 m: 2.5542 still exceeds it (so the hold branch is
    # entered) but no longer exceeds 2.4 + 0.4, i.e. not a flip.
    ref, hold = limit_reference_slew(
        S37_PREV, 1.0, S37_NEW, expire, S37_POS, S37_HEADING,
        max_jump_m=2.4)
    assert hold == 0.0, "a non-flip release must clear the hold"
    assert abs(near_lat(ref, S37_POS, S37_HEADING) - new_lat) < 1e-6


def test_the_hold_window_uses_the_same_flip_threshold_as_the_release():
    """``_held_geometry`` must see the caller's ``max_jump_m`` too.

    Both the in-window branch and the expiry branch classify the jump
    with ``_whole_lane_flip``; if only one of them receives the override,
    the same jump is a flip in one branch and an ordinary change in the
    other.
    """
    prev_lat = near_lat(S37_PREV, S37_POS, S37_HEADING)
    # Default: inside the window a 2.5542 m flip keeps the held geometry
    # exactly where it was.
    ref, hold = limit_reference_slew(
        S37_PREV, 1.0, S37_NEW, 1.5, S37_POS, S37_HEADING)
    assert hold == 1.0
    assert abs(near_lat(ref, S37_POS, S37_HEADING) - prev_lat) < 1e-6
    # max_jump_m=2.4: the same jump is no longer a flip, so the
    # observation is accepted and the hold cleared - even mid-window.
    ref, hold = limit_reference_slew(
        S37_PREV, 1.0, S37_NEW, 1.5, S37_POS, S37_HEADING,
        max_jump_m=2.4)
    assert hold == 0.0
    assert abs(near_lat(ref, S37_POS, S37_HEADING)
               - near_lat(S37_NEW, S37_POS, S37_HEADING)) < 1e-6
