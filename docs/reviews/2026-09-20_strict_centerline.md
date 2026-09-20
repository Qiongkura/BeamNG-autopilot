# 2026-09-20 strict mode rides the road centre line

## Symptom

`scripts/m5_fsd_benchmark.py --attach --runtime tech --scenarios town
--strict --goal 868.3 744.9` drove the car onto the road centre line
(the divider between the two directions of travel) and stalled there.

`logs/fsd_benchmark/gate_on_3.log` (same session, prior arm):

* `painted-line lateral: mean=+1.18 m, p50=+1.04 m, min=-1.71, max=+5.03`
  - the car sat ~1 m to the RIGHT of the painted centre line for most
  of the run.  ``min=-1.71`` means it briefly slipped onto the
  *oncoming* side of the divider.
* `done: 166 frames, 75 stops` (45 % of frames the car was stationary)
* `town FAIL frames=166 lane=93% rev=0 crossC=0 crossR=0 off=0
  stall=127 dist=42.7m goal=48.54m FAILED: no_centre_crossing,no_edge_
  crossing,no_stall,reached_goal`

The user-visible frame is the screenshot pasted in chat at 21:16
(``clipboard-2026-09-20T13-16-08-265Z-187a7949.jpg``): the red hatchback
straddles the white divider at 0 mph.

## Root cause

`select_lane_reference` (``beamng_autopilot/lane/reference.py``) has
three sources in priority order:

1. **Sensor lane** - a paired perception read of the ego lane.
2. **Map-prior own lane** - a synthetic centre half a lane width
   RIGHT of the road centreline (right-hand traffic).
3. **BEV corridor fallback** - the whole-road free-space centre.

Two gates guard the sensor source: ``heading`` (the lane must HEAD the
same way as the route, rejecting junction-pair mislocks) and ``side``
(the lane centre must sit RIGHT of the route, rejecting oncoming
corridor reads).

The town scenario runs ``lane_mode="sensor" + strict=True``, which
sets ``strict_lane = True`` and triggers two
"permission" suppressions:

```python
# line 343-344 (pre-fix)
strict_lane = bool(lane_mode == "sensor" and strict_sensor)
map_lane = None if strict_lane else map_lane_override
```

```python
# line 453 (pre-fix)
elif not strict_lane and not lane_side_ok(
        lane_ref, route_ref, pos,
        left_max_m=(-0.4 if lane_mode == "map" else 0.5)):
    lane_rejected = True
```

The intent of ``strict_lane`` was to say "the perception lane leads,
the map lane may never become the navigator's reference".  The
implementation conflated that with "the SIDE gate may be bypassed".
Both suppressions switched on at the same flag, so in
``strict+sensor`` mode the SIDE gate was bypassed and an unpaired
sensor centre (typically the BEV whole-road corridor centre, which on
a two-way road IS the road centreline) flowed straight into the
planner as ``lane_ref``.

The existing comments in the file already documented the failure mode
from earlier runs:

> town runs 2026-08-22: the car rode the centre/oncoming lane end to
> end with lane_src=sensor

but the guard that should have stopped it was the very one being
bypassed.

A second path also rides the centre line when the perception fails
completely: ``arbiter.py:386`` falls back to ``route`` when
``lane_ref`` is None and ``strict_perception`` is False.  But in strict
mode ``choose_plan_route`` returns None (line 387) and
``constraints.py:175`` returns a 1e9 penalty (fail-closed).  The
"perception gone -> stop" branch was already wired correctly; only the
"perception gives a bad centre" branch was broken.

## Fix

`beamng_autopilot/lane/reference.py`:

```python
# SIDE gate now ALWAYS on - the last wall between an unpaired sensor
# centre and the planner.  Strict perception tightens the threshold
# to -0.2 m so off=0 (lane sitting on the road centre line) is
# rejected, not just off>0 (oncoming side).
elif not lane_side_ok(
        lane_ref, route_ref, pos,
        left_max_m=(-0.2 if strict_lane
                    else (-0.4 if lane_mode == "map" else 0.5))):
    lane_rejected = True
    side_bad = True
```

Why -0.2 and not 0.0: ``lane_side_ok`` returns ``off <= left_max_m``
and ``off`` is signed (negative = right/own side, positive =
left/oncoming side).  ``left_max_m=0.0`` still lets ``off=0`` through,
which is exactly the centreline case.  -0.2 forces the lane to sit at
least 0.2 m on the own side of the route.

Other modes keep their legacy tolerance:

* ``map`` : -0.4 (allow up to 0.4 m oncoming, corner apex)
* ``auto``/``sensor`` non-strict : 0.5 (loose perception-led)

## Tests

`tests/test_lane_reference.py` gains four regression tests:

* `test_strict_rejects_lane_sitting_on_the_route_centerline` -
  strict + centre at y=0 -> SRC_UNAVAILABLE, reason="side"
* `test_strict_rejects_lane_inside_the_centreline_band` -
  strict + centre at y=-0.1 -> rejected
* `test_non_strict_sensor_lane_on_centreline_is_still_published` -
  the relaxed tolerance for perception-led modes is preserved
* `test_map_mode_keeps_its_legacy_minus_0p4_tolerance` -
  the legacy map-mode band is unchanged

59 tests pass in ``test_lane_reference.py`` + ``test_run_manifest.py``
combined.

One unrelated pre-existing failure remains:
``test_fsd_closed_loop_recovers_from_a_body_crossing`` - the safety
monitor's body-crossing recovery test has been asserting on a single
apostrophe/character equivalence for a while; it does not touch
``lane/reference.py``.

## Re-run expectations

After the fix the town run should:

* drop painted-line lateral mean toward -1.8 m (own lane centre) from
  the buggy +1.18 m (right of divider)
* drop ``stall`` count dramatically (no more "stop because lane_ref
  dev=0" frames)
* either reach the goal (best case) or fail with a different mode
  (e.g. perception-not-paired -> SRC_UNAVAILABLE -> minimal-risk
  stop) that does NOT involve straddling the divider

If the post-fix run still stalls at the centreline, the next
investigation is which specific sensor read keeps producing
``off in [0, 0.2]`` and whether the SIDE gate threshold should move
further right (e.g. -0.5 to match the lane-width contract) - that is
a separate design discussion, not part of this fix.