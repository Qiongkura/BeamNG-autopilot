"""FSD-style safety monitor: shadow health + minimal-risk fallback.

Tesla FSD runs a *safety monitor* alongside the planner: it watches the
planned trajectory against the fused occupancy, checks sensor freshness
and planning health, and when something is wrong it degrades - to a
more conservative speed, then to a minimal-risk stop.  This module gives
the project that layer as pure, game-free logic:

* ``SafetyVerdict``: Safe / Degraded(reason) / MinimalRisk(reason).
* ``SafetyMonitor``: evaluates one planning tick - the chosen path vs
  the occupancy grid, the path staying inside the lane budget, the
  sensor / planner freshness, and a maximum speed given the closest
  obstacle.  Output is the verdict plus a target speed to run at.

The existing rule planner stays the execution layer; this monitor is the
FSD-style double-check that sits on top of *any* planner output
(FSDStack's best path or the legacy route) and arbitrates the final
speed/steer.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from beamng_autopilot import config
from beamng_autopilot.planning.geometry import polyline_point_distances
# Imported from the MODULE, not the package: ``lane/__init__`` pulls in the
# whole perception stack, while ``perception_guard`` needs only numpy and
# the occupancy grid - and the monitor is deliberately kept free of any
# map/road-graph dependency (``fsd_realism.NO_MAP_GUARDED_FILES``).
from beamng_autopilot.lane.perception_guard import (
    ROAD_SURFACE_OFF,
    ROAD_SURFACE_ON,
    ROAD_SURFACE_UNKNOWN,
    perceived_road_state,
)
from beamng_autopilot.planning.constraints import (
    body_lane_cross_dist_m, body_lane_cross_detail_m,
    body_lane_cross_recovery, body_pose_crosses_lane, path_surface_evidence,
    near_path_obstructed,
)
from beamng_autopilot.planning.lateral_ref import (
    REF_NONE, REF_SENSOR, lateral_reference,
)
from beamng_autopilot.obstacle_risk import (
    assess_obstacles,
    risk_debug_rows,
    threat_closest_m,
)
from beamng_autopilot.vehicle_body import (
    CORRIDOR_HALF_WIDTH_M,
    HALF_LENGTH_M,
    HALF_WIDTH_M,
)

# Hard body-boundary margin.  The old gate stopped only when the swept
# rectangle had already touched/crossed the detected line; at 3-4 m/s the
# next control burst then carried the car across before the brake took
# effect (split-model live run 2026-09-18: planned cross -> two right-edge
# frames and road_off=2.37 m).  Inflate the same authoritative body by a
# margin so the candidate is rejected before the physical footprint reaches
# the boundary.  This is a safety margin around PERCEPTION geometry, not a
# lateral reference or map offset.
BODY_CROSS_MARGIN_M = 0.25

# How old a perception MODALITY (head / BEV / lane) can be before the
# monitor distrusts it.
STALE_SNAPSHOT_S = 0.8
# The range (LiDAR) modality is reusable by design: FSDStack re-serves a
# motion-compensated scan, bounded by ``RANGE_REUSE_MAX_DT_S``, whenever a
# tick overruns its budget, so its age legitimately climbs past
# STALE_SNAPSHOT_S.  A test pins this against ``fsd_stack``'s reuse cap so
# the two cannot drift apart.
STALE_RANGE_S = 2.0
# The composite snapshot age is sensor-poll + per-tick pipeline latency,
# i.e. roughly the control period, NOT a sensor-health signal: on the
# 2026-09-11 town runs it ran p50 0.58 s / max 0.92 s while no perception
# head exceeded 0.66 s.  Judged against STALE_SNAPSHOT_S it declared the
# stack stale on 217/808 ticks (27%) purely for taking a slow tick, which
# fail-closed the car into crawling (stall 150-190 frames).  It gets its
# own bound instead - above every healthy observed tick, below the Lua
# watchdog's 2.5 s heartbeat abort (``watchdog.timeout``).
STALE_PIPELINE_S = 1.5
# A stale FRAME is capped (above), but a stale STRETCH is a different
# failure: the controller would keep issuing commands against a frozen
# picture.  Escalate to a full stop after this much continuous staleness,
# and keep the stop until this much fresh evaluation has accrued
# (debounce), so one recovered frame cannot release the brake.  1.0 s sits
# inside the 0.8-1.5 s band and below the wire-level STALE_PIPELINE_S hard
# stop in fsd_drive, so the monitor acts before the send path has to.
STALE_ESCALATE_S = 1.0
STALE_RELEASE_S = 0.8
# Fraction of path samples inside occupied cells that triggers "blocked".
# Town roads are lined by trees/curbs whose clustered boxes overlap the
# lane margin, so a 0.10 threshold made every FSD path "graze obstacle"
# and the car crawled at rule speed through town (2026-08-21 runs).  The
# corridor_free_band gate is the real "is the way clear" check; this
# fraction only flags a path genuinely weaving through clutter.
OCC_FRACTION_DEGRADE = 0.30
OCC_FRACTION_STOP = 0.40
# Lane-keep: the path must stay within this of the lane reference.
# These are the SOFT, centre-reference budgets (how far the chosen path
# may sit from the lane reference before it degrades) - the HARD gate
# is the full-body rectangle check below, which stops the car whenever
# the one authoritative footprint touches a boundary no matter how
# small the centre deviation is.  Kept separate from the footprint on
# purpose: they describe a path budget, not the size of the car.
LANE_DEV_DEGRADE_M = 3.0
LANE_DEV_STOP_M = 6.0
# Obstacle-approach speed ease: only occupied cells that intrude into
# the driven corridor AHEAD of the ego count.  Roadside trees/curbs
# beside or behind the car are lane bounds, not obstacles - easing to
# the 2 m/s creep for every LiDAR point within 8 m parked the car on
# open mountain roads (run 2026-08-27: plan 6 m/s, monitor crept at
# 2 m/s all run).
#
# The corridor is the shared body corridor (``vehicle_body``: body half
# width + detection margin = 1.6 m), never a standalone car size.
EASE_CORRIDOR_HALF_WIDTH_M = CORRIDOR_HALF_WIDTH_M
EASE_AHEAD_MIN_M = 1.0

# --- perceived road surface (2026-09-20) ------------------------------
# ``lat_left`` / ``lat_right`` were BOTH ``None`` on 82-99% of frames in
# every 2026-09-20 town run (``boundary_lateral`` only answers at a true
# ground-line endpoint), so ``fsd_drive._perception_off_road_m`` read
# 0.0 m - "perfectly on the road" - while the car finished 6.96 m past
# the pavement edge, and the off-road recovery never armed.  A road
# boundary the car cannot see is UNKNOWN, never a safe state.
#
# The replacement reads the SAME 2-12 m drivable band the lateral guard
# and the corner governor use (``lane.perception_road_bands``), which is
# map-free and already load-bearing elsewhere, and asks a different
# question: did it answer at all?  Measured on the 9 town shadow episodes
# that carry an ``edge_over`` ground truth (the map's own pavement edge,
# used as a METRIC only): the 8 runs that stayed on the pavement never
# lost the band for more than 5 consecutive frames (~3 s at the measured
# ~1.65 Hz tick) and 6 of them never lost it at all, while the one run
# that left the pavement lost it for 91 consecutive frames (50.6% of the
# run).  Hence two thresholds, both well clear of the benign worst case:
# degrade to a crawl at ``ROAD_LOST_DEGRADE_S``, fail closed at
# ``ROAD_LOST_STOP_S``.
ROAD_LOST_DEGRADE_S = 4.0
ROAD_LOST_STOP_S = 8.0
# Switch for the RESPONSE only - the state is always measured and
# published on the verdict, so the gate can be A/B'd on live runs the way
# every other behaviour change in this stack is (``!= "0"`` matches
# BEAMNG_CENTRE_HOLD / BEAMNG_YELLOW_FUSION).  Default OFF because the
# thresholds above come from ONE scenario (town) and the interaction with
# the rule fallback is not yet measured live.
ROAD_SURFACE_GATE_ENABLED = (
    os.environ.get("BEAMNG_ROAD_SURFACE_GATE", "0") != "0")

# --- body drivable coverage (review handoff P1-3) ----------------------
# The boundary route to "is the car off the pavement" is blind when no
# boundary is published (``road_off`` returns 0 for BOTH "inside" and
# "unmeasured" - the state the crash run was in).  This gate asks the
# drivable mask instead, over the car's own footprint.  Thresholds: half
# the OBSERVED footprint must be drivable; degrade after a second of
# sustained "observed and not drivable", fail closed after three.
# ``unknown`` (too little evidence) pauses the clock rather than clearing
# it: not on-road, and not proof of off-road either.  Default OFF - the
# thresholds come from one scenario and the interaction with the rule
# fallback is unmeasured.
BODY_COV_DEGRADE_S = 1.0
BODY_COV_STOP_S = 3.0
BODY_COV_CREEP_MPS = 1.5
# A single tick may add at most this much to the confirmed-off-pavement
# clock.  A slow tick (measured p95 ~0.85 s, and much worse when the
# perception loop blocks) must not fabricate seconds of "confirmed" from
# one measurement: the state was observed once, not for six seconds.
BODY_COV_MAX_STEP_S = 1.0
BODY_COVERAGE_GATE_ENABLED = (
    os.environ.get("BEAMNG_BODY_COVERAGE_GATE", "0") != "0")

# P2.3: use the structured feasibility answer instead of the bool.
# Default OFF - the lateral model is kinematics, P2.2 has not calibrated
# it, and turning this on is a behaviour change that has to earn that.
CORRIDOR_FEASIBILITY_GATE = (
    os.environ.get("BEAMNG_CORRIDOR_FEASIBILITY", "0") != "0")

# The perception side writes 999 for "no obstacle detected" (see the
# recorded runs).  It is a sentinel, not a distance.
CLOSEST_NO_OBSTACLE_SENTINEL = 999.0

# P4: how long a road-surface ON reading must HOLD before it clears the
# loss clock.  0.0 keeps the current behaviour (one frame clears it).
ROAD_RECOVER_CONFIRM_S = float(
    os.environ.get("BEAMNG_ROAD_RECOVER_CONFIRM_S", "0.0"))

# --- Bounded PATH_HOLD (improvement plan phase B) ---------------------
# When a tick produces NO drivable path (strict lane dropout, planner
# decline) the monitor may re-serve the last VERIFIED trajectory for a
# bounded window instead of demanding an instant full stop - that
# instant stop is what produced the stop/restart churn (2026-09-19 live:
# 17 stops in 40 s).  Grace keeps the offered target, after it the hold
# creeps at the minimal-risk speed, past the horizon the hold is CLEARED
# and the tick fails closed to a stop.  The held path is re-checked
# against the CURRENT scene (body, boundaries, occupancy) every serve,
# so only the planner output is reused - never stale perception.
PATH_HOLD_MAX_LAT_M = 2.5     # ego may not drift this far off the held path
PATH_HOLD_MIN_AHEAD_M = 4.0   # the held path must still reach this far ahead
PATH_HOLD_MIN_LEN_M = 6.0     # minimum usable offered trajectory length
# --- bounded STATIONARY RECENTRE (option ②, single factor, default OFF) ----
# Measured 2026-10-06 (12 town runs, 512 "planned vehicle body crosses" frames):
# 96% of those frames have the car STATIONARY, the CURRENT body is inside the
# lane in 512/512, and the planned sweep crosses at a median 2.50 m (509/512 in
# 2-4 m, i.e. just inside the 4 m hard threshold) -- so a car parked crooked and
# 0.86 m off the lane centre is refused every path and can never re-centre:
# a static deadlock (stall_frac 0.93-1.0 across every arm measured).
# With the switch ON a stationary car whose CURRENT body is inside the lane may
# creep (minimal-risk speed x 0.5) while the crossing point is still at least
# STATIONARY_RECENTRE_MIN_CLEAR_M ahead; a current crossing, a closer crossing,
# a non-perception reference or stale sensors keep the original hard stop, and
# the moment the car moves faster than STATIONARY_RECENTRE_MAX_SPEED_MPS the
# exception stops applying, so it cannot be used to drive through a crossing.
STATIONARY_RECENTRE = os.environ.get("BEAMNG_STATIONARY_RECENTRE", "0") != "0"
STATIONARY_RECENTRE_MAX_SPEED_MPS = 0.3
STATIONARY_RECENTRE_MIN_CLEAR_M = 2.0
# --- hold window bounded by the T09 OBSERVATION contract (single factor) ---
# Measured 2026-10-06 (town acceptance, 4 runs + 2 diagnostic runs): the
# bounded hold was offered 24-50 times per run but reused on 1-5 frames, and
# ~75% of the no-path frames reported "no hold offered" -- i.e. the hold had
# already been CLEARED by its offer-age window (FSD_PATH_HOLD_MAX_S = 0.80 s)
# long before the next drivable planner tick (the planner produced a drivable
# path on only ~12-25% of ticks).  The T09 contract that this project already
# pre-registered bounds a held path by *observation* freshness and *travel
# since that observation* (HOLD_OBS_MAX_S / HOLD_TRAVEL_MAX_M in
# planning.hold_audit) -- both still bounded, and both measured every tick by
# the drive.  With this switch ON the hold is served past its offer age while
# (and only while) that contract holds; it is still re-checked against the
# CURRENT scene on every serve, the obstacle-risk layer still runs on it, and
# the phase is forced to "creep" (never "grace"), so the car can only crawl at
# the minimal-risk speed.  OFF by default: it changes when the car may move,
# so it is A/B'd like every other gate here
# (docs/T16_DRIVING_ROOTCAUSE_PREREG_20261006.md).
HOLD_OBS_WINDOW = os.environ.get("BEAMNG_HOLD_OBS_WINDOW", "0") != "0"
# --- current/planned body-cross split (improvement plan phase C1) ----
# A PLANNED sweep crossing detected at least config.FSD_PLANNED_CROSS_
# HARD_M along the path is a far-field risk: degrade (cap speed, let the
# next tick re-plan) instead of the instant full stop the old gate
# applied at ANY crossing distance - a far-end sampling artefact of the
# boundary fit must not stand the car dead.  Near-field planned
# crossings and CURRENT body crossings keep the hard stop.

# --- arbitration chain observability (plan P1) ------------------------
# Soft rules accumulate caps; they never skip a later hard check.  The
# trace records the rule predicates actually visited, including the final
# obstacle-risk layer.  A rule's position alone is not coverage evidence.
ARBITRATION_RULES: tuple[str, ...] = (
    "stale_sensor_planner",          # degraded
    "range_unavailable",             # minimal_risk
    "path_hold",                     # degraded
    "no_drivable_path",              # minimal_risk
    "perception_lane_unavailable",   # minimal_risk
    "road_surface",                  # degraded | minimal_risk
    "body_off_pavement",             # degraded | minimal_risk
    "path_blocked",                  # minimal_risk
    "scattered_obstacle",            # degraded
    "path_grazes",                   # degraded
    "lane_boundary_recovery",        # degraded
    "planned_boundary_crossing",     # degraded
    "stationary_recentre",           # degraded
    "body_crosses_boundary",         # minimal_risk
    "path_off_lane",                 # minimal_risk
    "path_near_lane_edge",           # degraded
    "obstacle_very_close",           # safe | degraded
    "obstacle_risk",                 # safe | degraded | minimal_risk
)

# Worst level each rule can impose.  "road_surface" is listed at its worst
# because the sustained-loss branch is the stop.
RULE_WORST_LEVEL: dict[str, str] = {
    "stale_sensor_planner": "degraded",
    "range_unavailable": "minimal_risk",
    "path_hold": "degraded",
    "no_drivable_path": "minimal_risk",
    "perception_lane_unavailable": "minimal_risk",
    "road_surface": "minimal_risk",
    "body_off_pavement": "minimal_risk",
    "path_blocked": "minimal_risk",
    "scattered_obstacle": "degraded",
    "path_grazes": "degraded",
    "lane_boundary_recovery": "degraded",
    "planned_boundary_crossing": "degraded",
    "stationary_recentre": "degraded",
    "body_crosses_boundary": "minimal_risk",
    "path_off_lane": "minimal_risk",
    "path_near_lane_edge": "degraded",
    "obstacle_very_close": "degraded",
    "obstacle_risk": "minimal_risk",
}

# reason string -> rule id.  The chain already writes a distinguishing
# reason per branch, so the rule can be recovered from it instead of
# threading a name through fourteen return sites.
_REASON_TO_RULE: dict[str, str] = {
    "stale sensor": "stale_sensor_planner",
    "stale planner": "stale_sensor_planner",
    "range unavailable": "range_unavailable",
    "no drivable path": "no_drivable_path",
    "perception lane unavailable": "perception_lane_unavailable",
    "perceived road surface lost": "road_surface",
    "path surface unknown": "road_surface",
    "path surface off_road": "road_surface",
    "off perceived road surface": "road_surface",
    "car body observed off the pavement": "body_off_pavement",
    "car body observed off the pavement (creep)": "body_off_pavement",
    "path blocked by obstacle": "path_blocked",
    "scattered obstacle": "scattered_obstacle",
    "path grazes obstacle": "path_grazes",
    "lane boundary recovery": "lane_boundary_recovery",
    "planned boundary crossing ahead": "planned_boundary_crossing",
    "stationary recentre creep": "stationary_recentre",
    "current vehicle body crosses lane boundary": "body_crosses_boundary",
    "planned vehicle body crosses lane boundary": "body_crosses_boundary",
    "path off-lane": "path_off_lane",
    "path near lane edge": "path_near_lane_edge",
    "obstacle very close": "obstacle_very_close",
    "obstacle contact risk": "obstacle_risk",
    "obstacle stopping distance": "obstacle_risk",
}


def blind_drive_distance_m(speed_mps: float, seconds: float) -> float:
    """How far the car travels while a duration-based rule is pending.

    Plan P4: the road-surface thresholds are stated in SECONDS
    (degrade 4 s, stop 8 s) but what is being risked is a DISTANCE.  At
    the minimal-risk speed of 5 m/s, 8 s is 40 m driven with no road
    evidence at all.  That number was never validated as an acceptable
    blind-driving distance, and stating it as a time hides it.
    """
    return max(0.0, float(speed_mps)) * max(0.0, float(seconds))


def road_loss_timer(state, now_s, lost_since, last_on_s=None, *,
                    confirm_s: float = 0.0) -> tuple:
    """Advance the road-loss clock for one reading.

    Returns ``(lost_since, last_on_s, lost_s)``.

    Plan P4.  The old code cleared the clock the instant a single frame
    said ON.  With an intermittent reader - and the band is a PERCEIVED
    band read 2-12 m ahead, so it flickers - that means the clock never
    reaches the degrade or stop threshold no matter how bad the coverage
    is: one lucky frame every few seconds resets it.  A sustained loss is
    therefore indistinguishable from a flickering one.

    With ``confirm_s > 0`` an ON reading only clears the clock after it
    has held for that long; until then the clock keeps running.  Default
    0.0 reproduces the current behaviour exactly, so switching it on is a
    separate, deliberate change.

    A grid-less reading is handled by the caller: it leaves the clock
    alone rather than starting or clearing it.
    """
    now = float(now_s)
    if state == ROAD_SURFACE_ON:
        start = now if last_on_s is None else float(last_on_s)
        if (now - start) >= float(confirm_s):
            return None, start, 0.0
        # Not confirmed yet: the clock keeps running.
        lost = 0.0 if lost_since is None else max(0.0, now - float(lost_since))
        return lost_since, start, lost
    if lost_since is None:
        lost_since = now
    return lost_since, None, max(0.0, now - float(lost_since))


def rule_for_reason(reason: str | None) -> str | None:
    """Which arbitration rule wrote ``reason``, or None if it wrote none.

    ``path hold (<phase>)`` carries the phase, so it is matched by prefix.
    An unrecognised reason returns None rather than a guess: a rule this
    table does not know about is reported as unknown, not as "no rule".
    """
    if not reason:
        return None
    if reason.startswith("path hold"):
        return "path_hold"
    return _REASON_TO_RULE.get(reason)


def arbitration_outcome(fired: str | None, *, evaluated=None,
                        level: str | None = None) -> dict:
    """Describe actual rule visits, never infer coverage from a reason.

    An absent trace is unknown.  ``masked_hard`` flags hard checks still
    unvisited when a soft verdict is returned; it uses the ACTUAL level,
    since the road rule can be either a slowdown or a stop.
    """
    if evaluated is None:
        return {"effective": fired, "evaluated": [], "unevaluated": [],
                "masked_hard": []}
    visited = list(dict.fromkeys(evaluated))
    unevaluated = [r for r in ARBITRATION_RULES if r not in visited]
    masked = []
    if fired in ARBITRATION_RULES and level != "minimal_risk":
        masked = [r for r in unevaluated
                  if RULE_WORST_LEVEL.get(r) == "minimal_risk"]
    return {"effective": fired, "evaluated": visited,
            "unevaluated": unevaluated, "masked_hard": masked}


@dataclass
class SafetyVerdict:
    """The monitor's arbitration result."""

    level: str = "safe"            # "safe" | "degraded" | "minimal_risk"
    reason: str = ""
    target_speed: float = 0.0
    # structured diagnostics
    path_occupied_frac: float = 0.0
    # ``None`` = no lateral reference (or no path) to measure against.
    # It is deliberately NOT 0.0: "unmeasurable" and "perfectly aligned"
    # must not be the same number in the telemetry.
    lane_dev_m: float | None = None
    closest_obs_m: float = 999.0
    stale_sensor: bool = False
    stale_planner: bool = False
    sensor_age_s: float = 0.0
    head_age_s: dict | None = None
    bev_age_s: float | None = None
    lane_age_s: float | None = None
    range_age_s: float | None = None
    # Continuous staleness behind the two flags above, and the timed stop
    # it produced.  ``stale_stop`` stays true through the release debounce
    # so one fresh frame cannot release a stop (2026-12-10).
    stale_for_s: float = 0.0
    stale_stop: bool = False
    corridor_open: bool = True
    # P2.3: the structured answer behind `corridor_open`, when there is
    # one.  "unknown" is a real state here and must not read as open.
    corridor_state: str = "unknown"
    corridor_reason: str = ""
    corridor_evidence: dict = field(default_factory=dict)
    # Perceived road SURFACE state (2026-09-20): "on_road" / "unknown" /
    # "off_road", from the same 2-12 m drivable band the lateral guard
    # uses.  Published even when the gate is switched off, so a run can
    # measure what the gate WOULD have done without changing behaviour.
    # ``road_lost_s`` is how long the band has been missing (0.0 when it
    # is present) - the quantity the two thresholds compare against.
    #
    # ``road_checked`` distinguishes a fresh read (including UNKNOWN)
    # from missing/stale evidence.  Unread frames retain the last loss
    # duration and interrupt recovery confirmation, never reset it.
    road_surface: str = ROAD_SURFACE_UNKNOWN
    # Body-on-pavement coverage from the drivable mask (P1-3): the state,
    # the fraction of the OBSERVED footprint that is drivable, how many
    # cells that fraction came from, and how long the state has been
    # "observed and not drivable".
    body_cov_status: str = ""
    body_cov_frac: float | None = None
    body_cov_observed: int = 0
    body_cov_footprint: int = 0
    body_cov_observed_frac: float | None = None
    body_cov_low_s: float = 0.0
    body_cov_checked: bool = False
    road_lost_s: float = 0.0
    road_checked: bool = False
    # The rule that set the final verdict and the predicates actually
    # visited.  Empty lists mean "not computed", not "all checks passed".
    effective_rule: str | None = None
    rules_evaluated: list = field(default_factory=list)
    rules_unevaluated: list = field(default_factory=list)
    masked_hard_rules: list = field(default_factory=list)
    # Which lateral reference the lane-keep check used: "sensor" /
    # "envelope" (perception), "route" (legacy map fallback only) or
    # "none".  Telemetry evidence for the FSD realism contract.
    lane_ref_src: str = "none"
    # Bounded PATH_HOLD diagnostics (plan phase B).  ``held_path`` is the
    # re-served trajectory for the drive loop; it is deliberately NOT
    # telemetry-serialised (only its scalars are).
    path_hold_active: bool = False
    path_hold_age_s: float | None = None
    path_hold_phase: str = ""
    held_path: np.ndarray | None = None
    # Why a no-path tick could NOT reuse the bounded hold (diagnostics).
    # "hold offered N times, reused M times" is only attributable with
    # this field: 2026-10-06 town acceptance had 24 offers / 2 reuses and
    # nothing in the telemetry said which of the bounded re-checks (or
    # the window itself) refused the rest.
    hold_refuse_reason: str = ""
    # Structured body-boundary diagnostics (plan phase C1): the
    # current-pose crossing and the planned-sweep crossing are DIFFERENT
    # events with different responses (stop now vs slow down and
    # re-plan), and the planned one carries where on the path it
    # happens.  ``boundary_confidence`` is intentionally absent - the
    # detected boundaries carry no confidence value today and inventing
    # one would fake certainty the sensors did not provide.
    body_cross_current: bool = False
    body_cross_planned: bool = False
    first_crossing_distance_m: float | None = None
    crossing_path_index: int | None = None
    crossing_boundary_side: str = ""
    assessment_geometry: dict | None = None
    assessment_geometry_ms: float | None = None
    # Obstacle risk grading (plan phase C3): the worst class seen this
    # tick, the closest confirmed time-to-collision, and the distance of
    # the nearest graded obstacle.  ``risk_kind`` is "" when no track was
    # graded at all (no dynamic perception this tick).
    risk_kind: str = ""
    min_ttc_s: float | None = None
    risk_closest_m: float | None = None
    # Why the risk layer stopped the car, and how many objects it graded
    # into each class: a stop on one terrain speck and a stop on a
    # confirmed object look identical in ``risk_kind`` alone.
    risk_stop: bool = False
    risk_n_braking: int = 0
    risk_n_roadside: int = 0
    risk_n_unknown: int = 0
    # Stage 23B forensics (read-only): the nearest THREAT distance, which
    # excludes RISK_ROADSIDE - ``risk_closest_m`` minimises over every class
    # and read 0.02 m on 22 frames of the 2026-11-28 xy6 run while the
    # class that actually capped the speed was RISK_BRAKING mid-lane.  The
    # per-obstacle rows say WHY each braking grade happened; both are
    # derived from the verdict that was already returned and are published
    # only when something graded as RISK_BRAKING.  Nothing here feeds a
    # decision.
    #
    # ``compare=False`` keeps them out of equality: two verdicts that took
    # the same decision are the same verdict, and a caller (or a test)
    # comparing verdicts must not be told otherwise because a diagnostic
    # list differs.  ``repr=False`` keeps them out of log lines - the rows
    # are already published through the telemetry row, and a 20-field
    # dict per obstacle in every repr is pure noise.
    threat_closest_m: float | None = field(
        default=None, repr=False, compare=False)
    risk_debug: list[dict] | None = field(
        default=None, repr=False, compare=False)

    @property
    def safe(self) -> bool:
        return self.level == "safe"

    @property
    def degraded(self) -> bool:
        return self.level == "degraded"

    @property
    def drivable(self) -> bool:
        """Whether this verdict's path may still be driven.

        ``degraded`` is drivable BY DEFINITION - the monitor computed the
        reduced speed cap (``target_speed``) for exactly that case - so
        only ``minimal_risk`` refuses the path.  Callers that gate on
        ``safe`` instead throw the cap away and stop the car: the
        2026-09-18 live east_coast demo stopped on 122 of 222 ticks, 83 of
        them ``level=degraded`` with ``mon_target`` 3.30 m/s and an open
        corridor, because strict mode has no rule backup to fall through.
        """
        return self.level != "minimal_risk"


@dataclass
class HeldPath:
    """One verified trajectory offered to the bounded hold."""

    path: np.ndarray          # (N, 2) world XY, ego-anchored near->far
    heading: float
    target_speed: float
    offered_at: float
    strict: bool


class PathHold:
    """Bounded reuse of the last verified-safe trajectory (PATH_HOLD).

    Pure time/geometry logic: offer validation, the age phases and the
    ego-consistency bounds.  The scene-dependent re-checks (current body
    crossing, boundary crossing of the held path, occupancy) stay in
    :class:`SafetyMonitor`, which owns the perception data they need.
    An expired hold is refused AND cleared, so a stale trajectory can
    never be revived after its horizon; only a fresh verified offer can
    restart motion, which is the re-start confirmation the plan requires.
    """

    def __init__(self,
                 grace_s: float | None = None,
                 max_s: float | None = None,
                 max_lat_m: float = PATH_HOLD_MAX_LAT_M,
                 min_ahead_m: float = PATH_HOLD_MIN_AHEAD_M,
                 min_len_m: float = PATH_HOLD_MIN_LEN_M):
        self.grace_s = float(grace_s if grace_s is not None
                             else config.FSD_PATH_HOLD_GRACE_S)
        self.max_s = float(max_s if max_s is not None
                           else config.FSD_PATH_HOLD_MAX_S)
        self.max_lat_m = float(max_lat_m)
        self.min_ahead_m = float(min_ahead_m)
        self.min_len_m = float(min_len_m)
        self._held: HeldPath | None = None

    def offer(self, path, heading: float, target_speed: float, *,
              now_s: float, strict: bool = False) -> bool:
        """Store a verified trajectory (any previous one is replaced).

        Only callers that JUST verified the path against the current
        scene (drivable verdict, fresh sensors, perception-derived
        geometry) may offer; this method only rejects structurally
        unusable polylines.
        """
        if path is None:
            return False
        pts = np.asarray(path, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 2:
            return False
        pts = pts[:, :2]
        if not np.isfinite(pts).all():
            return False
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if float(seg.sum()) < self.min_len_m:
            return False
        self._held = HeldPath(
            path=pts.copy(), heading=float(heading),
            target_speed=max(0.0, float(target_speed)),
            offered_at=float(now_s), strict=bool(strict))
        return True

    def request(self, pos, now_s: float, *, refuse_out: list | None = None,
                observation_age_s: float | None = None,
                travelled_since_obs_m: float | None = None,
                obs_window: bool | None = None):
        """Serve the held path when still inside its bounded window.

        Returns ``(held, age_s, phase)`` with ``held`` the :class:`HeldPath`
        and phase ``"grace"`` (keep the offered target) or ``"creep"``
        (decay to the minimal-risk speed), or None.  None also CLEARS an
        expired hold.

        ``refuse_out`` (diagnostics only, optional): when the request is
        refused, one short reason string is appended — the live drive
        records it so a "hold offered N times, reused M times" gap can be
        attributed instead of guessed (2026-10-06: 24 offers / 2 reuses).

        ``obs_window`` (default: the module switch ``HOLD_OBS_WINDOW``):
        when on, a hold older than ``max_s`` is still served while the T09
        observation contract holds — ``observation_age_s`` fresh enough and
        ``travelled_since_obs_m`` short enough — and the phase is forced to
        ``"creep"``.  Neither quantity is invented: when either is missing
        the hold is refused exactly as before.
        """
        def _no(reason: str):
            if refuse_out is not None:
                refuse_out.append(reason)
            return None

        use_obs = HOLD_OBS_WINDOW if obs_window is None else bool(obs_window)
        held = self._held
        if held is None:
            return _no("no hold offered")
        age = max(0.0, float(now_s) - held.offered_at)
        stale_offer = age > self.max_s
        if stale_offer:
            if not use_obs:
                self._held = None
                return _no(f"expired (age {age:.2f}s > {self.max_s:.2f}s)")
            from beamng_autopilot.planning.hold_audit import (
                HOLD_OBS_MAX_S, HOLD_TRAVEL_MAX_M,
            )
            if observation_age_s is None:
                return _no("expired: observation age unknown")
            if float(observation_age_s) > float(HOLD_OBS_MAX_S):
                return _no(f"expired: observation {float(observation_age_s):.2f}s "
                           f"> {float(HOLD_OBS_MAX_S):.2f}s")
            if travelled_since_obs_m is None:
                return _no("expired: travel since observation unknown")
            if float(travelled_since_obs_m) > float(HOLD_TRAVEL_MAX_M):
                return _no(f"expired: travelled {float(travelled_since_obs_m):.1f}m "
                           f"> {float(HOLD_TRAVEL_MAX_M):.1f}m")
        p = np.asarray(pos, dtype=float).ravel()[:2]
        pts = held.path
        d = np.linalg.norm(pts - p[None, :], axis=1)
        j = int(np.argmin(d))
        if float(d[j]) > self.max_lat_m:
            return _no(f"ego drifted {float(d[j]):.2f}m off the held path")
        arc = np.concatenate([[0.0], np.cumsum(
            np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        if float(arc[-1] - arc[j]) < self.min_ahead_m:
            return _no(f"only {float(arc[-1] - arc[j]):.2f}m of path ahead")
        # A hold served past its offer age may only CRAWL: the "grace" phase
        # keeps the originally offered target, which was verified against a
        # scene that is now seconds old.
        phase = ("grace" if (age <= self.grace_s and not stale_offer)
                 else "creep")
        return held, age, phase

    def clear(self) -> None:
        self._held = None

    @property
    def active(self) -> bool:
        return self._held is not None

    @property
    def target_speed(self) -> float:
        return self._held.target_speed if self._held is not None else 0.0


def _corridor_ahead_distance(occ_pts, path, half_width_m: float,
                           ahead_min_m: float) -> float | None:
    """Along-path distance of the nearest occupied cell that intrudes
    into the path corridor AHEAD of the ego (None when nothing does).

    The old ``closest`` distance counted every occupied cell within 8 m
    of the path regardless of where it sat laterally or longitudinally,
    so continuous roadside clutter kept the target at the 2 m/s creep.
    Only cells within ``half_width_m`` of the path and at least
    ``ahead_min_m`` along it (the path is ego-anchored) can ease speed.
    """
    pts = np.asarray(occ_pts, dtype=float)
    poly = np.asarray(path, dtype=float)[:, :2]
    if len(pts) == 0 or len(poly) < 2:
        return None
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    l2 = np.einsum("ij,ij->i", ab, ab)
    seg_len = np.sqrt(np.maximum(l2, 1e-12))
    arc0 = np.concatenate([[0.0], np.cumsum(seg_len)])[:-1]
    rel = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("ijk,jk->ij", rel, ab)
                / np.maximum(l2[None, :], 1e-12), 0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * ab[None, :, :]
    lat = np.linalg.norm(pts[:, None, :] - proj, axis=2)
    along = arc0[None, :] + t * seg_len[None, :]
    j = np.argmin(lat, axis=1)
    lat_best = lat[np.arange(len(pts)), j]
    along_best = along[np.arange(len(pts)), j]
    sel = (lat_best <= half_width_m) & (along_best >= ahead_min_m)
    if not np.any(sel):
        return None
    return float(np.min(along_best[sel]))


def _perception_freshness(scene, snapshot_age_s: float) -> dict:
    """Collect one age contract from Scene metadata and lane envelope.

    When a canonical ``PerceptionSnapshot`` is present it is authoritative;
    the metadata path remains for legacy/mock scenes.

    Missing/None ages are unknown rather than fresh.  The caller can use
    the returned ``max_s`` for a single stale decision while retaining the
    individual values for telemetry.
    """
    snapshot = getattr(scene, "perception_snapshot", None)
    if snapshot is not None:
        fresh = snapshot.freshness()
        return {
            "head_age_s": dict(snapshot.head_age_s),
            "head_max_s": fresh.get("head_max_s"),
            "range_age_s": fresh.get("range_s"),
            "bev_age_s": fresh.get("bev_s"),
            "lane_age_s": fresh.get("lane_s"),
            "max_s": max(float(snapshot_age_s or 0.0),
                         float(fresh.get("max_s", 0.0))),
        }

    meta = getattr(scene, "meta", {}) or {}
    raw_heads = meta.get("head_age_s", {}) or {}
    heads = {str(k): (None if v is None else float(v))
             for k, v in raw_heads.items()}
    vals = [float(snapshot_age_s)] if snapshot_age_s is not None else []
    if any(v is None for v in heads.values()):
        vals.append(float("inf"))
    else:
        vals.extend(heads.values())
    range_age = meta.get("range_age_s")
    bev_age = meta.get("bev_age_s")
    if range_age is None and "range_age_s" in meta:
        vals.append(float("inf"))
    elif range_age is not None:
        vals.append(float(range_age))
    if bev_age is None and "bev_age_s" in meta:
        vals.append(float("inf"))
    elif bev_age is not None:
        vals.append(float(bev_age))
    lane = getattr(scene, "lane_envelope", None)
    lane_age = None
    if lane is not None:
        lane_age = float(lane.age_s)
        vals.append(lane_age)
    return {"head_age_s": heads,
            "head_max_s": (max(heads.values()) if heads
                           and all(v is not None for v in heads.values())
                           else None),
            "range_age_s": (None if range_age is None else float(range_age)),
            "bev_age_s": (None if bev_age is None else float(bev_age)),
            "lane_age_s": lane_age,
            "max_s": max(vals, default=0.0)}


def _stale_flags(freshness: dict, snapshot_age_s: float | None,
                 planner_age_s: float, stale_s: float) -> tuple[bool, bool]:
    """Per-tick staleness of the sensor modalities and the planner output."""
    stale_sensor = (
        _modality_age(freshness, snapshot_age_s) > float(stale_s)
        or (freshness.get("range_age_s") is not None
            and float(freshness["range_age_s"]) > STALE_RANGE_S)
        or float(snapshot_age_s or 0.0) > STALE_PIPELINE_S)
    return bool(stale_sensor), bool(float(planner_age_s) > float(stale_s))


def _modality_age(freshness: dict, snapshot_age_s: float | None) -> float:
    """Age of the required road-driving modalities.

    ``head_age_s`` also contains optional heads (object / traffic / topology).
    Those heads may be throttled or reused without invalidating a fresh road
    lane: obstacle safety has its own range/BEV checks.  Only the semantic head
    is required for the road-lateral decision; the full max remains available
    in ``freshness['max_s']`` for honest telemetry.
    """
    vals: list[float] = []
    heads = freshness.get("head_age_s") or {}
    if heads:
        value = heads.get("semantic")
        vals.append(float("inf") if value is None else float(value))
    for key in ("bev_age_s", "lane_age_s"):
        value = freshness.get(key)
        if value is not None:
            vals.append(float(value))
    if not vals:
        vals.append(float(snapshot_age_s or 0.0))
    return max(vals)


def _planned_crossing_cap(min_risk_speed: float,
                          ego_speed_mps: float | None,
                          *, allow_creep: bool = False) -> float:
    """Speed ceiling while the planned path crosses a lane boundary ahead.

    "The course the planner just produced crosses a lane boundary a few
    metres ahead" is a warning, and a warning may never authorise going
    FASTER.  A flat cap of ``min_risk_speed * 2.0`` (4.0 m/s) sat ABOVE
    the 3.0 m/s the car was already doing, so live run r2 frame 19 got
    throttle 0.27 from a boundary-crossing verdict and accelerated to
    3.87 m/s while still drifting outward (U-31-4).

    The cap is therefore the slower of the flat limit and the current
    speed: the car may hold its pace or slow, never speed up.  A missing
    speed reads as 0.0, which only makes the cap stricter.

    ``allow_creep`` lifts the floor to ``min_risk_speed * 0.5`` (1.0 m/s)
    for the case this cap alone used to make impossible: a car that has
    ALREADY stopped - for any other rule - under a crossing that is still
    ``FSD_PLANNED_CROSS_HARD_M`` or more away.  ``min(limit, ego)`` with
    ``ego = 0.012`` returns 0.012, so the verdict forbade the very motion
    needed to reach the crossing point and re-plan from there; live
    s35_live_r1 i=44/46 and s35_live_r2 i=55 held 0.012 / 0.069 m/s for
    frames on end with 5.6-5.7 m still to go.  Creeping is bounded by the
    same flat limit, so it can never exceed the old ceiling, and at
    ``ego >= min_risk_speed * 0.5`` the published value is unchanged
    (1.0 -> 1.0, 3.0 -> 3.0, 5.0 -> 4.0).  Callers must only pass True
    with a fresh perception reference; anything else stays fail-closed at
    ``min(limit, ego)``.
    """
    ego = 0.0 if ego_speed_mps is None else float(ego_speed_mps)
    limit = float(min_risk_speed) * 2.0
    if allow_creep and ego_speed_mps is not None:
        ego = max(ego, float(min_risk_speed) * 0.5)
    return min(limit, ego)


def _fresh_perception(lane_ref_src, stale_sensor: bool,
                      stale_planner: bool) -> bool:
    """A sensor-derived lane reference observed this tick, nothing stale.

    The "positive, sensor-derived" predicate shared by the lane-boundary
    recovery exception, the stationary-recentre creep and the planned-
    crossing creep floor.  Stated once so the three cannot drift: a map
    reference or a stale frame must never authorise motion here, and
    ``_planned_crossing_cap``'s ``allow_creep`` is exactly this flag.
    """
    return bool(lane_ref_src == REF_SENSOR
                and not stale_sensor and not stale_planner)


def _stationary_recentre_applies(body_now_cross: bool, body_cross,
                                 ego_speed_mps, fresh: bool) -> bool:
    """The bounded stationary-recentre exception's full precondition.

    A stationary car whose CURRENT body is inside the lane, whose planned
    sweep crosses only at ``STATIONARY_RECENTRE_MIN_CLEAR_M`` or more
    ahead, on a fresh sensor reference, may creep.  A current crossing, a
    closer crossing, a non-perception reference or stale sensors all keep
    the original hard stop, and the moment ``ego_speed_mps`` passes
    ``STATIONARY_RECENTRE_MAX_SPEED_MPS`` the exception stops applying -
    so it can never be used to drive through a crossing.
    """
    ego = 0.0 if ego_speed_mps is None else float(ego_speed_mps)
    return bool(
        STATIONARY_RECENTRE
        and not body_now_cross
        and body_cross > 0.0
        and float(body_cross) >= STATIONARY_RECENTRE_MIN_CLEAR_M
        and ego <= STATIONARY_RECENTRE_MAX_SPEED_MPS
        and fresh)


class SafetyMonitor:
    """Evaluate one planning tick; arbitrate speed / stop decision."""

    def __init__(self,
                 occ_fraction_degrade: float = OCC_FRACTION_DEGRADE,
                 occ_fraction_stop: float = OCC_FRACTION_STOP,
                 lane_dev_degrade_m: float = LANE_DEV_DEGRADE_M,
                 lane_dev_stop_m: float = LANE_DEV_STOP_M,
                 stale_snapshot_s: float = STALE_SNAPSHOT_S,
                 max_speed: float = 15.0,
                 min_risk_speed: float = 2.0,
                 corridor_open_floor_frac: float = 0.55,
                 road_lost_degrade_s: float = ROAD_LOST_DEGRADE_S,
                 road_lost_stop_s: float = ROAD_LOST_STOP_S,
                 road_surface_gate: bool | None = None,
                 capture_geometry: bool = False):
        self.capture_geometry = bool(capture_geometry)
        self.occ_degrade = occ_fraction_degrade
        self.occ_stop = occ_fraction_stop
        self.lane_degrade_m = lane_dev_degrade_m
        self.lane_stop_m = lane_dev_stop_m
        self.stale_s = stale_snapshot_s
        # Staleness is a STATE, not just a per-tick bool: see
        # STALE_ESCALATE_S / STALE_RELEASE_S.  ``_stale_since`` is the
        # wall/``now_s`` instant the current stale stretch started;
        # ``_fresh_since`` is the first fresh tick of the release window.
        self._stale_since: float | None = None
        self._fresh_since: float | None = None
        self._stale_stop = False
        self.max_speed = float(max_speed)
        self.min_risk_speed = float(min_risk_speed)
        # When the forward corridor is verified OPEN, roadside clutter
        # only eases the target to this fraction of cruise (never the
        # minimal-risk creep); a closed corridor still creeps/stops.
        self.corridor_open_floor = float(corridor_open_floor_frac)
        self.road_lost_degrade_s = float(road_lost_degrade_s)
        self.road_lost_stop_s = float(road_lost_stop_s)
        # ``None`` follows the module switch; tests pin it explicitly.
        # ``None`` follows the module switch; tests pin it explicitly.
        self.body_coverage_gate = bool(BODY_COVERAGE_GATE_ENABLED)
        self.road_surface_gate = (
            bool(ROAD_SURFACE_GATE_ENABLED) if road_surface_gate is None
            else bool(road_surface_gate))
        # When the perceived road surface last stopped reading ON (see the
        # module constants).  ``None`` means it is ON this tick; the clock
        # is the wall/``now_s`` clock the PATH_HOLD phases already use, so
        # tests can drive it deterministically.
        self._road_lost_since: float | None = None
        # When the band last started saying ON, for the recovery
        # confirm window (see road_loss_timer).
        self._road_last_on_s: float | None = None
        # Last loss value actually READ, published (with checked=False)
        # on frames the band could not be read at all.
        self._road_lost_last: float = 0.0
        # Body-coverage clock (P1-3), ACCUMULATED rather than derived from
        # "now - first_seen": ``unknown`` must PAUSE it, and a wall-clock
        # difference keeps growing while the car is blind.  ``last_t`` is
        # the reference instant; ``accum_s`` only grows on off_road ticks.
        self._body_cov_accum_s: float = 0.0
        self._body_cov_last_t: float | None = None
        self._body_cov_last: dict = {}
        self._road_off_pending = False
        self.road_recover_confirm_s = ROAD_RECOVER_CONFIRM_S
        # Bounded PATH_HOLD state (plan phase B): the last verified
        # trajectory, re-servable inside its hold window when a tick
        # loses the path.  Replaced wholesale by every fresh verified
        # offer; cleared when it expires or fails a current-scene check.
        self.path_hold = PathHold()

    # ------------------------------------------------------------------
    def offer_verified_path(self, path, heading: float,
                            target_speed: float, *,
                            now_s: float | None = None,
                            strict: bool = False) -> bool:
        """Cache a drivable, freshly-verified trajectory for bounded reuse.

        Callers must offer ONLY perception-derived paths that just passed
        this monitor's checks on fresh sensors (never map/rule fallbacks
        and never stale-sensor ticks) - the hold replays exactly that
        evidence, never a lateral reference the iron rule forbids.
        """
        return self.path_hold.offer(
            path, float(heading), float(target_speed),
            now_s=(time.time() if now_s is None else float(now_s)),
            strict=strict)

    def _serve_hold(self, scene, now_s: float, *, refuse_out: list | None = None,
                    observation_age_s: float | None = None,
                    travelled_since_obs_m: float | None = None):
        """Re-check the held path against the CURRENT scene, then serve.

        The held trajectory was verified when it was offered; the world
        has moved on, so every check that does not need the (missing)
        planner output is re-run before it may be driven again: the
        current body must not cross a boundary, the held path must not
        now cross a detected boundary, and the occupancy grid must not
        have gone blocked along it.  Returns
        ``(held_path, age_s, phase, target_speed)`` or None.

        ``refuse_out`` (diagnostics only, optional): the refusal reason.
        ``observation_age_s`` / ``travelled_since_obs_m`` feed the T09
        observation window when ``HOLD_OBS_WINDOW`` is on.
        """
        def _no(reason: str):
            if refuse_out is not None:
                refuse_out.append(reason)
            return None

        req = self.path_hold.request(
            np.asarray(scene.pos[:2], dtype=float), now_s,
            refuse_out=refuse_out, observation_age_s=observation_age_s,
            travelled_since_obs_m=travelled_since_obs_m)
        if req is None:
            return None
        held, age, phase = req
        half_len = HALF_LENGTH_M + BODY_CROSS_MARGIN_M
        half_width = HALF_WIDTH_M + BODY_CROSS_MARGIN_M
        if body_pose_crosses_lane(scene, scene.pos, float(scene.heading),
                                  half_len=half_len, half_width=half_width):
            return _no("current body crosses a boundary")
        if body_lane_cross_dist_m(scene, held.path, half_len=half_len,
                                  half_width=half_width) > 0.0:
            return _no("held path now crosses a boundary")
        if self._path_occupied_fraction(scene, held.path) >= self.occ_stop:
            return _no("held path now blocked (occupancy)")
        cap = (min(held.target_speed, self.max_speed) if phase == "grace"
               else min(held.target_speed, self.min_risk_speed))
        return held.path, age, phase, max(0.0, cap)

    # ------------------------------------------------------------------
    def _path_occupied_fraction(self, scene, path) -> float:
        if scene.grid is None or path is None or len(path) < 2:
            return 0.0
        path = np.asarray(path, dtype=float)[:, :2]
        pos = np.asarray(scene.pos[:2], dtype=float)
        extent = float(getattr(scene.grid, "extent", 0.0) or 0.0)
        bad = 0
        total = 0
        for x, y in path:
            d = math.hypot(x - pos[0], y - pos[1])
            if d < 2.5:
                continue
            # Beyond the sensor/FOV horizon the world is *unknown*, not
            # blocked. A long nav-route reference must not read as if it
            # were driving through a wall out of sensor range; the forward
            # corridor check owns the "wall ahead" verdict.
            if extent > 0.0 and d > extent:
                continue
            total += 1
            cell = scene.grid.world_to_cell(x, y)
            if cell is None:
                continue
            if scene.grid.obstacle[cell] > 0:
                bad += 1
        return (bad / total) if total else 0.0

    @staticmethod
    def _lane_reference(scene):
        """The lateral lane reference for this tick.

        Delegates to the single lateral-reference policy
        (``planning.lateral_ref``): perception first, the nav route only
        as the documented legacy fallback, and nothing at all in a strict
        scene with no sensor lane - so the caller fails closed instead of
        measuring against the map centre line.
        """
        return lateral_reference(scene)

    def _lane_deviation(self, scene, path) -> tuple[float | None, str]:
        """(median lateral distance from the lane ref, ref source).

        ``None`` when there is nothing to measure against: no reference,
        no path, or no projectable samples.  It used to return 0.0 in all
        three cases, which is indistinguishable from "the path lies
        exactly on the reference" - the same "missing value read as a
        healthy number" failure the review handoff calls out.  Callers
        must treat ``None`` as unmeasured (the strict gate already stops
        the car on ``REF_NONE``), never as "aligned".
        """
        ref, src = self._lane_reference(scene)
        if ref is None or path is None or len(path) < 2:
            return None, src
        path = np.asarray(path, dtype=float)[:, :2]
        pos = np.asarray(scene.pos[:2], dtype=float)
        d0 = np.linalg.norm(path - pos, axis=1)
        near = path[d0 <= 25.0]
        if len(near) < 2:
            near = path[: min(4, len(path))]
        offs = polyline_point_distances(near, ref)
        if not len(offs):
            return None, src
        return float(np.median(offs)), src

    # ------------------------------------------------------------------
    def evaluate(self, scene, path, closed_loop_steer: float = 0.0,
                 snapshot_age_s: float = 0.0, planner_age_s: float = 0.0,
                 now_s: float | None = None,
                 ego_speed_mps: float | None = None,
                 observation_age_s: float | None = None,
                 travelled_since_obs_m: float | None = None) -> SafetyVerdict:
        """Arbitrate one tick.

        ``scene`` is a ``planning.Scene`` (occupancy grid + route/lane).
        ``path`` is the planner-chosen trajectory (or None when none).
        ``snapshot_age_s`` / ``planner_age_s`` are freshness of the
        sensors and the planning output.  ``now_s`` pins the clock for
        the bounded PATH_HOLD phases (tests pass an explicit value; live
        callers use the wall clock).  ``ego_speed_mps`` feeds the
        obstacle TTC model (closing speed is relative to the ego).
        ``observation_age_s`` / ``travelled_since_obs_m`` are the T09
        observation-contract inputs for the bounded PATH_HOLD: they are
        only consulted when ``HOLD_OBS_WINDOW`` is on, and a missing value
        refuses the hold instead of being guessed.

        The obstacle risk layer is applied LAST, on whatever verdict the
        core arbitration produced: a degraded branch (scattered clutter,
        a served path hold) may still be driving toward a confirmed
        closing obstacle, and an early return must not skip that check.
        Only a verdict that is already ``minimal_risk`` has nothing left
        to cap.
        """
        v = self._evaluate_core(scene, path, closed_loop_steer,
                                snapshot_age_s, planner_age_s, now_s,
                                ego_speed_mps,
                                observation_age_s=observation_age_s,
                                travelled_since_obs_m=travelled_since_obs_m)
        risk_path = v.held_path if v.path_hold_active else path
        v.rules_evaluated.append("obstacle_risk")
        # Keep the legacy stationary risk estimate for callers without
        # speed; missing speed never authorizes the corridor escape hatch.
        risk_speed = 0.0 if ego_speed_mps is None else float(ego_speed_mps)
        v = self._apply_obstacle_risk(v, scene, risk_path, risk_speed)
        return self._finish(v)

    def _apply_obstacle_risk(self, v: SafetyVerdict, scene, path,
                             ego_speed_mps: float) -> SafetyVerdict:
        """Grade tracked obstacles and fold the result into ``v``.

        The occupancy grid says WHERE obstacles are; tracked objects
        carry the velocity it cannot, so each is graded (hard collision /
        braking / roadside / unknown) and a stopping-distance speed cap
        is derived from the closing motion.  Roadside clutter and
        unconfirmed specks cap nothing, and the contact band does not
        wait for confirmation (plan phases C3/C4).
        """
        tracks = getattr(getattr(scene, "perception_snapshot", None),
                         "tracks", None) or []
        risk = assess_obstacles(
            tracks, scene.pos, float(scene.heading), float(ego_speed_mps),
            corridor_half_m=EASE_CORRIDOR_HALF_WIDTH_M,
            path=(path if path is not None and len(path) >= 2 else None),
            # The fused occupancy corroborates a contact-band return: two
            # sources disagreeing at contact distance must not park the car
            # on the weaker one alone.
            grid=getattr(scene, "grid", None))
        if risk.items:
            v.risk_kind = str(risk.kind)
            v.min_ttc_s = risk.min_ttc_s
            v.risk_stop = bool(risk.stop)
            v.risk_n_braking = int(risk.n_braking)
            v.risk_n_roadside = int(risk.n_roadside)
            v.risk_n_unknown = int(risk.n_unknown)
            v.risk_closest_m = (None if not math.isfinite(risk.closest_m)
                                else float(risk.closest_m))
            if risk.n_braking > 0:
                # Stage 23B forensics.  Both values are DERIVED from the
                # verdict above; nothing downstream of this block reads them,
                # so the grading, the cap and the stop decision are the same
                # with or without it (prereg F-V).
                v.threat_closest_m = threat_closest_m(risk)
                v.risk_debug = risk_debug_rows(
                    risk, tracks, scene.pos, float(scene.heading),
                    corridor_half_m=EASE_CORRIDOR_HALF_WIDTH_M,
                    grid=getattr(scene, "grid", None))
        if v.level == "minimal_risk":
            return v
        if risk.stop:
            v.level = "minimal_risk"
            v.reason = "obstacle contact risk"
            v.target_speed = 0.0
            v.effective_rule = "obstacle_risk"
            return v
        if math.isfinite(risk.target_speed_cap):
            cap = float(risk.target_speed_cap)
            if cap < v.target_speed:
                v.target_speed = cap
                v.effective_rule = "obstacle_risk"
                v.reason = "obstacle stopping distance"
            if v.target_speed <= 0.0 and v.level == "safe":
                v.level = "degraded"
        return v

    def _corridor_feasibility(self, scene, *, ego_speed_mps=None,
                              closest_obs_m=None, bev_age_s=None):
        """Use explicit current-tick inputs, or keep UNKNOWN closed.

        Production Scene has no speed_mps/closest_obs_m/bev_age_s fields.
        The caller owns those measurements; absent values are not zero
        speed or fresh evidence.
        """
        from beamng_autopilot.planning.corridor_feasibility import (
            CorridorFeasibility,
            corridor_feasibility,
        )
        res = CorridorFeasibility(evidence={"source": "bev"})
        values = {}
        for name, value in (("ego_speed_mps", ego_speed_mps),
                            ("closest_obs_m", closest_obs_m),
                            ("age_s", bev_age_s)):
            try:
                number = float(value)
            except (TypeError, ValueError):
                res.reason = f"{name} missing or unreadable"
                return res
            if not math.isfinite(number) or number < 0.0:
                res.reason = f"{name} invalid"
                return res
            values[name] = number
        res.evidence.update(values)
        closest = values["closest_obs_m"]
        if closest >= CLOSEST_NO_OBSTACLE_SENTINEL:
            closest = None
        try:
            return corridor_feasibility(
                scene, ego_speed_mps=values["ego_speed_mps"],
                required_distance_m=closest, evidence=res.evidence)
        except Exception as exc:
            res.reason = f"feasibility failed: {exc}"
            return res

    @staticmethod
    def _cap_verdict(v: "SafetyVerdict", cap: float, reason: str,
                     *, level: str = "degraded", rule: str | None = None):
        """Accumulate a soft limit without relaxing an earlier verdict."""
        if v.level == "minimal_risk":
            return
        cap = min(v.target_speed, float(cap))
        if cap < v.target_speed or (v.level == "safe" and level == "degraded"):
            v.reason = reason
            v.effective_rule = rule or rule_for_reason(reason)
        v.target_speed = cap
        if level == "degraded":
            v.level = "degraded"

    def _advance_stale_clock(self, stale_now: bool,
                             now_s: float | None) -> float:
        """Advance the sustained-staleness state; return the stale age.

        A stale FRAME is capped on every tick; a stale STRETCH must stop
        the car.  The stop is held until ``STALE_RELEASE_S`` of fresh
        evaluations has accrued, so one fresh frame cannot release it.
        """
        now = time.time() if now_s is None else float(now_s)
        if stale_now:
            self._fresh_since = None
            if self._stale_since is None:
                self._stale_since = now
            stale_for = max(0.0, now - float(self._stale_since))
            if stale_for >= STALE_ESCALATE_S:
                self._stale_stop = True
            return stale_for
        self._stale_since = None
        if self._stale_stop:
            if self._fresh_since is None:
                self._fresh_since = now
            if now - float(self._fresh_since) >= STALE_RELEASE_S:
                self._stale_stop = False
                self._fresh_since = None
        return 0.0

    def _apply_stale_verdict(self, v: "SafetyVerdict", stale_sensor: bool,
                             stale_planner: bool, now_s: float | None):
        """Cap one stale tick; return a stop once staleness is sustained.

        The caller must run the road-surface and body-coverage evidence
        updates BEFORE returning this stop: a stale read still has to
        interrupt the ON-confirmation timer (``fresh=False``), and the
        release-debounce fresh ticks have to publish their real readings
        instead of the constructor defaults (2026-12-11).
        """
        stale_now = bool(stale_sensor or stale_planner)
        stale_for_s = self._advance_stale_clock(stale_now, now_s)
        v.stale_for_s = float(stale_for_s)
        v.stale_stop = bool(self._stale_stop)
        v.rules_evaluated.append("stale_sensor_planner")
        if stale_now:
            self._cap_verdict(
                v, self.min_risk_speed * 2.0,
                f"stale {'sensor' if stale_sensor else 'planner'}")
        if not self._stale_stop:
            return None
        if stale_now:
            v.reason = (f"stale {'sensor' if stale_sensor else 'planner'} "
                        f"sustained {stale_for_s:.1f}s")
        else:
            v.reason = "stale hold (release debounce)"
        v.level = "minimal_risk"
        v.effective_rule = "stale_sensor_planner"
        v.target_speed = 0.0
        return self._finish(v)

    def _finish(self, v: "SafetyVerdict") -> "SafetyVerdict":
        """Publish explicit coverage and the actual winning rule."""
        fired = v.effective_rule or rule_for_reason(v.reason)
        oc = arbitration_outcome(fired, evaluated=v.rules_evaluated,
                                 level=v.level)
        v.effective_rule = oc["effective"]
        v.rules_evaluated = oc["evaluated"]
        v.rules_unevaluated = oc["unevaluated"]
        v.masked_hard_rules = oc["masked_hard"]
        return v

    def _road_surface_gate(self, scene, now_s: float | None, *,
                           fresh: bool = True) -> tuple[str, float, bool]:
        """Return raw road state, loss duration, and fresh-read coverage.

        Missing/stale grids freeze the published loss value, but interrupt
        an ON confirmation.  When evidence resumes, elapsed loss is still
        measured from its original start, not from a fabricated recovery.
        """
        grid = getattr(scene, "grid", None)
        now = time.time() if now_s is None else float(now_s)
        if grid is None or not fresh:
            self._road_last_on_s = None
            return ROAD_SURFACE_UNKNOWN, float(self._road_lost_last), False
        try:
            state, _bands = perceived_road_state(grid, HALF_WIDTH_M)
        except Exception:
            state = ROAD_SURFACE_UNKNOWN
        (self._road_lost_since, self._road_last_on_s,
         lost_s) = road_loss_timer(
             state, now, self._road_lost_since, self._road_last_on_s,
             confirm_s=self.road_recover_confirm_s)
        if state == ROAD_SURFACE_OFF:
            self._road_off_pending = True
        elif state == ROAD_SURFACE_ON and self._road_lost_since is None:
            self._road_off_pending = False
        self._road_lost_last = lost_s
        return state, lost_s, True

    def _body_coverage_gate(self, scene, now_s: float | None, *,
                            fresh: bool = True) -> tuple[str, float, bool]:
        """Body-on-pavement coverage from the drivable mask (P1-3).

        Returns ``(status, low_s, checked)``.  ``low_s`` is how long the
        footprint has been OBSERVED and mostly not drivable; ``unknown``
        pauses that clock (no evidence neither confirms nor clears it) and
        a stale read pauses it too, so a blind stretch is recorded but does
        not by itself stop the car - the road-surface gate owns that case.

        ``unknown`` is also the answer whenever the sensors observed too
        little of the footprint (``observed_frac``).  With the ring's front
        camera the nearest visible ground is ~2.4 m ahead of the ego
        centre, so the body rectangle is mostly blind and the few cells it
        does stamp are the fringe of the blind zone, where the road mask
        reads "not road" - a verdict taken from those cells called a car on
        open pavement ``off_road``.  ``BODY_COV_MIN_OBS_FRAC`` refuses that
        sample; the measured ``observed_frac`` is published either way.
        """
        from beamng_autopilot.occupancy import body_drivable_coverage

        now = time.time() if now_s is None else float(now_s)
        grid = getattr(scene, "grid", None)
        if grid is None or not fresh:
            return ("", float(self._body_cov_last.get("low_s", 0.0)), False)
        try:
            rep = body_drivable_coverage(
                grid, scene.pos, float(scene.heading),
                HALF_LENGTH_M, HALF_WIDTH_M)
        except Exception:
            return ("", float(self._body_cov_last.get("low_s", 0.0)), False)
        status = str(rep.get("status", ""))
        prev_t = self._body_cov_last_t
        dt = (0.0 if prev_t is None
              else min(float(BODY_COV_MAX_STEP_S), max(0.0,
                                                        now - float(prev_t))))
        if status == "on_road":
            self._body_cov_accum_s = 0.0
        elif status == "off_road":
            self._body_cov_accum_s += dt
        # ``unknown``: accumulate nothing, but move the reference instant so
        # the blind time is not charged to the next off_road stretch.
        self._body_cov_last_t = now
        low_s = float(self._body_cov_accum_s)
        self._body_cov_last = {"status": status, "low_s": low_s, **rep}
        return (status, low_s, True)

    def _record_body_coverage(self, v, scene, now_s, stale_sensor):
        body_status, body_low_s, body_checked = self._body_coverage_gate(
            scene, now_s, fresh=not stale_sensor)
        _bc = dict(self._body_cov_last)
        v.body_cov_status = body_status
        v.body_cov_frac = _bc.get("coverage")
        v.body_cov_observed = int(_bc.get("observed_cells", 0) or 0)
        v.body_cov_footprint = int(_bc.get("footprint_cells", 0) or 0)
        v.body_cov_observed_frac = _bc.get("observed_frac")
        v.body_cov_low_s = round(float(body_low_s), 2)
        v.body_cov_checked = bool(body_checked)
        return body_status, body_low_s


    def _capture_assessment(self, v, scene, path, served) -> None:
        _capture_t0 = time.perf_counter()
        try:
            from .geometry_probe import capture_safety_assessment
            v.assessment_geometry = capture_safety_assessment(
                scene, path, half_len=HALF_LENGTH_M + BODY_CROSS_MARGIN_M,
                half_width=HALF_WIDTH_M + BODY_CROSS_MARGIN_M,
                max_cross_m=0.05, path_source="held" if served is not None else "input",
                checks={key: getattr(v, key) for key in
                        ("body_cross_current", "body_cross_planned",
                         "first_crossing_distance_m", "crossing_path_index",
                         "crossing_boundary_side")})
        except Exception as exc:
            v.assessment_geometry = {"error": str(exc)}
        finally:
            v.assessment_geometry_ms = 1000.0 * (time.perf_counter() - _capture_t0)


    def _evaluate_core(self, scene, path, closed_loop_steer: float = 0.0,
                       snapshot_age_s: float = 0.0,
                       planner_age_s: float = 0.0,
                       now_s: float | None = None,
                       ego_speed_mps: float | None = None,
                       observation_age_s: float | None = None,
                       travelled_since_obs_m: float | None = None) -> SafetyVerdict:
        """Evaluate hard checks even after a soft limit has fired."""
        closed_loop_steer = float(closed_loop_steer)
        freshness = _perception_freshness(scene, snapshot_age_s)
        # ``sensor_age`` stays the honest max over every modality for
        # telemetry; the stale decision separates three different things:
        # the live modalities, the reusable range, and the composite
        # pipeline latency (see the constants above).
        sensor_age = float(freshness["max_s"])
        stale_sensor, stale_planner = _stale_flags(
            freshness, snapshot_age_s, planner_age_s, self.stale_s)
        snapshot = getattr(scene, "perception_snapshot", None)
        range_fault = (getattr(scene, "strict_perception", False)
                       and "range" in (getattr(snapshot, "errors", None) or {}))
        stale_sensor = bool(stale_sensor or range_fault)
        served = None
        _hold_refuse: list = []
        if (path is None or len(path) < 2) and not stale_sensor and not stale_planner:
            served = self._serve_hold(
                scene, time.time() if now_s is None else float(now_s),
                refuse_out=_hold_refuse,
                observation_age_s=observation_age_s,
                travelled_since_obs_m=travelled_since_obs_m)
            if served is not None:
                path = served[0]
        path_occ = self._path_occupied_fraction(scene, path)
        lane_dev, lane_ref_src = self._lane_deviation(scene, path)
        body_cross, cross_idx, cross_side = body_lane_cross_detail_m(
            scene, path,
            half_len=HALF_LENGTH_M + BODY_CROSS_MARGIN_M,
            half_width=HALF_WIDTH_M + BODY_CROSS_MARGIN_M)
        body_now_cross = body_pose_crosses_lane(
            scene, scene.pos, float(scene.heading),
            half_len=HALF_LENGTH_M + BODY_CROSS_MARGIN_M,
            half_width=HALF_WIDTH_M + BODY_CROSS_MARGIN_M)

        closest = 999.0
        if scene.grid is not None and path is not None and len(path) > 1:
            # nearest corridor-intruding obstacle AHEAD of the ego, not
            # any cell near the path (roadside clutter must not creep
            # the target speed - run 2026-08-27)
            pos = np.asarray(scene.pos[:2], dtype=float)
            path = np.asarray(path, dtype=float)[:, :2]
            rr, cc = np.nonzero(scene.grid.obstacle)
            if len(rr):
                # vectorised: grid cell -> world (same formula as the old
                # per-cell Python loop, but one numpy pass)
                ch = math.cos(getattr(scene.grid, "heading",
                                      scene.heading))
                sh = math.sin(getattr(scene.grid, "heading",
                                      scene.heading))
                ex = scene.grid.max_x - (rr + 0.5) * scene.grid.res
                ey = scene.grid.max_y - (cc + 0.5) * scene.grid.res
                wx = scene.grid.origin[0] + ex * ch - ey * sh
                wy = scene.grid.origin[1] + ex * sh + ey * ch
                occ_pts = np.stack([wx, wy], axis=1)
                _ahead = _corridor_ahead_distance(
                    occ_pts, path, EASE_CORRIDOR_HALF_WIDTH_M,
                    EASE_AHEAD_MIN_M)
                if _ahead is not None:
                    closest = _ahead

        v = SafetyVerdict(
            level="safe", reason="", target_speed=self.max_speed,
            path_occupied_frac=path_occ, lane_dev_m=lane_dev,
            closest_obs_m=closest, stale_sensor=stale_sensor,
            stale_planner=stale_planner,
            sensor_age_s=sensor_age,
            head_age_s=freshness["head_age_s"],
            bev_age_s=freshness["bev_age_s"],
            lane_age_s=freshness["lane_age_s"],
            range_age_s=freshness["range_age_s"])
        v.lane_ref_src = lane_ref_src
        v.hold_refuse_reason = (_hold_refuse[0] if _hold_refuse else "")
        # Structured boundary diagnostics ride EVERY verdict (plan C1):
        # the current-pose and planned-sweep crossings are separate
        # events, and the planned one reports where on the path it
        # happens instead of only "crossed".
        v.body_cross_current = bool(body_now_cross)
        v.body_cross_planned = bool(body_cross > 0.0)
        if body_cross > 0.0:
            v.first_crossing_distance_m = float(body_cross)
            v.crossing_path_index = int(cross_idx)
            v.crossing_boundary_side = str(cross_side)
        if self.capture_geometry:
            self._capture_assessment(v, scene, path, served)

        _stale_v = self._apply_stale_verdict(
            v, stale_sensor, stale_planner, now_s)

        v.rules_evaluated.append("path_hold")
        if served is not None:
            held_path, hold_age, hold_phase, hold_cap = served
            self._cap_verdict(v, hold_cap, f"path hold ({hold_phase})")
            v.path_hold_active = True
            v.path_hold_age_s = float(hold_age)
            v.path_hold_phase = str(hold_phase)
            v.held_path = held_path

        # Road evidence belongs to the tick, not to whether a candidate
        # exists.  An unavailable/stale read cannot confirm recovery.
        road_state, road_lost_s, road_checked = self._road_surface_gate(
            scene, now_s, fresh=not stale_sensor)
        v.road_surface = road_state
        v.road_lost_s = road_lost_s
        v.road_checked = road_checked

        # Body-on-pavement coverage (P1-3): measured every tick (so the
        # A/B has the number), acted on only under its switch.
        body_status, body_low_s = self._record_body_coverage(v, scene, now_s, stale_sensor)
        v.rules_evaluated.append("range_unavailable")
        if range_fault:
            # One failed request is sufficient. Neither stale debounce nor
            # a held path can establish that the last obstacle has gone.
            v.level = "minimal_risk"
            v.reason = "range unavailable"
            v.effective_rule = "range_unavailable"
            v.target_speed = 0.0
            return self._finish(v)
        if _stale_v is not None:
            return _stale_v

        v.rules_evaluated.append("no_drivable_path")
        if path is None or len(path) < 2:
            v.level = "minimal_risk"
            v.reason = "no drivable path"
            v.effective_rule = "no_drivable_path"
            v.target_speed = 0.0
            return self._finish(v)

        # A fresh, revalidated hold is the existing bounded exception to
        # a missing current lane.  It still passes every hard check below.
        v.rules_evaluated.append("perception_lane_unavailable")
        if lane_ref_src == REF_NONE \
                and getattr(scene, "strict_perception", False) \
                and not v.path_hold_active:
            v.level = "minimal_risk"
            v.reason = "perception lane unavailable"
            v.effective_rule = "perception_lane_unavailable"
            v.target_speed = 0.0
            return self._finish(v)

        v.rules_evaluated.append("road_surface")
        road_pending = (road_state != ROAD_SURFACE_ON
                        or self._road_lost_since is not None)
        if self.road_surface_gate and road_pending:
            if road_lost_s >= self.road_lost_stop_s:
                v.level = "minimal_risk"
                v.reason = "perceived road surface lost"
                v.effective_rule = "road_surface"
                v.target_speed = 0.0
                return self._finish(v)
            if self._road_off_pending \
                    or road_lost_s >= self.road_lost_degrade_s:
                self._cap_verdict(
                    v, self.min_risk_speed,
                    "off perceived road surface" if self._road_off_pending
                    else "perceived road surface lost")

        # Preserve the reason of an already expired road-loss timer.
        # Neither its grace period nor a held path certifies the road.
        if getattr(scene, "strict_perception", False):
            surface = path_surface_evidence(scene.grid, path, scene.pos)
            if surface["state"] != "on_road":
                v.level = "minimal_risk"
                v.reason = "path surface " + surface["state"]
                v.effective_rule = "road_surface"
                v.target_speed = 0.0
                return self._finish(v)

        # --- body coverage (P1-3) ---------------------------------------
        v.rules_evaluated.append("body_off_pavement")
        if self.body_coverage_gate and body_status == "off_road":
            if body_low_s >= float(BODY_COV_STOP_S):
                v.level = "minimal_risk"
                v.reason = "car body observed off the pavement"
                v.effective_rule = "body_off_pavement"
                v.target_speed = 0.0
                return self._finish(v)
            if body_low_s >= float(BODY_COV_DEGRADE_S):
                self._cap_verdict(
                    v, float(BODY_COV_CREEP_MPS),
                    "car body observed off the pavement (creep)",
                    rule="body_off_pavement")

        # --- occupancy --------------------------------------------------
        corridor_open = False
        if scene.grid is not None:
            if CORRIDOR_FEASIBILITY_GATE:
                # P2.1 answers the question the escape hatch actually
                # asks.  Default OFF: the numbers are kinematics, and
                # P2.2 has not calibrated them yet.
                _feas = self._corridor_feasibility(
                    scene, ego_speed_mps=ego_speed_mps,
                    closest_obs_m=closest, bev_age_s=freshness["bev_age_s"])
                corridor_open = _feas.feasible
                v.corridor_state = _feas.state
                v.corridor_reason = _feas.reason
                v.corridor_evidence = _feas.as_dict()
            else:
                from beamng_autopilot.planning import corridor_free_band
                try:
                    corridor_open = corridor_free_band(scene)
                except Exception:
                    corridor_open = False
                v.corridor_state = ("feasible" if corridor_open
                                    else "infeasible")
                v.corridor_reason = (
                    "legacy corridor boolean; structured feasibility disabled")
                v.corridor_evidence = {"method": "legacy_bool", "enabled": False}
        else:
            # No grid: the old gate returned True here, i.e. the scene it
            # could not read at all was the one that authorised cruise.
            v.corridor_state = "unknown"
        v.corridor_open = corridor_open
        v.rules_evaluated.append("path_blocked")
        if ((path_occ >= self.occ_stop and not corridor_open)
                or (getattr(scene, "strict_perception", False)
                    and near_path_obstructed(scene.grid, path, scene.pos, scene.heading))):
            v.level = "minimal_risk"
            v.reason = "path blocked by obstacle"
            v.effective_rule = "path_blocked"
            v.target_speed = 0.0
            return self._finish(v)
        v.rules_evaluated.append("scattered_obstacle")
        if path_occ >= self.occ_degrade and corridor_open:
            self._cap_verdict(v, self.max_speed * self.corridor_open_floor,
                              "scattered obstacle")
        v.rules_evaluated.append("path_grazes")
        if path_occ >= self.occ_degrade and not corridor_open:
            self._cap_verdict(v, self.min_risk_speed * 2.5,
                              "path grazes obstacle")

        # Keep the existing positive, sensor-derived convergence exception;
        # neither stale evidence nor a soft road/obstacle cap can authorize it.
        v.rules_evaluated.append("lane_boundary_recovery")
        fresh = _fresh_perception(lane_ref_src, stale_sensor, stale_planner)
        recovery = bool(
            body_now_cross and fresh
            and body_lane_cross_recovery(
                scene, path,
                half_len=HALF_LENGTH_M + BODY_CROSS_MARGIN_M,
                half_width=HALF_WIDTH_M + BODY_CROSS_MARGIN_M))
        if recovery:
            self._cap_verdict(v, self.min_risk_speed * 0.5,
                              "lane boundary recovery")
        v.rules_evaluated.append("planned_boundary_crossing")
        far_crossing = bool(not body_now_cross and
                            body_cross >= config.FSD_PLANNED_CROSS_HARD_M)
        v.rules_evaluated.append("stationary_recentre")
        stationary_recentre = _stationary_recentre_applies(
            body_now_cross, body_cross, ego_speed_mps, fresh)
        # Both booleans are decided BEFORE either cap runs: arbitration must
        # not depend on which branch executed first.  ``far_crossing`` used
        # to cap to ``min(4.0, ego)`` and eat the designed creep, inverting
        # monotonicity (a 2.5 m crossing moved, a 5.0 m one sat at zero).
        if far_crossing and not stationary_recentre:
            self._cap_verdict(
                v, _planned_crossing_cap(self.min_risk_speed, ego_speed_mps,
                                         allow_creep=fresh),
                "planned boundary crossing ahead")
        if stationary_recentre:
            self._cap_verdict(v, self.min_risk_speed * 0.5,
                              "stationary recentre creep")
        v.rules_evaluated.append("body_crosses_boundary")
        if (body_now_cross or body_cross > 0.0) and not recovery and not far_crossing                 and not stationary_recentre:
            v.level = "minimal_risk"
            v.reason = ("current vehicle body crosses lane boundary"
                        if body_now_cross
                        else "planned vehicle body crosses lane boundary")
            v.effective_rule = "body_crosses_boundary"
            v.target_speed = 0.0
            return self._finish(v)
        v.rules_evaluated.append("path_off_lane")
        if lane_dev is not None and lane_dev >= self.lane_stop_m:
            v.level = "minimal_risk"
            v.reason = "path off-lane"
            v.effective_rule = "path_off_lane"
            v.target_speed = 0.0
            return self._finish(v)
        v.rules_evaluated.append("path_near_lane_edge")
        if lane_dev is not None and lane_dev >= self.lane_degrade_m:
            self._cap_verdict(v, self.min_risk_speed * 3.0,
                              "path near lane edge")

        # --- obstacle approach speed ------------------------------------
        # A corridor-intruding obstacle AHEAD of the ego eases speed; a
        # genuinely closed forward corridor (real blockage) is what
        # degrades/stops.  Roadside walls/trees beside the lane are lane
        # bounds and never touch this band (they used to pin the car to
        # the 2 m/s creep on every tree-lined road - run 2026-08-27).
        v.rules_evaluated.append("obstacle_very_close")
        if closest < 8.0:
            # ease speed as the closest obstacle closes in (brake band)
            k = max(0.0, 1.0 - (8.0 - closest) / 6.0)
            eased = self.max_speed * k
            if corridor_open:
                # Roadside objects are lane bounds: ease, but never
                # crawl.  The planner verified a free band exists, so
                # dense intersection LiDAR must not drop the target to
                # the 2 m/s creep and stall the car (fsd opt21 t=54-60:
                # v 5.3 -> 0.1 -> 3.0 with plan 6.0, junction clutter).
                eased = max(eased, self.max_speed * self.corridor_open_floor)
                # ... except in the last few metres before contact: the
                # open-corridor floor (3.3 m/s at cruise 6) kept the car
                # at full ease speed until it physically brushed a
                # guardrail box at closest 1.2 m (two contact-and-relaunch
                # stalls, east_coast 2026-09-19).  Inside the contact band
                # the proximity ease wins, floored at the minimal-risk
                # speed so the car keeps rolling instead of stalling.
                if closest < 3.0:
                    eased = max(min(eased, self.max_speed * k),
                                self.min_risk_speed)
            else:
                # Real forward blockage: keep the creep / stop reserve.
                eased = max(eased, self.min_risk_speed)
            self._cap_verdict(
                v, eased, "obstacle very close",
                level="degraded" if not corridor_open and eased < 1.0
                else "safe", rule="obstacle_very_close")
        return self._finish(v)
