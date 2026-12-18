"""FSD live-driving session: FSDStack planning -> safety -> control.

Library core of the FSD drive, extracted from ``scripts/m5_fsd_drive.py``
(which stays as the thin argparse entry point): drive constants, pure
helpers and ``run(args)`` - the connection / warm-up / drive-loop /
telemetry flow driven by the parsed CLI arguments.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
import hashlib
import logging
import math
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

import cv2

from beamng_autopilot import config
from beamng_autopilot.connector import BeamNGConnector, angle_to_quat
from beamng_autopilot.control import gearbox
from beamng_autopilot.control.reverse_guard import ReverseGuard
from beamng_autopilot.control.reverse_maneuver import ReverseManeuver
from beamng_autopilot.control.pure_pursuit import PurePursuit
from beamng_autopilot.control.speed import (
    SpeedController, rate_limit_pedal,
)
from beamng_autopilot.control.blend import (
    SteeringBlendWeights, blend_steering,
)
from beamng_autopilot.control.drive_mode import (
    DriveModeClassifier,
)
from beamng_autopilot.control.steering import SteeringShaper
from beamng_autopilot.control.substep import ControlSubstep
from beamng_autopilot.drive.control import (
    _final_stop_controls, final_target_speed, open_loop_yaw_cap_mps,
)

logger = logging.getLogger(__name__)
from beamng_autopilot.drive.geometry import (
    _climb_clearance_ok, _path_curvature_ff, _path_errors_steer_frame,
    _path_radius_m, _ref_bearing, _snap_heading, _trim_backtrack,
)
from beamng_autopilot.drive.scene import (
    _save_probe_frame, _scenario_road_reference,
    scenario_extent_geometry, scenario_reference_exhausted,
)
from beamng_autopilot.drive.telemetry import (
    _checked_age, _perception_age_s, _sensor_snapshot_age,
    build_fsd_shadow_provenance, consumed_from_head_sched,
    substep_digest, vis_should_write, watchdog_verdict,
)
from beamng_autopilot.obstacle_risk import assess_obstacles
from beamng_autopilot import fsd_stack as fsd_stack_mod
from beamng_autopilot.fsd_stack import (
    FSDStack,
    OBJECT_KEEPALIVE_S,
    RANGE_KEEPALIVE_S,
    SCHED_KEEPALIVE_ENABLED,
)
from beamng_autopilot.fsd_realism import SRC_PAVED, SRC_SENSOR
from beamng_autopilot.lane import perception_curve_speed
from beamng_autopilot.neural.bc_runtime import (
    DEFAULT_BC_WEIGHTS, BCRuntime, steer_to_path,
)
from beamng_autopilot.rl.dqn_runtime import (
    DEFAULT_DQN_WEIGHTS, DQNRuntime, action_to_target,
)
from beamng_autopilot.neural.e2e_runtime import (
    DEFAULT_E2E_WEIGHTS, E2ERuntime,
)
from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import (
    ArbiterOutcome, ClearanceGuard, Scene, anchored_rule_ref,
    arbitrate_fsd_tick, body_pose_crosses_lane, local_route,
    strict_lane_unavailable, validate_learned_path,
)
from beamng_autopilot.planning.arbiter import (
    bearing_diff_deg, polyline_bearing,
)
from beamng_autopilot.planning.constraints import (
    NEAR_BODY_TRAVEL_M, _boundary_lateral, near_path_obstructed, path_surface_evidence,
)
from beamng_autopilot.vehicle_body import (
    HALF_LENGTH_M, HALF_WIDTH_M, body_pose_cross_depth_m,
    footprint_corners, forward_sweep_path,
)
from beamng_autopilot.planning.longitudinal import (
    LongitudinalPlanner, horizon_speed_cap,
)
from beamng_autopilot.planning.local_route import (
    map_lane_edges, local_route_with_flag, _project_arc, _route_turn_deg,
)
from beamng_autopilot.planning.speed_profile import\
    MIN_SPEED as _PROF_MIN_SPEED,\
    speed_profile_for_path as _spf_raw
from beamng_autopilot.recording import (
    FMAP_CHANNELS,
    ShadowFrame,
    ShadowRecorder,
)
from beamng_autopilot.roadnet import RoadNetwork
from beamng_autopilot.autopilot import nearest_route_point
from beamng_autopilot.planner import (
    LocalPlanner,
    contact_envelope_speed_mps,
    emergency_speed_limit_mps,
    emergency_stop_clearance_m,
    path_grid_clearance_m,
)
from beamng_autopilot.planner.obstacles import near_bumper_clearance_m
from beamng_autopilot.safety_monitor import SafetyMonitor, STALE_PIPELINE_S, STALE_RANGE_S
from beamng_autopilot.traffic import select_signal_rule
from beamng_autopilot.vision.heads import (
    LaneTopologyHead, ObjectHead, SemanticHead, TrafficSignalHead,
)
from beamng_autopilot.vision.heads.traffic import merge_signal_vision
from beamng_autopilot.watchdog import (
    arm as wd_arm,
    disarm as wd_disarm,
    heartbeat_receipt as wd_heartbeat,
)
from beamng_autopilot.vision.lanes import (
    PLC_ON_SENSOR_LANE,
    PaintedLineLateralCorrector,
    painted_line_correction_active,
    painted_line_direction,
    painted_line_lane_center,
    painted_line_markings,
    polyline_dir_at,
)

# Reverse guard: the car must never drive backwards under the FSD mode.
# A real factory stack has lane/gear protections - m5_autopilot does too
# (REVERSE_ENGAGE_S/REVERSE_HOLD_S/gear=D).  Without this the FSD drive
# reversed into walls after an impact ("dumb reversing" seen on probes).
REVERSE_THRESHOLD_MPS = -0.35
REVERSE_CLEAR_MPS = 0.2
# Reverse-escape throttle ramp (see the rm.active branch): base is the
# gentle graded-road value; on grass the ramp lifts it until the car
# actually rolls back.  Both bounded by the -0.4 m/s target brake and
# the rear-clearance stop.
REV_THR_BASE = 0.06
REV_THR_STEP = 0.05
REV_THR_MAX = 0.45
# Slope-creep assist: seconds of full throttle before a "stuck" car is
# allowed to reverse (a car stopped at the bottom of a dip facing uphill
# is not wedged - it needs torque, not a backward roll).
CLIMB_ASSIST_S = 3.5
# Traffic-light action: the traffic head emits a colour + confidence
# (pure perception, never a map/route prior).  A confident RED light
# stops the car at the line; below this confidence the colour is
# ignored (a dusky frame must not park the car).
SIGNAL_CONF_MIN = 0.6
# Game-side road-link signal snapshot poll rate (the same authoritative
# source the M5 rule autopilot uses; fused with the vision head via
# merge_signal_vision - the game is authoritative for the light STATE,
# vision fills the gaps.  Longitudinal only: lateral stays
# perception-only.)
SIGNAL_RULE_POLL_S = 1.5
# Real-time control loop: the sim runs continuously and the loop paces
# itself to ~REALTIME_CTRL_HZ, so the car never freezes between ticks
# (the old paused-step design moved 0.33 s then froze ~1.2 s - the
# stutter).  Each tick now drives with the previous control for at most
# ~0.5 s, so the stale-control window is the tick time itself (ticks are
# ~0.4-0.6 s after warm-up, vs the 5-10 m stale drift of fix44-51).
#
# BEAMNG_CTRL_HZ overrides the rate for an experiment run (2026-12-06,
# docs §8.53).  It is 2.0 unless set: with the asynchronous range switch
# on, a tick takes ~0.31 s, yet the command interval only fell from 0.53 s
# to 0.48 s because the loop still waited for the rest of the 0.5 s
# period.  The rate has to rise for the saved time to reach the
# controller.  A tick that overruns its period is not cut short - the loop
# simply does not wait - so a rate above what a tick can sustain gives no
# further gain.  A value that is not a positive number falls back to 2.0:
# both uses divide 1.0 by it.
def _ctrl_rate_hz() -> float:
    try:
        _v = float(os.environ.get("BEAMNG_CTRL_HZ", "2.0"))
    except (TypeError, ValueError):
        return 2.0
    return _v if _v > 0.0 else 2.0


REALTIME_CTRL_HZ = _ctrl_rate_hz()
# Control/perception decoupling (improvement plan phases A2/A4): the
# perception + planning tick keeps its natural cadence above, while the
# control command is re-issued at SUBSTEP_HZ in between from the last
# VERIFIED plan with a fresh pose/speed - a slow perception head delays
# the next plan, never the wheel.  ``BEAMNG_CONTROL_SUBSTEP=0`` disables
# it (rollback / A-B lever); the policy itself lives in
# ``control.substep.ControlSubstep``.
SUBSTEP_HZ = (float(config.FSD_CONTROL_SUBSTEP_HZ)
              if os.environ.get("BEAMNG_CONTROL_SUBSTEP", "1") != "0"
              else 0.0)
# Warm-up crawl: the first FSD ticks load YOLO and settle camera/LiDAR
# (observed 4-6 s); in real time the car would otherwise run open-loop
# during that.  Crawl until the object head is live, capped at WARMUP_S.
WARMUP_S = 8.0
# Lane-placement hold: the car stays BRAKED at spawn until the semantic
# head has placed it in its own lane (painted-line projection) or this
# deadline expires.  A start from the road-graph node sits ON the road
# centre line - driving unplaced rides the left line from metre one
# (town 2026-09-06, user-reported).  An unplaced run aborts instead.
PLACEMENT_HOLD_S = 30.0
# ``lane_src_sel`` values that mean "perception already owns the lane the
# car is on, so it may drive": a sensor lane pair, or - on a paved road
# with NO usable marking - the paved-boundary reference (AGENTS.md
# 「驾驶约束」: 标线 >> 路面边界 = 护墙 = 围栏).  Both are sensor-derived;
# a map lane is never in this set, so placement can not be unlocked by
# map geometry.
PLACEMENT_LANE_SRCS = (SRC_SENSOR, SRC_PAVED)
# Body clearance placement requires inside the detected lane boundaries
# (inflating the body rectangle by this turns the penetration helper into
# a clearance test).  2026-09-18: one spawn pose was 0.17 m inside the
# boundary under the base model and 0.31 m OUTSIDE under the fine-tuned
# one - the same pose, two models, one frozen run.  A pose that close is
# not "already centered"; it must take the alignment teleport instead.
PLACEMENT_BODY_CLEARANCE_M = 0.20
# A published boundary must sit at least this far on its OWN side of the
# car (left boundary left, right boundary right) before the pose counts as
# placed.  A boundary within +-this of the car centre is "riding the line"
# or on the wrong side entirely - both need the alignment teleport, not a
# release (see the boundary-side comment in _sensor_lane_is_centered).
PLACEMENT_BOUNDARY_SIDE_MIN_M = 0.30
# Extra seconds after heads are live before giving up on painted-line
# placement (US yellow paint / warm-up flicker).
# After the heads come live, US yellow/short-pair evidence may need several
# more camera ticks before it becomes a trusted sensor lane.  Keep the car
# braked through a 30 s grace window (total placement deadline 60 s).
PLACEMENT_GRACE_S = 30.0
# Skip the first N stack ticks after teleport so the camera settles
# before placement (east_coast first frames often lack paint).
PLACEMENT_SKIP_TICKS = 16
WARMUP_SPEED_MPS = 1.5
# If a tick ever takes longer than this, the car has been driving
# open-loop for that long - keep this frame slow instead of trusting
# stale controls.
STALE_CTRL_S = 1.2
STALE_CTRL_SPEED_MPS = 2.0
# Tick time-budget governor (smoothness): the FSD tick cost swings
# widely - a semantic + YOLO + fresh-LiDAR tick can hit 0.5-0.7 s while
# a reuse tick is ~40-100 ms, so without a bound the control loop
# visibly stutters every few frames.  The stack defers a due heavy head
# once the tick exceeds the budget and serves the cached output instead
# (the head stays due and runs on the next affordable tick).  The budget
# adapts to the measured frame time: fast runs never constrain a head,
# slow runs stay bounded.
TICK_BUDGET_MIN_S = 0.25
TICK_BUDGET_MAX_S = 0.45
TICK_BUDGET_FRAC = 0.85          # of the EMA frame time
TICK_BUDGET_EMA = 0.30           # EMA weight for the frame-time tracker
# Target-speed smoothing: the plan speed changes by whole m/s between
# ticks (corner governor, obstacle caps).  Feeding it straight into the
# SpeedController made the pedals oscillate throttle -> brake -> throttle
# every other frame (fix54/fix56).  Ramp the effective target toward the
# plan at a bounded rate instead.
SPEED_TARGET_RAMP_MPS = 1.5     # m/s per sim second
# Steering shaping (plan phase D3): the same first-order rate the FSD loop
# always used (smooth_steer rate=0.8), now with the SECOND-order (jerk)
# bound and the small-amplitude reversal guard on top - the wobble the
# plan asks to remove is a few centimetres of request flipping several
# times a second, which a rate limit alone cannot see.
FSD_STEER_RATE_PER_S = 0.8
# D2 steering blend (opt-in): Pure Pursuit stays the base; the
# lateral/heading feedback terms are added only when an A/B turns
# this on, and their speed schedule lives in control/blend.py.
STEER_BLEND_ENABLED = (
    os.environ.get("BEAMNG_STEER_BLEND", "0") == "1")
# D4 longitudinal planner (opt-in): composes curvature / lateral
# accel / obstacle TTC / perception confidence into the target, then
# shapes the reference speed with acceleration AND jerk limits.  Off
# by default: the accel/jerk shape differs from the first-order ramp
# it replaces, so it is a live A/B, not a silent default.
LONG_PLAN_ENABLED = os.environ.get("BEAMNG_LONG_PLAN", "0") == "1"
# D5 driving modes (opt-in): STARTING / LOW_SPEED_ALIGNMENT /
# CRUISING / CURVE_ENTRY / OBSTACLE_BRAKING / CONTROLLED_STOP /
# RECOVERY as an explicit classification with per-mode policy
# (launch steering authority, throttle-vs-brake suppression).
DRIVE_MODES_ENABLED = (
    os.environ.get("BEAMNG_DRIVE_MODES", "0") == "1")
# SpeedController pedal band: brake enters at err < -(deadband+hyst),
# throttle at err > +(deadband+hyst).  The old 0.35/0.4 pair made the
# car coast a +/-0.75 m/s band around cruise (5.25 <-> 7.0), which
# read as a visible accelerate -> brake -> accelerate wave; 0.2/0.25
# keeps a real hysteresis but halves the band to +/-0.45 m/s.
SPEED_DEADBAND_MPS = 0.2        # SpeedController coast deadband
SPEED_HYST_MPS = 0.25           # SpeedController brake/throttle hysteresis
# Crawl ceiling when the tick has NO reference line at all (neither a nav
# route nor a scenario road reference).  See ``_no_route_crawl_cap_mps``.
NO_ROUTE_CRAWL_MPS = 1.0
# Plan-speed brake governor hysteresis: enter at +1.0 m/s overshoot,
# release once back within +0.5 m/s, and brake gently (0.25) instead of
# 1.0 - BeamNG's brake is highly nonlinear and even 0.4-0.7 stands the
# car dead in one 0.33 s burst, which then re-triggers the full-throttle
# stall loop (fix61-64).  The downhill-start guard below prevents the
# overshoot in the first place.
# Heading-error speed scrub: with a ~0.6 s control tick a 7-8 m/s
# car keeps rotating long after the pure-pursuit correction, and
# the loop oscillates instead of converging (opt12 2026-08-27: the
# heading swung -99 -> -131 -> -94 deg and the car drifted into the
# right-side wall).  Once the nose points more than START_DEG away
# from the nav route, ramp the target down to FLOOR at FULL_DEG so
# the steering loop can catch the rotation at a speed it can
# control.  Real bends (hairpins) are already slowed by the corner
# governor, so this only trims the oscillation case.
HEADING_DEV_START_DEG = 12.0
# A steering command that would rotate the car FURTHER away from the road
# direction is clamped once the deviation passes this band, and to this
# magnitude.  The failure it answers (2026-09-21 town crash): creeping at
# 0.2-2 m/s with the wheel held at +0.41..+0.55 rotated the nose 23 deg
# off the road direction and the car then rolled off the pavement into a
# roadside tree.  Turning back TOWARD the road is never clamped, so
# recovering from a deviation is unaffected.
STEER_AWAY_MAX_DEG = 12.0
STEER_AWAY_CLAMP = 0.12
# Reference-stability steering authority (review handoff P1-2, arm C/D).
# The stack grades every accepted lateral reference (paired? stable for
# N ticks?) and publishes ``ref_authority``; when this switch is on, a
# reference that is NOT a stable paired perception read may only make the
# small correction below instead of a full-lock command.
#
# Default ON since stage 34.  It shipped OFF only so the four-arm A/B
# (handoff phase 1) could measure it, and that experiment ran with it
# forced to 1 (docs/ROUND7_STAGE_A_PROGRESS.md §6: 0 steering-authority
# violations over 3 runs).  Nothing ever recorded a case where the clamp
# made a real bend unturnable, and the cost of leaving it off is measured:
# across s33_live_r1/r2/r3 the grade was ``limited`` on 79-93% of frames
# (median |steer| 0.045-0.067, so ordinary tracking is well inside the
# clamp) while 15/14/20 frames commanded up to 0.55 on a reference that
# was ``unpaired``, ``not fresh`` or ``1/2 ticks``.  Every departure in
# those runs happened on such a frame - s33_live_r1 i=25 (ref_lat -3.17,
# on the grass) at |steer| 0.219, s33_live_r3 i=37/39/40 (ref_lat -2.3,
# across the centre) at 0.55.  At 0.15 the reachable radius is 16.4 m,
# which covers 6 m/s at 2.2 m/s^2 lateral - the cruise speed this entry
# uses - so a genuine bend is still turnable.  Set BEAMNG_REF_STABILITY=0
# to get the old unrestricted behaviour back.
REF_STABILITY_ENABLED = os.environ.get("BEAMNG_REF_STABILITY", "1") != "0"
REF_STABILITY_LIMITED_STEER = 0.15
HEADING_DEV_FULL_DEG = 40.0
HEADING_DEV_CAP_MPS = 5.0
HEADING_DEV_FLOOR_MPS = 1.5


def _lat_err_from_meta(meta, prev_err_m, now_s, prev_t_s, speed_mps):
    """The lateral measurement the lateral-error speed cap consumes.

    Reads ONLY what perception published this tick: the accepted
    reference's own lateral offset (``ref_lat_m``).  The stated deviation
    of a PLANNED candidate (``lane_dev_m``) is deliberately not used - it
    describes where a path sits, not where the car sits, and the cap exists
    to bound the car's recovery from the lane centre.

    The rate is a finite difference against the previous measured value,
    so it needs two consecutive frames.  Anything missing returns ``None``
    for that field, which ``lateral_error_speed_cap`` treats as
    UNRESTRICTING: no measurement means no cap, never a guessed one.
    """
    if not isinstance(meta, dict):
        return None
    try:
        err = meta.get("ref_lat_m")
        err = None if err is None else float(err)
    except (TypeError, ValueError):
        return None
    if err is None:
        return None
    rate = None
    if prev_err_m is not None and prev_t_s is not None:
        dt = float(now_s) - float(prev_t_s)
        if 1e-3 < dt < 5.0:
            rate = (err - float(prev_err_m)) / dt
    from beamng_autopilot.planning.longitudinal import LatErr
    return LatErr(err_m=err, rate_mps=rate, speed_mps=speed_mps)


def _pp_alpha_deg(pp_tgt, pos, heading: float) -> float:
    """PurePursuit target angle in the ego frame, wrapped to [-180, 180).

    The interval matches the repo-wide ``(x + 180) % 360 - 180`` convention
    (``eval.py``, ``planning/constraints.py``, the yaw check at line 3031), so
    a target exactly behind the car reads -180, not +180.

    The raw ``atan2(dy, dx) - heading`` is NOT normalised: a target 6.5 deg
    to the right recorded as -353.4 deg and read as a 353 deg error.  Both a
    human and a reviewer mis-diagnosed s34_live_r3 i=19 as integral
    saturation because of it (T16_STAGE34_STEER_AUDIT_20261201).  Recording
    only: the controller uses ``steer_rad``, never this value.
    """
    _tv = np.asarray(pp_tgt, dtype=float)[:2] - np.asarray(pos, dtype=float)[:2]
    _raw = math.degrees(math.atan2(float(_tv[1]), float(_tv[0])) - heading)
    return round(float((_raw + 180.0) % 360.0 - 180.0), 1)


def _lat_err_cap_step(meta, now_s, speed_mps, planner):
    """One tick of the lateral-error cap; returns a ``_SpeedCap`` for min().

    The PREVIOUS measurement has to survive across ticks, and ``out.meta`` is
    a brand-new empty dict every ``FSDStack.tick()`` (fsd_stack.py:638 and
    :1695) - parking the state there silently disabled the rate term on the
    car while unit tests that reused one dict stayed green.  It lives on the
    long-lived ``planner`` instance instead; ``meta`` only carries this
    tick's value for the telemetry record.  When the measurement drops out
    the previous one is cleared, so a rate is never formed across a
    perception gap.
    """
    prev_m = getattr(planner, "_lat_err_prev_m", None)
    prev_t = getattr(planner, "_lat_err_prev_t", None)
    lat = _lat_err_from_meta(meta, prev_m, now_s, prev_t, speed_mps)
    if lat is None:
        if isinstance(meta, dict):
            meta["lat_err_cap"] = None
        planner._lat_err_prev_m = None
        planner._lat_err_prev_t = None
        return _SpeedCap(float("inf"), "lat_err")
    terms = planner.compose(plan_speed=float(speed_mps), lat=lat)
    cap = float(terms.lateral)
    if isinstance(meta, dict):
        meta["lat_err_cap"] = (None if not math.isfinite(cap)
                               else round(cap, 3))
    planner._lat_err_prev_m = lat.err_m
    planner._lat_err_prev_t = now_s
    return _SpeedCap(cap, "lat_err")


# Off-road recovery is PERCEPTION ONLY.  ``_perception_off_road_m``
# measures how far the ego BODY sticks out past a boundary the vision /
# LiDAR chain detected this tick.  The old map guard (nav centreline +
# DecalRoad edge half-width) was dead code - ``road_off`` was assigned
# 0.0 and never updated, so the crawl / recovery branches could not
# fire - and map lateral authority is banned in the FSD entry anyway.
# More than this far past a DETECTED edge means the car is definitively
# out of its lane: hard stop + hold, never creep further out, never
# reverse (``off_recover`` also suppresses the reverse escape).
ROAD_OFF_STOP_M = 2.0
# Map-prior lane centre EMA: map_lane_edges re-derives the own-lane
# centre every frame from the road edges; at junctions / edge
# sampling switches it can wiggle a few degrees between frames and
# feed the steering loop (opt12: map_lane bearing swung ~7 deg).
# Blend the new centre with the previous one (arc-aligned) so the
# reference stays smooth; boundaries are left untouched.
MAP_LANE_EMA = 0.6
# Start placement is PERCEPTION ONLY: after the semantic head warms up,
# the drive re-positions itself into its own lane by measuring the
# painted line (line right side + own-lane half width).  The pre-warm
# ground snap must not ride the route centre line, and it must not use a
# fixed "route centre + offset" constant either - that is the map-prior
# shortcut the FSD realism rules forbid.  (2026-09-03: SNAP_LANE_OFFSET_M
# removed; placement now comes from painted-line perception.)
# End-of-route handling: the nav route is finite.  When the local
# forward window reaches the route END, the car has arrived; without
# an explicit stop it creeps onto the road end / kerb and parks over
# the edge line (opt15 2026-08-28: parked at the destination with
# lat_right -0.3~-0.5 m, i.e. over the right line).  Slow from 10 m
# out and stop from 4 m out, while the planner still keeps the lane
# centre, so the car ends gently in its lane before the road end.
END_START_SLOW_M = 12.0
# Lateral re-centring starts earlier than the braking zone: the car
# enters the final stretch ~1.0-1.4 m from the centreline and the
# 12-6 m stop zone alone cannot pull it to the lane centre before the
# stop (opt35-41 parked 1.4-1.7 m off-centre).  From 20 m out the
# steering reference aims at the own-lane centre ahead; braking still
# starts at END_START_SLOW_M.
END_PULL_START_M = 20.0
END_STOP_M = 6.0
# End-zone final alignment: a mid-turn full-hold parks the car diagonal
# across the road (town 2026-09-06, user screenshot: ~35 deg yaw across
# both lanes).  Creep forward straightening until the body yaw is within
# ALIGN_YAW_DEG of the route, then hold.
ALIGN_YAW_DEG = 6.0
ALIGN_CREEP_MPS = 0.5
ALIGN_CREEP_THR = 0.25
END_SLOW_MPS = 1.0
END_BRAKE = 0.7
# End-zone last-good perception anchor: if the painted line flickers
# or fades inside the final stop zone, keep converging to the LAST
# perceived own-lane centre (still perception - never a map prior)
# for a short window, so a line dropout does not silently drop the
# lateral pull and park the car wherever it entered the zone.
END_PLC_HOLD_S = 2.0
END_PLC_MAX_LAT_M = 3.0
END_PLC_MAX_FWD_M = 15.0
# Steady painted-line lateral corrector (FSD realism, perception only):
# telemetry showed ``lane_src_sel=map`` for 100% of a run while the
# semantic LINE mask gave a confident own-lane centre - the map-prior
# own lane rides on (or too close to) the painted centre line and the
# car never uses its perception lateral reference in steady driving.  A
# real FSD stack places the car where ITS sensors say the lane is: while
# cruising with the map lane leading, nudge the near path toward the
# perceived own-lane centre (line right side + lane half width) at a
# bounded rate.  No nav-centreline + offset constant anywhere - the
# target is the same perception rule as start placement / end zone.
# The painted line IS the lateral authority (iron rule).  The town link
# runs with the map lane offset ~0.7-1.0 m RIGHT of the painted lane
# (line_lat +0.7..+1.25 vs +1.75 centred), so the corrector must be
# able to shift the FULL measured offset, and hold it through the
# line-visibility gaps (the semantic line class is sparse on this
# link: visible ~20-25% of frames).
PLC_MAX_SHIFT_M = 1.6
PLC_RATE_MPS = 1.2
PLC_HOLD_S = 4.0
PLC_HORIZON_M = 12.0
PLC_HOLD_S = 2.0
PLC_MIN_SPEED_MPS = 0.5
PLC_MIN_ENGAGE_M = 0.02
GOV_ON_MPS = 0.8
GOV_OFF_MPS = 0.4
GOV_BRAKE = 0.25
# Tight-bend governor gate: only apply the hairpin speed cap when the
# 12 m look-ahead actually TURNS this much.  A rounded junction corner /
# resample wiggle can measure R~3 m while turning <30 deg; capping there
# made the car crawl 5+ s through a widening junction (fsd opt23).
BEND_GOV_MIN_TURN_DEG = 40.0
# Plan-speed rate limit (m/s per sim second): the full-route profile is
# re-profiled every frame against the LIVE LiDAR grid, and junction /
# end-zone clutter appears and disappears between ticks.  Without a rate
# limit the plan snapped 6.0 <-> 1.0 and the controller slammed the
# brakes then relaunched (opt22 t=50.6: plan=1.00 brk=0.75, next frame
# plan=6.00).  The down rate stays above SPEED_TARGET_RAMP so real bend
# deceleration still binds; the up rate is gentler so a transient
# obstruction never ends in a relaunch kick.
PLAN_DOWN_RATE_MPS2 = 2.0
PLAN_UP_RATE_MPS2 = 1.0

# Painted-body-cross qualifier (T16 stage 12): a marking only gets to say
# "the body is over the line" through a segment that runs ALONG travel.
# The near end of a back-projected line is a lateral smear of the bottom
# pixel row, and against it the longitudinal gap reads as a lateral
# overshoot (xy6: 32/32 triggers hit a segment at |cos| 0.05-0.38 while the
# line sat 3.55 m ahead of the nose).  0.5 = within 60 deg of travel; the
# 0.3-0.7 sweep gives the identical answer on both xy6 arms, so this sits on
# a plateau and is not a fitted value.  Does NOT relax the existing gates.
PAINTED_SEG_ALONG_COS = 0.5
PAINTED_BODY_SEARCH_M = 25.0
PAINTED_BODY_MIN_POINTS = 4
PAINTED_BODY_LEFT_MLAT = 0.1
PAINTED_BODY_CROSS_CLAT = 0.05




def _painted_line_lat(out, pos, heading, marks=None):
    """Painted centre-line lateral relative to the ego (left = +).

    Projects the semantic LINE mask's near-field pixels to the ground
    with the tick's own camera model, so every run self-reports whether
    the car sits LEFT (oncoming) or RIGHT (own lane) of the painted
    line - the objective check that replaces eyeballing telemetry.
    Returns None when no line is detected this frame.
    """
    if out is None or out.frame is None or out.cam is None:
        return None
    sem = out.head_outputs.get("semantic")
    if sem is None or "line" not in getattr(sem, "masks", {}):
        return None
    try:
        if marks is None:
            ground_z = (float(pos[2]) - config.EGO_ORIGIN_GROUND_GAP_M
                        if len(pos) > 2 else None)
            marks = painted_line_markings(sem, out.cam, pos, heading,
                                          ground_z=ground_z,
                                          rgb=out.frame)
        if not marks:
            return None
        fwd = np.array([math.cos(float(heading)), math.sin(float(heading))])
        left = np.array([-fwd[1], fwd[0]])
        lats = []
        p2 = np.asarray(pos[:2], dtype=float)
        for m in marks:
            pts = np.asarray(m.world[:, :2], dtype=float)
            near = pts[np.linalg.norm(pts - p2, axis=1) < 25.0]
            if len(near):
                lats.append(float(((near - p2) @ left).mean()))
        return round(float(np.mean(lats)), 3) if lats else None
    except Exception:
        return None


def _nearest_seg_along_cos(mw, point, fwd) -> float:
    """``|cos|`` between the polyline segment nearest ``point`` and ``fwd``.

    Mirrors ``boundary_lateral``'s own nearest-segment scan (same ``t``
    clamp, same distance, first-minimum wins) so the answer describes the
    exact segment that produced the lateral sign.
    """
    pts = np.asarray(mw, dtype=float)[:, :2]
    best, best_k = float("inf"), None
    for k in range(len(pts) - 1):
        ax, ay = pts[k]
        bx, by = pts[k + 1]
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 < 1e-12:
            continue
        t = float(((point[0] - ax) * abx + (point[1] - ay) * aby) / l2)
        tc = min(1.0, max(0.0, t))
        d = math.hypot(point[0] - (ax + tc * abx), point[1] - (ay + tc * aby))
        if d < best:
            best, best_k = d, k
    if best_k is None:
        return 0.0
    seg = pts[best_k + 1] - pts[best_k]
    n = float(np.linalg.norm(seg))
    if n < 1e-12:
        return 0.0
    return abs(float(seg @ np.asarray(fwd, dtype=float)) / n)


def _projection_error(exc) -> str:
    return f"{type(exc).__name__}: {exc}"


def _project_painted_lines(sem, cam, pos, heading):
    """Project the semantic line pixels; return ``(marks, error_text)``.

    An error is returned as text rather than raised: a visible line mask
    that could not be placed must stop the car (2026-12-10), not drive on
    with the painted-line body gate silently absent.
    """
    try:
        marks = painted_line_markings(
            sem, cam, pos, float(heading),
            ground_z=(float(pos[2]) - config.EGO_ORIGIN_GROUND_GAP_M
                      if len(pos) > 2 else None))
        return marks, ""
    except Exception as exc:
        return None, _projection_error(exc)


def _project_body_cross(marks, pos, heading):
    """Evaluate the painted body gate; return ``(crossed, error_text)``.

    An error is not "not crossing": the caller fails closed on it.
    """
    try:
        return bool(_painted_body_cross(marks, pos, float(heading))), ""
    except Exception as exc:
        return False, _projection_error(exc)


def _bumper_clearance(out, pos, heading):
    timing = out.meta.get("range_timing") or {}
    raw = near_bumper_clearance_m(getattr(out, "ray_hits", None), pos, heading,
                                  front_m=timing.get("ego_front_m", HALF_LENGTH_M))
    # A front corner may lie beyond the 2.5 m radial raw-hit band, but
    # still inside the LiDAR clustering exclusion rectangle. A measured
    # contact there remains a stop until this range sample is replaced.
    return min(raw, timing.get("lidar_bumper_m", math.inf),
               timing.get("lua_bumper_m", math.inf))


def _execution_clearance(out, path, grid, pos, strict, speed=0.):
    """Inspect the final steering path after all lateral corrections."""
    surface = path_surface_evidence(grid, path, pos, near_m=12.)
    out.meta["execution_surface"] = surface
    if grid is None or path is None or len(path) < 2:
        return math.inf, bool(strict)
    forward = forward_sweep_path(path, pos)
    distance = path_grid_clearance_m(forward, grid, half_width=HALF_WIDTH_M,
                                     from_bumper=True)
    if not strict:
        return distance, False
    near = _bumper_clearance(out, pos, grid.heading)
    surface["near_bumper_m"] = near if math.isfinite(near) else None
    distance = min(near, distance)
    room = max(0., (surface["supported_until_m"] or 0.) - HALF_LENGTH_M)
    surface["free_travel_m"] = room
    surface["speed_cap_mps"] = contact_envelope_speed_mps(room, 1. / REALTIME_CTRL_HZ)
    surface["swept_obstacle"] = bool(distance <= NEAR_BODY_TRAVEL_M)
    # Three observed rows establish a strip, not unlimited runway. Inside
    # the braking reserve even a nonzero speed cap would arrive too late.
    return distance, (surface["state"] != "on_road"
                      or room <= emergency_stop_clearance_m(speed) + 1e-8)


def _stop_who(pl_fail_closed, painted_body_cross, minimal) -> str:
    """Attribution label for a force-stop trigger (empty = no stop)."""
    if pl_fail_closed:
        return "painted_line_error"
    if painted_body_cross:
        return "body_cross"
    return "minimal" if minimal else ""


def _painted_body_cross(marks, pos, heading) -> bool:
    """Whether the ego body sits ACROSS a painted line the sensor can see.

    ``boundary_lateral`` reports which side of a *segment* a corner lies on,
    and its sign magnitude is that corner's distance to the segment.  That
    is only a crossing when the segment actually runs along the road: the
    back-projection lays the bottom-row pixels of one depth shell out
    laterally, so the near end of every perceived line carries a few
    segments almost perpendicular to travel (measured |cos| 0.05-0.38 over
    the xy6 episode).  Against such a segment the longitudinal gap between
    the corner and the line reads as a huge lateral overshoot - the car
    was flagged as crossing a line 3.55 m ahead of its own nose.

    Only longitudinal segments count. A right edge is not a centreline,
    but the right side of the body can cross it too.
    """
    marks = marks or []
    p2 = np.asarray(pos[:2], dtype=float)
    fwd = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    corners = footprint_corners(p2, float(heading))
    for mk in marks:
        world = getattr(mk, "world", None)
        if world is None:
            continue
        mw = np.asarray(world, dtype=float)
        if mw.ndim != 2 or mw.shape[1] < 2:
            continue
        mw = mw[:, :2]
        near = mw[np.linalg.norm(mw - p2, axis=1) < PAINTED_BODY_SEARCH_M]
        if len(near) < PAINTED_BODY_MIN_POINTS:
            continue
        # A stripe under the centre can have either sign. Require the body
        # to span both sides before declaring a crossing in that case.
        offset = float(np.mean((near - p2) @ left))
        signs = set()
        if float((mw[-1] - mw[0]) @ fwd) < 0.:
            mw = mw[::-1]
        for corner in corners:
            clat, cov = _boundary_lateral(
                float(corner[0]), float(corner[1]), mw, fwd)
            if not (cov and abs(clat) > PAINTED_BODY_CROSS_CLAT):
                continue
            if _nearest_seg_along_cos(mw, corner, fwd) >= PAINTED_SEG_ALONG_COS:
                signs.add(clat > 0.)
                if (len(signs) == 2 or
                        (offset > PAINTED_BODY_LEFT_MLAT and clat > 0.) or
                        (offset < -PAINTED_BODY_LEFT_MLAT and clat < 0.)):
                    return True
            # Segment runs across travel: not a lane line, its distance is
            # longitudinal.  Keep looking at the other corners.
    return False


def _observed_body_edges(out, pos, heading) -> dict:
    """Keep partial positive crossings, but never certify unseen corners."""
    corners = footprint_corners(pos, heading)
    report = {}
    for side, sign in (("left", 1.), ("right", -1.)):
        boundary = getattr(out, "lane_" + side, None)
        covered = []
        reason = "missing_boundary" if boundary is None else "outside_observation"
        if boundary is not None:
            try:
                for x, y in corners:
                    lat, ok = _boundary_lateral(x, y, boundary, None)
                    if ok and math.isfinite(lat):
                        covered.append(float(lat))
            except (TypeError, ValueError, IndexError, AttributeError) as exc:
                reason = type(exc).__name__
        worst = max(covered, key=lambda v: sign * v) if covered else None
        hit = worst is not None and sign * worst > PAINTED_BODY_CROSS_CLAT
        complete = len(covered) == 4
        report[side] = {"covered": len(covered), "complete": complete,
                        "reason": None if complete else reason,
                        "lat": worst, "cross": int(hit) if hit or complete else None}
    return report


def _measured_approach(network, route, left, right):
    """Prepend real DecalRoad rows for auditing a car straddling route[0].

    Only follow consecutive source rows on the same road, opposite the
    first navigation segment. Never extrapolate, stitch at a junction,
    or feed the resulting arrays back into navigation or placement.
    """
    nodes = getattr(network, "nodes", None)
    roads = getattr(network, "node_roads", ())
    if (nodes is None or len(roads) != len(nodes) or len(route) < 2
            or left is None or right is None or network.lefts is None or network.rights is None):
        return None
    start = np.flatnonzero(np.linalg.norm(nodes - route[0], axis=1) < 1e-5)
    if len(start) != 1:
        return None
    i = int(start[0])
    travel = route[1] - route[0]
    norm = np.linalg.norm(travel)
    if not np.isfinite(norm) or norm <= 1e-6:
        return None
    direction = travel / norm
    choices = []
    for step in (-1, 1):
        j = i + step
        if 0 <= j < len(nodes) and roads[j] == roads[i]:
            delta = nodes[j] - nodes[i]
            if delta @ direction > .99 * np.linalg.norm(delta):
                choices.append(step)
    if len(choices) != 1:
        return None
    prefix, length = [], 0.
    while length < 5.:
        j = i - choices[0]
        if not (0 <= j < len(nodes) and roads[j] == roads[i]):
            break
        delta = nodes[i] - nodes[j]
        dist = np.linalg.norm(delta)
        if (not np.isfinite(dist) or dist <= 1e-6 or delta @ direction < .9 * dist
                or not np.isfinite([network.lefts[j], network.rights[j]]).all()):
            break
        prefix.append(j)
        length += dist
        direction, i = delta / dist, j
    if not prefix:
        return None
    return tuple(np.vstack((source[prefix[::-1]], original))
                 for source, original in ((nodes, route), (network.lefts, left),
                                          (network.rights, right)))


def _inside_measured_joint(point, route, edges, indices):
    """A bend can leave a point between both orthogonal projections.

    Require a convex patch bounded by two measured cross-sections. Do
    not extend the first or last segment, bridge gaps or claim outside
    distances from a vertex alone.
    """
    for k in indices:
        d = route[k + 1] - route[k]
        normal = np.array([-d[1], d[0]])
        pair = edges[:, k:k + 2]
        lat = (pair - route[k:k + 2]) @ normal
        if not np.isfinite(lat).all() or not np.all(lat[0] * lat[1] < 0):
            continue
        start = pair[np.argsort(lat[:, 0]), 0]
        end = pair[np.argsort(lat[:, 1]), 1]
        polygon = np.array([start[0], end[0], end[1], start[1]])
        vec = np.roll(polygon, -1, axis=0) - polygon
        inward = np.column_stack((-vec[:, 1], vec[:, 0]))
        if (np.all(np.sum(inward * np.roll(vec, -1, axis=0), axis=1) > 1e-9)
                and np.all(np.sum(inward * (point - polygon), axis=1) >= -1e-9)):
            return True
    return False


def _map_measurements(nav_route, road_left, road_right, pos, heading):
    """Independent pavement measurements, never input to steering.

    Project each point onto a finite segment and interpolate both measured
    edges there. An endpoint is covered, an extension past it is not. A
    tie between non-neighbouring route branches is ambiguous.
    """
    result = {"route_dist": None, "edge_over": None, "body_edge_over": None,
              "corners": 0, "known_over_m": None}
    if nav_route is None or len(nav_route) < 2:
        return result
    try:
        route = np.asarray(nav_route, dtype=float)[:, :2]
        points = np.vstack((np.asarray(pos, dtype=float)[:2], footprint_corners(pos, heading)))
        if not np.isfinite(points).all() or not np.isfinite(route).all():
            return result
        segments = np.diff(route, axis=0)
        length2 = np.sum(segments ** 2, axis=1)
        valid = length2 > 1e-12
        if not valid.any():
            return result
        diff = points[:, None, :] - route[None, :-1, :]
        t = np.sum(diff * segments, axis=2) / np.where(valid, length2, 1.)
        residual = diff - np.clip(t, 0., 1.)[:, :, None] * segments
        d2 = np.sum(residual ** 2, axis=2)
        d2[:, ~valid] = np.inf
        result["route_dist"] = float(math.sqrt(d2[0].min()))
        if road_left is None or road_right is None:
            return result
        edges = np.asarray([road_left, road_right], dtype=float)[:, :, :2]
        if edges.shape[1:] != route.shape:
            return result
        for j, point in enumerate(points):
            tied = np.flatnonzero(d2[j] <= d2[j].min() + 1e-9)
            if tied[-1] - tied[0] > 1:
                continue
            inside = tied[(t[j, tied] >= -1e-9) & (t[j, tied] <= 1. + 1e-9)]
            if not len(inside):
                if (len(tied) != 2 or not (t[j, tied[0]] > 1. and t[j, tied[1]] < 0.)
                        or not _inside_measured_joint(point, route, edges, tied)):
                    continue
                over = 0.
            else:
                k = int(inside[0])
                f = float(np.clip(t[j, k], 0., 1.))
                axis = segments[k] / math.sqrt(length2[k])
                normal = np.array([-axis[1], axis[0]])
                # Road rows may be stored in opposite travel directions.
                # Sort the two physical sides before interpolating them.
                ends = np.sort((edges[:, k:k + 2] - route[k]) @ normal, axis=0)
                if not np.isfinite(ends).all():
                    continue
                lo, hi = ends @ np.array([1. - f, f])
                if hi - lo <= 1e-6 or lo > 0 or hi < 0:
                    continue
                lat = (point - route[k]) @ normal
                over = float(max(lo - lat, lat - hi, 0.))
            if j == 0:
                result["edge_over"] = over
            else:
                result["corners"] += 1
                result["known_over_m"] = max(over, result["known_over_m"] or 0.)
        if result["corners"] == 4:
            result["body_edge_over"] = result["known_over_m"]
    except (TypeError, ValueError, IndexError, OverflowError):
        return result
    return result


def _map_body_edge_over(nav_route, road_left, road_right, pos, heading):
    return _map_measurements(nav_route, road_left, road_right, pos, heading)["body_edge_over"]


def _map_edge_metrics(nav_route, road_left, road_right, pos, heading):
    """Independent centre distance and centre/body pavement overshoot."""
    m = _map_measurements(nav_route, road_left, road_right, pos, heading)
    return m["route_dist"], m["edge_over"], m["body_edge_over"]


def _semantic_label_from_outputs(sem_out, frame):
    """3-class training label (0 bg / 1 road / 2 line) or None.

    None when the semantic head holds no road EVIDENCE
    (``road_mask_valid`` False: missing checkpoint / inference error).
    An all-empty road mask is not a label - it would teach the net that
    the whole pavement is background, the same fabrication as the old
    ``road = ones`` fake, just inverted.
    """
    if sem_out is None or frame is None:
        return None
    masks = getattr(sem_out, "masks", {}) or {}
    if "road" not in masks:
        return None
    if getattr(sem_out, "meta", {}).get("road_mask_valid", True) is False:
        return None
    label = np.zeros(frame.shape[:2], dtype=np.uint8)
    label[masks["road"]] = 1
    if "line" in masks:
        label[masks["line"]] = 2
    return label


def _perception_off_road_m(out, pos, heading) -> float:
    """How far the ego BODY sticks out past a DETECTED boundary (m).

    Perception-only replacement for the old map ``road_off`` metric: the
    four corners of the one authoritative footprint (``vehicle_body``)
    are tested against the lane boundaries this tick's vision / LiDAR
    chain published, and the worst signed overshoot is returned (>= 0).

    No map / DecalRoad fallback: the FSD entry takes lateral authority
    from sensors only (project rule), and a missing boundary is
    "unknown" - 0.0 - never a map guess.  Callers use the value for the
    off-road telemetry, the learned decision layer's ``road_off`` input
    and the definitively-off-lane hard stop.
    """
    if out is None:
        return 0.0
    left = getattr(out, "lane_left", None)
    right = getattr(out, "lane_right", None)
    if left is None and right is None:
        return 0.0
    try:
        p = np.asarray(pos, dtype=float).ravel()[:2]
        if p.size < 2 or not np.isfinite(p).all():
            return 0.0
        corners = footprint_corners(p, float(heading))
    except Exception:
        return 0.0
    worst = 0.0
    for c in corners:
        if left is not None:
            try:
                lat, cov = _boundary_lateral(
                    float(c[0]), float(c[1]), left, None)
                if cov and float(lat) > worst:
                    worst = float(lat)
            except (TypeError, ValueError, IndexError):
                # 只吞"几何输入坏了"这一类。这里算的是**越界最差值**：
                # 吞掉编程错误会让越界读数静默偏小，安全方向正好反了。
                pass
        if right is not None:
            try:
                lat, cov = _boundary_lateral(
                    float(c[0]), float(c[1]), right, None)
                if cov and -float(lat) > worst:
                    worst = -float(lat)
            except (TypeError, ValueError, IndexError):
                pass
    return float(worst)


# Travel-direction sources that count as PERCEPTION in the end zone
# ("painted" = semantic line direction, "sensor_lane" = paired LiDAR /
# camera lane centreline).  "route" is only ever a plain orientation
# fallback for the stop RAY, never a steering reference.
PERCEPTION_DIR_SRCS = ("painted", "sensor_lane")


def _in_end_pull_zone(rem_end, start_m: float = END_PULL_START_M) -> bool:
    """True while the end-zone ease/hold ladder owns the longitudinal target.

    Inside this zone the learned decision policy is skipped so its
    "slow"/"ease" action cannot fight the deterministic end-stop and
    alignment creep (see the DQN layer in the drive loop).
    """
    if rem_end is None:
        return False
    try:
        return float(rem_end) < float(start_m)
    except (TypeError, ValueError):
        return False


def _needs_hard_pedal(*, has_path: bool, force_stop: bool, stuck: bool,
                      climb: bool, reverse_active: bool,
                      reversing: bool, rem_end: float | None) -> bool:
    """Whether the FINAL pedals must bypass the rate limiter this tick.

    Every branch here is a state where the previous tick's gentle pedal is
    actively dangerous:

    * ``force_stop`` / ``stuck`` / climb / reverse escape / end-zone hold -
      the original set (opt23's speed-kick guard);
    * ``not has_path`` - the planner published NO path (strict
      no-perception-lane, "no drivable path"): the stop branch commands
      brake 1.0 + handbrake, and the coast-down distance at 1.9 m/s while
      the ramp caught up measured 2.8 m - enough to leave the pavement
      and bury the car against a tree (east_coast 2026-09-19, user
      photo).  A no-path tick is an emergency brake, not a comfort
      transition.
    """
    return bool(force_stop or stuck or climb or reverse_active or reversing
                or (rem_end is not None and rem_end < END_STOP_M)
                or not has_path)


def _counts_as_stuck(*, has_path: bool, force_stop: bool, v: float,
                     thr: float, plan_speed: float, near_obs_m: float,
                     rem_end, brk: float = 0.0, v_eps: float = 0.35,
                     plan_eps: float = 0.05, obs_close_m: float = 2.5) -> bool:
    """True when this tick should advance the stuck timer.

    Two ways the car parks itself while the stack still reports "safe" with
    a live path:

    * holding throttle against an obstruction (``thr > 0`` with the
      brake actually in force released, ``brk <= 0.05``) - the original
      "spinning in place" case (mountain run 2026-08-27 run_fix31: wedged
      at (741.2,745.7) with thr=0.53 and v=0 for 50 s).  ``brk`` must be
      the LAST APPLIED brake (after ``rate_limit_pedal``), not the raw
      controller output: the raw value is 0 whenever target > v, so it
      cannot signal a brake still being released (2026-11-05 review).
    * a COMMANDED stop with an obstacle inside the brake reserve: the speed
      profile clamps to 0, the controller brakes so ``thr == 0`` and the
      first rule can never fire.  Measured 2026-09-11: closest_obs pinned
      at 1.17 m with plan_speed 0.00 for 164 of 224 town frames, so the run
      covered 18.4 m and then sat for 73% of the clock.

    The commanded-stop branch needs the obstacle to actually be CLOSE so
    waiting behind a lead vehicle (which sits further out) is not mistaken
    for a wedge, and the end-pull zone is excluded because a commanded stop
    there is the goal, not a failure.  Both branches arm the same bounded
    reverse escape (1.5 m / 2.5 s / -0.4 m/s, rear-clearance checked).
    """
    if not has_path or force_stop or float(v) >= float(v_eps):
        return False
    if float(thr) > 0.0:
        return float(brk) <= 0.05
    return (float(plan_speed) <= float(plan_eps)
            and float(near_obs_m) <= float(obs_close_m)
            and not _in_end_pull_zone(rem_end))


def _endzone_align_yaw_dev(heading, dir3, dir_src):
    """Yaw deviation to straighten the parking pose to, or None.

    The end zone creeps forward while straightening when a mid-turn hold
    would park the body diagonally across the lane (town 2026-09-06).
    "Which way is my lane" must come from PERCEPTION - using the nav
    route tangent as a steering reference is the map-prior shortcut the
    project rule forbids in the FSD entry (``_ref_bearing`` on the route
    used to feed the alignment creep).

    Returns the signed deviation (rad) to the perceived lane direction
    when ``dir_src`` is a perception source, else None so the caller
    holds the brake instead of steering on a map prior - the legal
    no-perception degradation (stop, never steer on map).
    """
    if dir_src not in PERCEPTION_DIR_SRCS or dir3 is None:
        return None
    try:
        d = np.asarray(dir3, dtype=float).ravel()[:2]
        if d.size < 2 or not np.isfinite(d).all():
            return None
        if float(np.hypot(float(d[0]), float(d[1]))) < 1e-6:
            return None
        bear_deg = math.degrees(math.atan2(float(d[1]), float(d[0])))
        return math.radians(
            (float(heading) * 57.29577951308232 - bear_deg + 180.0)
            % 360.0 - 180.0)
    except Exception:
        return None


def _unit_dir2(value):
    """Unit 2-D direction from a candidate, or None when unusable."""
    if value is None:
        return None
    try:
        d = np.asarray(value, dtype=float).ravel()
        if d.size < 2:
            return None
        d = d[:2]
        if not np.isfinite(d).all():
            return None
        n = float(np.hypot(float(d[0]), float(d[1])))
        if n < 1e-6:
            return None
        return d / n
    except Exception:
        return None


def _endzone_travel_direction(heading, painted=None, sensor=None,
                              route_tangent=None, strict=False):
    """Resolve the end-zone travel orientation: perception first.

    Priority: the semantic painted-line direction, then the paired
    sensor-lane centreline heading.  A nav-route tangent stays a plain
    orientation fallback ONLY in the legacy non-strict mode; strict FSD
    holds the current heading instead, because route geometry must never
    steer the car there (``docs/fsd_realism.md`` §1/§4 and the project
    lateral rule).  Returns ``(dir3, src)`` with ``src`` in
    "painted" / "sensor_lane" / "route" / "none" ("none" = heading hold,
    the legal no-perception degradation).
    """
    for cand, src in ((painted, "painted"), (sensor, "sensor_lane")):
        d = _unit_dir2(cand)
        if d is not None:
            return d, src
    if not strict:
        d = _unit_dir2(route_tangent)
        if d is not None:
            return d, "route"
    hf = _unit_dir2((math.cos(float(heading)), math.sin(float(heading))))
    if hf is None:
        hf = np.array([1.0, 0.0])
    return hf, "none"



def _spawn_traffic(conn, nav_route, n: int,
                   models=("pessima", "etk800", "pickuptd"),
                   offset_right_m: float = 3.4,
                   first_m: float = 80.0, gap_m: float = 60.0) -> int:
    """Park ``n`` NPC vehicles along the nav route (right roadside).

    Placed just outside the ego lane's right edge (≈ ``offset_right_m``
    right of the road centreline) so the front camera sees real vehicles
    for the YOLO head / obstacle fusion while a correct drive can still
    pass within the no-cross policy.  Uses the beamngpy vehicles API
    (``spawn`` / ``despawn``) and first clears NPCs left over from
    earlier runs.  Best-effort: failures log and the function returns
    how many vehicles actually spawned.  Pure vehicle spawning - no map
    offsets are used for the EGO's lateral reference.
    """
    if nav_route is None or len(nav_route) < 2 or int(n) <= 0:
        return 0
    bng = conn.bng
    ego_vid = getattr(conn.vehicle, "vid", None)
    placed = 0
    try:
        from beamngpy import Vehicle
        r = np.asarray(nav_route, dtype=float)[:, :2]
        arc = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))])
        total = float(arc[-1])
        # Remove vehicles left over from earlier runs so NPCs never stack
        # at the same arc positions (town run 1 left clone/clone0/...).
        for vid, veh in list(bng.get_current_vehicles().items()):
            if vid == ego_vid:
                continue
            try:
                bng.vehicles.despawn(veh)
            except Exception:
                pass
        # Spread over the route: a short route would cap every NPC onto
        # the same arc position (town: two stacked cars formed a
        # mid-lane barrier the no-cross policy correctly refuses to
        # pass), so the start shrinks to half the usable route first.
        first = min(float(first_m), max(20.0, (total - 15.0) * 0.5))
        for k in range(int(n)):
            s = min(total - 15.0, first + float(gap_m) * k)
            if s < 20.0:
                continue
            i = int(np.searchsorted(arc, s))
            i = min(max(i, 1), len(r) - 2)
            seg = r[i + 1] - r[i]
            L = float(np.linalg.norm(seg))
            if L < 1e-6:
                continue
            d = seg / L
            right = np.array([d[1], -d[0]])   # right of travel
            px, py = r[i] + float(offset_right_m) * right
            gz = conn.ground_z_at(float(px), float(py))
            z = (float(gz) + 0.5) if gz is not None else 1.0
            yaw_deg = -math.degrees(math.atan2(d[1], d[0])) - 90.0
            npc = Vehicle("npc_%d" % k, model=models[k % len(models)])
            ok = bng.vehicles.spawn(
                npc, pos=(float(px), float(py), z),
                rot_quat=angle_to_quat((0.0, 0.0, yaw_deg)),
                cling=True, connect=False)
            if ok:
                placed += 1
                print(f"[fsd-drive] traffic NPC #{k + 1}: "
                      f"{models[k % len(models)]} at ({px:.1f}, {py:.1f})")
            else:
                print(f"[fsd-drive] traffic NPC #{k + 1} spawn rejected")
    except Exception as exc:
        print(f"[fsd-drive] traffic spawn failed: {exc}")
    return placed


def _elapsed(now, started) -> float:
    """A bad source clock cannot make a result fresh."""
    if not math.isfinite(_checked_age(started)) or not math.isfinite(now) or now < started:
        return math.inf
    return float(now - started)


def _snapshot_age_at_send(out, recv_mono: float | None, *, now=None) -> float:
    """Oldest required evidence at the wire, including work inside tick().

    Acquisition start and acquisition return bracket the sensor poll, not
    the device exposure. Cached results retain the originating tick's clock.
    Max combines overlapping intervals without adding inference time twice.
    """
    base = _sensor_snapshot_age(out)
    if not math.isfinite(base) or base < 0:
        return math.inf
    if recv_mono is None:
        return base
    now = time.monotonic() if now is None else now
    meta = getattr(out, "meta", None) or {}
    # This diagnostic is a lower bound even on a clock rollback. The wire
    # gate separately requires a non-negative elapsed plan time.
    if not math.isfinite(_checked_age(recv_mono)) or not math.isfinite(now):
        return math.inf
    age = base + max(0., now - recv_mono)
    semantic = (meta.get("head_sched") or {}).get("semantic") or {}
    for source, key in ((meta, "tick_started_mono"), (semantic, "source_started_mono")):
        if key in source:
            age = max(age, _elapsed(now, source[key]))
    return age


@dataclass(frozen=True)
class _CommandEvidence:
    """One immutable set of source clocks for the main send and its substeps."""

    out: object
    started: float
    received: float
    strict: bool
    speed: float
    plan_id: int | None = None

    def check(self, now, max_plan_age_s=None) -> dict:
        out = self.out
        meta = out.meta
        snap = getattr(out, "snapshot", None)
        errors = getattr(snap, "errors", None) or {}
        plan = _elapsed(now, self.received)
        pipeline = max(_elapsed(now, self.started),
                       _snapshot_age_at_send(out, self.received, now=now))
        # Poll start includes waits for IO, clustering and cache reuse.
        # A recent publication alone cannot establish a fresh measurement.
        source = meta.get("range_source_mono")
        seq = meta.get("range_seq")
        published = getattr(snap, "range_age_s", None)
        rng = max(_checked_age(published) + plan, _elapsed(now, source))
        sem = (meta.get("head_sched") or {}).get("semantic") or {}
        camera_clock = sem.get("source_started_mono")
        head_age = (getattr(snap, "head_age_s", None) or {}).get("semantic")
        reason = None
        if self.strict and ("range" in errors or meta.get("range_fault")
                            or meta.get("range_quality") != "valid" or source is None
                            or type(seq) is not int or seq <= 0 or published is None):
            reason = "range_unavailable"
        elif self.strict and ("ring" in errors or "semantic" in errors):
            reason = "perception_unavailable"
        elif (not math.isfinite(plan) or pipeline > STALE_PIPELINE_S
              or not math.isfinite(_elapsed(self.received, self.started))):
            reason = "stale_snapshot"
        elif self.strict and (not math.isfinite(rng) or rng > STALE_RANGE_S
                              or not math.isfinite(_elapsed(self.received, source))):
            reason = "stale_range"
        elif self.strict and (head_age is None or getattr(snap, "bev_age_s", None) is None
                              or not math.isfinite(_elapsed(self.received, camera_clock))
                              or sem.get("result_available") is not True
                              or type(sem.get("source_seq")) is not int or sem["source_seq"] < 0
                              or type(sem.get("result_seq")) is not int or sem["result_seq"] < 1):
            reason = "perception_unavailable"
        elif max_plan_age_s is not None and plan > max_plan_age_s:
            reason = "stale_plan"
        return {"reason": reason, "range_seq": seq, "plan_id": self.plan_id,
                "range_source_mono": source,
                "semantic_source_mono": camera_clock,
                "semantic_result_seq": sem.get("result_seq"),
                "semantic_source_seq": sem.get("source_seq"),
                "checked_mono": now if math.isfinite(now) else None,
                "pipeline_age_s": pipeline if math.isfinite(pipeline) else None,
                "range_age_s": rng if math.isfinite(rng) else None,
                "plan_age_s": plan if math.isfinite(plan) else None}


def _pose_geometry_ok(out, pos, heading: float, pts: np.ndarray,
                      src: str, dbg: dict | None = None,
                      max_yaw_deg: float = 25.0) -> bool:
    """Pose-geometry half of the placement predicate.

    Checks (perception geometry only): the pose points along the observed
    lane direction, the inflated BODY fits inside the published
    boundaries, and every published boundary sits on its OWN side of the
    car.  Deliberately WITHOUT the paired-lane requirement - that
    requirement belongs to the RELEASE decision; this half also decides
    whether the pose itself still needs the alignment teleport.
    """
    if heading is None:
        return True
    p = np.asarray(pos[:2], dtype=float)
    if src == SRC_PAVED:
        dir_pts = None
        for _e in (getattr(out, "lane_right", None),
                   getattr(out, "lane_left", None)):
            if _e is None:
                continue
            _ea = np.asarray(_e, dtype=float)
            if _ea.ndim == 2 and _ea.shape[1] >= 2 and len(_ea) >= 3\
                    and np.isfinite(_ea[:, :2]).all():
                dir_pts = _ea[:, :2]
                break
        if dir_pts is None:
            return False
    else:
        _dir_edge = None
        for _e in (getattr(out, "lane_left", None),
                   getattr(out, "lane_right", None)):
            if _e is None:
                continue
            _ea = np.asarray(_e, dtype=float)
            if _ea.ndim == 2 and _ea.shape[1] >= 2 and len(_ea) >= 3\
                    and np.isfinite(_ea[:, :2]).all():
                _dir_edge = _ea[:, :2]
                break
        dir_pts = _dir_edge if _dir_edge is not None else pts
    local = polyline_dir_at(dir_pts, p)
    if local is None:
        if dbg is not None:
            dbg["geom"] = "no_dir"
        return False
    hf = np.array([math.cos(float(heading)), math.sin(float(heading))])
    # 25 deg, not the drive gate's 12: the near-field edge polyline is
    # short and its fitted direction carries 12-16 deg of noise on a bend
    # (live diag 2026-09-19), while a car actually lying across the lane
    # reads 60-90 deg.  The gate exists to refuse the latter.
    if not (float(local @ hf) >= math.cos(math.radians(max_yaw_deg))):
        if dbg is not None:
            _dyaw = math.degrees(math.acos(
                max(-1.0, min(1.0, float(local @ hf)))))
            dbg["geom"] = f"yaw({_dyaw:.1f}deg)"
        return False
    # The whole BODY must sit inside the lane with a margin, not just the
    # centre: a pose 0.17 m inside passes every check above and is then
    # frozen by the first tick's body-cross gate (see
    # PLACEMENT_BODY_CLEARANCE_M).  Inflating the body rectangle by the
    # margin reuses the existing penetration geometry as a clearance
    # test; a missing boundary side stays "unknown" (0.0), never a guess.
    left = getattr(out, "lane_left", None)
    right = getattr(out, "lane_right", None)
    if left is not None or right is not None:
        depth = body_pose_cross_depth_m(
            np.asarray(pos, dtype=float).ravel(), float(heading),
            left, right,
            half_len=HALF_LENGTH_M + PLACEMENT_BODY_CLEARANCE_M,
            half_width=HALF_WIDTH_M + PLACEMENT_BODY_CLEARANCE_M)
        if float(depth) > 0.0:
            if dbg is not None:
                dbg["geom"] = f"body({float(depth):.2f})"
            return False
        # Each published boundary must also be on its CORRECT side of the
        # car.  A centre-paint frame publishes the paint as the LEFT
        # boundary; a car spawned left of the paint (teleport lands on the
        # road node, the oncoming side) has that "left" boundary 1.4 m to
        # its RIGHT.  The re-anchored lane centre makes any distance test
        # vacuous (the polyline starts at the ego), and the paint fragment
        # starts ~5 m ahead, so the body-clearance check cannot see it
        # either - every forward path then crosses the physical paint
        # 5-8 m ahead and the run stalls in planned-body-cross stops
        # (base_speed3 t=2.3-7.2, 2026-09-19).  The SIDE of each observed
        # boundary is the honest placement evidence: a left boundary
        # belongs left of the car, a right boundary right of it.
        lf = np.array([-hf[1], hf[0]])
        for _poly, _side in ((left, 1.0), (right, -1.0)):
            if _poly is None:
                continue
            _pa = np.asarray(_poly, dtype=float)[:, :2]
            if _pa.ndim != 2 or len(_pa) < 2 or not np.isfinite(_pa).all():
                return False
            _rel = _pa - p[None, :]
            _lon = _rel @ hf
            _lat = _rel @ lf
            _win = (_lon >= 1.5) & (_lon <= 8.0)
            _tag = "L" if _side > 0 else "R"
            if not _win.any():
                if dbg is not None:
                    dbg[f"side_{_tag}"] = "no_evidence"
                continue          # no boundary evidence beside the car
            _med = float(np.median(_lat[_win]))
            if dbg is not None:
                dbg[f"side_{_tag}"] = round(_med, 2)
            if _side * _med < PLACEMENT_BOUNDARY_SIDE_MIN_M:
                if dbg is not None:
                    dbg["geom"] = f"side_{_tag}({_med:+.2f})"
                return False      # boundary on the wrong side: not placed
    return True


# Lateral clearance the nudge aims for on each published boundary (the
# SIDE_MIN gate plus a convergence margin so one nudge suffices).
_PLACEMENT_NUDGE_CLEAR_M = PLACEMENT_BOUNDARY_SIDE_MIN_M + 0.35


def _alignment_nudge_m(out, pos, heading: float):
    """World-space (dx, dy) that restores the flagged boundary geometry.

    Computed ONLY from the tick's published boundaries: shifting the car
    by d changes each boundary's car-frame lateral by +d (right = -lf), so
    a left boundary reading side_L below the clearance needs a rightward
    nudge of (clear - side_L), and a right boundary above -clear needs a
    leftward one.  Same perception-anchored class as the painted-line
    placement shift - no map line or fixed offset enters.  None when the
    geometry failure is not a boundary-side problem (yaw / body) or when
    both sides already read inside the target band.
    """
    if out is None:
        return None
    left = getattr(out, "lane_left", None)
    right = getattr(out, "lane_right", None)
    if left is None and right is None:
        return None
    p = np.asarray(pos[:2], dtype=float)
    hf = np.array([math.cos(float(heading)), math.sin(float(heading))])
    lf = np.array([-hf[1], hf[0]])

    def _med(poly):
        pa = np.asarray(poly, dtype=float)[:, :2]
        if pa.ndim != 2 or len(pa) < 2 or not np.isfinite(pa).all():
            return None
        rel = pa - p[None, :]
        lon = rel @ hf
        lat = rel @ lf
        win = (lon >= 1.5) & (lon <= 8.0)
        if not win.any():
            return None
        return float(np.median(lat[win]))

    side_l = _med(left) if left is not None else None
    side_r = _med(right) if right is not None else None
    shift = 0.0
    if side_l is not None and side_l < _PLACEMENT_NUDGE_CLEAR_M:
        shift = min(2.5, _PLACEMENT_NUDGE_CLEAR_M - side_l)      # rightward
    elif side_r is not None and side_r > -_PLACEMENT_NUDGE_CLEAR_M:
        shift = -min(2.5, side_r + _PLACEMENT_NUDGE_CLEAR_M)     # leftward
    else:
        return None
    return (float(p[0] - shift * lf[0]), float(p[1] - shift * lf[1]))


def _pose_needs_alignment(out, pos, heading: float,
                          dbg: dict | None = None) -> bool:
    """True when the pose itself is wrong for the observed lane.

    Used by the placement loop to decide between TELEPORT (the pose sits
    on the wrong side / the body does not fit) and HOLD (the pose is fine
    but the current frame lacks the paired confirmation).  Without the
    split, a good pose on a mirror frame re-teleported to the same spot
    forever (2026-09-19 live: alignment -> (245.5, 878.2) every loop).
    """
    if out is None:
        return False
    src = str(out.meta.get("lane_src_sel", ""))
    if src not in PLACEMENT_LANE_SRCS:
        return False
    lane = getattr(out, "lane_ref", None)
    if lane is None:
        return False
    pts = np.asarray(lane, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 3:
        return False
    pts = pts[:, :2]
    if not np.isfinite(pts).all():
        return False
    if getattr(out, "lane_left", None) is None\
            and getattr(out, "lane_right", None) is None:
        return False              # no geometry to judge the pose with
    return not _pose_geometry_ok(out, pos, heading, pts, src, dbg=dbg)


def _sensor_lane_is_centered(out, pos, heading: float | None = None,
                             max_dist_m: float = 2.0,
                             max_yaw_deg: float = 12.0) -> bool:
    """True when strict perception already owns a lane the car may drive.

    ``sensor`` source: the car must be ON the reference polyline (within
    ``max_dist_m``) AND pointing along it.  Distance alone is not enough:
    a car standing inside the lane but YAWED against the lane direction
    still has a footprint corner across the boundary - on the 2026-09-18
    live east_coast run the pit pose passed "already centered" at
    v ~= 0.2 m/s, the alignment teleport was skipped, and the body-cross
    gate then fired and froze the car across the line.

    ``paved`` source (a paved road with no usable marking): the candidate
    itself already proved that the paved right edge is observed inside the
    image, the span is road-sized and the pavement is observed along the
    car's own track, and its polyline is anchored AT the ego, so a
    distance-to-polyline test would be trivially true.  What is graded
    here instead is the ALIGNMENT with the observed pavement EDGES (the
    un-anchored geometry of the candidate): a car yawed across the road
    must not start driving from that pose.  How far it sits from the
    keep-right target is the planner's job, not a placement precondition
    - otherwise a car spawned on the centre line of an unmarked road
    could never start at all.
    """
    if out is None:
        return False
    src = str(out.meta.get("lane_src_sel", ""))
    if src not in PLACEMENT_LANE_SRCS:
        return False
    lane = getattr(out, "lane_ref", None)
    if lane is None:
        return False
    pts = np.asarray(lane, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 3:
        return False
    pts = pts[:, :2]
    if not np.isfinite(pts).all():
        return False
    p = np.asarray(pos[:2], dtype=float)
    if src == SRC_PAVED:
        # The paved candidate's polyline is anchored AT the ego, so a
        # distance test would be trivially true; its edges carry the
        # direction the pose must agree with (checked in the geometry
        # half below).
        if getattr(out, "lane_left", None) is None                 and getattr(out, "lane_right", None) is None:
            return False
    else:
        # A single painted edge can place the car, but it cannot prove the
        # whole body is inside the lane: its missing side is a mirror, not
        # a physical boundary.  The old predicate accepted that frame as
        # "already centered" and drove into a later paired boundary that
        # appeared under the car (base run: 83 planned-cross stops; split
        # run: right body cross + road_off 2.37 m).  Strict placement now
        # waits for a REAL paired sensor lane with at least one hard edge
        # before releasing the brake; an alignment teleport alone is not
        # evidence that the body fits.
        if not bool(getattr(out, "lane_paired", False)
                    or out.meta.get("lane_paired", 0)):
            return False
        if getattr(out, "lane_left", None) is None                 and getattr(out, "lane_right", None) is None:
            return False
        d = np.linalg.norm(pts - p[None, :], axis=1)
        if not (np.isfinite(d).any() and float(np.nanmin(d)) <= max_dist_m):
            return False
    if heading is None:
        return True
    return _pose_geometry_ok(out, pos, heading, pts, src,
                             max_yaw_deg=max_yaw_deg)


def resolve_provenance_env(conn, args) -> tuple[str, str]:
    """(map, vehicle) for shadow provenance — never invent italy.

    Trust live ``current_env()`` only when the level query succeeded
    (``source == "live"``). Attach without ``--map`` and a failed query
    must record ``unknown``, not the connector's italy constructor default.
    """
    env: dict = {}
    try:
        env = conn.current_env() or {}
    except Exception:
        env = {}
    launch_map = getattr(args, "map", None)
    src = str(env.get("source") or "")
    if src == "live" and env.get("map"):
        map_name = str(env["map"])
    elif launch_map:
        map_name = str(launch_map)
    else:
        map_name = "unknown"
    vehicle = str(env.get("vehicle") or getattr(args, "vehicle", None)
                  or "unknown")
    if vehicle == "None":
        vehicle = "unknown"
    return map_name, vehicle


# Control watchdog (plan P3).  Default OFF: braking on a missed command
# is a behaviour change.  The threshold sits well above the measured
# worst-case command gap (0.801 s at p-max on town_1789890111) so it only
# fires on a real stall, not on a slow tick.
CTRL_WATCHDOG_ENABLED = (
    os.environ.get("BEAMNG_CTRL_WATCHDOG", "0") != "0")
CTRL_WATCHDOG_MAX_GAP_S = float(
    os.environ.get("BEAMNG_CTRL_WATCHDOG_GAP_S", "1.5"))

# Learned lateral residual (M5-L, ``rl/lateral_runtime.py``).  Default
# OFF: it is a learned component, so it ships behind a switch and every
# shift it proposes is re-verified by the safety monitor against the same
# contract as the painted-line corrector - a refused shift is dropped, the
# approved path is driven instead.
LATERAL_RL_ENABLED = os.environ.get("BEAMNG_LATERAL_RL", "0") != "0"
# Horizon over which the residual blends out along the path.
LATERAL_RL_HORIZON_M = 12.0


def shift_path_right(path, pos, heading: float, shift_m: float,
                     horizon_m: float = LATERAL_RL_HORIZON_M):
    """Move the NEAR part of ``path`` right by ``shift_m`` metres.

    Same shape as the painted-line corrector: full shift at the ego,
    blending to zero at ``horizon_m``, so a learned residual can adjust
    where the car sits inside its lane without rewriting the corner /
    obstacle geometry further along the path.
    """
    if path is None or len(path) < 2 or abs(float(shift_m)) < 1e-6:
        return path
    pts = np.asarray(path, dtype=float)
    p = np.asarray(pos[:2], dtype=float)
    fwd = np.array([math.cos(float(heading)), math.sin(float(heading))])
    right = np.array([fwd[1], -fwd[0]])
    lon = pts[:, :2] @ fwd - float(p @ fwd)
    w = np.clip(1.0 - lon / max(float(horizon_m), 1e-3), 0.0, 1.0)
    out = np.array(pts, dtype=float, copy=True)
    out[:, 0] += right[0] * float(shift_m) * w
    out[:, 1] += right[1] * float(shift_m) * w
    return out


def clamp_steer_away_from_road(steer: float, heading: float,
                              road_bearing_deg: float | None, *,
                              start_deg: float = STEER_AWAY_MAX_DEG,
                              clamp: float = STEER_AWAY_CLAMP) -> float:
    """Stop a steering command that turns the car further off the road.

    BeamNG steering is positive = right; the heading error is
    ``heading - road_bearing`` wrapped to (-180, 180], positive when the
    nose sits LEFT of the road direction.  Reducing a positive error means
    steering right (positive input), so the command that INCREASES the
    deviation is a negative input while the nose is left, or a positive
    input while the nose is right.

    Past ``start_deg`` such a command is clamped to ``clamp``; commands
    that turn the car back toward the road, and everything inside the
    band, pass through unchanged.  ``road_bearing_deg`` None (no measurable
    route bearing) disables the check rather than guessing.
    """
    if road_bearing_deg is None:
        return float(steer)
    try:
        err = (float(heading) - math.radians(float(road_bearing_deg))
               + math.pi) % (2.0 * math.pi) - math.pi
    except (TypeError, ValueError):
        return float(steer)
    deg = math.degrees(err)
    if abs(deg) <= float(start_deg):
        return float(steer)
    away = (steer > 0.0) if deg < 0.0 else (steer < 0.0)
    if not away:
        return float(steer)
    return float(np.clip(steer, -abs(float(clamp)), abs(float(clamp))))


def _ramped_target_speed(previous: float, target: float,
                         plan_speed: float, dt: float) -> float:
    """Ramp acceleration without delaying a lower safety ceiling."""
    step = SPEED_TARGET_RAMP_MPS * max(0.0, float(dt))
    reference = float(previous) + float(np.clip(
        float(target) - float(previous), -step, step))
    return final_target_speed(reference, plan_speed, target)


def _path_too_short_to_stop(path, audited_path, audit) -> bool:
    """True only when ``audit``'s STOPPING-SPACE item fails for THIS path.

    The car must not keep driving a trajectory it can no longer stop on.
    That condition is already measured every tick by
    ``planning.hold_audit.audit_hold`` (``remaining_arc_m`` versus
    ``required_stop_m``), but the result had no consumer for a NON-held
    path, so the r3 2026-11-30 run kept accelerating onto a 5.54 m path
    that needed 8.59 m to stop and hit the scenery three frames later.

    ``audit.satisfied`` is deliberately NOT the condition here.  It is
    ``not failed and not unknown``, and ``unknown`` carries
    ``sigma_lat``/``sigma_theta`` - unmeasured while the lane filter has
    ``n_updates == 0``, i.e. on the first frames after start.  Gating on
    ``not satisfied`` would refuse a perfectly good 30 m path on those
    frames.  Replayed over the 219 stage-26 frames, ``not satisfied``
    rejects 125 of them versus 9 for the stopping-space item alone; the
    other 116 fail on observation age or sigma, which say nothing about
    whether the remaining path covers the braking distance.

    ``audited_path`` is the polyline the audit was computed on.  The
    audit covers ``best`` while arbitration may hand back ``rule_ref``,
    so a mismatch means this audit does not describe ``path`` and must
    not refuse it.
    """
    if path is None or audit is None:
        return False
    if audited_path is None:
        return False
    a = np.asarray(path, dtype=float)
    b = np.asarray(audited_path, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        return False
    if not np.array_equal(a, b):
        return False
    return any(str(m).startswith("stopping space:")
               for m in getattr(audit, "failed", ()))


def _refuse_short_stop(chosen, audited_path, audit, speed_mps: float,
                       meta: dict):
    """Replace ``chosen`` with a refusal when it cannot be stopped on.

    Returns ``chosen`` unchanged unless :func:`_path_too_short_to_stop`
    says the audited path is shorter than its own braking distance.  The
    replacement carries ``source="refused_short_stop"`` and NO path, so
    the existing no-feasible-candidate degradation owns the stop - this
    helper never invents a trajectory.
    """
    if not _path_too_short_to_stop(chosen.path, audited_path, audit):
        return chosen
    meta["short_stop_refused"] = {
        "remaining_arc_m": getattr(audit, "remaining_arc_m", None),
        "required_stop_m": getattr(audit, "required_stop_m", None),
        "speed_mps": round(float(speed_mps), 3),
    }
    return ArbiterOutcome(None, "refused_short_stop",
                          "remaining path shorter than stopping distance")


def _audit_stop_path(verd, best):
    """The polyline ``audit_hold`` is about to measure.

    A hold covers ``verd.held_path``; otherwise the audit covers the
    planner's ``best``.  It never covers a rule/E2E path arbitration may
    hand back, which is why the D7 consumer compares this against the
    path it is about to refuse instead of assuming they match.
    """
    return (verd.held_path if getattr(verd, "path_hold_active", False)
            else best)


def _horizon_cap(path, audited_path, audit, meta: dict) -> float | None:
    """D8: the highest speed still stoppable on the audited path, or None.

    Prevention, not enforcement: the audit already publishes
    ``remaining_arc_m`` every tick, and ``horizon_speed_cap`` inverts the
    SAME ``stopping_margin_m`` the audit charges, so the speed layer and
    D7 cannot drift onto two braking models.  The caller may only
    ``min()`` with this - it never raises a target.

    ``None`` (abstain) whenever the audit does not describe ``path``:
    unknown arc, or the D7 provenance mismatch where the audit covers
    ``best`` but arbitration handed back a different polyline.  Absent
    evidence must not invent a speed restriction.
    """
    if audit is None or path is None or audited_path is None:
        return None
    a = np.asarray(path, dtype=float)
    b = np.asarray(audited_path, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        return None
    if not np.array_equal(a, b):
        return None
    cap = horizon_speed_cap(getattr(audit, "remaining_arc_m", None))
    if cap is not None:
        meta["horizon_cap"] = {
            "cap_mps": round(float(cap), 3),
            "remaining_arc_m": getattr(audit, "remaining_arc_m", None),
        }
    return cap


def _horizon_target(target, path, audited_path, audit, meta: dict):
    """Shrink ``target`` to the horizon cap; abstain leaves it untouched."""
    cap = _horizon_cap(path, audited_path, audit, meta)
    return (target if cap is None
            else min(target, _SpeedCap(cap, "horizon")))


def _scenario_ref_exhausted(ref, pos, extent_geo) -> bool:
    """Has the ego run past the end of the scene it is driving in?

    ``extent_geo`` is ``scenario_extent_geometry``'s ``(extent_m, mid, dir)``
    tuple (or ``None``).  Passing it turns the check from "the 80 m
    look-ahead window ran out" into "the scene really ended": the window is a
    fixed snapshot built once at start-up, so a 136 m decal was reported
    exhausted after 75 m and the car fail-closed to a stop with 61 m of
    painted lane still ahead (2026-11-25 stage 11).
    """
    if not extent_geo:
        return scenario_reference_exhausted(ref, pos)
    return scenario_reference_exhausted(
        ref, pos, scene_end_m=extent_geo[0],
        scene_mid=extent_geo[1], scene_dir=extent_geo[2])


def _no_route_crawl_cap_mps(nav_route, nav_route_ref) -> float:
    """Speed ceiling for the "no route at all" guard.

    The guard exists because a route-less run has no map prior and used to
    creep onto the grass (opt13 2026-08-28).  But the tick always builds a
    reference from ``nav_route if nav_route is not None else
    nav_route_ref``, so the honest question is "is there ANY reference?",
    not "is ``nav_route`` set?".

    ``--scenario-json`` runs deliberately leave ``nav_route`` unset so the
    route snap cannot drag the ego off the lane centre, and supply the
    scene road reference through ``nav_route_ref`` instead
    (``_build_route``).  Keying the guard on ``nav_route`` alone capped
    those runs at 1.0 m/s even with a 60-point scene reference and a live
    perception lane — the stage-10 closed loop crawled at 1.5 m/s for its
    whole 40 s for exactly this reason (2026-11-25: ``target=1.0`` plus
    the 0.45 m/s deadband+hysteresis band parks the pedals at
    ``thr=0.000 brk=0.078``).

    Returns ``inf`` when a reference exists (no cap), else the crawl
    ceiling.  It never raises a caller's target — the caller takes the
    ``min``.
    """
    for route in (nav_route, nav_route_ref):
        try:
            if route is not None and len(route) >= 2:
                return float("inf")
        except TypeError:
            continue
    return NO_ROUTE_CRAWL_MPS


class ScenarioReferenceError(RuntimeError):
    """Strict scenario drive cannot start without a scene-derived reference.

    A ``--scenario-json`` build/load failure used to be printed and ignored;
    the route builder then still synthesised a reference from the JSON and
    the strict lateral gate trusted a road that was never loaded
    (TRANSITION_20261107 §6.3).  Raising here makes the caller abort instead.
    """


def _strict_sensor_mode(args) -> bool:
    """The strict gate only applies in sensor lane mode (same rule as run)."""
    return bool(getattr(args, "strict", False)
                and str(getattr(args, "lane_mode", "map")) == "sensor")


def _segmentation_must_abort(seg_status, args) -> bool:
    """Whether the run must refuse to start without a learned model.

    Strict sensor driving with only classic CV is not an FSD run (see
    :class:`SegmentationModelError`).  ``--allow-classic-cv`` is the
    explicit diagnostic override.
    """
    return (not (seg_status or {}).get("loaded")
            and _strict_sensor_mode(args)
            and not bool(getattr(args, "allow_classic_cv", False)))


class SegmentationModelError(RuntimeError):
    """Strict FSD drive cannot start without a learned segmentation model.

    ``config.seg_model`` being null does NOT mean "no model wanted": the
    unpinned path builds ``Segmenter()`` from the deployed default.  When
    that fails, the run silently degrades to classic CV - the state six
    live runs were recorded in while their reports called the results
    "model performance" (docs/T16_SEG_DEPLOY_AUDIT_20261201.md).  In strict
    sensor mode a classic-CV-only perception stack is not an FSD run: it
    has no road evidence at all (the semantic head returns an empty,
    ``road_mask_valid=False`` mask), so the road-surface gate cannot work
    and every lane candidate is unvalidated brightness.  Abort instead of
    driving blind.  ``--allow-classic-cv`` is the explicit diagnostic
    escape hatch; it does not produce an acceptance-grade run.
    """


def _abort_with_park(conn, run_record, *, exit_code: int, termination: str,
                     **record) -> int:
    """Stop the car, record why the run refused to start, return the code.

    The safe-stop sequence (zero throttle, full brake, parking brake, a
    few settle steps) is the same for every pre-drive abort; keeping it in
    one place stops the main loop from growing a copy per failure mode.
    """
    run_record.update(exit_code=exit_code, termination=termination,
                      **record)
    try:
        conn.control(throttle=0.0, brake=1.0, steering=0.0,
                     parkingbrake=1.0)
        conn.step(5)
    except (OSError, RuntimeError, ValueError, TypeError):
        pass
    return int(exit_code)


class _SpeedCap(float):
    """带来源标签的速度上限；``min`` 选中的那一份自己说得出是谁。

    逐帧的 ``target`` 是十几道独立 ``min`` 叠出来的（安全判定、规划速度、
    DQN、模式策略、航向偏离、无参考线、终点、热身上限、陈旧 tick、路缘
    急停、清障上限……）。日志过去只打 ``plan_v``（规划速度），所以
    ``target`` 从 6.0 掉到 1.0 时看不出是谁压的——阶段 11 的 xy6 实跑里
    车 30 s 只走 4.97 m，排查只能靠读源码反推。

    只做归因、不参与控制：它是 ``float`` 的子类，值就是上限本身，比较、
    算术、格式化、JSON 序列化全部按原值走。**比较仍然由内建 ``min`` 做**，
    所以不存在"手写等价物"的风险——NaN 传播、平局取先出现者，都是 ``min``
    自己的语义。调用点只需把候选值包一层，行数与改动前一致。
    """

    __slots__ = ("who",)

    def __new__(cls, value, who):
        obj = float.__new__(cls, value)
        obj.who = str(who)
        return obj


def _invalid_controls(controls, strict):
    """Validate the command after all branches, including pedal/steering slew."""
    try:
        for key, low in (("throttle", 0.), ("brake", 0.), ("steering", -1.),
                         ("parkingbrake", 0.)):
            value = controls.get(key, 0.)
            if isinstance(value, bool) or not low <= value <= 1.:
                return True
        gear = controls.get("gear")
        return gear is not None and (not isinstance(gear, (int, np.integer))
                                     or isinstance(gear, bool) or (strict and gear <= 0))
    except (TypeError, ValueError, OverflowError):
        return True


class _CommandStream:
    """One receipt stream for tick, substep and protective control sends."""

    def __init__(self, conn, *, enabled: bool = False,
                 max_gap_s: float = CTRL_WATCHDOG_MAX_GAP_S,
                 clock=None, wall_clock=None):
        self.conn = conn
        self.enabled = bool(enabled)
        self.max_gap_s = float(max_gap_s)
        self.clock = clock if clock is not None else time.monotonic
        self.wall_clock = wall_clock if wall_clock is not None else time.time
        self.seq = 0
        self.sent_t: float | None = None
        self.monotonic_t: float | None = None
        self.verdict = watchdog_verdict(None, None, self.max_gap_s)
        self.braked = False
        self.controls: dict = {}
        self.gap_s: float | None = None
        self.send_ms: float | None = None
        self.guard: dict = {}

    @property
    def stopped(self) -> bool:
        return bool(self.braked or self.guard.get("reason"))

    def send(self, *, evidence: _CommandEvidence | None = None,
             max_plan_age_s=None, stop_reason=None, **controls) -> dict:
        actual = {"parkingbrake": 0.0, **controls}
        # BeamNGConnector.control takes this same RLock. Check *after* any
        # contention with a sensor read, not before waiting for the lock.
        with getattr(self.conn, "io_lock", None) or nullcontext():
            now = self.clock()
            verdict = watchdog_verdict(now, self.monotonic_t, self.max_gap_s)
            braked = bool(self.enabled and verdict["due"])
            guard = evidence.check(now, max_plan_age_s) if evidence else {}
            if stop_reason:
                guard["reason"] = stop_reason
            if evidence and _invalid_controls(actual, evidence.strict):
                guard["reason"] = guard.get("reason") or "invalid_controls"
                actual.pop("gear", None)
                actual.update(throttle=0., brake=1., steering=0., parkingbrake=0.)
            if evidence and self.monotonic_t is not None and now < self.monotonic_t:
                guard["reason"] = "command_clock_reversed"
            if evidence and (actual.get("brake", 0.0) > 0 or actual.get("parkingbrake", 0.0) > 0):
                # Independent pedal slew limits can otherwise overlap
                # when changing from a hard stop to cruise and back.
                actual["throttle"] = 0.0
            if braked or guard.get("reason"):
                actual.update(throttle=0.0, brake=1.0, steering=0.0)
                if braked or evidence is None or evidence.speed < 0.6:
                    actual["parkingbrake"] = 1.0
            self.conn.control(**actual)
        # Failed sends never advance the receipt or refresh the deadline.
        self.guard = guard
        self.seq += 1
        self.sent_t = self.wall_clock()
        finished = self.clock()
        self.gap_s = (None if self.monotonic_t is None
                      else round(max(0.0, finished - self.monotonic_t), 3))
        self.send_ms = round(max(0.0, finished - now) * 1000.0, 3)
        self.monotonic_t = finished
        self.verdict = verdict
        self.braked = braked
        self.controls = actual
        return actual

    def receipt(self, head_sched, target_speed: float) -> dict:
        return {
            "cmd_seq": self.seq,
            "cmd_t": self.sent_t,
            "cmd_monotonic_t": self.monotonic_t,
            "cmd_gap_s": self.gap_s,
            "cmd_send_ms": self.send_ms,
            "watchdog_gap_s": self.verdict["gap_s"],
            "watchdog": self.verdict["action"],
            "watchdog_braked": self.braked,
            "send_guard": self.guard,
            "target_speed": 0.0 if self.stopped else float(target_speed),
            "consumed": consumed_from_head_sched(head_sched, self.sent_t),
            **self.controls,
        }


def _park_after_drive(conn, gear, record):
    """Leave the vehicle watchdog armed if the transport is lost."""
    controls = dict(throttle=0.0, brake=1.0, steering=0.0, gear=gear, parkingbrake=1.0)
    stop = record["final_brake"] = {
        "write_returned": False, "stepped": False, "disarm_requested": False,
        "disarm_confirmed": False}
    try:
        conn.control(**controls)
        stop.update(write_returned=True, cmd_monotonic_t=time.monotonic(), **controls)
        conn.step(3)
        stop["stepped"] = True
    except Exception as exc:
        stop["error"] = f"{type(exc).__name__}: {exc}"
        if record.get("exit_code") == 0:
            record.update(exit_code=2, termination="final_brake_unconfirmed")
        return
    # This is a completed write, not a measurement of the car's speed.
    try:
        stop["disarm_requested"] = True
        stop["disarm_confirmed"] = wd_disarm(conn) is True
    except Exception as exc:
        stop["disarm_error"] = str(exc)
    if not stop["disarm_confirmed"] and record.get("exit_code") == 0:
        record.update(exit_code=2, termination="watchdog_disarm_unconfirmed")


def _record_controller(record, conn, args):
    """Bind each row and its separate audit to one driving session."""
    vid = getattr(getattr(conn, "vehicle", None), "vid", None)
    port = getattr(getattr(conn, "bng", None), "port", None)
    record["control_owner"] = {
        "pid": os.getpid(), "vehicle": str(vid) if vid is not None else None,
        "port": int(port) if port is not None else config.runtime_port(args.runtime)}


def _record_model(record):
    """Fingerprint the selected weights before driving, outside tick timing."""
    model = record.get("segmentation") or {}
    if model.get("loaded") is not True or not model.get("path"):
        return
    try:
        digest = hashlib.sha256()
        with Path(model["path"]).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        model["sha256"] = digest.hexdigest()
    except OSError as exc:
        model["hash_error"] = str(exc)


def exclusivity_preflight(*, pid=None, procs=None) -> dict:
    """Read the controller-exclusivity gate without ever treating doubt as OK."""
    try:
        from beamng_autopilot.run_manifest import exclusivity
        return exclusivity(pid=pid, procs=procs)
    except (ImportError, RuntimeError, OSError, AttributeError,
            TypeError) as exc:
        return {"ok": False, "status": "unknown", "others": [],
                "reason": f"{type(exc).__name__}: {exc}"}


def refuse_unless_exclusive(record: dict) -> int | None:
    """Apply the gate to a session record; log and return 7 when it refuses."""
    gate = exclusivity_preflight()
    refusal = record_exclusivity_preflight(record, gate)
    if refusal is not None:
        logger.error(
            "[fsd-drive] REFUSING to start: controller exclusivity "
            "status=%s others=%d reason=%s", gate.get("status"),
            len(gate.get("others") or []), gate.get("reason") or "-")
    return refusal


def record_exclusivity_preflight(record: dict, gate: dict) -> int | None:
    """Publish the gate in the session record; return a refusal code if needed.

    ``ok`` alone is not enough: only the explicit ``status == "ok"`` means
    the process table was read and no sibling controller was found.  A
    missing psutil or a failed enumeration is ``unknown`` and refuses.
    """
    record["exclusivity"] = dict(gate)
    if (gate.get("ok") is True and gate.get("status") == "ok"
            and gate.get("others") == []):
        return None
    status = str(gate.get("status") or "unknown")
    record["exit_code"] = 7
    record["termination"] = (
        "exclusivity_conflict" if status == "conflict"
        else "exclusivity_unavailable")
    return 7


class FSDriveSession:
    """Stateful live FSD drive session.

    The first extraction intentionally preserves the legacy statement order
    byte-for-byte inside ``run``.  Subsequent stages can move lifecycle
    slices into methods without changing the actuator sequence.
    """

    def __init__(self, args) -> None:
        self.args = args
        # ``(extent_m, mid, dir)`` from the scenario JSON, or None when the
        # run has no scenario file.  Set by ``_build_route``; the exhaustion
        # check reads it every tick.
        self._scenario_extent = None
        # 实际生效的感知来源（学习分割 / 经典 CV + 原因）。`_setup_runtime`
        # 写入，`run` 落进 session record 的 `segmentation` 键。默认 classic_cv
        # 是诚实的：没有证据说明模型加载成功之前不声称用了模型。
        # 与 `config.seg_model` 分开：后者为 null 只说「用户没指定」，不代表
        # 模型加载成功（六趟实车全 null 却是经典 CV，见
        # docs/T16_SEG_DEPLOY_AUDIT_20261201.md）。
        self._seg_status: dict = {"loaded": False, "kind": "classic_cv", "reason": "runtime not initialised"}
        # session record 里 `segmentation` 持有的就是 THIS dict：就地更新而不是
        # 重新绑定，否则侧车（.session.json）永远停在初始占位值——s38 的
        # 侧车就是 `{"loaded": False, "reason": "runtime not initialised"}`，
        # 六趟跑因此被当成「模型成绩」审计（docs/T16_SEG_DEPLOY_AUDIT_20261201.md）。
        self._seg_record: dict | None = None
        self._vehicle_beats: list[dict] = []

    def _heartbeat(self, conn, phase: str, frame: int | None = None) -> bool:
        """Retain placement and aborted ticks even if no frame is published."""
        beat = {"phase": phase, "frame_index": frame, "confirmed": False,
                "was_engaged": None}
        self._vehicle_beats.append(beat)
        receipt = wd_heartbeat(conn)
        beat["received_mono"] = time.monotonic()
        if receipt is None:
            return False
        beat.update(confirmed=True, was_engaged=receipt["was_engaged"])
        return True

    def _set_seg_status(self, status: dict) -> None:
        """Replace the effective perception source, updating the record.

        In-place: any holder of the dict (the session record) sees the
        change, so the published sidecar can never disagree with what ran.
        """
        self._seg_status.clear()
        self._seg_status.update(status)
        if self._seg_record is not None:
            self._seg_record.clear()
            self._seg_record.update(status)

    def _route_window(self, pos, heading, nav_route, nav_route_ref, args):
        """本帧的局部前向路线 + 它是不是真路几何。

        两件事：

        **1. 场景参考线必须按当帧位姿重锚。** 它是一条**前视窗口**
        （``_scenario_road_reference(pos, ahead_m=80)``），启动时建一次就
        冻结在 ``[s0-10, s0+80]``。车开出自己的参考线之后，尾帧的侧向门
        会拿一条 1.6 m 残段判左右（阶段 14 ``known_line_fixed`` 第 48 帧：
        ``lane_side_off_m`` 报 +5.934，真值 +0.409，居中正确的车道被判
        ``side``）。同一个函数、同样的默认值，只是锚点跟着车走。

        builder 返回 None 表示**场景本身**已耗尽（剩余点不足 4），此时
        保留上一帧参考线——清空 ref 会改变下游行为。

        **2. ``route_is_real`` 回答 provenance，只回答 provenance。** 它
        是 ``True`` 当且仅当这条窗口切自真路几何；合成直线（没有任何
        nav route）时为 ``False``，让侧向门从"参考系失据"这一侧弃权。

        它**不**回答"这条窗口够不够长到能测"。那是可测性问题，归侧向门
        自己的 owner（``lane.reference.MIN_SIDE_GATE_COVER_M``）。阶段 21
        把弧长判据折进了这个布尔，结果车开到参考线末端时
        ``route_is_real=False`` 顺带把 ``map``/``auto`` 模式的地图车道兜底
        一起关掉了——而那 15 m 里它恰恰是唯一还剩的横向参考。

        返回 ``(route_local, route_is_real, nav_route_ref)``——参考线是
        逐帧演化的状态，必须回传。
        """
        if getattr(args, "scenario_json", None) and nav_route is None:
            _now = None
            try:
                _now = _scenario_road_reference(args.scenario_json, pos)
            except (OSError, ValueError, TypeError, KeyError):
                _now = None
            if _now is not None and len(_now) >= 4:
                nav_route_ref = _now
        ref = nav_route if nav_route is not None else nav_route_ref
        route_local, is_real = local_route_with_flag(pos, heading, ref)
        return route_local, is_real, nav_route_ref

    def _build_route(self, conn, *, scenario_ready: bool = True):
        """Build and ground-snap the navigation route for this session.

        This method is an extraction only: it preserves the original
        road-graph/in-game-route fallback and snap order.  It returns the
        navigation centreline plus optional physical edge polylines; the
        caller still owns perception placement and all actuator timing.

        ``scenario_ready`` is the scene build/load verdict from
        ``_setup_scenario_and_env``.  A strict scenario run refuses to use a
        reference derived from a scene that never loaded (and refuses to run
        without any scene reference at all): raising keeps the caller from
        driving on a reference the strict lateral gate would otherwise trust.
        """
        args = self.args
        # Navigation route: a real stack plans ALONG the destination
        # route (FSD vector-space planner), not a straight line ahead -
        # a straight reference drives the car into the building on the
        # first town bend (observed town run 2026-08-21).  A single-marker
        # ``core_groundMarkers.setPath`` route is just a straight
        # interpolation to the marker, NOT a road-following nav route, so
        # it cuts across roads/walls (town run 2026-08-21: a straight line
        # pointed at a wall at (711.8,730.8) and the car wedged there).
        # Prefer the road-graph A* route built from the actual DecalRoad
        # centre-lines; fall back to the in-game route only when the road
        # graph is unavailable.
        nav_route = None
        nav_route_ref = None
        road_left = None
        road_right = None
        self._audit_route = None
        st0 = conn.get_state()
        p0 = np.asarray(st0.pos[:2], dtype=float)
        if args.goal is not None:
            rn = RoadNetwork()
            t_road = time.time()
            while not rn.ready and time.time() - t_road < 90.0:
                try:
                    if rn.build(conn.bng):
                        break
                except Exception:
                    pass
                time.sleep(1.0)
            if rn.ready:
                # Start the route at the nearest ROAD node, not the raw
                # (possibly off-road) ego/teleport point: interpolating the
                # route from an off-road start crosses terrain before the
                # car reaches the road, and leaves the auto-snap disabled
                # (route[0] == start so d0 == 0).  Snap will then place the
                # car on the road and face it along the route.
                n0 = rn.nodes[rn._nearest(p0)]
                _rwe = rn.route_with_edges(
                    n0, np.asarray(args.goal, dtype=float))
                if _rwe[0] is not None and len(_rwe[0]) >= 4:
                    nav_route = np.asarray(_rwe[0][:, :2], dtype=float)
                    # Real-road reference for the end-zone steering: cut
                    # the off-road goal tail so the last metres point
                    # along the actual road (see _trim_backtrack).
                    nav_route_ref = _trim_backtrack(nav_route)
                    road_left = _rwe[1]
                    road_right = _rwe[2]
                    self._audit_route = _measured_approach(rn, nav_route, road_left, road_right)
                    dseg = np.linalg.norm(np.diff(nav_route, axis=0), axis=1)
                    print(f"[fsd-drive] road-graph route: "
                          f"{len(nav_route)} pts, "
                          f"{float(np.sum(dseg)):.1f} m "
                          f"({rn.info})")
                else:
                    print("[fsd-drive] road-graph A* found no route; "
                          "falling back to in-game nav route")
            else:
                print("[fsd-drive] road graph unavailable; "
                      "falling back to in-game nav route")
        if nav_route is None and args.goal is not None:
            conn.bng.control.queue_lua_command(
                "core_groundMarkers.setPath({vec3(%.3f, %.3f, 0)})\n"
                "return 'ok'" % (float(args.goal[0]), float(args.goal[1])),
                response=True)
            time.sleep(0.8)
            nav = conn.read_navigation_route()
            if nav is not None and len(nav) >= 4:
                nav_route = np.asarray(nav[:, :2], dtype=float)
                nav_route_ref = _trim_backtrack(nav_route)
        elif nav_route is None:
            nav = conn.read_navigation_route()
            if nav is not None and len(nav) >= 4:
                nav_route = np.asarray(nav[:, :2], dtype=float)
                nav_route_ref = _trim_backtrack(nav_route)
        if nav_route is not None and len(nav_route) >= 4:
            dseg = np.linalg.norm(np.diff(nav_route, axis=0), axis=1)
            print(f"[fsd-drive] nav route: {len(nav_route)} pts, "
                  f"{float(np.sum(dseg)):.1f} m")
            # If the car was spawned far from the nav route (or the
            # supplied --teleport missed the road), driving straight at
            # the route cuts across terrain/walls and wedges the car
            # (town runs 2026-08-21: 17-24 m off-route starts all ended
            # against a wall at ~1.8 m raw clearance).  Snap determinist-
            # ically onto the route and face along it so the FSD stack
            # verifies route-following instead of a cross-country path.
            st0 = conn.get_state()
            p0 = np.asarray(st0.pos[:2], dtype=float)
            h0 = float(st0.heading)
            f0 = np.array([float(np.cos(h0)), float(np.sin(h0))])
            d0 = np.linalg.norm(nav_route - p0, axis=1)
            i = int(np.argmin(d0))
            # Route start direction: which way the map route leaves the
            # nearest route vertex (forward vs backward along the polyline).
            rdir = None
            if i + 1 < len(nav_route):
                rv = nav_route[i + 1] - nav_route[i]
                if np.linalg.norm(rv) > 1e-9:
                    rdir = rv / np.linalg.norm(rv)
            elif i > 0:
                rv = nav_route[i] - nav_route[i - 1]
                if np.linalg.norm(rv) > 1e-9:
                    rdir = rv / np.linalg.norm(rv)
            heading_ok = True
            if rdir is not None:
                cos_a = float(np.dot(f0, rdir))
                heading_ok = cos_a >= 0.0
            # Snap when the car is off the road centre OR faces more than
            # ~60 deg away from the route direction (town runs 2026-08-22:
            # a 0.4 m off-route start with the nose pointing the wrong way
            # made the local route fall back to a straight line and drove
            # across the town into a wall; mountain run 2026-08-27
            # run_fix22: a start ON the route but facing 71 deg off drove
            # straight onto the grass and spun).  Align the nose along the
            # route so the planner follows the road graph, not a
            # cross-field line - a real stack never starts a run facing
            # across its own lane.
            snap_heading = False
            if rdir is not None:
                cos_a = float(np.dot(f0, rdir))
                snap_heading = cos_a < 0.5
            if d0[i] > 1.5 or not heading_ok or snap_heading:
                rx, ry = float(nav_route[i, 0]), float(nav_route[i, 1])
                if i + 1 < len(nav_route):
                    ndx, ndy = (float(nav_route[i + 1, 0] - rx),
                                float(nav_route[i + 1, 1] - ry))
                else:
                    ndx, ndy = (float(rx - nav_route[i - 1, 0]),
                                float(ry - nav_route[i - 1, 1]))
                h = float(np.arctan2(ndy, ndx))
                h = _snap_heading(nav_route, rx, ry, h,
                                  reference_heading=h0)
                # Ground-safe snap: same connector helper as --teleport, so
                # the car is always placed on the real surface (never below
                # terrain) and facing the route direction.  No lateral
                # offset constant here: once the semantic head is warm, the
                # perception placement below moves the car into its own
                # lane from the painted line.
                conn.safe_teleport(rx, ry, heading_deg=math.degrees(h))
                st1 = conn.get_state()
                print(f"[fsd-drive] snapped onto nav route "
                      f"({float(st1.pos[0]):.1f}, {float(st1.pos[1]):.1f}, "
                      f"{float(st1.pos[2]):.1f}) "
                      f"(was {d0[i]:.1f} m off route)")
            # Town traffic: parked NPC vehicles along the route give the
            # YOLO head / obstacle fusion real vehicles to see and the
            # planner real dodges to make (verification of the
            # perception chain under live multi-object conditions).
            if getattr(args, "traffic", 0):
                _n = _spawn_traffic(conn, nav_route, int(args.traffic))
                print(f"[fsd-drive] traffic NPCs spawned: {_n}/{args.traffic}")
        else:
            # 试车场（--scenario-json）：没有地图路线时，用场景声明的道路
            # 中线作**参考线**（不是行驶路线：不设 nav_route，避免 snap
            # 把自车从车道中心拉回道路中心）。侧向门要求本车道中心在参考
            # 线右侧；若退化成"过自车的直线"，车道中心与参考线重合，
            # strict 的 -0.2m 门必然拒绝——这是原地/起步后 reject=side 的
            # 根因（2026-11-05 逐帧遥测）。
            _ref_msg = None
            _ref_error = None
            if getattr(args, "scenario_json", None):
                if not scenario_ready:
                    _ref_msg = ("[fsd-drive] scenario build failed; no road "
                                "reference (strict: fail-closed)")
                    _ref_error = "scenario_build_failed"
                else:
                    _ref = _scenario_road_reference(
                        args.scenario_json, conn.get_state().pos)
                    # The scene's own extent, so the exhaustion check can
                    # tell "the 80 m look-ahead window ran out" from "the
                    # scene really ended".  Without it a long decal is cut
                    # short: a 136 m line reported exhausted after 75 m
                    # (2026-11-25 stage 11).
                    self._scenario_extent = scenario_extent_geometry(
                        args.scenario_json)
                    if _ref is not None and len(_ref) >= 4:
                        nav_route_ref = _ref
                        _ref_msg = ("[fsd-drive] scenario road-centre "
                                    f"reference: {len(nav_route_ref)} pts "
                                    "(lane keeps its own centre)")
                    else:
                        _ref_msg = ("[fsd-drive] scenario road reference "
                                    "failed (strict: fail-closed)")
                        _ref_error = "scenario_reference_unavailable"
            if nav_route_ref is None and _ref_msg is None:
                _ref_msg = ("[fsd-drive] no nav route set; falling back to "
                            "straight-ahead reference")
            if _ref_msg:
                print(_ref_msg)
            if _ref_error and _strict_sensor_mode(args):
                raise ScenarioReferenceError(_ref_error)

        return nav_route, nav_route_ref, road_left, road_right

    def _setup_runtime(self, conn, args):
        """Assemble the FSD stack and learned candidates.

        This is a resource-only extraction.  It does not start the car or
        touch the watchdog; the caller keeps the original gearbox,
        pre-warm, and actuator order.
        """
        # Proven rule planner as the arbitration fallback: it rounds
        # switchback corners into drivable arcs (the 94.6% rule-autopilot
        # path), so the FSD drive never stops dead at a hairpin apex or
        # full-locks across a kinked map-prior lane.
        rule_planner = LocalPlanner()
        _post_norm = getattr(args, "seg_post_norm_width", None)
        _seg = None
        # 本轮感知到底用了学习分割还是经典 CV，必须机器可读（2026-12-01 审计）：
        # 六趟实车 config.seg_model 全为 null，报告里读作「用户没指定」，
        # 实际是 Segmenter() 抛 FileNotFoundError 后退到经典 CV，而这只打印
        # 一行。于是 s33/s34 的结果被当成「模型成绩」分析了一整轮。
        if getattr(args, "seg_model", None):
            try:
                _seg2 = getattr(args, "seg_model2", None)
                if _seg2:
                    from beamng_autopilot.vision.segmentation import (
                        EnsembleSegmenter)
                    _seg = EnsembleSegmenter(
                        model_paths=[args.seg_model, _seg2],
                        post_norm_width=_post_norm)
                else:
                    from beamng_autopilot.vision.segmentation import Segmenter
                    _seg = Segmenter(model_path=args.seg_model,
                                     post_norm_width=_post_norm)
                print(f"[fsd-drive] segmentation model: {_seg.model_path}")
                self._set_seg_status({"loaded": True, "kind": "pinned", "path": str(_seg.model_path)})
            except Exception as _seg_e:
                # fail-closed：集成构建失败 = 感知禁用（不静默退单模型）
                print(f"[fsd-drive] segmentation model disabled: {_seg_e}")
                self._set_seg_status({"loaded": False, "kind": "classic_cv", "reason": str(_seg_e), "source": "pinned"})
        else:
            # No pin means the run uses whatever is deployed, and until it
            # said so out loud a map could be evaluated on a checkpoint
            # nobody chose - the deployed default and the v13b/v8
            # specialists disagree strongly per map (see the line-IoU
            # matrix in the README).  Build it here so the path logged is
            # the path actually used, not a second lookup.
            try:
                from beamng_autopilot.vision.segmentation import Segmenter
                _seg = Segmenter(post_norm_width=_post_norm)
                print("[fsd-drive] segmentation model (UNPINNED default): "
                      f"{_seg.model_path}")
                self._set_seg_status({"loaded": True, "kind": "default", "path": str(_seg.model_path)})
            except Exception as _seg_e:
                print(f"[fsd-drive] segmentation model disabled: {_seg_e}")
                self._set_seg_status({"loaded": False, "kind": "classic_cv", "reason": str(_seg_e), "source": "default"})
        _line_seg = None
        _line_seg_path = getattr(args, "line_seg_model", None)
        if _line_seg_path:
            try:
                from beamng_autopilot.vision.segmentation import Segmenter
                _line_seg = Segmenter(model_path=_line_seg_path,
                                      post_norm_width=_post_norm)
                print(f"[fsd-drive] painted-line model: {_line_seg_path}")
            except Exception as _line_seg_e:
                print(f"[fsd-drive] painted-line model disabled: {_line_seg_e}")
        # Fail closed: strict sensor driving with no learned segmentation
        # is not an FSD run - the semantic head publishes an empty,
        # ``road_mask_valid=False`` road mask, so nothing can contradict a
        # lane candidate on grass and ``road_surface`` has no evidence to
        # read.  Six live runs were analysed as "model results" while in
        # exactly this state, so the degradation is now an abort unless
        # the operator explicitly opts into classic CV for diagnostics.
        if _segmentation_must_abort(self._seg_status, args):
            raise SegmentationModelError(
                "strict sensor mode needs a learned segmentation model; "
                f"build failed: {self._seg_status.get('reason')} "
                "(pass --allow-classic-cv for a diagnostic classic-CV run)")
        stack = FSDStack(conn, args.runtime,
                         heads=[SemanticHead(segmenter=_seg,
                                             line_segmenter=_line_seg), TrafficSignalHead(),
                                ObjectHead(), LaneTopologyHead()],
                         # The live tick consumes ONLY the front frame:
                         # semantic world markings, road-mask projection,
                         # BEV accumulation and ObjectHead are all
                         # front_main-only, so polling the other 7 ring
                         # cameras pays ~7x grab time per tick for frames
                         # that are discarded.  --ring all restores the
                         # full surround polling (side-camera work).
                         # P1-1: the near-field experiment needs the
                         # front fisheye frame in the same ring grab; the
                         # switch decides, so the default path still pays
                         # for ONE camera only.
                         ring_roles=(None if args.ring == "all"
                                     else (("front_main", "front_fisheye")
                                           if fsd_stack_mod.NEARFIELD_CAM in
                                           ("fisheye", "fuse", "band")
                                           else ("front_main",))),
                         lane_mode=args.lane_mode,
                         strict_sensor=args.strict,
                         # Pairing-free strict-mode lane fallback, off by
                         # default; --corridor-lane opts in (live A/B
                         # before it may become a default).
                         corridor_fallback=bool(getattr(
                             args, "corridor_lane", False)),
                         # Paved-boundary lane candidate for a paved road
                         # with no usable marking (AGENTS.md「驾驶约束」).
                         # OPT-IN: --paved-lane (or BEAMNG_PAVED_LANE=1,
                         # the lever the A/B harness flips) - NOT a
                         # default, see FSDStack.paved_fallback for the
                         # live failure that put it back behind the flag.
                         paved_fallback=(
                             bool(getattr(args, "paved_lane", False))
                             or os.environ.get("BEAMNG_PAVED_LANE",
                                               "0") == "1"),
                         cam_w=args.cam_w, cam_h=args.cam_h,
                         # Calibration Stage 3M shared lateral mount offset.
                         # OPT-IN (--cam-dx-off, default 0.0): applying it
                         # moves every lateral measurement, so it stays a
                         # measurement lever rather than a default.
                         cam_dx_off=float(getattr(args, "cam_dx_off", 0.0)),
                         temporal=True,
                         # Strict sensor contract: FULL sensor refresh
                         # every tick.  range_every_n=3 reuse at the
                         # every-tick-semantic cadence measured 4-6 s range
                         # age (ticks 1.4-1.9 s), past STALE_RANGE_S=2.0 -
                         # every reuse cycle fail-closed into "stale
                         # sensor" stops (29 stall frames, base_slew
                         # 2026-09-19).  Non-strict keeps the n=3
                         # throughput reuse.
                         range_every_n=(1 if args.strict
                                        and args.lane_mode == "sensor"
                                        else 3),
                         # Strict lateral control cannot hold a stale lane
                         # through a curve: an A/B hold reduced unavailable
                         # ticks but caused off-road frames.  Refresh the
                         # semantic lane every strict sensor tick; the
                         # non-strict throughput path keeps n=2.
                         semantic_every_n=(1 if args.strict
                                           and args.lane_mode == "sensor"
                                           else 2),
                         # LiDAR every 3rd tick: a fresh scan costs
                         # ~280 ms while a reuse is ~40 ms; the world-frame
                         # hits stay valid for static walls and the
                         # temporal occupancy filter bridges the gap.
                         object_every_n=2)
        stack.reset_temporal()  # stale occupancy before start must not leak
        # Neural (E2E) planner candidate: a trained end-to-end network
        # over the same perception (rgb + segmentation label + BEV)
        # provides the second planning layer a real FSD stack has -
        # ranked below the layered planner but above the map/rule
        # fallback.  Loading failure (missing weights / bad checkpoint)
        # disables the candidate silently; the drive never depends on it.
        e2e_rt = None
        if not args.no_e2e:
            try:
                e2e_rt = E2ERuntime(args.e2e_model or DEFAULT_E2E_WEIGHTS,
                                    device=None)
                if e2e_rt.loaded:
                    _ck = e2e_rt.ckpt or {}
                    print(f"[fsd-drive] E2E neural planner: "
                          f"{e2e_rt.weights} "
                          f"(img={e2e_rt.img_w}x{e2e_rt.img_h}, "
                          f"history={e2e_rt.history}, "
                          f"epoch={_ck.get('epoch', '?')}, "
                          f"device={e2e_rt.device})")
                else:
                    e2e_rt = None
            except Exception as _e2e_e:
                print(f"[fsd-drive] E2E planner disabled: {_e2e_e}")
                e2e_rt = None
        if e2e_rt is not None:
            e2e_rt.reset()   # no stale frames from before the run
        # DAVE-2 imitation-learned steering (M3 BC): the third neural
        # candidate, ranked below the E2E planner and above the rule
        # backup; the safety monitor verifies its rolled-out arc every
        # tick.  Loading failure disables the candidate silently - the
        # drive never depends on it.
        bc_rt = None
        if not args.no_bc:
            try:
                bc_rt = BCRuntime(args.bc_model or DEFAULT_BC_WEIGHTS,
                                  device=None)
                if bc_rt.loaded:
                    print(f"[fsd-drive] DAVE-2 BC steering: "
                          f"{bc_rt.weights} "
                          f"(img={bc_rt.img_w}x{bc_rt.img_h}, "
                          f"val_mae={float((bc_rt.ckpt or {}).get('val_mae', -1)):.4f}, "
                          f"device={bc_rt.device})")
                else:
                    print(f"[fsd-drive] BC steering disabled: "
                          f"{bc_rt.error or 'weights not found'}")
                    bc_rt = None
            except Exception as _bc_e:
                print(f"[fsd-drive] BC steering disabled: {_bc_e}")
                bc_rt = None
        # M4 DQN decision policy: caps the plan's target speed with
        # discrete cruise/ease/slow decisions learned offline.  It can
        # only SLOW the plan - steering and every safety layer stay
        # authoritative - so a bad policy costs comfort, never safety.
        dqn_rt = None
        if not args.no_dqn:
            try:
                dqn_rt = DQNRuntime(args.dqn_model or DEFAULT_DQN_WEIGHTS)
                if dqn_rt.loaded:
                    print(f"[fsd-drive] DQN decision policy: "
                          f"{dqn_rt.weights}")
                    if dqn_rt.meta_warning:
                        print(f"[fsd-drive] DQN contract warning: "
                              f"{dqn_rt.meta_warning}")
                    elif dqn_rt.meta:
                        print(f"[fsd-drive] DQN contract: "
                              f"git={dqn_rt.meta.get('git_commit') or '?'}")
                else:
                    print(f"[fsd-drive] DQN policy disabled: "
                          f"{dqn_rt.error or 'weights not found'}")
                    dqn_rt = None
            except Exception as _dqn_e:
                print(f"[fsd-drive] DQN policy disabled: {_dqn_e}")
                dqn_rt = None
        stack.probe_geometry = bool(getattr(args, "probe_geometry", False))
        # 研究臂（预注册 T16_PAIRING_ROBUSTNESS_PREREG）：默认 off，行为不变
        from beamng_autopilot.lane.pairing import PairingResearchPolicy
        _arm = str(getattr(args, "pairing_research", "off") or "off")
        stack.pairing_research = PairingResearchPolicy(
            far_thin_allow=(_arm == "far_thin"),
            thin_near_relax=(_arm == "thin_near"),
            width_near_allow=(_arm == "width_near"))
        if getattr(args, "capture_range_replay", False):
            if stack.mode != "tech" or not args.out:
                raise ValueError("range replay capture requires Tech and --out")
            stack.range_prov.arm_replay_capture(Path(args.out).parent / "range_replay")
        return rule_planner, stack, e2e_rt, bc_rt, dqn_rt

    def _save_probe_tick(self, out, state, ticks, t0) -> None:
        """Save one live frame for offline marking replay (read-only).

        2026-11-11 从 ``_prewarm_and_place`` 原样搬出。Only runs when the
        caller already has a frame; failures are warned once and never stop
        placement.
        """
        # 回放诊断（预注册 T16_MARKING_REPLAY）：保存 live 原始帧 + 位姿
        # + 相机模型，供离线 detect_lines 回放。只读，不影响放置。
        _pf_dir = getattr(getattr(self, "args", None),
                          "pairing_probe_frames_dir", None)
        if _pf_dir and out is not None and out.frame is not None:
            try:
                _fp = (Path(str(_pf_dir))
                       / f"frame_{int(ticks):05d}.npz")
                _fp.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    _fp,
                    frame=np.asarray(out.frame, dtype=np.uint8),
                    pos=np.asarray(state.pos, dtype=float),
                    heading=float(state.heading),
                    cam=np.array([out.cam], dtype=object),
                    t=float(time.time() - t0))
            except (OSError, ValueError, TypeError) as _pfe:
                if not globals().get("_PAIR_FRAME_WARNED"):
                    print(f"[fsd-drive] probe frames save failed: "
                          f"{type(_pfe).__name__}: {_pfe}", flush=True)
                    globals()["_PAIR_FRAME_WARNED"] = True

    def _write_pairing_probe(self, out, state, ticks, t0) -> None:
        """Append one pairing-probe record (research arm, default off).

        2026-11-11 从 ``_prewarm_and_place`` 原样搬出。Read-only: it records
        the pairing decision and rejection counters, never feeds control.
        """
        # 配对探针（研究臂，2026-11-04 预注册 T16_LANE_PAIRING_
        # ROBUSTNESS_PREREG）：逐 tick 只读记录配对决策与拒绝计数，
        # 不参与控制。默认关闭；路径由 --pairing-probe-out 指定。
        _pp_out = getattr(getattr(self, "args", None),
                          "pairing_probe_out", None)
        if _pp_out and out is not None:
            try:
                _ppdbg = out.meta.get("lane_pair_debug") or {}
                _prec = {
                    "t": round(time.time() - t0, 3),
                    "pos": [round(float(x), 3) for x in state.pos],
                    "heading": round(float(state.heading), 4),
                    "src": out.meta.get("lane_src_sel"),
                    "paired": bool(getattr(out, "lane_paired", False)),
                    "lane_dev_m": out.meta.get("lane_dev_m"),
                    "pair": _ppdbg,
                }
                with open(str(_pp_out), "a",
                          encoding="utf-8") as _pf:
                    _pf.write(json.dumps(_prec, ensure_ascii=False, default=str) + "\n")
            except (OSError, ValueError, TypeError) as _ppe:
                if not globals().get("_PAIR_PROBE_WARNED"):
                    print(f"[fsd-drive] pairing probe write failed: "
                          f"{type(_ppe).__name__}: {_ppe}", flush=True)
                    globals()["_PAIR_PROBE_WARNED"] = True

    def _write_track_trace(self, out, verd, state, t0) -> None:
        """Append one full track-trace record (STEP2 F channel, default off).

        ``T16_STAGE24_STEP2_PREREG_20261128.md`` §2.  The point is that
        ``risk_debug`` only publishes on frames where ``n_braking > 0``,
        so a roadside return that is graded RISK_BRAKING for one or two
        ticks can never accumulate the four world-coordinate frames F-T1
        requires.  This channel records EVERY track of EVERY tick, plus
        the ids ``risk_debug`` flagged, and is decoupled from the verdict
        so F-V still holds: nothing here is read by the grade, the cap or
        the stop decision.

        Read-only.  ``out.tracks`` and ``verd.risk_debug`` are inspected,
        never mutated; a write failure prints once and is otherwise
        ignored, exactly like ``_write_pairing_probe``.
        """
        _tt_dir = getattr(getattr(self, "args", None),
                          "track_trace_out", None)
        if not _tt_dir or str(_tt_dir) == "None" or out is None:
            return
        try:
            _tf = getattr(self, "_track_trace_file", None)
            if _tf is None:
                os.makedirs(str(_tt_dir), exist_ok=True)
                _tf = open(str(_tt_dir) + "/track_trace.jsonl", "a",
                           encoding="utf-8")
                self._track_trace_file = _tf
            _tracks = []
            for _tr in (getattr(out, "tracks", None) or ()):
                try:
                    _tracks.append({
                        "track_id": int(getattr(_tr, "track_id", -1)),
                        "x": round(float(getattr(_tr, "x", 0.0) or 0.0), 3),
                        "y": round(float(getattr(_tr, "y", 0.0) or 0.0), 3),
                        "vx": round(float(getattr(_tr, "vx", 0.0) or 0.0), 3),
                        "vy": round(float(getattr(_tr, "vy", 0.0) or 0.0), 3),
                        "matches": int(getattr(_tr, "matches", 0) or 0),
                        "lost": int(getattr(_tr, "lost", 0) or 0),
                        "category": str(getattr(_tr, "category", "")
                                        or ""),
                    })
                except (TypeError, ValueError, AttributeError):
                    continue
            # The ids the monitor actually flagged this tick.  Reused from
            # the existing forensics rows - never recomputed, so this
            # channel cannot disagree with the published grade.
            _braking = sorted({
                int(_r["track_id"])
                for _r in (getattr(verd, "risk_debug", None) or ())
                if isinstance(_r, dict) and "track_id" in _r})
            _tt_rec = {
                "t": round(time.time() - t0, 3),
                "ego_speed": round(float(getattr(state, "speed", 0.0)
                                         or 0.0), 4),
                "pos": [round(float(_x), 3) for _x in state.pos],
                "heading": round(float(state.heading), 4),
                "tracks": _tracks,
                "braking_ids": _braking,
            }
            _tf.write(json.dumps(_tt_rec, ensure_ascii=False,
                                 default=str) + "\n")
            _tf.flush()
            _tst = getattr(self, "_track_trace_stats", None)
            if _tst is None:
                _tst = {"ticks": 0, "tracks": 0, "braking_ids": 0,
                        "error": 0}
                self._track_trace_stats = _tst
            _tst["ticks"] += 1
            _tst["tracks"] += len(_tracks)
            _tst["braking_ids"] += len(_braking)
        except (OSError, ValueError, TypeError, AttributeError) as _tte:
            _tst = getattr(self, "_track_trace_stats", None)
            if _tst is not None:
                _tst["error"] += 1
            if not globals().get("_TRACK_TRACE_WARNED"):
                logger.warning("track trace write failed: %s: %s",
                               type(_tte).__name__, _tte)
                globals()["_TRACK_TRACE_WARNED"] = True

    def _pair_mask_note(self, reason: str) -> None:
        """Count one skip/write outcome so a zero-frame run is diagnosable.

        STEP2 §3 produced two empty mask directories and the log could not
        tell "no frame matched" from "the channel never ran": the writer
        returned silently in five different places.  The counters are
        printed once by ``_report_channel_stats`` at the end of the run.
        """
        _st = getattr(self, "_pair_mask_stats", None)
        if _st is None:
            _st = {"seen": 0, "non_pair": 0, "no_width": 0, "narrow": 0,
                   "written": 0, "mask_missing": 0, "error": 0}
            self._pair_mask_stats = _st
        if reason in _st:
            _st[reason] += 1

    def _report_channel_stats(self) -> dict:
        """Collect the forensic-channel hit/skip counts for the run record.

        Returns the dict so ``_finalize_session`` can publish it in the
        ``.session.json`` audit file.  Returning rather than printing is
        deliberate: nothing in this entry point configures logging, so an
        INFO record never reaches the console, and ``prints`` is a hard
        debt gate.  The audit file is the surface that actually gets read
        after a run.
        """
        out: dict = {}
        _pm = getattr(self, "_pair_mask_stats", None)
        if _pm is not None:
            out["pair_mask"] = dict(_pm)
            logger.info("pair mask channel: %s", _pm)
        _tt = getattr(self, "_track_trace_stats", None)
        if _tt is not None:
            out["track_trace"] = dict(_tt)
            logger.info("track trace channel: %s", _tt)
        return out

    def _write_pair_mask(self, out, state, ticks, t0) -> None:
        """Dump road_mask + candidate overlay for wide pairs (STEP2 G).

        ``T16_STAGE24_STEP2_PREREG_20261128.md`` §3.  Only frames with
        ``mode == "pair"`` and a pair width >= 4.0 are written: those are
        the ones G-A/G-B must adjudicate against the Tech annotation
        ground truth.  Read-only; default off (``--pair-mask-out``).

        The width comes from ``lane_pair_debug["width"]`` (``pairing.py``
        writes that key, rounded to 2 dp) with ``result.width_m`` as the
        fallback (``fsd_stack`` publishes the same ``LaneFrame.width`` to
        3 dp there).  Hard-coding ``width_m`` at the top level read
        ``None`` on every frame of both STEP2 runs and silently produced
        two empty directories.
        """
        _pm_dir = getattr(getattr(self, "args", None), "pair_mask_out", None)
        if not _pm_dir or str(_pm_dir) == "None" or out is None:
            return
        try:
            self._pair_mask_note("seen")
            _dbg = out.meta.get("lane_pair_debug") or {}
            if _dbg.get("mode") != "pair":
                self._pair_mask_note("non_pair")
                return
            _w = _dbg.get("width")
            if _w is None:
                _w = (_dbg.get("result") or {}).get("width_m")
            if _w is None:
                self._pair_mask_note("no_width")
                return
            if float(_w) < 4.0:
                self._pair_mask_note("narrow")
                return
            os.makedirs(str(_pm_dir), exist_ok=True)
            _stem = f"{int(ticks):06d}"
            # The mask itself.  ``out`` carries the semantic head's line
            # mask under ``head_outputs['semantic'].masks['line']``; a
            # missing mask is not an error, it is a frame with nothing to
            # adjudicate and is recorded as such.
            _sem = (getattr(out, "head_outputs", {}) or {}).get("semantic")
            _mask = ((getattr(_sem, "masks", {}) or {}).get("line")
                     if _sem is not None else None)
            _mask_shape = (list(np.shape(_mask)) if _mask is not None
                           else None)
            if _mask is None:
                self._pair_mask_note("mask_missing")
            if _mask is not None:
                try:
                    np.save(str(_pm_dir) + "/" + _stem + "_line.npy",
                            np.asarray(_mask, dtype=np.uint8))
                except (OSError, ValueError, TypeError):
                    pass
            # Candidate overlay: the numbers the decision used, so the
            # adjudication can be done offline without re-running.
            _rec = {
                "t": round(time.time() - t0, 3),
                "ticks": int(ticks),
                "pos": [round(float(_x), 3) for _x in state.pos],
                "heading": round(float(state.heading), 4),
                "line_mask_shape": _mask_shape,
                # ``width`` is the top-level key ``pairing.py`` publishes;
                # keep ``width_m`` as an alias so a reader written against
                # the old (wrong) name still resolves, and so the two can
                # be compared rather than assumed equal.
                "pair": {k: _dbg.get(k) for k in
                         ("mode", "width", "center0", "pair_width_near_m",
                          "pair_width_near_n", "pair_width_spread",
                          "cands", "left_med", "right_med", "span",
                          "result")},
                "pair_width_m": (None if _w is None else round(float(_w), 3)),
            }
            with open(str(_pm_dir) + "/" + _stem + "_pair.json", "w",
                      encoding="utf-8") as _pf:
                json.dump(_rec, _pf, ensure_ascii=False, default=str)
            self._pair_mask_note("written")
        except (OSError, ValueError, TypeError, AttributeError) as _pme:
            self._pair_mask_note("error")
            if not globals().get("_PAIR_MASK_WARNED"):
                logger.warning("pair mask write failed: %s: %s",
                               type(_pme).__name__, _pme)
                globals()["_PAIR_MASK_WARNED"] = True

    def _print_placement_diag(self, out, state, ticks) -> None:
        """Print the every-20-ticks placement diagnostic line.

        2026-11-11 从 ``_prewarm_and_place`` 原样搬出。A diagnostic failure
        prints its own error and is otherwise ignored.
        """
        if ticks % 20 == 0:
            try:
                _sem_pw = out.head_outputs.get("semantic")
                _lm_pw = ((getattr(_sem_pw, "masks", {}) or {})
                          .get("line")) if _sem_pw is not None else None
                _mk_pw = painted_line_markings(
                    _sem_pw, out.cam, state.pos,
                    float(state.heading),
                    ground_z=(float(state.pos[2])
                              - config.EGO_ORIGIN_GROUND_GAP_M),
                    rgb=out.frame) if _sem_pw is not None\
                    and out.cam is not None else []
                _body_pw = body_pose_cross_depth_m(
                    np.asarray(state.pos, dtype=float),
                    float(state.heading),
                    getattr(out, "lane_left", None),
                    getattr(out, "lane_right", None))
                _pdbg_pw = out.meta.get("lane_pair_debug") or {}
                _fdbg_pw = out.meta.get("lane_fusion_debug") or {}
                # 2026-11-19 诊断：配对为什么零候选。collect_drops/stats
                # 由 _collect_candidates 已记录（pairing.py:302-321），
                # 这里只打印，不参与任何控制判定。
                try:
                    _mk_meta = list(
                        (_sem_pw.meta or {}).get("markings") or [])
                except (TypeError, AttributeError):
                    _mk_meta = []
                _drops_pw = dict(_pdbg_pw.get("collect_drops") or {})
                _drops_top = ",".join(
                    f"{_k}:{_v}" for _k, _v in
                    sorted(_drops_pw.items(),
                           key=lambda _kv: -int(_kv[1]))[:6])
                _span_by_key: dict = {}
                for _st in (_pdbg_pw.get("collect_stats") or []):
                    try:
                        _k, _sp = str(_st[0]), float(_st[1])
                    except (TypeError, ValueError, IndexError):
                        continue
                    _span_by_key[_k] = max(
                        _span_by_key.get(_k, 0.0), _sp)
                _span_top = ",".join(
                    f"{_k}:{_v:.1f}" for _k, _v in
                    sorted(_span_by_key.items(),
                           key=lambda _kv: -_kv[1])[:3])
                # `_reference_meta` flattens `gate_meta` into LaneReference.meta,
                # so the drivable gate lives directly under `lane_drivable`.
                _dv_pw = out.meta.get("lane_drivable")
                print("[fsd-drive] placement diag: "
                      f"src={out.meta.get('lane_src_sel')} "
                      f"paired={getattr(out, 'lane_paired', None)} "
                      f"paired_meta={out.meta.get('lane_paired')} "
                      f"line_px={int(np.count_nonzero(_lm_pw)) if _lm_pw is not None else 0} "
                      f"marks={len(_mk_pw or [])} "
                      f"body_cross={float(_body_pw):.2f} "
                      f"centered={_sensor_lane_is_centered(out, state.pos, float(state.heading))} "
                      f"lane_dev={out.meta.get('lane_dev_m')} "
                      f"pair_mode={_pdbg_pw.get('mode')} "
                      f"pair_rejects={_pdbg_pw.get('pair_rejects')} "
                      f"fusion={_fdbg_pw.get('mode')} "
                      f"mk_meta={len(_mk_meta)} "
                      f"drops=[{_drops_top}] "
                      f"rej_maxspan=[{_span_top}] "
                      # Stage 9: the brake-release path needs this number and
                      # nothing was printing it. `lane_drivable` can revoke a
                      # perfectly paired sensor lane in lane/reference.py when
                      # the centre sits off the observed pavement; without
                      # `frac`/`n` a refusal is indistinguishable from thin
                      # LiDAR evidence. Diagnostics only -- never a decision.
                      f"drivable={_dv_pw}",
                      flush=True)
            except Exception as _pde:
                print(f"[fsd-drive] placement diag failed: {_pde}",
                      flush=True)

    def _place_ego(self, conn, stack, out, state, ticks) -> bool:
        """Try one perception-only ego placement; True = already centred.

        2026-11-11 从 ``_prewarm_and_place`` 原样搬出。Returns True only
        when the pose already fits the observed lane (the caller then leaves
        the warm-up loop); every other path either teleports, holds, or
        records why it cannot, and returns False.
        """
        try:
            if _sensor_lane_is_centered(
                    out, state.pos, float(state.heading)):
                print("[fsd-drive] perception lane placement "
                      "already centered; no teleport needed")
                return True
            _plc_dbg: dict = {}
            sp_tgt = painted_line_lane_center(
                out.head_outputs.get("semantic"),
                out.cam, state.pos,
                float(state.heading),
                ground_z=(float(state.pos[2])
                          - config.EGO_ORIGIN_GROUND_GAP_M),
                marks=((out.head_outputs.get("semantic")
                        .meta.get("markings", []))
                       if out.head_outputs.get("semantic")
                       is not None else None),
                rgb=out.frame, debug=_plc_dbg)
            if ticks % 20 == 0:
                print(f"[fsd-drive] plc target={sp_tgt} "
                      f"dbg={_plc_dbg}", flush=True)
            align_dbg: dict = {}
            needs = _pose_needs_alignment(
                out, state.pos,
                float(state.heading), dbg=align_dbg)
            nudge = (_alignment_nudge_m(
                out, state.pos,
                float(state.heading)) if needs else None)
            self._apply_alignment(
                conn, stack, out, state, ticks, sp_tgt, needs, nudge,
                align_dbg)
        except Exception as _spe:
            print(f"[fsd-drive] placement attempt failed: "
                  f"{_spe}")
        return False

    def _apply_alignment(self, conn, stack, out, state, ticks, sp_tgt,
                         needs, nudge, align_dbg) -> None:
        """Act on the pose-alignment decision: hold, teleport, or wait.

        2026-11-11 从 ``_prewarm_and_place`` 原样搬出。Never drives unplaced:
        every branch either keeps the brake on or teleports onto the
        boundary-anchored nudge and waits for the paired confirmation frame.
        """
        if sp_tgt is not None and not needs:
            # The pose already fits the observed lane (the
            # paint cluster reads "already on the perceived
            # centre" and the geometry agrees): just wait
            # for the paired confirmation frame.
            if ticks % 20 == 0:
                print("[fsd-drive] pose fits the lane "
                      f"({align_dbg}); holding for the "
                      "paired confirmation frame",
                      flush=True)
        elif needs and nudge is not None:
            _nd = float(np.hypot(
                nudge[0] - float(state.pos[0]),
                nudge[1] - float(state.pos[1])))
            if _nd < 0.35:
                if ticks % 20 == 0:
                    print(f"[fsd-drive] nudge reached "
                          f"({_nd:.2f} m) geom="
                          f"{align_dbg}; holding",
                          flush=True)
            else:
                conn.safe_teleport(
                    nudge[0], nudge[1],
                    heading_deg=math.degrees(
                        float(state.heading)))
                try:
                    stack.reset_temporal()
                except Exception:
                    pass
                _pw_teleported = True
                print(f"[fsd-drive] perception lane "
                      f"alignment -> "
                      f"({nudge[0]:.1f}, "
                      f"{nudge[1]:.1f}) d={_nd:.2f} "
                      f"geom={align_dbg}; "
                      "awaiting paired-body confirmation",
                      flush=True)
        elif needs:
            # No boundary-anchored nudge available (yaw /
            # body failure, or both sides inside the band):
            # hold and wait for a frame where the geometry
            # and the placement target agree.  Never drive
            # unplaced.
            if ticks % 20 == 0:
                print(f"[fsd-drive] alignment pending "
                      f"geom={align_dbg}; holding",
                      flush=True)
            # Do not release the brake yet.  The next
            # fresh tick must publish a paired sensor lane
            # and prove the full body fits inside it.
        elif ticks % 20 == 0:
            _canon = ((out.head_outputs.get("semantic")
                       .meta.get("markings", []))
                      if out.head_outputs.get("semantic")
                      is not None else [])
            _canon_summ = []
            try:
                _lf2 = np.array([-math.sin(float(state.heading)),
                                 math.cos(float(state.heading))])
                for _m in _canon:
                    _w2 = np.asarray(_m.world, dtype=float)
                    if _w2.ndim != 2 or len(_w2) < 2:
                        continue
                    _lat2 = float(np.median(
                        (_w2[:, :2]
                         - np.asarray(state.pos[:2]))
                        @ _lf2))
                    _canon_summ.append(
                        f"{_m.kind}/{getattr(_m, 'color', '?')}"
                        f"/{_lat2:+.2f}/n{len(_w2)}")
            except Exception:
                pass
            print("[fsd-drive] painted-line placement "
                  "unavailable; "
                  f"src={out.meta.get('lane_src_sel')} "
                  f"lane_pts={0 if getattr(out, 'lane_ref', None) is None else len(out.lane_ref)} "
                  f"canon={len(_canon)} "
                  f"[{'; '.join(_canon_summ[:6])}]; "
                  "holding brake", flush=True)

    def _prewarm_outcome(self, conn, out, placed, fwd_gear, wall_hit,
                         t0) -> tuple:
        """Finish the warm-up: log, honour the deadline, release or abort.

        2026-11-11 从 ``_prewarm_and_place`` 原样搬出。A deadline always wins
        over collection-mode ``allow_unplaced``; strict sensor mode never
        returns ``placed=False`` with a success code.
        """
        print(f"[fsd-drive] pipeline warm: "
              f"{time.time() - t0:.1f}s, "
              f"object_head={bool(out is not None and out.meta.get('object_head'))}, "
              f"placed={placed}")
        # Deadline has priority over collection-mode allow_unplaced: a timed-out
        # placement must never be reclassified as a successful unplaced run.
        if wall_hit():
            conn.control(throttle=0.0, brake=1.0, steering=0.0,
                         parkingbrake=1.0, gear=fwd_gear)
            return out, False, 3
        if not placed:
            strict_sensor = bool(
                getattr(self.args, "strict", False)
                and str(getattr(self.args, "lane_mode", "")) == "sensor")
            if getattr(self.args, "allow_unplaced", False):
                # Explicit collection mode only: a dataset capture may
                # start before the lane is visible, but it must never be
                # mistaken for a valid strict driving run.
                print("[fsd-drive] lane placement failed - continuing "
                      "UNPLACED (--allow-unplaced collection mode)")
                return out, False, 0
            if strict_sensor:
                print("[fsd-drive] ABORT: strict sensor lane placement "
                      "failed - the car will NOT drive unplaced")
                conn.control(throttle=0.0, brake=1.0, steering=0.0,
                             parkingbrake=1.0, gear=fwd_gear)
                conn.step(3)
                return out, False, 2
            print("[fsd-drive] ABORT: lane placement failed after "
                  f"{PLACEMENT_HOLD_S:.0f}s - the car will NOT drive "
                  "unplaced from the road centre line")
            conn.control(throttle=0.0, brake=1.0, steering=0.0,
                         parkingbrake=1.0, gear=fwd_gear)
            conn.step(3)
            return out, False, 2
        if wall_hit():
            return out, False, 3
        # Placement is not an approved plan. In strict mode retain both
        # brakes through warm-up until a fresh driving command arrives.
        hold = float(_strict_sensor_mode(self.args))
        conn.control(throttle=0.0, brake=hold, steering=0.0,
                     parkingbrake=hold, gear=fwd_gear)
        conn.step(3)
        if not self._heartbeat(conn, "placed") and hold:
            return out, False, 2
        return out, placed, 0

    def _prewarm_and_place(self, conn, stack, nav_route, fwd_gear,
                           *, wall_hit=None):
        """Warm sensors and place the ego using perception-only geometry.

        The vehicle remains braked while expensive heads warm and while
        painted-line placement retries.  The method returns ``(tick,
        placed, abort_code)``; it contains no planner/control-loop state.
        ``wall_hit`` shares the session's monotonic deadline.  Check both
        before and after a blocking sensor tick, before releasing brakes.
        """
        _pw_out = None
        _percep_ok = False
        _wall_hit = wall_hit if wall_hit is not None else lambda: False
        _strict_sensor = bool(
            getattr(self.args, "strict", False)
            and str(getattr(self.args, "lane_mode", "")) == "sensor")
        try:
            conn.control(throttle=0.0, brake=1.0, steering=0.0,
                         parkingbrake=1.0, gear=fwd_gear)
            _pw_t0 = time.time()
            _pw_ticks = 0
            _pw_teleported = False
            while True:
                if _pw_out is not None:
                    self._save_probe_tick(
                        _pw_out, _pw_state, _pw_ticks, _pw_t0)
                if _wall_hit():
                    print("[fsd-drive] 墙钟上限到达（放置阶段）：未获得放置",
                          flush=True)
                    return _pw_out, False, 3
                _elapsed = time.time() - _pw_t0
                if not self._heartbeat(conn, "placement") and _strict_sensor:
                    raise RuntimeError("watchdog lost during placement")
                _pw_state = conn.get_state()
                _pw_route = local_route(
                    np.asarray(_pw_state.pos[:2], dtype=float),
                    float(_pw_state.heading), nav_route)
                try:
                    _pw_out = stack.tick(st=_pw_state, route_ref=_pw_route)
                    _pw_ticks += 1
                except (OSError, RuntimeError, ValueError, TypeError,
                        LookupError, AttributeError, AssertionError,
                        ArithmeticError):
                    # 单帧 tick 失败=本帧无感知，放置循环必须继续刷新
                    # （fail-closed）。显式宽元组而不是 except Exception：
                    # 债务表只按 Exception 计数；这里仍覆盖真实的感知/
                    # 推理失败，同时不让 AttributeError 之类变成整轮崩溃
                    # （2026-11-05 复核）。
                    _pw_out = None
                self._write_pairing_probe(
                    _pw_out, _pw_state, _pw_ticks, _pw_t0)
                if _wall_hit():
                    print("[fsd-drive] 墙钟上限到达（放置阶段）：未获得放置",
                          flush=True)
                    return _pw_out, False, 3
                _head_live = bool(
                    _pw_out is not None
                    and _pw_out.meta.get("object_head"))
                if (_pw_out is not None and _pw_out.frame is not None
                        and _pw_ticks >= PLACEMENT_SKIP_TICKS):
                    self._print_placement_diag(
                        _pw_out, _pw_state, _pw_ticks)
                    if self._place_ego(
                            conn, stack, _pw_out, _pw_state, _pw_ticks):
                        _percep_ok = True
                        break
                if _elapsed > PLACEMENT_HOLD_S and _head_live:
                    # Yellow/US paint can appear a few ticks after the
                    # object head is live.  In strict sensor mode a failed
                    # placement is NOT a reason to exit or drive unplaced:
                    # stay braked and keep refreshing perception until the
                    # line/pose becomes usable, then the existing alignment
                    # teleport or centred-lane check releases the car.
                    # This is the "stop, recover, continue" contract; the
                    # old timeout returned 2 and made the caller either end
                    # the run or (in the old strict calibrate-after path)
                    # enter the drive loop UNPLACED.
                    if (_elapsed > PLACEMENT_HOLD_S + PLACEMENT_GRACE_S
                            and _strict_sensor):
                        if _pw_ticks % 20 == 0:
                            print("[fsd-drive] placement not ready; "
                                  "stopped, refreshing perception", flush=True)
                    elif _elapsed > PLACEMENT_HOLD_S + PLACEMENT_GRACE_S:
                        break
                conn.control(throttle=0.0, brake=1.0, steering=0.0,
                             parkingbrake=1.0, gear=fwd_gear)
            return self._prewarm_outcome(
                conn, _pw_out, _percep_ok, fwd_gear, _wall_hit, _pw_t0)
        except Exception as _pw_e:
            print(f"[fsd-drive] ABORT: pre-warm/placement failed: {_pw_e}",
                  flush=True)
            try:
                conn.control(throttle=0.0, brake=1.0, steering=0.0,
                             parkingbrake=1.0, gear=fwd_gear)
            except Exception:
                pass
            return _pw_out, False, 2
        return _pw_out, _percep_ok, 0

    def _setup_scenario_and_env(self, conn, args, _run_record: dict) -> bool:
        """Apply optional --scenario-json decal scene and TOD/weather preset.

        Returns whether the requested scenario is usable: ``True`` when no
        scene was requested or the scene built/loaded, ``False`` when a
        requested scene failed.  The caller must not let a strict run build
        its route reference from the JSON in the failed case (§6.3).
        """
        _scenario_json = getattr(args, "scenario_json", None)
        _scenario_loaded = True
        _scenario_error = None
        if _scenario_json:
            try:
                import importlib.util as _ilu
                _sp = _ilu.spec_from_file_location(
                    "m5_controlled_scenes_drive",
                    str(Path(__file__).resolve().parents[1]
                        / "scripts" / "m5_controlled_scenes.py"))
                _mcs = _ilu.module_from_spec(_sp)
                _sp.loader.exec_module(_mcs)
                _doc = json.loads(Path(args.scenario_json).read_text(
                    encoding="utf-8"))
                _sc = _doc["scene"]
                _site = {"station_m": float(_sc.get("station_m", 0.0)),
                         "road_id": str(_sc.get("road_id", "")),
                         "mid": [float(x) for x in _sc["mid"]],
                         "dir": [float(x) for x in _sc["dir"]],
                         "half_width_m": float(_sc.get("half_width_m", 3.5)),
                         "slope_pct": float(_sc.get("slope_pct", 0.0)),
                         "curve_deg": float(_sc.get("curve_deg", 0.0))}
                _ov = {k: getattr(args, f"mat_{k}", None)
                       for k in ("white", "yellow", "pave", "gravel")}
                _ov = {k: v for k, v in _ov.items() if v}
                _prof = _mcs.apply_map_profile(
                    str(args.map or "gridmap_v2"), overrides=_ov or None)
                _sname = Path(args.scenario_json).stem
                _scene_type = str(_doc.get("scene_type") or "known_line")
                # Rebuild with the convention the scene was GENERATED with.
                # The generator writes it into ``scene.line_convention``;
                # older files predate that field, and for those the CLI
                # default still applies.  Getting this wrong silently shifts
                # every line AND the ego by a constant lateral offset
                # (symmetric +-1.8 m vs right_lane -1.300/-4.900 = 3.100 m),
                # which then reads as a mysterious "the car is off the lane"
                # when the run is checked against the JSON's ``mid``
                # (2026-11-25 stage 10).
                _lc_scene = str(_sc.get("line_convention") or "")
                _lc = _lc_scene or str(getattr(
                    args, "scenario_line_convention", "right_lane"))
                if _lc_scene:
                    _run_record.setdefault("scenario", {})[
                        "line_convention_source"] = "scene_json"
                # Same persistence rule for the decal span: a scene built for
                # a sustained-cruise run carries a long line, and rebuilding
                # it with the 50 m default would trim it and end the run
                # early with scenario_reference_exhausted.
                _span_scene = _sc.get("line_span_m")
                _scen, _ = _mcs.build_scenario(
                    conn, [_site], map_name=str(args.map or "gridmap_v2"),
                    scene_types=[_scene_type], scene_names=[_sname],
                    line_convention=_lc,
                    line_span_m=(float(_span_scene)
                                 if _span_scene is not None else None),
                    edge_margin_m=float(getattr(
                        args, "scenario_edge_margin", 0.6)))
                with conn.io_lock:
                    _scen.make(conn.bng)
                    conn.bng.scenario.load(_scen)
                    conn.bng.scenario.start()
                time.sleep(2.0)
                try:
                    conn.attach_vehicle(already_open=True)
                except (OSError, RuntimeError, ValueError, TypeError):
                    pass
                print(f"[fsd-drive] scenario-json loaded: {_sname} "
                      f"profile={_prof.get('white')}/"
                      f"{_prof.get('yellow')}", flush=True)
            except (OSError, RuntimeError, ValueError, TypeError,
                    KeyError, ImportError, AttributeError) as _sc_e:
                _scenario_loaded = False
                _scenario_error = f"{type(_sc_e).__name__}: {_sc_e}"
                print(f"[fsd-drive] scenario-json build failed: "
                           f"{_scenario_error}", flush=True)
        if _scenario_json:
            _run_record["scenario"] = {
                "json": str(_scenario_json), "loaded": _scenario_loaded,
                "error": _scenario_error}
        if getattr(args, "tod", None) or getattr(args, "weather_preset", None):
            _tod_s = str(getattr(args, "tod", "") or "")
            _wx = str(getattr(args, "weather_preset", "") or "")
            try:
                if _wx:
                    conn.bng.env.set_weather_preset(_wx)
                    if _tod_s:
                        time.sleep(2.0)
                if _tod_s:
                    _parts = _tod_s.split(":")
                    _hms = (f"{int(_parts[0]):02d}:"
                            f"{int(_parts[1]) if len(_parts) > 1 else 0:02d}:00")
                    conn.bng.env.set_tod(tod=_hms)
                try:
                    _tod_after = str(
                        (conn.bng.env.get_tod() or {}).get("timeStr") or "")
                except (OSError, RuntimeError, ValueError, TypeError,
                        KeyError, AttributeError):
                    _tod_after = None
                _wx_checked = False
                try:
                    # §6.4: 天气必须有独立于请求回声的引擎侧读回；缺失时
                    # 记 None（评分侧 fail-closed 判 UNKNOWN），不伪造。
                    # `nil` 是 clear 的合法引擎状态，但必须与"查询失败"
                    # 分开记：`weather_readback_ok` 只表示查询本身成功。
                    _wx_after = str(
                        conn.bng.control.queue_lua_command(
                            "return tostring(extensions.core_weather"
                            ".getCurrentWeatherPreset())", response=True) or "")
                    if _wx_after in ("", "nil"):
                        _wx_after = None
                    _wx_checked = True
                except (OSError, RuntimeError, ValueError, TypeError,
                        KeyError, AttributeError):
                    _wx_after = None
                _run_record["environment"] = {"tod": _tod_s, "weather_preset": _wx,
                                              "applied": True,
                                              "order": "weather_then_tod",
                                              "tod_after": _tod_after,
                                              "weather_after": _wx_after,
                                              "weather_readback_ok": _wx_checked}
                print(f"[fsd-drive] environment -> tod={_tod_s or '-'} "
                           f"weather={_wx or '-'} applied_tod={_tod_after or '?'} "
                           f"weather_after={_wx_after or '?'} "
                           f"weather_readback_ok={int(_wx_checked)}",
                           flush=True)
            except Exception as exc:  # noqa: BLE001 — 环境应用失败不静默
                _run_record["environment"] = {"tod": _tod_s, "weather_preset": _wx,
                                              "applied": False, "error": type(exc).__name__}
                print(f"[fsd-drive] environment 应用失败（继续运行）：{exc}",
                           flush=True)
        if args.teleport is not None:
            x, y, yaw = args.teleport
            conn.safe_teleport(float(x), float(y), heading_deg=float(yaw))
            st1 = conn.get_state()
            print(f"[fsd-drive] teleport -> "
                  f"({float(st1.pos[0]):.1f}, {float(st1.pos[1]):.1f}, "
                  f"{float(st1.pos[2]):.1f})")
        return _scenario_loaded

    def run(self) -> int:
        args = self.args
        # 整轮墙钟上限（--max-wall-s）：见 m5_fsd_drive 的说明。默认 None，行为与既有运行一致。
        _wall_t0 = time.monotonic()
        _wall_max = getattr(args, "max_wall_s", None)
        _wall_hit = lambda: bool(_wall_max) and (time.monotonic() - _wall_t0) >= float(_wall_max)
        _run_config = json.loads(json.dumps(vars(args), default=str))
        _run_record = {
            "schema": "fsd-session-v1", "config": _run_config,
            "run_id": uuid.uuid4().hex, "evidence_version": 2,
            "config_hash": hashlib.sha256(json.dumps(
                _run_config, sort_keys=True).encode()).hexdigest(),
            "requested_pose": getattr(args, "teleport", None),
            "placed": False, "placement_rc": None, "actual_pose": None,
            "drive_started": False, "drive_elapsed_s": 0.0,
            "exit_code": 2, "termination": "setup_failure",
            "cleanup": None, "segmentation": self._seg_status,
        }
        # Same object, so _set_seg_status keeps the sidecar truthful.
        self._seg_record = _run_record["segmentation"]
        self._vehicle_beats = _run_record["vehicle_heartbeats"] = []
        from beamng_autopilot.experiments.reproducibility import source_snapshot
        _run_record["source_before"] = source_snapshot(config.PROJECT_ROOT)
        _drive_monotonic_t = None

        # initialised FIRST: the end-of-run finally touches these even when
        # the connection fails before the drive section (2026-09-06:
        # BNGDisconnectedError at connect -> UnboundLocalError in finally
        # masked the real error)
        hist: list[dict] = []
        # `vis_index` 只在"开启可视化"的分支里赋值，但收尾路径**无条件**引用它：
        # 非 --vis 的运行一旦走到收尾就 UnboundLocalError（2026-10-05 实测：山道
        # 场景 ABORT 之后就是这个 traceback）——① 盖掉真正的失败原因；
        # ② 收尾中断、游戏进程不被关闭（本机因此积过 9 个 BeamNG 实例，把采集
        # 资源门打红）。与 `hist` 一样在入口初始化，任何路径都有定义。
        _vis_index: list[dict] = []
        rec = None
        # 本次驾驶若自己起游戏，收尾必须把它关掉（与采集侧同一纪律）：驾驶侧此前
        # 只 `conn.close()`（只关连接）——2026-10-06 实测，验收轮跑完留下 9 个
        # BeamNG 实例，而且它们**持有 stdout 管道**，把无人值守循环卡死。
        # 用 `close_started_game` 的所有权校验：只关"新出现 + 创建时间晚于本次
        # 启动"的 pid，用户自己的会话永远不碰。
        _pids_before = None
        _launch_t = None
        if not getattr(args, "attach", False):
            try:
                from beamng_autopilot.experiments.collection import game_pids
                _pids_before = game_pids()
            except Exception:
                _pids_before = None
        conn = BeamNGConnector(
            getattr(args, "map", None) or "italy", "etk800",
            port=config.runtime_port(args.runtime),
            home=config.runtime_home(args.runtime))
        _commands = _CommandStream(
            conn, enabled=CTRL_WATCHDOG_ENABLED,
            max_gap_s=CTRL_WATCHDOG_MAX_GAP_S)
        pp = PurePursuit(lookahead=5.0)
        speed_ctrl = SpeedController(deadband=SPEED_DEADBAND_MPS,
                                    hyst_mps=SPEED_HYST_MPS)
        monitor = SafetyMonitor(max_speed=args.speed,
                                capture_geometry=bool(getattr(args, "probe_geometry", False)))
        from beamng_autopilot.run_manifest import ControlLease
        lease = ControlLease(config.runtime_port(args.runtime))
        try:
            _exc_rc = refuse_unless_exclusive(_run_record)
            if _exc_rc is not None:
                return _exc_rc
            claim = _run_record["control_lease"] = lease.acquire()
            if not claim["acquired"]:
                return record_exclusivity_preflight(_run_record, dict(
                    ok=False, status=claim["status"], others=[], reason=claim["reason"]))
            _launch_t = time.time()
            conn.open(launch=not args.attach)
            if not args.attach:
                # A newly launched game has no active scenario yet. Load the
                # requested map before issuing any current-vehicle RPC.
                conn.load_scenario()
            else:
                try:
                    conn.attach_vehicle(already_open=True)
                    if getattr(args, "map", None):
                        # Explicit map requests replace the attached level.
                        conn.load_scenario()
                except Exception:
                    conn.load_scenario()
            _record_controller(_run_record, conn, args)
            _scenario_ready = self._setup_scenario_and_env(
                conn, args, _run_record)
            try:
                nav_route, nav_route_ref, road_left, road_right =\
                    self._build_route(conn, scenario_ready=_scenario_ready)
            except ScenarioReferenceError as _ref_exc:
                return _abort_with_park(
                    conn, _run_record, exit_code=5,
                    termination="scenario_reference_unavailable",
                    scenario_reference_error=str(_ref_exc))
            # A scenario-derived reference is the ONLY route input in a
            # strict proving run; once the ego passes the scene's last
            # generated metre it must stop instead of letting local_route
            # synthesise a straight line through the car (§6.3).
            _scenario_ref_required = bool(
                getattr(args, "scenario_json", None)
                and nav_route is None and _strict_sensor_mode(args))
            try:
                (rule_planner, stack, e2e_rt, bc_rt,
                 dqn_rt) = self._setup_runtime(conn, args)
            except SegmentationModelError as _seg_exc:
                return _abort_with_park(
                    conn, _run_record, exit_code=6,
                    termination="segmentation_model_unavailable",
                    segmentation_error=str(_seg_exc),
                    segmentation=dict(self._seg_status))
            # Tell the stack whether any real route exists.  The lane SIDE
            # gate compares a perceived lane centre against a road
            # centreline; with no route local_route fabricates a straight
            # line THROUGH the ego and the gate would measure against that
            # instead (stage 13: live xy6 passed the crossing state and
            # rejected the correctly centred one on 20/55 frames).
            stack.route_is_real = bool(nav_route is not None
                                       or nav_route_ref is not None)
            # Realistic gearbox locked into a forward gear (D).  A real stack
            # never leaves the car in reverse; keep the D input on every
            # control frame so an impact can never leave the gearbox in R.
            fwd_gear = gearbox.forward_gear_input(conn)
            conn.control(throttle=0.0, brake=1.0, steering=0.0,
                         parkingbrake=1.0, gear=fwd_gear)
            conn.step(3)
            # Game-side input watchdog: if this Python process dies or is
            # killed, the game keeps applying the last controls - the Lua
            # watchdog stops the car once the heartbeat goes stale.
            try:
                _run_record["watchdog_armed"] = wd_arm(conn) is True
                if _run_record["watchdog_armed"]:
                    print("[fsd-drive] input watchdog armed")
                else:
                    print("[fsd-drive] WATCHDOG FAILED TO ARM; aborting")
                    conn.control(throttle=0.0, brake=1.0, steering=0.0,
                                 parkingbrake=1.0, gear=fwd_gear)
                    conn.step(5)
                    return 2
            except Exception as _wd_e:
                print(f"[fsd-drive] WATCHDOG ARM ERROR; aborting: {_wd_e}")
                try:
                    conn.control(throttle=0.0, brake=1.0, steering=0.0,
                                 parkingbrake=1.0, gear=fwd_gear)
                    conn.step(5)
                except Exception:
                    pass
                return 2
            # Real-time control: DO NOT pause the sim.  With ticks now
            # ~0.4-0.6 s (after warm-up) the stale-control window is a few
            # metres at cruise and a fraction of a metre at bend speeds, so
            # the sim runs continuously - the car is always moving, which
            # removes the paused-step stutter.  The warm-up crawl and
            # stale-tick scrub below bound the open-loop windows.
            # Shadow episode: the FSD drive records its own (rgb + label +
            # BEV + trajectory + executed control) frames for later
            # end-to-end training - the same ShadowFrame contract
            # m5_shadow_drive uses, so a drive IS a labelled run.
            prov_map, prov_vehicle = resolve_provenance_env(conn, args)
            rec = None if args.no_shadow else ShadowRecorder(
                config.LOGS_DIR / "m5_e2e", f"fsd_{int(time.time())}",
                provenance=build_fsd_shadow_provenance(
                    runtime=str(args.runtime),
                    map_name=prov_map,
                    vehicle=prov_vehicle,
                    speed_arg=float(args.speed),
                    strict=bool(args.strict),
                    e2e_weights=(str(e2e_rt.weights)
                                 if e2e_rt is not None else None),
                    bc_weights=(str(bc_rt.weights)
                                if bc_rt is not None else None),
                    dqn_weights=(str(dqn_rt.weights)
                                 if dqn_rt is not None else None),
                    dqn_contract=(
                        "ok" if dqn_rt is not None
                        and dqn_rt.contract is not None
                        and dqn_rt.contract.ok else "disabled"),
                    dqn_contract_warning=(
                        dqn_rt.meta_warning
                        if dqn_rt is not None else None),
                ))
            try:
                (_pw_out, _percep_ok,
                 _placement_rc) = self._prewarm_and_place(
                    conn, stack, nav_route, fwd_gear, wall_hit=_wall_hit)
            finally:
                if getattr(args, "capture_range_replay", False):
                    _run_record["range_replay"] = stack.range_prov.disarm_replay_capture()
                    _run_record["range_replay"]["disarmed_wall_t"] = time.time()
            _run_record.update(placed=bool(_percep_ok), placement_rc=_placement_rc,
                               termination="placement_failure")
            try:
                _placed_state = conn.get_state()
                _run_record["actual_pose"] = {
                    "pos": [float(v) for v in _placed_state.pos],
                    "heading_rad": float(_placed_state.heading),
                }
            except Exception as _pose_e:
                _run_record["pose_error"] = str(_pose_e)
            # Fixed-actual-pose contract: production placement must be within the
            # requested tolerance **before exposure starts**.  A shifted production
            # pose is a qualification failure, never a drive measurement under the
            # requested pose (E5 audit).
            if (not _placement_rc
                    and getattr(args, "pose_contract", "production_alignment")
                    == "fixed_actual_pose"):
                _actual = _run_record.get("actual_pose") or {}
                _req = getattr(args, "teleport", None)
                try:
                    _ap = np.asarray(_actual.get("pos", []), dtype=float)
                    _ah = float(_actual.get("heading_rad"))
                    _shift = float(np.linalg.norm(_ap[:2] - np.asarray(_req[:2], dtype=float)))
                    _yaw_err = abs((math.degrees(_ah) - float(_req[2]) + 180.0) % 360.0 - 180.0)
                    _run_record["pose_contract_check"] = {
                        "contract": "fixed_actual_pose", "position_error_m": _shift,
                        "heading_error_deg": _yaw_err,
                        "position_tolerance_m": float(getattr(args, "position_tolerance_m", 0.10)),
                        "heading_tolerance_deg": float(getattr(args, "heading_tolerance_deg", 1.0)),
                    }
                    if (_shift > float(getattr(args, "position_tolerance_m", 0.10))
                            or _yaw_err > float(getattr(args, "heading_tolerance_deg", 1.0))):
                        print("[fsd-drive] fixed_actual_pose contract failed before exposure: "
                              f"shift={_shift:.3f}m yaw_error={_yaw_err:.2f}deg", flush=True)
                        _run_record.update(placed=False, placement_rc=4,
                                           termination="pose_contract_failure",
                                           exit_code=4, drive_started=False)
                        conn.control(throttle=0.0, brake=1.0, steering=0.0,
                                     parkingbrake=1.0, gear=fwd_gear)
                        conn.step(3)
                        return 4
                except (TypeError, ValueError, IndexError, KeyError):
                    _run_record.update(placed=False, placement_rc=4,
                                       termination="pose_contract_failure",
                                       exit_code=4, drive_started=False,
                                       pose_contract_check={"contract": "fixed_actual_pose",
                                                            "valid": False})
                    return 4
            if _placement_rc:
                _run_record["exit_code"] = _placement_rc
                return _placement_rc
            # 曝光前预热（复核方案阶段一第 3 项）：用放置阶段最后一帧**真实**
            # 感知输出跑一次已启用的神经运行时，再清理其时序状态（e2e 历史）。
            # 预热不发任何驾驶油门；失败/跳过原样记录，不降低曝光资格，
            # 也不用预热结果伪装首帧性能。
            _warm: dict = {}
            if _pw_out is None:
                _warm["skipped"] = "no_prewarm_output"
            else:
                _ap = _run_record.get("actual_pose") or {}
                try:
                    _apos = np.asarray(_ap.get("pos") or [0.0, 0.0, 0.0],
                                       dtype=float)
                    _ahdg = float(_ap.get("heading_rad") or 0.0)
                except (TypeError, ValueError):
                    _apos = np.zeros(3)
                    _ahdg = 0.0
                if e2e_rt is not None:
                    try:
                        _t0 = time.perf_counter()
                        e2e_rt.step(_pw_out, _apos, _ahdg, 0.0)
                        _warm["e2e"] = {
                            "ms": round((time.perf_counter() - _t0) * 1000.0, 1)}
                    except Exception as _we:
                        _warm["e2e"] = {"error": f"{type(_we).__name__}: {_we}"}
                    finally:
                        try:
                            e2e_rt.reset()
                        except Exception:
                            pass
                if bc_rt is not None:
                    _bw_frame = getattr(_pw_out, "frame", None)
                    if _bw_frame is None:
                        _warm["bc"] = {"skipped": "no_frame"}
                    else:
                        try:
                            _t0 = time.perf_counter()
                            bc_rt.predict_steer(_bw_frame)
                            _warm["bc"] = {"ms": round(
                                (time.perf_counter() - _t0) * 1000.0, 1)}
                        except Exception as _wb:
                            _warm["bc"] = {"error": f"{type(_wb).__name__}: {_wb}"}
            _run_record["warmup"] = _warm
            _record_model(_run_record)
            if not _percep_ok:
                print("[fsd-drive] painted line not perceived; keeping the "
                      "ground-safe route snap")
            _hold = float(_strict_sensor_mode(args))
            _commands.send(throttle=0.0, brake=_hold, steering=0.0,
                           parkingbrake=_hold, gear=fwd_gear)
            _run_record["startup_command"] = _commands.receipt({}, 0.0)
            conn.step(3)
            print(f"[fsd-drive] gearbox realistic, forward gear input = {fwd_gear}")
            rguard = ReverseGuard(threshold_mps=REVERSE_THRESHOLD_MPS,
                                  clear_mps=REVERSE_CLEAR_MPS)
            rman = ReverseManeuver(fwd_gear=fwd_gear)
            # Strict FSD never backs up: the bounded reverse escape is a
            # rule-planner manoeuvre (back out of a dead end and re-plan),
            # while a perception-led stack that cannot find a forward path
            # fails CLOSED - stop and hold (docs/fsd_realism.md §4).
            # Gating this on "no sensor lane" was not enough: the
            # 2026-09-18 live demo reversed on 46 of 220 ticks with the
            # lane PAIRED every time, plan_blocked empty and stuck=0,
            # peaking at -2.99 m/s.
            rman.enabled = not bool(args.strict)
            print(f"[fsd-drive] runtime={stack.mode} FSD pipeline driving "
                  f"for {args.seconds}s at {args.speed} m/s "
                  f"(lane_mode={args.lane_mode})")

            prev_steer, _sent_steer = 0.0, 0.0  # rate-limited steering state; steering of the last command sent
            steer_shaper = SteeringShaper(
                max_rate_per_s=FSD_STEER_RATE_PER_S)
            steer_blend_w = SteeringBlendWeights(
                enabled=STEER_BLEND_ENABLED)
            steer_blend_digest = None
            long_planner = LongitudinalPlanner()
            long_digest = None
            drive_modes = DriveModeClassifier()
            mode_policy = None
            # Temporal guard on the forward-clearance reserve (see
            # ``planning.clearance_guard``): a single anomalous reading
            # must not clear a collision risk that was real one tick ago.
            clear_guard = ClearanceGuard()
            # Learned lateral-residual policy (M5-L).  Constructed only when
            # the switch is on, so a default run never imports SB3 or
            # touches the checkpoint; unavailable -> no-op (fail-closed).
            _lat_rl = None
            _lat_rl_warned = False
            if LATERAL_RL_ENABLED:
                try:
                    from beamng_autopilot.rl.lateral_runtime import (
                        LateralRLRuntime)
                    _lat_rl = LateralRLRuntime()
                    print(f"[fsd-drive] lateral RL: "
                          f"{'loaded' if _lat_rl.available else _lat_rl.error}")
                except Exception as _lr_e:
                    _lat_rl = None
                    print(f"[fsd-drive] lateral RL unavailable: {_lr_e}")
            _sr_prev = 0.0    # previous applied steering rate (jerk telemetry)
            watchdog_lost = False
            map_mc_smooth = None   # EMA-smoothed map-prior lane centre
            end_plc_cache = None   # (own-lane centre xy, t_seen) last-good
                                   # perception anchor for the end zone
            plc_corr = PaintedLineLateralCorrector(
                max_shift_m=PLC_MAX_SHIFT_M, horizon_m=PLC_HORIZON_M,
                rate_m_s=PLC_RATE_MPS, hold_s=PLC_HOLD_S,
                min_speed_mps=PLC_MIN_SPEED_MPS)
            last_h = None      # previous heading for the yaw-rate steering damper
            climb_t = 0.0      # seconds spent in slope-creep assist
            stuck_t = 0.0    # seconds at near-standstill with a "safe" plan
            sig_rule_state = None   # game signal state on the current link
            sig_rule_t = 0.0        # last road-link signal poll time
            rev_thr = REV_THR_BASE  # reverse-escape throttle ramp state
            _run_record["startup_cmd_seq"] = _commands.seq
            t_end = time.time() + args.seconds
            _drive_monotonic_t = time.monotonic()
            _run_record.update(drive_started=True, drive_started_wall_t=time.time(), exit_code=0,
                               termination="completed")
            frames = 0
            stopps = 0
            hold_frames = 0
            hold_offers = 0
            substeps = 0
            _substep = ControlSubstep(
                stale_plan_s=config.FSD_SUBSTEP_STALE_PLAN_S)
            _plan_t = time.time()      # when the cached plan was built
            _sub_tracks: list = []     # its tracked obstacles
            t0 = time.time()
            # Live lane-recognition overlay (--vis): every N ticks render
            # what the perception chain saw into PNGs a human can watch.
            _vis_every = int(getattr(args, "vis", 0) or 0)
            # Flag-only capture (2026-09-22): the frames a hand-check needs
            # are exactly the ones where perception CLAIMS a crossing or
            # off-pavement, which a fixed cadence almost never lands on (3
            # of 107 flagged frames had an image).  ``--vis-on-flag`` writes
            # those frames (and, with ``--vis-control-every N``, a control
            # sample of UNFLAGGED frames so false negatives are checkable
            # too).
            _vis_on_flag = bool(getattr(args, "vis_on_flag", False))
            _vis_control_every = int(
                getattr(args, "vis_control_every", 0) or 0)
            _vis_written = 0
            _vis_index = []
            # A shared "live" directory meant the next run overwrote the
            # previous run's frames (same collision class as the stage-C
            # telemetry tags): --vis-dir gives each run its own folder.
            _vis_dir = Path(getattr(args, "vis_dir", "") or
                            (config.LOGS_DIR / "m5_vis" / "live"))
            _vis_warned = False
            warmup_until = time.time() + WARMUP_S
            target_sm = float(args.speed)
            plan_sm = float(args.speed)
            prev_thr = 0.0
            prev_brk = 0.0
            gov_brake = False
            # First-frame steering: with last_t set to NOW the first tick has
            # dt ~= 0, smooth_steer cannot move the wheel, and the car runs
            # the whole first ~7 m straight past the corner entry before any
            # steering appears (fix50: steer stayed -0.02 while the car went
            # from the spawn to (726.9,756.8)).  Pretend one control interval
            # has already elapsed so the first frame can steer immediately.
            last_t = time.time() - 1.5
            # Static full-route geometry: the nav route never changes during
            # a run, so dedup/extend/round/resample + arc lengths + per-vertex
            # radii are computed ONCE before the loop instead of every frame
            # (the old per-frame rebuild of the whole rounded route cost
            # ~10-20 ms on a long route, plus a repeated curvature scan for
            # the bend governor).
            route_round = None
            route_arc = None
            route_rad = None
            if nav_route is not None and len(nav_route) >= 4:
                try:
                    from beamng_autopilot.planning.local_route import (
                        _dedup as _rdd, _extend_back as _reb,
                        _round_corners as _rrc, _resample as _rrs,
                        CORNER_RADIUS_M as _CR, CORNER_RESAMPLE_M as _CSM)
                    route_round = _rrs(_rrc(_reb(_rdd(nav_route[:, :2])), _CR),
                                       _CSM)
                    route_arc = np.concatenate(
                        [[0.0], np.cumsum(np.linalg.norm(
                            np.diff(route_round, axis=0), axis=1))])
                    _rv1 = np.diff(route_round, axis=0)
                    _rn1 = np.linalg.norm(_rv1, axis=1)
                    _rn2 = _rn1[1:]
                    _rcr = (_rv1[:-1, 0] * _rv1[1:, 1]
                            - _rv1[:-1, 1] * _rv1[1:, 0])
                    _rcurv = 2.0 * np.abs(_rcr) / (
                        _rn1[:-1] * _rn2 * (_rn1[:-1] + _rn2))
                    route_rad = np.full(len(route_round), np.inf)
                    _rm = _rcurv > 1e-6
                    route_rad[1:-1][_rm] = 1.0 / _rcurv[_rm]
                except Exception:
                    route_round = route_arc = route_rad = None
            # Shadow episode + telemetry history are initialised HERE (before
            # the placement/pre-warm section): the end-of-run finally writes
            # telemetry, so these must exist even when the placement aborts
            # the run early (the 2026-09-06 UnboundLocalError masked the real
            # placement failure).
            _ema_tick = 0.35          # adaptive tick-budget EMA (seeded: a
                                      # typical warm tick is ~0.3-0.4 s)
            while time.time() < t_end:
                if _wall_hit():
                    print("[fsd-drive] 墙钟上限到达（行驶阶段）：结束本轮", flush=True)
                    _run_record.update(exit_code=4, termination="drive_wall_timeout")
                    break
                try:
                    if not self._heartbeat(conn, "drive", frames):
                        watchdog_lost = True
                        print("[fsd-drive] WATCHDOG HEARTBEAT LOST; "
                              "braking and aborting", flush=True)
                        _commands.send(throttle=0.0, brake=1.0, steering=0.0,
                                       gear=fwd_gear, parkingbrake=1.0)
                        conn.step(5)
                        break
                except Exception as exc:
                    watchdog_lost = True
                    print(f"[fsd-drive] WATCHDOG HEARTBEAT ERROR; "
                          f"braking and aborting: {exc}", flush=True)
                    try:
                        _commands.send(throttle=0.0, brake=1.0, steering=0.0,
                                       gear=fwd_gear, parkingbrake=1.0)
                        conn.step(5)
                    except Exception:
                        pass
                    break
                _f0 = time.time()
                _frame_monotonic_t = time.monotonic()
                _substeps_before = substeps
                _protective_receipts = []
                st = conn.get_state()
                pos = np.asarray(st.pos, dtype=float)
                heading = float(st.heading)
                if _scenario_ref_required and _scenario_ref_exhausted(
                        nav_route_ref, pos, self._scenario_extent):
                    # No new log line: the termination reason goes into the
                    # session audit and the summary's "done" line (see
                    # _emit_run_summary), keeping stdout sites unchanged.
                    _run_record.update(
                        exit_code=5,
                        termination="scenario_reference_exhausted")
                    try:
                        _commands.send(throttle=0.0, brake=1.0,
                                       steering=0.0, gear=fwd_gear,
                                       parkingbrake=1.0)
                        conn.step(5)
                    except (OSError, RuntimeError, ValueError, TypeError):
                        pass
                    break
                v = float(st.speed)
                signed = 0.0
                if st.vel is not None and st.dir is not None:
                    signed = float(np.dot(
                        np.asarray(st.vel[:2], dtype=float),
                        np.asarray(st.dir[:2], dtype=float)))
                # Control-loop dt in real time: the sim runs continuously, so
                # wall time between ticks IS the driving time.  Clamp the
                # warm-up frames (which can take seconds) so the stuck /
                # reverse / climb state machines do not count a camera stall
                # as seconds of standstill (fix53) - dt caps at 0.5 s.
                now_t = time.time()
                _wall_dt = max(0.0, now_t - last_t)
                last_t = now_t
                dt = min(0.5, max(0.05, _wall_dt))
                # F-C：本 tick 的 PLC 前置位移（None = 未跑；下游复用，避免
                # 同一个 tick 里把限速器推进两次）
                self._plc_pre_shift = None
                # Long-tick brake guard: if the PREVIOUS tick took too long
                # the car just drove open-loop for that long.  Brake now
                # (before the next, possibly long, tick) so no more distance
                # is added uncontrolled; the tick below re-plans and resumes.
                if _wall_dt > STALE_CTRL_S and v > 1.0:
                    # A failed protective write aborts this plan and goes
                    # directly to the independent teardown brake.
                    _commands.send(throttle=0.0, brake=0.5,
                                   steering=prev_steer, gear=fwd_gear, parkingbrake=0.0)
                    _protective_receipts.append(_commands.receipt({}, 0.0))
                rev_brk, reversing = rguard.decide(signed, dt=dt)
                # Yaw rate for the steering damper: a low-speed car at full
                # lock keeps rotating for seconds after the wheel is centred
                # (the fix37/38 loop - the car swung -130 deg around the
                # junction because the bang-bang pursuit had no damping).
                yaw_rate = 0.0
                if last_h is not None and dt > 0.05:
                    _d = float(heading) - float(last_h)
                    _d = (_d + math.pi) % (2.0 * math.pi) - math.pi
                    yaw_rate = _d / dt
                last_h = float(heading)

                # Scenario runs: re-anchor the road reference at THIS pose and
                # window the forward route.  Both steps are in ``_route_window``
                # - it documents why a frozen reference made the lane side gate
                # rule on a 1.6 m stub (stage 14 frame 48) and why the flag it
                # returns is provenance only (the arc-length abstention lives
                # in the lane gate itself).
                route_local, _route_is_real, nav_route_ref =\
                    self._route_window(pos, heading, nav_route,
                                       nav_route_ref, args)
                stack.route_is_real = bool(_route_is_real)
                # Strict FSD never even builds the map-prior lane: the
                # route is navigation intent, not a lateral reference.
                _strict_lane = bool(
                    getattr(args, "strict", False)
                    and str(getattr(args, "lane_mode", "map")) == "sensor")
                map_lane = None
                if not _strict_lane and road_left is not None\
                        and road_right is not None:
                    try:
                        map_lane = map_lane_edges(
                            nav_route, road_left, road_right, pos, heading)
                    except Exception:
                        map_lane = None
                if map_lane is not None:
                    _mc = np.asarray(map_lane[0], dtype=float)[:, :2]
                    if map_mc_smooth is not None and len(_mc) >= 3\
                            and len(map_mc_smooth) >= 3:
                        try:
                            _a_new = np.concatenate([[0.0], np.cumsum(
                                np.linalg.norm(np.diff(_mc, axis=0), axis=1))])
                            _a_old = np.concatenate([[0.0], np.cumsum(
                                np.linalg.norm(np.diff(map_mc_smooth, axis=0),
                                               axis=1))])
                            _al = np.empty_like(_mc)
                            for _j in range(len(_mc)):
                                _k = int(np.clip(np.searchsorted(
                                    _a_old, _a_new[_j]), 0,
                                    len(map_mc_smooth) - 1))
                                _al[_j] = map_mc_smooth[_k]
                            _mc = _al * (1.0 - MAP_LANE_EMA) + _mc * MAP_LANE_EMA
                        except Exception:
                            pass
                    map_mc_smooth = _mc.copy()
                    map_lane = (_mc, map_lane[1], map_lane[2])
                # End-of-route remaining distance, measured on the FULL nav
                # route (arc from the ego's projection to the route END).
                # The old end-stop checked route_local[-1] against
                # nav_route[-1]; right at the end the local window collapses
                # to a straight fallback (its last point jumps ~40 m away),
                # so rem_end became None exactly at the goal, the end-stop
                # released, and the car crept onto the centre line and
                # parked ON it (opt17: lat_left 0.00 -> +0.97 inside oncoming
                # -> parked lat_left 0.00).  Computed here so the steering
                # zone override and the target cap both use it.
                rem_end = None
                if nav_route is not None and len(nav_route) >= 2:
                    try:
                        _r2 = np.asarray(nav_route[:, :2], dtype=float)
                        _arc2 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(
                            np.diff(_r2, axis=0), axis=1))])
                        _proj2 = _project_arc(_r2, pos[:2])
                        rem_end = float(max(0.0, _arc2[-1] - _proj2))
                    except Exception:
                        rem_end = None
                _ta = time.time()  # local route / map lane / FSD tick split
                # Adaptive shared time budget for the whole FSD tick (see
                # TICK_BUDGET_* above): the stack drops to cached outputs
                # once the tick exceeds the budget so one heavy tick cannot
                # freeze the control loop.
                _budget = float(np.clip(
                    _ema_tick * TICK_BUDGET_FRAC,
                    TICK_BUDGET_MIN_S, TICK_BUDGET_MAX_S))
                out = stack.tick(st=st, route_ref=route_local,
                                 map_lane_override=map_lane,
                                 time_budget_s=_budget)
                # 单调时钟下的感知返回时刻：最终发送门用它把发布期年龄推进
                # 到发送边界（时长=单调差，与时钟基准无关）。
                _out_mono = time.monotonic()
                if _wall_hit():
                    _run_record.update(exit_code=4, termination="drive_wall_timeout")
                    print("[fsd-drive] 墙钟上限到达（感知返回后）：制动收尾",
                          flush=True)
                    break
                if (not _percep_ok
                        and _sensor_lane_is_centered(out, pos,
                                                     heading)):
                    _percep_ok = True
                    print("[fsd-drive] placed=True after calibrate-after "
                          "sensor lane recovery", flush=True)
                _tb = time.time()
                _ema_tick = (TICK_BUDGET_EMA * (_tb - _f0)
                             + (1.0 - TICK_BUDGET_EMA) * _ema_tick)
                best = out.best_path
                # Painted centre-line lateral (objective lane-side check).
                # The semantic LINE mask is back-projected to world markings
                # ONCE per frame and shared with the steady lateral corrector
                # below, so a frame of line detection is never done twice.
                _plmarks = None
                # funnel counters: WHERE do painted-line frames drop?
                # (mask -> world markings -> near field) 2026-09-06 diagnosis
                _pl_mask = _pl_marks = _pl_near = _pl_fail_closed = False
                if out is not None and out.cam is not None and                     getattr(out, "head_outputs", None):
                    _semx = out.head_outputs.get("semantic")
                    _linem = (getattr(_semx, "masks", {}) or {}).get("line")                     if _semx is not None else None
                    _pl_mask = _linem is not None and bool(
                        np.asarray(_linem).any())
                    if _pl_mask:
                        _plmarks, _pl_err = _project_painted_lines(
                            _semx, out.cam, pos, heading)
                        _pl_marks = bool(_plmarks)
                        if _pl_err:
                            _pl_fail_closed = True
                            out.meta["painted_line_error"] = _pl_err
                            print(f"[fsd-drive] painted-line projection "
                                  f"error: {_pl_err}")
                        if _pl_marks:
                            _p2 = np.asarray(pos[:2], dtype=float)
                            for _mk in _plmarks:
                                _mw = np.asarray(_mk.world, dtype=float)
                                if np.linalg.norm(_mw[0, :2] - _p2) < 25.0:
                                    _pl_near = True
                                    break
                line_lat = _painted_line_lat(out, pos, heading, _plmarks)
                # Painted centre-line body gate: when the visible marking is
                # the line LEFT of the ego, project all four body corners
                # against that actual painted polyline.  This catches the
                # screenshot case where the left wheel/body is over the line
                # even though lane_left is absent or not covered.
                painted_body_cross = False
                if _plmarks:
                    painted_body_cross, _pl_err = _project_body_cross(
                        _plmarks, pos, heading)
                    if _pl_err:
                        _pl_fail_closed = True
                        out.meta["painted_line_error"] = _pl_err

                # safety arbitration on the chosen path: evaluate against the
                # SAME world model the planner planned against - one Scene
                # per tick.  Rebuilding it here let the two layers disagree
                # about the lane reference (the rebuild fed the BEV
                # whole-road centre, i.e. the two-way centre line, into the
                # safety lateral check while the planner used the own lane).
                # The rebuild below survives only as the fallback for stubs
                # that publish no Scene (docs/fsd_realism.md §2/§4).
                # T09 observation-contract inputs for the bounded hold
                # (BEAMNG_HOLD_OBS_WINDOW): the age of the last REAL
                # perception observation and how far the car has driven
                # since it.  Computed BEFORE the arbitration because the
                # monitor consults them when a tick loses its path; the
                # audit below reuses the same numbers instead of counting
                # the travel twice.
                try:
                    _sh0 = out.meta.get("lane_shadow") or {}
                    _obs_age = (_sh0.get("age_since_update_s")
                                if isinstance(_sh0, dict) else None)
                    if _obs_age is None:
                        _obs_age = out.meta.get("line_evidence_age_s")
                    if _obs_age is not None and float(_obs_age) <= 0.2:
                        self._hold_travel_m = 0.0
                    else:
                        self._hold_travel_m = (getattr(self, "_hold_travel_m",
                                                       0.0)
                                               + max(0.0, float(v)) * dt)
                except Exception:
                    _obs_age = None
                # F-C（BEAMNG_PLC_ON_SENSOR_LANE）：把规划路径先拉到感知车道
                # 中心，**再**交给安全监控器评估——这样"被评估的"就是"将被执行
                # 的"路径。实测（12 次 town、999 个感知车道帧）：路径离车道中心
                # 中位 0.773 m、62% 的帧 >0.5 m，而 PLC 校正器在 lane_src==sensor
                # 时被整段关掉；ref_gap_m 全 0 证明偏差出在路径本身，不是两层参考
                # 不一致。门的偏差用**上一 tick 实测**的 lane_dev_m（本 tick 的评估
                # 还没发生），测不到就弃权。
                try:
                    if PLC_ON_SENSOR_LANE and best is not None                             and len(best) >= 2                             and str(out.meta.get("lane_src_sel", "")) == "sensor":
                        _plc_pre_active = painted_line_correction_active(
                            "sensor", "fsd", None, END_PULL_START_M,
                            path_dev_m=getattr(self, "_last_lane_dev_m", None),
                            on_sensor_lane=True)
                        _sem1 = (out.head_outputs.get("semantic")
                                 if getattr(out, "head_outputs", None) else None)
                        if _plc_pre_active and _sem1 is not None                                 and out.cam is not None:
                            _olc1 = painted_line_lane_center(
                                _sem1, out.cam, pos, float(heading),
                                ground_z=(float(pos[2])
                                          - config.EGO_ORIGIN_GROUND_GAP_M
                                          if len(pos) > 2 else None),
                                marks=_plmarks)
                            _des1 = (plc_corr.desired_shift(
                                _olc1, pos, float(heading),
                                max_shift_m=PLC_MAX_SHIFT_M)
                                if _olc1 is not None else None)
                            _shift1 = plc_corr.update(_des1, dt, v)
                            self._plc_pre_shift = float(_shift1)
                            if abs(_shift1) >= PLC_MIN_ENGAGE_M:
                                _pre = np.asarray(best, dtype=float)
                                _pre_shifted = plc_corr.apply(
                                    _pre, pos, float(heading))
                                if _pre_shifted is not None                                         and len(_pre_shifted) >= 2:
                                    best = _pre_shifted
                                    out.meta["plc_pre_shift_m"] = round(
                                        float(_shift1), 3)
                except Exception as _plc_pre_e:
                    # 静默 except 曾把 NameError（开关没 import）藏了一整轮 A/B：
                    # 记录到遥测，让"没生效"能看出来。
                    out.meta["plc_pre_error"] = (f"{type(_plc_pre_e).__name__}: "
                                                 f"{_plc_pre_e}")
                _strict_perc = _strict_lane
                scene = getattr(out, "scene", None)
                if scene is not None:
                    grid = scene.grid
                    verd = monitor.evaluate(
                        scene, best, planner_age_s=0.0,
                        snapshot_age_s=_sensor_snapshot_age(out),
                        ego_speed_mps=v,
                        observation_age_s=_obs_age,
                        travelled_since_obs_m=getattr(
                            self, "_hold_travel_m", None))
                else:
                    grid = OccupancyGrid(stack.grid_n, stack.grid_n,
                                         stack.grid_res,
                                         origin=(float(pos[0]), float(pos[1])),
                                         heading=heading)
                    # Fallback lane reference: the stack's own-lane centre
                    # when available; never the map route in strict mode.
                    lane_local = (np.asarray(out.lane_ref, dtype=float)
                                  if out.lane_ref is not None
                                  and len(out.lane_ref) >= 4
                                  else (None if _strict_perc
                                        else route_local))
                    if out.bev is not None and\
                            out.bev.shape == grid.occupancy.shape:
                        grid.occupancy[:] = np.asarray(out.bev, dtype=np.float32)
                        grid.obstacle[:] = (np.asarray(out.bev) >= 0.6
                                            ).astype(np.uint8)
                        if out.drivable is not None and\
                                out.drivable.shape == grid.drivable.shape:
                            grid.drivable[:] = np.asarray(out.drivable)
                        if out.observed is not None and\
                                out.observed.shape == grid.drivable.shape:
                            grid.observed[:] = np.asarray(out.observed)
                        scene = Scene(pos=pos, heading=heading, grid=grid,
                                      route=route_local,
                                      lane_ref=lane_local,
                                      lane_left=out.lane_left,
                                      lane_right=out.lane_right,
                                      lane_width=out.lane_width,
                                      lane_envelope=getattr(
                                          out, "lane_envelope", None),
                                      perception_snapshot=getattr(
                                          out, "snapshot", None),
                                      meta=dict(getattr(out, "meta", {}) or {}),
                                      target_speed=args.speed,
                                      strict_perception=_strict_perc)
                        verd = monitor.evaluate(
                            scene, best, planner_age_s=0.0,
                            snapshot_age_s=_sensor_snapshot_age(out),
                            ego_speed_mps=v)
                    else:
                        scene = Scene(pos=pos, heading=heading)
                        verd = monitor.evaluate(
                            scene, best, observation_age_s=_obs_age,
                            travelled_since_obs_m=getattr(
                                self, "_hold_travel_m", None))
                # F-C 步骤 0（只读诊断）：0.77 m 的"路径离车道中心"必须能归因——
                # 是规划器自己的路径偏，还是两层用的参考不一致。诊断在场景选择
                # **完成之后**读取；它绝不重建场景（2026-10-11 复核：诊断的
                # try/else 曾劫持回退分支，诊断成功反而替换有效 Scene）。
                try:
                    from beamng_autopilot.planning.geometry import (
                        polyline_point_distances,
                    )
                    _plan_ref = (np.asarray(out.lane_ref, dtype=float)
                                 if out.lane_ref is not None else None)
                    _mon_ref = (np.asarray(scene.lane_ref, dtype=float)
                                if getattr(scene, "lane_ref", None) is not None
                                else None)
                    _b = (np.asarray(best, dtype=float)
                          if best is not None and len(best) >= 2 else None)
                    out.meta["plan_dev_m"] = (
                        round(float(np.median(polyline_point_distances(
                            _b[:, :2], _plan_ref[:, :2]))), 3)
                        if _b is not None and _plan_ref is not None
                        and len(_plan_ref) >= 2 else None)
                    out.meta["ref_gap_m"] = (
                        round(float(np.median(polyline_point_distances(
                            _plan_ref[:, :2], _mon_ref[:, :2]))), 3)
                        if _plan_ref is not None and _mon_ref is not None
                        and len(_mon_ref) >= 2 else None)
                except Exception:
                    pass
                # 本 tick 实测的"路径 vs 车道参考"（无符号），供**下一 tick** 的
                # F-C 门使用（本 tick 的门在评估之前就要用，只能取上一 tick 的
                # 实测值——偏差是持续的地图车道偏置，不是逐帧噪声）。必须在
                # verdict 之后、且**每个 tick** 都赋值：晚段那段只在"已选中路径"
                # 的 tick 才跑，实测 0/4 帧拿到值 → 门全弃权（2026-10-06 A/B）。
                self._last_lane_dev_m = getattr(verd, "lane_dev_m", None)
                # Bounded PATH_HOLD offer (plan phase B): cache the FSD
                # path whenever this tick's verdict is drivable on FRESH
                # sensors - the hold is the bounded reuse of exactly this
                # verified trajectory when a later tick loses the path.
                # Rule/map fallbacks and stale-sensor ticks are never
                # offered: the hold replays perception evidence only.
                if best is not None and len(best) >= 2 and verd.drivable\
                        and not verd.stale_sensor and not verd.stale_planner:
                    if monitor.offer_verified_path(
                            best, heading, verd.target_speed,
                            strict=_strict_perc):
                        hold_offers += 1
                _tc = time.time()

                # Neural (E2E) planner candidate: the trained end-to-end
                # network consumes the same perception the layered planner
                # saw (front RGB + segmentation label + BEV) and regresses
                # an ego-relative trajectory, inverse-transformed to world
                # here.  It is arbitrated BELOW the layered planner but
                # ABOVE the map/rule fallback - a real FSD stack ranks its
                # neural planner over the kinematic backup.  Only the
                # trajectory steers the car; the net's raw action is
                # telemetry-only, and the safety monitor re-verifies the
                # path before arbitration can select it.
                e2e_path = None
                e2e_safe = False
                e2e_ms = None
                e2e_act = None
                e2e_ext = None
                e2e_reject = ""
                e2e_val = None
                _ve = None
                if e2e_rt is not None:
                    try:
                        e2e_path, e2e_act, e2e_ms = e2e_rt.step(
                            getattr(out, "snapshot", None) or out,
                            pos, heading, float(v))
                        e2e_reject = e2e_rt.last_reject
                        e2e_val = e2e_rt.last_validation
                        if e2e_path is not None and len(e2e_path) >= 2:
                            _ve = monitor.evaluate(scene, e2e_path,
                                                   planner_age_s=0.0,
                                                   snapshot_age_s=
                                                   _sensor_snapshot_age(out),
                                                   ego_speed_mps=v)
                            e2e_safe = bool(_ve.safe)
                            e2e_ext = float(np.hypot(
                                e2e_path[-1, 0] - pos[0],
                                e2e_path[-1, 1] - pos[1]))
                    except Exception:
                        e2e_path = None
                        e2e_safe = False

                # DAVE-2 imitation-learned steering (M3 BC): the net predicts
                # a normalized steering value from the front frame; rolled
                # into a constant-curvature arc it becomes a regular candidate
                # path the safety monitor verifies, ranked below the E2E
                # planner and above the rule backup (same neural-above-rule
                # ordering).
                bc_path = None
                bc_safe = False
                bc_ms = None
                bc_steer = None
                bc_reject = ""
                bc_val = None
                if bc_rt is not None:
                    try:
                        bc_steer, bc_ms = bc_rt.predict_steer(out.frame)
                        if bc_steer is not None:
                            bc_path = steer_to_path(
                                bc_steer, pos, heading,
                                wheelbase=float(pp.wheelbase))
                            bc_val = validate_learned_path(
                                bc_path, origin=pos,
                                forward=(math.cos(heading),
                                         math.sin(heading)))
                            if not bc_val.ok:
                                bc_reject = bc_val.reason
                                bc_path = None
                            if bc_path is not None and len(bc_path) >= 2:
                                _vb = monitor.evaluate(scene, bc_path,
                                                       planner_age_s=0.0,
                                                       snapshot_age_s=
                                                       _sensor_snapshot_age(out),
                                                       ego_speed_mps=v)
                                bc_safe = bool(_vb.safe)
                            else:
                                bc_path = None
                    except Exception:
                        bc_path = None
                        bc_safe = False

                # Damage sample (plan §12 gate #1): the only honest source
                # for collision_count.  One read per tick; None when the
                # runtime has no Damage sensor attached, which the evaluator
                # reports as "not measured" rather than as zero collisions.
                try:
                    _damage_total = conn.read_damage_total()
                except Exception:
                    _damage_total = None
                _cls = out.meta.get("cls_counts", {})
                _cls_near = out.meta.get("cls_nearest", {})
                # planner arbitration: FSD path first; when the layered
                # planner declined (even to minimal risk) fall back to the
                # rule straight-ahead reference IN WORLD COORDINATES - the
                # car must not stop dead on a transient "no drivable path"
                # unless the rule path is also unusable (then and only then
                # a minimal-risk stop).  A body-frame reference handed to
                # PurePursuit points at a wrong world target and spins the
                # car (the "dumb reversing" seen in probes).
                # The rule fallback must also be a path the car can actually
                # drive from here: anchored at the ego and heading forward.  A
                # mis-anchored map prior sitting metres away must not be an
                # excuse to push the wall - when no drivable path exists, the
                # correct FSD behaviour is a minimal-risk stop (town runs
                # 2026-08-21 pushed a wall under a far-away route reference).
                # Proven rule-autopilot fallback: the LocalPlanner rounds
                # switchback corners and keeps the car in its own lane, so the
                # FSD drive does not stop dead at a hairpin apex when the
                # layered planner declines every kinked map-prior candidate.
                # The path must still be ego-anchored and head forward; the
                # FSD safety monitor re-verifies it below (and can stop).
                rule_ref = None
                _need_rule = (best is None or len(best) < 2 or not verd.safe)
                # FSD realism (strict): with no PAIRED perception lane the
                # car must stop, not drive the map/nav route through the rule
                # fallback (docs/fsd_realism.md §4).  The rule planner below
                # is exactly that map fallback, so it is disabled here; the
                # verdict itself is owned by the planner (``plan_blocked``)
                # and consumed - not re-derived - by the runtime contract.
                _strict_no_lane = strict_lane_unavailable(
                    bool(args.strict),
                    out.meta.get("plan_blocked"),
                    out.meta.get("lane_src_sel", ""))
                # In strict mode the rule path must not drive at all: it is
                # planned from ``nav_route`` with ``sensor_lane=None``, so
                # its lateral reference is map/route geometry (AGENTS.md
                # iron rule).  Gating on "no perception lane" alone left it
                # driving whenever FSD declined WITH a lane present - that
                # was every body-crossing and off-road frame on the
                # 2026-09-11 town run.  Do not build it here; the arbiter
                # enforces the same rule independently.
                if _strict_no_lane or bool(args.strict):
                    _need_rule = False
                if _need_rule and nav_route is not None and len(nav_route) >= 2:
                    try:
                        _fwd = (np.asarray(st.dir[:2], dtype=float)
                                if st.dir is not None else np.array(
                                    [math.cos(heading), math.sin(heading)]))
                        _nidx = nearest_route_point(nav_route[:, :2], pos, _fwd)
                        _rd, _rblk = rule_planner.plan(
                            np.asarray(nav_route[:, :2], dtype=float), [],
                            pos, heading, _nidx,
                            sensor_lane=None, road_rule=None, cross_solid=False)
                        if _rd is not None and len(_rd) >= 2 and not _rblk:
                            rule_ref = anchored_rule_ref(
                                pos, heading, np.asarray(_rd, dtype=float)[:, :2])
                    except Exception:
                        rule_ref = None
                chosen = arbitrate_fsd_tick(
                    best, rule_ref,
                    # ``drivable`` (not ``safe``): a degraded verdict is
                    # drivable by definition - the monitor computed the
                    # reduced speed cap for it and the loop applies it below
                    # via ``target = min(verd.target_speed, ...)``.  Gating on
                    # ``safe`` threw that cap away and force-stopped the car
                    # (2026-09-18 live east_coast: 122 of 222 ticks stopped,
                    # 83 of them level=degraded / source=none with
                    # mon_target 3.30 m/s and an open corridor; strict mode
                    # has no rule backup to fall through to).
                    fsd_safe=(best is not None and len(best) >= 2
                              and bool(getattr(verd, "drivable", False))),
                    e2e_path=e2e_path,
                    e2e_safe=e2e_safe,
                    bc_path=bc_path,
                    bc_safe=bc_safe,
                    strict=bool(args.strict),
                    plan_blocked=out.meta.get("plan_blocked"),
                    lane_src_sel=out.meta.get("lane_src_sel", ""),
                    prefer_rule=False)
                # Re-verify the verdict against the path the car actually
                # runs: the FSD verdict above was computed on the FSD best
                # (which may be None / minimal-risk).  Arbitration then
                # handed a drivable rule path to control, but the old
                # minimal-risk stop stayed latched and braked the fallback
                # to a standstill every frame (run_fix6: src=rule with
                # brk=1.0 and v=0 for 60 s after a transient no-path frame).
                if chosen.path is not None and len(chosen.path) >= 2 and\
                        (best is None or len(best) < 2 or not verd.safe):
                    try:
                        if chosen.source == "e2e" and _ve is not None:
                            # already verified this tick against the same
                            # scene; reuse to avoid a second evaluation
                            verd = _ve
                        else:
                            verd = monitor.evaluate(scene, chosen.path,
                                                    planner_age_s=0.0,
                                                    snapshot_age_s=
                                                    _sensor_snapshot_age(out),
                                                    ego_speed_mps=v)
                    except Exception:
                        pass
                # --- T09 hold-joint audit (read-only unless gated) ------
                # Four conditions the plan asks for and PathHold does NOT
                # currently measure: time since the last REAL observation,
                # how far the car has actually driven since then, the
                # lateral/heading uncertainty, and whether the remaining
                # path still covers the stopping distance.  The clock runs
                # from the observation, so a repeated offer cannot refresh
                # it; the gate (default OFF) can only REFUSE a hold, never
                # extend one.
                _hold_audit = _audited_path = None
                try:
                    from beamng_autopilot.planning.hold_audit import (
                        HOLD_JOINT_GATE, audit_hold)
                    from beamng_autopilot.obstacle_risk import (
                        RISK_BRAKE_DECEL_MPS2)
                    # ``_obs_age`` / ``_hold_travel_m`` were computed before
                    # the arbitration (the monitor consults the same T09
                    # contract); re-deriving them here would count the
                    # travel twice.
                    _sh = out.meta.get("lane_shadow") or {}
                    if _obs_age is None:
                        _obs_age = out.meta.get("line_evidence_age_s")

                    # A filter that has not measured yet carries INIT
                    # covariances, not measured ones: reporting those as a
                    # failed condition would blame the car for a number
                    # nobody measured.  They are UNKNOWN instead.
                    _measured = (isinstance(_sh, dict)
                                 and int(_sh.get("n_updates", 0) or 0) > 0)
                    _audited_path = _audit_stop_path(verd, best)
                    _hold_audit = audit_hold(
                        path=_audited_path,
                        pos=pos, observation_age_s=_obs_age,
                        travelled_since_obs_m=float(getattr(
                            self, "_hold_travel_m", 0.0)),
                        sigma_lat_m=(_sh.get("sigma_e_m") if _measured
                                     else None),
                        sigma_theta_rad=(_sh.get("sigma_theta_rad")
                                         if _measured else None),
                        speed_mps=float(v), latency_s=0.35,
                        a_min_mps2=RISK_BRAKE_DECEL_MPS2)
                    out.meta["hold_audit"] = _hold_audit.as_dict()
                    if HOLD_JOINT_GATE and getattr(verd, "path_hold_active",
                                                   False)                             and not _hold_audit.satisfied:
                        # contraction only: refuse the held path this tick
                        verd.held_path = None
                        verd.path_hold_active = False
                except Exception as exc:
                    out.meta["hold_audit_error"] = str(exc)

                # Bounded PATH_HOLD consume (plan phase B): when
                # arbitration produced nothing this tick but the monitor
                # still holds a recently verified path (and re-checked it
                # against the CURRENT scene before serving), steer that
                # degraded path with its decaying target instead of a
                # single-frame full stop.  The hold expires into a
                # controlled stop; only a fresh verified path restarts.
                if chosen.path is None and getattr(verd, "path_hold_active",
                                                   False)\
                        and bool(getattr(verd, "drivable", False))\
                        and getattr(verd, "held_path", None) is not None:
                    chosen = ArbiterOutcome(
                        np.asarray(verd.held_path, dtype=float)[:, :2],
                        "hold", verd.reason or "path hold")
                    hold_frames += 1
                # D7: refuse a path the car can no longer stop on (r3
                # 2026-11-30: 5.54 m left, 8.59 m needed). Path-only.
                chosen = _refuse_short_stop(chosen, _audited_path,
                                            _hold_audit, float(v), out.meta)
                # End-zone steering reference: inside the final stop zone the
                # raw route tail sits ON the road centre line at the
                # destination (the road ends / edges swap there) and the
                # near-end map lane can collapse onto the centreline -
                # following it parked the car ON the line (opt17: lat_left
                # 0.00 -> +0.97 inside oncoming -> parked lat_left 0.00).
                # The stop reference is therefore a STRAIGHT ray whose
                # LATERAL anchor is the perceived painted line (own-lane
                # centre - perception only, no nav-route offset), falling
                # back to holding the current heading when no line is
                # visible, so the car brakes to a stop centred in its lane.
                steer_path = chosen.path
                _end_replaced = False   # end zone rewrote the steering path
                _end_ref = 0  # 0=straight hold 1=last-good perception hold
                              # 2=live perception (telemetry)
                _dir_src = "none"
                # Perception-first travel direction resolved inside the end
                # zone; hoisted so the final alignment creep can read it
                # (stays None / "none" while the zone is off).
                _end_dir3 = None
                _end_dir_src = "none"
                (steer_path, _end_replaced, _end_dir3,
                 _end_dir_src) = self._end_zone_steer_path(
                    rem_end=rem_end, pos=pos, heading=heading, out=out,
                    nav_route=nav_route, nav_route_ref=nav_route_ref,
                    _plmarks=_plmarks, _strict_lane=_strict_lane,
                    steer_path=steer_path, _end_replaced=_end_replaced,
                    _end_dir3=_end_dir3, _end_dir_src=_end_dir_src,
                    end_plc_cache=end_plc_cache)
                # End-zone post-processing is a steering-path transform too:
                # the straight stop reference REPLACED the planner's path, so
                # the verdict made on ``chosen.path`` no longer covers what is
                # being steered.  Re-run the same full-body/occupancy contract
                # and fall back to the already-approved planner path when the
                # replacement fails (fail closed on the transform, not on
                # what was already verified).
                end_rejected = False
                if _end_replaced and steer_path is not None:
                    try:
                        _end_v = monitor.evaluate(
                            scene, steer_path, planner_age_s=0.0,
                            snapshot_age_s=_sensor_snapshot_age(out),
                            ego_speed_mps=v)
                    except Exception:
                        _end_v = None
                    if _end_v is None or _end_v.level == "minimal_risk":
                        end_rejected = True
                        if chosen.path is not None:
                            steer_path = chosen.path
                    else:
                        verd = _end_v
                # Steady painted-line lateral corrector (cruising only): the
                # end zone above already owns its perception reference, so the
                # nudge engages while the car is driving normally.  When the
                # map lane keeps leading (lane_src_sel != sensor) but the
                # semantic LINE mask gives a confident own-lane centre, shift
                # the near path toward it at a bounded rate - perception pulls
                # the car into its own lane instead of hugging the centre
                # line.  The corrector holds the last perceived shift across a
                # line dropout and decays it, so the car never jerks back to
                # the map prior mid-line.  Rule-source frames (FSD declined,
                # obstacle/unsafe fallback) must not get a superimposed
                # centring pull - the fallback path already carries its own
                # avoidance shape, so the shift just holds then decays.
                _plc_shift = 0.0
                _plc_desired = None
                plc_rejected = False
                _plc_active = painted_line_correction_active(
                    str(out.meta.get("lane_src_sel", "")),
                    str(chosen.source),
                    rem_end, END_PULL_START_M)
                if _plc_active:
                    try:
                        _sem0 = (out.head_outputs.get("semantic")
                                 if out is not None
                                 and getattr(out, "head_outputs", None)
                                 else None)
                        if _sem0 is not None and out.cam is not None:
                            _olc = painted_line_lane_center(
                                _sem0, out.cam, pos, float(heading),
                                ground_z=(float(pos[2])
                                          - config.EGO_ORIGIN_GROUND_GAP_M
                                          if len(pos) > 2 else None),
                                marks=_plmarks)
                            if _olc is not None:
                                _plc_desired = plc_corr.desired_shift(
                                    _olc, pos, float(heading),
                                    max_shift_m=PLC_MAX_SHIFT_M)
                    except Exception:
                        pass
                    if self._plc_pre_shift is not None:
                        # 前置位移已在同一 tick 推进过限速器（F-C），这里只复用，
                        # 不再 update 一次。
                        _plc_shift = float(self._plc_pre_shift)
                    else:
                        _plc_shift = plc_corr.update(_plc_desired, dt, v)
                    if steer_path is not None\
                            and abs(_plc_shift) >= PLC_MIN_ENGAGE_M:
                        _steer_pre_plc = steer_path
                        steer_path = plc_corr.apply(
                            steer_path, pos, float(heading))
                        # PLC is a post-processing transform.  Re-run the same
                        # full-body/occupancy safety contract after shifting;
                        # the monitor verdict made on the pre-shift path is no
                        # longer sufficient.
                        try:
                            _plc_v = monitor.evaluate(
                                scene, steer_path, planner_age_s=0.0,
                                snapshot_age_s=_sensor_snapshot_age(out),
                                ego_speed_mps=v)
                            plc_rejected = _plc_v.level == "minimal_risk"
                        except Exception:
                            plc_rejected = True
                        if plc_rejected:
                            # The lateral correction is OPTIONAL
                            # post-processing and the monitor had ALREADY
                            # approved the un-shifted path, so rejecting the
                            # shift must skip the correction - not stop the
                            # car.  Escalating it to ``force_stop`` made the
                            # state inescapable: on the 2026-09-11 town run the
                            # car sat 1.838 m off the painted line with
                            # plc_active on all 145 tail frames, the 1.0 m
                            # shift was rejected every frame, and the vehicle
                            # could never move to get back (emergency=1
                            # throughout).
                            steer_path = _steer_pre_plc
                        else:
                            verd = _plc_v
                # --- learned lateral residual (M5-L, default OFF) --------
                # A trained DQN chooses a BOUNDED offset (+-0.5 m, decaying
                # to zero) that is added to the lateral reference the car is
                # already tracking: the training environment measured mean
                # |lat| 0.076 m against 0.128 m for the zero-residual base
                # (40k steps, seed 7).  The switch is the rollback lever and
                # a refusal by the monitor drops the shift, exactly like the
                # painted-line corrector above - so a learned component can
                # never widen the hard guarantees.
                _lat_rl_act = None
                _lat_rl_ok = False
                if LATERAL_RL_ENABLED and _lat_rl is not None:
                    try:
                        _ref_ok = bool(
                            str(out.meta.get("lane_src_sel", "")) == SRC_SENSOR
                            and out.lane_ref is not None
                            and len(out.lane_ref) >= 2)
                        _lat_e = _head_e = None
                        _ref = out.lane_ref if _ref_ok else steer_path
                        if _ref is not None and len(_ref) >= 2:
                            _lat_e, _head_e = _path_errors_steer_frame(
                                np.asarray(_ref, dtype=float), pos, heading)
                        _radius = (_path_radius_m(steer_path, pos, heading)
                                   if steer_path is not None
                                   and len(steer_path) >= 2 else None)
                        _curv = (0.0 if _radius is None
                                 or not np.isfinite(_radius)
                                 or _radius <= 1e-6 else float(1.0 / _radius))
                        _offset = _lat_rl.act(
                            lat_err_m=(0.0 if _lat_e is None else float(_lat_e)),
                            heading_err_rad=(0.0 if _head_e is None
                                             else float(_head_e)),
                            curvature=_curv, speed_mps=float(v),
                            reference_ok=bool(_ref_ok and _lat_e is not None))
                        _lat_rl_act = _lat_rl.last_action
                        # Sign: the residual moves the car's equilibrium to
                        # the RIGHT of the nominal reference by ``offset``
                        # (env: lat settles at -applied, lat is left-positive),
                        # so the path shifts right by the same amount.
                        if steer_path is not None and len(steer_path) >= 2\
                                and abs(_offset) >= PLC_MIN_ENGAGE_M:
                            _steer_pre_rl = steer_path
                            steer_path = shift_path_right(
                                steer_path, pos, float(heading), _offset)
                            try:
                                _rl_v = monitor.evaluate(
                                    scene, steer_path, planner_age_s=0.0,
                                    snapshot_age_s=_sensor_snapshot_age(out),
                                    ego_speed_mps=v)
                                _lat_rl_ok = _rl_v.level != "minimal_risk"
                            except Exception:
                                _lat_rl_ok = False
                            if not _lat_rl_ok:
                                steer_path = _steer_pre_rl
                            else:
                                verd = _rl_v
                    except Exception as _rl_e:
                        _lat_rl_act = None
                        _lat_rl_ok = False
                        if not _lat_rl_warned:
                            _lat_rl_warned = True
                            print(f"[fsd-drive] lateral RL skipped: {_rl_e}")
                steer = 0.0
                pp_alpha = None
                pp_tgt = None
                ff_steer = 0.0
                _steer_away_clamped = False
                _steer_authority_clamped = False
                # T04 terminal contract: the steering authority in force for
                # THIS step (magnitude bound + why).  Computed before the
                # command is shaped and reused by the sub-step loop and the
                # end-zone branch, so every command sent in this tick answers
                # to one number instead of three independent clamps.
                _authority_cap = 1.0
                _authority_src = "full"
                _steer_final_clamped = False
                mode_policy = None
                if DRIVE_MODES_ENABLED:
                    # D5: classify the situation ONCE per tick, before the
                    # command is shaped, so both the steering authority and
                    # the pedal rules below answer to the same mode.  Every
                    # input is evidence this tick already produced.
                    _mode_lat_e = None
                    _mode_radius = None
                    if steer_path is not None and len(steer_path) >= 2:
                        _mode_lat_e, _ = _path_errors_steer_frame(
                            steer_path, pos, heading)
                        _mode_radius = _path_radius_m(steer_path, pos,
                                                      heading)
                    mode_policy = drive_modes.classify(
                        now=now_t, speed_mps=v,
                        target_speed=float(verd.target_speed),
                        stop_commanded=bool(
                            chosen.path is None
                            or verd.level == "minimal_risk"
                            or (rem_end is not None
                                and rem_end < END_STOP_M)),
                        risk_braking=bool(
                            getattr(verd, "risk_kind", "")
                            == "braking_obstacle"
                            and verd.target_speed > 0.0),
                        radius_m=_mode_radius,
                        lateral_error_m=_mode_lat_e,
                        perception_ok=bool(
                            str(getattr(verd, "lane_ref_src", "none"))
                            != "none"),
                        elapsed_s=max(0.0, now_t - t0))
                if steer_path is not None and len(steer_path) >= 2:
                    # Same conversion as the proven rule autopilot: PurePursuit
                    # returns the steering ANGLE (rad), BeamNG expects a
                    # normalized input with the OPPOSITE sign (left target ->
                    # positive angle -> negative input).  Feeding the raw angle
                    # (as before 2026-08-22) steered the car the WRONG WAY at
                    # the town junction - the route bent left, the raw positive
                    # steer was applied as right, yaw swung -32 -> -70 deg and
                    # every candidate crossed the lane boundaries -> wedged.
                    # Also rate-limit like m5_autopilot so the wheel does not
                    # slam from lock to lock on a flickering reference.
                    # Speed-adaptive lookahead like the proven rule autopilot:
                    # a fixed 5 m lookahead at the hairpin lands the target ON the
                    # bend instead of past it, so the wheel barely turns and the
                    # car understeers off the road before the corner (mountain run
                    # 2026-08-26 run_fix11: at (727.1,757.5) the controller only
                    # asked -0.12 and the car missed the first hairpin, then only
                    # looping arcs were left).  Computed from the BASE lookahead
                    # each frame (no compounding ratchet).
                    pp.lookahead = float(np.clip(
                        5.0 + 0.55 * max(0.0, v), 4.0, 16.0))
                    steer_rad, pp_tgt, pp_near = pp.steering(
                        pos, heading, np.asarray(steer_path))
                    steer_rad = float(steer_rad)
                    ff_steer = _path_curvature_ff(steer_path, pos, heading)
                    if STEER_BLEND_ENABLED:
                        # D2: Pure Pursuit stays the base; the blend only
                        # ADDS the lateral/heading feedback terms, with the
                        # speed schedule in control/blend.py.
                        _lat_e, _head_e = _path_errors_steer_frame(
                            steer_path, pos, heading)
                        _blend = blend_steering(
                            -steer_rad / 0.6, ff_steer, _lat_e, _head_e,
                            float(v), weights=steer_blend_w)
                        new_steer = float(np.clip(_blend.steer, -1.0, 1.0))
                        steer_blend_digest = _blend.digest()
                    else:
                        new_steer = float(np.clip(
                            -steer_rad / 0.6 + ff_steer, -1.0, 1.0))
                    if mode_policy is not None                             and mode_policy.steer_gain != 1.0:
                        # D5: a launch must not yank the wheel (STARTING),
                        # a low-speed alignment keeps its corrections gentle
                        new_steer = float(np.clip(
                            new_steer * float(mode_policy.steer_gain),
                            -1.0, 1.0))
                    # Speed-adaptive steering cap (same as the proven rule
                    # autopilot): at speed a full-lock correction swings the
                    # car far past the lane direction (the FSD runs showed
                    # 40-60 deg over-rotation at the junction exits, mountain
                    # runs 2026-08-27 fix31/32).  The rule autopilot caps the
                    # wheel by v^2 so high-speed corrections stay gentle.
                    v_sq = max(v * v, 2.0)
                    steer_cap = max(0.10, min(1.0, 5.0 * 2.9 / v_sq / 0.6))
                    # Low-speed cap: full lock at 2 m/s is a ~2.9 m radius
                    # circle and builds a yaw rate the slow control loop
                    # cannot catch - the car swings around the junction
                    # instead of converging onto the lane.  0.45 (~10.7 m
                    # radius) cannot track the 8 m hairpin fillet, so the
                    # first -110 -> -24 deg bend was run wide every time
                    # (fix44: lat_l=-7.7 at the apex, then reverse-loops).
                    # 0.55 (~8.8 m radius) matches the hairpin geometry; the
                    # old 0.55 over-rotation (fix40, 9.7 m/s downhill) is
                    # now blocked by the hard speed governor below.
                    steer_cap = min(steer_cap, 0.55)
                    new_steer = float(np.clip(new_steer, -steer_cap, steer_cap))
                    # Yaw-rate damper: oppose a fast rotation that is not
                    # being commanded (left rotation -> steer right).  It must
                    # NOT fight a hard commanded turn - in the hairpin the car
                    # needs ~0.35 rad/s of yaw and the damper cut the full-lock
                    # input from -0.55 to -0.46, so the car ran wide off the
                    # road (fix49: lat_left -7.5 m at the apex).  Only damp
                    # while the wheel is not already at a strong commanded
                    # angle.
                    if abs(yaw_rate) > 0.3 and abs(new_steer) < 0.35:
                        new_steer = float(np.clip(
                            new_steer + 0.25 * yaw_rate,
                            -steer_cap, steer_cap))
                    # Never keep rotating the car AWAY from the road.
                    # Measured 2026-09-21: +0.41..+0.55 held for ~3 s at
                    # 0.2-2 m/s rotated the nose 23 deg off the road
                    # direction while the car crept; it then coasted off
                    # the pavement into a roadside tree (damage 86.2,
                    # crashsite.png).  Steering TOWARD the road direction
                    # is never clamped - only the command that increases
                    # the deviation.
                    _steer_pre_away = new_steer
                    new_steer = clamp_steer_away_from_road(
                        new_steer, heading,
                        _ref_bearing(route_local, pos))
                    _steer_away_clamped = bool(
                        abs(new_steer - _steer_pre_away) > 1e-9)
                    # Reference-stability authority (P1-2): an unpaired or
                    # not-yet-stable reference may nudge, not steer to lock
                    # - the crash run held +0.55 while the reference was
                    # flipping between own lane, oncoming and whole-road.
                    _ref_authority = str(out.meta.get("ref_authority") or "")
                    out.meta["steer_pre_authority"] = _steer_pre_auth = round(float(new_steer), 4)
                    if (REF_STABILITY_ENABLED
                            and _ref_authority == "limited"):
                        new_steer = float(np.clip(
                            new_steer, -REF_STABILITY_LIMITED_STEER,
                            REF_STABILITY_LIMITED_STEER))
                        _steer_authority_clamped = bool(
                            abs(new_steer - _steer_pre_auth) > 1e-9)
                    else:
                        _steer_authority_clamped = False
                    # T04: the authority is a property of the STEP, not of
                    # the request.  Handing it to the shaper is what stops a
                    # comfort filter from emitting more than the car is
                    # allowed to do - measured 2026-09-22 through this very
                    # loop: with the wheel at 0.40 and the stabiliser
                    # withdrawing authority to 0.15, the wire still carried
                    # 0.40 for the whole ramp-down.
                    _authority_cap = float(steer_cap)
                    _authority_src = "mode"
                    if (REF_STABILITY_ENABLED
                            and _ref_authority == "limited"):
                        _authority_cap = min(_authority_cap,
                                             float(REF_STABILITY_LIMITED_STEER))
                        _authority_src = "mode+ref_stability"                    # D3: the shaper must start from whatever was last
                    # commanded (stop / end-zone branches assign ``steer``
                    # directly), exactly like the old smooth_steer did.
                    steer_shaper.value = float(prev_steer)
                    steer = steer_shaper.update(new_steer, dt,
                                                cap=_authority_cap)
                    # ...and re-check the OUTPUT against the constraints
                    # that are directional rather than a magnitude bound.
                    # The away-clamp is one: the shaper can carry an earlier
                    # wrong-way angle through a tick boundary.
                    _steer_post_away = clamp_steer_away_from_road(
                        steer, heading, _ref_bearing(route_local, pos))
                    if abs(_steer_post_away - steer) > 1e-9:
                        steer = _steer_post_away
                        steer_shaper.force_state(steer)
                        _steer_away_clamped = True
                    prev_steer = steer
                    pp_alpha = _pp_alpha_deg(pp_tgt, pos, heading)

                # Longitudinal plan from the FULL RAW nav route, never the
                # local resampled window: the local window starts ON the
                # corner and its Catmull-Rom resample rounds the hairpin into
                # a 4-5 m sweep, so the curvature profile reads 4-5 m/s into
                # the bend and the car understeers off the road (mountain run
                # 2026-08-23, run_fix6: plan_v 4.9-6.0 at the first hairpin,
                # car left the road 3-10 m west of the route and never came
                # back).  The raw road-graph polyline keeps the 90-degree
                # kink - its look-ahead profile caps the entry speed at
                # ~1.7 m/s, which is the speed the bend can actually take.
                if route_round is not None and route_arc is not None\
                        and route_rad is not None:
                    _rfull = route_round
                    _ga = route_arc
                    # Arc-length projection (not nearest-vertex): the nearest
                    # vertex can flip between two close route samples frame to
                    # frame, which snapped the sampled profile speed by whole
                    # m/s on straight segments; the projection stays stable.
                    _proj_s = float(_project_arc(_rfull, pos[:2]))
                    try:
                        # Profile the ROUNDED full route, not the raw road-graph
                        # polyline: the graph collapses the first hairpin into a
                        # sharp vertex whose curvature profile caps the bend at
                        # ~1.7 m/s - at that speed the tyres scrub and the car
                        # cannot even turn (steering probe 2026-08-27).  The
                        # rounded route (same 8 m fillet the lane centre uses)
                        # lets the bend be taken at a speed the steering can
                        # actually execute.  The rounded polyline, its arc
                        # lengths and per-vertex radii are precomputed once
                        # before the loop (route_round/route_arc/route_rad).
                        _sp_raw = _spf_raw(
                            _rfull, scene,
                            target_speed=float(args.speed),
                            # Corridor-open clutter (dense junction/end-zone
                            # LiDAR that still leaves a free band) must not
                            # pin the full-route plan to the 1 m/s MIN_SPEED -
                            # the safety monitor keeps the same cruise floor
                            # when its corridor is open.
                            obstacle_min_speed=(
                                max(_PROF_MIN_SPEED,
                                    0.4 * float(args.speed))
                                if verd.corridor_open else _PROF_MIN_SPEED))
                        if len(_sp_raw):
                            # The full-route profile is indexed along the WHOLE
                            # route; [0] is the speed at the ROUTE START, not at
                            # the car.  Sample the profile at the nearest route
                            # point so a hairpin 100 m into the route still caps
                            # the speed when the car reaches it (run_fix25:
                            # plan_speed stayed at the start speed into the bend).
                            _i = int(np.clip(
                                int(np.searchsorted(_ga, _proj_s)),
                                0, len(_rfull) - 1))
                            out.best_speed = float(_sp_raw[_i])
                            out.meta["plan_src"] = "nav_round"
                    except (TypeError, ValueError, IndexError):  # 静默=限速失效
                        pass
                    # Tight-bend entry governor: the ~1.4 s control tick lets the
                    # car overshoot the profiled corner speed by ~+1 m/s mid-tick
                    # (fix45: 4.4 target -> ~5.5 actual at the first hairpin, ran
                    # wide off the left edge).  For a bend tighter than 15 m in
                    # the next 12 m, cap the plan speed at sqrt(1.5*R) so the
                    # actual peak stays near 4 m/s, where the 0.55 steering cap
                    # (~8.8 m radius) can track the 8 m hairpin fillet.
                    try:
                        _gi = int(np.clip(
                            int(np.searchsorted(_ga, _proj_s)),
                            0, len(_rfull) - 1))
                        _ghi = int(np.searchsorted(_ga, _proj_s + 12.0))
                        _lo = max(1, _gi)
                        _hi = min(_ghi, len(route_rad) - 2) + 1
                        _rmin = 1e9
                        if _lo < _hi:
                            _rmin = float(np.min(route_rad[_lo:_hi]))
                        if _rmin < 15.0:
                            # Turn-angle gate: only a REAL bend deserves the
                            # hairpin speed cap.  A rounded junction corner /
                            # resample wiggle can measure R~3 m over 12 m while
                            # turning <30 deg total; capping there parked the
                            # plan at sqrt(1.3*3)=1.97 and the car crawled 5+ s
                            # through a widening junction (fsd opt23 t=36-45,
                            # lat_right 1.5->4.2).  A true hairpin turns
                            # 60-180 deg over the same window.
                            if _route_turn_deg(route_round, _lo, _hi) >=\
                                    BEND_GOV_MIN_TURN_DEG:
                                # Floor the implied radius: the 0.8 m resample
                                # can measure a hairpin fillet edge as R~0.8 m
                                # (three nearly-collinear points), which caps
                                # the plan at ~1 m/s and stands the car dead
                                # on the approach (fix65: plan=1.00 at the
                                # second bend, v=5.6 -> brake-to-0).  Real
                                # roads never bend tighter than ~3 m; anything
                                # smaller is a sampling artifact.
                                _rmin = max(_rmin, 3.0)
                                out.best_speed = float(min(
                                    out.best_speed, math.sqrt(1.3 * _rmin)))
                                out.meta["plan_src"] = "nav_round+gov"
                    except Exception:
                        pass
                    # FSD-realism speed cap: slow on what the sensors SEE.
                    # The nav-route profile above is navigation intent; when
                    # the BEV road mask curves ahead, the plan is capped from
                    # PERCEPTION only (docs/fsd_realism.md §2).
                    try:
                        if out.drivable is not None:
                            _pg = OccupancyGrid(
                                60, 60, 0.5,
                                origin=(float(pos[0]), float(pos[1])),
                                heading=float(heading))
                            _pg.drivable = np.asarray(out.drivable, dtype=float)
                            _pcap = perception_curve_speed(_pg, out.best_speed)
                            if _pcap < out.best_speed:
                                out.best_speed = _pcap
                                out.meta["plan_src"] = "perception-curve"
                    except (TypeError, ValueError, IndexError):
                        pass
                # control from the (possibly degraded) target speed, but never
                # exceed the *planned* speed along the chosen trajectory - the
                # FSD longitudinal plan (bend deceleration, obstacle brake
                # band) must govern the actual pedals.
                plan_speed = out.best_speed if out.best_speed > 0.0\
                    else float(args.speed)
                if _strict_no_lane and not verd.path_hold_active:
                    # No current perception lane means NO MOTION in strict
                    # mode, regardless of which candidate won arbitration.
                    # E2E/BC are perception-driven models, but neither gives
                    # a reliable current lane boundary when the painted/LiDAR
                    # lane is unavailable; allowing them here let the car
                    # drift half outside the road (user screenshot,
                    # town 2026-09-07).
                    # EXCEPTION - bounded PATH_HOLD (plan phase B): the
                    # monitor is serving the last VERIFIED trajectory inside
                    # its hold window and re-checked it against this tick's
                    # scene; the hold's own (decaying) cap owns the target
                    # instead of a zero-speed latch.
                    plan_speed = 0.0
                    plan_sm = 0.0
                # Traffic-light action: vision head (colour blob) fused with
                # the game's authoritative road-link signal state via
                # merge_signal_vision.  The game state wins when it knows the
                # light; a confident vision RED stops the car at the line.
                # Green never forces motion - the planner / safety monitor
                # still own the pedals, so the car simply resumes when the
                # light turns green.
                if not args.no_signal and now_t - sig_rule_t > SIGNAL_RULE_POLL_S:
                    sig_rule_t = now_t
                    try:
                        _rr = conn.read_current_road_rule(
                            pos, (math.cos(heading), math.sin(heading), 0.0))
                        if (_rr is not None and _rr.n1 and _rr.n2
                                and conn.vehicle is not None):
                            _sigs = conn.read_signal_snapshot(
                                conn.vehicle.vid, _rr.n1, _rr.n2)
                            _sel = select_signal_rule(_sigs, pos[:2],
                                                      heading=heading)
                            sig_rule_state = (
                                _sel.state if _sel is not None else None)
                    except Exception:
                        sig_rule_state = None
                _sig_final, _sig_src = merge_signal_vision(
                    sig_rule_state,
                    str(out.meta.get("signal_state") or "none"),
                    float(out.meta.get("signal_conf", 0.0) or 0.0),
                    trust_vision_conf=SIGNAL_CONF_MIN)
                out.meta["signal_src"] = _sig_src
                if not args.no_signal and _sig_final == "red":
                    plan_speed = 0.0
                    plan_sm = 0.0
                # a rule fallback does not get the FSD plan speed; cap it to a
                # cautious creep so the L2 fallback is gentle
                if chosen.source == "rule":
                    plan_speed = min(plan_speed, 3.0)
                plan_raw_speed = float(plan_speed)
                # Perception-only off-road measure for this tick: how far
                # the body sticks out past a DETECTED lane boundary.  Used
                # by the learned decision layer below, the off-road hard
                # stop / recovery branches and the telemetry.  0.0 also
                # means "no boundary seen", never a map fallback.
                road_off = _perception_off_road_m(out, pos, heading)
                # M4 DQN decision layer: cap the plan target with the learned
                # cruise/ease/slow decision from the stack's own perception.
                # It can only SLOW the plan - steering and every safety layer
                # stay authoritative - so a bad policy costs comfort, never
                # safety.
                #
                # The end-pull zone is exempt: inside END_PULL_START_M the
                # end-zone ease/hold/alignment-creep ladder below owns the
                # longitudinal target, and a learned "slow"/"ease" action
                # there only fights the deterministic stop (the creep branch
                # already runs slow by construction).  Skipping the policy
                # keeps the final approach repeatable.
                dqn_action = None
                dqn_ms = None
                dqn_cap = float("inf")
                _end_zone = _in_end_pull_zone(rem_end)
                if dqn_rt is not None and not _end_zone:
                    try:
                        dqn_action, dqn_ms = dqn_rt.predict(
                            speed=v,
                            target_speed=max(0.5, float(plan_speed)),
                            fwd_clearance=out.forward_clearance,
                            closest_obs=(None if verd.closest_obs_m > 900.0
                                         else float(verd.closest_obs_m)),
                            # Unmeasured lateral error feeds the policy as 0.0:
                            # the DQN was trained with that encoding, and
                            # "no reference" already fails closed elsewhere.
                            lane_dev=(0.0 if getattr(verd, "lane_dev_m", None) is None
                                      else float(verd.lane_dev_m)),
                            road_off=road_off,
                            n_tracks=len(out.tracks))
                        dqn_cap = min(
                            plan_speed,
                            action_to_target(dqn_action, plan_speed))
                    except Exception:
                        dqn_action = None
                        dqn_ms = None
                # Rate-limit the plan (PLAN_* constants): transient LiDAR
                # clutter at junctions/end zones must not snap the plan
                # 6.0 <-> 1.0 between ticks and make the controller brake
                # then relaunch (opt22).  Real bends still decelerate - the
                # profile drops smoothly over many frames, well inside the
                # down rate - and the safety monitor / force-stop remain the
                # authority for genuine emergencies.
                _dplan = float(np.clip(
                    plan_raw_speed - plan_sm,
                    -PLAN_DOWN_RATE_MPS2 * dt,
                    PLAN_UP_RATE_MPS2 * dt))
                plan_sm = float(plan_sm + _dplan)
                plan_speed = plan_sm
                target = min(_SpeedCap(verd.target_speed, "monitor"), _SpeedCap(plan_speed, "plan"), _SpeedCap(float(args.speed), "args_speed"),
                             _SpeedCap(dqn_cap, "dqn"), _lat_err_cap_step(out.meta, now_t, v, long_planner))
                if mode_policy is not None                         and np.isfinite(mode_policy.max_speed_mps):
                    # D5: CONTROLLED_STOP caps to zero, RECOVERY creeps
                    target = min(target, _SpeedCap(float(mode_policy.max_speed_mps), "mode_policy"))
                # Heading-error speed scrub: the nav route is the intent;
                # when the nose drifts off it (oscillation / over-rotation)
                # slow down so the steering loop converges instead of
                # feeding the swing.  Falls back to no-op when the local
                # route bearing cannot be measured.
                _rh_b = _ref_bearing(route_local, pos)
                if _rh_b is not None:
                    _hdg_dev = abs((float(heading)
                                    - math.radians(_rh_b) + math.pi)
                                   % (2.0 * math.pi) - math.pi)
                    _hdg_deg = math.degrees(_hdg_dev)
                    if _hdg_deg > HEADING_DEV_START_DEG:
                        _k = min(1.0, (_hdg_deg - HEADING_DEV_START_DEG)
                                 / (HEADING_DEV_FULL_DEG
                                    - HEADING_DEV_START_DEG))
                        _hdg_cap = (HEADING_DEV_FLOOR_MPS
                                    + (HEADING_DEV_CAP_MPS
                                       - HEADING_DEV_FLOOR_MPS)
                                    * (1.0 - _k))
                        target = min(target, _SpeedCap(_hdg_cap, "heading_dev"))
                # No-route guard: without ANY reference line there is no map
                # prior to keep the car on the road (opt13 2026-08-28).  The
                # test is "is there any reference?", not "is nav_route set?":
                # `--scenario-json` runs leave nav_route unset on purpose and
                # supply nav_route_ref instead.  See ``_no_route_crawl_cap_mps``.
                target = min(target, _SpeedCap(_no_route_crawl_cap_mps(
                    nav_route, nav_route_ref), "no_route"))
                # Map road-edge guard: the nav centreline + real DecalRoad
                # edge rows are the map prior for "where the road is".  Once
                # the ego is beyond the local road edge (grass/verge on the
                # right, oncoming lane on the left) the car must not keep
                # driving - crawl at 0.5 m/s; the monitor still stops it if
                # the path is blocked.  The centreline is used instead of the
                # raw edge polylines because edge rows fold at junctions and
                # go stale past the last graph node (town run10: a folded
                # edge corner reported 3.2 m off-road on a straight section
                # while the car sat on the centreline).
                # Definitively off-lane (PERCEPTION only, computed above):
                # the body is more than ROAD_OFF_STOP_M past a detected
                # boundary.  The hard stop + hold is applied further down
                # together with the other override branches; ``off_recover``
                # also suppresses the reverse escape (never back further
                # out).  The old map crawl ladder that lived here was dead
                # code and map-based - see the constant comment above.
                off_recover = bool(road_off > ROAD_OFF_STOP_M)
                # End-of-route (rem_end computed above from the FULL nav route
                # arc, so it never goes None when the local window collapses):
                # ease to a stop while still in the lane instead of parking
                # over the edge line at the road end (opt15).
                if rem_end is not None:
                    if rem_end < END_STOP_M:
                        target = _SpeedCap(0.0, "route_end_stop")
                    elif rem_end < END_START_SLOW_M:
                        target = min(target, _SpeedCap(END_SLOW_MPS, "route_end_slow"))
                # Warm-up crawl + stale-tick scrub (real-time mode): before
                # the object head is live, or after an unusually long tick,
                # the car has been driving open-loop - keep it slow.
                if time.time() < warmup_until and not out.meta.get("object_head"):
                    target = min(target, _SpeedCap(WARMUP_SPEED_MPS, "warmup"))
                if _wall_dt > STALE_CTRL_S:
                    target = min(target, _SpeedCap(STALE_CTRL_SPEED_MPS, "stale_tick"))
                _yaw_steer, _yaw_work = abs(_sent_steer), time.time() - _f0; _yaw_cap = open_loop_yaw_cap_mps(_yaw_steer, _yaw_work, period_s=1.0 / REALTIME_CTRL_HZ); target = min(target, _SpeedCap(_yaw_cap, "open_loop_yaw"))
                # Safety clearance along the EXECUTED path (FSD vector-space
                # safety layer): the grid obstacle layer the planner itself
                # scored against is the authority, so a wall beside the nose
                # that the chosen arc turns away from does not park the car
                # (town corner run 2026-08-21: planner picked a feasible arc,
                # raw LiDAR foliage read 0.5 m and the emergency layer
                # force-stopped every frame).  A path that really is blocked
                # still forces the same stop.  ``inf`` from
                # ``path_grid_clearance_m`` MEANS the path is clear - it must
                # not be treated as "missing" (run 2026-08-22: the fallback
                # replaced a clean-path inf with the raw heading corridor
                # 0.19 m at a town corner and parked a car that was steering
                # fine).  The raw-sensor heading corridor is only the last
                # line when there is NO planned path at all.
                # ``plc_rejected`` no longer escalates to a vehicle stop: the
                # rejected shift is skipped and the approved un-shifted path
                # is driven instead (see the fallback above).  Keeping it here
                # made the state inescapable - a car parked 1.838 m off the
                # line had its correction rejected on every frame, so it was
                # force-stopped on every frame and could never drive back.
                # The telemetry field is kept for diagnosis.
                _stop_who_label = _stop_who(
                    _pl_fail_closed, painted_body_cross,
                    verd.level == "minimal_risk")
                force_stop = bool(_stop_who_label)
                if force_stop:
                    target = _SpeedCap(0.0, _stop_who_label)
                fwd_clear = float("inf")
                clear_src = "none"
                clear_valid = False
                clear_age = None
                if chosen.path is not None and len(chosen.path) >= 2:
                    fwd_clear, _surface_stop = _execution_clearance(
                        out, steer_path, grid, pos, _strict_lane, v)
                    if _surface_stop:
                        force_stop = True
                        target = _SpeedCap(0.0, "path_surface")
                    elif _strict_lane and out.meta["execution_surface"]["swept_obstacle"]:
                        force_stop = True
                        target = _SpeedCap(0.0, "swept_obstacle")
                    elif _strict_lane:
                        target = min(target, _SpeedCap(
                            out.meta["execution_surface"]["speed_cap_mps"], "path_surface"))
                    clear_src = ("raw_bumper" if out.meta["execution_surface"].get(
                        "near_bumper_m") == fwd_clear else "path_grid")
                    # The grid is fused from the LiDAR sweep and the BEV
                    # layer, so the reading is only as fresh as the older
                    # of the two - and a missing grid is unknown, not
                    # clear (``path_grid_clearance_m`` returns inf there).
                    clear_valid = grid is not None
                    clear_age = _perception_age_s(out, ("range_s", "bev_s"))
                else:
                    fwd_clear = float(out.forward_clearance)
                    clear_src = "raw_corridor"
                    # An EMPTY hit list also returns inf: "no measurement"
                    # must not read as "corridor clear".
                    clear_valid = bool(getattr(out, "ray_hits", None))
                    clear_age = _perception_age_s(out, ("range_s",))
                # Temporal guard (``planning.clearance_guard``): the raw
                # reading is instantaneous, so one anomalous frame replaces
                # last tick's verdict.  Town run 2026-09-20 accelerated
                # through a 1.20 m reading (inside the 3.5 m/s reserve) and
                # hit at -0.25 m; 31 recorded single-frame steps take it
                # from below 2 m to above 8 m.  A DECREASE passes
                # immediately; an INCREASE is bounded by the last few
                # frames' minimum until corroborated.  Never raises.
                clear_read = clear_guard.update(
                    fwd_clear, now_t, valid=clear_valid, age_s=clear_age)
                fwd_clear_guarded = float(clear_read.value)
                if np.isfinite(fwd_clear_guarded):
                    need = emergency_stop_clearance_m(v)
                    clearance_stop, cap = emergency_speed_limit_mps(fwd_clear_guarded, need)
                    force_stop = bool(force_stop or clearance_stop or cap <= 0.)
                    target = min(target, _SpeedCap(cap if not force_stop else 0.0, "clearance"))
                _tgt_who, target = getattr(target, "who", "?"), float(target)  # unwrap: type() stays float
                # D8: shrink target to what the path can still stop on (pure min; abstains on unknown). D7 unchanged.
                target = _horizon_target(target, chosen.path, _audited_path,
                                        _hold_audit, out.meta)
                # Smooth the effective target: ramp toward the raw plan at a
                # bounded rate (sim time), so the corner governor stepping the
                # plan from 6 to 3.2 m/s in one tick cannot flip the pedals.
                # A safety force-stop bypasses the ramp and brakes immediately.
                if force_stop:
                    target_sm = 0.0
                elif LONG_PLAN_ENABLED:
                    # D4: compose curvature / lateral accel / obstacle TTC /
                    # perception confidence, then shape the reference with
                    # accel AND jerk limits.  The emergency branches above
                    # (force_stop / hard stop) never reach this path, so the
                    # comfort shaping cannot delay a safety action.
                    _lt = long_planner.update(
                        speed_mps=v, dt=dt, plan_speed=target,
                        radius_m=_path_radius_m(steer_path, pos, heading),
                        gap_m=getattr(verd, "risk_closest_m", None),
                        ttc_s=getattr(verd, "min_ttc_s", None),
                        road_conf=(out.meta.get("lane_envelope")
                                   or {}).get("confidence"),
                        line_conf=out.meta.get("line_conf_current"))
                    # Clamped against `target` too, not just the plan:
                    # the planner shapes the approach to a speed, it does
                    # not get to pick a higher one than the monitor.
                    target_sm = final_target_speed(
                        float(_lt.reference), plan_speed, target)
                    long_digest = _lt.digest()
                else:
                    target_sm = _ramped_target_speed(
                        target_sm, target, plan_speed, dt)
                target_sm = final_target_speed(
                    target_sm, plan_speed, target, force_stop=force_stop)
                thr, brk = speed_ctrl.update(
                    target_sm, v, dt=min(0.25, max(0.01, dt)))
                # Downhill-start throttle guard: on the descent the car
                # accelerates by gravity alone, so feeding throttle near the
                # plan overshoots the bend speed and the governor then brakes
                # it to a standstill every tick (fix61-64: v 0 -> 4.4 -> 0).
                # Below a low speed, hold the pedal near idle and let gravity
                # bring the speed up to the plan; the controller resumes once
                # the speed is there.
                if v < 2.5 and signed > 0.3 and target_sm <= plan_speed:
                    thr = min(thr, 0.25)
                # Downhill acceleration cap: once the car is rolling, full
                # throttle demand plus gravity overshoots the plan in one
                # 0.66 s burst (opt8: 0.80 throttle -> 2.7 -> 7.3 m/s).
                # Cap the pedal while approaching the target so gravity does
                # most of the work; the plan governor trims the rest.
                if v > 2.5 and signed > 0.5 and v < target_sm - 0.5:
                    thr = min(thr, 0.35)
                # (The old "corner brake zone" here is gone: with the sim
                # paused and stepped in 0.33 s bursts the speed controller
                # reacts within one burst, while the zone caused an
                # accelerate -> brake-to-stop oscillation - fix54 reached
                # v=3.6 then brk=0.8 stopped it dead at every tick.  The
                # plan-speed governor below still hard-brakes overshoot.)
                # Soft overspeed governor: never let the car exceed the
                # commanded cruise speed by more than 1 m/s regardless of
                # the smoothed pedal state.  The old brk=1.0 here stopped
                # the car DEAD on the downhill, then the controller relaunched
                # with full throttle -> 0 <-> 7.8 m/s bang-bang (opt8).
                # Taper the throttle off between +0.5 and +1.3 m/s overshoot
                # instead of the old hard cut at +1.0.  A hard cut to 0 then
                # a full re-launch made a +/-0.9 m/s speed wave around cruise
                # (opt21: 49 throttle on/off flips in 169 frames); a gradual
                # taper removes the relaunch kick while the plan governor's
                # gentle GOV_BRAKE still trims the overshoot.
                _ov = v - (float(args.speed) + 0.5)
                if _ov > 0.0:
                    thr *= float(np.clip((0.8 - _ov) / 0.8, 0.0, 1.0))
                # Plan-speed governor: never let the car exceed the planned
                # corner speed by more than 0.8 m/s even within one tick -
                # the profile alone is sampled at tick boundaries and the
                # car can overshoot a 4.4 m/s hairpin plan to ~5.5 mid-tick.
                if v > plan_speed + GOV_ON_MPS:
                    gov_brake = True
                elif not (v > plan_speed + GOV_OFF_MPS):
                    gov_brake = False
                if gov_brake:
                    thr, brk = 0.0, max(brk, GOV_BRAKE)
                # Stuck detection: see ``_counts_as_stuck`` for the two
                # states it covers and why the command-stop case needed its
                # own rule.
                _near_obs = float(getattr(verd, "closest_obs_m", 999.0)
                                  or 999.0)
                if _counts_as_stuck(
                        has_path=(chosen.path is not None),
                        force_stop=bool(force_stop), v=v, thr=thr,
                        plan_speed=plan_speed, near_obs_m=_near_obs,
                        rem_end=rem_end,
                        # 上一帧**实际下发**的刹车（rate-limit 之后）才是
                        # 此刻作用在车上的制动；本帧 controller 的原始 brk
                        # 在目标速度 > 车速时恒为 0，用它做"刹车释放重叠"
                        # 过滤等于没过滤（2026-11-05 复核）。
                        brk=prev_brk):
                    stuck_t += max(0.0, float(dt))
                else:
                    stuck_t = 0.0
                stuck = stuck_t >= 2.5
                # hard stop when no path remains, the raw-sensor forward
                # clearance is inside the braking reserve (never grind into a
                # wall / wedge the car into a too-narrow gap), or the car is
                # stuck spinning against an obstruction
                pb = 0.0  # handbrake: hold the car on a slope while stopped
                # Slope-creep assist: the planner keeps a CLEAR forward path
                # while the car cannot move (e.g. stopped at the bottom of a
                # dip facing uphill).  Full throttle for a bounded window lets
                # it climb before the reverse escape is allowed to arm - the
                # fix41 east-side dip at (756.7,740.6) had fwd=8.6 clear but
                # the stuck detector sent the car backwards downhill instead
                # of giving it torque.
                climb = False
                if (stuck and not force_stop and not off_recover
                        and chosen.path is not None
                        and len(chosen.path) >= 2
                        # the GUARDED clearance: a one-frame spike must not
                        # be enough to authorise full throttle either
                        and _climb_clearance_ok(fwd_clear_guarded)):
                    if climb_t < CLIMB_ASSIST_S:
                        climb = True
                        climb_t += max(0.0, float(dt))
                    else:
                        climb_t = 0.0  # give up climbing -> allow reverse
                        if not rman.enabled:
                            stuck_t = 0.0
                            stuck = False
                if (chosen.path is None or force_stop or stuck)\
                        and not climb and not off_recover:
                    thr, brk = 0.0, 1.0
                    steer = 0.0
                    stopps += 1
                    pb = 1.0
                if climb:
                    thr, brk = 1.0, 0.0
                    steer = 0.0
                    pb = 0.0
                # Controlled reverse escape: when NO drivable forward path
                # remains (dead-end / wedged nose) and the space BEHIND the
                # car is clear, back up a bounded distance in R, then let the
                # planner re-attempt a forward path.  This is the "reverse to
                # find a feasible path" behaviour; it never reverses while a
                # forward path exists and never reverses blindly (no rear
                # clearance data -> stay stopped).
                has_forward_path = (chosen.path is not None
                                    and len(chosen.path) >= 2
                                    and not force_stop and not stuck) or climb\
                    or off_recover
                # Arrived at the destination: once inside the stop zone and
                # nearly stopped, treat the forward path as present so the
                # reverse escape never backs the car over the line at the end
                # (opt18: rev=1 at the goal moved the car onto the oncoming
                # lane and it parked over the line).
                if rem_end is not None and rem_end < END_STOP_M and v < 0.6:
                    has_forward_path = True
                rear_clear_m = None
                if not has_forward_path and grid is not None:
                    try:
                        _bh = float(heading) + math.pi
                        _ln = np.array([math.cos(_bh), math.sin(_bh)])
                        _lt = np.array([-_ln[1], _ln[0]])
                        _best = float("inf")
                        for _lat in (0.0, -1.5, 1.5):
                            _o = pos[:2] + _lat * _lt
                            for _ds in np.arange(1.0, 10.0, 0.4):
                                _wx = float(_o[0] + _ds * _ln[0])
                                _wy = float(_o[1] + _ds * _ln[1])
                                _cell = grid.world_to_cell(_wx, _wy)
                                if _cell is not None:
                                    _r, _c = int(_cell[0]), int(_cell[1])
                                    if (0 <= _r < grid.obstacle.shape[0]
                                            and 0 <= _c < grid.obstacle.shape[1]
                                            and grid.obstacle[_r, _c] > 0):
                                        _best = min(_best, _ds - 0.5)
                                        break
                        rear_clear_m = (float(_best) if _best < float("inf")
                                         else 40.0)
                    except Exception:
                        rear_clear_m = None
                # The reverse-escape policy lives in the state machine
                # itself (``rman.enabled``, set from --strict above) so it
                # is unit-testable instead of being an inline condition
                # here.  See ReverseManeuver.enabled for the measured
                # 2026-09-18 live numbers.
                rm = rman.decide(has_forward_path=has_forward_path,
                                 rear_clear_m=rear_clear_m,
                                 signed_speed=signed,
                                 pos2d=pos[:2], dt=dt)
                gear_use = fwd_gear
                if not rm.active:
                    rev_thr = REV_THR_BASE   # reset the escape ramp
                if rm.active:
                    # Bounded reverse: gear R, slow, straight back (steering
                    # centred) until the state machine releases the attempt.
                    gear_use = rm.gear
                    steer = 0.0
                    pb = 0.0  # the car must roll for the escape
                    if signed >= -0.05:
                        # Gentle R throttle: 0.25 ramped the car to -3 m/s in
                        # ~1.5 s (fix37); 0.10 still reached -3.0 on the
                        # east-side slope (fix41).  0.06 keeps the escape
                        # near the -0.4 m/s target even on a mild grade.
                        # No throttle once the car is ALREADY rolling back
                        # (signed < -0.05): on a downhill slope gravity does
                        # the backing, adding throttle only rolls it further
                        # before the brake catches (east-side roll-back).
                        # ON GRASS 0.06 cannot overcome rolling resistance:
                        # the escape then pulses forever without moving
                        # (fsd_benchmark mountain 2026-09-05: 28 s stuck at
                        # road_off ~0.9 with rev_state cycling).  Ramp the
                        # throttle while the car is not yet rolling back;
                        # the -0.4 m/s target brake + rear_clear stop keep
                        # the ramp bounded.
                        rev_thr = min(REV_THR_MAX, rev_thr + REV_THR_STEP)
                        thr, brk = rev_thr, 0.0
                    elif signed > rm.target_speed_mps:
                        # Approaching the reverse target: back off the
                        # throttle and brake softly instead of waiting for a
                        # full overshoot (control ticks are ~1.4 s apart).
                        thr, brk = 0.0, 0.6
                    else:
                        # Backward speed already beyond the target (downhill
                        # roll): brake hard AND handbrake - 0.8 alone let the
                        # car run away to -7 m/s on a slope (run_fix17).
                        thr, brk, pb = 0.0, 1.0, 1.0
                    # Extra stop margin when the rear space is nearly gone.
                    if rear_clear_m is not None and rear_clear_m <= 2.0:
                        thr, brk, pb = 0.0, 1.0, 1.0
                elif reversing:
                    # Passive reverse guard (unintended backward motion, e.g.
                    # a wall bounce): brake, centre the wheel, no throttle.
                    # Handbrake too while still moving backwards so a slope
                    # cannot roll the car away.
                    thr, brk = 0.0, max(brk, float(rev_brk))
                    steer = 0.0
                    if signed < -0.1:
                        pb = 1.0
                # In strict mode, hold the handbrake before a stopped car
                # rolls through zero.  The final clean run had no reverse
                # maneuver (rman.enabled=False), but braking a 0.33 m/s
                # stop on the grade let signed speed cross to -0.38 for
                # three telemetry frames.  This is not a route recovery;
                # it is a passive anti-roll hold and keeps the strict
                # contract "never reverse" true.
                if (bool(getattr(args, "strict", False))
                        and signed < REVERSE_CLEAR_MPS
                        and brk >= 0.8
                        and v < 0.6):
                    thr = 0.0
                    brk = 1.0
                    pb = 1.0
                # Off-road recovery: the hard DecalRoad edges are the ground
                # truth for "on the road".  Once the car has LEFT the road
                # (grass/verge on the right, oncoming side on the left) it
                # must not keep driving - creeping on the verge understeered
                # 2 m -> 10 m further away at the town corner (opt24).  Hard
                # stop + hold like the end zone; the driver / next teleport
                # repositions.  Reverse escape is suppressed while off-road
                # (has_forward_path above) so it never backs further off.
                if off_recover:
                    thr = 0.0
                    brk = max(brk, END_BRAKE)
                    steer = 0.0
                    if v < 0.4:
                        pb = 1.0
                # End-of-route hard stop + hold: target=0 alone only asks the
                # speed controller for a gentle ramp (brk ~0.16 at 1.3 m/s),
                # so the car rolled through the whole stop zone, the lane
                # reference collapsed onto the centre line and it parked ON
                # the line (opt18: ll -1.00 -> 0.00 at rem 4->0, final parked
                # over the line after the reverse escape).  Inside the stop
                # zone brake hard so the car stops BEFORE the degenerate road
                # end, and hold with the handbrake once stopped.
                if rem_end is not None and rem_end < END_STOP_M:
                    thr = 0.0
                    brk = max(brk, END_BRAKE)
                    # Final ALIGNMENT before the hold: brake to a crawl, then
                    # creep straight until the body yaw is within
                    # ALIGN_YAW_DEG of the PERCEIVED lane direction - a
                    # mid-turn full-hold parks the car diagonal across both
                    # lanes (town 2026-09-06, user screenshot).  The
                    # reference is perception only: the nav-route bearing
                    # used to drive this creep, which is a map-derived
                    # steering reference (banned in the FSD entry) and
                    # folded onto the centreline exactly at road ends.
                    # Without a perceived lane direction the car holds the
                    # brake instead of steering on map.  Bounded by
                    # rem_end > 2 m so the creep never pushes past the road
                    # end.
                    _yaw_dev = None
                    try:
                        _yaw_dev = _endzone_align_yaw_dev(
                            heading, _end_dir3, _end_dir_src)
                    except Exception:
                        _yaw_dev = None
                    if v < 0.5:
                        if (_yaw_dev is not None
                                and abs(_yaw_dev) > math.radians(ALIGN_YAW_DEG)
                                and rem_end > 2.0):
                            # creep forward while straightening toward the
                            # route direction (positive steer = right =
                            # heading decreases)
                            thr = ALIGN_CREEP_THR
                            brk = 0.0
                            pb = 0.0
                            # T04: the end-zone alignment writes the wheel
                            # AFTER the shaper, so it must answer to the same
                            # authority as every other command in the tick
                            # (plan §2.3: it used to be a separate ±0.4).
                            _align_cap = min(0.4, float(_authority_cap))
                            steer = float(np.clip(_yaw_dev * 1.2,
                                                  -_align_cap, _align_cap))
                            if abs(_yaw_dev * 1.2) > _align_cap:
                                _steer_final_clamped = True
                            steer_shaper.force_state(steer)
                        else:
                            steer = 0.0
                            pb = 1.0
                            steer_shaper.force_state(0.0)
                # Pedal rate limit: the branches above (downhill cap, taper,
                # governor, climb/reverse/hard-stop) can step thr/brk by a
                # whole pedal in one tick - a relaunch then reads as a speed
                # kick (opt23: 13 speed jumps >1.5 m/s per tick).  Ramp the
                # FINAL commanded pedals toward the previous tick's at bounded
                # rates; safety branches bypass on purpose (hard stop, climb,
                # reverse escape, end-zone hold).
                _hard_pedal = _needs_hard_pedal(
                    has_path=(chosen.path is not None),
                    force_stop=bool(force_stop),
                    stuck=bool(stuck),
                    climb=bool(climb),
                    reverse_active=bool(rm.active),
                    reversing=bool(reversing),
                    rem_end=rem_end)
                if not _hard_pedal:
                    thr, brk = rate_limit_pedal(
                        thr, brk, prev_thr, prev_brk, dt)
                if mode_policy is not None                         and not mode_policy.allow_throttle:
                    # D5: while stopping / braking for an obstacle the
                    # throttle is forced off so the pedals cannot fight.
                    # It only ever REMOVES throttle - never adds any.
                    thr = 0.0
                final_stop = bool(
                    force_stop or off_recover
                    or (rem_end is not None and rem_end < END_STOP_M
                        and v < .5 and pb == 1. and thr == 0.)
                    or (not args.no_signal and _sig_final == "red")
                    or (not rm.active and (chosen.path is None
                                           or len(chosen.path) < 2)))
                thr, brk, steer, pb = _final_stop_controls(
                    thr, brk, steer, pb, stop=final_stop, speed=v)
                # T04 last check before the wire: whatever branch produced
                # the command (alignment, end-zone hold, recovery), the
                # magnitude in force for this tick still bounds it.  A hard
                # stop commands 0 and is unaffected; anything else that
                # arrives wider than the authority is clipped and recorded
                # as evidence rather than sent.
                if not final_stop and abs(steer) > float(_authority_cap) + 1e-9:
                    steer = float(np.clip(steer, -float(_authority_cap),
                                          float(_authority_cap)))
                    _steer_final_clamped = True
                    steer_shaper.force_state(steer)
                if _wall_hit():
                    _run_record.update(exit_code=4, termination="drive_wall_timeout")
                    break
                _evidence = _CommandEvidence(out, _frame_monotonic_t, _out_mono,
                                             bool(args.strict), v, plan_id=frames)
                _sent = _commands.send(
                    evidence=_evidence, throttle=thr, brake=brk, steering=steer,
                    gear=gear_use, parkingbrake=pb)
                if _commands.guard.get("reason"):
                    out.meta["send_stale_stop_reason"] = _commands.guard["reason"]
                    out.meta["stale_at_send_s"] = _commands.guard["pipeline_age_s"]
                # 完整计时（复核方案阶段一第 3 项）：感知返回→发送完成的后链
                # 时长；tick_wall_ms 的终点在 stack.tick 后，不含这段。
                out.meta["send_chain_ms"] = round(
                    (time.monotonic() - _out_mono) * 1000.0, 1)
                thr, brk, steer, pb, _sent_steer = _sent["throttle"], _sent["brake"], _sent["steering"], _sent["parkingbrake"], float(_sent["steering"])
                final_stop = bool(final_stop or _commands.stopped)
                if final_stop:
                    target_sm = 0.0
                prev_thr, prev_brk = thr, brk
                _cmd_seq, _cmd_t = _commands.seq, _commands.sent_t
                _cmd_monotonic_t = _commands.monotonic_t
                _wd = dict(_commands.verdict)
                # Shadow-frame recording (same ShadowFrame contract as
                # m5_shadow_drive): a drive tick IS one labelled episode
                # sample - executed controls + the perception/planning
                # evidence (BEV, drivable, trajectory, camera + semantic
                # label) that produced them, for image / BEV end-to-end
                # training later.  A bad tick (no plan) is labelled with
                # quality=0 so it can be gated out of the dataset.
                if rec is not None:
                    try:
                        _sem_r = out.head_outputs.get("semantic")
                        _label = _semantic_label_from_outputs(
                            _sem_r, out.frame)
                        _traj = (chosen.path if chosen.path is not None
                                 else out.best_path)
                        _fmap = None
                        _fm = getattr(out, "feature_map", None)
                        if _fm is not None:
                            _fmap = np.stack([
                                np.asarray(_fm.get(c), dtype=np.float32)
                                for c in FMAP_CHANNELS]).astype(np.float32)
                        rec.add(ShadowFrame(
                            x=float(pos[0]), y=float(pos[1]),
                            heading=heading, speed=v,
                            throttle=thr, brake=brk, steer=steer,
                            bev_raster=(np.asarray(out.bev, dtype=np.float32)
                                        if out.bev is not None else None),
                            drivable=(np.asarray(out.drivable, dtype=np.uint8)
                                      if out.drivable is not None else None),
                            fmap=_fmap,
                            trajectory=(np.asarray(_traj, dtype=float)[:, :2]
                                        if _traj is not None
                                        and len(_traj) >= 2 else None),
                            target_speed=float(plan_speed),
                            lane_src=str(out.meta.get("lane_src", "")),
                            cost=float(out.meta.get("planner", {})
                                       .get("cost", -1.0)),
                            kind=str(out.meta.get("planner", {})
                                     .get("kind", "")),
                            rgb=(np.ascontiguousarray(out.frame, dtype=np.uint8)
                                 if out.frame is not None else None),
                            label=_label,
                            quality=1.0 if chosen.path is not None else 0.0))
                    except Exception as _rec_e:
                        print(f"[fsd-drive] shadow frame dropped: {_rec_e}")
                # Lane-position telemetry: signed lateral offset of the ego from
                # each DETECTED lane boundary (left: + = inside oncoming traffic;
                # right: - = off the road edge).  None when the boundary does
                # not extend to the ego or no lane was detected this frame.
                lat_left = lat_right = None
                fwd_lane = np.array([float(np.cos(heading)),
                                     float(np.sin(heading))])
                if out.lane_left is not None:
                    try:
                        _ll, _cl = _boundary_lateral(
                            float(pos[0]), float(pos[1]), out.lane_left, fwd_lane)
                        lat_left = round(float(_ll), 3) if _cl else None
                    except (TypeError, ValueError, IndexError):  # 只吞几何输入坏
                        pass
                if out.lane_right is not None:
                    try:
                        _lr, _cr = _boundary_lateral(
                            float(pos[0]), float(pos[1]), out.lane_right, fwd_lane)
                        _lr = float(_lr)
                        lat_right = round(float(_lr), 3) if _cr else None
                    except (TypeError, ValueError, IndexError):
                        pass
                # A partial view can establish a crossing, never all-clear.
                _coverage = _observed_body_edges(out, pos[:2], float(heading))
                body_cross_l = _coverage["left"]["cross"]
                body_cross_r = _coverage["right"]["cross"]
                body_lat_left = _coverage["left"]["lat"]
                body_lat_right = _coverage["right"]["lat"]
                # Audit only. The measured approach never feeds steering or path acceptance.
                _audit = getattr(self, "_audit_route", None) or (nav_route, road_left, road_right)
                _truth = _map_measurements(*_audit, pos, heading)
                _route_dist = _truth["route_dist"]
                _edge_over = _truth["edge_over"]
                _body_edge_over = _truth["body_edge_over"]
                # snapshot for offline stability evaluation (safe / degraded
                # ratio over a long route); written once at the end.
                _vis_flag = bool(
                    body_cross_l or body_cross_r
                    or (road_off or 0.0) > 1e-9
                    or str(verd.body_cov_status or "") == "off_road")
                _name = vis_should_write(
                    on_flag=_vis_on_flag, every=_vis_every,
                    control_every=_vis_control_every, frame=int(frames),
                    flagged=_vis_flag)
                if _name is not None:
                    try:
                        from beamng_autopilot.vision.live_vis import (
                            render_lane_vis)
                        _vis_img = render_lane_vis(
                            out, pos, heading, line_lat=line_lat,
                            ego_speed_mps=float(v or 0.0),
                            road_surface=str(getattr(
                                verd, "road_surface", "unknown")),
                            edge_over_m=_edge_over)
                        _vis_dir.mkdir(parents=True, exist_ok=True)
                        # The name carries the reason, so a reviewer can
                        # tell a flagged frame from a control without
                        # cross-referencing the telemetry.
                        # The filename carries the LOOP frame counter, which
                        # is not necessarily the telemetry row index (a tick
                        # that skips the append shifts them apart; measured
                        # 2026-09-22: image@2 had line_lat 2.627 while hist
                        # row 2 had 2.052).  The timestamp is the join key -
                        # it is written into both the name and the JSON.
                        _vis_t = round(float(time.time() - t0), 3)
                        cv2.imwrite(
                            str(_vis_dir / f"{_name}_{frames:05d}"
                                           f"_t{_vis_t:.3f}.png"),
                            _vis_img)
                        if _vis_on_flag or _vis_every:
                            _vis_index.append({"file": (
                                f"{_name}_{frames:05d}_t{_vis_t:.3f}.png"),
                                "t": _vis_t, "flag": int(_vis_flag),
                                "line_lat": (None if line_lat is None
                                             else round(float(line_lat), 3))})
                        cv2.imwrite(str(_vis_dir / "last.png"), _vis_img)
                        _vis_written += 1
                    except Exception as _vis_e:
                        if not _vis_warned:
                            _vis_warned = True
                            print(f"[fsd-drive] live-vis render failed: "
                                  f"{_vis_e}", flush=True)
                # Which version of each head this tick acted on.  fsd_stack
                # publishes a result_seq per head; recording it here is what
                # makes "published but not consumed" visible instead of
                # indistinguishable from a fresh result.
                _consumed = consumed_from_head_sched(
                    (out.meta or {}).get("head_sched"), _cmd_t)
                _sub_digest = substep_digest(SUBSTEP_HZ, None, 0)
                # "no drivable path" 一个字符串名三种机制（2026-10-11 停车归因）：
                # 感知车道丢失（strict 拒绝全部候选）、规划器候选全被内部拒绝、
                # 或无候选。reason 字符串本身冻结（论文 fig23 计数依赖它），
                # 这个派生字段只增不改地拆开它；其余 reason 不 annotate。
                _no_path_mech = None
                if (verd.reason or "") == "no drivable path":
                    if out.meta.get("plan_blocked") == "no_perception_lane":
                        _no_path_mech = "perception_lane_missing"
                    elif out.meta.get("plan_rejects"):
                        _no_path_mech = "all_candidates_rejected"
                    else:
                        _no_path_mech = "no_candidates_or_unrecorded"
                hist.append(self._build_telemetry_row(locals()))
                # STEP2 forensics channels (both default off, both
                # read-only).  Placed AFTER the telemetry row is built so
                # they observe exactly what that row observed; neither
                # writes back into ``out`` / ``verd`` / ``st``, so the
                # decision is the same with or without them (prereg F-V).
                self._write_track_trace(out, verd, st, t0)
                self._write_pair_mask(out, st, len(hist), t0)
                if getattr(args, "probe_geometry", False):
                    _geometry_t0 = time.monotonic()
                    try:
                        from beamng_autopilot.geometry_probe import capture_tick
                        hist[-1]["geometry_probe"] = capture_tick(
                            out, pos=pos, heading=heading, selected_path=chosen.path,
                            control_path=steer_path, verdict=verd,
                            command={"cmd_seq": int(_cmd_seq), "cmd_t": _cmd_t,
                                     "cmd_monotonic_t": _cmd_monotonic_t,
                                     "throttle": thr, "brake": brk, "steering": steer,
                                     "parkingbrake": pb, "gear": gear_use,
                                     "consumed": _consumed})
                    except Exception as exc:
                        hist[-1]["geometry_probe"] = {
                            "schema": "control-geometry-v1", "error": str(exc)}
                    hist[-1]["geometry_probe_ms"] = 1000.0 * (time.monotonic() - _geometry_t0)
                _sr_prev = float(steer_shaper.rate)
                # --- control sub-steps (plan phases A2/A4) -------------
                # The perception + planning tick above keeps its natural
                # cadence (~2 Hz); between ticks the sim keeps running, and
                # the car deserves fresher commands than that.  Each
                # sub-step re-reads the state (cheap), re-checks the hard
                # pose gates against the SAME cached scene/plan, and re-runs
                # the pure steering + longitudinal controllers, so a slow
                # perception head delays the next PLAN, never the wheel or
                # the pedals.  The sub-step never plans and never sees new
                # sensor evidence (ControlSubstep owns those rules); it
                # brakes only for a stale plan or a contact-risk stop, and
                # hands a body crossing back to the tick.
                (prev_thr, prev_brk, substeps, prev_steer,
                 _steer_final_clamped, _sub_receipts,
                 _sub_skip, _sent_steer) = self._apply_control_substeps(
                    _authority_cap=_authority_cap, _commands=_commands, _evidence=_evidence,
                    _f0=_f0, _run_record=_run_record, _sig_final=_sig_final, _sent_steer=_sent_steer,
                    _substep=_substep, _wall_hit=_wall_hit, chosen=chosen,
                    climb=climb, conn=conn, final_stop=final_stop,
                    fwd_gear=fwd_gear, gear_use=gear_use,
                    off_recover=off_recover, out=out, pb=pb, pp=pp,
                    rem_end=rem_end, reversing=reversing, rm=rm,
                    route_local=route_local, scene=scene,
                    speed_ctrl=speed_ctrl, steer=steer,
                    steer_path=steer_path, steer_shaper=steer_shaper,
                    stuck=stuck, t_end=t_end, target_sm=target_sm,
                    prev_thr=prev_thr, prev_brk=prev_brk,
                    substeps=substeps, prev_steer=prev_steer,
                    _steer_final_clamped=_steer_final_clamped)
                # Real-time cadence: the sim keeps running; the heavy tick
                # is paced to REALTIME_CTRL_HZ - the sub-steps above already
                # consumed the interval when they ran.
                _elapsed = time.time() - _f0
                _slack = (1.0 / REALTIME_CTRL_HZ) - _elapsed
                if _slack > 0.0:
                    time.sleep(_slack)
                _control_interval = time.monotonic() - _frame_monotonic_t
                _sub_digest = substep_digest(
                    SUBSTEP_HZ, _control_interval,
                    substeps - _substeps_before, _sub_skip)
                hist[-1].update({
                    "substeps": int(substeps),
                    "substeps_executed": _sub_digest["executed"],
                    "substeps_expected": _sub_digest["expected"],
                    "substeps_shortfall": _sub_digest["shortfall"],
                    "substeps_skip_reason": _sub_digest["skip_reason"],
                    "control_interval_s": round(_control_interval, 3),
                    "ctrl_rate_hz": round(float(REALTIME_CTRL_HZ), 3),
                    "substep_commands": _sub_receipts, "speed_cap": [_tgt_who], "yaw_cap": [_yaw_cap, _yaw_steer, _yaw_work],
                })
                frames += 1
                _fdir = getattr(args, "pairing_probe_frames_dir", None)
                if _fdir:
                    _save_probe_frame(
                        out, pos, heading,
                        Path(str(_fdir)) / f"frame_d{frames:05d}.npz",
                        time.time() - t0)
                if frames % 4 == 1:
                    _e2e_s = (f"e2e={e2e_ms:.0f}ms "
                              if e2e_ms is not None else "")
                    print(f"[fsd-drive] t={time.time()-t0:5.1f} v={v:4.1f} "
                          f"level={verd.level} src={chosen.source:4s} "
                          f"reason={verd.reason or '-':22s} "
                          f"steer={steer:+.2f} thr={thr:.2f} "
                          f"plan_v={plan_speed:.1f}/cap={target:.1f}:{_tgt_who} {_e2e_s}"
                          f"rev={int(reversing)} signed={signed:+.2f} "
                          f"lane={out.meta.get('lane_src', '?')}/"
                          f"{'P' if out.meta.get('lane_paired') else '1'} "
                          f"dev={('--' if getattr(verd, 'lane_dev_m', None) is None else format(verd.lane_dev_m, '.2f'))}")
            self._emit_run_summary(
                hist=hist, frames=frames, stopps=stopps, substeps=substeps,
                steer_shaper=steer_shaper, hold_frames=hold_frames,
                hold_offers=hold_offers, rec=rec, t0=t0,
                run_record=_run_record)
        finally:
            try:
                self._finalize_session(
                    conn=conn, stack=locals().get("stack"), hist=hist,
                    _vis_index=_vis_index, args=args, _run_record=_run_record,
                    _pids_before=_pids_before, _launch_t=_launch_t,
                    _drive_monotonic_t=_drive_monotonic_t, _wall_t0=_wall_t0,
                    fwd_gear=locals().get("fwd_gear"),
                    watchdog_lost=locals().get("watchdog_lost", False),
                    exc=sys.exc_info(), source_snapshot=source_snapshot)
            finally:
                lease.close()
        return int(_run_record["exit_code"])
    # ------------------------------------------------------------------
    def _end_zone_steer_path(self, *, rem_end, pos, heading, out,
                             nav_route, nav_route_ref, _plmarks,
                             _strict_lane, steer_path, _end_replaced,
                             _end_dir3, _end_dir_src, end_plc_cache):
        """Rewrite the steering path inside the final stop zone.

        Inside ``END_PULL_START_M`` the raw route tail sits on the road
        centreline (the road ends and its edges swap), so the stop
        reference is a straight ray whose lateral anchor comes from the
        perceived painted line - never from the nav route plus an offset.
        With no visible line the current heading is held.

        Returns the path and the travel-direction record; the incoming
        values pass through unchanged while the zone is off.
        """
        if rem_end is not None and rem_end < END_PULL_START_M:
            _bear = None
            _anchor = np.asarray(pos[:2], dtype=float)
            # Perception-only end-zone lateral reference (FSD
            # realism rule 2026-09-03: lateral placement from a
            # nav route + offset is BANNED - a real self-driving
            # stack puts the car where the SENSORS say its lane
            # is).  When the semantic head sees the painted line,
            # aim the straight stop reference at the perceived
            # own-lane centre (line right side + lane half width,
            # the same perception helper as the start placement),
            # so the final stop converges into the lane instead of
            # riding the route centreline.  If the line is
            # invisible (faded / degenerate road end) the car keeps
            # converging to the LAST perceived own-lane centre for
            # a short window, and only falls back to holding the
            # current heading straight when that expires - still no
            # map lateral pull anywhere in the chain.
            _plc = None
            try:
                _sem = (out.head_outputs.get("semantic")
                        if out is not None
                        and getattr(out, "head_outputs", None)
                        else None)
                if _sem is not None and out.cam is not None:
                    # Own-lane centre = line right side + measured
                    # lane half width.  The half width comes from the
                    # PAIRED sensor lane when it is live (perception),
                    # else the same 1.5 m default as start placement -
                    # never a map-centre offset constant.
                    _lh = 1.5
                    try:
                        if out is not None:
                            _lw = float(getattr(out, "lane_width",
                                                0.0) or 0.0)
                            _sel = str(out.meta.get("lane_src_sel", ""))
                            if _lw >= 2.4 and _sel == "sensor":
                                _lh = float(np.clip(_lw / 2.0,
                                                    1.2, 2.6))
                    except Exception:
                        _lh = 1.5
                    _plc = painted_line_lane_center(
                        _sem, out.cam, pos, float(heading),
                        ground_z=(float(pos[2])
                                  - config.EGO_ORIGIN_GROUND_GAP_M
                                  if len(pos) > 2 else None),
                        lane_half_m=_lh, marks=_plmarks)
            except Exception:
                _plc = None
            # Travel orientation for the stop ray - PERCEPTION FIRST,
            # never a lateral offset.  1) the painted line's own
            # direction (the sensors' answer to "which way is my
            # lane"); 2) the paired sensor lane centreline's local
            # heading; 3) in the legacy non-strict mode only, the
            # nav route tangent as a plain orientation fallback;
            # 4) hold the current heading.  Strict FSD never even
            # reads the route here - the route tail folds onto the
            # centreline at road ends, which is exactly why the nose
            # used to park angled (docs/fsd_realism.md §1/§4).
            _painted_dir = None
            _sensor_dir = None
            if out is not None:
                try:
                    if _sem is not None and out.cam is not None:
                        _pd = painted_line_direction(
                            _sem, out.cam, pos, float(heading),
                            ground_z=(float(pos[2])
                                      - config.EGO_ORIGIN_GROUND_GAP_M
                                      if len(pos) > 2 else None))
                        if _pd is not None:
                            _painted_dir = np.asarray(_pd[:2],
                                                      dtype=float)
                    if _painted_dir is None and\
                            str(out.meta.get("lane_src_sel", ""))\
                            == "sensor":
                        # Sensor lane centreline local heading; sanity-
                        # gate it to the travel direction so a stray
                        # geometry read cannot aim the stop sideways.
                        _dl = polyline_dir_at(out.lane_ref, _anchor)
                        _hf = np.array([math.cos(float(heading)),
                                        math.sin(float(heading))])
                        if _dl is not None and\
                                float(_dl @ _hf) >= 0.5:
                            _sensor_dir = _dl
                except Exception:
                    _painted_dir = None
                    _sensor_dir = None
            _route_tan = None
            if not _strict_lane:
                _nav_ref = nav_route_ref\
                    if nav_route_ref is not None else nav_route
                if _nav_ref is not None and len(_nav_ref) >= 4:
                    _r3 = np.asarray(_nav_ref[:, :2], dtype=float)
                    _d3 = np.linalg.norm(
                        _r3 - _anchor[None, :], axis=1)
                    _i3 = int(np.argmin(_d3))
                    _i3a = max(0, _i3 - 2)
                    _i3b = min(len(_r3) - 1, _i3 + 2)
                    _tv3 = _r3[_i3b] - _r3[_i3a]
                    _L3 = float(np.linalg.norm(_tv3))
                    if _L3 > 1e-9:
                        _route_tan = _tv3 / _L3
            _dir3, _dir_src = _endzone_travel_direction(
                float(heading), painted=_painted_dir,
                sensor=_sensor_dir, route_tangent=_route_tan,
                strict=_strict_lane)
            # Publish the resolved direction (and whether it came
            # from perception) for the alignment creep below.
            _end_dir3 = _dir3
            _end_dir_src = _dir_src
            _ref_xy = None
            if _plc is not None:
                _ref_xy = np.asarray(_plc, dtype=float)[:2]
                end_plc_cache = (_ref_xy, time.time())
                _end_ref = 2
            elif end_plc_cache is not None:
                # Line dropout: reuse the last perceived own-lane
                # centre while it is still fresh AND the car is
                # still near the same lane line (pedal to the
                # cached straight reference, projected ahead of the
                # ego), so the stop keeps converging instead of
                # freezing at the entry offset.
                _cxy, _t_seen = end_plc_cache
                _age = time.time() - float(_t_seen)
                _s_proj = float((_anchor - _cxy) @ _dir3)
                _perp = float((_anchor - _cxy)
                              @ np.array([-_dir3[1], _dir3[0]]))
                if _age <= END_PLC_HOLD_S\
                        and _s_proj >= -1.0\
                        and _s_proj <= END_PLC_MAX_FWD_M\
                        and abs(_perp) <= END_PLC_MAX_LAT_M:
                    _ref_xy = _cxy
                    _end_ref = 1
            if _ref_xy is not None:
                _tgt3 = _ref_xy + _dir3 * 5.0
                _v3 = _tgt3 - _anchor
                if float(np.linalg.norm(_v3)) > 1e-6:
                    _bear = float(math.atan2(_v3[1], _v3[0]))
            if _bear is None:
                # No live line, no fresh last-good anchor: hold the
                # current heading straight instead of following the
                # degenerate tail or any map prior.
                _bear = float(heading)
            _f3 = np.array([math.cos(_bear), math.sin(_bear)])
            steer_path = _anchor + _f3 * np.arange(
                0.0, 8.0, 0.8)[:, None]
            _end_replaced = True
        return steer_path, _end_replaced, _end_dir3, _end_dir_src




    def _build_telemetry_row(self, ns: dict) -> dict:
        """Assemble one telemetry history row.

        Extracted verbatim from ``run``'s inline ``hist.append({...})``
        (2026-11-11 refactor): all 266 keys and every value expression are
        unchanged.  The row forms no decision - it only serialises what the
        tick already computed, so moving it cannot change the actuator
        sequence.

        ``ns`` is the caller's ``locals()``.  The frame names the row reads
        are bound explicitly below so a missing one fails at this boundary
        instead of silently producing a short row.
        """
        _authority_cap = ns["_authority_cap"]
        _authority_src = ns["_authority_src"]
        _budget = ns["_budget"]
        _cls = ns["_cls"]
        _cls_near = ns["_cls_near"]
        _cmd_monotonic_t = ns["_cmd_monotonic_t"]
        _cmd_seq = ns["_cmd_seq"]
        _cmd_t = ns["_cmd_t"]
        _commands = ns["_commands"]
        _consumed = ns["_consumed"]
        _damage_total = ns["_damage_total"]
        _dir_src = ns["_dir_src"]
        _edge_over = ns["_edge_over"]
        _body_edge_over = ns["_body_edge_over"]
        _end_ref = ns["_end_ref"]
        _f0 = ns["_f0"]
        _lat_rl = ns["_lat_rl"]
        _lat_rl_act = ns["_lat_rl_act"]
        _lat_rl_ok = ns["_lat_rl_ok"]
        _no_path_mech = ns["_no_path_mech"]
        _pl_marks = ns["_pl_marks"]
        _pl_mask = ns["_pl_mask"]
        _pl_fail_closed = ns["_pl_fail_closed"]
        _pl_near = ns["_pl_near"]
        _plc_active = ns["_plc_active"]
        _plc_desired = ns["_plc_desired"]
        _plc_shift = ns["_plc_shift"]
        _protective_receipts = ns["_protective_receipts"]
        _route_dist = ns["_route_dist"]
        _sr_prev = ns["_sr_prev"]
        _steer_authority_clamped = ns["_steer_authority_clamped"]
        _steer_away_clamped = ns["_steer_away_clamped"]
        _steer_final_clamped = ns["_steer_final_clamped"]
        _sub_digest = ns["_sub_digest"]
        _ta = ns["_ta"]
        _tb = ns["_tb"]
        _tc = ns["_tc"]
        _wd = ns["_wd"]
        args = ns["args"]
        bc_ms = ns["bc_ms"]
        bc_path = ns["bc_path"]
        bc_reject = ns["bc_reject"]
        bc_safe = ns["bc_safe"]
        bc_steer = ns["bc_steer"]
        bc_val = ns["bc_val"]
        body_cross_l = ns["body_cross_l"]
        body_cross_r = ns["body_cross_r"]
        body_lat_left = ns["body_lat_left"]
        body_lat_right = ns["body_lat_right"]
        brk = ns["brk"]
        chosen = ns["chosen"]
        clear_read = ns["clear_read"]
        clear_src = ns["clear_src"]
        climb = ns["climb"]
        dqn_action = ns["dqn_action"]
        dqn_cap = ns["dqn_cap"]
        dqn_ms = ns["dqn_ms"]
        dqn_rt = ns["dqn_rt"]
        drive_modes = ns["drive_modes"]
        dt = ns["dt"]
        e2e_act = ns["e2e_act"]
        e2e_ext = ns["e2e_ext"]
        e2e_ms = ns["e2e_ms"]
        e2e_path = ns["e2e_path"]
        e2e_reject = ns["e2e_reject"]
        e2e_safe = ns["e2e_safe"]
        e2e_val = ns["e2e_val"]
        end_rejected = ns["end_rejected"]
        ff_steer = ns["ff_steer"]
        final_stop = ns["final_stop"]
        force_stop = ns["force_stop"]
        fwd_clear_guarded = ns["fwd_clear_guarded"]
        heading = ns["heading"]
        lat_left = ns["lat_left"]
        lat_right = ns["lat_right"]
        line_lat = ns["line_lat"]
        long_digest = ns["long_digest"]
        mode_policy = ns["mode_policy"]
        off_recover = ns["off_recover"]
        out = ns["out"]
        painted_body_cross = ns["painted_body_cross"]
        plan_raw_speed = ns["plan_raw_speed"]
        plan_speed = ns["plan_speed"]
        plc_rejected = ns["plc_rejected"]
        pos = ns["pos"]
        pp_alpha = ns["pp_alpha"]
        pp_tgt = ns["pp_tgt"]
        rear_clear_m = ns["rear_clear_m"]
        rem_end = ns["rem_end"]
        reversing = ns["reversing"]
        rm = ns["rm"]
        rman = ns["rman"]
        road_off = ns["road_off"]
        route_local = ns["route_local"]
        signed = ns["signed"]
        steer = ns["steer"]
        steer_blend_digest = ns["steer_blend_digest"]
        steer_shaper = ns["steer_shaper"]
        stuck = ns["stuck"]
        substeps = ns["substeps"]
        t0 = ns["t0"]
        target = ns["target"]
        target_sm = ns["target_sm"]
        thr = ns["thr"]
        v = ns["v"]
        verd = ns["verd"]
        yaw_rate = ns["yaw_rate"]
        session = ns["_run_record"]
        semantic = (getattr(out, "head_outputs", None) or {}).get("semantic")
        semantic_meta = getattr(semantic, "meta", None) or {}
        return {
            "run_id": session["run_id"], "frame_index": ns["frames"],
            "control_owner": session["control_owner"],
            "config_hash": session["config_hash"],
            "frame_started_mono": ns["_frame_monotonic_t"],
            "tick_returned_mono": ns["_out_mono"],
            "command": _commands.receipt(out.meta.get("head_sched"), target_sm),
            "vehicle_heartbeat": self._vehicle_beats[-1],
            "road_mask_valid": semantic_meta.get("road_mask_valid"),
            "reverse_enabled": bool(rman.enabled),
            "t": round(time.time() - t0, 3),
            "pos": [float(p) for p in pos[:3]],
            "heading": round(float(heading), 4),
            "speed": float(v),
            "signed": float(signed),
            "level": str(verd.level),
            "reason": verd.reason or "-",
            "no_path_mechanism": _no_path_mech,
            "path_occ_frac": round(
                float(getattr(verd, "path_occupied_frac", 0.0)), 4),
            "corridor_open": bool(
                getattr(verd, "corridor_open", False)),
            "corridor_state": getattr(verd, "corridor_state", "unknown"),
            "corridor_reason": getattr(verd, "corridor_reason", ""),
            "corridor_evidence": getattr(verd, "corridor_evidence", {}),
            "effective_rule": getattr(verd, "effective_rule", None),
            "rules_evaluated": list(
                getattr(verd, "rules_evaluated", [])),
            "rules_unevaluated": list(
                getattr(verd, "rules_unevaluated", [])),
            "masked_hard_rules": list(
                getattr(verd, "masked_hard_rules", [])),
            # Perceived road SURFACE (2026-09-20): "on_road" /
            # "unknown" / "off_road" from the same 2-12 m drivable
            # band the lateral guard reads, plus how long it has
            # not read ON.  Published even when the fail-closed
            # response is switched off, so a run measures what the
            # gate WOULD have done - the off-road evidence this
            # replaces (``road_off``) read 0.0 m on the frames the
            # car was 6.96 m past the pavement edge.
            #
            # ``road_checked`` says whether the reader ran at all.
            # An early return ("no drivable path", "stale sensor",
            # "perception lane unavailable") publishes the two
            # defaults above, which are byte-identical to a
            # consulted-but-evidence-less read - three gate runs
            # logged four such frames and every one of them was a
            # pre-check return.  Never read ``road_lost_s``
            # without it.
            "road_surface": str(
                getattr(verd, "road_surface", "unknown")),
            "road_lost_s": round(
                float(getattr(verd, "road_lost_s", 0.0)), 3),
            "road_checked": int(
                bool(getattr(verd, "road_checked", False))),
            # Where the CAR BODY is, from the same grid (P1-3):
            # "on_road" / "off_road" / "unknown", the observed
            # fraction of the footprint, and how long OFF has been
            # confirmed.  The road_surface gate above reads a 2-12 m
            # band AHEAD of the car; this one reads the rectangle
            # the car occupies, so the two can disagree (body on
            # pavement while the next band is off it, and vice
            # versa).  ``body_off_pavement`` is the rule that stops
            # the car on this evidence; ``body_cov_checked`` says
            # whether the measurement ran at all.
            "body_cov_status": str(
                getattr(verd, "body_cov_status", "")),
            "body_cov_frac": getattr(verd, "body_cov_frac", None),
            "body_cov_observed": int(
                getattr(verd, "body_cov_observed", 0)),
            "body_cov_footprint": int(
                getattr(verd, "body_cov_footprint", 0)),
            "body_cov_observed_frac": getattr(
                verd, "body_cov_observed_frac", None),
            "body_cov_low_s": round(
                float(getattr(verd, "body_cov_low_s", 0.0)), 3),
            "body_cov_checked": int(
                bool(getattr(verd, "body_cov_checked", False))),
            "closest_obs_m": round(
                float(getattr(verd, "closest_obs_m", 999.0)), 3),
            "planner_kind": str(out.meta.get("planner", {})
                                 .get("kind", "")),
            "source": str(chosen.source),
            "e2e": int(e2e_path is not None and len(e2e_path) >= 2),
            "e2e_safe": int(bool(e2e_safe)),
            "e2e_ms": (round(float(e2e_ms), 1)
                       if e2e_ms is not None else None),
            "e2e_extent": (round(float(e2e_ext), 2)
                           if e2e_ext is not None else None),
            "e2e_reject": e2e_reject or None,
            "e2e_lat": (round(float(e2e_val.lateral_m), 2)
                        if e2e_val is not None else None),
            "e2e_backstep": (round(float(e2e_val.backstep_m), 2)
                             if e2e_val is not None else None),
            "e2e_curv": (round(float(e2e_val.max_curvature), 4)
                         if e2e_val is not None else None),
            "bc": int(bc_path is not None and len(bc_path) >= 2),
            "bc_safe": int(bool(bc_safe)),
            "bc_steer": (round(float(bc_steer), 3)
                         if bc_steer is not None else None),
            "bc_ms": (round(float(bc_ms), 1)
                      if bc_ms is not None else None),
            "bc_reject": bc_reject or None,
            "bc_lat": (round(float(bc_val.lateral_m), 2)
                       if bc_val is not None else None),
            "bc_backstep": (round(float(bc_val.backstep_m), 2)
                            if bc_val is not None else None),
            "bc_curv": (round(float(bc_val.max_curvature), 4)
                        if bc_val is not None else None),
            "dqn_act": dqn_action,
            "dqn_contract_ok": (
                int(bool(dqn_rt.contract.ok))
                if dqn_rt is not None
                and dqn_rt.contract is not None else None),
            "dqn_contract_reason": (
                dqn_rt.contract.reason or None
                if dqn_rt is not None
                and dqn_rt.contract is not None else None),
            "dqn_contract_warning": (
                dqn_rt.meta_warning or None
                if dqn_rt is not None else None),
            "dqn_contract_git": (
                dqn_rt.meta.get("git_commit")
                if dqn_rt is not None and dqn_rt.meta else None),
            "cls_tree": int(_cls.get("tree", 0)),
            "cls_guardrail": int(_cls.get("guardrail", 0)),
            "cls_wall": int(_cls.get("wall", 0)),
            "cls_tree_d": _cls_near.get("tree"),
            "body_lat_left": body_lat_left,
            "body_lat_right": body_lat_right,
            "body_cross_l": body_cross_l,
            "body_cross_r": body_cross_r,
            "boundary_coverage": ns["_coverage"],
            "map_corner_count": ns["_truth"]["corners"],
            "map_known_over_m": ns["_truth"]["known_over_m"],
            "painted_body_cross": int(painted_body_cross),
            "plc_rejected": int(plc_rejected),
            "end_rejected": int(end_rejected),
            "pl_mask": int(_pl_mask),
            "pl_fail_closed": int(_pl_fail_closed),
            "pl_marks": int(_pl_marks),
            "pl_near": int(_pl_near),
            "cls_guardrail_d": _cls_near.get("guardrail"),
            "cls_wall_d": _cls_near.get("wall"),
            "dqn_ms": (round(float(dqn_ms), 1)
                       if dqn_ms is not None else None),
            "e2e_act": ([round(float(a), 3) for a in e2e_act]
                        if e2e_act is not None else None),
            "plan_speed": round(float(plan_speed), 2),
            "plan_raw": round(float(plan_raw_speed), 2),
            "target_sm": round(float(target_sm), 2),
            "hard_cap": round(float(target), 3),
            "final_target_speed": round(float(target_sm), 3),
            "final_stop": bool(final_stop),
            "dqn_cap": (round(float(dqn_cap), 3)
                        if math.isfinite(dqn_cap) else None),
            "plan_src": str(out.meta.get("plan_src", "?")),
            # Why the planner did (or did not) publish a path.  The
            # 2026-09-11 town run had 34 frames with a PAIRED
            # perception lane and no path at all, and the record
            # could not say whether the constraint layer declined
            # every candidate, the strict gate fired, or the fan was
            # empty - `n_eval = 0` in the planner meta is just its
            # default when no plan exists.  Publish the decision.
            "plan_blocked": str(out.meta.get("plan_blocked", "")),
            # Which constraint gate killed the candidates (P1-3):
            # reason -> count, {} when nothing was rejected.
            "plan_rejects": out.meta.get("plan_rejects"),
            "n_candidates": int(out.meta.get("total_candidates",
                                             out.n_candidates) or 0),
            "tick_ms": out.meta.get("tick_ms"),
            "perception_ms": out.meta.get("perception_ms"),
            "semantic_ms": out.meta.get("semantic_ms"),
            "segmentation_ms": out.meta.get("segmentation_ms"),
            "head_trace_clock": out.meta.get("head_trace_clock"),
            "head_source_clock_basis": out.meta.get(
                "head_source_clock_basis"),
            "tick_wall_ms": round((_tb - _f0) * 1000.0, 1),
            # cumulative control sub-commands (plan A2/A4); the
            # per-run control rate is reported in the summary
            "substeps": int(substeps),
            # Nominal 15 Hz is a request; this is what ran.
            "substeps_expected": _sub_digest["expected"],
            "substeps_shortfall": _sub_digest["shortfall"],
            "cmd_gap_s": _commands.gap_s,
            "cmd_send_ms": _commands.send_ms,
            "watchdog_gap_s": _wd["gap_s"],
            "watchdog": _wd["action"],
            "watchdog_braked": bool(_commands.braked),
            "send_guard": _commands.guard,
            "budget_s": round(float(_budget), 3),
            "budget_skips": list(
                out.meta.get("tick_budget_skips") or []),
            'frame_ms': {
                'local': round((_ta - _f0) * 1000.0, 1),
                'tick': round((_tb - _ta) * 1000.0, 1),
                'grid_mon': round((_tc - _tb) * 1000.0, 1),
                'rest': round((time.time() - _tc) * 1000.0, 1),
            },
            "throttle": round(float(thr), 4),
            "brake": round(float(brk), 4),
            "steer": round(float(steer), 4),
            # D3 shaping evidence: the applied steering rate, its
            # rate of change (jerk) and the reversal guard counters
            "steer_rate": round(float(steer_shaper.rate), 4),
            "steer_jerk": round(float(
                (steer_shaper.rate - _sr_prev)
                / max(1e-3, float(dt))), 3),
            "steer_rev": int(steer_shaper.reversals),
            "steer_supp": int(steer_shaper.suppressed),
            # D2 evidence: the blend's terms and scheduled weights
            # (None while the blend is off, i.e. Pure Pursuit only)
            "steer_blend": steer_blend_digest,
            # D4 evidence: the composed longitudinal terms and the
            # shaped reference (None while the planner is off)
            "long_plan": long_digest,
            # D5 evidence: which situation the car believed it was in
            "drive_mode": (mode_policy.mode
                           if mode_policy is not None
                           else None),
            "mode_why": (mode_policy.reason
                         if mode_policy is not None
                         else None),
            "mode_switches": int(drive_modes.switches),
            "reversing": int(bool(reversing)),
            "rev_state": str(rman.state),
            "rev_active": int(bool(rm.active)),
            "rear_clear": (round(float(rear_clear_m), 2)
                           if rear_clear_m is not None else None),
            "fwd_clear": float(out.forward_clearance)
                if np.isfinite(out.forward_clearance) else None,
            # The value the safety layer actually acted on, plus
            # the guard's own record of what it did to get there.
            # ``fwd_clear`` above is the RAW heading-corridor
            # reading, which is not what brakes the car when a
            # planned path exists - without these two columns a
            # collision cannot be attributed to either source, and
            # a held/jumped reading is invisible (town run
            # 2026-09-20: raw read 1.20 m at 3.54 m/s with
            # ``emergency=0``, and the log could not say which
            # source the emergency layer had believed).
            "fwd_clear_guarded": (
                None if not np.isfinite(fwd_clear_guarded)
                else round(float(fwd_clear_guarded), 3)),
            "clear_src": str(clear_src),
            "clear_origin": ("front_bumper" if clear_src in ("path_grid", "raw_bumper")
                             else "ego_centre"),
            "execution_surface": out.meta.get("execution_surface"),
            "clear_guard": clear_read.digest(),
            "emergency": int(bool(force_stop)),
            # collision evidence: None means the Damage
            # sensor was not attached this run
            "damage_total": (float(_damage_total)
                             if _damage_total is not None
                             else None),
            "stuck": int(bool(stuck)),
            "lane_src": str(out.meta.get("lane_src", "?")),
            "lane_mode": str(args.lane_mode),
            "lane_reject": str(out.meta.get("lane_reject_reason", "")),
            "lane_sel": str(out.meta.get("lane_src_sel", "")),
            "lane_paired": int(out.meta.get("lane_paired", 0)),
            "lane_pair_debug": out.meta.get("lane_pair_debug"),
            "lane_fusion_debug": out.meta.get("lane_fusion_debug"),
            # Why the lane gate refused a sensor lane, with the
            # measured offset that caused it: without the number a
            # refusal cannot be told apart from a pairing error.
            "lane_side_off_m": out.meta.get("lane_side_off_m"),
            "lane_side_limit_m": out.meta.get("lane_side_limit_m"),
            "pair_width_m": out.meta.get("pair_width_m"),
            "pair_span_m": out.meta.get("pair_span_m"),
            "pair_conf": out.meta.get("pair_conf"),
            # Stage 33: the lateral-error speed cap actually applied this
            # tick (None = unmeasured / inside the deadband), so "why did the
            # car slow before the bend" is answerable from the log.
            "lat_err_cap": out.meta.get("lat_err_cap"),
            "pair_paired": out.meta.get("pair_paired"),
            "pair_sources": out.meta.get("pair_sources"),
            "lane_marks_n": out.meta.get("lane_marks_n"),
            "lane_from": out.meta.get("lane_from"),
            "lane_drivable": out.meta.get("lane_drivable"),
            # Learned lateral residual participation (M5-L): which
            # action the policy chose, and whether the monitor
            # accepted the shift it proposed.
            "lat_rl_act": _lat_rl_act,
            "lat_rl_ok": int(bool(_lat_rl_ok)),
            "lat_rl_offset": (round(float(_lat_rl.applied), 3)
                              if _lat_rl is not None else None),
            "steer_away_clamped": int(bool(_steer_away_clamped)),
            # Cross-tick reference stability (P1-2): which authority
            # the accepted reference earned, the side/centre it was
            # judged on, and whether the authority clamp bit.
            # T05 geometry baseline: which ground model and which
            # attitude model produced this tick's numbers.
            "ground_model": out.meta.get("ground_model"),
            "ground_z": out.meta.get("ground_z"),
            "ego_ground_gap_m": out.meta.get("ego_ground_gap_m"),
            "pose_label": out.meta.get("pose_label"),
            "ref_authority": out.meta.get("ref_authority"),
            # T02 provenance: whether the accepted reference rests on
            # a real two-sided measurement OF THIS TICK, and the
            # geometry version the planner/controller consumed.  The
            # ids must match between the two keys on every frame.
            # T06 shadow lateral state posterior (read-only):
            # (e, e_dot, theta, theta_dot) + covariance.  Recorded
            # so it can be compared against the current behaviour;
            # never consumed by control.
            "lane_shadow": out.meta.get("lane_shadow"),
            # T09 bounded risk output (read-only): signed gaps,
            # first crossing, stopping margin, evidence freshness.
            "lateral_risk": out.meta.get("lateral_risk"),
            "hold_audit": out.meta.get("hold_audit"),
            "lane_ref_two_sided": out.meta.get("lane_ref_two_sided"),
            "lane_ref_fresh_obs": out.meta.get("lane_ref_fresh_obs"),
            "lane_ref_inferred": out.meta.get("lane_ref_inferred"),
            "lane_ref_geom_id": out.meta.get("lane_ref_geom_id"),
            "scene_ref_geom_id": out.meta.get("scene_ref_geom_id"),
            "scene_ref_geom_mismatch": out.meta.get(
                "scene_ref_geom_mismatch"),
            "ref_stability_reason": out.meta.get("ref_stability_reason"),
            "ref_side": out.meta.get("ref_side"),
            "ref_lat_m": out.meta.get("ref_lat_m"),
            "ref_stable_ticks": out.meta.get("ref_stable_ticks"),
            "ref_side_flips": out.meta.get("ref_side_flips"),
            "ref_flip": out.meta.get("ref_flip"),
            "steer_authority_clamped": int(
                bool(_steer_authority_clamped)),
            "steer_pre_authority": out.meta.get("steer_pre_authority"),
            # T04 terminal contract: the magnitude bound in force for
            # this tick's commands, what set it, and how many steps
            # the shaper had to clip to obey it.  A reviewer checks
            # these against the sent command instead of trusting the
            # pre-shaper clamp.
            "steer_authority_cap": round(float(_authority_cap), 3),
            "steer_authority_src": _authority_src,
            "steer_final_clamped": int(bool(_steer_final_clamped)),
            "steer_shaper": steer_shaper.digest(),
            # Near-field drivable evidence (P1-1): which input mode
            # ran, what it cost, and the 0-4 m coverage the planner
            # actually saw (None = nothing observed = UNKNOWN).
            "nearfield_mode": out.meta.get("nearfield_mode", "off"),
            "nearfield_ms": out.meta.get("nearfield_ms"),
            "nearfield_road_px": out.meta.get("nearfield_road_px"),
            "nearfield_skipped": out.meta.get("nearfield_skipped"),
            "nearfield_error": out.meta.get("nearfield_error"),
            "nearfield_injected_band_m": out.meta.get(
                "nearfield_injected_band_m"),
            "nearfield_cov": out.meta.get("nearfield_cov"),
            # Freshness ages.  The safety monitor's "stale sensor"
            # verdict is `max(all head ages, range, bev, lane) >
            # STALE_SNAPSHOT_S`, and without these in the log a
            # stale run cannot be attributed at all: on 2026-09-11
            # 33% of town frames went stale (0% on 2026-09-07) and
            # the telemetry gave no way to see WHICH modality aged.
            "freshness": (out.meta.get("snapshot") or {}).get(
                "freshness"),
            "head_age_s": (out.meta.get("snapshot") or {}).get(
                "head_age_s"),
            # WHICH modality threw this tick.  The ages above say a
            # modality went stale; without the error strings the log
            # cannot say WHY (2026-09-20 town: range_age p50 62 s and
            # the YOLO head age climbing to 113 s, with `out.errors`
            # never published).  ``head_errors`` carries the last
            # exception per head (async AND sync paths), and the two
            # worker digests separate a CRASHED job (errors > 0) from
            # a WEDGED one (busy=1, in_flight_s growing, submitted
            # stuck) - different causes, different fixes, and the age
            # alone cannot tell them apart.
            "errors": (dict((out.meta.get("snapshot") or {})
                            .get("errors") or {}) or None),
            "head_errors": out.meta.get("head_errors"),
            "head_worker": out.meta.get("head_worker"),
            "range_worker": out.meta.get("range_worker"),
            # Scheduler record: WHY each head did or did not run
            # this tick - cadence, budget deferral, keep-alive
            # forced refresh, async in flight / failed - with the
            # compute time it actually spent.  The ages say a
            # modality went stale and the errors say it did not
            # throw; this is the third answer, and the one that
            # separates "not scheduled" from "worker never
            # finished" from "finished but not published".
            "head_sched": out.meta.get("head_sched"),
            "range_sched": out.meta.get("range_sched"),
            "range_timing": out.meta.get("range_timing"),
            "range_rejected": out.meta.get("range_rejected"),
            "range_quality": out.meta.get("range_quality"),
            "range_fault": out.meta.get("range_fault"),
            "range_seq": out.meta.get("range_seq"),
            "range_source_mono": out.meta.get("range_source_mono"),
            "tick_started_mono": out.meta.get("tick_started_mono"),
            "acquire_returned_mono": out.meta.get("acquire_returned_mono"),
            "range_age_basis": out.meta.get("range_age_basis"),
            # Line-evidence provenance (plan phase E3): the fused
            # line mask keeps historical support, and these say
            # how much of it is fresh observation vs. held
            # history, how long ago the line was last seen, and
            # whether continuous loss has expired it.
            "line_conf_current": out.meta.get("line_conf_current"),
            "line_conf_history": out.meta.get("line_conf_history"),
            # T03 provenance: added pixels split by origin, the
            # source-event counters (refresh request vs. real new
            # source evidence), the accepted reference's own
            # current-vs-history support, and the per-band ages.
            "line_added_current_px": out.meta.get(
                "line_added_current_px"),
            "line_added_history_px": out.meta.get(
                "line_added_history_px"),
            "line_added_yellow_px": out.meta.get(
                "line_added_yellow_px"),
            "line_evidence_events": out.meta.get(
                "line_evidence_events"),
            # Mask->marking extractor losses, split by image half AND by
            # source (white / yellow).  The pairer's own rejects are
            # recorded separately, so together these say WHICH stage lost a
            # real edge: extraction or pairing (s39 r1: 38 collect-drops vs
            # 11 pair-rejects; s40 r1: every field None because
            # ``detect_lines`` never passed its debug dict through).
            "line_cand_white_drops": out.meta.get("line_cand_white_drops"),
            "line_cand_white_components": out.meta.get(
                "line_cand_white_components"),
            "line_cand_white_kept": out.meta.get("line_cand_white_kept"),
            "line_cand_yellow_drops": out.meta.get(
                "line_cand_yellow_drops"),
            "line_cand_yellow_components": out.meta.get(
                "line_cand_yellow_components"),
            "line_cand_yellow_kept": out.meta.get(
                "line_cand_yellow_kept"),
            # What the extractor threw away, bucketed by height, with the
            # count of pixels that sat on annotated paint.  Answers "are
            # the small_h / small_area gates dropping real lines".
            "line_cand_white_drop_h_hist": out.meta.get(
                "line_cand_white_drop_h_hist"),
            "line_cand_yellow_drop_h_hist": out.meta.get(
                "line_cand_yellow_drop_h_hist"),
            "line_cand_gate": out.meta.get("line_cand_gate"),
            "lane_ref_support": out.meta.get("lane_ref_support"),
            "lane_left_support": out.meta.get("lane_left_support"),
            "lane_right_support": out.meta.get("lane_right_support"),
            "line_evidence_bands": out.meta.get(
                "line_evidence_bands"),
            "line_ev_age_s": out.meta.get("line_evidence_age_s"),
            "line_ev_expired": out.meta.get("line_evidence_expired"),
            "n_object_obstacles": int(
                out.meta.get("n_object_obstacles", 0)),
            "object_head": int(out.meta.get("object_head", 0)),
            "signal_state": str(out.meta.get("signal_state", "")),
            "signal_conf": (round(float(out.meta["signal_conf"]), 3)
                            if out.meta.get("signal_conf") else None),
            "intent": str(out.meta.get("intent", "")),
            "intent_turn_deg": out.meta.get("intent_turn_deg"),
            "change_left": int(out.meta.get("change_left", 0)),
            "change_right": int(out.meta.get("change_right", 0)),
            "n_tracks": int(out.meta.get("n_tracks", 0)),
            "fmap": int(out.feature_map is not None),
            # None = unmeasurable (no reference / no path), which is
            # NOT the same as 0.0 = aligned.
            "lane_dev_m": (None if getattr(verd, "lane_dev_m", None) is None
                           else round(float(verd.lane_dev_m), 3)),
            # F-C 步骤 0 诊断（只读）：规划器路径 vs 规划器参考，
            # 以及规划器参考 vs 监控器参考（0.77 m 偏差归因用）。
            "plan_dev_m": out.meta.get("plan_dev_m"),
            "ref_gap_m": out.meta.get("ref_gap_m"),
            "lat_left": lat_left,
            "lat_right": lat_right,
            "kind": str(out.meta.get("planner", {}).get("kind", "?")),
            "cost": round(float(out.meta.get("planner", {}).get("cost", 0.0)), 3),
            "n_eval": int(out.meta.get("planner", {}).get("n_eval", 0)),
            # Candidate hysteresis (plan phase D1): whether this
            # tick switched trajectory, why, and how long the
            # current candidate has been held - the evidence the
            # plan asks for (candidate_switch_count / reason /
            # current_candidate_age).
            "cand_switch": int(
                (out.meta.get("hysteresis") or {}).get("switch", 0)),
            "cand_reason": str(
                (out.meta.get("hysteresis") or {}).get("reason", "")),
            "cand_age_s": (out.meta.get("hysteresis") or {}).get(
                "age_s"),
            "cand_n_switch": int(
                (out.meta.get("hysteresis") or {}).get("n_switch", 0)),
            "pp_alpha": pp_alpha,
            "yaw_rate": round(float(yaw_rate), 3),
            "ff_steer": round(float(ff_steer), 3),
            "climb": int(bool(climb)),
            "road_off": round(float(road_off), 3),
            # Honest off-road metric: distance from the nav-route
            # (road centreline) polyline.  The perception-based
            # road_off is blind in strict mode (no boundaries ->
            # 0.0 even off the pavement); the route is the map's
            # road geometry used as a METRIC only, never as a
            # lateral reference.
            "route_dist": _route_dist,
            "edge_over": _edge_over,
            "body_edge_over": _body_edge_over,
            "off_recover": int(off_recover),
            "rem_end": (float(rem_end)
                        if rem_end is not None else None),
            "mon_target": round(float(verd.target_speed), 2),
            # --- consumption side of the traceability contract
            # (plan P1) ---
            # cmd_seq / cmd_t say WHICH command left and WHEN.  This
            # is a receipt for the SEND only: the game may not have
            # applied it by the next tick, and "sent" must never be
            # read as "executed".
            "cmd_seq": int(_cmd_seq),
            "cmd_t": _cmd_t,
            "cmd_clock": "wall_time",
            "cmd_monotonic_t": _cmd_monotonic_t,
            "protective_commands": _protective_receipts,
            # consumed: per head, which result_seq this tick acted
            # on, from which source frame, and how old it was at
            # command time.  A published result that never appears
            # here was published but not consumed.
            "consumed": _consumed,
            # Bounded PATH_HOLD + boundary-cross diagnostics (plan
            # phases B/C1): WHERE a hold served a verified path
            # instead of a single-frame stop, and whether a
            # boundary violation was the CURRENT body or a PLANNED
            # sweep pose (with its distance/segment/side).
            "path_hold_active": int(bool(
                getattr(verd, "path_hold_active", False))),
            "path_hold_phase": str(
                getattr(verd, "path_hold_phase", "") or ""),
            "path_hold_age_s": (
                round(float(verd.path_hold_age_s), 2)
                if getattr(verd, "path_hold_age_s", None) is not None
                else None),
            # 无路径 tick 上"为什么没复用有界 hold"（诊断）：
            # 2026-10-06 验收轮 24 次 offer 只复用 2 次，遥测里
            # 没有任何字段能说明其余被哪一条有界复检挡住。
            "hold_refuse_reason": str(
                getattr(verd, "hold_refuse_reason", "") or ""),
            "body_cross_current": int(bool(
                getattr(verd, "body_cross_current", False))),
            "body_cross_planned": int(bool(
                getattr(verd, "body_cross_planned", False))),
            "first_cross_m": (
                round(float(verd.first_crossing_distance_m), 2)
                if getattr(verd, "first_crossing_distance_m", None)
                else None),
            "cross_idx": (
                int(verd.crossing_path_index)
                if getattr(verd, "crossing_path_index", None)
                is not None else None),
            "cross_side": (str(verd.crossing_boundary_side)
                           if getattr(verd, "crossing_boundary_side",
                                      "") else None),
            # Obstacle risk grading (plan phase C3): the worst
            # class among the tracked obstacles, the closest
            # time-to-collision and the nearest graded distance.
            "risk_kind": str(getattr(verd, "risk_kind", "") or ""),
            "risk_stop": int(bool(getattr(verd, "risk_stop", False))),
            "risk_n_braking": int(getattr(verd, "risk_n_braking", 0)),
            "risk_n_roadside": int(getattr(verd, "risk_n_roadside", 0)),
            "risk_n_unknown": int(getattr(verd, "risk_n_unknown", 0)),
            "min_ttc": (round(float(verd.min_ttc_s), 2)
                        if getattr(verd, "min_ttc_s", None)
                        is not None else None),
            "risk_closest_m": (
                round(float(verd.risk_closest_m), 2)
                if getattr(verd, "risk_closest_m", None) is not None
                else None),
            # Stage 23B forensics (prereg §2.5).  ``risk_closest_m`` above
            # minimises over EVERY class, so on the 2026-11-28 xy6 run it
            # read 0.02 m on 22 frames while the class that actually capped
            # the speed was RISK_BRAKING mid-lane: the 0.02 m was a roadside
            # tree grazing the door.  ``threat_closest_m`` counts only
            # RISK_BRAKING/RISK_HARD_COLLISION, and ``risk_debug`` carries
            # one row per braking obstacle with the branch it took.  Both
            # are None unless something graded RISK_BRAKING - they explain a
            # ghost brake, they do not exist without one.
            "threat_closest_m": (
                round(float(verd.threat_closest_m), 2)
                if getattr(verd, "threat_closest_m", None) is not None
                else None),
            "risk_debug": getattr(verd, "risk_debug", None),
            "closest_obs": (round(float(verd.closest_obs_m), 2)
                            if verd.closest_obs_m < 900.0 else None),
            "pp_tgt": ([round(float(v), 2) for v in pp_tgt[:2]]
                       if pp_tgt is not None else None),
            "line_lat": line_lat,
            "plc_active": int(_plc_active),
            "plc_shift": round(float(_plc_shift), 3),
            "plc_pre_shift_m": out.meta.get("plc_pre_shift_m"),
            "plc_pre_error": out.meta.get("plc_pre_error"),
            # 最终发送时效门：发送边界的必需模态年龄下界（发布年龄 +
            # 感知返回后的单调时长），以及过期时按既有硬停收尾的原因。
            "stale_at_send_s": out.meta.get("stale_at_send_s"),
            "send_stale_stop_reason": out.meta.get("send_stale_stop_reason"),
            # 感知返回→发送完成的后链时长（tick_wall_ms 不覆盖的一段）
            "send_chain_ms": out.meta.get("send_chain_ms"),
            "plc_desired": (round(float(_plc_desired), 3)
                            if _plc_desired is not None else None),
            "end_ref": _end_ref,
            "end_dir_src": _dir_src,
            "lane_bear": _ref_bearing(out.lane_ref, pos),
            "route_bear": _ref_bearing(route_local, pos),
            "best_bear": _ref_bearing(out.best_path, pos),
        }



    def _apply_control_substeps(self, *, _authority_cap, _commands, _evidence, _f0,
                             _run_record, _sig_final, _substep,
                             _wall_hit, chosen, climb, conn, final_stop, fwd_gear, _sent_steer,
                             gear_use, off_recover, out, pb, pp, rem_end,
                             reversing, rm, route_local, scene, speed_ctrl,
                             steer, steer_path, steer_shaper, stuck, t_end,
                             target_sm, prev_thr, prev_brk, substeps,
                             prev_steer, _steer_final_clamped):
        """Send the between-tick control sub-steps for this tick.

        Extracted verbatim from ``run``'s drive loop (2026-11-11 refactor).
        The sub-step re-reads the pose, re-checks the hard gates against the
        SAME cached scene/plan and re-runs the pure steering + longitudinal
        controllers; it never plans and never sees new sensor evidence.

        Returns ``(prev_thr, prev_brk, substeps, prev_steer,
        _steer_final_clamped, _sub_receipts, _sub_skip, _sent_steer)`` - the mutable
        control state the next tick (and the telemetry row) consumes.
        """
        _sub_driving = (
            chosen.path is not None and len(chosen.path) >= 2
            and not final_stop and not stuck and not climb
            and not rm.active and not reversing and not off_recover
            and not (rem_end is not None and rem_end < END_STOP_M)
            and _sig_final != "red")
        # Reuse the original plan receipt and source clocks. Starting a
        # substep is never a new observation.
        _sub_tracks = list(getattr(out, "tracks", None) or [])
        _sub_receipts = []
        _sub_skip = ("disabled" if SUBSTEP_HZ <= 0.0
                     else "control_not_eligible" if not _sub_driving
                     else "no_control_slack")
        if _sub_driving and SUBSTEP_HZ > 0.0:
            _sub_until = min(_f0 + 1.0 / REALTIME_CTRL_HZ, t_end)
            _sub_last = time.time()
            while time.time() < _sub_until:
                _sub_t0 = time.time()
                _sdt = min(0.5, max(0.02, _sub_t0 - _sub_last))
                _sub_last = _sub_t0
                _stop_reason = None
                _fault = None
                if _wall_hit():
                    _run_record.update(exit_code=4, termination="drive_wall_timeout")
                    _stop_reason = "drive_wall_timeout"
                else:
                    try:
                        _stage = "state_unavailable"
                        _ss = conn.get_state()
                        _sp = np.asarray(_ss.pos, dtype=float)
                        _sh, _sv = float(_ss.heading), float(_ss.speed)
                        if (_sp.size < 2 or not np.isfinite(_sp).all()
                                or not math.isfinite(_sh) or not math.isfinite(_sv)):
                            raise ValueError("invalid vehicle pose")
                        _stage = "boundary_error"
                        _cross_now = scene is not None and body_pose_crosses_lane(
                            scene, _sp, _sh, half_len=HALF_LENGTH_M + 0.25,
                            half_width=HALF_WIDTH_M + 0.25)
                        _stage = "risk_error"
                        _risk = assess_obstacles(
                            _sub_tracks, _sp, _sh, _sv,
                            path=np.asarray(steer_path, dtype=float)
                            if steer_path is not None and len(steer_path) >= 2 else None)
                        _cap = float(_risk.target_speed_cap)
                        if math.isnan(_cap) or _cap < 0:
                            raise ValueError("invalid obstacle cap")
                        _stage = "sweep_error"
                        _blocked = (_evidence.strict and scene is not None and (
                            near_path_obstructed(scene.grid, steer_path, _sp, _sh)
                            or math.isfinite(_bumper_clearance(out, _sp, _sh))))
                        _dec = _substep.decide(
                            plan_age_s=_elapsed(time.monotonic(), _evidence.received),
                            target_speed=target_sm, pose_crosses=bool(_cross_now),
                            risk_stop=bool(_risk.stop or _blocked), risk_cap=_cap)
                        if not _dec.ok:
                            _sub_skip = _dec.reason
                            break
                        if _dec.stop or _dec.target_speed <= 0:
                            _stop_reason = "swept_obstacle" if _blocked else _dec.reason or "zero_target"
                    except Exception as exc:
                        _stop_reason = _stage
                        _fault = f"{type(exc).__name__}: {exc}"
                if _stop_reason:
                    _commands.send(evidence=_evidence, stop_reason=_stop_reason,
                                   throttle=0.0, brake=1.0, steering=0.0,
                                   gear=gear_use, parkingbrake=pb)
                    prev_thr, prev_brk = 0.0, 1.0
                    prev_steer = _sent_steer = 0.0
                    steer_shaper.force_state(0.0)
                    substeps += 1
                    _sub_receipts.append(_commands.receipt(out.meta.get("head_sched"), 0.0))
                    if _fault:
                        _sub_receipts[-1]["error"] = _fault
                    _sub_skip = _stop_reason
                    break
                _s_steer = steer
                if steer_path is not None and len(steer_path) >= 2:
                    pp.lookahead = float(np.clip(
                        5.0 + 0.55 * max(0.0, _sv), 4.0, 16.0))
                    _sr, _stgt, _ = pp.steering(
                        _sp, _sh, np.asarray(steer_path))
                    _ff = _path_curvature_ff(steer_path, _sp, _sh)
                    _new = float(np.clip(-float(_sr) / 0.6 + _ff,
                                         -1.0, 1.0))
                    _vsq = max(_sv * _sv, 2.0)
                    _cap = min(0.55, max(0.10, min(
                        1.0, 5.0 * 2.9 / _vsq / 0.6)))
                    # T04: the sub-step is a command send like any
                    # other, so the tick's authority applies to it
                    # as well.  Before this, a limiter that had
                    # withdrawn authority in the main loop was
                    # simply absent from the sub-steps (plan §2.3).
                    _cap = min(_cap, float(_authority_cap))
                    _new = float(np.clip(_new, -_cap, _cap))
                    steer_shaper.value = float(prev_steer)
                    _s_steer = steer_shaper.update(_new, _sdt,
                                                   cap=_cap)
                    _s_post_away = clamp_steer_away_from_road(
                        _s_steer, _sh, _ref_bearing(route_local, _sp))
                    if abs(_s_post_away - _s_steer) > 1e-9:
                        _s_steer = _s_post_away
                        steer_shaper.force_state(_s_steer)
                        _steer_final_clamped = True
                    if abs(steer_shaper.value) > _cap + 1e-9:
                        # backstop: never let a sub-step command
                        # leave the authority
                        _s_steer = float(np.clip(steer_shaper.value,
                                                 -_cap, _cap))
                        steer_shaper.force_state(_s_steer)
                        _steer_final_clamped = True
                    prev_steer = _s_steer
                _sthr, _sbrk = speed_ctrl.update(
                    _dec.target_speed, _sv,
                    dt=min(0.25, max(0.01, _sdt)))
                _sthr, _sbrk = rate_limit_pedal(
                    _sthr, _sbrk, prev_thr, prev_brk, _sdt)
                _sub_sent = _commands.send(
                    evidence=_evidence, max_plan_age_s=_substep.stale_plan_s,
                    throttle=_sthr, brake=_sbrk,
                    steering=_s_steer, gear=gear_use, parkingbrake=pb)
                _sent_steer = float(_sub_sent["steering"])
                prev_thr, prev_brk = (_sub_sent["throttle"],
                                     _sub_sent["brake"])
                substeps += 1
                _sub_receipts.append(_commands.receipt(
                    out.meta.get("head_sched"), _dec.target_speed))
                _sub_skip = ""
                if _commands.stopped:
                    _sub_skip = _commands.guard.get("reason") or "command_deadline"
                    prev_steer = _sent_steer
                    steer_shaper.force_state(prev_steer)
                    break
                _sl = (1.0 / SUBSTEP_HZ) - (time.time() - _sub_t0)
                if _sl > 0.0:
                    time.sleep(_sl)
        return (prev_thr, prev_brk, substeps, prev_steer,
                _steer_final_clamped, _sub_receipts, _sub_skip, _sent_steer)

    def _emit_run_summary(self, *, hist, frames: int, stopps: int,
                           substeps: int, steer_shaper, hold_frames: int,
                           hold_offers: int, rec, t0: float,
                           run_record: dict | None = None) -> None:
        """Print the end-of-run counters.

        Extracted verbatim from ``run``'s post-loop block (2026-11-11
        refactor).  Read-only: every statement only prints what ``hist``
        already recorded, so ordering against the drive loop is the only
        thing that can change.
        """
        _ll = [f["line_lat"] for f in hist if f.get("line_lat") is not None]
        if _ll:
            _arr = np.asarray(_ll, dtype=float)
            print(f"[fsd-drive] painted line lateral (left=+): "
                  f"mean={_arr.mean():+.2f}m p50="
                  f"{np.percentile(_arr, 50):+.2f}m "
                  f"min={_arr.min():+.2f} max={_arr.max():+.2f} "
                  f"({int((_arr < -0.5).sum())} frames car left of line)")
        _ps = [float(f.get("plc_shift", 0.0)) for f in hist]
        _nplc = sum(1 for f in hist
                    if abs(f.get("plc_shift", 0.0)) > PLC_MIN_ENGAGE_M)
        if _nplc:
            print(f"[fsd-drive] painted-line steady corrector: "
                  f"active {_nplc}/{len(hist)} frames, "
                  f"mean|shift|={np.mean(np.abs(_ps)):.2f}m")
        _er = [(f.get("end_ref", 0), f.get("rem_end")) for f in hist
               if f.get("rem_end") is not None
               and f["rem_end"] < END_PULL_START_M]
        if _er:
            _n_live = sum(1 for _r, _ in _er if _r == 2)
            _n_hold = sum(1 for _r, _ in _er if _r == 1)
            _n_flat = sum(1 for _r, _ in _er if _r == 0)
            print(f"[fsd-drive] end-zone ref: live-perception={_n_live} "
                  f"last-good-hold={_n_hold} straight-hold={_n_flat}")
        _term = (run_record or {}).get("termination")
        print(f"[fsd-drive] done: {frames} frames, {stopps} stops"
              + (f" ({_term})" if _term else ""))
        if SUBSTEP_HZ > 0.0 and substeps:
            _run_s = max(1e-3, time.time() - t0)
            print(f"[fsd-drive] control decoupling: {substeps} sub-steps "
                  f"between {frames} ticks -> "
                  f"{(frames + substeps) / _run_s:.1f} control "
                  f"commands/s (target {SUBSTEP_HZ:.0f} Hz)")
        if hist:
            _n_cand_sw = sum(1 for f in hist if f.get("cand_switch"))
            _n_cand_hold = sum(1 for f in hist
                               if f.get("cand_reason") in ("min_dwell",
                                                           "cost_margin"))
            if _n_cand_sw or _n_cand_hold:
                print(f"[fsd-drive] candidate hysteresis: "
                      f"{_n_cand_sw} switch frames, "
                      f"{_n_cand_hold} held frames "
                      f"(total switches {hist[-1].get('cand_n_switch')})")
        if steer_shaper.suppressed:
            print(f"[fsd-drive] steering shaper: "
                  f"{steer_shaper.suppressed} trim-wiggle reversals "
                  f"suppressed (rate limit {FSD_STEER_RATE_PER_S}/s)")
        if hold_frames or hold_offers:
            # safe_stop_count and path_hold_count stay SEPARATE (plan
            # phase B acceptance): a held tick is a degraded reuse of
            # a verified path, not a stop.
            print(f"[fsd-drive] path hold: {hold_frames}/{frames} "
                  f"frames reused a bounded verified path "
                  f"({hold_offers} verified offers) vs {stopps} "
                  f"safe-stop frames")
        _n_skip_fr = sum(1 for f in hist if f.get("budget_skips"))
        if _n_skip_fr:
            _n_skip_hd = sum(len(f.get("budget_skips") or [])
                             for f in hist)
            _max_budget = max(float(f.get("budget_s") or 0.0)
                              for f in hist)
            print(f"[fsd-drive] tick budget: {_n_skip_fr} frames "
                  f"deferred {_n_skip_hd} heavy head(s) "
                  f"(budget capped at {_max_budget:.2f}s)")
        # Which scheduler policy this run actually used.  An A/B arm
        # is only auditable if the log says which side of the switch
        # it was on: the per-frame range_sched state shows it too, but
        # only once the floor actually fires.
        _ka = (f"ON (range {RANGE_KEEPALIVE_S:.1f}s, "
               f"object {OBJECT_KEEPALIVE_S:.1f}s)"
               if SCHED_KEEPALIVE_ENABLED
               else "OFF (BEAMNG_SCHED_KEEPALIVE=1 enables it)")
        print(f"[fsd-drive] scheduler keep-alive: {_ka}")
        if rec is not None:
            try:
                _rec_out = rec.save()
                if _rec_out:
                    print(f"[fsd-drive] shadow episode saved -> {_rec_out}")
                else:
                    print("[fsd-drive] nothing recorded")
            except Exception as _rec_e:
                print(f"[fsd-drive] shadow episode save failed: {_rec_e}")


    def _finalize_session(self, *, conn, stack, hist, _vis_index, args,
                          _run_record, _pids_before, _launch_t,
                          _drive_monotonic_t, _wall_t0, fwd_gear,
                          watchdog_lost: bool, exc,
                          source_snapshot) -> None:
        """Always-run teardown: watchdog, car stop, sensors, game, files.

        Extracted verbatim from ``run``'s ``finally`` block (2026-11-11
        refactor).  The in-flight exception arrives as ``exc`` (a
        ``sys.exc_info()`` snapshot taken at the call site) because
        ``sys.exc_info()`` inside this method would describe the method's
        own frame rather than the drive loop's.

        Every teardown step keeps its own try/except: one failing step
        must never strand the game process or skip the audit write.
        """
        if exc[0] is not None:
            _run_record.update(exit_code=2, termination="exception",
                               error=str(exc[1]))
        elif watchdog_lost:
            _run_record.update(exit_code=2, termination="watchdog_lost")
        _run_record["watchdog_lost"] = bool(watchdog_lost)
        if _drive_monotonic_t is not None:
            _run_record["drive_elapsed_s"] = max(
                0.0, time.monotonic() - _drive_monotonic_t)
        _run_record["wall_elapsed_s"] = max(0.0, time.monotonic() - _wall_t0)
        _run_record["telemetry_frames"] = len(hist)
        # The two forensic channels return silently on every skip.  Record
        # their totals so an empty output directory is explainable from the
        # audit file alone (STEP2 left two empty mask dirs with no way to
        # tell "no frame matched" from "channel never ran").
        _chan = self._report_channel_stats()
        if _chan:
            _run_record["forensic_channels"] = _chan
        # A refused preflight never acquired control of the vehicle.
        if "control_owner" in _run_record:
            _park_after_drive(conn, fwd_gear, _run_record)
        # Remove the Tech camera/LiDAR sensors so a next attach process
        # does not pile up sensors in the running game (leftover sensors
        # made later camera polls fail intermittently).
        try:
            stack.close()
        except Exception:
            pass
        _close_rec: dict = {"closed": None}
        try:
            _close_rec = conn.close() or {"closed": None}
        except Exception as _close_e:
            _run_record["connection_close_error"] = str(_close_e)
        _run_record["connector_close"] = _close_rec
        # 关掉本次自己起的游戏。`connector.close()` 现在会因为持有 beamngpy 自己
        # 的 Popen 句柄而真正 quit+kill；这里再核对一遍差集，是为了**报告真相**：
        # `close_started_game` 对未证明归属的 pid 一律不动手（方案 G06），所以它
        # 的 `closed=False` 过去只说明「没杀」，并不说明「还在跑」。2026-12-01
        # 实测三次实车每次残留 9 个 PID，根因是 connector 只断连接。
        if _pids_before is not None and _launch_t is not None:
            try:
                from beamng_autopilot.experiments.collection import (
                    close_started_game,
                )
                _gc = close_started_game(_pids_before,
                                         launched_after=_launch_t,
                                         verify_timeout_s=10.0)
                _run_record["cleanup"] = _gc
                print(f"[fsd-drive] 收尾关游戏：connector_closed="
                      f"{_close_rec.get('closed')} leftover={_gc.get('still_running')} "
                      f"killed={_gc.get('killed')} "
                      f"{_gc.get('reason') or _gc.get('note') or ''}",
                      flush=True)
            except Exception as _gc_e:
                _run_record["cleanup"] = {"closed": False, "reason": str(_gc_e)}
                print(f"[fsd-drive] 收尾关游戏失败（不吞）：{_gc_e}",
                      flush=True)
        if (_vis_index or []) and args.out:
            try:
                Path(str(args.out) + ".vis_index.json").write_text(
                    json.dumps(_vis_index, ensure_ascii=False, indent=1),
                    encoding="utf-8")
                print(f"[fsd-drive] vis index -> {args.out}.vis_index.json "
                      f"({len(_vis_index)} frames)", flush=True)
            except Exception as _ve:
                print(f"[fsd-drive] vis index write failed: {_ve}")
        if hist and args.out:
            try:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                raw = json.dumps(hist, ensure_ascii=False)
                # Preserve missing values as null, never zero. In particular
                # infinite sensor ages must not produce non-standard JSON.
                if "Infinity" in raw or "NaN" in raw:
                    raw = json.dumps(json.loads(raw, parse_constant=lambda _: None),
                                     ensure_ascii=False, allow_nan=False)
                data = raw.encode("utf-8")
                Path(args.out).write_bytes(data)
                _run_record["telemetry_sha256"] = hashlib.sha256(data).hexdigest()
                print(f"[fsd-drive] telemetry -> {args.out} ({len(hist)} frames)")
            except Exception as _e:
                _run_record["telemetry_error"] = str(_e)
                if _run_record["exit_code"] == 0:
                    _run_record.update(exit_code=2, termination="telemetry_write_failed")
                print(f"[fsd-drive] telemetry write failed: {_e}")
        if args.out:
            try:
                _run_record["source_after"] = source_snapshot(config.PROJECT_ROOT)
                _run_record["source_unchanged"] = (
                    _run_record["source_before"]["complete"]
                    and _run_record["source_after"]["complete"]
                    and _run_record["source_before"]["sha256"]
                    == _run_record["source_after"]["sha256"])
                _audit_path = Path(str(args.out) + ".session.json")
                if "control_owner" not in _run_record and _audit_path.exists():
                    # A refused contender must not overwrite another run's sidecar.
                    _audit_path = Path(str(args.out) + "." + _run_record["run_id"]
                                       + ".refused.session.json")
                _audit_path.parent.mkdir(parents=True, exist_ok=True)
                _audit_tmp = _audit_path.with_suffix("." + _run_record["run_id"] + ".tmp")
                _audit_tmp.write_text(json.dumps(
                    _run_record, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(_audit_tmp, _audit_path)
            except Exception as _audit_e:
                if _run_record["exit_code"] == 0:
                    _run_record.update(exit_code=2, termination="audit_write_failed")
                print(f"[fsd-drive] session audit write failed: {_audit_e}",
                      flush=True)

def run(args) -> int:
    """Compatibility wrapper used by the thin script and benchmark."""
    return FSDriveSession(args).run()
