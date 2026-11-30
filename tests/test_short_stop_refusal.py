"""D7: the stopping-space audit must refuse a path the car cannot stop on.

Stage 27 (docs/T16_STAGE27_PREREG_20261130.md).  The r3 2026-11-30 live
run selected a 5.54 m path at 5.54 m/s when it needed 8.59 m to stop,
kept accelerating for three more frames and hit the scenery.  The
measurement already existed in ``hold_audit``; it just had no consumer
for a non-held path.

The single most important property here is NEGATIVE: ``satisfied`` must
NOT be the refusal condition.  It is ``not failed and not unknown``, and
``unknown`` carries the lane-filter sigmas, which are None until the
filter has measured anything.  Gating on it would refuse a 30 m path on
the first frames after start.
"""

from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.fsd_drive import _path_too_short_to_stop
from beamng_autopilot.obstacle_risk import RISK_BRAKE_DECEL_MPS2
from beamng_autopilot.planning.hold_audit import audit_hold


def _straight(length_m: float, n: int = 12):
    return np.stack([np.linspace(0.0, float(length_m), n),
                     np.zeros(n)], axis=1)


def _audit(path, *, speed=5.54, sigma_lat=0.1, sigma_theta=0.02,
           obs_age=0.0, travelled=0.0):
    """Audit anchored so ``remaining_arc_m`` measures the whole path.

    ``a_min_mps2`` is the PRODUCTION constant the drive loop passes
    (``RISK_BRAKE_DECEL_MPS2`` = 2.5).  Using a different value here
    would test a braking distance the car never uses - 6.0 made a 5.544 m
    path look stoppable at 5.54 m/s when the live run needed 8.59 m.
    """
    return audit_hold(
        path=path, pos=(0.0, 0.0, 0.0),
        observation_age_s=obs_age, travelled_since_obs_m=travelled,
        sigma_lat_m=sigma_lat, sigma_theta_rad=sigma_theta,
        speed_mps=float(speed), latency_s=0.35,
        a_min_mps2=RISK_BRAKE_DECEL_MPS2)


# --------------------------------------------------------------------
# V-27-1(b): the r3 frames must be refused
# --------------------------------------------------------------------
@pytest.mark.parametrize("arc_m,speed", [(5.544, 5.54), (4.949, 6.60),
                                         (3.172, 7.51)])
def test_r3_short_paths_are_refused(arc_m, speed) -> None:
    path = _straight(arc_m)
    audit = _audit(path, speed=speed)
    # The audit really does report the stopping-space shortfall.
    assert any(m.startswith("stopping space:") for m in audit.failed)
    assert audit.remaining_arc_m < audit.required_stop_m
    assert _path_too_short_to_stop(path, path, audit) is True


# --------------------------------------------------------------------
# V-27-1(c): r3 i=27 was fine and must still be allowed
# --------------------------------------------------------------------
def test_r3_i27_long_enough_path_is_allowed() -> None:
    path = _straight(8.726)
    audit = _audit(path, speed=4.65)
    assert audit.required_stop_m < audit.remaining_arc_m
    assert not any(m.startswith("stopping space:") for m in audit.failed)
    assert _path_too_short_to_stop(path, path, audit) is False


# --------------------------------------------------------------------
# V-27-1(d1): unmeasured sigma must NOT refuse (the fatal false stop)
# --------------------------------------------------------------------
def test_unmeasured_sigma_does_not_refuse_a_long_path() -> None:
    path = _straight(30.0)
    audit = _audit(path, speed=2.0, sigma_lat=None, sigma_theta=None)
    # This is exactly the trap: the audit is unsatisfied...
    assert audit.satisfied is False
    assert "sigma_lat" in audit.unknown
    # ...but the stopping space is ample, so the path must be allowed.
    assert audit.remaining_arc_m > audit.required_stop_m
    assert _path_too_short_to_stop(path, path, audit) is False


def test_unknown_observation_age_does_not_refuse() -> None:
    path = _straight(30.0)
    audit = _audit(path, speed=2.0, obs_age=None, travelled=None)
    assert audit.satisfied is False
    assert _path_too_short_to_stop(path, path, audit) is False


# --------------------------------------------------------------------
# V-27-1(d2): unknown remaining arc must NOT refuse
# --------------------------------------------------------------------
def test_unknown_remaining_arc_does_not_refuse() -> None:
    # A single point gives remaining_arc_m = None (no arc to measure).
    path = np.array([[0.0, 0.0]])
    audit = _audit(path, speed=5.54)
    assert audit.remaining_arc_m is None
    assert "stopping_space" in audit.unknown
    assert _path_too_short_to_stop(path, path, audit) is False


def test_none_path_does_not_refuse() -> None:
    assert _path_too_short_to_stop(None, _straight(5.0),
                                   _audit(_straight(5.0))) is False


def test_none_audit_does_not_refuse() -> None:
    path = _straight(5.0)
    assert _path_too_short_to_stop(path, path, None) is False


# --------------------------------------------------------------------
# V-27-1(e): the audit must describe the path being refused
# --------------------------------------------------------------------
def test_mismatched_audited_path_is_not_refused() -> None:
    audited = _straight(3.0)
    audit = _audit(audited, speed=7.51)          # short: would refuse
    other = _straight(30.0)                       # what arbitration picked
    assert _path_too_short_to_stop(other, audited, audit) is False


def test_same_length_but_different_points_is_not_refused() -> None:
    audited = _straight(3.0)
    audit = _audit(audited, speed=7.51)
    shifted = audited + np.array([0.0, 0.5])      # same shape, moved
    assert _path_too_short_to_stop(shifted, audited, audit) is False


def test_none_audited_path_is_not_refused() -> None:
    path = _straight(3.0)
    audit = _audit(path, speed=7.51)
    assert _path_too_short_to_stop(path, None, audit) is False


def test_identical_paths_are_refused() -> None:
    path = _straight(3.0)
    audit = _audit(path, speed=7.51)
    assert _path_too_short_to_stop(path.copy(), path, audit) is True


# --------------------------------------------------------------------
# V-27-1(g): the two formulations must agree
# --------------------------------------------------------------------
def test_string_prefix_agrees_with_numeric_comparison() -> None:
    for arc_m in (1.0, 3.0, 5.544, 8.726, 15.0, 30.0):
        for speed in (1.0, 2.0, 4.65, 5.54, 6.60, 7.51):
            path = _straight(arc_m)
            audit = _audit(path, speed=speed)
            by_string = _path_too_short_to_stop(path, path, audit)
            by_number = (
                audit.remaining_arc_m is not None
                and audit.required_stop_m is not None
                and audit.remaining_arc_m + 1e-9 < audit.required_stop_m)
            assert by_string is bool(by_number), (arc_m, speed)


# --------------------------------------------------------------------
# V-27-1(f): a refusal is path-only
# --------------------------------------------------------------------
def test_refusal_returns_only_a_boolean() -> None:
    """The consumer must not invent a replacement trajectory."""
    path = _straight(3.0)
    audit = _audit(path, speed=7.51)
    got = _path_too_short_to_stop(path, path, audit)
    assert got is True          # strict identity: bool, not a path
