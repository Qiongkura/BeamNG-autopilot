"""Stage 28 D8: wiring the horizon cap into the target composition.

docs/T16_STAGE28_PREREG_20261130.md, V-28-2.

``horizon_speed_cap`` (tests/test_horizon_speed_cap.py) proves the
inverse is exact.  This file proves the DRIVE LOOP uses it as specified:
a pure shrink of ``target`` that abstains rather than inventing a
restriction, on the exact polyline the hold audit measured.

The distinction matters because the cap is derived from an audit that
covers ``best`` or ``held_path`` - never a rule/E2E path arbitration may
hand back.  Applying it to a path the audit did not measure would cap a
completely different trajectory, which is why the provenance check is
tested here as hard as the arithmetic.
"""

from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.fsd_drive import (
    _horizon_cap, _horizon_target, _path_too_short_to_stop)
from beamng_autopilot.obstacle_risk import RISK_BRAKE_DECEL_MPS2
from beamng_autopilot.planning.hold_audit import audit_hold


def _straight(length_m: float, n: int = 12):
    return np.stack([np.linspace(0.0, float(length_m), n),
                     np.zeros(n)], axis=1)


def _audit(path, *, speed=3.0, sigma_lat=0.1, sigma_theta=0.02):
    return audit_hold(
        path=path, pos=(0.0, 0.0, 0.0),
        observation_age_s=0.0, travelled_since_obs_m=0.0,
        sigma_lat_m=sigma_lat, sigma_theta_rad=sigma_theta,
        speed_mps=float(speed), latency_s=0.35,
        a_min_mps2=RISK_BRAKE_DECEL_MPS2)


# --------------------------------------------------------------------
# V-28-2(a): pure shrink
# --------------------------------------------------------------------
def test_short_path_shrinks_the_target() -> None:
    path = _straight(6.9)
    audit = _audit(path)
    meta: dict = {}
    got = _horizon_target(6.7, path, path, audit, meta)
    assert got < 6.7
    assert got == pytest.approx(4.849, abs=1e-3)
    assert meta["horizon_cap"]["remaining_arc_m"] == pytest.approx(6.9)


@pytest.mark.parametrize("target", [0.0, 1.0, 4.223, 4.849, 6.7, 20.0])
def test_shrink_never_exceeds_the_incoming_target(target) -> None:
    """``min`` semantics: the cap may only lower the target."""
    path = _straight(5.0)
    got = _horizon_target(target, path, path, _audit(path), {})
    assert float(got) <= float(target) + 1e-12


def test_long_path_leaves_a_cruise_untouched() -> None:
    """A 30 m path must not slow a 6.7 m/s plan (V-28-2(b) at the wiring)."""
    path = _straight(30.0)
    assert _horizon_target(6.7, path, path, _audit(path), {}) == 6.7


def test_cap_attributes_itself() -> None:
    """``_SpeedCap`` carries the reason, so telemetry can name the cap."""
    path = _straight(6.9)
    got = _horizon_target(6.7, path, path, _audit(path), {})
    assert getattr(got, "who", None) == "horizon"


# --------------------------------------------------------------------
# V-28-2(a): abstention - absent evidence invents nothing
# --------------------------------------------------------------------
def test_unknown_arc_abstains() -> None:
    """``remaining_arc_m is None`` must leave the target byte-identical."""
    path = _straight(6.9)
    audit = _audit(path)
    audit.remaining_arc_m = None
    meta: dict = {}
    assert _horizon_target(6.7, path, path, audit, meta) == 6.7
    assert "horizon_cap" not in meta


def test_missing_audit_abstains() -> None:
    path = _straight(6.9)
    meta: dict = {}
    assert _horizon_target(6.7, path, path, None, meta) == 6.7
    assert _horizon_cap(path, path, None, meta) is None


def test_missing_path_abstains() -> None:
    path = _straight(6.9)
    audit = _audit(path)
    assert _horizon_cap(None, path, audit, {}) is None
    assert _horizon_cap(path, None, audit, {}) is None


# --------------------------------------------------------------------
# Provenance: the audit must describe THIS path (prereg §7 risk 2)
# --------------------------------------------------------------------
def test_mismatched_path_is_not_capped() -> None:
    """A rule/E2E path the audit did not measure must not be capped."""
    audited = _straight(6.9)
    other = _straight(6.9, n=11)          # same length, different polyline
    audit = _audit(audited)
    assert _horizon_cap(other, audited, audit, {}) is None


def test_exact_copy_matches() -> None:
    """An exact float64 copy IS the audited polyline."""
    audited = _straight(6.9)
    cap = _horizon_cap(audited.copy(), audited, _audit(audited), {})
    assert cap is not None
    assert cap == pytest.approx(4.849, abs=1e-3)


def test_provenance_agrees_with_d7_on_a_near_copy() -> None:
    """D8 and D7 must accept/reject the SAME paths, or they enforce two
    different braking models on two different polylines.

    A float32 copy is NOT bit-identical to the float64 original, so
    ``np.array_equal`` is False for both: neither may act on it.
    """
    audited = _straight(6.9)
    near = np.array(audited, dtype=np.float32)
    audit = _audit(audited, speed=5.54)
    assert _path_too_short_to_stop(near, audited, audit) is False
    assert _horizon_cap(near, audited, audit, {}) is None


def test_shape_mismatch_abstains() -> None:
    audited = _straight(6.9, n=12)
    audit = _audit(audited)
    assert _horizon_cap(_straight(6.9, n=7), audited, audit, {}) is None


# --------------------------------------------------------------------
# The measured r3 frames (prereg §3 V-28-2(c))
# --------------------------------------------------------------------
@pytest.mark.parametrize("arc,plan,expect", [
    (6.900, 6.7, 4.849),    # i=25, first frame the cap binds
    (8.296, 6.7, 5.429),    # i=26
    (8.726, 6.7, 5.598),    # i=27, last frame before D7 fires
])
def test_r3_caps_the_plan_three_frames_early(arc, plan, expect) -> None:
    """i=25..27: plan_speed 6.7, cap strictly below it -> early lift-off."""
    path = _straight(arc)
    got = _horizon_target(plan, path, path, _audit(path), {})
    assert got == pytest.approx(expect, abs=1e-3)
    assert got < plan


def test_r3_i28_caps_below_the_actual_speed() -> None:
    """i=28: the cap is 4.223, below the 5.54 m/s the car was doing."""
    path = _straight(5.544)
    got = _horizon_target(7.0, path, path, _audit(path), {})
    assert got == pytest.approx(4.223, abs=1e-3)
    assert got < 5.54


# --------------------------------------------------------------------
# D7 is untouched and still fires on the same frame
# --------------------------------------------------------------------
def test_capping_a_target_does_not_suppress_d7() -> None:
    """D7 reads the ACTUAL speed; a capped target must not release it.

    Prereg V-28-2(d): at i=28 v was 5.54 on a 5.544 m path.  The cap
    lowers the TARGET, but D7 must still refuse that path at that speed.
    """
    path = _straight(5.544)
    audit = _audit(path, speed=5.54)
    assert _path_too_short_to_stop(path, path, audit) is True
    assert _horizon_target(7.0, path, path, audit, {}) < 5.54
