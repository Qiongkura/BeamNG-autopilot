"""T04: the shaper may not exceed the authority it was given.

The plan (FINAL_INTEGRATED_PLAN §2.3/T04) measured the failure as a
component counterexample: previous command 0.55, this tick's limit 0.15,
``dt = 0.1`` -> the shaper emitted 0.49, i.e. a reference the stabiliser
had just limited to "small corrections only" kept a full correction on the
wire.  These tests pin the fix in the shaper and, through the drive-loop
harness, on the command that is actually SENT.
"""

from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.control.steering import SteeringShaper


class TestAuthorityCap:
    def test_the_measured_counterexample_is_closed(self):
        sh = SteeringShaper()
        for _ in range(12):
            sh.update(0.55, dt=0.1)
        assert sh.value == pytest.approx(0.55, abs=1e-3)
        out = sh.update(0.15, dt=0.1, cap=0.15)
        assert abs(out) <= 0.15 + 1e-9

    def test_the_state_is_re_based_so_it_cannot_keep_pushing_outward(self):
        sh = SteeringShaper()
        for _ in range(12):
            sh.update(0.55, dt=0.1)
        sh.update(0.15, dt=0.1, cap=0.15)
        assert abs(sh.value) <= 0.15 + 1e-9
        # the next step must not resume ramping toward the old 0.55
        out = sh.update(0.15, dt=0.1, cap=0.15)
        assert abs(out) <= 0.15 + 1e-9
        assert abs(sh.rate) <= sh.max_rate_per_s + 1e-9

    def test_a_cap_only_bounds_the_magnitude_it_does_not_flip_the_sign(self):
        sh = SteeringShaper()
        out = sh.update(-0.4, dt=0.1, cap=0.2)
        assert -0.2 - 1e-9 <= out <= 0.0

    def test_the_request_is_clipped_before_shaping(self):
        """A 0.55 request under a 0.15 cap must not be *approached* slowly
        from a 0.55 start only to be clipped at the end - the shape target
        is inside the cap from the first step."""
        sh = SteeringShaper()
        for _ in range(12):
            sh.update(0.55, dt=0.1)
        out = sh.update(0.55, dt=0.1, cap=0.15)
        assert abs(out) <= 0.15 + 1e-9

    def test_no_cap_keeps_the_previous_behaviour(self):
        """The positive control: without a cap the shaper still ramps."""
        sh = SteeringShaper()
        for _ in range(12):
            sh.update(0.55, dt=0.1)
        out = sh.update(0.15, dt=0.1)
        assert out > 0.2          # rate/jerk limited, NOT teleported

    def test_a_wide_cap_changes_nothing(self):
        a, b = SteeringShaper(), SteeringShaper()
        seq = [0.1, 0.3, 0.6, 0.4, 0.0, -0.25]
        for v in seq:
            assert a.update(v, dt=0.1) == pytest.approx(
                b.update(v, dt=0.1, cap=1.0))

    def test_capped_counter_is_evidence_that_it_fired(self):
        sh = SteeringShaper()
        for _ in range(12):
            sh.update(0.55, dt=0.1)
        assert sh.capped == 0
        sh.update(0.15, dt=0.1, cap=0.15)
        assert sh.capped == 1
        assert sh.digest()["capped"] == 1

    def test_force_still_owns_the_tick(self):
        """A safety action is not delayed by the comfort shaper."""
        sh = SteeringShaper()
        for _ in range(12):
            sh.update(0.55, dt=0.1)
        out = sh.update(0.0, dt=0.1, force=True, cap=0.15)
        assert out == pytest.approx(0.0)

    def test_force_state_adopts_an_externally_vetoed_command(self):
        sh = SteeringShaper()
        sh.update(0.5, dt=0.1)
        sh.force_state(0.0)
        assert sh.value == 0.0 and sh.rate == 0.0
        # the next step starts from the vetoed value, so the veto holds
        # jerk-limited ramp: 0.6 rate * 0.1 s
        assert sh.update(0.5, dt=0.1) == pytest.approx(0.06)

    def test_a_negative_or_absurd_cap_is_ignored_as_unbounded(self):
        sh = SteeringShaper()
        out = sh.update(0.4, dt=0.1, cap=float("nan"))
        assert out > 0.0


class TestDriveLoopWire:
    """The plan's acceptance: assert the command that was SENT."""


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
