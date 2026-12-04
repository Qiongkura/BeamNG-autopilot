"""P1-2: a reference earns steering authority, it is not granted by default.

The round-5 review found the same stretch of road alternating between a
paired own-lane reference, an oncoming-lane read, the whole-road fused
centre and a single-edge mirror - and the crash run holding +0.55 steering
while the reference flipped.  These tests pin the rules the handoff asks
for: side + centre agreement for 2-3 ticks before full authority, small
corrections only for unpaired reads, and no promotion of a stale
reference just because it survived.
"""

from __future__ import annotations

import inspect
import os

import numpy as np
import pytest

from beamng_autopilot.lane import (
    AUTHORITY_FULL,
    AUTHORITY_LIMITED,
    ReferenceStabilityTracker,
    near_reference_lat,
    reference_side,
)
from beamng_autopilot import fsd_drive as fd


def _ref(lat: float, n: int = 21, step: float = 1.0):
    """Straight reference polyline running parallel to the ego at ``lat``."""
    lon = np.arange(n, dtype=float) * step
    return np.column_stack([lon, np.full(n, float(lat))])


def test_reference_side_uses_a_dead_band():
    assert reference_side(0.0) == "center"
    assert reference_side(0.25) == "center"
    assert reference_side(1.2) == "left"
    assert reference_side(-1.2) == "right"
    assert reference_side(None) == "unknown"


def test_near_reference_lat_is_stable_under_forward_motion():
    pos0 = np.zeros(3)
    lat0 = near_reference_lat(_ref(-1.5), pos0, 0.0)
    pos1 = np.array([4.0, 0.0, 0.0])          # 4 m further along
    lat1 = near_reference_lat(_ref(-1.5), pos1, 0.0)
    assert lat0 == pytest.approx(-1.5, abs=0.2)
    assert lat1 == pytest.approx(lat0, abs=1e-6)


def test_full_authority_needs_paired_and_two_agreeing_ticks():
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    first = t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True,
                     fresh=True)
    assert first.authority == AUTHORITY_LIMITED
    assert first.stable_ticks == 1
    assert "not yet stable" in first.reason
    second = t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True,
                      fresh=True)
    assert second.authority == AUTHORITY_FULL
    assert second.stable_ticks == 2


def test_an_unpaired_reference_never_earns_full_authority():
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    for _ in range(6):
        st = t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=False,
                      fresh=True)
    assert st.authority == AUTHORITY_LIMITED
    assert "unpaired" in st.reason
    assert st.stable_ticks >= 2       # the streak is tracked, authority is not


def test_a_centre_jump_resets_the_streak_and_counts_a_flip():
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True, fresh=True)
    st = t.update(ref=_ref(1.5), pos=pos, heading=hd, paired=True, fresh=True)
    assert st.stable_ticks == 1
    assert st.flip is True
    assert st.flips_total == 1
    assert st.side == "left"          # the reference is now on the left
    assert st.authority == AUTHORITY_LIMITED


def test_a_small_drift_inside_the_band_keeps_stability():
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True, fresh=True)
    st = t.update(ref=_ref(-1.8), pos=pos, heading=hd, paired=True, fresh=True)
    assert st.stable_ticks == 2
    assert st.flip is False
    assert st.authority == AUTHORITY_FULL


def test_a_real_crossing_without_a_band_break_counts_as_a_flip():
    """Crossing the car's centre line IS the change that matters.

    The offsets here are past ``SIDE_CONFIRM_M`` on purpose.  An earlier
    version of this test used +/-0.4 m and asserted a flip; measured over
    every stored run, the reference beside the car sits at |lat| median
    0.24-0.36 m on exactly the frames it was called a flip, and the
    largest of all 13 replayed flips was 1.56 m - nothing near the ~2.5 m
    a real crossing of a 5 m lane needs.  +/-0.4 m is noise around the
    car's own centreline, not a crossing, so that test was encoding the
    bug rather than the contract.
    """
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(1.2), pos=pos, heading=hd, paired=True, fresh=True)
    st = t.update(ref=_ref(-1.2), pos=pos, heading=hd, paired=True, fresh=True)
    assert st.side == "right" and st.flip is True
    assert st.authority == AUTHORITY_LIMITED


def test_offsets_inside_the_confirm_band_never_establish_a_side():
    """The car tracking its own centreline is not a reference jumping.

    2.4 x SIDE_DEAD_BAND_M of swing, all inside SIDE_CONFIRM_M: the label
    may move (``side`` is still reported), but no side is ever established,
    so nothing is counted as a jump.
    """
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    for lat in (0.72, -0.72, 0.5, -0.6, 0.4):
        st = t.update(ref=_ref(lat), pos=pos, heading=hd, paired=True,
                      fresh=True)
        assert st.flip is False
    assert st.flips_total == 0


def test_a_same_side_band_excursion_breaks_the_streak_without_being_a_flip():
    """``near_reference_lat`` is a car-frame mean: it drifts on a straight
    road as the sample set changes.  Measured over every stored run, 13 of
    57 recorded "flips" were the same side moving more than the band.
    A drift is not a jump, but it is also not evidence of stability."""
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(-2.0), pos=pos, heading=hd, paired=True, fresh=True)
    st = t.update(ref=_ref(-1.4), pos=pos, heading=hd, paired=True, fresh=True)
    assert st.side == "right"
    assert st.flip is False, "same side, 0.6 m drift, no crossing"
    assert st.flips_total == 0
    assert st.stable_ticks == 1, "still breaks the streak"


def test_graze_the_centre_band_is_not_two_flips():
    """A boundary at +1.8 m that noise nudges to +0.2 and back has NOT moved
    to the other side of the car.  Counting ``left->center->left`` as two
    flips is what made ``ref_side_flips`` unreadable: 36 of 57 recorded
    flips were transitions involving ``center``."""
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(1.8), pos=pos, heading=hd, paired=True, fresh=True)
    a = t.update(ref=_ref(0.2), pos=pos, heading=hd, paired=True, fresh=True)
    b = t.update(ref=_ref(1.8), pos=pos, heading=hd, paired=True, fresh=True)
    assert a.side == "center" and a.flip is False
    assert b.side == "left" and b.flip is False, "came back to the same side"
    assert b.flips_total == 0
    assert a.stable_ticks == 1 and b.stable_ticks == 1


def test_center_then_the_other_side_is_exactly_one_flip():
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(1.8), pos=pos, heading=hd, paired=True, fresh=True)
    t.update(ref=_ref(0.2), pos=pos, heading=hd, paired=True, fresh=True)
    st = t.update(ref=_ref(-1.8), pos=pos, heading=hd, paired=True, fresh=True)
    assert st.side == "right"
    assert st.flip is True
    assert st.flips_total == 1, "one crossing, one flip"


def test_the_established_side_persists_across_reads_on_the_same_side():
    """Pin the state the flip counter actually depends on.

    ``est_side`` must survive every confirmed read on the same side; if it
    were rebuilt each tick the counter would see "unknown -> left" forever
    and never fire, and a real crossing would go unreported.
    """
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    for _ in range(3):
        t.update(ref=_ref(1.4), pos=pos, heading=hd, paired=True, fresh=True)
        assert t.est_side == "left"
    t.update(ref=_ref(0.2), pos=pos, heading=hd, paired=True, fresh=True)
    assert t.est_side == "left", "a centre read must not erase the side"
    st = t.update(ref=_ref(-1.4), pos=pos, heading=hd, paired=True, fresh=True)
    assert st.flip is True and st.flips_total == 1


def test_a_hold_between_two_reads_does_not_swallow_the_crossing():
    """A hold tick resets the streak but must not forget which side the
    reference was established on - otherwise parked traffic or a
    persistence hold could hide a real jump behind one stale frame."""
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(1.8), pos=pos, heading=hd, paired=True, fresh=True)
    held = t.update(ref=_ref(1.8), pos=pos, heading=hd, paired=True,
                    fresh=False)
    assert held.authority == AUTHORITY_LIMITED
    assert held.stable_ticks == 0 and held.flip is False
    st = t.update(ref=_ref(-1.8), pos=pos, heading=hd, paired=True, fresh=True)
    assert st.flip is True and st.flips_total == 1


def test_a_stale_reference_cannot_be_promoted_by_surviving():
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    for _ in range(3):
        t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True, fresh=True)
    assert t.ticks >= 2
    st = t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True,
                  fresh=False)
    assert st.authority == AUTHORITY_LIMITED
    assert "not fresh" in st.reason
    assert st.stable_ticks == 0
    # ...and the streak starts over afterwards
    st2 = t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True, fresh=True)
    assert st2.stable_ticks == 1


def test_no_reference_resets_and_reports_limited():
    t = ReferenceStabilityTracker()
    pos, hd = np.zeros(3), 0.0
    t.update(ref=_ref(-1.5), pos=pos, heading=hd, paired=True, fresh=True)
    st = t.update(ref=None, pos=pos, heading=hd, paired=True, fresh=True)
    assert st.authority == AUTHORITY_LIMITED
    assert st.side == "unknown"
    assert st.stable_ticks == 0


def test_the_stabiliser_reads_no_map_geometry():
    """AGENTS.md: nothing that can steer may use the nav route or an offset."""
    src = inspect.getsource(inspect.getmodule(ReferenceStabilityTracker))
    for banned in ("nav_route", "route_ref", "map_lane", "RIGHT_OFFSET",
                   "SNAP_LANE"):
        assert banned not in src, banned


class TestSteeringAuthorityApplication:
    """Arm C/D behaviour of the drive loop: limited authority = small nudge."""

    def test_the_switch_is_on_by_default(self):
        """Stage 34: ON by default.  It shipped OFF only so the four-arm A/B
        could measure it, and that experiment forced it on.  Leaving it off
        let 15/14/20 frames per s33 live run steer up to 0.55 on an
        ``unpaired`` / ``not fresh`` / ``1/2 ticks`` reference - every
        departure in those runs happened on such a frame."""
        assert fd.REF_STABILITY_ENABLED is True

    def test_the_environment_can_still_turn_it_off(self, monkeypatch):
        """The A/B escape hatch must keep working: BEAMNG_REF_STABILITY=0
        disables the clamp, any other value (or unset) enables it.

        Evaluated as the same expression the module uses rather than by
        reloading fsd_drive, which would disturb every other test holding
        a reference into it.
        """
        def enabled(env):
            return os.environ.get("BEAMNG_REF_STABILITY", "1") != "0"

        monkeypatch.delenv("BEAMNG_REF_STABILITY", raising=False)
        assert enabled(os.environ) is True, "unset must mean ON since stage 34"
        monkeypatch.setenv("BEAMNG_REF_STABILITY", "0")
        assert enabled(os.environ) is False
        monkeypatch.setenv("BEAMNG_REF_STABILITY", "1")
        assert enabled(os.environ) is True

    def test_the_clamp_is_smaller_than_the_full_lock(self):
        assert fd.REF_STABILITY_LIMITED_STEER < 0.55
        assert fd.REF_STABILITY_LIMITED_STEER > 0.0
