"""Regression tests for the lane-fusion anti-flicker hold."""

from __future__ import annotations

import numpy as np
import pytest



def _frame(paired=True, src=("vision",), yoff=0.0):
    from beamng_autopilot.lane.pairing import LaneFrame
    ys = np.full(6, yoff)
    xs = np.linspace(0.0, 30.0, 6)
    center = np.column_stack([xs, 1.75 + ys])
    left = np.column_stack([xs, 3.5 + ys])
    right = np.column_stack([xs, 0.0 + ys])
    return LaneFrame(center=center, left=left if paired else None,
                     right=right, width=3.5, confidence=0.9,
                     span_m=30.0, sources=src, paired=paired)


def _centre_paint_frame():
    from beamng_autopilot.lane.pairing import LaneFrame
    xs = np.linspace(0.0, 24.0, 8)
    left = np.column_stack([xs, np.zeros(8)])
    center = np.column_stack([xs, np.full(8, -1.75)])
    return LaneFrame(center=center, left=left, right=None, width=3.5,
                     confidence=0.7, span_m=24.0, sources=("vision",),
                     paired=True)


def test_fusion_holds_centre_paint_past_default_gap() -> None:
    """Centre-paint paired frames survive >4 miss ticks (US yellow flicker)."""
    from beamng_autopilot.lane.constants import LANE_FUSION_HOLD_NONE_FRAMES
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    state = {}
    paint = _centre_paint_frame()
    out = choose_sensor_lane(paint, None, pos, 0.0, state=state)
    assert out is not None and out.paired
    # 5 misses > default 4 — must still hold centre-paint
    for _ in range(5):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state)
        assert out is not None, "centre-paint hold cleared too early"
    # beyond hold: coast may still return a projected centre briefly
    for _ in range(25):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state)
    assert out is None or int(state.get("coast", 0)) > 0
    for _ in range(20):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state)
    assert out is None


def test_fusion_holds_lane_through_one_frame_glitch() -> None:
    """A one-frame glitch to a different source must NOT adopt instantly
    (the old counter tested the ACTIVE source's tenure, which in steady
    state always exceeded the hold - bug audit 2026-09-06)."""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([5.0, 0.0])
    state = {}
    good = _frame(paired=True, src=("vision", "lidar"))
    # establish the active paired lane
    for _ in range(5):
        out = choose_sensor_lane(good, None, pos, 0.0, state=state)
    assert out.sources == ("vision", "lidar")
    # one-frame glitch to an unpaired fallback: must be held off
    glitch = _frame(paired=False, src=("lidar",), yoff=3.0)
    out = choose_sensor_lane(None, glitch, pos, 0.0, state=state)
    assert out.sources == ("vision", "lidar"), \
        "a single-frame glitch must not replace the stable lane"
    # back to good: still stable
    out = choose_sensor_lane(good, None, pos, 0.0, state=state)
    assert out.sources == ("vision", "lidar")


def test_strong_painted_single_beats_unpaired_lidar():
    from beamng_autopilot.lane.fusion import choose_sensor_lane

    vision = _frame(paired=False, src=("vision",))
    vision.left = np.column_stack([
        np.linspace(0.0, 5.0, 6), np.full(6, 2.3)])
    vision.right = None
    vision.left_kind = "dashed"
    vision.right_kind = None
    vision.confidence = 0.55
    vision.span_m = 5.0
    lidar = _frame(paired=False, src=("lidar", "right"))
    lidar.confidence = 0.45
    state = {}
    chosen = choose_sensor_lane(
        vision, lidar, np.array([0.0, 0.0]), 0.0, state=state)
    assert chosen is vision
    assert chosen.sources == ("vision",)


def test_explicit_single_painted_edge_at_medium_confidence_is_chosen():
    from beamng_autopilot.lane.fusion import choose_sensor_lane

    vision = _frame(paired=False, src=("vision",))
    vision.left = None
    vision.right = np.column_stack([
        np.linspace(0.0, 2.9, 6), np.full(6, -1.75)])
    vision.left_kind = None
    vision.right_kind = "solid"
    vision.confidence = 0.44
    vision.span_m = 2.9
    vision.width = 3.5
    state = {}
    chosen = choose_sensor_lane(
        vision, None, np.array([0.0, 0.0]), 0.0, state=state)
    assert chosen is vision
    assert chosen.sources == ("vision",)
    assert not chosen.paired


def test_fusion_adopts_persistent_new_source() -> None:
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    from beamng_autopilot.lane.constants import LANE_FUSION_HOLD_FRAMES
    pos = np.array([5.0, 0.0])
    state = {}
    good = _frame(paired=True, src=("vision", "lidar"))
    for _ in range(5):
        choose_sensor_lane(good, None, pos, 0.0, state=state)
    other = _frame(paired=True, src=("lidar",), yoff=0.4)
    out = None
    for _ in range(LANE_FUSION_HOLD_FRAMES + 1):
        out = choose_sensor_lane(None, other, pos, 0.0, state=state)
    assert out.sources == ("lidar",), \
        "a source that persists past the hold window must adopt"


def _usable(paired=True, src=("vision",), span=3.5, width=3.5,
            conf=0.5):
    from beamng_autopilot.lane.pairing import LaneFrame
    xs = np.linspace(0.0, 30.0, 6)
    return LaneFrame(
        center=np.column_stack([xs, np.full_like(xs, -1.75)]),
        left=np.column_stack([xs, np.zeros_like(xs)]),
        right=np.column_stack([xs, np.full_like(xs, -3.5)]),
        width=width, confidence=conf, span_m=span, sources=src,
        paired=paired)


def test_short_pair_frame_is_not_usable() -> None:
    """The span floor is strict even for a two-sided painted pair.

    A 3.2 m pair can have its centre metres off the nav route while every
    point is "near" the car; that dragged the car sideways in runs
    42/47/52.  Measured over 654 shadow frames this floor rejects almost
    every vision pair on the 2026-09-07 town runs, which is intended -
    the fix is a longer detected line, not a lower floor.  Nothing else
    in the suite covers ``lane_frame_usable``, so pin it here.
    """
    from beamng_autopilot.lane.constants import (
        LANE_PAIRED_VISION_MIN_SPAN_M)
    from beamng_autopilot.lane.tracking import lane_frame_usable
    assert not lane_frame_usable(_usable(span=3.5))
    assert not lane_frame_usable(_usable(span=3.0))
    assert not lane_frame_usable(
        _usable(span=LANE_PAIRED_VISION_MIN_SPAN_M - 0.1))
    assert lane_frame_usable(_usable(span=LANE_PAIRED_VISION_MIN_SPAN_M))


def test_short_explicit_painted_pair_is_usable():
    from beamng_autopilot.lane.tracking import lane_frame_usable
    frame = _usable(span=2.0, conf=0.55)
    frame.left_kind = "dashed"
    frame.right_kind = "thin"
    assert lane_frame_usable(frame)

    frame.left_kind = "thin"
    frame.right_kind = "thin"
    assert not lane_frame_usable(frame)


def test_fused_overlap_uses_the_same_span_floor() -> None:
    """A vision+LiDAR overlap is held to the same floor as a painted pair."""
    from beamng_autopilot.lane.tracking import lane_frame_usable
    assert not lane_frame_usable(
        _usable(src=("vision", "lidar"), span=4.5))
    assert lane_frame_usable(
        _usable(src=("vision", "lidar"), span=6.0))
    # a mirror frame is judged by the weaker single-edge floor
    assert lane_frame_usable(_usable(paired=False, span=3.5))


def test_usable_gate_still_bounds_width_and_confidence() -> None:
    from beamng_autopilot.lane.constants import LANE_MIN_CONF
    from beamng_autopilot.lane.tracking import lane_frame_usable
    assert not lane_frame_usable(_usable(width=8.0))     # whole road
    assert not lane_frame_usable(_usable(width=1.2))     # straddled line
    assert not lane_frame_usable(_usable(conf=LANE_MIN_CONF - 0.01))
    assert not lane_frame_usable(None)


def test_explicit_single_painted_edge_is_usable_at_2m_span():
    from beamng_autopilot.lane.tracking import lane_frame_usable
    frame = _usable(paired=False, src=("vision",), span=2.5, conf=0.42)
    frame.right_kind = "solid"
    assert lane_frame_usable(frame)

    frame.right_kind = "thin"
    assert not lane_frame_usable(frame)


def test_fusion_reuses_the_tracking_helpers_instead_of_copies():
    """同一模块里不许有两份逐字相同的 helper。

    2026-10-20 实测：fusion.py 复制了 tracking.py 的 _to_car_frame /
    _from_car_frame / _resample_rel / _weighted_median / _median_abs_diff
    （AST 比对确认函数体完全相同）。改一份忘一份，就会让"融合"和"跟踪"
    对同一帧给出不同结论。这里用**对象同一性**钉住：只留 tracking 那份。
    """
    from beamng_autopilot.lane import fusion, tracking

    for name in ("_to_car_frame", "_from_car_frame", "_resample_rel",
                 "_weighted_median", "_median_abs_diff"):
        assert getattr(fusion, name) is getattr(tracking, name), (
            f"{name} 在 fusion 里又是一份复制品")


# --- stage 33: a LONG, CONFIDENT ``thin`` single edge may win fusion -------
#
# Measured on s32 live run r2 (docs/T16_STAGE33_AUDIT_STEP1_20261201.md §1.3):
# 38 consecutive frames carried a thin right line, span 39.9 m, confidence
# 0.64, with an unpaired LiDAR corridor beside it.  Fusion picked the LiDAR
# frame, strict reference selection refuses a frame with no ``vision``
# source, and the car was published as perception-unavailable for 38 frames
# with a real painted boundary in view.

def _thin_single(span_m=39.9, confidence=0.64, side="right",
                 start_m=3.6, lat=2.2):
    """A one-sided painted line of ``thin`` kind, in ego-relative metres.

    Built the way ``_single_mirror_frame`` builds one: the measured edge on
    one side, the other side inferred at the lane width (so the centre is
    offset by half a lane), confidence/span carried as measured.  The edge
    is DENSE (0.5 m vertices, like the real thin skeleton that measured
    ``near_n=80``) so the near-field reading exists; a coarse polyline
    would put fewer than two vertices inside the 6 m near band and the
    measurability check would (correctly) refuse it.
    """
    from beamng_autopilot.lane.pairing import LaneFrame
    n = max(6, int(round(span_m / 0.5)) + 1)
    xs = np.linspace(start_m, start_m + span_m, n)
    if side == "right":
        edge = np.column_stack([xs, np.full(n, -lat)])
        centre = np.column_stack([xs, np.full(n, -lat + 1.75)])
        left, right = None, edge
        left_kind, right_kind = None, "thin"
    else:
        edge = np.column_stack([xs, np.full(n, lat)])
        centre = np.column_stack([xs, np.full(n, lat - 1.75)])
        left, right = edge, None
        left_kind, right_kind = "thin", None
    return LaneFrame(center=centre, left=left, right=right, width=3.5,
                     confidence=confidence, span_m=span_m,
                     sources=("vision",), paired=False,
                     left_kind=left_kind, right_kind=right_kind,
                     inferred=True)


def _unpaired_lidar(span_m=9.0, confidence=0.485):
    from beamng_autopilot.lane.pairing import LaneFrame
    n = 8
    xs = np.linspace(1.5, 1.5 + span_m, n)
    left = np.column_stack([xs, np.full(n, 4.5)])
    right = np.column_stack([xs, np.full(n, -4.5)])
    centre = np.column_stack([xs, np.zeros(n)])
    return LaneFrame(center=centre, left=left, right=right, width=9.0,
                     confidence=confidence, span_m=span_m,
                     sources=("lidar", "right"), paired=False)


def _unpaired_lidar_real(wall_m=4.5):
    """The measured r2 LiDAR corridor: span 9.0 m, a lane-wide read.

    ``lane_frame_usable`` rejects anything wider than ``LANE_WIDTH_MAX_M``
    (6.5 m), so the corridor's longitudinal SPAN is 9 m while its WIDTH
    stays a lane - that is the shape the live frames carried
    (``pair_span_m=9.0``, ``pair_width_m=3.5``).  The physical walls sit
    ``wall_m`` out on each side (the r2 telemetry measured
    ``cls_wall_d=4.88``), i.e. well outside the painted line, which is the
    relation ``_vision_edge_inside_lidar`` checks.
    """
    from beamng_autopilot.lane.pairing import LaneFrame
    n = 8
    xs = np.linspace(1.5, 10.5, n)
    left = np.column_stack([xs, np.full(n, wall_m)])
    right = np.column_stack([xs, np.full(n, -wall_m)])
    centre = np.column_stack([xs, np.zeros(n)])
    return LaneFrame(center=centre, left=left, right=right, width=3.5,
                     confidence=0.485, span_m=9.0,
                     sources=("lidar", "right"), paired=False)


def test_long_confident_thin_beats_an_unpaired_lidar_corridor():
    """The r2 shape: thin/39.9 m/0.64 must be chosen over unpaired LiDAR."""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    thin = _thin_single()
    lidar = _unpaired_lidar_real()
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert tuple(out.sources) == ("vision",), (
        "a 39.9 m thin line at conf 0.64 lost to an unpaired LiDAR corridor; "
        "strict reference selection will refuse that frame and the car will "
        "be published as perception-unavailable")


def test_short_thin_still_loses_to_the_lidar_corridor():
    """span 4.0 m is the short-skeleton regime the 2026-09-11 trial rejected."""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    thin = _thin_single(span_m=4.0, confidence=0.64)
    lidar = _unpaired_lidar_real()
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert "lidar" in tuple(out.sources)


def test_low_confidence_thin_still_loses_to_the_lidar_corridor():
    """r3's shape: conf 0.29 is below LANE_MIN_CONF and must stay refused."""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    thin = _thin_single(confidence=0.29)
    lidar = _unpaired_lidar_real()
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert "lidar" in tuple(out.sources)


def test_thin_outside_the_lidar_wall_does_not_win():
    """A marking outside the physical wall is a far-road line, not ours."""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    # Right edge at -5.5 m sits OUTSIDE the LiDAR right wall at -4.5 m.
    thin = _thin_single(lat=5.5)
    lidar = _unpaired_lidar_real()
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert "lidar" in tuple(out.sources)


def test_paired_lidar_is_never_overridden_by_a_single_thin_edge():
    """A two-sided physical corridor outranks one thin painted line."""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    thin = _thin_single()
    n = 8
    xs = np.linspace(1.5, 10.5, n)
    from beamng_autopilot.lane.pairing import LaneFrame
    lidar = LaneFrame(
        center=np.column_stack([xs, np.zeros(n)]),
        left=np.column_stack([xs, np.full(n, 1.75)]),
        right=np.column_stack([xs, np.full(n, -1.75)]),
        width=3.5, confidence=0.6, span_m=9.0,
        sources=("lidar",), paired=True)
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert tuple(out.sources) == ("lidar",)


def test_solid_single_edge_keeps_its_existing_branch():
    """Adding the thin branch must not reorder solid/dashed handling."""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    thin = _thin_single()
    thin.left_kind = "solid"
    thin.right_kind = "thin"
    lidar = _unpaired_lidar_real()
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert tuple(out.sources) == ("vision",)


def test_thin_between_the_usable_and_trust_floors_still_loses():
    """conf 0.38 clears LANE_MIN_CONF (0.30) but not the thin trust floor.

    This is the gap a mutation exposed: with the confidence floor removed,
    every test still passed because they only used 0.29 (below
    ``LANE_MIN_CONF``, so ``vision_ok`` already refused it) and 0.64
    (comfortably above).  The band in between is exactly where the extra
    floor does its work.
    """
    from beamng_autopilot.lane.constants import LANE_MIN_CONF
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    assert LANE_MIN_CONF < 0.38 < 0.45
    pos = np.array([0.0, 0.0])
    thin = _thin_single(confidence=0.38)
    lidar = _unpaired_lidar_real()
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert "lidar" in tuple(out.sources), (
        "a thin line at conf 0.38 cleared LANE_MIN_CONF but must still lose "
        "to the LiDAR corridor: the trust floor is a separate bar")


def test_thin_that_starts_beyond_the_near_band_does_not_win():
    """A line invisible in the near field is not evidence of THIS lane.

    ``_vision_edge_inside_lidar`` passes when it cannot read the edge at
    all, so without the explicit measurability check a thin line starting
    20 m ahead would win on no near-field evidence.
    """
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    thin = _thin_single(start_m=20.0)
    lidar = _unpaired_lidar_real()
    out = choose_sensor_lane(thin, lidar, pos, 0.0, state={})
    assert out is not None
    assert "lidar" in tuple(out.sources)


def test_paired_lidar_still_wins_when_the_thin_edge_is_inside_its_wall():
    """A two-sided corridor outranks one thin line even when it is inside.

    The earlier version of this test used a paired LiDAR frame that was
    accepted by the ``fused`` branch first, so removing the explicit
    paired-LiDAR guard here changed nothing - a mutation survived.
    """
    from beamng_autopilot.lane.fusion import _trusted_thin_single
    pos = np.array([0.0, 0.0])
    thin = _thin_single()
    n = 8
    xs = np.linspace(1.5, 10.5, n)
    from beamng_autopilot.lane.pairing import LaneFrame
    lidar = LaneFrame(
        center=np.column_stack([xs, np.zeros(n)]),
        left=np.column_stack([xs, np.full(n, 4.5)]),
        right=np.column_stack([xs, np.full(n, -4.5)]),
        width=3.5, confidence=0.6, span_m=9.0,
        sources=("lidar",), paired=True)
    assert _trusted_thin_single(thin, lidar, True, pos, 0.0, None) is False


def test_a_usable_pair_preempts_a_held_unpaired_lidar_in_one_frame() -> None:
    """Strict refs refuse a lone LiDAR edge, so holding it is a self-lock.

    Measured on s36_live_r1 i=30..40 / i=49..52: the fusion state held
    ``('lidar', 'right')`` (``paired=False``) while the vision pair chain
    reported ``mode=pair`` on i=32/39/48.  ``LANE_FUSION_HOLD_FRAMES``
    then re-elected the LiDAR source, ``lane_sel`` published
    ``perception-unavailable`` (strict needs "vision" in sources) and the
    monitor braked at 1.00 for 18 frames -- a stop caused by the hold
    itself, not by missing perception.
    """
    from beamng_autopilot.lane.fusion import choose_sensor_lane

    lidar = _frame(paired=False, src=("lidar", "right"), yoff=0.0)
    lidar.confidence = 0.485
    lidar.span_m = 9.0
    state: dict = {}
    first = choose_sensor_lane(None, lidar, np.array([0.0, 0.0]), 0.0,
                               state=state)
    assert first is lidar
    assert state["src"] == ("lidar", "right")

    pair = _frame(paired=True, src=("vision",), yoff=0.0)
    pair.confidence = 0.80
    pair.span_m = 15.4
    # A SINGLE frame of the real pair must win - no 3-frame probation.
    second = choose_sensor_lane(pair, lidar, np.array([0.0, 0.0]), 0.0,
                                state=state)
    assert second is pair
    assert second.paired
    assert state["src"] == ("vision",)


def test_the_preemption_never_lets_an_unpaired_candidate_through() -> None:
    """The one-frame switch is only for a REAL two-sided lane.

    A single vision edge under a held LiDAR lane must still wait out the
    anti-flicker window: this fix changes WHICH source wins when a usable
    pair exists, never how much evidence a lane needs.
    """
    from beamng_autopilot.lane.constants import LANE_FUSION_HOLD_FRAMES
    from beamng_autopilot.lane.fusion import choose_sensor_lane

    lidar = _frame(paired=False, src=("lidar", "right"), yoff=0.0)
    lidar.confidence = 0.485
    state: dict = {}
    choose_sensor_lane(None, lidar, np.array([0.0, 0.0]), 0.0, state=state)
    assert state["src"] == ("lidar", "right")

    single = _frame(paired=False, src=("vision",), yoff=0.0)
    single.left = None
    single.confidence = 0.9
    single.span_m = 30.0
    out = choose_sensor_lane(single, lidar, np.array([0.0, 0.0]), 0.0,
                             state=state)
    assert out is lidar, "unpaired candidate must not preempt"
    assert int(state.get("cand_frames", 0)) < int(LANE_FUSION_HOLD_FRAMES)


def test_an_unpaired_candidate_cannot_preempt_even_a_lidar_lane() -> None:
    """A candidate strict would itself refuse cannot displace the lidar lane.

    The preemption admits only what ``_trusted_single_paint`` already
    accepts, so the negative case must be a real strict rejection, not an
    arbitrary unpaired frame.  A LiDAR-sourced single edge is exactly that:
    it has no lane identity and strict reads it as ``perception-unavailable``
    no matter how confident the raycast fan is.
    """
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)
    from beamng_autopilot.lane.pairing import LaneFrame

    single = LaneFrame(center=np.zeros((6, 2)), left=None,
                       right=np.zeros((6, 2)), width=3.5, confidence=0.9,
                       span_m=30.0, sources=("lidar", "left"), paired=False)
    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, single) is False


def test_a_held_vision_single_edge_is_not_preempted() -> None:
    """Only a LiDAR lane is refused by strict refs; a painted one is not.

    ``_trusted_single_paint`` accepts a lone PAINTED edge, so a held
    ``("vision",)`` single lane is a legal strict state and must keep the
    normal anti-flicker window - otherwise every vision->pair transition
    would jump instantly and the hold would stop stabilising anything.
    """
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    pair = _frame(paired=True, src=("vision",), yoff=0.0)
    assert _strict_rejects_active_but_candidate_is_usable(
        ("vision",), False, pair) is False


def test_a_paired_lidar_lane_keeps_the_normal_hold() -> None:
    """A two-sided LiDAR corridor is a usable lane, not a strict-rejected one.

    Only an UNPAIRED LiDAR edge lacks lane identity.  A paired corridor
    has a real midpoint, so a new vision pair must reach it through the
    ordinary anti-flicker window rather than jumping in one frame.
    """
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    pair = _frame(paired=True, src=("vision",), yoff=0.0)
    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar",), True, pair) is False


def _painted_single(kind, conf=0.64, span=35.0, paired=False):
    """A single painted edge in the shape ``s36_live_r1`` i=30 really had."""
    from beamng_autopilot.lane.pairing import LaneFrame
    xs = np.linspace(0.0, span, 20)
    right = np.column_stack([xs, np.zeros(20)])
    center = np.column_stack([xs, np.full(20, -1.08)])
    return LaneFrame(center=center, right=right, width=3.5,
                     confidence=conf, span_m=span, sources=("vision",),
                     paired=paired, inferred=not paired,
                     right_kind=kind)


def test_a_typed_vision_edge_preempts_a_held_lidar_lane() -> None:
    """The s36 i=30..40 shape: strict accepts the paint, so it must win.

    Strict reference selection refuses a lone LiDAR edge but accepts a
    ``thin`` painted one, so holding the LiDAR lane there is not
    stabilisation - it is a self-inflicted ``perception-unavailable`` ->
    ``no_drivable_path`` -> ``brake=1.00``.  Measured: 13 consecutive
    frames at speed 0.000.
    """
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, _painted_single("thin")) is True


def test_a_vision_edge_below_the_strict_confidence_does_not_preempt() -> None:
    """The preemption admits a candidate; it does not lower its bar.

    ``_trusted_single_paint`` needs 0.35 for a typed edge, so 0.20 fails
    and the anti-flicker hold must keep its normal window.
    """
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    weak = _painted_single("thin", conf=0.20)
    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, weak) is False


def test_the_preemption_does_not_admit_a_lidar_candidate() -> None:
    """Only a PAINTED edge may preempt; a LiDAR edge never has lane identity."""
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    from beamng_autopilot.lane.pairing import LaneFrame
    xs = np.linspace(0.0, 9.0, 6)
    lidar = LaneFrame(center=np.column_stack([xs, np.full(6, -1.66)]),
                      right=np.column_stack([xs, np.zeros(6)]), width=3.5,
                      confidence=0.48, span_m=9.0, sources=("lidar", "right"),
                      paired=False, right_kind="thin")
    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, lidar) is False


def test_a_short_typed_edge_clears_trusted_single_paint_but_not_the_upstream_gate():
    """``_trusted_single_paint`` does not read ``span_m``; upstream does.

    This unit pins the helper's OWN contract: given a frame that reaches
    it, the preemption asks only "would strict steer from this?", and
    ``_trusted_single_paint`` answers on confidence and centre length -
    not on span.

    It deliberately does NOT claim ``s36_live_r1`` i=17 is own-lane
    evidence.  That frame (1.8 m ``mirror_left``) never arrives here:
    ``lane_frame_usable`` rejects it first
    (``span 1.76 < LANE_FRAME_MIN_SPAN_M = 3.0``, telemetry
    ``vision.usable = False``), and physically its mirrored centre falls
    in the oncoming lane because the car was riding the yellow centre
    line.  ``lane_frame_usable`` must not be loosened to admit it.
    """
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    short = _painted_single("thin", conf=0.39, span=1.8)
    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, short) is True


def test_a_centre_with_two_vertices_cannot_preempt() -> None:
    """``_trusted_single_paint`` needs three centre vertices to build a ref."""
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)
    from beamng_autopilot.lane.pairing import LaneFrame

    two = LaneFrame(center=np.array([[0.0, -1.0], [5.0, -1.0]]),
                    right=np.array([[0.0, 0.0], [5.0, 0.0]]), width=3.5,
                    confidence=0.9, span_m=5.0, sources=("vision",),
                    paired=False, inferred=True, right_kind="solid")
    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, two) is False


def test_an_untyped_edge_at_045_does_not_preempt() -> None:
    """Below the untyped 0.50 floor (but above ``LANE_MIN_CONF``)."""
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, _painted_single(None, conf=0.45)) is False


def test_an_untyped_edge_at_090_does_preempt() -> None:
    """Above the untyped floor the runtime accepts it, so preemption does too.

    This is the case an earlier, narrower version of the helper got wrong:
    it demanded an explicit marking kind and would have held a LiDAR lane
    against a candidate strict would happily steer from.
    """
    from beamng_autopilot.lane.fusion import (
        _strict_rejects_active_but_candidate_is_usable)

    assert _strict_rejects_active_but_candidate_is_usable(
        ("lidar", "right"), False, _painted_single(None, conf=0.90)) is True


def test_serving_the_active_source_clears_the_candidate_streak() -> None:
    """The streak is consecutive; serving the active source resets it.

    The counter is only meaningful if it measures a RUN.  s36_live_r1
    i=42,43 built two candidate frames and i=46,47 dropped them; because
    the active-source branch returned without clearing ``cand_frames``,
    the third sighting adopted a source that had never held for the
    required run.  Whether or not a given candidate can reach that branch,
    the counter must not survive an intervening active frame.
    """
    from beamng_autopilot.lane.fusion import choose_sensor_lane

    pos = np.zeros(3)
    held = _frame(paired=False, src=("lidar", "right"), yoff=-1.66)
    held.right_kind = "thin"
    state: dict = {}

    assert choose_sensor_lane(held, held, pos, 0.0, state=state) is held
    state["cand_src"] = ("vision",)
    state["cand_frames"] = 2
    assert choose_sensor_lane(held, held, pos, 0.0, state=state) is held
    assert state["cand_frames"] == 0
    assert state["cand_src"] is None


# --- centre-paint extension must not run on a stopped / off-road ego -----
def _lone_centre_state_and_step():
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    state = {}
    paint = _centre_paint_frame()
    assert choose_sensor_lane(paint, None, pos, 0.0, state=state) is not None
    return choose_sensor_lane, pos, state


def test_a_stopped_car_does_not_get_a_coasted_centre_lane():
    """车停住时不得把旧中心帧继续前推。

    实测：state["speed"] 全代码库无人写入，恒定回退 1.0 m/s，于是停车帧也
    每帧推 0.15 m，把 6 帧滑行窗口在静止中耗光，并凭空生成没测过的车道。
    """
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    state = {}
    paint = _centre_paint_frame()
    assert choose_sensor_lane(paint, None, pos, 0.0, state=state) is not None
    # 5 misses: with a stopped ego the extended hold/lone-coast is over
    for _ in range(6):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state,
                                 ego_speed_mps=0.0)
        if out is None:
            break
    assert out is None, "停车时仍返回了前推出的中心车道"


def test_the_centre_hold_still_runs_while_the_car_is_moving():
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    state = {}
    paint = _centre_paint_frame()
    assert choose_sensor_lane(paint, None, pos, 0.0, state=state,
                             ego_speed_mps=4.0) is not None
    for _ in range(5):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state,
                                 ego_speed_mps=4.0)
        assert out is not None, "行驶中中心漆保持被过早清掉"


def test_positive_off_road_ends_the_centre_extension():
    """感知明确说"车已离开路面"时，旧车道帧不得再被延长。"""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    state = {}
    paint = _centre_paint_frame()
    assert choose_sensor_lane(paint, None, pos, 0.0, state=state) is not None
    out = choose_sensor_lane(None, None, pos, 0.0, state=state,
                             ego_speed_mps=4.0, road_state="off_road")
    # first miss falls back to the default hold (4), not the extended 22
    assert out is not None
    for _ in range(4):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state,
                                 ego_speed_mps=4.0, road_state="off_road")
    assert out is None, "off_road 仍让中心车道延长保持"


def test_unknown_road_state_is_not_a_veto():
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    state = {}
    paint = _centre_paint_frame()
    choose_sensor_lane(paint, None, pos, 0.0, state=state)
    for _ in range(5):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state,
                                 ego_speed_mps=4.0, road_state="unknown")
        assert out is not None, "未知路面不该否决中心漆保持"


def test_unmeasured_speed_keeps_the_historical_behaviour():
    """不测速的调用方不能因为"没测"而被当成"停车"。"""
    from beamng_autopilot.lane.fusion import choose_sensor_lane
    pos = np.array([0.0, 0.0])
    state = {}
    paint = _centre_paint_frame()
    choose_sensor_lane(paint, None, pos, 0.0, state=state)
    for _ in range(5):
        out = choose_sensor_lane(None, None, pos, 0.0, state=state)
        assert out is not None
