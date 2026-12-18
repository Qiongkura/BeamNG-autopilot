"""Command receipts and deadline enforcement on the existing control channel.

Python enforces the overdue stop when execution resumes; the game-side
watchdog remains responsible while Python is blocked.
"""

from __future__ import annotations

import pytest

from beamng_autopilot import fsd_drive as fd
from beamng_autopilot.fsd_drive import (
    CTRL_WATCHDOG_MAX_GAP_S,
    substep_digest,
    watchdog_verdict,
)


class TestDefaultOff:
    def test_the_watchdog_does_not_brake_by_default(self):
        assert fd.CTRL_WATCHDOG_ENABLED is False

    def test_the_threshold_is_above_the_measured_worst_gap(self):
        # Measured command gap on town_1789890111: p50 0.666 s, max 0.801 s.
        # A threshold under that would fire on every slow tick.
        assert CTRL_WATCHDOG_MAX_GAP_S > 0.801


class TestWatchdogVerdict:
    def test_a_short_gap_is_ok(self):
        v = watchdog_verdict(10.0, 9.5, 1.5)
        assert v["action"] == "ok"
        assert v["due"] is False
        assert v["gap_s"] == 0.5

    def test_a_long_gap_is_due(self):
        v = watchdog_verdict(10.0, 8.0, 1.5)
        assert v["action"] == "brake"
        assert v["due"] is True
        assert "no command for" in v["reason"]

    def test_the_boundary_is_not_due(self):
        # Strictly greater: exactly at the threshold is still on time.
        assert watchdog_verdict(10.0, 8.5, 1.5)["due"] is False

    def test_cold_start_is_unknown_not_ok(self):
        """Nothing has been sent yet.  Calling that "on time" would be the
        default-value-as-healthy error again."""
        v = watchdog_verdict(10.0, None, 1.5)
        assert v["action"] == "unknown"
        assert v["due"] is False
        assert v["gap_s"] is None

    def test_a_missing_now_is_unknown(self):
        assert watchdog_verdict(None, 1.0, 1.5)["action"] == "unknown"

    def test_time_going_backwards_is_unknown_not_negative_ok(self):
        v = watchdog_verdict(5.0, 9.0, 1.5)
        assert v["action"] == "unknown"
        assert v["due"] is False

    def test_unreadable_timestamps_are_unknown(self):
        v = watchdog_verdict("x", 1.0, 1.5)
        assert v["action"] == "unknown"

    def test_it_reports_a_verdict_not_a_pedal(self):
        """P3 forbids a second control channel: the caller brakes."""
        v = watchdog_verdict(10.0, 8.0, 1.5)
        assert set(v) == {"action", "gap_s", "due", "reason"}


class TestSubstepDigest:
    def test_nominal_versus_actual_are_separate_numbers(self):
        # 15 Hz requested over a 0.666 s frame is 10 sub-steps; 2 ran.
        d = substep_digest(15.0, 0.666, 2)
        assert d["expected"] == 10
        assert d["executed"] == 2
        assert d["shortfall"] == 8

    def test_a_full_frame_has_no_shortfall(self):
        assert substep_digest(15.0, 0.666, 10)["shortfall"] == 0

    def test_more_than_expected_is_not_a_negative_shortfall(self):
        assert substep_digest(15.0, 0.1, 9)["shortfall"] == 0

    def test_an_unmeasured_interval_does_not_claim_zero_expected(self):
        d = substep_digest(15.0, None, 3)
        assert d["expected"] is None
        assert d["shortfall"] is None

    def test_a_skip_reason_is_carried(self):
        # "Nothing to send" and "did not get round to it" are different.
        d = substep_digest(15.0, 0.666, 0, "stale plan")
        assert d["skip_reason"] == "stale plan"

    def test_no_reason_is_none_not_empty_string(self):
        assert substep_digest(15.0, 0.666, 3)["skip_reason"] is None

    @pytest.mark.parametrize("interval", [float("inf"), float("nan"), -1.0])
    def test_invalid_interval_is_unknown(self, interval):
        assert substep_digest(15.0, interval, 3)["shortfall"] is None

    def test_cumulative_count_cannot_hide_current_frame_shortfall(self):
        before, after = 100, 102
        d = substep_digest(15.0, 0.8, after - before)
        assert d["executed"] == 2
        assert d["expected"] == 12
        assert d["shortfall"] == 10


@pytest.mark.parametrize("now,last,bound", [
    (float("nan"), 1.0, 1.5), (2.0, float("nan"), 1.5),
    (2.0, 1.0, float("nan")), (2.0, 1.0, float("inf")),
    (2.0, 1.0, 0.0), (2.0, 1.0, "bad"),
])
def test_invalid_clock_or_threshold_cannot_be_ok(now, last, bound):
    assert watchdog_verdict(now, last, bound)["action"] == "unknown"


class _Clock:
    def __init__(self, value=10.0):
        self.value = value

    def __call__(self):
        return self.value


class _Connection:
    def __init__(self):
        self.controls = []
        self.fail = False

    def control(self, **controls):
        if self.fail:
            raise RuntimeError("send failed")
        self.controls.append(controls)


def _stream(enabled=True):
    conn, clock, wall = _Connection(), _Clock(), _Clock(100.0)
    stream = fd._CommandStream(conn, enabled=enabled, max_gap_s=1.5,
                               clock=clock, wall_clock=wall)
    return stream, conn, clock, wall


def _drive(stream):
    return stream.send(throttle=0.7, brake=0.0, steering=0.1,
                       gear=2, parkingbrake=0.0)


def test_slow_tick_brakes_on_main_send_without_any_substep():
    stream, conn, clock, _ = _stream()
    _drive(stream)
    clock.value += 2.0
    sent = _drive(stream)
    assert sent == conn.controls[-1]
    assert sent["throttle"] == 0.0
    assert sent["brake"] == 1.0
    assert sent["steering"] == 0.0
    assert sent["parkingbrake"] == 1.0
    assert stream.braked
    assert stream.verdict["gap_s"] == 2.0
    assert stream.seq == 2


def test_substep_send_refreshes_the_shared_deadline():
    stream, _, clock, _ = _stream()
    _drive(stream)
    clock.value += 1.0
    _drive(stream)
    clock.value += 1.0
    _drive(stream)
    assert stream.seq == 3
    assert not stream.braked
    assert stream.verdict["gap_s"] == 1.0


def test_wall_clock_jump_does_not_change_command_deadline():
    stream, _, clock, wall = _stream()
    _drive(stream)
    clock.value += 0.1
    wall.value -= 50.0
    _drive(stream)
    assert stream.verdict["action"] == "ok"
    assert stream.verdict["gap_s"] == 0.1
    assert stream.sent_t == 50.0


def test_disabled_watchdog_reports_lateness_without_overriding():
    stream, _, clock, _ = _stream(enabled=False)
    _drive(stream)
    clock.value += 2.0
    sent = _drive(stream)
    assert stream.verdict["due"]
    assert not stream.braked
    assert sent["throttle"] == 0.7


def test_failed_send_does_not_refresh_the_receipt():
    stream, conn, clock, _ = _stream()
    _drive(stream)
    prior = stream.monotonic_t
    clock.value += 2.0
    conn.fail = True
    with pytest.raises(RuntimeError, match="send failed"):
        _drive(stream)
    assert stream.seq == 1
    assert stream.monotonic_t == prior
    conn.fail = False
    assert _drive(stream)["brake"] == 1.0


def test_substep_receipt_contains_actual_controls_and_source_age():
    stream, _, _, wall = _stream()
    wall.value = 101.25
    _drive(stream)
    sched = {"semantic": {"source_t": 100.0, "publish_t": 101.0,
                           "source_seq": 5, "result_seq": 7}}
    receipt = stream.receipt(sched, 3.3)
    assert receipt["cmd_seq"] == 1
    assert receipt["cmd_t"] == 101.25
    assert receipt["throttle"] == 0.7
    assert receipt["target_speed"] == 3.3
    assert receipt["consumed"]["semantic"]["age_s"] == 1.25
    assert receipt["consumed"]["semantic"]["publish_age_s"] == 0.25


def test_braked_receipt_never_claims_the_requested_cruise_target():
    stream, _, clock, _ = _stream()
    _drive(stream)
    clock.value += 2.0
    _drive(stream)
    assert stream.receipt({}, 6.0)["target_speed"] == 0.0


def test_send_latency_is_part_of_receipt_gap_not_the_pre_send_check():
    stream, conn, clock, _ = _stream()
    _drive(stream)
    original_control = conn.control

    def slow_send(**controls):
        clock.value += 0.4
        original_control(**controls)

    conn.control = slow_send
    clock.value += 0.2
    _drive(stream)
    receipt = stream.receipt({}, 3.0)
    assert receipt["watchdog_gap_s"] == pytest.approx(0.2)
    assert receipt["cmd_gap_s"] == pytest.approx(0.6)
    assert receipt["cmd_send_ms"] == pytest.approx(400.0)


def _healthy_tick(now, age=0.):
    from types import SimpleNamespace

    return SimpleNamespace(
        meta=dict(range_quality="valid", range_seq=1, range_source_mono=now,
                  head_sched={"semantic": dict(source_started_mono=now, source_seq=0,
                                              result_seq=1, result_available=True)}),
        snapshot=SimpleNamespace(valid=True, head_age_s={"semantic": age},
                                 range_age_s=.1, bev_age_s=0.))


def test_deadline_is_checked_after_waiting_for_sensor_lock():
    stream, conn, clock, _ = _stream(enabled=False)

    class SensorLock:
        def __enter__(self):
            clock.value += 1.6

        def __exit__(self, *args):
            pass

    conn.io_lock = SensorLock()
    out = _healthy_tick(clock.value)
    e = fd._CommandEvidence(out, clock.value, clock.value, True, 1.)
    sent = stream.send(evidence=e, throttle=.6, steering=.2, brake=0.)
    assert conn.controls[-1] == sent
    assert sent["throttle"] == sent["steering"] == 0. and sent["brake"] == 1.
    assert stream.guard["reason"] == "stale_snapshot"
    assert stream.guard["pipeline_age_s"] == pytest.approx(1.6)
    assert not stream.braked and stream.stopped


@pytest.mark.parametrize("bad", [
    {"throttle": float("nan")}, {"brake": float("inf")}, {"steering": -1.1},
    {"parkingbrake": None}, {"gear": -1}, {"gear": 0}, {"throttle": "0.3"},
])
def test_invalid_final_commands_are_replaced_before_sending(bad):
    stream, conn, clock, _ = _stream(enabled=False)
    out = _healthy_tick(clock.value)
    e = fd._CommandEvidence(out, clock.value, clock.value, True, 1.)
    requested = dict(throttle=.4, steering=.2, brake=0., gear=2, parkingbrake=0.)
    stream.send(evidence=e, **dict(requested, **bad))
    assert stream.guard["reason"] == "invalid_controls"
    assert conn.controls == [dict(throttle=0., steering=0., brake=1., parkingbrake=0.)]


def test_reversed_plan_clock_cannot_authorize_throttle():
    stream, conn, clock, _ = _stream(enabled=False)
    out = _healthy_tick(clock.value, age=.3)
    e = fd._CommandEvidence(out, clock.value, clock.value, True, 1.)
    clock.value -= .1
    stream.send(evidence=e, throttle=.6, steering=.2, brake=0.)
    assert stream.guard["reason"] == "stale_snapshot"
    assert conn.controls[-1]["throttle"] == conn.controls[-1]["steering"] == 0.
    assert conn.controls[-1]["brake"] == 1.


@pytest.mark.parametrize("reply", [False, None, "not installed", "false", "", 0, 1, "1", {}])
def test_vehicle_watchdog_needs_an_explicit_positive_ack(monkeypatch, reply):
    from types import SimpleNamespace
    from beamng_autopilot import watchdog

    conn = SimpleNamespace(vehicle=SimpleNamespace(
        queue_lua_command=lambda *a, **kw: reply))
    monkeypatch.setattr(watchdog, "install", lambda conn: True)
    assert not watchdog.arm(conn)
    assert not watchdog.heartbeat(conn)
    assert not watchdog.disarm(conn)


def test_vehicle_watchdog_round_trip_and_rpc_failure(monkeypatch):
    from types import SimpleNamespace
    from beamng_autopilot import watchdog

    replies = iter(["true", "watchdog_idle", "true"])

    def queue(chunk, response):
        assert response and "w.armed" in chunk
        return next(replies)

    conn = SimpleNamespace(vehicle=SimpleNamespace(queue_lua_command=queue))
    monkeypatch.setattr(watchdog, "install", lambda conn: True)
    assert watchdog.arm(conn) and watchdog.heartbeat(conn) and watchdog.disarm(conn)
    assert not watchdog.heartbeat(conn)


@pytest.mark.parametrize("reply, expected", [
    ("watchdog_intervened", {"was_engaged": True}),
    ("watchdog_idle", {"was_engaged": False}),
    (None, None), ("true", None), (True, None), ("watchdog_unknown", None),
])
def test_vehicle_heartbeat_reports_pre_refresh_state_in_one_rpc(reply, expected):
    from types import SimpleNamespace
    from beamng_autopilot import watchdog

    calls = []
    def queue(chunk, response):
        calls.append(chunk)
        assert response
        return reply

    conn = SimpleNamespace(vehicle=SimpleNamespace(queue_lua_command=queue))
    assert watchdog.heartbeat_receipt(conn) == expected
    chunk, = calls
    assert chunk.index("local was_engaged = w.engaged") < chunk.index("w.heartbeat()")
    assert watchdog.heartbeat(conn) is (expected is not None)


def test_an_unacknowledged_disarm_is_distinct_from_a_confirmed_parking_command(monkeypatch):
    from types import SimpleNamespace

    conn = SimpleNamespace(control=lambda **kw: None, step=lambda n: None)
    record = {"exit_code": 0}
    monkeypatch.setattr(fd, "wd_disarm", lambda conn: False)
    fd._park_after_drive(conn, 2, record)
    assert record["final_brake"]["stepped"]
    assert not record["final_brake"]["disarm_confirmed"]
    assert record["exit_code"] == 2 and record["termination"] == "watchdog_disarm_unconfirmed"
