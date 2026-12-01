"""Connector damage readout (the honest source for collision_count).

``read_damage_total`` is a thin wrapper over
:func:`beamng_autopilot.damage.damage_total`, but the WRAPPER is where the
honesty lives: it must return None - never 0.0 - when there is no vehicle,
no damage sensor, or a payload it cannot read, because a missing
measurement that reports zero reads as "no collisions" and turns the
plan's first hard gate into a false PASS.  These tests pin that, with a
fake vehicle, offline.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

from beamng_autopilot.connector import BeamNGConnector


def _conn(sensors=None, vehicle=None):
    """A connector stub with the attributes read_damage_total touches."""
    c = BeamNGConnector.__new__(BeamNGConnector)
    c.io_lock = threading.RLock()
    if vehicle is not None:
        c.vehicle = vehicle
    else:
        c.vehicle = SimpleNamespace(sensors=sensors) if sensors is not None \
            else None
    return c


def test_reads_the_sensor_payload() -> None:
    c = _conn({"damage": SimpleNamespace(data={"damage": 0.25})})
    assert c.read_damage_total() == 0.25


def test_reads_a_part_table_payload() -> None:
    c = _conn({"damage": SimpleNamespace(
        data={"part_damage": {"hood": 0.1, "door": 0.2}})})
    assert c.read_damage_total() == 0.30000000000000004 or \
        abs(c.read_damage_total() - 0.3) < 1e-9


def test_missing_vehicle_is_none_not_zero() -> None:
    assert _conn().read_damage_total() is None


def test_missing_sensor_is_none_not_zero() -> None:
    """Steam, or a Tech session that never attached one: UNMEASURED."""
    assert _conn({}).read_damage_total() is None
    assert _conn({"camera": SimpleNamespace(data={})}).read_damage_total() \
        is None


def test_unreadable_payload_is_none_not_zero() -> None:
    assert _conn({"damage": SimpleNamespace(data=None)}).read_damage_total() \
        is None
    assert _conn({"damage": SimpleNamespace(data={})}).read_damage_total() \
        is None
    assert _conn({"damage": SimpleNamespace(data={"state": "ok"})}) \
        .read_damage_total() is None


def test_a_broken_sensor_object_does_not_raise() -> None:
    class _Boom:
        @property
        def data(self):
            raise RuntimeError("sensor died")

    assert _conn({"damage": _Boom()}).read_damage_total() is None
    assert _conn({"damage": "not a sensor"}).read_damage_total() is None


def test_zero_damage_is_reported_as_zero() -> None:
    """A measured zero IS a clean car - that must not become None."""
    c = _conn({"damage": SimpleNamespace(data={"damage": 0.0})})
    assert c.read_damage_total() == 0.0


# --- shutdown: only the process beamngpy spawned is ours to kill ----------

def test_an_attached_game_is_never_quit() -> None:
    """--attach borrows the user's session: disconnect only, never quit.

    ``bng.close()`` sends ``quit_beamng()`` even with no process handle, so
    taking that branch on an attach kills a game the user is driving.
    """
    from beamng_autopilot import connector as conn_mod

    c = _conn()
    c.owns_process = False
    calls: list[str] = []
    c.bng = SimpleNamespace(
        disconnect=lambda: calls.append("disconnect"),
        close=lambda: calls.append("close"))
    assert c.close() == {"closed": None}
    assert calls == ["disconnect"]


def test_a_self_launched_game_is_quit_and_killed() -> None:
    """The three s34 live runs each leaked 9 PIDs because this branch did not
    exist: ``close()`` used to call ``disconnect()`` unconditionally, so the
    whole process tree kept the GPU after the run and the next unattended
    collection tripped the resource gate."""
    c = _conn()
    c.owns_process = True
    calls: list[str] = []
    c.bng = SimpleNamespace(
        disconnect=lambda: calls.append("disconnect"),
        close=lambda: calls.append("close"))
    assert c.close() == {"closed": True}
    assert calls == ["close"], "must go through bng.close() (quit + kill tree)"


def test_a_failed_kill_is_reported_not_swallowed() -> None:
    """Cleanup must not raise, but the caller records the truth."""
    c = _conn()
    c.owns_process = True

    def boom() -> None:
        raise RuntimeError("kill_process_tree failed")

    c.bng = SimpleNamespace(disconnect=lambda: None, close=boom)
    rec = c.close()
    assert rec["closed"] is False and "kill_process_tree" in rec["reason"]


def test_ownership_comes_from_the_popen_handle_not_a_pid_diff(monkeypatch):
    """Only ``bng.process`` proves we spawned it (G06: a PID difference and a
    creation timestamp can never distinguish our child from a user's game)."""
    from beamng_autopilot import connector as conn_mod

    def stub(process):
        c = SimpleNamespace(
            bng=SimpleNamespace(
                host="127.0.0.1", port=1, process=process,
                open=lambda launch=True: None,
                set_steps_per_second=lambda n: None),
            io_lock=threading.RLock(), sps=60, owns_process=False)
        c._port_is_open = lambda *a, **k: False
        c.open = conn_mod.BeamNGConnector.open.__get__(c)
        return c

    spawned = stub(object())          # beamngpy spawned it: handle present
    spawned.open(launch=True)
    assert spawned.owns_process is True

    attached = stub(None)             # nothing spawned: no authority
    attached.open(launch=True)
    assert attached.owns_process is False
