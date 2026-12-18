"""`FSDriveSession._prewarm_and_place`: offline placement orchestration.

The drive pipeline test stubs this method out, so these cases exercise the
real loop with a fake connector/stack: centring, the unplaced abort, the
collection-mode escape hatch, the wall-clock deadline, and the two
read-only probe outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from beamng_autopilot import fsd_drive as fd


class FakeConn:
    def __init__(self, pos=(10.0, 20.0, 0.5), heading=0.0):
        self.state = SimpleNamespace(
            pos=np.asarray(pos, dtype=float), heading=float(heading))
        self.commands = []
        self.teleports = []
        self.steps = []

    def get_state(self):
        return self.state

    def control(self, **controls):
        self.commands.append(dict(controls))

    def safe_teleport(self, x, y, *, heading_deg):
        self.teleports.append((float(x), float(y), float(heading_deg)))

    def step(self, steps):
        self.steps.append(int(steps))


class FakeStack:
    def __init__(self, out):
        self.out = out
        self.ticks = 0
        self.resets = 0

    def tick(self, *, st, route_ref):
        self.ticks += 1
        return self.out

    def reset_temporal(self):
        self.resets += 1


def _out(frame=None, *, object_head=True):
    return SimpleNamespace(
        frame=frame, cam=None, meta={"object_head": object_head},
        head_outputs={}, lane_paired=False, lane_left=None,
        lane_right=None, lane_ref=None)


def _session(**args):
    values = dict(strict=False, lane_mode="map", allow_unplaced=False,
                  pairing_probe_out=None, pairing_probe_frames_dir=None)
    values.update(args)
    return fd.FSDriveSession(SimpleNamespace(**values))


def _route():
    return np.asarray([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0],
                       [15.0, 0.0], [20.0, 0.0]], dtype=float)


def _run(monkeypatch, session, conn, stack, *, wall_hit=None):
    monkeypatch.setattr(fd, "PLACEMENT_SKIP_TICKS", 0)
    return session._prewarm_and_place(
        conn, stack, _route(), 1, wall_hit=wall_hit)


def test_centred_pose_releases_brake_and_reports_placed(monkeypatch):
    conn = FakeConn()
    out = _out(frame=np.zeros((8, 8, 3), dtype=np.uint8))
    stack = FakeStack(out)
    monkeypatch.setattr(fd, "_sensor_lane_is_centered", lambda *a, **k: True)

    session = _session()
    tick, placed, code = _run(monkeypatch, session, conn, stack)

    assert (tick, placed, code) == (out, True, 0)
    # The map-mode fixture has no vehicle VM. Unconfirmed must stay
    # distinct from a healthy heartbeat with no intervention.
    assert [b["phase"] for b in session._vehicle_beats] == ["placement", "placed"]
    assert all(not b["confirmed"] and b["was_engaged"] is None for b in session._vehicle_beats)
    assert conn.commands[-1]["brake"] == 0.0
    assert conn.commands[-1]["parkingbrake"] == 0.0
    assert conn.steps == [3]
    assert stack.ticks == 1


def test_unplaced_aborts_after_hold_in_map_mode(monkeypatch):
    conn = FakeConn()
    stack = FakeStack(_out(frame=np.zeros((4, 4, 3), dtype=np.uint8)))
    monkeypatch.setattr(fd, "_sensor_lane_is_centered", lambda *a, **k: False)
    monkeypatch.setattr(fd, "painted_line_lane_center", lambda *a, **k: None)
    monkeypatch.setattr(fd, "_pose_needs_alignment", lambda *a, **k: False)
    monkeypatch.setattr(fd, "PLACEMENT_HOLD_S", 0.0)
    monkeypatch.setattr(fd, "PLACEMENT_GRACE_S", 0.0)

    tick, placed, code = _run(monkeypatch, _session(), conn, stack)

    assert placed is False and code == 2
    assert conn.commands[-1]["brake"] == 1.0
    assert conn.steps == [3]


def test_allow_unplaced_returns_success_code(monkeypatch):
    conn = FakeConn()
    stack = FakeStack(_out(frame=np.zeros((4, 4, 3), dtype=np.uint8)))
    monkeypatch.setattr(fd, "_sensor_lane_is_centered", lambda *a, **k: False)
    monkeypatch.setattr(fd, "painted_line_lane_center", lambda *a, **k: None)
    monkeypatch.setattr(fd, "_pose_needs_alignment", lambda *a, **k: False)
    monkeypatch.setattr(fd, "PLACEMENT_HOLD_S", 0.0)
    monkeypatch.setattr(fd, "PLACEMENT_GRACE_S", 0.0)

    tick, placed, code = _run(
        monkeypatch, _session(allow_unplaced=True), conn, stack)

    assert placed is False and code == 0
    assert conn.steps == []


def test_wall_clock_returns_deadline_code(monkeypatch):
    conn = FakeConn()
    stack = FakeStack(_out())

    tick, placed, code = _run(
        monkeypatch, _session(), conn, stack, wall_hit=lambda: True)

    assert tick is None and placed is False and code == 3
    assert stack.ticks == 0


def test_probe_frame_and_pairing_probe_are_written(monkeypatch, tmp_path):
    conn = FakeConn()
    out = _out(frame=np.zeros((4, 4, 3), dtype=np.uint8))
    stack = FakeStack(out)
    calls = {"n": 0}

    def centred(*_a, **_k):
        calls["n"] += 1
        return calls["n"] >= 3          # tick 3 succeeds, after two frames

    monkeypatch.setattr(fd, "_sensor_lane_is_centered", centred)
    probe_out = tmp_path / "pair.jsonl"
    frames_dir = tmp_path / "frames"
    session = _session(pairing_probe_out=str(probe_out),
                       pairing_probe_frames_dir=str(frames_dir))

    tick, placed, code = _run(monkeypatch, session, conn, stack)

    assert placed is True and code == 0
    assert (frames_dir / "frame_00001.npz").is_file()
    lines = probe_out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    rec = json.loads(lines[0])
    assert rec["src"] is None and rec["t"] >= 0.0
