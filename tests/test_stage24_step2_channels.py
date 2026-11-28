# -*- coding: utf-8 -*-
"""阶段 24 STEP2：两条只读取证通道（``--track-trace-out`` / ``--pair-mask-out``）。

预注册 ``T16_STAGE24_STEP2_PREREG_20261128.md`` §2 / §3。本文件钉四件事：

1. **默认 off 是零副作用**：不带开关时两个方法立刻返回，不建目录、不建文件。
2. **不改变任何决策**：同一个 out/verd，带与不带通道写出的遥测行逐字段相同
   （F-V 在通道层的对应断言）。
3. **记录内容完整**：`track_trace.jsonl` 含全部 tracks + `braking_ids`，
   且 `braking_ids` 与 ``verd.risk_debug`` 的 track_id 集合**完全一致**
   （复用而非重算，所以不可能与已发布的 grade 分歧）。
4. **写盘失败不致命**：目录不可写时只警告一次，不抛、不影响主循环。

变异：
- `if not _tt_dir ... return` 去掉 → 第 1 组变红（默认会写文件）。
- `_braking` 改成重新计算（比如按 vx 判断）→ 第 3 组变红。
- `out.tracks` 改成只取前 3 个 → 第 3 组的计数断言变红。
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from beamng_autopilot.fsd_drive import FSDriveSession


class _Track:
    def __init__(self, track_id, x, y, vx=0.0, vy=0.0, matches=4, lost=0,
                 category="lidar"):
        self.track_id = int(track_id)
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = float(vx), float(vy)
        self.matches, self.lost = int(matches), int(lost)
        self.category = str(category)


def _out(tracks=None, pair=None):
    """A minimal ``out`` with the fields the two channels read."""
    meta = {}
    if pair is not None:
        meta["lane_pair_debug"] = pair
    return SimpleNamespace(tracks=list(tracks or ()), meta=meta,
                           head_outputs={})


def _verd(rows=None):
    return SimpleNamespace(risk_debug=rows)


def _state(pos=(0.0, 0.0, 0.0), heading=0.0, speed=3.0):
    return SimpleNamespace(pos=np.asarray(pos, dtype=float),
                           heading=float(heading), speed=float(speed))


def _session(**args):
    """``FSDriveSession`` without running ``__init__`` (it wants a live rig)."""
    s = FSDriveSession.__new__(FSDriveSession)
    s.args = SimpleNamespace(**args)
    return s


class TestDefaultOffIsZeroSideEffect:
    def test_no_track_trace_argument_writes_nothing(self, tmp_path):
        s = _session(track_trace_out=None)
        s._write_track_trace(_out([_Track(1, 5.0, 1.0)]), _verd(),
                             _state(), 0.0)
        assert not getattr(s, "_track_trace_file", None)
        assert list(tmp_path.iterdir()) == []

    def test_no_pair_mask_argument_writes_nothing(self, tmp_path):
        s = _session(pair_mask_out=None)
        s._write_pair_mask(_out(pair={"mode": "pair", "width_m": 5.0}),
                           _state(), 1, 0.0)
        assert list(tmp_path.iterdir()) == []

    def test_absent_arguments_do_not_raise(self, tmp_path):
        """``args`` may be None on a bare session; getattr(None, ...) is
        the documented guard."""
        s = _session()
        s.args = None
        s._write_track_trace(_out(), _verd(), _state(), 0.0)
        s._write_pair_mask(_out(), _state(), 1, 0.0)


class TestNothingIsWrittenBackIntoTheDecision:
    """F-V at the channel layer: the objects are inspected, not mutated."""

    def test_the_out_and_verdict_are_unchanged(self, tmp_path):
        tracks = [_Track(1, 5.0, 1.0, vx=-1.0), _Track(2, 9.0, -4.0)]
        out = _out(tracks, pair={"mode": "pair", "width_m": 5.2})
        rows = [{"track_id": 1, "kind": "braking_obstacle"}]
        verd = _verd(rows)
        before_out = (len(out.tracks), out.meta.copy())
        before_rows = json.dumps(rows, sort_keys=True)

        s = _session(track_trace_out=str(tmp_path / "tt"),
                     pair_mask_out=str(tmp_path / "pm"))
        s._write_track_trace(out, verd, _state(), 0.0)
        s._write_pair_mask(out, _state(), 1, 0.0)

        assert len(out.tracks) == before_out[0]
        assert out.meta == before_out[1]
        assert json.dumps(rows, sort_keys=True) == before_rows

    def test_a_track_object_is_not_touched(self, tmp_path):
        tr = _Track(7, 3.0, 2.0, vx=1.5, vy=-0.5)
        snap = (tr.x, tr.y, tr.vx, tr.vy, tr.matches, tr.lost, tr.category)
        s = _session(track_trace_out=str(tmp_path / "tt"))
        s._write_track_trace(_out([tr]), _verd(), _state(), 0.0)
        assert (tr.x, tr.y, tr.vx, tr.vy, tr.matches, tr.lost,
                tr.category) == snap


class TestTheTraceRecordsEveryTrack:
    def test_all_tracks_are_written(self, tmp_path):
        tracks = [_Track(i, float(i), float(-i)) for i in range(1, 8)]
        s = _session(track_trace_out=str(tmp_path / "tt"))
        s._write_track_trace(_out(tracks), _verd(), _state(), 1.5)
        rec = self._only_record(tmp_path / "tt")

        assert len(rec["tracks"]) == 7
        assert [t["track_id"] for t in rec["tracks"]] == list(range(1, 8))
        # ``t`` is elapsed-since-t0 (the wall clock minus the caller's
        # t0), so it is NOT the t0 argument itself.
        assert rec["t"] > 0.0
        assert rec["ego_speed"] == pytest.approx(3.0)
        assert rec["pos"] == pytest.approx([0.0, 0.0, 0.0])
        for t in rec["tracks"]:
            for key in ("x", "y", "vx", "vy", "matches", "lost", "category"):
                assert key in t, key

    def test_braking_ids_are_exactly_the_verdicts_ids(self, tmp_path):
        """复用而非重算：通道不可能与已发布的 grade 分歧。"""
        tracks = [_Track(i, float(i), 0.0) for i in range(1, 6)]
        rows = [{"track_id": 4}, {"track_id": 2}, {"track_id": 4}]
        s = _session(track_trace_out=str(tmp_path / "tt"))
        s._write_track_trace(_out(tracks), _verd(rows), _state(), 0.0)
        rec = self._only_record(tmp_path / "tt")
        assert rec["braking_ids"] == [2, 4], rec["braking_ids"]

    def test_no_braking_means_an_empty_id_list(self, tmp_path):
        s = _session(track_trace_out=str(tmp_path / "tt"))
        s._write_track_trace(_out([_Track(1, 1.0, 1.0)]), _verd(None),
                             _state(), 0.0)
        assert self._only_record(tmp_path / "tt")["braking_ids"] == []

    def test_several_ticks_append_one_line_each(self, tmp_path):
        s = _session(track_trace_out=str(tmp_path / "tt"))
        for i in range(3):
            s._write_track_trace(_out([_Track(i, float(i), 0.0)]), _verd(),
                                 _state(), float(i))
        lines = (tmp_path / "tt" / "track_trace.jsonl").read_text(
            encoding="utf-8").splitlines()
        assert len(lines) == 3
        # ``t`` is elapsed-since-t0, so its absolute value is the wall
        # clock minus the caller's t0.  What this test is about is one
        # appended line per call, so assert the track ids instead.
        assert [json.loads(x)["tracks"][0]["track_id"] for x in lines] \
            == [0, 1, 2]

    @staticmethod
    def _only_record(d):
        text = (d / "track_trace.jsonl").read_text(encoding="utf-8")
        return json.loads(text.strip())


class TestThePairMaskOnlyTakesWidePairs:
    def test_a_narrow_pair_is_skipped(self, tmp_path):
        s = _session(pair_mask_out=str(tmp_path / "pm"))
        s._write_pair_mask(_out(pair={"mode": "pair", "width_m": 3.5}),
                           _state(), 1, 0.0)
        assert not (tmp_path / "pm").exists()

    def test_a_non_pair_mode_is_skipped(self, tmp_path):
        s = _session(pair_mask_out=str(tmp_path / "pm"))
        for mode in ("centre_line_own_lane", "none", None):
            s._write_pair_mask(_out(pair={"mode": mode, "width_m": 5.0}),
                               _state(), 1, 0.0)
        assert not (tmp_path / "pm").exists()

    def test_a_wide_pair_is_written(self, tmp_path):
        pair = {"mode": "pair", "width_m": 5.2, "center0": -0.86,
                "cands": [{"med_lat": 1.63, "color": "yellow"},
                          {"med_lat": -3.34, "color": "white"}]}
        s = _session(pair_mask_out=str(tmp_path / "pm"))
        s._write_pair_mask(_out(pair=pair), _state(), 7, 2.0)
        files = sorted(os.listdir(tmp_path / "pm"))
        assert "000007_pair.json" in files
        rec = json.loads((tmp_path / "pm" / "000007_pair.json").read_text(
            encoding="utf-8"))
        assert rec["pair"]["width_m"] == pytest.approx(5.2)
        assert rec["pair"]["center0"] == pytest.approx(-0.86)
        assert len(rec["pair"]["cands"]) == 2
        assert rec["ticks"] == 7


class TestAWriteFailureIsNotFatal:
    def test_an_unwritable_directory_only_warns(self, tmp_path, caplog):
        import beamng_autopilot.fsd_drive as fd
        # A regular FILE where a directory is expected: makedirs raises.
        # Both channels get their own blocker and their warn-once flags are
        # cleared so a previous test cannot suppress the message.
        fd.__dict__.pop("_TRACK_TRACE_WARNED", None)
        fd.__dict__.pop("_PAIR_MASK_WARNED", None)
        try:
            tt_blocker = tmp_path / "tt_blocker"
            tt_blocker.write_text("x", encoding="utf-8")
            pm_blocker = tmp_path / "pm_blocker"
            pm_blocker.write_text("x", encoding="utf-8")
            s = _session(track_trace_out=str(tt_blocker),
                         pair_mask_out=str(pm_blocker))
            s._write_track_trace(_out([_Track(1, 1.0, 1.0)]), _verd(),
                                 _state(), 0.0)   # must not raise
            s._write_pair_mask(_out(pair={"mode": "pair", "width_m": 5.0}),
                               _state(), 1, 0.0)  # must not raise
            msgs = " ".join(r.getMessage() for r in caplog.records)
            assert "track trace write failed" in msgs
            assert "pair mask write failed" in msgs
        finally:
            fd.__dict__.pop("_TRACK_TRACE_WARNED", None)
            fd.__dict__.pop("_PAIR_MASK_WARNED", None)

    def test_the_warning_is_printed_once(self, tmp_path, caplog):
        import beamng_autopilot.fsd_drive as fd
        fd.__dict__.pop("_TRACK_TRACE_WARNED", None)
        try:
            blocker = tmp_path / "blocker"
            blocker.write_text("x", encoding="utf-8")
            s = _session(track_trace_out=str(blocker))
            for _ in range(3):
                s._write_track_trace(_out(), _verd(), _state(), 0.0)
            msgs = [r for r in caplog.records
                    if "track trace write failed" in r.getMessage()]
            assert len(msgs) == 1
        finally:
            fd.__dict__.pop("_TRACK_TRACE_WARNED", None)
