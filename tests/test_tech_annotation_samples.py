"""Training annotation provenance and collector isolation, without a game."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from beamng_autopilot.labeling.tech_annotation import (
    LABEL_SOURCE, annotation_metadata, prepare_annotation_sample,
)
from beamng_autopilot_tech.annotations import to_label


def pair():
    rgb = np.full((4, 6, 4), 100, np.uint8)
    ann = np.zeros((4, 6, 4), np.uint8)
    ann[:, :, :3] = (128, 196, 255)
    ann[:, 2:4, :3] = (255, 196, 128)
    ann[:, :, 3] = 255
    return rgb, ann


def test_rgba_and_alternate_road_palette():
    _, ann = pair()
    lab = to_label(ann)
    assert np.all(lab[:, :2] == 1)
    assert np.all(lab[:, 2:4] == 2)


@pytest.mark.parametrize("ann", [None, np.zeros((2, 3)),
    np.zeros((0, 3, 3), np.uint8), np.zeros((2, 3, 3), np.float32)])
def test_invalid_annotation_fails_without_pseudo_labels(ann):
    with pytest.raises(ValueError):
        prepare_annotation_sample(pair()[0], ann, width=3, height=2)


def test_preserves_original_and_nearest_palette(tmp_path):
    rgb, ann = pair()
    sample, stats = prepare_annotation_sample(rgb, ann, width=3, height=2)
    np.testing.assert_array_equal(sample["annotation_raw"], ann)
    np.testing.assert_array_equal(sample["label"], [[1, 2, 1], [1, 2, 1]])
    assert sample["colour"].shape == (2, 3, 3)
    assert stats["line_pixels"] == 2
    assert not stats["needs_line_review"]
    assert annotation_metadata()["annotation_review_required"] is True
    np.savez_compressed(tmp_path / "sample.npz", **sample)
    with np.load(tmp_path / "sample.npz", allow_pickle=False) as saved:
        assert saved["label_source"].item() == LABEL_SOURCE
        np.testing.assert_array_equal(saved["annotation_raw"], ann)


def test_missing_lines_are_flagged_not_fabricated():
    rgb, ann = pair()
    ann[:, :, :3] = (12, 34, 56)
    sample, stats = prepare_annotation_sample(rgb, ann, width=3, height=2)
    assert not sample["label"].any()
    assert stats["needs_line_review"]
    assert stats["background_or_unmapped_pixels"] == 6


def test_mismatched_rgb_annotation_rejected():
    rgb, ann = pair()
    with pytest.raises(ValueError, match="matching"):
        prepare_annotation_sample(rgb[:2], ann, width=3, height=2)


@pytest.mark.parametrize("missing", [False, True])
def test_collector_records_annotation_and_cleans_up(tmp_path, monkeypatch, missing):
    from scripts import m5_collect_seg as collector
    import beamngpy.sensors
    events = []
    class AI:
        def set_mode(self, mode):
            events.append(mode)
        def set_speed(self, *args, **kwargs):
            pass
        def drive_in_lane(self, on):
            events.append(("drive_in_lane", on))
    class Connector:
        def __init__(self, *args, **kwargs):
            self.io_lock = threading.RLock()
            self.bng = SimpleNamespace(
                scenario=SimpleNamespace(
                    get_current=lambda: SimpleNamespace(level="italy")))
            self.map_name = "italy"
            self.vehicle = SimpleNamespace(ai=AI())
        def open(self, **kwargs):
            pass
        def attach_vehicle(self, **kwargs):
            pass
        def get_state(self):
            return SimpleNamespace(pos=np.zeros(3), heading=0.)
        def close(self):
            events.append("closed")
    class Camera:
        def __init__(self, *args, **kwargs):
            assert kwargs["is_render_annotations"] is True
            assert kwargs["is_render_colours"] is True
        def poll(self):
            rgb, ann = pair()
            return {"colour": rgb, "annotation": None if missing else ann}
        def remove(self):
            events.append("removed")
    monkeypatch.setattr(collector, "BeamNGConnector", Connector)
    monkeypatch.setattr(beamngpy.sensors, "Camera", Camera)
    monkeypatch.setattr(collector.config, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(collector.sys, "argv", ["collect", "--runtime", "tech",
        "--frames", "1", "--run", "test", "--rate", "100000", "--no-step"])
    if missing:
        with pytest.raises(ValueError, match="missing"):
            collector.main()
    else:
        collector.main()
    assert events[-3:] == ["disabled", "removed", "closed"]
    output = tmp_path / "m5_seg" / "run_test"
    meta = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    assert meta["label_source"] == LABEL_SOURCE
    assert meta["label_usage"] == "training_evaluation_only"
    assert meta["drive_in_lane"] is True
    assert meta["warmup_s"] == 0.0
    assert meta["min_dist_m"] == 0.0
    if not missing:
        assert meta["frames"][0]["road_id"] == ""
    assert len(meta["frames"]) == (0 if missing else 1)
    if not missing:
        with np.load(output / "frame_00000.npz") as d:
            assert d["label_source"].item() == LABEL_SOURCE
            assert "annotation_raw" in d.files
    # Collision must fail before connecting or touching the vehicle.
    events.clear()
    with pytest.raises(FileExistsError):
        collector.main()
    assert events == []


def test_session_map_name_reads_live_session():
    """The collected map identity must come from the running session."""
    from scripts import m5_collect_seg as collector
    bng = SimpleNamespace(scenario=SimpleNamespace(
        get_current=lambda: SimpleNamespace(level="east_coast_usa")))
    assert collector.session_map_name(bng, "italy") == (
        "east_coast_usa", "session.get_current().level")


def test_session_map_name_falls_back_when_session_is_unavailable():
    from scripts import m5_collect_seg as collector

    def boom():
        raise RuntimeError("no scenario loaded")

    bng = SimpleNamespace(scenario=SimpleNamespace(get_current=boom))
    assert collector.session_map_name(bng, "italy") == (
        "italy", "argument-fallback")
    assert collector.session_map_name(SimpleNamespace(), "west_coast_usa") == (
        "west_coast_usa", "argument-fallback")


def test_session_map_name_falls_back_on_empty_level():
    from scripts import m5_collect_seg as collector
    bng = SimpleNamespace(scenario=SimpleNamespace(
        get_current=lambda: SimpleNamespace(level="")))
    assert collector.session_map_name(bng, "utah") == (
        "utah", "argument-fallback")


def test_warmup_steps_sim_time_and_reports_movement():
    from scripts import m5_collect_seg as collector

    class Conn:
        def __init__(self):
            self.pos = np.zeros(3)
            self.steps = []

        def step(self, n):
            self.steps.append(n)
            self.pos[0] += 8.0 * n / 60.0

        def get_state(self):
            return SimpleNamespace(pos=self.pos.copy(), heading=0.0)

    conn = Conn()
    _, moved = collector._warmup(conn, 1.0, no_step=False)
    assert conn.steps == [60]
    assert moved == pytest.approx(8.0, rel=1e-3)


def test_warmup_zero_is_a_noop():
    from scripts import m5_collect_seg as collector

    class Conn:
        def step(self, n):
            raise AssertionError("zero warmup must not step")

    assert collector._warmup(Conn(), 0.0, no_step=False) == (0.0, 0.0)


def test_min_dist_gate_keeps_first_and_far_frames():
    from scripts import m5_collect_seg as collector
    assert collector._moved_far_enough(None, (0.0, 0.0), 8.0)
    assert not collector._moved_far_enough((0.0, 0.0), (3.0, 4.0), 8.0)
    assert collector._moved_far_enough((0.0, 0.0), (6.0, 8.0), 8.0)
    assert collector._moved_far_enough((0.0, 0.0), (0.1, 0.0), 0.0)


def test_road_id_at_uses_nearest_node():
    from scripts import m5_collect_seg as collector
    roadnet = SimpleNamespace(
        nodes=np.array([[0.0, 0.0], [10.0, 0.0]]),
        node_roads=["road1", "road2"])
    assert collector._road_id_at(roadnet, (9.0, 0.0)) == "road2"
    assert collector._road_id_at(roadnet, (1.0, 0.0)) == "road1"
    assert collector._road_id_at(None, (0.0, 0.0)) == ""


def test_pose_probe_accepts_right_lane_and_rejects_no_line():
    from scripts import m5_collect_seg as collector

    class Cam:
        def __init__(self, ann):
            self.ann = ann

        def poll(self):
            return {"colour": np.full((4, 6, 4), 100, np.uint8),
                    "annotation": self.ann}

    class Conn:
        io_lock = threading.RLock()

        def step(self, n):
            pass

        def get_state(self):
            return SimpleNamespace(pos=np.zeros(3), heading=0.0)

    good_ann = np.zeros((4, 6, 4), np.uint8)
    good_ann[:, 2:6, :3] = (128, 196, 255)   # road right of the line
    good_ann[:, 1:2, :3] = (255, 196, 128)   # centre line left of image centre
    good_ann[:, :, 3] = 255
    good = Cam(good_ann)
    probe = collector._pose_probe(Conn(), good, None, no_step=True)
    assert probe["ok"] is True
    assert probe["line_px"] > 0
    assert 0.2 < probe["road_frac"] < 0.8
    assert collector.PROBE_LINE_MIN_X <= probe["line_x"] < collector.PROBE_LINE_MAX_X

    _rgb, bad = pair()
    bad[:, :, :3] = (12, 34, 56)
    probe = collector._pose_probe(Conn(), Cam(bad), None, no_step=True)
    assert probe["ok"] is False
    assert probe["line_px"] == 0
    assert probe["road_frac"] == 0.0


def test_pose_probe_no_line_fallback_is_opt_in():
    from scripts import m5_collect_seg as collector

    class Cam:
        def poll(self):
            ann = np.zeros((4, 6, 4), np.uint8)
            ann[:, :, :3] = (128, 196, 255)          # paved, no paint
            ann[:, :, 3] = 255
            return {"colour": np.full((4, 6, 4), 100, np.uint8),
                    "annotation": ann}

    class Conn:
        io_lock = threading.RLock()

        def step(self, n):
            pass

        def get_state(self):
            return SimpleNamespace(pos=np.zeros(3), heading=0.0)

    assert collector._pose_probe(
        Conn(), Cam(), None, no_step=True)["ok"] is False
    probe = collector._pose_probe(
        Conn(), Cam(), None, no_step=True, allow_no_line=True)
    assert probe["ok"] is True
    assert probe["line_px_all"] == 0


def test_collector_saved_count_not_attempt_count(tmp_path, monkeypatch):
    """--frames-per-seg counts saved frames; 8 m gate may skip attempts."""
    from scripts import m5_collect_seg as collector
    import beamngpy.sensors
    events = []

    class AI:
        def set_mode(self, mode):
            events.append(mode)

        def set_speed(self, *args, **kwargs):
            pass

        def drive_in_lane(self, on):
            events.append(("drive_in_lane", on))

    class Connector:
        def __init__(self, *args, **kwargs):
            self.io_lock = threading.RLock()
            self.bng = SimpleNamespace(scenario=SimpleNamespace(
                get_current=lambda: SimpleNamespace(level="italy")))
            self.map_name = "italy"
            self.vehicle = SimpleNamespace(ai=AI())
            self.pos = np.zeros(3)

        def open(self, **kwargs):
            pass

        def attach_vehicle(self, **kwargs):
            pass

        def step(self, n):
            self.pos[0] += 4.0      # 8 m gate needs two attempts per frame

        def get_state(self):
            return SimpleNamespace(pos=self.pos.copy(), heading=0.0)

        def close(self):
            events.append("closed")

    class Camera:
        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            rgb, ann = pair()
            return {"colour": rgb, "annotation": ann}

        def remove(self):
            events.append("removed")

    monkeypatch.setattr(collector, "BeamNGConnector", Connector)
    monkeypatch.setattr(beamngpy.sensors, "Camera", Camera)
    monkeypatch.setattr(collector.config, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(collector.sys, "argv", [
        "collect", "--runtime", "tech", "--frames", "2",
        "--frames-per-seg", "2", "--max-attempt-factor", "4",
        "--min-dist-m", "8", "--run", "saved_count", "--rate", "100000"])
    collector.main()
    meta = json.loads((tmp_path / "m5_seg" / "run_saved_count" / "meta.json")
                      .read_text(encoding="utf-8"))
    assert len(meta["frames"]) == 2
    assert meta["segment_attempts"] == [
        {"seg": 0, "saved": 2, "attempts": 3}]
    assert meta["frames"][0]["pos"][0] == pytest.approx(4.0)
    assert meta["frames"][1]["pos"][0] == pytest.approx(12.0)


def test_collector_stall_break_ends_stuck_segment(tmp_path, monkeypatch):
    """A stuck car must not burn the whole max-attempt budget."""
    from scripts import m5_collect_seg as collector
    import beamngpy.sensors
    events = []

    class AI:
        def set_mode(self, mode):
            events.append(mode)

        def set_speed(self, *args, **kwargs):
            pass

        def drive_in_lane(self, on):
            pass

    class Connector:
        def __init__(self, *args, **kwargs):
            self.io_lock = threading.RLock()
            self.bng = SimpleNamespace(scenario=SimpleNamespace(
                get_current=lambda: SimpleNamespace(level="italy")))
            self.map_name = "italy"
            self.vehicle = SimpleNamespace(ai=AI())
            self.pos = np.zeros(3)

        def open(self, **kwargs):
            pass

        def attach_vehicle(self, **kwargs):
            pass

        def step(self, n):
            self.pos[0] += 1.0      # 1 m/attempt: only one frame passes 8 m

        def get_state(self):
            return SimpleNamespace(pos=self.pos.copy(), heading=0.0)

        def close(self):
            events.append("closed")

    class Camera:
        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            rgb, ann = pair()
            return {"colour": rgb, "annotation": ann}

        def remove(self):
            events.append("removed")

    monkeypatch.setattr(collector, "BeamNGConnector", Connector)
    monkeypatch.setattr(beamngpy.sensors, "Camera", Camera)
    monkeypatch.setattr(collector.config, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(collector.sys, "argv", [
        "collect", "--runtime", "tech", "--frames", "3",
        "--frames-per-seg", "3", "--max-attempt-factor", "4",
        "--stall-attempts", "3", "--min-dist-m", "8",
        "--run", "stall", "--rate", "100000"])
    collector.main()
    meta = json.loads((tmp_path / "m5_seg" / "run_stall" / "meta.json")
                      .read_text(encoding="utf-8"))
    assert len(meta["frames"]) == 1
    assert meta["segment_attempts"] == [
        {"seg": 0, "saved": 1, "attempts": 4}]


def test_collector_probe_skips_bad_segment(tmp_path, monkeypatch):
    """A node with no paved/lane surface must not write frames."""
    from scripts import m5_collect_seg as collector
    import beamngpy.sensors
    events = []

    class AI:
        def set_mode(self, mode):
            events.append(mode)

        def set_speed(self, *args, **kwargs):
            pass

        def drive_in_lane(self, on):
            events.append(("drive_in_lane", on))

    class Connector:
        def __init__(self, *args, **kwargs):
            self.io_lock = threading.RLock()
            self.bng = SimpleNamespace(scenario=SimpleNamespace(
                get_current=lambda: SimpleNamespace(level="west_coast_usa")))
            self.map_name = "west_coast_usa"
            self.vehicle = SimpleNamespace(ai=AI())

        def open(self, **kwargs):
            pass

        def attach_vehicle(self, **kwargs):
            pass

        def get_state(self):
            return SimpleNamespace(pos=np.zeros(3), heading=0.0)

        def close(self):
            events.append("closed")

    class Camera:
        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            _rgb, ann = pair()
            ann[:, :, :3] = (12, 34, 56)
            return {"colour": np.full((4, 6, 4), 100, np.uint8),
                    "annotation": ann}

        def remove(self):
            events.append("removed")

    monkeypatch.setattr(collector, "BeamNGConnector", Connector)
    monkeypatch.setattr(beamngpy.sensors, "Camera", Camera)
    monkeypatch.setattr(collector.config, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(collector.sys, "argv", [
        "collect", "--runtime", "tech", "--frames", "2",
        "--probe-tries", "2", "--run", "probe_bad", "--rate", "100000",
        "--no-step"])
    collector.main()
    output = tmp_path / "m5_seg" / "run_probe_bad"
    meta = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    assert meta["frames"] == []
    assert meta["segment_probes"] == [
        {"seg": 0, "try": 0, "ok": False, "road_frac": 0.0, "line_px": 0,
         "line_px_all": 0, "line_x": None},
        {"seg": 0, "try": 1, "ok": False, "road_frac": 0.0, "line_px": 0,
         "line_px_all": 0, "line_x": None},
    ]
    assert meta["segment_starts"] == [None]
    assert events[-3:] == ["disabled", "removed", "closed"]
