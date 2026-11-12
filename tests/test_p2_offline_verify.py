# -*- coding: utf-8 -*-
"""P2 离线核实工具：相机、右线定义、场景构建与输出保护。"""
import copy
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_p2_offline_verify_test",
        str(ROOT / "scripts" / "m5_p2_offline_verify.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _camera():
    from beamng_autopilot.vision.ring import camera_ring_models
    return camera_ring_models(536, 403)["front_main"]


def _write_cam_frame(path, cam, pos=(0.0, 0.0, 100.0), heading=np.pi / 2):
    np.savez_compressed(
        path, frame=np.zeros((403, 536), np.uint8),
        pos=np.asarray(pos, float), heading=float(heading),
        cam=np.array([cam], dtype=object), t=0.0)


def _doc_built(site="S1"):
    m = _mod()
    doc = m.site_doc(site)
    scene = doc["scene"]
    edge = float(doc["capture"]["edge_margin_m"])
    lat_left, lat_right = m.C.right_lane_lats(
        float(scene["half_width_m"]), edge_margin_m=edge)
    lines = []
    for role, lat in (("left", lat_left), ("right", lat_right)):
        nodes = m.C._line_nodes(scene, float(lat))
        lines.append({
            "id": f"m5_line_{role}", "role": role,
            "material": "line_yellow_double", "width_m": 0.225,
            "lateral_m": float(lat), "render_priority": 30,
            "drivability": 1, "nodes": nodes,
            "truth_points": m.C._line_truth(nodes, role),
        })
    return doc, {"scene": site, "lines": lines}


def _scene_loaded(tmp_path, *, frames=27):
    m = _mod()
    doc, built = _doc_built()
    scene = doc["scene"]
    mid = np.asarray(scene["mid"], float)
    d = m._unit(np.asarray(scene["dir"], float)[:2])
    yaw0 = np.degrees(np.arctan2(float(d[1]), float(d[0])))
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    paths = []
    for i in range(frames):
        p = frame_dir / f"frame_{i:05d}.npz"
        _write_cam_frame(
            p, _camera(), pos=mid + np.array([d[0], d[1], 0.0]) * (4 + i),
            heading=np.radians(yaw0))
        paths.append(p)
    env = {
        "tod_requested": "12:00", "weather_requested": None,
        "tod_after": "11:59:59", "weather_after": None,
        "weather_readback": None, "weather_readback_error": None,
        "tod_matches": True, "weather_matches": True, "valid": True,
    }
    files = [{"file": p.name, "sha256": hashlib.sha256(
        p.read_bytes()).hexdigest()} for p in paths]
    return {
        "site_json": doc,
        "cap": {"site": "S1", "cell": "noon_clear", "split": "train",
                "tod": "12:00", "weather_preset": None, "env": env},
        "manifest": {"site": "S1", "cell": "noon_clear", "split": "train",
                     "tod": "12:00", "weather_preset": None,
                     "edge_margin_m": 0.8},
        "result": {"status": "EVIDENCE_READY", "environment": env},
        "probe": {"kinematic": {
            "saved": frames, "stations": 27, "step_m": 1.0,
            "span_m": 30.0, "lateral_jitter_m": 0.25,
            "yaw_jitter_deg": 2.0, "files": files}},
        "frames": paths,
        "frames_dir": frame_dir,
        "attempt": "attempt_test",
        "built": built,
    }


def _status(checks):
    return {c["id"]: c["status"] for c in checks}


def test_targets_are_frozen_matrix():
    m = _mod()
    targets = m._targets(SimpleNamespace(
        all=True, site=None, cell=None))
    assert len(targets) == 40
    assert ("S1", "noon_clear") in targets
    assert ("P", "noon_clear") in targets
    assert ("P", "night_clear") in targets
    assert ("P", "dawn_clear") not in targets
    with pytest.raises(SystemExit):
        m._targets(SimpleNamespace(all=False, site=None, cell="noon_clear"))


def test_guard_refuses_pool_and_capture(tmp_path):
    m = _mod()
    with pytest.raises(SystemExit):
        m._guard_out(m.X.POOL_DIR / "x.json")
    with pytest.raises(SystemExit):
        m._guard_out(m.X.CAP_DIR / "S1" / "x.json")
    assert m._guard_out(tmp_path / "x.json") == (tmp_path / "x.json").resolve()


def test_cell_status_requires_all_required_checks():
    m = _mod()
    passing = [{"id": cid, "status": "PASS"} for cid in m.REQUIRED]
    with_r5 = passing + [{"id": "R-5", "status": "UNKNOWN"}]
    assert m.cell_status(with_r5) == "PASS"
    failing = copy.deepcopy(with_r5)
    failing[0]["status"] = "FAIL"
    assert m.cell_status(failing) == "FAIL"
    assert m.cell_status(passing[:-1]) == "UNKNOWN"


def test_camera_roundtrip_skips_behind_points(tmp_path):
    m = _mod()
    fp = tmp_path / "frame_00000.npz"
    _write_cam_frame(fp, _camera())
    built = {"lines": [{"role": "left", "truth_points": [
        {"world": [0.0, 10.0, 100.0]},
        {"world": [0.0, -5.0, 100.0]},
    ]}]}
    checks = m.check_camera({"frames": [fp], "built": built})
    st = _status(checks)
    for cid in (f"CAM-{i}" for i in range(1, 8)):
        assert st[cid] == "PASS", (cid, checks)
    cam_check = next(c for c in checks if c["id"] == "CAM-6")
    assert cam_check["values"]["behind_points"] == 1
    assert cam_check["values"]["projectable_points"] == 1


def test_camera_identity_mismatch_fails(tmp_path):
    m = _mod()
    fp = tmp_path / "frame_00000.npz"
    _write_cam_frame(fp, dataclasses.replace(_camera(), fov_deg=60.0))
    checks = m.check_camera({"frames": [fp], "built": {"lines": []}})
    st = _status(checks)
    assert st["CAM-2"] == "FAIL"
    # CAM-6/7 没有真值点可投影，不能记 PASS
    assert st["CAM-6"] == "FAIL"
    assert st["CAM-7"] == "FAIL"


def test_right_lateral_identity_and_material_report():
    m = _mod()
    doc, built = _doc_built()
    checks = m.check_right({"site_json": doc, "built": built})
    st = _status(checks)
    for cid in ("R-1", "R-2", "R-3", "R-4"):
        assert st[cid] == "PASS", (cid, checks)
    assert st["R-5"] == "UNKNOWN"
    r4 = next(c for c in checks if c["id"] == "R-4")
    assert r4["values"]["attributes"]["left"]["material"] == \
        r4["values"]["attributes"]["right"]["material"]
    assert r4["values"]["same_render_priority"] is True


def test_right_missing_width_or_material_fails():
    m = _mod()
    doc, built = _doc_built()
    for key in ("width_m", "material"):
        broken = copy.deepcopy(built)
        for line in broken["lines"]:
            line.pop(key, None)
        checks = m.check_right({"site_json": doc, "built": broken})
        assert _status(checks)["R-4"] == "FAIL", key


def test_right_wrong_lateral_fails():
    m = _mod()
    doc, built = _doc_built()
    broken = copy.deepcopy(built)
    broken["lines"][0]["lateral_m"] += 0.5
    checks = m.check_right({"site_json": doc, "built": broken})
    assert _status(checks)["R-2"] == "FAIL"


def test_scene_accepts_string_road_id_and_exact_generation(tmp_path):
    m = _mod()
    loaded = _scene_loaded(tmp_path)
    checks = m.check_scene(loaded, "S1", "noon_clear")
    st = _status(checks)
    for cid in ("S-1", "S-2", "S-3", "S-3-flat", "S-4", "S-5", "S-6"):
        assert st[cid] == "PASS", (cid, checks)


def test_scene_detects_frame_hash_mismatch(tmp_path):
    m = _mod()
    loaded = _scene_loaded(tmp_path)
    loaded["frames"][0].write_bytes(b"tampered")
    checks = m.check_scene(loaded, "S1", "noon_clear")
    assert _status(checks)["S-4"] == "FAIL"


def test_scene_detects_weather_preset_mismatch(tmp_path):
    m = _mod()
    loaded = _scene_loaded(tmp_path)
    loaded["manifest"]["weather_preset"] = "rainy"
    checks = m.check_scene(loaded, "S1", "noon_clear")
    assert _status(checks)["S-6"] == "FAIL"


def test_scene_detects_yaw_out_of_frozen_bound(tmp_path):
    m = _mod()
    loaded = _scene_loaded(tmp_path)
    fp = loaded["frames"][0]
    with np.load(fp, allow_pickle=True) as z:
        pos, heading, cam, t = z["pos"], float(z["heading"]), z["cam"][0], z["t"]
    _write_cam_frame(fp, cam, pos=pos, heading=heading + np.radians(2.1))
    # 重写后 hash 也失效；只断言 S-5，S-4 的失败不影响本判据。
    checks = m.check_scene(loaded, "S1", "noon_clear")
    assert _status(checks)["S-5"] == "FAIL"


def test_scene_rejects_wrong_edge_margin(tmp_path):
    m = _mod()
    loaded = _scene_loaded(tmp_path)
    loaded["site_json"]["capture"]["edge_margin_m"] = 1.0
    checks = m.check_scene(loaded, "S1", "noon_clear")
    assert _status(checks)["S-1"] == "FAIL"


def test_json_safe_converts_nonfinite_and_numpy():
    m = _mod()
    assert m._json_safe(float("inf")) is None
    assert m._json_safe(np.float64(np.nan)) is None
    assert m._json_safe(np.bool_(True)) is True
    assert m._json_safe({"x": np.int64(2)}) == {"x": 2}
