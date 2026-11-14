# -*- coding: utf-8 -*-
"""独立标定 live：姿态生成、roll 视角往返、合成多视角拟合、路径保护。"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _probe():
    spec = importlib.util.spec_from_file_location(
        "m5_pairing_probe_cal_test",
        str(ROOT / "scripts" / "m5_pairing_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fitmod():
    spec = importlib.util.spec_from_file_location(
        "m5_calibration_multiview_fit_test",
        str(ROOT / "scripts" / "m5_calibration_multiview_fit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_calibration_poses_unique_and_expected():
    p = _probe()
    poses = p.calibration_poses((10.0, 14.0, 18.0, 26.0),
                                (-2.0, 0.0, 2.0), (-6.0, 0.0, 6.0))
    assert len(poses) == 12
    keys = {(x["station_m"], x["lateral_m"], x["yaw_deg"]) for x in poses}
    assert len(keys) == 12
    assert (18.0, 0.0, 0.0) in keys
    assert (18.0, 2.0, 6.0) in keys


def _rec(role="front_main", heading=0.0):
    from beamng_autopilot.vision.ring import CALIBRATION_RING, CAMERA_RING
    mount = next(m for m in CAMERA_RING + CALIBRATION_RING
                 if m.role == role)
    return {
        "role": role, "pos": np.zeros(3), "heading": heading,
        "mount_offset": np.asarray(mount.offset, float),
        "mount_fwd": np.asarray(mount.fwd_local, float),
        "mount_up": np.asarray(mount.up_local, float),
        "fov_deg": float(mount.fov_deg),
    }


def test_calibration_ring_is_not_the_production_ring():
    from beamng_autopilot.vision.ring import CALIBRATION_RING, CAMERA_RING
    assert {m.role for m in CALIBRATION_RING}.isdisjoint(
        {m.role for m in CAMERA_RING})
    assert {m.role for m in CALIBRATION_RING} == {
        "cal_high", "cal_low", "cal_roll"}


def test_stage2_mounts_encode_height_pitch_and_roll():
    from beamng_autopilot.vision.ring import CALIBRATION_RING
    by_role = {m.role: m for m in CALIBRATION_RING}
    high = by_role["cal_high"]
    low = by_role["cal_low"]
    roll = by_role["cal_roll"]
    assert high.offset[2] == pytest.approx(2.2)
    assert high.fwd_local[2] < 0.0          # pitched down
    assert low.offset[1] == pytest.approx(2.6)   # ahead of the bumper
    assert low.offset[2] == pytest.approx(0.8)
    assert low.fwd_local[2] < 0.0           # pitched down
    assert low.up_local == pytest.approx([0.0, 0.0, 1.0])
    assert abs(float(roll.up_local[0])) > 0.1  # rolled basis, not level
    assert float(np.linalg.norm(roll.up_local)) == pytest.approx(1.0)


def test_rolled_calibration_mount_projection_roundtrip():
    f = _fitmod()
    rec = _rec("cal_roll")
    view = f.declared_view(rec)
    params = {"fx_cal_roll": view["fx"], "cx_cal_roll": view["cx"]}
    pts = np.array([[10.0, 2.0, 0.0], [20.0, -2.0, 0.0]])
    u, v, ok = f.project(rec, view, params, pts)
    assert ok.all()
    world = f.back_project(rec, view, params, np.column_stack([u, v]), 0.0)
    assert np.isfinite(world).all()
    assert np.allclose(world[:, 2], 0.0, atol=1e-9)
    assert np.allclose(world[:, 0], pts[:, 0], atol=1e-6)
    assert np.allclose(world[:, 1], pts[:, 1], atol=1e-6)


def test_role_fx_accepts_calibration_roles():
    f = _fitmod()
    expected = (403.0 / 2.0) / np.tan(np.deg2rad(65.0) / 2.0)
    assert f._role_fx("cal_high") == pytest.approx(expected)
    assert f._role_fx("cal_low") == pytest.approx(expected)
    assert f._role_fx("cal_roll") == pytest.approx(expected)
    with pytest.raises(KeyError):
        f._role_fx("not_a_camera")


def test_rolled_view_projection_roundtrip():
    f = _fitmod()
    rec = _rec("front_main")
    view = f.declared_view(rec)
    params = {"fx_front_main": view["fx"], "cx_front_main": view["cx"],
              "roll_off_front_main": 90.0}
    pts = np.array([[10.0, 2.0, 0.0], [20.0, -2.0, 0.0]])
    u, v, ok = f.project(rec, view, params, pts)
    assert ok.all()
    world = f.back_project(rec, view, params, np.column_stack([u, v]), 0.0)
    assert np.isfinite(world).all()
    assert np.allclose(world[:, 2], 0.0, atol=1e-9)
    assert np.allclose(world[:, 0], pts[:, 0], atol=1e-6)
    assert np.allclose(world[:, 1], pts[:, 1], atol=1e-6)


def test_predicted_target_bbox_uses_fitted_intrinsics():
    f = _fitmod()
    rec = _rec("front_main")
    view = f.declared_view(rec)
    corners = np.array([
        [10.0, -1.6, 0.0], [10.0, 1.6, 0.0],
        [10.0, -1.6, 2.6], [10.0, 1.6, 2.6],
        [10.2, -1.6, 0.0], [10.2, 1.6, 0.0],
        [10.2, -1.6, 2.6], [10.2, 1.6, 2.6],
    ])
    base = f._predicted_target_bbox(rec, view, {}, corners)
    wide = f._predicted_target_bbox(
        rec, view, {"fx_front_main": view["fx"] * 1.2,
                    "cx_front_main": view["cx"]}, corners)
    assert wide[1] - wide[0] > 1.15 * (base[1] - base[0])
    shifted = f._predicted_target_bbox(
        rec, view, {"fx_front_main": view["fx"],
                    "cx_front_main": view["cx"] + 10.0}, corners)
    assert shifted[0] - base[0] == pytest.approx(10.0, abs=1e-6)


def _synthetic_sample(role, lat, fx, cx, ground_z=0.0, camera_dx=0.0):
    f = _fitmod()
    rec = _rec(role)
    view = f.declared_view(rec)
    proj_view = dict(view)
    proj_view["offset"] = np.asarray(view["offset"], float).copy()
    proj_view["offset"][0] += float(camera_dx)
    nodes = np.array([[x, lat, ground_z]
                      for x in np.linspace(6.0, 24.0, 15)])
    params = {f"fx_{role}": fx, f"cx_{role}": cx}
    u, v, ok = f.project(rec, proj_view, params, nodes)
    assert ok.all()
    pixels, owner = [], []
    for k in range(len(nodes) - 1):
        for t in np.linspace(0.0, 1.0, 24):
            p = nodes[k] * (1 - t) + nodes[k + 1] * t
            pu, pv, pok = f.project(rec, proj_view, params, p[None, :])
            if pok[0]:
                pixels.append([pu[0], pv[0]])
                owner.append(k)
    return {
        "rec": rec, "view": view, "nodes": nodes[:-1],
        "normal": np.array([0.0, 1.0]), "z_plane": 0.0,
        "pixels": np.asarray(pixels, float),
        "pixel_node": np.asarray(owner, np.int32),
    }


def test_measure_and_fit_synthetic_multiview():
    f = _fitmod()
    roles = ["front_main", "front_narrow", "front_fisheye"]
    true = {
        "front_main": (330.0, 272.0),
        "front_narrow": (650.0, 272.0),
        "front_fisheye": (120.0, 272.0),
    }
    samples = []
    for pi, (lat_l, lat_r) in enumerate(((0.9, -2.7), (1.1, -2.5))):
        for role in roles:
            fx, cx = true[role]
            for line_role, lat in (("left", lat_l), ("right", lat_r)):
                samples.append({
                    "pose_index": pi, "role": role, "line_role": line_role,
                    "value": 0.0,
                    "values": [0.0, 0.0],
                    "sample": _synthetic_sample(role, lat, fx, cx),
                    "pose_station_m": 18.0, "pose_lateral_m": 0.0,
                    "pose_yaw_deg": 0.0,
                })
    # 用真实参数测量，残差应接近 0；再用全模型拟合。
    for s in samples:
        role = s["role"]
        fx, cx = true[role]
        val = f.measure(s["sample"], {f"fx_{role}": fx,
                                      f"cx_{role}": cx, "gz_off": 0.0})
        assert val is not None
        assert abs(val) < 0.05
    rec = f.fit(samples, roles)
    assert rec["status"] in (1, 2, 3, 4)
    med, _ = f._abs_stats(rec["values"])
    assert med < 0.05


def test_guard_refuses_pool_and_calibration_dirs():
    f = _fitmod()
    with pytest.raises(SystemExit):
        f._check_out_path(ROOT / "logs" / "m5_seg" / "proving_pool" / "x.json")
    with pytest.raises(SystemExit):
        f._check_out_path(ROOT / "logs" / "m5_seg" / "calibration_live" / "x.json")


def test_multi_site_analysis_groups_sites_and_holdout():
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    true = {"front_main": (330.0, 272.0), "front_narrow": (650.0, 272.0)}
    samples = []
    for site in ("S1", "S2"):
        for pi, station in enumerate((10.0, 18.0)):
            for role in roles:
                fx, cx = true[role]
                for line_role, lat in (("left", 0.9), ("right", -2.7)):
                    samples.append({
                        "site": site, "pose_index": pi, "role": role,
                        "line_role": line_role, "value": 0.0,
                        "values": [0.0, 0.0],
                        "sample": _synthetic_sample(role, lat, fx, cx),
                        "pose_station_m": station, "pose_lateral_m": 0.0,
                        "pose_yaw_deg": 0.0,
                    })
    payload = f._analyze(
        samples, {"roles": roles}, {"errors": [], "n_frames": 16}, None,
        {"attempts": ["S1", "S2"]}, "test")
    assert payload["sites"] == ["S1", "S2"]
    assert set(payload["site_holdout"]) == {"S1", "S2"}
    assert payload["partial_identification"]["site_holdout_pass"] is True
    for rec in payload["site_holdout"].values():
        assert rec["median"] is not None
        assert rec["median"] < 0.05


def test_declared_but_missing_role_forces_unknown():
    """A declared view with zero usable samples must not be silently dropped."""
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    true = {"front_main": (330.0, 272.0), "front_narrow": (650.0, 272.0)}
    samples = []
    for site in ("S1", "S2"):
        for pi, station in enumerate((10.0, 18.0)):
            for role in roles:
                fx, cx = true[role]
                for line_role, lat in (("left", 0.9), ("right", -2.7)):
                    samples.append({
                        "site": site, "pose_index": pi, "role": role,
                        "line_role": line_role, "value": 0.0,
                        "values": [0.0, 0.0],
                        "sample": _synthetic_sample(role, lat, fx, cx),
                        "pose_station_m": station, "pose_lateral_m": 0.0,
                        "pose_yaw_deg": 0.0,
                    })
    payload = f._analyze(
        samples, {"roles": roles + ["cal_low"]},
        {"errors": [], "n_frames": 16}, None,
        {"attempts": ["S1", "S2"]}, "test")
    assert payload["verdict"]["verdict"] == "UNKNOWN"
    assert "cal_low" in payload["verdict"]["reason"]


def test_stage2_site_coverage_and_stability_path():
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    true = {"front_main": (330.0, 272.0), "front_narrow": (650.0, 272.0)}
    sites = ("S1", "P")
    poses = ((10.0, 0.0, 0.0), (14.0, 0.0, 0.0), (18.0, 0.0, 0.0),
             (26.0, 0.0, 0.0), (18.0, -2.0, -6.0), (18.0, -2.0, 6.0),
             (18.0, 2.0, -6.0), (18.0, 2.0, 6.0))
    samples = []
    for site in sites:
        for pi, (station, lateral, yaw) in enumerate(poses):
            for role in roles:
                fx, cx = true[role]
                for line_role, lat in (("left", 0.9), ("right", -2.7)):
                    samples.append({
                        "site": site, "pose_index": pi, "role": role,
                        "line_role": line_role, "value": 0.0,
                        "values": [0.0, 0.0],
                        "sample": _synthetic_sample(role, lat, fx, cx),
                        "pose_station_m": station,
                        "pose_lateral_m": lateral,
                        "pose_yaw_deg": yaw,
                    })
    payload = f._analyze(
        samples, {"roles": roles}, {"errors": [], "n_frames": 32}, None,
        {"attempts": list(sites)}, "test")
    assert payload["sites"] == sorted(sites)
    assert payload["site_coverage"]["S1"]["front_main"] == 8
    assert payload["partial_identification"]["site_holdout_pass"] is True
    assert payload["partial_identification"]["site_stability_pass"] is True
    assert payload["site_stability"]["gz_range"] is not None
    assert payload["site_stability"]["gz_range"] < 0.05


def test_measurement_gate_accepts_normal_and_rejects_bimodal():
    f = _fitmod()
    normal = _synthetic_sample("front_main", 0.9, 316.29, 268.0)
    rec, view = normal["rec"], normal["view"]
    gate = f._gate_sample(normal)
    assert gate["ok"] is True
    assert abs(gate["value"]) < 0.01

    # Add a second paint cluster ~5 m away from the first one, as the
    # +2 m Stage 2b samples did.  The gate must reject the frame before
    # any fit, not rely on a residual.
    pixels = [normal["pixels"]]
    owner = [normal["pixel_node"]]
    for k, node in enumerate(normal["nodes"]):
        p = np.asarray(node, float).copy()
        p[1] = 5.9
        u, v, ok = f.project(rec, view,
                             {"fx": view["fx"], "cx": view["cx"]},
                             p[None, :])
        if not ok[0]:
            continue
        pts = np.array([[u[0] + dx, v[0] + dy]
                        for dx in (-2, 0, 2) for dy in (-2, 0, 2)], float)
        pixels.append(pts)
        owner.append(np.full(len(pts), k, np.int32))
    bimodal = dict(normal)
    bimodal["pixels"] = np.vstack(pixels)
    bimodal["pixel_node"] = np.concatenate(owner)
    bad = f._gate_sample(bimodal)
    assert bad["ok"] is False
    assert bad["reason"] in ("bimodal_node", "node_range")


def test_measurement_gate_acceptance_floor_forces_unknown():
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    true = {"front_main": (330.0, 272.0), "front_narrow": (650.0, 272.0)}
    sites = ("S1", "S2")
    poses = ((10.0, 0.0, 0.0), (14.0, 0.0, 0.0), (18.0, 0.0, 0.0),
             (26.0, 0.0, 0.0), (18.0, -2.0, -6.0), (18.0, -2.0, 6.0),
             (18.0, 2.0, -6.0), (18.0, 2.0, 6.0))
    samples, gate_rows = [], []
    for site in sites:
        for pi, (station, lateral, yaw) in enumerate(poses):
            for role in roles:
                fx, cx = true[role]
                for line_role, lat in (("left", 0.9), ("right", -2.7)):
                    samples.append({
                        "site": site, "pose_index": pi, "role": role,
                        "line_role": line_role, "value": 0.0,
                        "values": [0.0, 0.0],
                        "sample": _synthetic_sample(role, lat, fx, cx),
                        "pose_station_m": station,
                        "pose_lateral_m": lateral,
                        "pose_yaw_deg": yaw,
                    })
                    accepted = not (site == "S1" and role == "front_main"
                                    and line_role == "right" and pi < 3)
                    gate_rows.append({
                        "site": site, "pose_index": pi, "role": role,
                        "line_role": line_role, "accepted": accepted,
                        "reason": "ok" if accepted else "node_range",
                        "n_frames": 3, "n_gate_ok": 3 if accepted else 0,
                    })
    payload = f._analyze(
        samples, {"roles": roles}, {
            "errors": [], "n_frames": 32,
            "gate": {"enabled": True, "constants": f._gate_constants(),
                     "samples": gate_rows},
        }, None, {"attempts": list(sites)}, "test")
    assert payload["measurement_gate"]["pass"] is False
    assert payload["verdict"]["verdict"] == "UNKNOWN"
    assert payload["verdict"]["reason"] == "insufficient_measurement_quality"


def test_stage2_attempt_gate_requires_clean_evidence(tmp_path):
    f = _fitmod()
    good = {
        "status": "EVIDENCE_READY",
        "engine_gone": True,
        "ownership_verified": True,
        "frame_verification": {"valid": True},
        "frame_count": 96,
        "calibration": {"saved": 96},
    }
    path = tmp_path / "attempt_result.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    rec = f._attempt_ready(tmp_path)
    assert rec["frame_count"] == 96
    assert rec["engine_gone"] is True

    for key, value in (("status", "INCOMPLETE"),
                       ("engine_gone", False),
                       ("frame_verification", {"valid": False}),
                       ("frame_count", 95)):
        path.write_text(json.dumps({**good, key: value}), encoding="utf-8")
        with pytest.raises(SystemExit):
            f._attempt_ready(tmp_path)
    with pytest.raises(SystemExit):
        f._attempt_ready(tmp_path / "missing")


def test_capture_cmd_uses_equals_for_negative_csv():
    spec = importlib.util.spec_from_file_location(
        "m5_calibration_capture_test",
        str(ROOT / "scripts" / "m5_calibration_capture.py"))
    cap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cap)
    cmd = cap.capture_cmd(
        Path("probe.json"), roles=("front_main", "front_narrow"),
        stations=(10.0, 18.0), laterals=(-2.0, 0.0, 2.0),
        yaws=(-6.0, 0.0, 6.0), frames_per_pose=2, settle_s=0.6,
        site="S2")
    assert "--calibration-laterals=-2,0,2" in cmd
    assert "--calibration-yaws=-6,0,6" in cmd
    assert any(p.endswith("S2.json") for p in cmd)
    with pytest.raises(ValueError):
        cap.capture_cmd(
            Path("probe.json"), roles=("front_main",),
            stations=(10.0,), laterals=(0.0,), yaws=(0.0,),
            frames_per_pose=1, settle_s=0.0, site="no_such_site")
    target_cmd = cap.capture_cmd(
        Path("probe.json"), roles=("front_main",), stations=(10.0,),
        laterals=(0.0,), yaws=(0.0,), frames_per_pose=1, settle_s=0.0,
        site="S2", target={"id": "cal_target", "station_m": 35.0,
                           "lateral_m": 0.0, "model": "pickup",
                           "color": "Blue"})
    assert "--calibration-target" in target_cmd
    assert "--calibration-target-station" in target_cmd
    assert "35" in target_cmd
    assert "Blue" in target_cmd
    panel_cmd = cap.capture_cmd(
        Path("probe.json"), roles=("front_main",), stations=(10.0,),
        laterals=(0.0,), yaws=(0.0,), frames_per_pose=1, settle_s=0.0,
        site="S2", target={"id": "cal_target", "kind": "panel",
                           "station_m": 35.0, "lateral_m": 0.0,
                           "asset": "modular_01_blue"})
    assert "--calibration-target-kind" in panel_cmd
    assert "panel" in panel_cmd
    assert "--calibration-target-asset" in panel_cmd
    assert "modular_01_blue" in panel_cmd
    yaw_cmd = cap.capture_cmd(
        Path("probe.json"), roles=("front_main",), stations=(10.0,),
        laterals=(0.0,), yaws=(0.0,), frames_per_pose=1, settle_s=0.0,
        site="S2", target={"id": "cal_target", "kind": "panel",
                           "station_m": 35.0, "lateral_m": 0.0,
                           "yaw_deg": -90.0,
                           "asset": "modular_01_blue"})
    assert yaw_cmd[yaw_cmd.index("--calibration-target-yaw") + 1] == "-90"
    local_cmd = cap.capture_cmd(
        Path("probe.json"), roles=("front_main",), stations=(10.0,),
        laterals=(0.0,), yaws=(0.0,), frames_per_pose=1, settle_s=0.0,
        site="S2", target={"id": "cal_target", "kind": "panel",
                           "station_m": 35.0, "lateral_m": 0.0,
                           "asset": "local_blue_panel_v1"})
    assert "--calibration-target-materials" in local_cmd
    assert ("/art/shapes/m5_calibration/main.materials.json"
            in local_cmd)
    assert "m5_calibration_blue" in local_cmd


def test_target_materials_lua_registers_before_scene_load():
    p = _probe()
    chunk = p.target_materials_lua(
        "/art/shapes/m5_calibration/main.materials.json",
        "m5_calibration_blue")
    assert "loadJsonMaterialsFile" in chunk
    assert "/art/shapes/m5_calibration/main.materials.json" in chunk
    assert 'scenetree.findObject("m5_calibration_blue")' in chunk
    assert "return 'ok'" in chunk
    assert chunk.index("loadJsonMaterialsFile") < chunk.index("return 'ok'")


def _vmod():
    spec = importlib.util.spec_from_file_location(
        "m5_vertical_target_cal_test",
        str(ROOT / "scripts" / "m5_vertical_target.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _panel_frames(role="front_main", count=3, shift_px=0, blue=True):
    """Synthetic frames showing one broad face of the real panel AABB."""
    f, v = _fitmod(), _vmod()
    rec = _rec(role)
    view = f.declared_view(rec)
    ground = -float(v.PANEL_ASSETS[v.DEFAULT_PANEL_ASSET]["min"][2])
    corners = v.panel_corners(np.array([12.0, 0.0, ground]), 90.0)
    dummy = dict(rec)
    dummy["frame"] = np.zeros((403, 536, 3), np.uint8)
    pred, _, faces = f._predicted_visible_mask(dummy, view, {}, corners, 90.0)
    assert pred is not None and pred.sum() >= 300
    depth = f.bbox_depth(f.view_axes(rec, view, {})[0], corners)
    frames = []
    for i in range(count):
        img = np.zeros((403, 536, 3), np.uint8)
        if blue:
            shown = pred
            if shift_px:
                shown = np.zeros_like(pred)
                if shift_px > 0:
                    shown[:, shift_px:] = pred[:, :-shift_px]
                else:
                    shown[:, :shift_px] = pred[:, -shift_px:]
            img[shown] = [0, 0, 255]
        item = dict(rec)
        item.update({
            "file": f"frame_{i}_0.npz", "frame": img,
            "target_present": True, "target_bbox": corners,
            "target_depth_m": depth, "target_id": "cal_target",
            "pose_station_m": 10.0, "pose_lateral_m": 0.0,
            "pose_yaw_deg": 0.0,
        })
        frames.append(item)
    return f, frames, view, faces


def _synthetic_mesh_frame(role="front_main", count=3, with_border=True):
    """Synthetic blue wall plus a nearer dark frame border (Stage 3d)."""
    f, v = _fitmod(), _vmod()
    rec = _rec(role)
    view = f.declared_view(rec)
    spec = v.PANEL_ASSETS[v.DEFAULT_PANEL_ASSET]
    lo = np.asarray(spec["min"], float)
    hi = np.asarray(spec["max"], float)
    ground = -float(lo[2])
    corners = v.panel_corners(np.array([12.0, 0.0, ground]), 90.0)

    def quad(p0, p1, p2, p3):
        # +y winding for the local +y wall (camera is at -x after yaw 90)
        return [np.asarray([p0, p2, p1], float),
                np.asarray([p0, p3, p2], float)]

    y = float(hi[1])
    z0, z1 = float(lo[2]), float(hi[2])
    x0, x1 = float(lo[0]), float(hi[0])
    tris = []
    tris += quad([x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1])
    b = 0.12
    fy = y + 0.015
    borders = [
        ([x0, fy, z0], [x1, fy, z0], [x1, fy, z0 + b], [x0, fy, z0 + b]),
        ([x0, fy, z1 - b], [x1, fy, z1 - b], [x1, fy, z1], [x0, fy, z1]),
        ([x0, fy, z0], [x0 + b, fy, z0], [x0 + b, fy, z1], [x0, fy, z1]),
        ([x1 - b, fy, z0], [x1, fy, z0], [x1, fy, z1], [x1 - b, fy, z1]),
    ]
    if with_border:
        for q in borders:
            tris += quad(*q)
    n_blue = 2
    n_dark = 2 * len(borders) if with_border else 0
    mesh = {
        "asset": v.DEFAULT_PANEL_ASSET,
        "triangles": np.asarray(tris, float),
        "materials": np.asarray(
            [spec["blue_material"]] * n_blue
            + ["ind_metal_trim-material"] * n_dark),
        "blue_material": spec["blue_material"],
        "blue_normal_z_max": float(spec["blue_normal_z_max"]),
    }
    cam = f.view_axes(rec, view, {})[0]
    visible = v.panel_mesh_visible(mesh, corners, cam)
    dummy = dict(rec)
    dummy["frame"] = np.zeros((403, 536, 3), np.uint8)
    pred, reason, stats = f._predicted_mesh_blue_mask(
        dummy, view, {}, visible)
    assert reason == "ok" and pred is not None
    assert pred.sum() >= 300
    frames = []
    for i in range(count):
        img = np.zeros((403, 536, 3), np.uint8)
        img[pred] = [0, 0, 255]
        item = dict(rec)
        item.update({
            "file": f"frame_{i}_0.npz", "frame": img,
            "target_present": True, "target_bbox": corners,
            "target_depth_m": f.bbox_depth(cam, corners),
            "target_id": "cal_target", "pose_station_m": 12.0,
            "pose_lateral_m": 0.0, "pose_yaw_deg": 0.0,
        })
        frames.append(item)
    return f, frames, view, mesh, pred, stats


def test_target_constants_follow_loaded_mesh():
    f = _fitmod()
    mesh = {
        "asset": "uniform_blue_panel_v1",
        "sha256": "x",
        "geometries": ("cube_1m_c70_001-mesh",),
        "scale": (3.2, 0.4, 2.6),
        "blue_material": "BlankWhite-material",
        "blue_normal_z_max": 1.0,
    }
    c = f._target_constants(f.TARGET_MEASUREMENT_MESH, mesh)
    assert c["blue_material"] == "BlankWhite-material"
    assert c["blue_normal_z_max"] == 1.0
    assert c["mesh_geometries"] == ["cube_1m_c70_001-mesh"]
    assert c["mesh_scale"] == [3.2, 0.4, 2.6]
    assert c["mesh_asset"] == "uniform_blue_panel_v1"


def test_mesh_material_target_sample_and_zero_arc_residual():
    f, frames, view, mesh, pred, stats = _synthetic_mesh_frame(
        with_border=False)
    sample, row = f._target_sample_mesh(
        frames, view, "S1", 0, mesh)
    assert row["accepted"] is True
    assert row["n_ok"] == 3
    assert row["median_iou"] > 0.99
    assert sample["mesh_visible"]["blue"].sum() >= 2
    assert stats["n_blue_triangles"] == 2
    out = f.target_residuals(
        [sample], {}, measurement=f.TARGET_MEASUREMENT_MESH)
    assert out.shape == (4,)
    assert np.allclose(out, 0.0)


def test_analyze_mesh_material_target_runs_fit():
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    targets, rows = [], []
    for role in roles:
        for pi in range(8):
            _, frames, view, mesh, _pred, _stats = _synthetic_mesh_frame(
                role=role, with_border=False)
            target, row = f._target_sample_mesh(
                frames, view, "S1", pi, mesh)
            assert target is not None
            targets.append(target)
            rows.append(row)
    samples = []
    for role in roles:
        fx = 312.32 if role == "front_main" else 639.08
        for pi in range(8):
            for line_role, lat in (("left", 0.9), ("right", -2.7)):
                samples.append({
                    "site": "S1", "pose_index": pi, "role": role,
                    "line_role": line_role, "value": 0.0,
                    "values": [0.0, 0.0],
                    "sample": _synthetic_sample(role, lat, fx, 268.0),
                    "pose_station_m": 10.0, "pose_lateral_m": 0.0,
                    "pose_yaw_deg": 0.0,
                })
    payload = f._analyze(
        samples, {"roles": roles},
        {"errors": [], "n_frames": 96,
         "target": {"enabled": True,
                    "constants": f._target_constants(
                        f.TARGET_MEASUREMENT_MESH),
                    "samples": rows}},
        None, {"attempt": "synthetic"}, "stage3d", targets=targets,
        target_measurement=f.TARGET_MEASUREMENT_MESH)
    assert payload["target"]["pass"] is True
    assert payload["target_measurement"] == f.TARGET_MEASUREMENT_MESH
    assert payload["target_fit"]["measurement"] == f.TARGET_MEASUREMENT_MESH
    assert payload["full_fit"]["status"] != "not_run_target_gate"


def test_mesh_material_target_rejects_missing_mesh_and_blank():
    f, frames, view, mesh, _pred, _stats = _synthetic_mesh_frame()
    sample, row = f._target_sample_mesh(
        frames, view, "S1", 0, None, "sha mismatch")
    assert sample is None
    assert row["accepted"] is False
    assert row["reason"] == "invalid_mesh"
    for item in frames:
        item["frame"] = np.zeros((403, 536, 3), np.uint8)
    sample2, row2 = f._target_sample_mesh(
        frames, view, "S1", 0, mesh)
    assert sample2 is None
    assert row2["accepted"] is False
    assert "no_target" in {fg["reason"] for fg in row2["frame_gate"]}


def test_visible_face_target_sample_and_zero_arc_residual():
    f, frames, view, faces = _panel_frames()
    assert faces == ["left"]
    sample, row = f._target_sample_visible(frames, view, "S1", 0)
    assert row["accepted"] is True
    assert row["n_ok"] == 3
    assert row["median_iou"] > 0.99
    assert sample["visible_faces"] == ["left"]
    assert sample["observed_contour"] is not None
    out = f.target_residuals(
        [sample], {}, measurement=f.TARGET_MEASUREMENT_VISIBLE)
    assert out.shape == (4,)
    assert np.allclose(out, 0.0)


def test_visible_face_target_rejects_blank_and_shifted_frames():
    f, blank, view, _ = _panel_frames(blue=False)
    sample, row = f._target_sample_visible(blank, view, "S1", 0)
    assert sample is None
    assert row["accepted"] is False
    assert row["reason"] == "insufficient_target_frames"
    assert {fg["reason"] for fg in row["frame_gate"]} == {"no_target"}

    f2, shifted, view2, _ = _panel_frames(shift_px=60)
    sample2, row2 = f2._target_sample_visible(shifted, view2, "S1", 0)
    assert sample2 is None
    assert row2["accepted"] is False
    assert "target_iou" in {fg["reason"] for fg in row2["frame_gate"]}


def test_visible_face_residual_penalises_missing_contour():
    f, frames, view, _ = _panel_frames()
    sample, _ = f._target_sample_visible(frames, view, "S1", 0)
    bad = dict(sample)
    bad["observed_contour"] = None
    out = f.target_residuals(
        [bad], {}, measurement=f.TARGET_MEASUREMENT_VISIBLE)
    assert out.shape == (4,)
    assert np.allclose(out, f.TARGET_INVALID_M)


def test_analyze_visible_face_target_runs_fit():
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    targets, rows = [], []
    for role in roles:
        for pi in range(8):
            _, frames, view, _ = _panel_frames(role=role)
            target, row = f._target_sample_visible(frames, view, "S1", pi)
            assert target is not None
            targets.append(target)
            rows.append(row)
    samples = []
    for role in roles:
        fx = 312.32 if role == "front_main" else 639.08
        for pi in range(8):
            for line_role, lat in (("left", 0.9), ("right", -2.7)):
                samples.append({
                    "site": "S1", "pose_index": pi, "role": role,
                    "line_role": line_role, "value": 0.0,
                    "values": [0.0, 0.0],
                    "sample": _synthetic_sample(role, lat, fx, 268.0),
                    "pose_station_m": 10.0, "pose_lateral_m": 0.0,
                    "pose_yaw_deg": 0.0,
                })
    payload = f._analyze(
        samples, {"roles": roles},
        {"errors": [], "n_frames": 96,
         "target": {"enabled": True,
                    "constants": f._target_constants(
                        f.TARGET_MEASUREMENT_VISIBLE),
                    "samples": rows}},
        None, {"attempt": "synthetic"}, "stage3c", targets=targets,
        target_measurement=f.TARGET_MEASUREMENT_VISIBLE)
    assert payload["target"]["pass"] is True
    assert payload["target_measurement"] == f.TARGET_MEASUREMENT_VISIBLE
    assert payload["target_fit"]["measurement"] == f.TARGET_MEASUREMENT_VISIBLE
    assert payload["full_fit"]["status"] != "not_run_target_gate"


def _target_frames(blue=True, count=3, role="front_main"):
    """Synthetic frames whose blue body matches the projected target box."""
    f = _fitmod()
    rec = _rec(role)
    view = f.declared_view(rec)
    corners = np.array([
        [10.0, -1.0, 1.0], [10.0, 1.0, 1.0],
        [10.0, -1.0, -1.0], [10.0, 1.0, -1.0],
        [10.0, -1.0, 1.0], [10.0, 1.0, 1.0],
        [10.0, -1.0, -1.0], [10.0, 1.0, -1.0],
    ])
    u, v, ok = f.project(rec, view, {}, corners)
    assert ok.all()
    frames = []
    for i in range(count):
        img = np.zeros((403, 536, 3), np.uint8)
        if blue:
            u0, u1 = int(np.ceil(u.min())), int(np.floor(u.max()))
            v0, v1 = int(np.ceil(v.min())), int(np.floor(v.max()))
            img[v0:v1 + 1, u0:u1 + 1] = [0, 0, 255]
        item = dict(rec)
        item.update({
            "file": f"frame_{i}_0.npz", "frame": img,
            "target_present": True, "target_bbox": corners,
            "target_depth_m": 8.6, "target_id": "cal_target",
            "pose_station_m": 10.0, "pose_lateral_m": 0.0,
            "pose_yaw_deg": 0.0,
        })
        frames.append(item)
    return f, frames, view


def test_target_residuals_are_zero_when_bbox_matches(monkeypatch):
    f = _fitmod()
    target = {
        "rec": {}, "view": {"role": "front_main", "fx": 300.0,
                            "cx": 268.0},
        "corners": np.zeros((8, 3)), "observed_bbox": (10, 20, 30, 40),
        "depth_m": 10.0,
    }
    monkeypatch.setattr(f, "_predicted_target_bbox",
                        lambda *a, **k: target["observed_bbox"])
    out = f.target_residuals([target], {"fx_front_main": 300.0})
    assert out.shape == (4,)
    assert np.allclose(out, 0.0)


def test_target_sample_accepts_matching_blue_box_and_rejects_empty():
    f, frames, view = _target_frames()
    sample, row = f._target_sample(frames, view, "S1", 0)
    assert row["accepted"] is True
    assert row["n_ok"] == 3
    assert row["median_iou"] > 0.9
    assert sample["observed_bbox"][0] < sample["observed_bbox"][1]
    out = f.target_residuals([sample], {})
    assert float(np.abs(out).max()) < 0.1

    f2, blank, view2 = _target_frames(blue=False)
    sample2, row2 = f2._target_sample(blank, view2, "S1", 0)
    assert sample2 is None
    assert row2["accepted"] is False
    assert row2["reason"] == "insufficient_target_frames"
    assert {fg["reason"] for fg in row2["frame_gate"]} == {"no_target"}


def test_target_feasibility_floor_and_early_unknown():
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    rows = []
    for role in roles:
        for pi in range(6):
            rows.append({
                "site": "S1", "pose_index": pi, "role": role,
                "accepted": True, "reason": "ok", "n_ok": 3,
                "ious": [0.8, 0.8, 0.8],
            })
    meta = {"enabled": True, "constants": f._target_constants(),
            "samples": rows}
    summary = f._target_summary(meta, ["S1"], roles)
    assert summary["pass"] is True
    assert summary["by_site"]["S1"]["frames_ok"] == 36
    bad = {"enabled": True, "constants": f._target_constants(),
           "samples": rows[:-1]}
    summary = f._target_summary(bad, ["S1"], roles)
    assert summary["pass"] is False
    assert any("poses=5" in x for x in summary["failures"])

    payload = f._analyze(
        [{"site": "S1", "pose_index": 0, "role": "front_main",
          "line_role": "left", "value": 0.0, "values": [0.0],
          "sample": None, "pose_station_m": 10.0,
          "pose_lateral_m": 0.0, "pose_yaw_deg": 0.0}],
        {"roles": roles}, {"errors": [], "n_frames": 1,
                           "target": bad},
        None, {"attempt": "synthetic"}, "test")
    assert payload["verdict"] == {"verdict": "UNKNOWN",
                                  "reason": "target_not_usable"}
    assert payload["full_fit"]["status"] == "not_run_target_gate"


def test_target_feasibility_without_lines_is_not_calibration_success():
    f = _fitmod()
    roles = ["front_main"]
    rows = [{
        "site": "S1", "pose_index": pi, "role": "front_main",
        "accepted": True, "reason": "ok", "n_ok": 3,
        "ious": [0.8, 0.8, 0.8],
    } for pi in range(8)]
    payload = f._analyze(
        [], {"roles": roles},
        {"errors": [], "n_frames": 18,
         "target": {"enabled": True,
                    "constants": f._target_constants(),
                    "samples": rows}},
        None, {"attempt": "synthetic"}, "test")
    assert payload["target"]["pass"] is True
    assert payload["verdict"] == {
        "verdict": "UNKNOWN",
        "reason": "target_feasibility_without_lines"}


def test_load_attempt_reads_target_schema_and_returns_samples(tmp_path):
    f, frames, _ = _target_frames()
    att = tmp_path / "attempt"
    (att / "probe.frames").mkdir(parents=True)
    (att / "attempt_manifest.json").write_text(
        json.dumps({"site": "S1"}), encoding="utf-8")
    (att / "probe.json").write_text(json.dumps({
        "calibration": {"roles": ["front_main"], "saved": 3,
                        "frames_per_pose": 3,
                        "poses": [{"station_m": 10.0, "lateral_m": 0.0,
                                   "yaw_deg": 0.0}]},
    }), encoding="utf-8")
    lines = [{"role": role, "width_m": 0.12,
              "nodes": [[x, lat, 0.0] for x in (6.0, 12.0, 18.0, 24.0)],
              "truth_points": []}
             for role, lat in (("left", 0.9), ("right", -2.7))]
    (att / "probe.built.json").write_text(
        json.dumps({"scene": "s", "lines": lines}), encoding="utf-8")
    for i, rec in enumerate(frames):
        np.savez_compressed(
            att / "probe.frames" / f"frame_000_front_main_{i:02d}.npz",
            frame=rec["frame"], pos=rec["pos"], heading=rec["heading"],
            role="front_main", mount_offset=rec["mount_offset"],
            mount_fwd=rec["mount_fwd"], mount_up=rec["mount_up"],
            fov_deg=rec["fov_deg"], pose_station_m=10.0,
            pose_lateral_m=0.0, pose_yaw_deg=0.0,
            target_present=np.array(rec["target_present"]),
            target_bbox=rec["target_bbox"],
            target_depth_m=np.array(rec["target_depth_m"]),
            target_id=np.array(rec["target_id"]))
    samples, cal, meta, targets = f.load_attempt(att, target=True)
    assert samples == []
    assert cal["roles"] == ["front_main"]
    assert len(targets) == 1
    assert meta["target"]["samples"][0]["accepted"] is True
    assert meta["target"]["samples"][0]["n_ok"] == 3
    assert targets[0]["role"] == "front_main"


def test_load_attempt_visible_face_measurement(tmp_path):
    f, frames, _, _ = _panel_frames()
    att = tmp_path / "attempt"
    (att / "probe.frames").mkdir(parents=True)
    (att / "attempt_manifest.json").write_text(
        json.dumps({"site": "S1"}), encoding="utf-8")
    (att / "probe.json").write_text(json.dumps({
        "calibration": {"roles": ["front_main"], "saved": 3,
                        "frames_per_pose": 3,
                        "poses": [{"station_m": 10.0, "lateral_m": 0.0,
                                   "yaw_deg": 0.0}]},
    }), encoding="utf-8")
    lines = [{"role": role, "width_m": 0.12,
              "nodes": [[x, lat, 0.0] for x in (6.0, 12.0, 18.0, 24.0)],
              "truth_points": []}
             for role, lat in (("left", 0.9), ("right", -2.7))]
    (att / "probe.built.json").write_text(
        json.dumps({"scene": "s", "lines": lines}), encoding="utf-8")
    for i, rec in enumerate(frames):
        np.savez_compressed(
            att / "probe.frames" / f"frame_000_front_main_{i:02d}.npz",
            frame=rec["frame"], pos=rec["pos"], heading=rec["heading"],
            role="front_main", mount_offset=rec["mount_offset"],
            mount_fwd=rec["mount_fwd"], mount_up=rec["mount_up"],
            fov_deg=rec["fov_deg"], pose_station_m=10.0,
            pose_lateral_m=0.0, pose_yaw_deg=0.0,
            target_present=np.array(rec["target_present"]),
            target_bbox=rec["target_bbox"],
            target_depth_m=np.array(rec["target_depth_m"]),
            target_id=np.array(rec["target_id"]))
    samples, cal, meta, targets = f.load_attempt(
        att, target=True,
        target_measurement=f.TARGET_MEASUREMENT_VISIBLE)
    assert cal["roles"] == ["front_main"]
    assert len(targets) == 1
    assert targets[0]["measurement"] == f.TARGET_MEASUREMENT_VISIBLE
    assert targets[0]["observed_contour"] is not None
    assert meta["target"]["constants"]["measurement"] == \
        f.TARGET_MEASUREMENT_VISIBLE
    assert meta["target"]["samples"][0]["accepted"] is True
    out = f.target_residuals(
        targets, {}, measurement=f.TARGET_MEASUREMENT_VISIBLE)
    assert out.shape == (4,)
    assert float(np.abs(out).max()) < 0.1


def test_analyze_target_pass_runs_fit_with_edge_residuals():
    f = _fitmod()
    roles = ["front_main", "front_narrow"]
    samples, targets, rows = [], [], []
    for role in roles:
        _, frames, view = _target_frames(role=role)
        for pi in range(8):
            target, row = f._target_sample(frames, view, "S1", pi)
            assert target is not None
            targets.append(target)
            rows.append(row)
            for line_role, lat in (("left", 0.9), ("right", -2.7)):
                samples.append({
                    "site": "S1", "pose_index": pi, "role": role,
                    "line_role": line_role, "value": 0.0,
                    "values": [0.0, 0.0],
                    "sample": _synthetic_sample(
                        role, lat, view["fx"], view["cx"]),
                    "pose_station_m": 10.0, "pose_lateral_m": 0.0,
                    "pose_yaw_deg": 0.0,
                })
    payload = f._analyze(
        samples, {"roles": roles},
        {"errors": [], "n_frames": 96,
         "target": {"enabled": True,
                    "constants": f._target_constants(),
                    "samples": rows}},
        None, {"attempt": "synthetic"}, "test", targets=targets)
    assert payload["target"]["pass"] is True
    assert payload["full_fit"]["status"] != "not_run_target_gate"
    assert payload["target_fit"] is not None
    assert payload["target_fit"]["n_targets"] == 16
    assert payload["target_fit"]["weighted_median_m"] < 0.1
    assert payload["verdict"] != {
        "verdict": "UNKNOWN", "reason": "target_not_usable"}


def _synthetic_target(role, pose_index, station, lateral, fx, cx,
                      camera_dx=0.0, site="S1"):
    """Target sample whose observed box is the true projection."""
    f = _fitmod()
    rec = _rec(role)
    view = f.declared_view(rec)
    proj_view = dict(view)
    proj_view["offset"] = np.asarray(view["offset"], float).copy()
    proj_view["offset"][0] += float(camera_dx)
    y = -float(lateral)
    corners = np.array([
        [station, y - 1.6, 0.0], [station, y + 1.6, 0.0],
        [station, y - 1.6, 2.6], [station, y + 1.6, 2.6],
        [station + 0.2, y - 1.6, 0.0], [station + 0.2, y + 1.6, 0.0],
        [station + 0.2, y - 1.6, 2.6], [station + 0.2, y + 1.6, 2.6],
    ], float)
    params = {f"fx_{role}": fx, f"cx_{role}": cx}
    observed = f._predicted_target_bbox(rec, proj_view, params, corners)
    assert observed is not None
    depth = f.bbox_depth(f.view_axes(rec, view, {})[0], corners)
    return {
        "site": site, "pose_index": pose_index, "role": role,
        "observed_bbox": observed, "depth_m": depth, "rec": rec,
        "view": view, "corners": corners, "median_iou": 0.9,
        "pose_station_m": station, "pose_lateral_m": lateral,
        "pose_yaw_deg": 0.0,
    }


def _target_primary_fixture():
    f = _fitmod()
    roles = ["front_main", "front_narrow", "cal_high", "cal_low"]
    true = {role: (f._role_fx(role) * 0.97, 266.0 + 2 * i)
            for i, role in enumerate(roles)}
    gz = 0.15
    camera_dx = -0.30
    poses = [(i, station, 0.0) for i, station in enumerate(
        (8.0, 10.0, 14.0, 18.0, 22.0, 26.0))]
    poses += [(6, 18.0, -2.0), (7, 18.0, 2.0)]
    samples, targets = [], []
    for pose_index, station, lateral in poses:
        for role in roles:
            fx, cx = true[role]
            targets.append(_synthetic_target(
                role, pose_index, station, lateral, fx, cx,
                camera_dx=camera_dx))
            for line_role, line_lat in (("left", 0.9), ("right", -2.7)):
                samples.append({
                    "site": "S1", "pose_index": pose_index, "role": role,
                    "line_role": line_role, "value": 0.0,
                    "values": [0.0, 0.0],
                    "sample": _synthetic_sample(
                        role, line_lat, fx, cx, ground_z=gz,
                        camera_dx=camera_dx),
                    "pose_station_m": station,
                    "pose_lateral_m": lateral,
                    "pose_yaw_deg": 0.0,
                })
    summary = {
        "pass": True, "by_site": {"S1": {"frames_ok": 96}},
        "by_site_role": {}, "reject_reasons": {}, "failures": [],
        "constants": f._target_constants(f.TARGET_MEASUREMENT_SIZE),
    }
    return f, roles, true, gz, camera_dx, samples, targets, summary


def test_target_primary_recovers_fx_cx_gz_and_profile():
    f, roles, true, gz, camera_dx, samples, targets, summary = \
        _target_primary_fixture()
    payload = f._analyze_target_primary(
        samples, {"roles": roles}, {"errors": [], "n_frames": 96},
        roles, ["S1"], {"attempt": "synthetic"}, "stage3m", targets,
        summary, f.TARGET_MEASUREMENT_SIZE, lateral=True)
    params = payload["full_fit"]["params"]
    for role in roles:
        fx, cx = true[role]
        assert params[f"fx_{role}"] == pytest.approx(fx, rel=0.01)
        assert params[f"cx_{role}"] == pytest.approx(cx, abs=0.05)
    assert params["gz_off"] == pytest.approx(gz, abs=0.01)
    assert params["cam_dx_off"] == pytest.approx(camera_dx, abs=0.01)
    assert payload["n_params"] == 10
    assert payload["verdict"] == {
        "verdict": "UNKNOWN", "reason": "single_site_target_feasibility"}
    assert len(payload["pose_folds"]) == 8
    assert all(v["median_m"] <= 0.05 and v["max_m"] <= 0.10
               for v in payload["pose_folds"].values())
    assert all(v >= 2.0 for v in
               payload["partial_identification"]["fx_profile_5pct"].values())
    starts = payload["multi_start"]["starts"]
    assert [s["factor"] for s in starts] == [1.0, 0.95, 1.05]
    assert payload["full_fit"]["selected_factor"] == \
        min(starts, key=lambda s: s["cost"])["factor"]
    assert all(v <= 0.05 for v in
               payload["multi_start"]["fx_spread_ratio"].values())
    assert payload["multi_start"]["cam_dx_spread_m"] <= 0.05
    assert payload["cam_dx_range"] <= 0.05
    assert payload["partial_identification"]["cam_dx_range"] <= 0.05
    groups = payload["validation_lines"]["groups"]
    assert groups["fit_center"]["n"] == 36
    assert groups["cal_low_center"]["n"] == 12
    assert groups["lat_pos"]["n"] == 8
    assert groups["lat_neg"]["n"] == 8


def test_target_primary_profile_refits_every_factor(monkeypatch):
    f, roles, true, gz, camera_dx, samples, targets, _summary = \
        _target_primary_fixture()
    role = "front_main"
    full = {"params": {
        **{f"fx_{r}": true[r][0] for r in roles},
        **{f"cx_{r}": true[r][1] for r in roles},
        "gz_off": gz, "cam_dx_off": camera_dx,
    }}
    calls = []
    original = f.least_squares

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(f, "least_squares", counted)
    own_targets = [t for t in targets if t["role"] == role]
    profile = f._fx_profile_target_primary(
        samples, [role], full, own_targets,
        line_keep=f._gz_line_keep(samples), lateral=True)
    assert len(calls) == 10
    rows = profile[role]
    assert [r["factor"] for r in rows] == [
        0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20, 1.25]
    base = next(r for r in rows if r["factor"] == 1.0)
    assert base["ratio_vs_base"] == pytest.approx(1.0)
    assert all("nfev" in r for r in rows)


def _stage3n_fixture():
    f, roles, true, gz, camera_dx, one_samples, one_targets, _summary = \
        _target_primary_fixture()
    samples, targets, rows = [], [], []
    for site in f.STAGE3N_SITES:
        samples.extend(dict(s, site=site) for s in one_samples)
        for target in one_targets:
            targets.append(dict(target, site=site))
            rows.append({
                "site": site, "pose_index": target["pose_index"],
                "role": target["role"], "accepted": True, "n_ok": 3,
                "ious": [0.9],
            })
    return f, roles, true, gz, camera_dx, samples, targets, rows


def test_stage3n_four_site_joint_loso_and_stability_pass():
    f, roles, true, gz, camera_dx, samples, targets, rows = \
        _stage3n_fixture()
    sites = list(f.STAGE3N_SITES)
    payload = f._analyze_stage3n(
        samples, targets, rows, roles, sites,
        {"attempts": ["synthetic"] * 4}, "stage3n",
        data_gate={"pass": True})
    params = payload["full_fit"]["params"]
    for role in roles:
        fx, cx = true[role]
        assert params[f"fx_{role}"] == pytest.approx(fx, rel=0.01)
        assert params[f"cx_{role}"] == pytest.approx(cx, abs=0.05)
    assert params["gz_off"] == pytest.approx(gz, abs=0.01)
    assert params["cam_dx_off"] == pytest.approx(camera_dx, abs=0.01)
    assert payload["n_params"] == 10
    assert payload["n_targets"] == 128
    assert payload["verdict"] == {
        "verdict": "CALIBRATED_STAGE3", "reason": "four_site_confirmation"}
    assert set(payload["site_fits"]) == set(sites)
    assert set(payload["site_holdout"]) == set(sites)
    assert all(v["median_m"] <= 0.05 and v["max_m"] <= 0.10
               for v in payload["site_holdout"].values())
    assert all(v["line_validation"]["groups"]["fit_center"]["n"] == 36
               for v in payload["site_holdout"].values())
    assert payload["site_stability"]["n_fits"] == 4
    assert payload["fold_stability"]["n_fits"] == 4
    assert payload["site_stability"]["pass"] is True
    assert payload["fold_stability"]["pass"] is True
    assert payload["multi_start"]["pass"] is True
    assert payload["fx_profile_5pct"]["front_main"]["pass"] is True
    assert all(v["pass"] for v in payload["fx_profile_5pct"].values())
    assert all(payload["criteria"].values())
    assert payload["bound_hit"] == []
    assert set(payload["validation_lines"]) == set(sites)
    assert payload["view_holdout"] == {}
    assert payload["pose_folds"] == {}
    assert payload["site_coverage"] == {}


def test_stage3n_rejects_missing_duplicate_or_reordered_sites():
    f = _fitmod()
    attempts = [Path(f"attempt_{i}") for i in range(4)]
    with pytest.raises(SystemExit):
        f._stage3n_site_check(attempts, ["S1", "S2", "S3"])
    with pytest.raises(SystemExit):
        f._stage3n_site_check(
            attempts, ["S1", "S2", "S3", "S3"])
    with pytest.raises(SystemExit):
        f._stage3n_site_check(
            attempts, ["S1", "S2", "S3", "S4"])
    with pytest.raises(SystemExit):
        f._stage3n_site_check(
            attempts, ["S1", "S2", "P", "S3"])


def test_stage3n_target_gate_failure_is_unknown_without_fit():
    f, roles, _true, _gz, _dx, samples, targets, _rows = _stage3n_fixture()
    payload = f._analyze_stage3n(
        samples, targets, [], roles, list(f.STAGE3N_SITES),
        {"attempts": ["synthetic"] * 4}, "stage3n",
        data_gate={"pass": True})
    assert payload["verdict"] == {
        "verdict": "UNKNOWN", "reason": "target_not_usable"}
    assert payload["full_fit"]["status"] == "not_run_data_gate"
    assert payload["site_holdout"] == {}


def test_stage3n_missing_evidence_is_unknown_without_loading(tmp_path):
    f = _fitmod()
    attempts = []
    for site in f.STAGE3N_SITES:
        path = tmp_path / site
        path.mkdir()
        attempts.append(path)
    payload = f.run_four_site(attempts)
    assert payload["verdict"] == {
        "verdict": "UNKNOWN", "reason": "data_not_ready"}
    assert payload["data_gate"]["pass"] is False
    assert payload["full_fit"]["status"] == "not_run_data_gate"


def test_subpixel_edge_frame_recovers_synthetic_ramp():
    H, W = 200, 300
    img = np.full((H, W, 3), 60, np.uint8)
    u0, u1, v0, v1 = 100.0, 160.0, 80.0, 120.0
    soft = 2.0
    yy, xx = np.mgrid[0:H, 0:W]

    def ramp(grid, edge, sign):
        return np.clip(0.5 - (grid - edge) * sign / (2 * soft), 0, 1)

    alpha = (ramp(xx, u0, -1) * ramp(xx, u1, +1)
             * ramp(yy, v0, -1) * ramp(yy, v1, +1))
    paint = np.array([40, 60, 200], float)
    imgf = img.astype(float) * (1 - alpha[..., None])         + paint * alpha[..., None]
    f = _fitmod()
    e = f.subpixel_edge_frame(imgf.astype(np.uint8))
    assert e is not None
    assert abs((e["e_hi"] - e["e_lo"]) - (u1 - u0)) < 0.3
    assert abs((e["e_bot"] - e["e_top"]) - (v1 - v0)) < 0.3
    # linear ramp: the 20%-80% width is 0.6 * 2 * soft
    assert abs(e["lam_w"] - 0.6 * 2 * soft) < 0.3
    assert abs(e["lam_h"] - 0.6 * 2 * soft) < 0.3


def test_lambda_correction_direction_and_formula(tmp_path):
    f, frames, view = _target_frames()
    assert view["role"] == "front_main"
    t_sample = dict(depth_m=frames[0]["target_depth_m"],
                    observed_bbox=frames[0]["target_bbox"])
    t_row = {}
    recs = [dict(frame=fr["frame"]) for fr in frames]
    f._apply_lambda_observation(recs, view, t_sample, t_row)
    assert t_row["lambda_mode"] == "lambda50"
    assert t_sample["obs_mode"] == "lambda50"
    # hard-edge synthetic frames: the step profile spreads the three
    # level crossings across the single boundary pixel, so lambda is
    # the interpolation span (0.6 px), not zero.
    lam_step = 0.6
    assert t_sample["lambda_width_px"] == pytest.approx(lam_step, abs=0.05)
    d = float(t_sample["depth_m"])
    fx_decl = float(view["fx"])
    b = f.LAMBDA_B_ROLE["front_main"]
    assert t_sample["lambda_correction_px"] == pytest.approx(
        -b * lam_step * fx_decl / d, abs=1e-9)
    obs = np.asarray(t_sample["observed_bbox"], float)
    assert obs[1] > obs[0] and obs[3] > obs[2]
    # identical hard-edge frames: the pose-level corrected width equals
    # the per-frame 50% width minus b * lambda * fx_decl / d.
    e0 = f.subpixel_edge_frame(frames[0]["frame"])
    w50 = e0["e_hi"] - e0["e_lo"] - 1.0
    expected_w = w50 - b * lam_step * fx_decl / d
    assert (obs[1] - obs[0]) == pytest.approx(expected_w, abs=1e-9)
    # a positive lambda widens the observation by |b| * lam * fx / d
    lam = 2.0
    widened = (obs[1] - obs[0]) - b * lam * fx_decl / d
    assert widened > (obs[1] - obs[0])


def test_load_attempt_lambda_measurement(tmp_path):
    f, frames, _ = _target_frames()
    att = tmp_path / "attempt"
    (att / "probe.frames").mkdir(parents=True)
    (att / "attempt_manifest.json").write_text(
        json.dumps({"site": "S1"}), encoding="utf-8")
    (att / "probe.json").write_text(json.dumps({
        "calibration": {"roles": ["front_main"], "saved": 3,
                        "frames_per_pose": 3,
                        "poses": [{"station_m": 10.0, "lateral_m": 0.0,
                                   "yaw_deg": 0.0}]},
    }), encoding="utf-8")
    lines = [{"role": role, "width_m": 0.12,
              "nodes": [[x, lat, 0.0] for x in (6.0, 12.0, 18.0, 24.0)],
              "truth_points": []}
             for role, lat in (("left", 0.9), ("right", -2.7))]
    (att / "probe.built.json").write_text(
        json.dumps({"scene": "s", "lines": lines}), encoding="utf-8")
    for i, rec in enumerate(frames):
        np.savez_compressed(
            att / "probe.frames" / f"frame_000_front_main_{i:02d}.npz",
            frame=rec["frame"], pos=rec["pos"], heading=rec["heading"],
            role="front_main", mount_offset=rec["mount_offset"],
            mount_fwd=rec["mount_fwd"], mount_up=rec["mount_up"],
            fov_deg=rec["fov_deg"], pose_station_m=10.0,
            pose_lateral_m=0.0, pose_yaw_deg=0.0,
            target_present=np.array(rec["target_present"]),
            target_bbox=rec["target_bbox"],
            target_depth_m=np.array(rec["target_depth_m"]),
            target_id=np.array(rec["target_id"]))
    samples, cal, meta, targets = f.load_attempt(
        att, target=True,
        target_measurement=f.TARGET_MEASUREMENT_SIZE_LAMBDA)
    assert samples == []
    assert len(targets) == 1
    assert targets[0]["measurement"] == "mesh_size_lambda"
    assert targets[0]["obs_mode"] == "lambda50"
    assert targets[0]["lambda_width_px"] == pytest.approx(0.6, abs=0.05)
    row = meta["target"]["samples"][0]
    assert row["accepted"] is True
    assert row["lambda_mode"] == "lambda50"
    assert meta["target"]["constants"]["lambda_b_role"] ==         f.LAMBDA_B_ROLE


def test_stage3p_four_site_lambda_measurement_passes():
    f, roles, true, gz, camera_dx, samples, targets, rows =         _stage3n_fixture()
    sites = list(f.STAGE3N_SITES)
    payload = f._analyze_stage3n(
        samples, targets, rows, roles, sites,
        {"attempts": ["synthetic"] * 4}, "stage3p",
        data_gate={"pass": True},
        target_measurement=f.TARGET_MEASUREMENT_SIZE_LAMBDA)
    assert payload["target_measurement"] == "mesh_size_lambda"
    assert payload["verdict"] == {
        "verdict": "CALIBRATED_STAGE3", "reason": "four_site_confirmation"}
    assert all(payload["criteria"].values())


def test_fit_multistart_selects_lowest_cost(monkeypatch):
    f = _fitmod()
    declared = f._role_fx("front_main")
    truth = declared * 0.95

    def fake_fit(_samples, _roles, *, init=None, **_kwargs):
        fx = float(init["fx_front_main"])
        return {"status": 1, "params": dict(init),
                "cost": abs(fx - truth), "nfev": 1, "bound_hit": []}

    monkeypatch.setattr(f, "fit", fake_fit)
    monkeypatch.setattr(
        f, "predict", lambda _samples, _params: [0.0] * len(_samples))
    out = f.fit_multistart(
        [{"pose_index": 0}], ["front_main"], targets=[], line_keep=set(),
        lateral=True)
    assert out["selected_factor"] == 0.95
    assert out["starts"][1]["cost"] == min(s["cost"] for s in out["starts"])
    assert out["fx_spread_ratio"]["front_main"] > 0.05
    assert out["starts"][0]["params"]["cam_dx_off"] == 0.0


def test_size_target_residuals_use_three_metre_components():
    f = _fitmod()
    role = "front_main"
    fx, cx = f._role_fx(role) * 0.97, 268.0
    target = _synthetic_target(role, 0, 14.0, 0.0, fx, cx)
    params = {f"fx_{role}": fx, f"cx_{role}": cx}
    out = f.target_residuals(
        [target], params, weight=1.0,
        measurement=f.TARGET_MEASUREMENT_SIZE)
    assert out.shape == (3,)
    assert np.allclose(out, 0.0, atol=1e-9)
    moved = f.target_residuals(
        [target], {f"fx_{role}": fx * 1.05, f"cx_{role}": cx},
        weight=1.0, measurement=f.TARGET_MEASUREMENT_SIZE)
    # A larger fx predicts a larger box, so the observed-minus-predicted
    # width/height terms become negative while the centre stays put.
    assert moved[0] < -0.02 and moved[1] < -0.02
    assert moved[2] == pytest.approx(0.0, abs=1e-9)
    bad = dict(target)
    bad["corners"] = np.full((8, 3), np.nan)
    invalid = f.target_residuals(
        [bad], params, weight=1.0,
        measurement=f.TARGET_MEASUREMENT_SIZE)
    assert invalid.shape == (3,)
    assert np.allclose(invalid, f.TARGET_INVALID_M)
