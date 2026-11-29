# -*- coding: utf-8 -*-
"""相机-渲染标定：反投影往返、合成线偏移、LOSO 判定与路径保护。"""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_camera_render_calibration_test",
        str(ROOT / "scripts" / "m5_camera_render_calibration.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cam(m):
    from beamng_autopilot.vision.projection import CameraModel
    pitch = np.deg2rad(-2.0)
    return CameraModel(
        offset=np.array([0.0, 1.5, 1.4]),
        fwd_local=np.array([0.0, np.cos(pitch), np.sin(pitch)]),
        up_local=np.array([0.0, 0.0, 1.0]),
        fov_deg=65.0, width=536, height=403)


def _nodes(lat=0.0, x0=5.0, x1=25.0, n=21):
    return np.array([[x, lat, 0.0] for x in np.linspace(x0, x1, n)])


def _sample(m, site, role, lat, *, fx, cx, frames=2):
    """用真相机把线中心投影成像素，构造一条 site/role 的样本。"""
    cam = _cam(m)
    nodes = _nodes(lat)
    normal = np.array([0.0, 1.0])
    u, v, ok = m._project(cam, [0, 0, 0], 0.0, nodes, fx, cx)
    assert ok.all()
    # 每个节点取它到下一点之间的若干像素（都在线中心上）。
    out = []
    for frame in range(frames):
        pixels, owner = [], []
        for k in range(len(nodes) - 1):
            for t in np.linspace(0.0, 1.0, 20):
                p = nodes[k] * (1 - t) + nodes[k + 1] * t
                pu, pv, pok = m._project(cam, [0, 0, 0], 0.0,
                                         p[None, :], fx, cx)
                if pok[0]:
                    pixels.append([pu[0], pv[0]])
                    owner.append(k)
        out.append({
            "site": site, "role": role, "frame": f"f{frame}",
            "cam": cam, "pos": np.zeros(3), "heading": 0.0,
            "nodes": nodes[:-1], "normal": normal, "z_plane": 0.0,
            "pixels": np.asarray(pixels, float),
            "pixel_node": np.asarray(owner, np.int32),
        })
    return out


def test_project_backproject_roundtrip():
    m = _mod()
    cam = _cam(m)
    pixels = np.array([[268.0, 201.5], [100.0, 300.0], [400.0, 350.0]])
    world = m.back_project(cam, [0, 0, 0], 0.0, pixels, 0.0,
                           fx=cam.fx, cx=cam.cx)
    assert np.isfinite(world).all()
    assert np.allclose(world[:, 2], 0.0, atol=1e-9)
    u, v, ok = m._project(cam, [0, 0, 0], 0.0, world, cam.fx, cam.cx)
    assert ok.all()
    assert np.allclose(u, pixels[:, 0], atol=1e-6)
    assert np.allclose(v, pixels[:, 1], atol=1e-6)


def test_measure_synthetic_offset_recovers_rendered_line():
    m = _mod()
    cam = _cam(m)
    nodes = _nodes(0.0)
    normal = np.array([0.0, 1.0])
    # 画一条世界 y=+0.5 m 的橙线，再按节点投影建 patch。
    offset_nodes = nodes.copy()
    offset_nodes[:, :2] += normal * 0.5
    u, v, ok = m._project(cam, [0, 0, 0], 0.0, offset_nodes,
                          cam.fx, cam.cx)
    assert ok.all()
    rgb = np.zeros((403, 536, 3), np.uint8)
    pts = np.column_stack([u, v]).astype(np.int32)
    cv2.polylines(rgb, [pts], False, (255, 128, 0), 3)
    paint_v, paint_u = np.nonzero(m.X.paint_mask(rgb))
    paint = np.column_stack([paint_u, paint_v]).astype(float)
    assert len(paint) > 50
    nu, nv, nok = m._project(cam, [0, 0, 0], 0.0, nodes,
                             cam.fx, cam.cx)
    assert nok.all()
    chunks, owner = [], []
    for k in range(len(nodes)):
        depth = float(nodes[k, 0])
        radius = float(np.clip(m.RADIUS_M * cam.fx / depth + 4.0, 12.0, 80.0))
        d2 = (paint[:, 0] - nu[k]) ** 2 + (paint[:, 1] - nv[k]) ** 2
        near = np.flatnonzero(d2 <= radius * radius)
        if len(near) >= m.MIN_PIXELS_PER_NODE:
            chunks.append(paint[near])
            owner.append(np.full(len(near), k, np.int32))
    sample = {
        "site": "S", "role": "left", "frame": "f0", "cam": cam,
        "pos": np.zeros(3), "heading": 0.0, "nodes": nodes,
        "normal": normal, "z_plane": 0.0,
        "pixels": np.concatenate(chunks),
        "pixel_node": np.concatenate(owner),
    }
    got = m.measure_frame(sample, {"fx": cam.fx, "cx": cam.cx,
                                   "gz_off": 0.0})
    assert got == pytest.approx(0.5, abs=0.03)


def test_fit_synthetic_exact_residual_but_degenerate():
    """合成真值可把残差压到 0，但 fx/gz 不唯一——这正是退化的证据。"""
    m = _mod()
    true_fx, true_cx = 360.0, 295.0
    samples = []
    for i, site in enumerate(m.SITES):
        for role, lat in (("left", 0.9 + 0.2 * i),
                          ("right", -2.7 + 0.2 * i)):
            samples.extend(_sample(m, site, role, lat,
                                   fx=true_fx, cx=true_cx))
    rec = m.fit(samples, m.PRIMARY, m.SITES)
    assert rec["status"] in (1, 2, 3, 4)
    assert rec["train_abs_median"] < 0.02
    # 真值不是唯一解：同一批数据可用不同 fx/gz 精确拟合。
    assert rec["condition_number"] > m.COND_MAX
    pred = m.predict(samples, rec["params"])
    assert all(v is not None and abs(v) < 0.02 for v in pred.values())


def test_guard_refuses_pool_output():
    m = _mod()
    with pytest.raises(SystemExit):
        m._check_out_path(ROOT / "logs" / "m5_seg" / "proving_pool" / "x.json")
    with pytest.raises(SystemExit):
        m._check_out_path(ROOT / "logs" / "m5_seg" / "proving_capture" / "x.json")


def _fold(median, maximum, cond=10.0, bound_hit=None, params=None):
    return {
        "held_out": "S1",
        "held_abs_median": median,
        "held_abs_max": maximum,
        "condition_number": cond,
        "bound_hit": bound_hit or [],
        "params": params or {"fx": 316.0, "cx": 268.0, "gz_off": 0.0},
    }


def test_verdict_calibrated_and_not_calibrated():
    m = _mod()
    folds = [_fold(0.05, 0.08), _fold(0.06, 0.09),
             _fold(0.04, 0.07), _fold(0.05, 0.10)]
    stable = {"status": "stable", "ranges": {}, "reasons": []}
    assert m._verdict(folds, stable, m.PRIMARY)["verdict"] == "CALIBRATED"
    folds[0]["held_abs_median"] = 0.15
    assert m._verdict(folds, stable, m.PRIMARY)["verdict"] == "NOT_CALIBRATED"


def test_verdict_not_identified_and_degenerate():
    m = _mod()
    stable = {"status": "stable", "ranges": {}, "reasons": []}
    folds = [_fold(0.25, 0.30), _fold(0.01, 0.02),
             _fold(0.01, 0.02), _fold(0.01, 0.02)]
    assert m._verdict(folds, stable, m.PRIMARY)["verdict"] == "NOT_IDENTIFIED"
    folds = [_fold(0.01, 0.02, bound_hit=["fx"]),
             _fold(0.01, 0.02), _fold(0.01, 0.02), _fold(0.01, 0.02)]
    assert m._verdict(folds, stable, m.PRIMARY)["verdict"] == "NOT_IDENTIFIED"
    folds = [_fold(0.01, 0.02, cond=1e5),
             _fold(0.01, 0.02), _fold(0.01, 0.02), _fold(0.01, 0.02)]
    assert m._verdict(folds, stable, m.PRIMARY)["verdict"] == "DEGENERATE"


def test_verdict_unknown_when_fold_missing():
    m = _mod()
    stable = {"status": "stable", "ranges": {}, "reasons": []}
    folds = [_fold(None, None), _fold(0.01, 0.02),
             _fold(0.01, 0.02), _fold(0.01, 0.02)]
    assert m._verdict(folds, stable, m.PRIMARY)["verdict"] == "UNKNOWN"


def _sens():
    spec = importlib.util.spec_from_file_location(
        "m5_camera_calibration_sensitivity_test",
        str(ROOT / "scripts" / "m5_camera_calibration_sensitivity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_samples(m, fx=360.0, cx=295.0):
    samples = []
    for i, site in enumerate(m.SITES):
        for role, lat in (("left", 0.9 + 0.2 * i),
                          ("right", -2.7 + 0.2 * i)):
            samples.extend(_sample(m, site, role, lat, fx=fx, cx=cx))
    return samples


def test_vp_constraint_is_applied_exactly():
    m = _mod()
    s = _sens()
    vp_u, yaw = 275.5, 1.44
    true_fx = 360.0
    true_cx = vp_u - true_fx * np.tan(np.deg2rad(yaw))
    samples = _synthetic_samples(m, fx=true_fx, cx=true_cx)
    rec = s._fit_vp(m, samples, s._keys(m), vp_u, yaw)
    assert rec["cx"] == pytest.approx(
        vp_u - rec["fx"] * np.tan(np.deg2rad(yaw)), abs=1e-9)
    assert rec["abs_median"] < 0.02


def test_fixed_fx_profile_reports_finite_values():
    m = _mod()
    s = _sens()
    samples = _synthetic_samples(m)
    profile = s.fixed_fx_profile(m, samples, [316.2916, 360.0])
    assert len(profile) == 2
    assert all(np.isfinite(p["abs_median"]) for p in profile)


def test_loso_fixed_fx_reports_finite_values():
    m = _mod()
    s = _sens()
    samples = _synthetic_samples(m)
    profile = s.loso_fixed_fx(m, samples, [316.2916, 360.0])
    assert len(profile) == 2
    assert all(np.isfinite(p["held_site_mean_abs_median"])
               for p in profile)
    assert all(set(p["sites"]) == set(m.SITES) for p in profile)
