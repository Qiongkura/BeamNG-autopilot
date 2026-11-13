# -*- coding: utf-8 -*-
"""Stage 3 竖直目标测量核心：蓝色掩码、图像框、IoU、米制边残差。"""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "m5_vertical_target_test", str(ROOT / "scripts" / "m5_vertical_target.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _canvas_with_rect(u0=100, u1=180, v0=150, v1=250):
    rgb = np.full((403, 536, 3), 128, np.uint8)
    rgb[v0:v1 + 1, u0:u1 + 1] = (30, 60, 200)
    return rgb


def test_bbox_array_uses_fixed_order_and_center():
    m = _mod()
    bbox = {k: [float(i), float(i + 1), float(i + 2)]
            for i, k in enumerate(m.TARGET_BBOX_ORDER)}
    arr = m.bbox_array(bbox)
    assert arr.shape == (8, 3)
    assert np.allclose(arr[0], [0, 1, 2])
    assert np.allclose(arr[7], [7, 8, 9])
    assert np.allclose(m.bbox_center(arr), arr.mean(axis=0))
    assert m.bbox_depth(np.zeros(3), arr) == np.linalg.norm(arr.mean(axis=0))
    with np.testing.assert_raises(ValueError):
        m.bbox_array({"front_bottom_left": [0, 0, 0]})


def test_blue_mask_and_bbox_are_single_blob():
    m = _mod()
    rgb = _canvas_with_rect()
    mask = m.blue_mask(rgb)
    assert mask.sum() == 81 * 101
    box = m.mask_bbox(mask)
    assert box == (100.0, 180.0, 150.0, 250.0)

    # A second, smaller blue blob must not widen the target box.
    rgb[20:30, 20:30] = (30, 60, 200)
    assert m.mask_bbox(m.blue_mask(rgb)) == box


def test_grey_scene_has_no_target():
    m = _mod()
    rgb = np.full((403, 536, 3), 128, np.uint8)
    assert m.mask_bbox(m.blue_mask(rgb)) is None


def test_iou_and_edge_errors_zero_on_exact_box():
    m = _mod()
    box = (100.0, 180.0, 150.0, 250.0)
    assert m.bbox_iou(box, box) == 1.0
    assert m.bbox_iou(box, (300.0, 340.0, 300.0, 340.0)) == 0.0
    err = m.edge_errors_m(box, box, depth_m=18.0, fx=300.0)
    assert np.allclose(err, 0.0)


def test_evaluate_target_reports_iou_and_metric_errors():
    m = _mod()
    rgb = _canvas_with_rect()
    box = (100.0, 180.0, 150.0, 250.0)
    good = m.evaluate_target(rgb, box, depth_m=18.0, fx=300.0)
    assert good["ok"] is True
    assert good["iou"] == 1.0
    assert np.allclose(good["errors_m"], 0.0)

    shifted = (105.0, 185.0, 150.0, 250.0)
    partial = m.evaluate_target(rgb, shifted, depth_m=18.0, fx=300.0)
    assert partial["reason"] in ("target_iou", "ok")
    if partial["ok"]:
        assert abs(partial["errors_m"][0] - (-5.0 * 18.0 / 300.0)) < 1e-9

    absent = m.evaluate_target(np.full((403, 536, 3), 128, np.uint8),
                               box, depth_m=18.0, fx=300.0)
    assert absent["ok"] is False
    assert absent["reason"] == "no_target"


def test_panel_corners_are_complete_known_bbox():
    m = _mod()
    spec = m.PANEL_ASSETS[m.DEFAULT_PANEL_ASSET]
    lo = np.asarray(spec["min"], float)
    hi = np.asarray(spec["max"], float)
    pos = np.array([10.0, 20.0, 30.0])
    corners = m.panel_corners(pos, 0.0)
    assert corners.shape == (8, 3)
    assert np.allclose(corners.min(axis=0), pos + lo)
    assert np.allclose(corners.max(axis=0), pos + hi)
    assert np.allclose(corners[0], pos + [hi[0], hi[1], lo[2]])
    assert np.allclose(corners[4], pos + [lo[0], hi[1], lo[2]])


def test_panel_pose_places_bottom_on_ground_and_faces_road():
    m = _mod()
    p, yaw = m.panel_pose([300.0, 700.0, 100.0], [0.0, 1.0],
                          35.0, 2.0, ground_z=101.5)
    assert p[0] == 298.0
    assert p[1] == 735.0
    assert p[2] > 101.5
    corners = m.panel_corners(p, yaw)
    assert np.isclose(corners[:, 2].min(), 101.5)
    assert np.isclose((corners[:, 2].max() - corners[:, 2].min()),
                      m.PANEL_ASSETS[m.DEFAULT_PANEL_ASSET]["max"][2]
                      - m.PANEL_ASSETS[m.DEFAULT_PANEL_ASSET]["min"][2])


def test_panel_yaw_is_recoverable_from_corners():
    m = _mod()
    for yaw in (0.0, 47.0, -128.0):
        corners = m.panel_corners(np.zeros(3), yaw)
        got = m.panel_yaw_deg(corners)
        assert np.isclose(np.mod(got - yaw + 180.0, 360.0), 180.0,
                          atol=1e-6)


def test_visible_panel_faces_follow_camera_side():
    m = _mod()
    corners = m.panel_corners(np.zeros(3), 0.0)
    cases = {
        (10.0, 0.0, 0.0): {"front"},
        (-10.0, 0.0, 0.0): {"rear"},
        (0.0, 10.0, 0.0): {"left"},
        (0.0, -10.0, 0.0): {"right"},
        (0.0, 0.0, 10.0): {"top"},
        (0.0, 0.0, -10.0): {"bottom"},
        (10.0, 10.0, 10.0): {"front", "left", "top"},
    }
    for cam, expected in cases.items():
        got = m.visible_panel_faces(corners, cam, yaw_deg=0.0)
        assert {f["name"] for f in got} == expected, (cam, got)


def test_visible_face_polygons_match_corner_indices():
    m = _mod()
    corners = m.panel_corners(np.zeros(3), 0.0)
    faces = {f["name"]: f for f in m.visible_panel_faces(
        corners, (10.0, 10.0, 10.0), yaw_deg=0.0)}
    for name in ("front", "left", "top"):
        idx = list(m.PANEL_FACES[name]["indices"])
        assert np.allclose(faces[name]["points"], corners[idx])


def test_rasterize_face_polygons_and_mask_iou():
    m = _mod()
    square = np.array([[10.0, 10.0], [50.0, 10.0],
                       [50.0, 50.0], [10.0, 50.0]])
    mask = m.rasterize_face_polygons([square], (80, 80))
    assert mask.sum() == 41 * 41
    assert m.mask_iou(mask, mask) == 1.0
    shifted = m.rasterize_face_polygons([square + [5.0, 0.0]], (80, 80))
    assert 0.0 < m.mask_iou(mask, shifted) < 1.0
    with np.testing.assert_raises(ValueError):
        m.mask_iou(mask, mask[:10])


def test_contour_arc_distances_zero_on_identical_rectangles():
    m = _mod()
    mask = np.zeros((140, 160), bool)
    mask[30:111, 40:121] = True
    contour = m.outer_contour(mask)
    assert contour is not None and len(contour) >= 20
    out = m.contour_arc_distances(contour, contour)
    assert out is not None
    assert out.shape == (4,)
    assert np.allclose(out, 0.0)


def test_contour_arc_distances_increase_with_shift():
    m = _mod()
    a = np.zeros((140, 160), bool)
    a[30:111, 40:121] = True
    b = np.zeros_like(a)
    b[30:111, 45:126] = True
    oa, ob = m.outer_contour(a), m.outer_contour(b)
    out = m.contour_arc_distances(oa, ob)
    assert out is not None
    assert float(out.max()) > 2.0
    assert float(np.median(out)) > 1.0


def test_contour_arc_distances_reject_degenerate_inputs():
    m = _mod()
    tiny = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    assert m.contour_arc_distances(tiny, tiny) is None
    line = np.column_stack([np.arange(30.0), np.zeros(30)])
    assert m.contour_arc_distances(line, line) is None
