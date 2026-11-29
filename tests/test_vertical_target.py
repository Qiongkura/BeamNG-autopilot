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


def test_rasterize_mesh_materials_occludes_blue_behind_dark():
    m = _mod()
    # Two overlapping screen triangles; the nearer one decides the pixel.
    polys = np.asarray([
        [[2.0, 2.0], [12.0, 2.0], [7.0, 12.0]],   # blue at z=5
        [[2.0, 2.0], [12.0, 2.0], [7.0, 12.0]],   # dark at z=3
    ])
    depths = np.asarray([[5.0, 5.0, 5.0], [3.0, 3.0, 3.0]])
    blue = np.asarray([True, False])
    mask = m.rasterize_mesh_materials(polys, depths, blue, (20, 20))
    assert mask.sum() == 0
    # Reversing depth reveals the blue triangle.
    mask2 = m.rasterize_mesh_materials(
        polys, np.asarray([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]]),
        blue, (20, 20))
    assert mask2.sum() > 0


def test_panel_mesh_visible_uses_blue_material_and_side_normal():
    m = _mod()
    spec = m.PANEL_ASSETS[m.DEFAULT_PANEL_ASSET]
    lo = np.asarray(spec["min"], float)
    hi = np.asarray(spec["max"], float)
    # One blue +x wall and one blue top face.  The top is material-blue
    # but must be excluded by the side-wall normal rule.
    wall = np.asarray([
        [[hi[0], lo[1], lo[2] + 0.2],
         [hi[0], hi[1], lo[2] + 0.2],
         [hi[0], hi[1], hi[2] - 0.2]],
        [[hi[0], lo[1], lo[2] + 0.2],
         [hi[0], hi[1], hi[2] - 0.2],
         [hi[0], lo[1], hi[2] - 0.2]],
    ])
    roof = np.asarray([
        [[lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
         [hi[0], hi[1], hi[2]]],
    ])
    mesh = {
        "asset": m.DEFAULT_PANEL_ASSET,
        "triangles": np.concatenate([wall, roof]),
        "materials": np.asarray([m.PANEL_ASSETS[m.DEFAULT_PANEL_ASSET]
                                 ["blue_material"]] * 3),
        "blue_material": m.PANEL_ASSETS[m.DEFAULT_PANEL_ASSET]
        ["blue_material"],
        "blue_normal_z_max": 0.5,
    }
    corners = m.panel_corners(np.zeros(3), 0.0)
    vis = m.panel_mesh_visible(mesh, corners, (20.0, 0.0, 20.0),
                               yaw_deg=0.0)
    assert len(vis["triangles"]) == 3
    assert int(vis["blue"].sum()) == 2
    # The roof triangle is the one whose world normal is +z.
    nz = np.abs(np.cross(vis["triangles"][:, 1] - vis["triangles"][:, 0],
                         vis["triangles"][:, 2] - vis["triangles"][:, 0]))
    assert nz.shape == (3, 3)
    assert not bool(vis["blue"][-1])


def test_uniform_blue_panel_asset_matches_scaled_cube():
    m = _mod()
    spec = m.PANEL_ASSETS["uniform_blue_panel_v1"]
    sx, sy, sz = spec["scale"]
    assert np.allclose(spec["min"], (-sx / 2, -sy / 2, 0.0))
    assert np.allclose(spec["max"], (sx / 2, sy / 2, sz))
    corners = m.panel_corners(np.zeros(3), 0.0, "uniform_blue_panel_v1")
    assert np.allclose(corners.min(axis=0), spec["min"])
    assert np.allclose(corners.max(axis=0), spec["max"])
    assert spec["blue_material"] == "BlankWhite-material"
    assert spec["blue_normal_z_max"] == 1.0
    assert spec["instance_color"] == "0 0 1 1"
    spec2 = m.PANEL_ASSETS["uniform_blue_panel_v2"]
    sx, sy, sz = spec2["scale"]
    assert np.allclose(spec2["min"], (-sx, -sy, 0.0))
    assert np.allclose(spec2["max"], (sx, sy, 2.0 * sz))
    corners = m.panel_corners(np.zeros(3), 0.0, "uniform_blue_panel_v2")
    assert np.allclose(corners.min(axis=0), spec2["min"])
    assert np.allclose(corners.max(axis=0), spec2["max"])
    assert spec2["blue_material"] == "m_plaster_worn_01"
    assert spec2["instance_color"] == "0 0 1 1"


def test_uniform_blue_panel_v3_defers_instance_color_to_post_load():
    m = _mod()
    v2 = m.PANEL_ASSETS["uniform_blue_panel_v2"]
    v3 = m.PANEL_ASSETS["uniform_blue_panel_v3"]
    for key in ("shape", "scale", "min", "max", "mesh_path", "mesh_sha256",
                "mesh_geometries", "blue_material", "blue_normal_z_max"):
        assert v3[key] == v2[key]
    assert "instance_color" not in v3
    assert "use_instance_render_data" not in v3
    assert v3["instance_color_post"] == "0 0 1 1"
    assert v3["use_instance_render_data_post"] is True
    corners = m.panel_corners(np.zeros(3), 0.0, "uniform_blue_panel_v3")
    assert np.allclose(corners.min(axis=0), v3["min"])
    assert np.allclose(corners.max(axis=0), v3["max"])


def test_uniform_blue_sphere_is_centimetre_asset_scaled_to_metres():
    m = _mod()
    spec = m.PANEL_ASSETS["uniform_blue_sphere_v1"]
    assert spec["scale"] == (2.6, 2.6, 2.6)
    # Local radius is 50 cm; x0.01 unit x2.6 scene scale => 1.3 m.
    assert np.allclose(spec["min"], (-1.3, -1.3, -1.3))
    assert np.allclose(spec["max"], (1.3, 1.3, 1.3))
    assert spec["blue_material"] == "m_arrow_floating"
    assert spec["instance_color_post"] == "0 0 1 1"
    assert "instance_color" not in spec
    corners = m.panel_corners(np.zeros(3), 0.0, "uniform_blue_sphere_v1")
    assert np.allclose(corners.min(axis=0), spec["min"])
    assert np.allclose(corners.max(axis=0), spec["max"])


def test_load_panel_mesh_applies_dae_unit_meter(tmp_path, monkeypatch):
    m = _mod()
    dae = b"""<?xml version='1.0' encoding='utf-8'?>
<COLLADA xmlns='http://www.collada.org/2005/11/COLLADASchema'
         version='1.4.1'><asset><unit name='centimeter' meter='0.01'/>
<up_axis>Z_UP</up_axis></asset><library_geometries><geometry id='g-mesh'>
<mesh><source id='pos'><float_array id='a' count='9'>
0 0 0 50 0 0 0 50 0</float_array><technique_common><accessor count='3'
stride='3'><param name='X' type='float'/><param name='Y' type='float'/>
<param name='Z' type='float'/></accessor></technique_common></source>
<vertices id='v'><input semantic='POSITION' source='#pos'/></vertices>
<triangles material='m_blue' count='1'>
<input semantic='VERTEX' source='#v' offset='0'/><p>0 1 2</p>
</triangles></mesh></geometry></library_geometries></COLLADA>"""
    import hashlib
    import zipfile
    home = tmp_path / "BeamNG"
    (home / "content").mkdir(parents=True)
    with zipfile.ZipFile(home / "content" / "art_shapes.zip", "w") as zf:
        zf.writestr("art/shapes/test.dae", dae)
    spec = {
        "shape": "x", "min": (0, 0, 0), "max": (1, 1, 1),
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": "art/shapes/test.dae",
        "mesh_sha256": hashlib.sha256(dae).hexdigest(),
        "mesh_geometries": ("g-mesh",),
        "blue_material": "m_blue",
        "blue_normal_z_max": 1.0,
        "scale": (2.0, 2.0, 2.0),
    }
    monkeypatch.setitem(m.PANEL_ASSETS, "synthetic_cm", spec)
    mesh = m.load_panel_mesh("synthetic_cm", beamng_home=home)
    assert mesh["unit_meter"] == 0.01
    assert np.allclose(mesh["triangles"][0],
                       [[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])


def test_modular_blue_instance_is_same_geometry_with_instance_color():
    m = _mod()
    base = m.PANEL_ASSETS["modular_01_blue"]
    inst = m.PANEL_ASSETS["modular_01_blue_instance"]
    for key in ("shape", "min", "max", "mesh_path", "mesh_sha256",
                "mesh_geometries", "blue_material", "blue_normal_z_max"):
        assert inst[key] == base[key]
    assert "scale" not in inst
    assert base.get("instance_color") is None
    assert inst["instance_color"] == "0 0 1 1"
    assert inst["use_instance_render_data"] is True


def test_load_panel_mesh_checks_sha_and_reads_zip(tmp_path, monkeypatch):
    m = _mod()
    dae = b"""<?xml version='1.0' encoding='utf-8'?>
<COLLADA xmlns='http://www.collada.org/2005/11/COLLADASchema'
         version='1.4.1'><library_geometries><geometry id='Mesh_3424-mesh'>
<mesh><source id='pos'><float_array id='a' count='9'>
0 0 0 1 0 0 0 1 0</float_array><technique_common><accessor count='3'
stride='3'><param name='X' type='float'/><param name='Y' type='float'/>
<param name='Z' type='float'/></accessor></technique_common></source>
<vertices id='v'><input semantic='POSITION' source='#pos'/></vertices>
<triangles material='si_metal_roof-material' count='1'>
<input semantic='VERTEX' source='#v' offset='0'/><p>0 1 2</p>
</triangles></mesh></geometry></library_geometries></COLLADA>"""
    import hashlib
    import zipfile
    home = tmp_path / "BeamNG"
    (home / "content").mkdir(parents=True)
    zpath = home / "content" / "art_shapes.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("art/shapes/objects/modular_container/modular_01_blue.dae",
                    dae)
    spec = {
        "shape": "x", "min": (0, 0, 0), "max": (1, 1, 1),
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": "art/shapes/objects/modular_container/modular_01_blue.dae",
        "mesh_sha256": hashlib.sha256(dae).hexdigest(),
        "mesh_geometries": ("Mesh_3424-mesh",),
        "blue_material": "si_metal_roof-material",
        "blue_normal_z_max": 0.5,
        "scale": (2.0, 0.5, 3.0),
    }
    monkeypatch.setitem(m.PANEL_ASSETS, "synthetic_panel", spec)
    mesh = m.load_panel_mesh("synthetic_panel", beamng_home=home)
    assert mesh["triangles"].shape == (1, 3, 3)
    assert mesh["materials"][0] == "si_metal_roof-material"
    # The mesh parser applies the declared scene scale, so the returned
    # triangles match the asset's scaled local AABB.
    assert np.allclose(mesh["triangles"][0],
                       [[0, 0, 0], [2, 0, 0], [0, 0.5, 0]])
    assert mesh["scale"] == (2.0, 0.5, 3.0)
    bad = dict(spec)
    bad["mesh_sha256"] = "0" * 64
    monkeypatch.setitem(m.PANEL_ASSETS, "bad_panel", bad)
    with np.testing.assert_raises(ValueError):
        m.load_panel_mesh("bad_panel", beamng_home=home)


def test_local_blue_panel_asset_loads_from_repo_zip():
    m = _mod()
    spec = m.PANEL_ASSETS["local_blue_panel_v1"]
    assert spec["scale"] == (1.0, 1.0, 1.0)
    assert np.allclose(spec["min"], (-1.6, -0.2, 0.0))
    assert np.allclose(spec["max"], (1.6, 0.2, 2.6))
    assert spec["blue_material"] == "m5_calibration_blue"
    assert spec["materials_vfs_path"] ==         "/art/shapes/m5_calibration/main.materials.json"
    assert "instance_color" not in spec
    assert spec["local_mod_sha256"] == \
        "f957f1b7210ac82971e6a030405aae3742a978d1bd9012158e88c41e58d41ef5"
    mesh = m.load_panel_mesh("local_blue_panel_v1")
    assert mesh["triangles"].shape == (12, 3, 3)
    assert set(mesh["materials"]) == {"m5_calibration_blue"}
    assert np.allclose(mesh["triangles"].reshape(-1, 3).min(axis=0),
                       spec["min"])
    assert np.allclose(mesh["triangles"].reshape(-1, 3).max(axis=0),
                       spec["max"])


def test_ensure_local_mod_stages_and_reuses(tmp_path):
    m = _mod()
    (tmp_path / "current" / "mods").mkdir(parents=True)
    first = m.ensure_local_mod("local_blue_panel_v1", tmp_path)
    assert first["required"] is True and first["staged"] is True
    assert first["reused"] is False
    dst = tmp_path / "current" / "mods" / "m5_calibration_target.zip"
    assert dst.is_file()
    assert first["sha256"] == \
        "f957f1b7210ac82971e6a030405aae3742a978d1bd9012158e88c41e58d41ef5"
    second = m.ensure_local_mod("local_blue_panel_v1", tmp_path)
    assert second["reused"] is True
    assert second["sha256"] == first["sha256"]


def test_ensure_local_mod_refuses_to_overwrite_different_file(tmp_path):
    m = _mod()
    (tmp_path / "current" / "mods").mkdir(parents=True)
    dst = tmp_path / "current" / "mods" / "m5_calibration_target.zip"
    dst.write_bytes(b"not the declared mod")
    with np.testing.assert_raises(ValueError):
        m.ensure_local_mod("local_blue_panel_v1", tmp_path)
    assert dst.read_bytes() == b"not the declared mod"
