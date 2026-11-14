"""Vertical-target measurement core for T16 calibration Stage 3.

The existing calibration experiments only see ground paint lines, so
``fx`` / ``gz`` / ``pitch`` can trade off along a flat ridge.  Stage 3
adds a parked, known 3D target: the blue body of a vehicle whose eight
bounding-box corners come from ``Vehicle.get_bbox()``.  This module is
the pure, game-free half:

* ``blue_mask``: isolate the target body colour (hue far from the
  orange proving-ground paint);
* ``mask_bbox`` / ``bbox_iou``: observed image box vs the box predicted
  from the known 3D corners;
* ``edge_errors_m``: convert the four box-edge errors to metres at the
  target depth, the same unit as the line residuals.

No BeamNG import, no camera model, no fitting.  The capture/fit wiring
is deliberately separate so this math can be tested with synthetic
images before any live run.
"""

from __future__ import annotations

import functools
import hashlib
import math
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]

try:  # optional speedup; pure NumPy fallback below
    from numba import njit
except Exception:  # noqa: BLE001 - numba is optional
    njit = None


BLUE_HUE_MIN = 95
BLUE_HUE_MAX = 135
BLUE_SAT_MIN = 120
BLUE_VAL_MIN = 30
MIN_TARGET_AREA_PX = 300

#: Static, built-in blue targets whose exact local AABB is read from the
#: shipped COLLADA mesh.  ``modular_01_blue`` is a modular container with
#: no vehicle wheels/mirrors, so its complete 3D bbox is a solid blue
#: surface rather than a loose vehicle bbox.  The values are the mesh's
#: position-source min/max in metres (x=length, y=width, z=height).
PANEL_ASSETS: dict[str, dict] = {
    "modular_01_blue": {
        "shape": ("art/shapes/objects/modular_container/"
                  "modular_01_blue.dae"),
        "min": (-1.670008, -1.281938, -0.07112306),
        "max": (1.670004, 1.282496, 2.650644),
        # Stage 3d: actual blue-painted side-wall fragments, not AABB
        # faces.  The mesh is read from the shipped archive and checked
        # against this hash before it can define a target observation.
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": ("art/shapes/objects/modular_container/"
                      "modular_01_blue.dae"),
        "mesh_sha256": ("62cb911e2209027e4133c85af4a4268e9d105a23"
                        "a7e056cb0a9730ca04e562ff"),
        "mesh_geometries": ("Mesh_3424-mesh", "Mesh_3981-mesh"),
        "blue_material": "si_metal_roof-material",
        "blue_normal_z_max": 0.5,
    },
    # Stage 3h: the known-visible modular blue container plus the shipped
    # instance-color path used by Stage 3f/3g.  Shape, unit scale, AABB and
    # the asset's own blue material stay unchanged; only the instance-color
    # options are added, isolating whether that path makes a TSStatic vanish.
    "modular_01_blue_instance": {
        "shape": ("art/shapes/objects/modular_container/"
                  "modular_01_blue.dae"),
        "min": (-1.670008, -1.281938, -0.07112306),
        "max": (1.670004, 1.282496, 2.650644),
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": ("art/shapes/objects/modular_container/"
                      "modular_01_blue.dae"),
        "mesh_sha256": ("62cb911e2209027e4133c85af4a4268e9d105a23"
                        "a7e056cb0a9730ca04e562ff"),
        "mesh_geometries": ("Mesh_3424-mesh", "Mesh_3981-mesh"),
        "blue_material": "si_metal_roof-material",
        "blue_normal_z_max": 0.5,
        "instance_color": "0 0 1 1",
        "use_instance_render_data": True,
    },
    # Stage 3f: a uniform blue calibration face built from a shipped
    # unit cube.  The DAE itself is white; the scene applies the shipped
    # instance-color path to paint it blue.  The scaled local AABB below
    # is what panel_pose/panel_corners and the mesh observation use.
    "uniform_blue_panel_v1": {
        "shape": "art/shapes/material_preview/cube_1m.dae",
        "scale": (3.2, 0.4, 2.6),
        "min": (-1.6, -0.2, 0.0),
        "max": (1.6, 0.2, 2.6),
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": "art/shapes/material_preview/cube_1m.dae",
        "mesh_sha256": ("8beb3183a2cdbd8ff83bef45519e2c0cb81c395"
                        "d71e4427f82c132a8b7e81122"),
        "mesh_geometries": ("cube_1m_c70_001-mesh",),
        "blue_material": "BlankWhite-material",
        "blue_normal_z_max": 1.0,
        "instance_color": "0 0 1 1",
        "use_instance_render_data": True,
    },
    # Stage 3g: same uniform face, but a shipped test cube under
    # ``common`` instead of the material-preview cube.  Stage 3f's
    # material-preview shape did not render in the scene.
    "uniform_blue_panel_v2": {
        "shape": "art/shapes/common/s_BAT_test_cube.dae",
        "scale": (1.6, 0.2, 1.3),
        "min": (-1.6, -0.2, 0.0),
        "max": (1.6, 0.2, 2.6),
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": "art/shapes/common/s_BAT_test_cube.dae",
        "mesh_sha256": ("6f4118f1cef183e7e3a4bc3900de777d16e0a44e"
                        "8f95572f6ce527c753c2d0a6"),
        "mesh_geometries": ("geom-s_BAT_test_cube",),
        "blue_material": "m_plaster_worn_01",
        "blue_normal_z_max": 1.0,
        "instance_color": "0 0 1 1",
        "use_instance_render_data": True,
    },
    # Stage 3i: same shipped cube and dimensions as v2, but the instance
    # color is applied *after* scenario load with the game's own
    # ``useInstanceRenderData`` + ``setField('instanceColor', 0, ...)``
    # sequence.  Creation-time instance options are omitted: Stage 3h showed
    # they make even a known-visible TSStatic disappear.
    "uniform_blue_panel_v3": {
        "shape": "art/shapes/common/s_BAT_test_cube.dae",
        "scale": (1.6, 0.2, 1.3),
        "min": (-1.6, -0.2, 0.0),
        "max": (1.6, 0.2, 2.6),
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": "art/shapes/common/s_BAT_test_cube.dae",
        "mesh_sha256": ("6f4118f1cef183e7e3a4bc3900de777d16e0a44e"
                        "8f95572f6ce527c753c2d0a6"),
        "mesh_geometries": ("geom-s_BAT_test_cube",),
        "blue_material": "m_plaster_worn_01",
        "blue_normal_z_max": 1.0,
        "instance_color_post": "0 0 1 1",
        "use_instance_render_data_post": True,
    },
    # Stage 3j candidate: a shipped low-poly test sphere whose material
    # (``m_arrow_floating``) declares ``instanceDiffuse``.  The DAE is
    # authored in centimetres (radius 0.5 m); scene scale 2.6 gives a
    # 2.6 m-diameter sphere.  Its silhouette is orientation-independent,
    # so it is a clean known-height stimulus if the instance colour works.
    "uniform_blue_sphere_v1": {
        "shape": "art/shapes/common/s_test_sphere_oct.dae",
        "scale": (2.6, 2.6, 2.6),
        "min": (-1.3, -1.3, -1.3),
        "max": (1.3, 1.3, 1.3),
        "mesh_zip": "content/art_shapes.zip",
        "mesh_path": "art/shapes/common/s_test_sphere_oct.dae",
        "mesh_sha256": ("e6a94cd15fd05e2940e68301f3cad0d777b260bb"
                        "ba832fd17241d67854ed6561"),
        "mesh_geometries": ("geom-s_test_sphere_oct",),
        "blue_material": "m_arrow_floating",
        "blue_normal_z_max": 1.0,
        "instance_color_post": "0 0 1 1",
        "use_instance_render_data_post": True,
    },
    # Stage 3k: a minimal local mod with a solid blue material.  Unlike
    # Stage 3f-3j this does not depend on instanceColor or on a shipped
    # material's lighting/emissive behaviour; the DAE and its
    # .materials.json are packaged together under assets/.
    "local_blue_panel_v1": {
        "shape": "art/shapes/m5_calibration/panel.dae",
        "scale": (1.0, 1.0, 1.0),
        "min": (-1.6, -0.2, 0.0),
        "max": (1.6, 0.2, 2.6),
        "mesh_zip": "assets/calibration_target/m5_calibration_target.zip",
        "mesh_path": "art/shapes/m5_calibration/panel.dae",
        "mesh_sha256": ("3079263bd3a4f570af895d4e6ec2b69f2745ef22"
                        "dcf1ee9c26cff4781005b32b"),
        "mesh_geometries": ("geom-m5_calibration_panel",),
        "blue_material": "m5_calibration_blue",
        "blue_normal_z_max": 1.0,
        # loadDirRec("art/") runs before zip mods are mounted, so this file
        # is in the VFS but is not registered automatically; the probe loads
        # it explicitly before the scene imports the panel.
        "materials_vfs_path": ("/art/shapes/m5_calibration/"
                               "main.materials.json"),
        "local_mod_zip": ("assets/calibration_target/"
                          "m5_calibration_target.zip"),
        "local_mod_sha256": ("f957f1b7210ac82971e6a030405aae3742a978d1"
                             "bd9012158e88c41e58d41ef5"),
    },
}
DEFAULT_PANEL_ASSET = "modular_01_blue"

#: Local AABB faces.  Vertex order follows ``panel_corners`` and is used
#: only for rasterisation; visibility is decided by the outward normal.
PANEL_FACES: dict[str, dict] = {
    "front": {"normal": (1.0, 0.0, 0.0), "indices": (0, 1, 3, 2)},
    "rear": {"normal": (-1.0, 0.0, 0.0), "indices": (4, 6, 7, 5)},
    "left": {"normal": (0.0, 1.0, 0.0), "indices": (0, 2, 6, 4)},
    "right": {"normal": (0.0, -1.0, 0.0), "indices": (1, 5, 7, 3)},
    "top": {"normal": (0.0, 0.0, 1.0), "indices": (2, 3, 7, 6)},
    "bottom": {"normal": (0.0, 0.0, -1.0), "indices": (0, 4, 5, 1)},
}

#: Stage 3c contour floors (pre-registered 2026-11-13).
MIN_CONTOUR_POINTS = 20
MIN_ARC_POINTS = 5

#: Fixed order for the eight points returned by BeamNGpy
#: ``Vehicle.get_bbox()``.  The order is part of the frame schema; never
#: rely on dict iteration order.
TARGET_BBOX_ORDER = (
    "front_bottom_left", "front_bottom_right",
    "front_top_left", "front_top_right",
    "rear_bottom_left", "rear_bottom_right",
    "rear_top_left", "rear_top_right",
)


def bbox_array(bbox: dict) -> np.ndarray:
    """``get_bbox()`` dict -> ``(8, 3)`` float array in fixed order."""
    missing = [k for k in TARGET_BBOX_ORDER if k not in bbox]
    if missing:
        raise ValueError(f"target bbox missing points: {missing}")
    return np.asarray([bbox[k] for k in TARGET_BBOX_ORDER], float)


def bbox_center(points: np.ndarray) -> np.ndarray:
    """Centre of an ``(8, 3)`` bbox point array."""
    arr = np.asarray(points, float)
    if arr.shape != (8, 3) or not np.isfinite(arr).all():
        raise ValueError("target bbox must be a finite (8, 3) array")
    return arr.mean(axis=0)


def bbox_depth(camera_pos: np.ndarray, points: np.ndarray) -> float:
    """Euclidean camera-to-bbox-centre distance in metres."""
    c = np.asarray(camera_pos, float)
    if c.shape != (3,):
        raise ValueError("camera_pos must be a 3-vector")
    return float(np.linalg.norm(bbox_center(points) - c))


def panel_pose(mid, direction, station_m: float, lateral_m: float,
               ground_z: float, yaw_offset_deg: float = 0.0,
               asset: str = DEFAULT_PANEL_ASSET) -> tuple[np.ndarray, float]:
    """World centre/origin and yaw for a static blue panel target.

    ``mid``/``direction`` are the site centre and unit road direction.
    The local mesh's z=min is placed on ``ground_z``; its x axis is the
    road direction.  Scene build and capture call this same helper, so
    the declared 8 corners and the rendered object share one pose.
    """
    if asset not in PANEL_ASSETS:
        raise KeyError(f"unknown panel asset: {asset}")
    d = np.asarray(direction, float)[:2]
    d = d / float(np.linalg.norm(d))
    left = np.array([-d[1], d[0]])
    p = np.asarray(mid, float)[:3].copy()
    p[:2] = p[:2] + d * float(station_m) + left * float(lateral_m)
    p[2] = float(ground_z) - float(PANEL_ASSETS[asset]["min"][2])
    yaw = -math.degrees(math.atan2(d[1], d[0])) - 90.0 \
        + float(yaw_offset_deg)
    return p, yaw


def panel_corners(pos, yaw_deg: float,
                  asset: str = DEFAULT_PANEL_ASSET) -> np.ndarray:
    """Eight world-space corners of a static panel, in bbox order.

    The order matches :data:`TARGET_BBOX_ORDER`: front = local +x,
    rear = local -x, left = local +y, right = local -y.
    """
    if asset not in PANEL_ASSETS:
        raise KeyError(f"unknown panel asset: {asset}")
    spec = PANEL_ASSETS[asset]
    lo = np.asarray(spec["min"], float)
    hi = np.asarray(spec["max"], float)
    local = np.asarray([
        [hi[0], hi[1], lo[2]], [hi[0], lo[1], lo[2]],
        [hi[0], hi[1], hi[2]], [hi[0], lo[1], hi[2]],
        [lo[0], hi[1], lo[2]], [lo[0], lo[1], lo[2]],
        [lo[0], hi[1], hi[2]], [lo[0], lo[1], hi[2]],
    ], float)
    yaw = math.radians(float(yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    out = local.copy()
    out[:, 0] = local[:, 0] * c - local[:, 1] * s
    out[:, 1] = local[:, 0] * s + local[:, 1] * c
    return out + np.asarray(pos, float)[None, :]


def panel_yaw_deg(corners: np.ndarray) -> float:
    """Recover the panel yaw from its eight world corners.

    Stage 3c fits frames that carry only ``target_bbox``; deriving yaw
    from the front/rear and left/right face centres avoids a new frame
    schema and keeps old attempts readable.
    """
    arr = np.asarray(corners, float)
    if arr.shape != (8, 3) or not np.isfinite(arr).all():
        raise ValueError("corners must be a finite (8, 3) array")
    front = arr[[0, 1, 2, 3]].mean(axis=0)
    rear = arr[[4, 5, 6, 7]].mean(axis=0)
    left = arr[[0, 2, 4, 6]].mean(axis=0)
    right = arr[[1, 3, 5, 7]].mean(axis=0)
    x_axis = front - rear
    y_axis = left - right
    if float(np.linalg.norm(x_axis[:2])) >= 1e-9:
        return float(math.degrees(math.atan2(x_axis[1], x_axis[0])))
    if float(np.linalg.norm(y_axis[:2])) >= 1e-9:
        return float(math.degrees(math.atan2(-y_axis[0], y_axis[1])))
    raise ValueError("degenerate panel corners: no yaw")


_COLLADA_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def _source_by_id(geometry: ET.Element, sid: str) -> np.ndarray:
    src = geometry.find(f".//c:source[@id='{sid}']", _COLLADA_NS)
    if src is None:
        raise ValueError(f"missing COLLADA source: {sid}")
    arr = src.find("c:float_array", _COLLADA_NS)
    acc = src.find("c:technique_common/c:accessor", _COLLADA_NS)
    if arr is None or acc is None:
        raise ValueError(f"incomplete COLLADA source: {sid}")
    n = int(acc.get("count") or 0)
    stride = len(acc.findall("c:param", _COLLADA_NS))
    values = np.fromstring((arr.text or "").strip(), sep=" ", dtype=float)
    if n <= 0 or stride <= 0 or values.size != n * stride:
        raise ValueError(f"bad COLLADA source: {sid}")
    return values.reshape(n, stride)


def load_panel_mesh(asset: str = DEFAULT_PANEL_ASSET,
                    beamng_home: str | Path | None = None) -> dict:
    """Read the target's blue-paint mesh from the shipped COLLADA asset.

    The returned arrays are in the asset's local frame, converted to scene
    metres: the DAE ``<unit meter=...>`` factor is applied first (some
    shipped test primitives are authored in centimetres), then the declared
    scene ``scale``.  The archive and DAE SHA-256 are checked before use; a
    missing/different asset is an ``invalid_mesh`` condition, never a reason
    to fall back to AABB faces or to silently skip the frame.
    """
    if asset not in PANEL_ASSETS:
        raise KeyError(f"unknown panel asset: {asset}")
    spec = PANEL_ASSETS[asset]
    if beamng_home is None:
        try:
            from beamng_autopilot import config
            homes = [config.BEAMNG_HOME, config.BEAMNG_TECH_HOME]
        except Exception:  # noqa: BLE001 - tests can pass beamng_home
            homes = []
    else:
        homes = [Path(beamng_home)]
    zip_path = None
    for home in homes:
        if home is None:
            continue
        cand = Path(home) / str(spec["mesh_zip"])
        if cand.is_file():
            zip_path = cand
            break
    if zip_path is None:
        # Stage 3k: local calibration mods live in the repository, not in
        # the game install.  Resolve relative to the project root.
        cand = ROOT / str(spec["mesh_zip"])
        if cand.is_file():
            zip_path = cand
    if zip_path is None:
        raise FileNotFoundError(
            f"target mesh archive not found: {spec['mesh_zip']}")
    with zipfile.ZipFile(zip_path) as zf:
        try:
            payload = zf.read(str(spec["mesh_path"]))
        except KeyError as exc:
            raise FileNotFoundError(
                f"target mesh missing in archive: {spec['mesh_path']}"
            ) from exc
    digest = hashlib.sha256(payload).hexdigest()
    if digest != spec["mesh_sha256"]:
        raise ValueError(f"target mesh SHA mismatch: {digest}")
    root = ET.fromstring(payload)
    wanted = set(spec["mesh_geometries"])
    triangles: list[np.ndarray] = []
    materials: list[str] = []
    for geometry in root.findall(".//c:library_geometries/c:geometry",
                                 _COLLADA_NS):
        gid = geometry.get("id")
        if gid not in wanted:
            continue
        verts = geometry.find(".//c:vertices", _COLLADA_NS)
        if verts is None:
            raise ValueError(f"geometry has no vertices: {gid}")
        vmap = {i.get("semantic"): i.get("source", "").lstrip("#")
                for i in verts.findall("c:input", _COLLADA_NS)}
        pos_id = vmap.get("POSITION")
        if not pos_id:
            raise ValueError(f"geometry has no POSITION: {gid}")
        positions = _source_by_id(geometry, pos_id)
        for tri in geometry.findall(".//c:triangles", _COLLADA_NS):
            mat = str(tri.get("material") or "")
            inputs = tri.findall("c:input", _COLLADA_NS)
            offsets = {str(i.get("semantic")): int(i.get("offset") or 0)
                       for i in inputs}
            if "VERTEX" not in offsets:
                continue
            stride = max(offsets.values()) + 1
            p = tri.find("c:p", _COLLADA_NS)
            if p is None or not (p.text or "").strip():
                continue
            idx = np.fromstring(p.text, sep=" ", dtype=int)
            if idx.size % stride:
                raise ValueError(f"bad triangle index count: {gid}")
            idx = idx.reshape(-1, stride)
            vv = positions[idx[:, offsets["VERTEX"]]]
            for k in range(0, len(vv) - 2, 3):
                pts = vv[k:k + 3]
                if not np.isfinite(pts).all():
                    continue
                if np.linalg.norm(np.cross(pts[1] - pts[0],
                                           pts[2] - pts[0])) <= 1e-12:
                    continue
                triangles.append(pts.astype(float))
                materials.append(mat)
    if not triangles:
        raise ValueError(f"no usable triangles for asset: {asset}")
    unit_m = 1.0
    for unit_el in root.findall(".//c:asset/c:unit", _COLLADA_NS):
        try:
            unit_m = float(unit_el.get("meter") or 1.0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bad DAE unit for asset: {asset}") from exc
        break
    if not np.isfinite(unit_m) or unit_m <= 0:
        raise ValueError(f"bad DAE unit for asset: {asset}")
    scale = np.asarray(spec.get("scale") or (1.0, 1.0, 1.0), float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"bad mesh scale for asset: {asset}")
    factor = unit_m * scale
    return {
        "asset": asset,
        "sha256": digest,
        "triangles": np.asarray(triangles, float) * factor[None, None, :],
        "materials": np.asarray(materials),
        "geometries": tuple(sorted(wanted)),
        "unit_meter": unit_m,
        "scale": tuple(float(v) for v in scale),
        "blue_material": str(spec["blue_material"]),
        "blue_normal_z_max": float(spec["blue_normal_z_max"]),
    }


def ensure_local_mod(asset: str, user_dir: str | Path) -> dict:
    """Stage an asset's local mod zip into the game's active mods folder.

    The source and any existing destination must match the declared
    SHA-256; a different existing file is an error and is never
    overwritten.  Returns an evidence dict for the attempt manifest.
    """
    spec = PANEL_ASSETS.get(asset) or {}
    rel = spec.get("local_mod_zip")
    if not rel:
        return {"required": False}
    src = Path(str(rel))
    if not src.is_absolute():
        src = ROOT / src
    if not src.is_file():
        raise FileNotFoundError(f"local mod zip not found: {src}")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    expected = str(spec.get("local_mod_sha256") or "")
    if not expected or digest != expected:
        raise ValueError(f"local mod SHA mismatch: {digest}")
    base = Path(user_dir)
    mods = base / "current" / "mods" if (base / "current").is_dir() \
        else base / "mods"
    mods.mkdir(parents=True, exist_ok=True)
    dst = mods / src.name
    reused = dst.exists()
    if reused:
        if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError(f"existing mod differs (not overwritten): {dst}")
    else:
        shutil.copy2(src, dst)
        if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError(f"staged mod SHA mismatch: {dst}")
    return {
        "required": True,
        "staged": True,
        "reused": reused,
        "path": str(dst),
        "source": str(src),
        "sha256": digest,
    }


def panel_mesh_visible(mesh: dict, corners: np.ndarray,
                       camera_pos: np.ndarray,
                       yaw_deg: float | None = None,
                       eps: float = 1e-9) -> dict:
    """World-space front-facing mesh triangles for one target frame.

    Backface culling depends only on the declared camera centre and the
    rigid target pose, so it can be cached per frame and reused while
    ``fx/cx`` are fitted.  Blue flags combine the pre-registered material
    and the side-wall normal rule.
    """
    arr = np.asarray(corners, float)
    if arr.shape != (8, 3) or not np.isfinite(arr).all():
        raise ValueError("corners must be a finite (8, 3) array")
    cam = np.asarray(camera_pos, float)
    if cam.shape != (3,) or not np.isfinite(cam).all():
        raise ValueError("camera_pos must be a finite 3-vector")
    yaw = panel_yaw_deg(arr) if yaw_deg is None else float(yaw_deg)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    lo = np.asarray(PANEL_ASSETS[mesh["asset"]]["min"], float)
    hi = np.asarray(PANEL_ASSETS[mesh["asset"]]["max"], float)
    local_center = 0.5 * (lo + hi)
    origin = arr.mean(axis=0) - rot @ local_center
    local = np.asarray(mesh["triangles"], float)
    world = local @ rot.T + origin[None, None, :]
    normals = np.cross(world[:, 1] - world[:, 0],
                       world[:, 2] - world[:, 0])
    norm = np.linalg.norm(normals, axis=1)
    good = norm > 1e-12
    normals = normals[good] / norm[good, None]
    world = world[good]
    mats = np.asarray(mesh["materials"])[good]
    centroid = world.mean(axis=1)
    facing = np.einsum("ij,ij->i", normals, cam[None, :] - centroid)
    keep = facing > float(eps)
    world = world[keep]
    normals = normals[keep]
    mats = mats[keep]
    blue = ((mats == str(mesh["blue_material"]))
            & (np.abs(normals[:, 2]) <= float(mesh["blue_normal_z_max"])))
    return {
        "yaw_deg": yaw,
        "triangles": world,
        "normals": normals,
        "materials": mats,
        "blue": blue.astype(bool),
    }


if njit is not None:
    @njit
    def _rasterize_mesh_numba(p, z, b, h, w):
        zbuf = np.full((h, w), 1e30)
        label = np.zeros((h, w), np.uint8)
        for i in range(p.shape[0]):
            bad = False
            for k in range(3):
                if (not np.isfinite(p[i, k, 0])
                        or not np.isfinite(p[i, k, 1])
                        or not np.isfinite(z[i, k])):
                    bad = True
                if z[i, k] <= 0.1:
                    bad = True
            if bad:
                continue
            x0 = int(np.floor(min(p[i, 0, 0], p[i, 1, 0], p[i, 2, 0])))
            x1 = int(np.ceil(max(p[i, 0, 0], p[i, 1, 0], p[i, 2, 0])))
            y0 = int(np.floor(min(p[i, 0, 1], p[i, 1, 1], p[i, 2, 1])))
            y1 = int(np.ceil(max(p[i, 0, 1], p[i, 1, 1], p[i, 2, 1])))
            if x0 < 0:
                x0 = 0
            if y0 < 0:
                y0 = 0
            if x1 > w - 1:
                x1 = w - 1
            if y1 > h - 1:
                y1 = h - 1
            if x1 < x0 or y1 < y0:
                continue
            den = ((p[i, 1, 1] - p[i, 2, 1])
                   * (p[i, 0, 0] - p[i, 2, 0])
                   + (p[i, 2, 0] - p[i, 1, 0])
                   * (p[i, 0, 1] - p[i, 2, 1]))
            if abs(den) < 1e-12:
                continue
            for y in range(y0, y1 + 1):
                py = y + 0.5
                for x in range(x0, x1 + 1):
                    px = x + 0.5
                    a = ((p[i, 1, 1] - p[i, 2, 1])
                         * (px - p[i, 2, 0])
                         + (p[i, 2, 0] - p[i, 1, 0])
                         * (py - p[i, 2, 1])) / den
                    bb = ((p[i, 2, 1] - p[i, 0, 1])
                          * (px - p[i, 2, 0])
                          + (p[i, 0, 0] - p[i, 2, 0])
                          * (py - p[i, 2, 1])) / den
                    g = 1.0 - a - bb
                    if a < -0.02 or bb < -0.02 or g < -0.02:
                        continue
                    zz = a * z[i, 0] + bb * z[i, 1] + g * z[i, 2]
                    if zz < zbuf[y, x] - 1e-7:
                        zbuf[y, x] = zz
                        label[y, x] = 1 if b[i] else 0
        return label > 0


def rasterize_mesh_materials(polys: np.ndarray, depths: np.ndarray,
                             blue: np.ndarray, shape
                             ) -> np.ndarray:
    """Rasterise triangles with a per-pixel nearest-depth material test.

    ``polys``/``depths`` are ``(N, 3, 2)`` and ``(N, 3)``; ``blue`` is a
    boolean ``(N,)`` marking the pre-registered blue fragments.  A pixel
    is blue only when its nearest triangle is blue, so a dark frame
    triangle in front of a blue wall occludes it.  No texture, lighting
    or colour threshold is used.
    """
    p = np.asarray(polys, float)
    z = np.asarray(depths, float)
    b = np.asarray(blue, bool)
    if p.ndim != 3 or p.shape[1:] != (3, 2):
        raise ValueError("polys must be (N, 3, 2)")
    if z.shape != (len(p), 3):
        raise ValueError("depths must be (N, 3)")
    if b.shape != (len(p),):
        raise ValueError("blue must be (N,)")
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("shape must be positive")
    if njit is not None:
        return _rasterize_mesh_numba(p, z, b, h, w)
    zbuf = np.full((h, w), np.inf, float)
    label = np.zeros((h, w), bool)
    for i in range(len(p)):
        if not np.isfinite(p[i]).all() or not np.isfinite(z[i]).all():
            continue
        if (z[i] <= 0.1).any():
            continue
        x0 = max(int(math.floor(float(p[i, :, 0].min()))), 0)
        x1 = min(int(math.ceil(float(p[i, :, 0].max()))), w - 1)
        y0 = max(int(math.floor(float(p[i, :, 1].min()))), 0)
        y1 = min(int(math.ceil(float(p[i, :, 1].max()))), h - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = ((p[i, 1, 1] - p[i, 2, 1]) * (p[i, 0, 0] - p[i, 2, 0])
               + (p[i, 2, 0] - p[i, 1, 0]) * (p[i, 0, 1] - p[i, 2, 1]))
        if abs(float(den)) < 1e-12:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        px = xx.astype(float) + 0.5
        py = yy.astype(float) + 0.5
        a = ((p[i, 1, 1] - p[i, 2, 1]) * (px - p[i, 2, 0])
             + (p[i, 2, 0] - p[i, 1, 0]) * (py - p[i, 2, 1])) / den
        bb = ((p[i, 2, 1] - p[i, 0, 1]) * (px - p[i, 2, 0])
              + (p[i, 0, 0] - p[i, 2, 0]) * (py - p[i, 2, 1])) / den
        g = 1.0 - a - bb
        inside = (a >= -0.02) & (bb >= -0.02) & (g >= -0.02)
        if not inside.any():
            continue
        zz = a * z[i, 0] + bb * z[i, 1] + g * z[i, 2]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (zz < sub - 1e-7)
        if not upd.any():
            continue
        sub[upd] = zz[upd]
        label[y0:y1 + 1, x0:x1 + 1][upd] = bool(b[i])
    return label


def visible_panel_faces(corners: np.ndarray, camera_pos: np.ndarray,
                        yaw_deg: float | None = None,
                        eps: float = 1e-9) -> list[dict]:
    """World polygons of the AABB faces facing ``camera_pos``.

    The test is ``dot(C - face_center, outward_normal) > eps`` using
    only the declared camera centre.  Edge-on faces are excluded.  The
    returned list is empty when the camera sees no face (invalid pose).
    """
    arr = np.asarray(corners, float)
    if arr.shape != (8, 3) or not np.isfinite(arr).all():
        raise ValueError("corners must be a finite (8, 3) array")
    cam = np.asarray(camera_pos, float)
    if cam.shape != (3,) or not np.isfinite(cam).all():
        raise ValueError("camera_pos must be a finite 3-vector")
    yaw = panel_yaw_deg(arr) if yaw_deg is None else float(yaw_deg)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out: list[dict] = []
    for name, spec in PANEL_FACES.items():
        pts = arr[list(spec["indices"])]
        normal = rot @ np.asarray(spec["normal"], float)
        center = pts.mean(axis=0)
        facing = float(np.dot(cam - center, normal))
        if facing > float(eps):
            out.append({"name": name, "normal": normal.tolist(),
                        "points": pts.copy(), "facing": facing})
    return out


def rasterize_face_polygons(polygons, shape) -> np.ndarray:
    """Union of projected face quadrilaterals as a boolean mask."""
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("shape must be positive")
    mask = np.zeros((h, w), np.uint8)
    for poly in polygons:
        arr = np.asarray(poly, float)
        if arr.shape != (4, 2) or not np.isfinite(arr).all():
            raise ValueError("each face polygon must be a finite (4, 2)")
        cv2.fillPoly(mask, [np.round(arr).astype(np.int32)], 1)
    return mask.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Pixel IoU of two boolean masks with the same shape."""
    ma, mb = np.asarray(a, bool), np.asarray(b, bool)
    if ma.shape != mb.shape:
        raise ValueError("masks must have the same shape")
    union = int(np.count_nonzero(ma | mb))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(ma & mb) / union)


def largest_blob(mask: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Largest 8-connected component and its area, or ``None``."""
    m = np.asarray(mask, bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    area = int(areas[k - 1])
    if area < MIN_TARGET_AREA_PX:
        return None
    return labels == k, area


def outer_contour(mask: np.ndarray) -> np.ndarray | None:
    """Largest external contour as ``(N, 2)`` float points, or ``None``."""
    m = np.asarray(mask, bool).astype(np.uint8)
    contours, _ = cv2.findContours(
        m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return None
    return contour.reshape(-1, 2).astype(float)


def _signed_area(contour: np.ndarray) -> float:
    u, v = contour[:, 0], contour[:, 1]
    return 0.5 * float(np.sum(u * np.roll(v, -1) - np.roll(u, -1) * v))


def _ccw_contour(contour: np.ndarray) -> np.ndarray:
    arr = np.asarray(contour, float)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        raise ValueError("contour must be an (N, 2) array")
    if not np.isfinite(arr).all():
        raise ValueError("contour must be finite")
    return arr[::-1].copy() if _signed_area(arr) < 0 else arr


def _arc_support_indices(contour: np.ndarray) -> list[int]:
    u, v = contour[:, 0], contour[:, 1]
    return [int(np.argmin(u + v)), int(np.argmin(v - u)),
            int(np.argmax(u + v)), int(np.argmax(v - u))]


def _arc_points(contour: np.ndarray, start: int, stop: int) -> np.ndarray:
    if stop >= start:
        return contour[start:stop + 1]
    return np.vstack([contour[start:], contour[:stop + 1]])


def contour_arc_distances(observed: np.ndarray,
                          predicted: np.ndarray) -> np.ndarray | None:
    """Four symmetric Chamfer distances (pixels) between contour arcs.

    Both contours are oriented CCW, split at their four diagonal support
    points, and compared arc-by-arc.  ``None`` means degenerate input;
    the fit must turn that into the pre-registered fixed penalty.
    """
    try:
        obs = _ccw_contour(observed)
        pred = _ccw_contour(predicted)
    except ValueError:
        return None
    if len(obs) < MIN_CONTOUR_POINTS or len(pred) < MIN_CONTOUR_POINTS:
        return None
    obs_support = _arc_support_indices(obs)
    pred_support = _arc_support_indices(pred)
    if len(set(obs_support)) < 4 or len(set(pred_support)) < 4:
        return None
    obs_support.sort()
    pred_support.sort()
    obs_tree, pred_tree = cKDTree(obs), cKDTree(pred)
    out = []
    for k in range(4):
        a0, a1 = obs_support[k], obs_support[(k + 1) % 4]
        b0, b1 = pred_support[k], pred_support[(k + 1) % 4]
        arc_obs = _arc_points(obs, a0, a1)
        arc_pred = _arc_points(pred, b0, b1)
        if len(arc_obs) < MIN_ARC_POINTS or len(arc_pred) < MIN_ARC_POINTS:
            return None
        d_op = float(np.median(pred_tree.query(arc_obs)[0]))
        d_po = float(np.median(obs_tree.query(arc_pred)[0]))
        out.append(0.5 * (d_op + d_po))
    return np.asarray(out, float)


def blue_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask for a saturated blue target body.

    OpenCV HSV hue is 0-179.  The proving-ground paint is orange
    (hue 0-25), so this window does not overlap it.  The value floor is
    low enough for the overcast/noon captures but still rejects black
    shadows.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("rgb must be HxWx3")
    hsv = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return ((h >= BLUE_HUE_MIN) & (h <= BLUE_HUE_MAX)
            & (s >= BLUE_SAT_MIN) & (v >= BLUE_VAL_MIN))


def mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """``(u_min, u_max, v_min, v_max)`` of the largest connected blue blob.

    A second blue blob (sky, another vehicle) must not widen the box:
    pick the largest 8-connected component and reject it when it is
    smaller than ``MIN_TARGET_AREA_PX``.
    """
    m = np.asarray(mask, bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    if int(areas[k - 1]) < MIN_TARGET_AREA_PX:
        return None
    x = int(stats[k, cv2.CC_STAT_LEFT])
    y = int(stats[k, cv2.CC_STAT_TOP])
    w = int(stats[k, cv2.CC_STAT_WIDTH])
    h = int(stats[k, cv2.CC_STAT_HEIGHT])
    return (float(x), float(x + w - 1), float(y), float(y + h - 1))


def bbox_iou(a: tuple[float, float, float, float],
             b: tuple[float, float, float, float]) -> float:
    """IoU of two ``(u_min, u_max, v_min, v_max)`` boxes."""
    iu0, iu1 = max(a[0], b[0]), min(a[1], b[1])
    iv0, iv1 = max(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, iu1 - iu0 + 1.0), max(0.0, iv1 - iv0 + 1.0)
    inter = iw * ih
    area_a = max(0.0, a[1] - a[0] + 1.0) * max(0.0, a[3] - a[2] + 1.0)
    area_b = max(0.0, b[1] - b[0] + 1.0) * max(0.0, b[3] - b[2] + 1.0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def edge_errors_m(observed: tuple[float, float, float, float],
                  predicted: tuple[float, float, float, float],
                  depth_m: float, fx: float) -> np.ndarray:
    """Four box-edge errors converted to metres at ``depth_m``.

    Order is ``(u_min, u_max, v_min, v_max)``.  This mirrors the line
    residual conversion (pixel distance * depth / fx) so target and line
    observations share one unit.
    """
    if depth_m <= 0 or fx <= 0:
        raise ValueError("depth_m and fx must be positive")
    scale = float(depth_m) / float(fx)
    return np.asarray([
        (observed[0] - predicted[0]) * scale,
        (observed[1] - predicted[1]) * scale,
        (observed[2] - predicted[2]) * scale,
        (observed[3] - predicted[3]) * scale,
    ], float)


def evaluate_target(rgb: np.ndarray,
                    predicted_bbox: tuple[float, float, float, float],
                    depth_m: float, fx: float,
                    *, min_iou: float = 0.55) -> dict:
    """Measure one frame's target against its projected 3D bbox.

    Returns a structured, JSON-friendly record.  ``ok`` requires a single
    blue component of at least ``MIN_TARGET_AREA_PX`` and IoU >=
    ``min_iou``.  A rejected frame is recorded, never silently dropped.
    """
    mask = blue_mask(rgb)
    observed = mask_bbox(mask)
    if observed is None:
        return {"ok": False, "reason": "no_target", "observed_bbox": None,
                "iou": None, "area_px": 0, "errors_m": None}
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    area = int(areas.max()) if len(areas) else 0
    iou = bbox_iou(observed, predicted_bbox)
    if iou < min_iou:
        return {"ok": False, "reason": "target_iou", "observed_bbox": observed,
                "iou": iou, "area_px": area, "errors_m": None}
    return {"ok": True, "reason": "ok", "observed_bbox": observed,
            "iou": iou, "area_px": area,
            "errors_m": edge_errors_m(observed, predicted_bbox,
                                      depth_m, fx).tolist()}


def subpixel_edge_frame(rgb: np.ndarray,
                        *, margin: int = 10, bg_gap: int = 4,
                        bg_width: int = 6, contrast_min: float = 0.05
                        ) -> dict | None:
    """50% blueness crossings and 20-80% ramp widths for one frame.

    Works on the largest blue component's column/row-mean blueness
    profile (``(B - max(R, G)) / 255``): the profile is normalised per
    side with the interior median (plateau) and a side background window
    placed ``bg_gap``..``bg_gap + bg_width`` pixels outside the integer
    bbox; crossings are linear interpolations of the normalised profile
    at 0.2/0.5/0.8.  ``lam_*`` is the mean of the two sides' 20%-80%
    widths (blur proxy).  Returns ``None`` when a side lacks contrast or
    the blob touches the image border.
    """
    mask = blue_mask(rgb)
    bbox = mask_bbox(mask)
    if bbox is None:
        return None
    u_min, u_max, v_min, v_max = (int(v) for v in bbox)
    H, W = mask.shape
    if u_min - bg_gap - bg_width < 0 or v_min - bg_gap - bg_width < 0 \
            or u_max + bg_gap + bg_width >= W or v_max + bg_gap + bg_width >= H:
        return None
    arr = np.asarray(rgb, float)
    blue = (arr[:, :, 2] - np.maximum(arr[:, :, 0], arr[:, :, 1])) / 255.0
    comp_mask = (mask.astype(np.uint8) > 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        comp_mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    comp = labels == k
    out = {}
    for axis, (lo_s, hi_s) in ((0, (u_min, u_max)), (1, (v_min, v_max))):
        if axis == 0:
            band = slice(v_min + 2, v_max - 1)
            scan = range(max(lo_s - margin, 0), min(hi_s + margin + 1, W))
        else:
            band = slice(u_min + 2, u_max - 1)
            scan = range(max(lo_s - margin, 0), min(hi_s + margin + 1, H))
        if (band.stop - band.start) < 5:
            return None
        prof = ({u: float(np.mean(blue[band, u])) for u in scan}
                if axis == 0 else
                {v: float(np.mean(blue[v, band])) for v in scan})
        interior = [val for kk, val in prof.items()
                    if lo_s + 3 <= kk <= hi_s - 2]
        if len(interior) < 3:
            return None
        plateau = float(np.median(interior))
        edges = {}
        for side in ("LO", "HI"):
            if axis == 0:
                bg_px = (rgb[band, max(lo_s - bg_gap - bg_width, 0):
                             max(lo_s - bg_gap, 1)]
                         if side == "LO" else
                         rgb[band, hi_s + bg_gap + 1:
                             min(hi_s + bg_gap + 1 + bg_width, W)])
            else:
                bg_px = (rgb[max(lo_s - bg_gap - bg_width, 0):
                             max(lo_s - bg_gap, 1), band]
                         if side == "LO" else
                         rgb[hi_s + bg_gap + 1:
                             min(hi_s + bg_gap + 1 + bg_width, H), band])
            if bg_px.size == 0:
                edges[side] = None
                continue
            bg = float(np.mean((bg_px[:, :, 2].astype(float)
                                - np.maximum(bg_px[:, :, 0],
                                             bg_px[:, :, 1])) / 255.0))
            if plateau - bg < contrast_min:
                edges[side] = None
                continue
            seq = sorted(prof) if side == "LO" else sorted(prof,
                                                           reverse=True)
            crs = {"e20": None, "e50": None, "e80": None}
            prev = None
            for kk in seq:
                r = (prof[kk] - bg) / (plateau - bg)
                if prev is not None:
                    r0 = (prof[prev] - bg) / (plateau - bg)
                    for name, lvl in (("e20", 0.2), ("e50", 0.5),
                                      ("e80", 0.8)):
                        if crs[name] is None and \
                                (r0 - lvl) * (r - lvl) <= 0 and r != r0:
                            t = (lvl - r0) / (r - r0)
                            crs[name] = prev + t * (kk - prev)
                prev = kk
            if crs["e50"] is None:
                edges[side] = None
                continue
            lam = None
            if crs["e20"] is not None and crs["e80"] is not None:
                lam = abs(crs["e80"] - crs["e20"])
            edges[side] = dict(e50=float(crs["e50"]), lam=lam)
        if any(edges[s] is None or edges[s]["e50"] is None
               for s in ("LO", "HI")):
            return None
        lams = [edges[s]["lam"] for s in ("LO", "HI")]
        out[axis] = dict(e_lo=float(edges["LO"]["e50"]),
                         e_hi=float(edges["HI"]["e50"]),
                         lam=(float(np.mean(lams))
                              if None not in lams else None))
    if out[0] is None or out[1] is None:
        return None
    if out[0]["lam"] is None or out[1]["lam"] is None:
        return None
    return dict(e_lo=out[0]["e_lo"], e_hi=out[0]["e_hi"],
                e_top=out[1]["e_lo"], e_bot=out[1]["e_hi"],
                lam_w=out[0]["lam"], lam_h=out[1]["lam"])
