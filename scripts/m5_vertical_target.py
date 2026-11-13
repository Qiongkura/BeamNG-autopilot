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

import math

import cv2
import numpy as np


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
    },
}
DEFAULT_PANEL_ASSET = "modular_01_blue"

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
