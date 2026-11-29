# -*- coding: utf-8 -*-
"""独立物理标定 live 数据的离线多视角拟合（只读诊断）。

读取 ``logs/m5_seg/calibration_live/attempt_*/`` 的帧与 ``probe.built.json``，
按视角分别测量漆线横向偏移，拟合：

* 每个视角独立 ``fx``、``cx``；
* 所有视角共享 ``gz_off``；
* 可选每视角 ``pitch_off``/``roll_off``（敏感性）。

Stage 3l 另有 target-primary 模型：``mesh_size`` 目标宽/高/中心
约束 ``fx/cx``，仅中心直线位估计 ``gz_off``，``cal_low`` 与
±2 m 线位只作验证。判定见各阶段预注册；不写池/采集/训练集，
不改变门禁、阈值、模型或 R-5。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import m5_proving_export as X  # noqa: E402
from m5_vertical_target import (  # noqa: E402
    DEFAULT_PANEL_ASSET, MIN_ARC_POINTS, MIN_CONTOUR_POINTS,
    MIN_TARGET_AREA_PX, bbox_array, bbox_center, bbox_depth, blue_mask,
    contour_arc_distances, edge_errors_m, evaluate_target, largest_blob,
    load_panel_mesh, mask_iou, outer_contour, panel_mesh_visible,
    panel_yaw_deg, rasterize_face_polygons, rasterize_mesh_materials,
    subpixel_edge_frame, visible_panel_faces)

SCHEMA = "proving_calibration_multiview_fit_v1"
CAL_DIR = ROOT / "logs" / "m5_seg" / "calibration_live"
DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
DEFAULT_OUT = DIAG_DIR / "calibration_live_fit_20261112.json"
WIDTH, HEIGHT = 536, 403
MIN_DEPTH_M, MAX_DEPTH_M = 5.0, 25.0
RADIUS_M = 1.6
MAX_NODES = 8
MAX_PIXELS_PER_NODE = 150
MIN_PIXELS_PER_NODE = 20
MIN_FRAMES = 2
MIN_SITE_POSES = 8
CAL_MED_MAX = 0.05
CAL_MAX_MAX = 0.10
NOT_IDENTIFIED_MED = 0.10
FX_PROFILE_RATIO = 2.0
GZ_RANGE_MAX = 0.05
# Solver settings (not part of the pre-registered model/criteria).  The
# residual is a median of medians, so 1e-12 tolerances made every fit run
# into max_nfev; 1e-9 is still far below the 1e-4 m sample resolution.
FIT_MAX_NFEV = 1200
FIT_TOL = 1e-9
# Profile refits only need cx/gz at a fixed fx; the residual there is
# nearly flat and 1e-8 made scipy crawl to max_nfev.  1e-6 is still well
# below the 1e-4 m sample resolution.
PROFILE_MAX_NFEV = 200
PROFILE_TOL = 1e-6
# Stage 2c measurement gate (pre-registered in
# docs/T16_CALIBRATION_STAGE2C_PREREG_20261113.md).  It rejects
# frame-level bimodal paint associations before fitting; it never sees
# fit residuals.  Default off so historical Stage 1/2/2b replays keep
# their exact sample set.
GATE_MIN_NODES = 4
GATE_CLUSTER_GAP_M = 1.0
GATE_MIN_MINORITY_SHARE = 0.10
GATE_NODE_MAD_MAX_M = 0.20
GATE_NODE_RANGE_MAX_M = 0.75
GATE_MIN_FRAMES = 2
GATE_FRAME_AGREEMENT_M = 0.30
GATE_MIN_ACCEPT_RATE = 0.75
GATE_MIN_ACCEPTED_POSES = 8
GATE_MIN_ACCEPTED_SAMPLES = 16
GATE_MIN_GROUP_SAMPLES = 24
# Stage 3 vertical target (pre-registered in
# docs/T16_CALIBRATION_STAGE3_PREREG_20261113.md).
TARGET_MIN_IOU = 0.55
TARGET_WEIGHT = 0.5
TARGET_INVALID_M = 10.0
TARGET_MIN_FRAMES = 2
TARGET_MIN_POSES = 6
TARGET_MIN_SAMPLES = 24
TARGET_MEASUREMENT_BBOX = "bbox"
TARGET_MEASUREMENT_VISIBLE = "visible_face"
TARGET_MEASUREMENT_MESH = "mesh_material"
# Stage 3l: target size/centre residual.  Width/height are translation
# invariant and constrain fx; only the u centre is constrained, because
# the model has no per-view cy/pitch.
TARGET_MEASUREMENT_SIZE = "mesh_size"
# Stage 3p: 50% blueness edges corrected by the per-role frozen lambda
# slope (metres per pixel of 20%-80% ramp width); the IoU gate stays on
# the integer blob bbox.
TARGET_MEASUREMENT_SIZE_LAMBDA = "mesh_size_lambda"
LAMBDA_B_ROLE = {"front_main": -0.0423, "front_narrow": -0.0707,
                 "cal_high": -0.0561, "cal_low": -0.0635}
TARGET_MEASUREMENTS = (TARGET_MEASUREMENT_BBOX,
                       TARGET_MEASUREMENT_VISIBLE,
                       TARGET_MEASUREMENT_MESH,
                       TARGET_MEASUREMENT_SIZE,
                       TARGET_MEASUREMENT_SIZE_LAMBDA)
# Stage 3l target-primary model: gz comes from centre lines only, and
# cal_low / lateral lines are validation-only.
TARGET_PRIMARY_GZ_ROLES = ("front_main", "front_narrow", "cal_high")
TARGET_PRIMARY_START_FACTORS = (1.0, 0.95, 1.05)
# Stage 3m: shared lateral camera-mount offset.
CAM_DX_PARAM = "cam_dx_off"
CAM_DX_BOUND = 1.0
CAM_DX_RANGE_MAX = 0.05
# Stage 3n: four-site confirmation uses exactly these fresh attempts.
STAGE3N_SITES = ("S1", "S2", "S3", "P")
STAGE3N_ROLES = ("front_main", "front_narrow", "cal_high", "cal_low")
STAGE3N_FRAMES_PER_SITE = 96
STAGE3N_TARGET_MOD_SHA = (
    "f957f1b7210ac82971e6a030405aae3742a978d1bd9012158e88c41e58d41ef5")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _line_normal(nodes: np.ndarray) -> np.ndarray:
    d = np.diff(np.asarray(nodes, float)[:, :2], axis=0)
    seg = d[np.linalg.norm(d, axis=1) > 1e-6]
    if not len(seg):
        raise ValueError("degenerate node chain")
    fwd = seg[len(seg) // 2]
    fwd = fwd / np.linalg.norm(fwd)
    return np.array([-fwd[1], fwd[0]])


def declared_view(rec: dict) -> dict:
    fov = float(rec["fov_deg"])
    return {
        "role": rec["role"],
        "offset": np.asarray(rec["mount_offset"], float),
        "fwd": np.asarray(rec["mount_fwd"], float),
        "up": np.asarray(rec["mount_up"], float),
        "fov_deg": fov,
        "fx": (HEIGHT / 2.0) / np.tan(np.deg2rad(fov) / 2.0),
        "cx": WIDTH / 2.0,
        "cy": HEIGHT / 2.0,
    }


def view_axes(rec: dict, view: dict, params: dict) -> tuple:
    """世界相机基（right,fwd,up）与相机中心；支持 pitch/roll 修正。"""
    h = float(rec["heading"])
    right_w = np.array([np.sin(h), -np.cos(h), 0.0])
    fwd_w = np.array([np.cos(h), np.sin(h), 0.0])
    up_w = np.array([0.0, 0.0, 1.0])
    Rv = np.column_stack([right_w, fwd_w, up_w])
    offset = np.asarray(view["offset"], float).copy()
    # Stage 3m: one shared lateral mount offset for every camera.  The
    # parameter is absent in Stage 1/2/3l models, so their geometry is
    # unchanged.
    offset[0] += float(params.get("cam_dx_off", 0.0))
    C = np.asarray(rec["pos"], float) + Rv @ offset
    f0 = np.asarray(view["fwd"], float)
    u0 = np.asarray(view["up"], float)
    f0 = f0 / np.linalg.norm(f0)
    r0 = np.cross(f0, u0)
    r0 = r0 / np.linalg.norm(r0)
    u0 = np.cross(r0, f0)
    roll = np.deg2rad(float(params.get(f"roll_off_{view['role']}", 0.0)))
    pitch = np.deg2rad(float(params.get(f"pitch_off_{view['role']}", 0.0)))
    if abs(roll) > 0:
        r1 = r0 * np.cos(roll) + u0 * np.sin(roll)
        u1 = -r0 * np.sin(roll) + u0 * np.cos(roll)
    else:
        r1, u1 = r0, u0
    if abs(pitch) > 0:
        f1 = f0 * np.cos(pitch) + u1 * np.sin(pitch)
        u2 = -f0 * np.sin(pitch) + u1 * np.cos(pitch)
    else:
        f1, u2 = f0, u1
    Rw = Rv @ np.column_stack([r1, f1, u2])
    return C, Rw[:, 0], Rw[:, 1], Rw[:, 2]


def project(rec: dict, view: dict, params: dict, pts) -> tuple:
    C, r, f, u = view_axes(rec, view, params)
    pts = np.atleast_2d(np.asarray(pts, float))
    d = pts - C
    x, depth, z = d @ r, d @ f, d @ u
    valid = depth > 0.1
    fx = float(params.get(f"fx_{view['role']}", view["fx"]))
    cx = float(params.get(f"cx_{view['role']}", view["cx"]))
    cy = float(view["cy"])
    uu = np.full(len(pts), np.nan)
    vv = np.full(len(pts), np.nan)
    uu[valid] = cx + fx * x[valid] / depth[valid]
    vv[valid] = cy - fx * z[valid] / depth[valid]
    return uu, vv, valid


def back_project(rec: dict, view: dict, params: dict, pixels: np.ndarray,
                 z_plane: float) -> np.ndarray:
    C, r, f, u = view_axes(rec, view, params)
    px = np.atleast_2d(np.asarray(pixels, float))
    fx = float(params.get(f"fx_{view['role']}", view["fx"]))
    cx = float(params.get(f"cx_{view['role']}", view["cx"]))
    cy = float(view["cy"])
    x = (px[:, 0] - cx) / fx
    y = (cy - px[:, 1]) / fx
    rays = f[None, :] + x[:, None] * r[None, :] + y[:, None] * u[None, :]
    z_plane = float(z_plane) + float(params.get("gz_off", 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z_plane - C[2]) / rays[:, 2]
    out = C[None, :] + t[:, None] * rays
    out[~np.isfinite(out).all(axis=1) | (t <= 0)] = np.nan
    return out


def _load_lines(built_file: Path) -> dict[str, dict]:
    doc = json.loads(built_file.read_text(encoding="utf-8"))
    lines = X.validate_built_lines(doc)
    out = {}
    for line in lines:
        nodes = np.asarray(line["nodes"], float)
        out[line["role"]] = {"nodes": nodes,
                             "normal": _line_normal(nodes)}
    return out


def _precompute(rec: dict, line: dict, view: dict) -> dict | None:
    rgb = rec["frame"]
    nodes = line["nodes"]
    normal = line["normal"]
    u, v, ok = project(rec, view, {"fx": view["fx"], "cx": view["cx"]}, nodes)
    depth = np.linalg.norm(nodes[:, :2] - np.asarray(rec["pos"], float)[None, :2],
                           axis=1)
    h, w = rgb.shape[:2]
    sel = (ok & np.isfinite(u) & np.isfinite(v)
           & (u >= 0) & (u < w) & (v >= 0) & (v < h)
           & (depth >= MIN_DEPTH_M) & (depth <= MAX_DEPTH_M))
    idx = np.flatnonzero(sel)
    if not len(idx):
        return None
    if len(idx) > MAX_NODES:
        pick = np.linspace(0, len(idx) - 1, MAX_NODES).round().astype(int)
        idx = idx[np.unique(pick)]
    nodes_sel = nodes[idx]
    u_sel, v_sel = u[idx], v[idx]
    z_plane = float(np.median(nodes_sel[:, 2]))
    paint_v, paint_u = np.nonzero(X.paint_mask(rgb))
    paint = np.column_stack([paint_u, paint_v]).astype(float)
    if not len(paint):
        return None
    chunks, owner = [], []
    for k, (uk, vk, dk) in enumerate(zip(u_sel, v_sel, depth[idx])):
        radius = float(np.clip(RADIUS_M * view["fx"] / max(dk, 1.0) + 4.0,
                               12.0, 80.0))
        d2 = (paint[:, 0] - uk) ** 2 + (paint[:, 1] - vk) ** 2
        near = np.flatnonzero(d2 <= radius * radius)
        if len(near) < MIN_PIXELS_PER_NODE:
            continue
        if len(near) > MAX_PIXELS_PER_NODE:
            near = near[np.argsort(d2[near])[:MAX_PIXELS_PER_NODE]]
        chunks.append(paint[near])
        owner.append(np.full(len(near), k, np.int32))
    if not chunks:
        return None
    return {
        "rec": rec, "view": view, "nodes": nodes_sel, "normal": normal,
        "z_plane": z_plane, "pixels": np.concatenate(chunks),
        "pixel_node": np.concatenate(owner),
    }


def measure(sample: dict, params: dict) -> float | None:
    world = back_project(sample["rec"], sample["view"], params,
                         sample["pixels"], sample["z_plane"])
    node_xy = sample["nodes"][:, :2]
    lat = (world[:, :2] - node_xy[sample["pixel_node"]]) @ sample["normal"]
    vals = []
    for k in range(len(sample["nodes"])):
        v = lat[(sample["pixel_node"] == k) & np.isfinite(lat)]
        if len(v) >= MIN_PIXELS_PER_NODE:
            vals.append(float(np.median(v)))
    return float(np.median(vals)) if vals else None


def _gate_constants() -> dict:
    return {
        "min_nodes": GATE_MIN_NODES,
        "cluster_gap_m": GATE_CLUSTER_GAP_M,
        "min_minority_share": GATE_MIN_MINORITY_SHARE,
        "node_mad_max_m": GATE_NODE_MAD_MAX_M,
        "node_range_max_m": GATE_NODE_RANGE_MAX_M,
        "min_frames": GATE_MIN_FRAMES,
        "frame_agreement_m": GATE_FRAME_AGREEMENT_M,
        "min_accept_rate": GATE_MIN_ACCEPT_RATE,
        "min_accepted_poses": GATE_MIN_ACCEPTED_POSES,
        "min_accepted_samples": GATE_MIN_ACCEPTED_SAMPLES,
        "min_group_samples": GATE_MIN_GROUP_SAMPLES,
    }


def _gate_sample(sample: dict) -> dict:
    """Stage 2c visibility/unimodality gate for one frame.

    Uses declared intrinsics/extrinsics only (params={}), so the gate is
    independent of the fitted model.  It returns the line value and the
    node statistics that produced the decision; rejecting a frame is a
    measurement-quality decision, not a residual threshold.
    """
    world = back_project(sample["rec"], sample["view"], {},
                         sample["pixels"], sample["z_plane"])
    node_xy = sample["nodes"][:, :2]
    lat = (world[:, :2] - node_xy[sample["pixel_node"]]) @ sample["normal"]
    medians, mads = [], []
    reason = None
    for k in np.unique(sample["pixel_node"]):
        v = lat[(sample["pixel_node"] == k) & np.isfinite(lat)]
        if len(v) < MIN_PIXELS_PER_NODE:
            reason = "few_pixels"
            break
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        medians.append(med)
        mads.append(mad)
        if mad > GATE_NODE_MAD_MAX_M:
            reason = "node_mad"
            break
        sv = np.sort(v)
        if len(sv) > 1:
            gaps = np.diff(sv)
            gi = int(np.argmax(gaps))
            minority = min(gi + 1, len(sv) - gi - 1) / len(sv)
            if (float(gaps[gi]) >= GATE_CLUSTER_GAP_M
                    and minority >= GATE_MIN_MINORITY_SHARE):
                reason = "bimodal_node"
                break
    node_range = (max(medians) - min(medians)) if medians else None
    if reason is None and len(medians) < GATE_MIN_NODES:
        reason = "too_few_nodes"
    if reason is None and node_range is not None \
            and node_range > GATE_NODE_RANGE_MAX_M:
        reason = "node_range"
    return {
        "ok": reason is None,
        "reason": reason or "ok",
        "value": (float(np.median(medians)) if medians and reason is None
                  else None),
        "node_range": node_range,
        "node_mad_max": (max(mads) if mads else None),
        "n_nodes": len(medians),
    }


def _predicted_target_bbox(rec: dict, view: dict, params: dict,
                           corners: np.ndarray) -> tuple | None:
    """Project the eight known bbox corners and return their image box.

    ``project`` expects role-keyed ``fx_<role>``/``cx_<role>`` entries;
    passing a flat ``{"fx": ...}`` dict would silently fall back to the
    declared view and make the residual insensitive to fitted intrinsics.
    """
    u, v, ok = project(rec, view, params, corners)
    good = ok & np.isfinite(u) & np.isfinite(v)
    if int(good.sum()) < 4:
        return None
    return (float(u[good].min()), float(u[good].max()),
            float(v[good].min()), float(v[good].max()))


def _predicted_visible_mask(rec: dict, view: dict, params: dict,
                            corners: np.ndarray,
                            yaw_deg: float | None = None
                            ) -> tuple[np.ndarray | None, str, list[str]]:
    """Rasterised union of the AABB faces facing the declared camera."""
    cam = view_axes(rec, view, {})[0]
    try:
        faces = visible_panel_faces(corners, cam, yaw_deg)
    except ValueError:
        return None, "invalid_visibility", []
    names = [str(f["name"]) for f in faces]
    if not faces:
        return None, "invalid_visibility", names
    polys = []
    for face in faces:
        u, v, ok = project(rec, view, params, face["points"])
        if not bool(np.all(ok & np.isfinite(u) & np.isfinite(v))):
            return None, "invalid_projection", names
        polys.append(np.column_stack([u, v]))
    try:
        mask = rasterize_face_polygons(polys, rec["frame"].shape[:2])
    except ValueError:
        return None, "invalid_projection", names
    if int(mask.sum()) < MIN_TARGET_AREA_PX:
        return None, "invalid_predicted_area", names
    return mask, "ok", names


def _visible_for_residual(rec: dict, view: dict, visible: dict,
                          margin_px: float = 8.0) -> dict:
    """Drop front-facing triangles that cannot occlude a blue fragment.

    The target pose and camera centre are fixed, so a triangle whose
    declared projection does not intersect the blue bounding box cannot
    change the blue mask; only blue triangles and nearby occluders are
    kept for repeated fit evaluations.  ``visible`` itself (used by the
    per-frame gate) is not modified.
    """
    tris = np.asarray(visible.get("triangles", []), float)
    blue = np.asarray(visible.get("blue", []), bool)
    if tris.size == 0 or len(blue) == 0 or not blue.any():
        return visible
    bboxes = []
    for tri in tris:
        u, v, ok = project(rec, view, {}, tri)
        if not bool(np.all(ok & np.isfinite(u) & np.isfinite(v))):
            bboxes.append(None)
        else:
            bboxes.append((float(u.min()), float(u.max()),
                           float(v.min()), float(v.max())))
    blue_boxes = [b for b, is_blue in zip(bboxes, blue)
                  if is_blue and b is not None]
    if not blue_boxes:
        return visible
    bu0 = min(b[0] for b in blue_boxes) - float(margin_px)
    bu1 = max(b[1] for b in blue_boxes) + float(margin_px)
    bv0 = min(b[2] for b in blue_boxes) - float(margin_px)
    bv1 = max(b[3] for b in blue_boxes) + float(margin_px)
    keep = []
    for box, is_blue in zip(bboxes, blue):
        if is_blue:
            keep.append(True)
            continue
        if box is None:
            keep.append(False)
            continue
        keep.append(not (box[1] < bu0 or box[0] > bu1
                         or box[3] < bv0 or box[2] > bv1))
    keep = np.asarray(keep, bool)
    out = dict(visible)
    out["triangles"] = tris[keep]
    out["blue"] = blue[keep]
    out["normals"] = np.asarray(visible.get("normals", []))[keep] \
        if len(visible.get("normals", [])) == len(keep) else visible.get("normals")
    out["materials"] = np.asarray(visible.get("materials", []))[keep] \
        if len(visible.get("materials", [])) == len(keep) else visible.get("materials")
    return out


def _predicted_mesh_blue_mask(rec: dict, view: dict, params: dict,
                              visible: dict
                              ) -> tuple[np.ndarray | None, str, dict]:
    """Depth-buffered blue-material mask for a cached visible mesh.

    ``visible`` comes from ``panel_mesh_visible`` at the declared camera
    centre, so backface culling is fixed for the frame.  This function
    only re-projects the surviving triangles with the current ``fx/cx``
    and resolves per-pixel occlusion by nearest forward depth.
    """
    tris = np.asarray(visible.get("triangles", []), float)
    blue = np.asarray(visible.get("blue", []), bool)
    if tris.size == 0 or blue.size == 0:
        return None, "invalid_mesh", {}
    if tris.shape != (len(blue), 3, 3):
        return None, "invalid_mesh", {}
    cam, _r, fwd, _up = view_axes(rec, view, params)
    polys: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    flags: list[bool] = []
    for tri, is_blue in zip(tris, blue):
        u, v, ok = project(rec, view, params, tri)
        if not bool(np.all(ok & np.isfinite(u) & np.isfinite(v))):
            return None, "invalid_projection", {}
        dep = (tri - cam) @ fwd
        if not bool(np.all(dep > 0.1)):
            return None, "invalid_projection", {}
        polys.append(np.column_stack([u, v]))
        depths.append(np.asarray(dep, float))
        flags.append(bool(is_blue))
    try:
        mask = rasterize_mesh_materials(
            np.asarray(polys, float), np.asarray(depths, float),
            np.asarray(flags, bool), rec["frame"].shape[:2])
    except (ValueError, IndexError):
        return None, "invalid_mesh", {}
    if int(mask.sum()) < MIN_TARGET_AREA_PX:
        return None, "invalid_predicted_area", {}
    return mask, "ok", {
        "n_visible_triangles": int(len(flags)),
        "n_blue_triangles": int(sum(flags)),
        "predicted_area_px": int(mask.sum()),
    }


def _size_residual_components(target: dict, params: dict
                              ) -> tuple[float, float, float] | None:
    """Unweighted metre residuals: width, height, horizontal centre.

    Width and height are differences between observed and predicted pixel
    extents, converted with the fitted ``fx`` and the measured depth.
    They are translation invariant and therefore identify ``fx`` without
    relying on ``gz``.  The u-centre term constrains ``cx``; v is omitted
    because the model fixes ``cy=HEIGHT/2``.
    """
    pred = _predicted_target_bbox(target["rec"], target["view"], params,
                                  target["corners"])
    if pred is None:
        return None
    fx = float(params.get(f"fx_{target['view']['role']}",
                          target["view"]["fx"]))
    scale = float(target["depth_m"]) / fx
    obs = target["observed_bbox"]
    return (
        float((obs[1] - obs[0]) - (pred[1] - pred[0])) * scale,
        float((obs[3] - obs[2]) - (pred[3] - pred[2])) * scale,
        float(((obs[0] + obs[1]) - (pred[0] + pred[1])) / 2.0) * scale,
    )


def target_residuals(targets: list[dict], params: dict,
                     weight: float = TARGET_WEIGHT,
                     measurement: str = TARGET_MEASUREMENT_BBOX
                     ) -> np.ndarray:
    """Metric target residuals per sample.

    ``bbox`` keeps the Stage 3a/3b box-edge residual.  ``visible_face``
    rasterises only camera-facing AABB faces and compares four contour
    arcs with a symmetric Chamfer distance (Stage 3c).  ``mesh_material``
    uses the depth-buffered blue-paint fragments of the target mesh
    (Stage 3d).  ``mesh_size`` compares width/height and the u centre
    (Stage 3l) and has three residuals per sample.  Invalid samples
    contribute a fixed penalty so residual-vector length stays constant.
    """
    if measurement not in TARGET_MEASUREMENTS:
        raise ValueError(f"unknown target measurement: {measurement}")
    out: list[float] = []
    for t in targets:
        if measurement in (TARGET_MEASUREMENT_SIZE,
                           TARGET_MEASUREMENT_SIZE_LAMBDA):
            comp = _size_residual_components(t, params)
            if comp is None:
                out.extend([TARGET_INVALID_M] * 3)
                continue
            out.extend((weight * np.asarray(comp, float)).tolist())
            continue
        if measurement == TARGET_MEASUREMENT_BBOX:
            pred = _predicted_target_bbox(t["rec"], t["view"], params,
                                          t["corners"])
            if pred is None:
                out.extend([TARGET_INVALID_M] * 4)
                continue
            fx = float(params.get(f"fx_{t['view']['role']}",
                                  t["view"]["fx"]))
            err = edge_errors_m(t["observed_bbox"], pred, t["depth_m"], fx)
            out.extend((weight * err).tolist())
            continue
        if measurement == TARGET_MEASUREMENT_MESH:
            visible = t.get("mesh_visible")
            mask = None
            if visible is not None:
                mask, _reason, _stats = _predicted_mesh_blue_mask(
                    t["rec"], t["view"], params, visible)
            contour = outer_contour(mask) if mask is not None else None
            observed = t.get("observed_contour")
            d_px = (contour_arc_distances(observed, contour)
                    if contour is not None and observed is not None else None)
            if d_px is None:
                out.extend([TARGET_INVALID_M] * 4)
                continue
            fx = float(params.get(f"fx_{t['view']['role']}",
                                  t["view"]["fx"]))
            err = d_px * float(t["depth_m"]) / fx
            out.extend((weight * err).tolist())
            continue
        mask, _reason, _names = _predicted_visible_mask(
            t["rec"], t["view"], params, t["corners"],
            t.get("target_yaw_deg"))
        contour = outer_contour(mask) if mask is not None else None
        observed = t.get("observed_contour")
        d_px = (contour_arc_distances(observed, contour)
                if contour is not None and observed is not None else None)
        if d_px is None:
            out.extend([TARGET_INVALID_M] * 4)
            continue
        fx = float(params.get(f"fx_{t['view']['role']}", t["view"]["fx"]))
        err = d_px * float(t["depth_m"]) / fx
        out.extend((weight * err).tolist())
    return np.asarray(out, float)


def _target_constants(measurement: str = TARGET_MEASUREMENT_BBOX,
                      mesh: dict | None = None) -> dict:
    out = {
        "measurement": measurement,
        "residuals_per_sample": 3 if measurement in (
            TARGET_MEASUREMENT_SIZE, TARGET_MEASUREMENT_SIZE_LAMBDA)
        else 4,
        "min_iou": TARGET_MIN_IOU,
        "weight": TARGET_WEIGHT,
        "invalid_penalty_m": TARGET_INVALID_M,
        "min_frames": TARGET_MIN_FRAMES,
        "min_poses": TARGET_MIN_POSES,
        "min_target_frames": TARGET_MIN_SAMPLES,
    }
    if measurement in (TARGET_MEASUREMENT_SIZE,
                       TARGET_MEASUREMENT_SIZE_LAMBDA):
        out["components"] = ["width_m", "height_m", "center_u_m"]
        out["v_center_diagnostic_only"] = True
    if measurement == TARGET_MEASUREMENT_SIZE_LAMBDA:
        out["lambda_b_role"] = dict(LAMBDA_B_ROLE)
        out["lambda_iou_gate"] = "integer_blob_bbox"
    if measurement in (TARGET_MEASUREMENT_VISIBLE, TARGET_MEASUREMENT_MESH):
        out["min_contour_points"] = MIN_CONTOUR_POINTS
        out["min_arc_points"] = MIN_ARC_POINTS
    if measurement == TARGET_MEASUREMENT_MESH:
        if mesh is not None:
            out["blue_material"] = mesh.get("blue_material")
            out["mesh_geometries"] = list(mesh.get("geometries") or [])
            out["blue_normal_z_max"] = mesh.get("blue_normal_z_max")
            out["mesh_asset"] = mesh.get("asset")
            out["mesh_sha256"] = mesh.get("sha256")
            out["mesh_scale"] = list(mesh.get("scale") or [])
        else:
            out["blue_material"] = "si_metal_roof-material"
            out["mesh_geometries"] = ["Mesh_3424-mesh", "Mesh_3981-mesh"]
            out["blue_normal_z_max"] = 0.5
    return out


def _apply_lambda_observation(recs: list[dict], view: dict,
                              t_sample: dict, t_row: dict) -> None:
    """Stage 3p: overwrite the integer bbox with the lambda-corrected
    50% blueness edges (prereg T16_CALIBRATION_STAGE3P_PREREG_20261114).

    The IoU gate already ran on the integer blob bbox; here the per-frame
    mask-function subpixel edges are aggregated (median over frames) and
    the width is corrected by the frozen per-role slope:
    w_corr = w50 - b_role * lam_w * fx_decl / d.  The height and the
    centre stay at the 50% edges.  With fewer than two valid frames the
    integer bbox is kept and recorded as an integer fallback.
    """
    edges = []
    for rec in recs:
        e = subpixel_edge_frame(rec["frame"])
        if e is not None:
            edges.append(e)
    t_row["lambda_frames"] = len(edges)
    if len(edges) < TARGET_MIN_FRAMES:
        t_row["lambda_mode"] = "integer_fallback"
        return
    e_lo = float(np.median([e["e_lo"] for e in edges]))
    e_hi = float(np.median([e["e_hi"] for e in edges]))
    e_top = float(np.median([e["e_top"] for e in edges]))
    e_bot = float(np.median([e["e_bot"] for e in edges]))
    lam_w = float(np.median([e["lam_w"] for e in edges]))
    b = float(LAMBDA_B_ROLE.get(view["role"], 0.0))
    fx_decl = float(view["fx"])
    d = float(t_sample["depth_m"])
    w50 = e_hi - e_lo - 1.0
    h50 = e_bot - e_top - 1.0
    cu = 0.5 * (e_lo + e_hi) - 0.5
    cv = 0.5 * (e_top + e_bot) - 0.5
    w_corr = w50 - b * lam_w * fx_decl / d
    t_sample["observed_bbox"] = (cu - w_corr / 2.0, cu + w_corr / 2.0,
                                 cv - h50 / 2.0, cv + h50 / 2.0)
    t_sample["lambda_width_px"] = lam_w
    t_sample["lambda_correction_px"] = -b * lam_w * fx_decl / d
    t_sample["obs_mode"] = "lambda50"
    t_row["lambda_mode"] = "lambda50"
    t_row["lambda_width_px"] = lam_w
    t_row["lambda_correction_px"] = -b * lam_w * fx_decl / d


def _target_sample(recs: list[dict], view: dict, site: str,
                   pose_index: int) -> tuple[dict | None, dict]:
    """Build one target sample per pose/view, or a recorded rejection.

    The per-frame gate is the Stage 3 pre-registered one: the blue mask
    must yield one component of at least 300 px and IoU >= 0.55 against
    the box projected from the engine-reported 3D corners.  A pose is
    usable only when at least 2/3 frames pass; the median observed box
    and depth then represent that pose.
    """
    frame_gate: list[dict] = []
    ok: list[tuple[dict, np.ndarray, float, dict]] = []
    for rec in recs:
        if not rec.get("target_present"):
            frame_gate.append({"frame": rec["file"], "reason": "no_target"})
            continue
        corners = np.asarray(rec.get("target_bbox"), float)
        if corners.shape != (8, 3) or not np.isfinite(corners).all():
            frame_gate.append({"frame": rec["file"], "reason": "bad_bbox"})
            continue
        pred = _predicted_target_bbox(rec, view, {}, corners)
        if pred is None:
            frame_gate.append({"frame": rec["file"],
                               "reason": "no_projection"})
            continue
        cam = view_axes(rec, view, {})[0]
        try:
            depth = bbox_depth(cam, corners)
        except ValueError:
            frame_gate.append({"frame": rec["file"], "reason": "bad_bbox"})
            continue
        ev = evaluate_target(rec["frame"], pred, depth, view["fx"],
                             min_iou=TARGET_MIN_IOU)
        if not ev["ok"]:
            frame_gate.append({"frame": rec["file"],
                               "reason": ev["reason"], "iou": ev["iou"],
                               "area_px": ev["area_px"]})
            continue
        frame_gate.append({"frame": rec["file"], "reason": "ok",
                           "iou": ev["iou"], "area_px": ev["area_px"]})
        ok.append((rec, corners, depth, ev))
    row = {
        "site": site, "pose_index": pose_index, "role": view["role"],
        "n_frames": len(recs), "n_ok": len(ok),
        "frame_gate": frame_gate,
    }
    if len(ok) < TARGET_MIN_FRAMES:
        row.update({"accepted": False,
                    "reason": "insufficient_target_frames",
                    "median_iou": None, "ious": []})
        return None, row
    observed = np.median(
        np.asarray([item[3]["observed_bbox"] for item in ok], float), axis=0)
    depth = float(np.median([item[2] for item in ok]))
    ious = [float(item[3]["iou"]) for item in ok]
    # Keep the pose record whose observed box is closest to the median so
    # the projected box and the median observation refer to one frame.
    diffs = [float(np.abs(np.asarray(item[3]["observed_bbox"])
                          - observed).sum()) for item in ok]
    rec0, corners0 = ok[int(np.argmin(diffs))][:2]
    sample = {
        "site": site, "pose_index": pose_index,
        "role": view["role"],
        "observed_bbox": tuple(float(v) for v in observed),
        "depth_m": depth, "rec": rec0, "view": view,
        "corners": np.asarray(corners0, float),
        "median_iou": float(np.median(ious)),
        "pose_station_m": rec0["pose_station_m"],
        "pose_lateral_m": rec0["pose_lateral_m"],
        "pose_yaw_deg": rec0["pose_yaw_deg"],
    }
    row.update({"accepted": True, "reason": "ok",
                "median_iou": sample["median_iou"], "ious": ious})
    return sample, row


def _target_sample_visible(recs: list[dict], view: dict, site: str,
                           pose_index: int) -> tuple[dict | None, dict]:
    """Stage 3c pose sample: visible-face mask IoU + observed contour."""
    frame_gate: list[dict] = []
    ok: list[dict] = []
    for rec in recs:
        if not rec.get("target_present"):
            frame_gate.append({"frame": rec["file"], "reason": "no_target"})
            continue
        corners = np.asarray(rec.get("target_bbox"), float)
        if corners.shape != (8, 3) or not np.isfinite(corners).all():
            frame_gate.append({"frame": rec["file"], "reason": "bad_bbox"})
            continue
        try:
            yaw = panel_yaw_deg(corners)
        except ValueError:
            frame_gate.append({"frame": rec["file"], "reason": "bad_bbox"})
            continue
        cam = view_axes(rec, view, {})[0]
        pred, reason, faces = _predicted_visible_mask(
            rec, view, {}, corners, yaw)
        if pred is None:
            frame_gate.append({"frame": rec["file"], "reason": reason,
                               "visible_faces": faces})
            continue
        blob = largest_blob(blue_mask(rec["frame"]))
        if blob is None:
            frame_gate.append({"frame": rec["file"], "reason": "no_target"})
            continue
        obs_mask, obs_area = blob
        iou = mask_iou(obs_mask, pred)
        if iou < TARGET_MIN_IOU:
            frame_gate.append({"frame": rec["file"],
                               "reason": "target_iou", "iou": iou,
                               "observed_area_px": obs_area,
                               "predicted_area_px": int(pred.sum()),
                               "visible_faces": faces})
            continue
        try:
            depth = bbox_depth(cam, corners)
        except ValueError:
            frame_gate.append({"frame": rec["file"], "reason": "bad_bbox"})
            continue
        ys, xs = np.nonzero(obs_mask)
        bbox = (float(xs.min()), float(xs.max()),
                float(ys.min()), float(ys.max()))
        contour = outer_contour(obs_mask)
        frame_gate.append({
            "frame": rec["file"], "reason": "ok", "iou": iou,
            "observed_area_px": obs_area,
            "predicted_area_px": int(pred.sum()),
            "visible_faces": faces,
            "contour_points": (int(len(contour)) if contour is not None
                               else 0),
        })
        ok.append({"rec": rec, "corners": corners, "yaw": yaw,
                   "depth": depth, "observed_bbox": bbox,
                   "observed_area_px": obs_area,
                   "observed_contour": contour, "visible_faces": faces,
                   "predicted_area_px": int(pred.sum()), "iou": iou})
    row = {
        "site": site, "pose_index": pose_index, "role": view["role"],
        "measurement": TARGET_MEASUREMENT_VISIBLE,
        "n_frames": len(recs), "n_ok": len(ok),
        "frame_gate": frame_gate,
    }
    if len(ok) < TARGET_MIN_FRAMES:
        row.update({"accepted": False,
                    "reason": "insufficient_target_frames",
                    "median_iou": None, "ious": []})
        return None, row
    areas = [item["observed_area_px"] for item in ok]
    median_area = float(np.median(areas))
    pick = min(ok, key=lambda item: (
        abs(item["observed_area_px"] - median_area), item["rec"]["file"]))
    ious = [float(item["iou"]) for item in ok]
    sample = {
        "site": site, "pose_index": pose_index, "role": view["role"],
        "measurement": TARGET_MEASUREMENT_VISIBLE,
        "observed_bbox": pick["observed_bbox"],
        "observed_contour": pick["observed_contour"],
        "observed_area_px": pick["observed_area_px"],
        "predicted_area_px": pick["predicted_area_px"],
        "visible_faces": pick["visible_faces"],
        "target_yaw_deg": pick["yaw"],
        "depth_m": pick["depth"], "rec": pick["rec"], "view": view,
        "corners": np.asarray(pick["corners"], float),
        "median_iou": float(np.median(ious)),
        "pose_station_m": pick["rec"]["pose_station_m"],
        "pose_lateral_m": pick["rec"]["pose_lateral_m"],
        "pose_yaw_deg": pick["rec"]["pose_yaw_deg"],
    }
    row.update({"accepted": True, "reason": "ok",
                "median_iou": sample["median_iou"], "ious": ious,
                "observed_area_px": int(pick["observed_area_px"]),
                "predicted_area_px": int(pick["predicted_area_px"]),
                "visible_faces": pick["visible_faces"],
                "contour_points": (int(len(pick["observed_contour"]))
                                   if pick["observed_contour"] is not None
                                   else 0)})
    return sample, row


def _target_sample_mesh(recs: list[dict], view: dict, site: str,
                        pose_index: int, mesh: dict | None,
                        mesh_error: str | None = None
                        ) -> tuple[dict | None, dict]:
    """Stage 3d pose sample: depth-buffered blue-material mask IoU."""
    frame_gate: list[dict] = []
    ok: list[dict] = []
    if mesh is None:
        error = mesh_error or "mesh_unavailable"
        for rec in recs:
            frame_gate.append({"frame": rec["file"],
                               "reason": "invalid_mesh", "error": error})
        return None, {
            "site": site, "pose_index": pose_index, "role": view["role"],
            "measurement": TARGET_MEASUREMENT_MESH,
            "n_frames": len(recs), "n_ok": 0,
            "accepted": False, "reason": "invalid_mesh",
            "frame_gate": frame_gate, "median_iou": None, "ious": [],
        }
    for rec in recs:
        if not rec.get("target_present"):
            frame_gate.append({"frame": rec["file"], "reason": "no_target"})
            continue
        corners = np.asarray(rec.get("target_bbox"), float)
        if corners.shape != (8, 3) or not np.isfinite(corners).all():
            frame_gate.append({"frame": rec["file"], "reason": "bad_bbox"})
            continue
        cam = view_axes(rec, view, {})[0]
        try:
            visible = panel_mesh_visible(mesh, corners, cam)
        except (KeyError, ValueError) as exc:
            frame_gate.append({"frame": rec["file"],
                               "reason": "invalid_mesh", "error": str(exc)})
            continue
        pred, reason, stats = _predicted_mesh_blue_mask(
            rec, view, {}, visible)
        if pred is None:
            frame_gate.append({"frame": rec["file"], "reason": reason,
                               **stats})
            continue
        blob = largest_blob(blue_mask(rec["frame"]))
        if blob is None:
            frame_gate.append({"frame": rec["file"], "reason": "no_target"})
            continue
        obs_mask, obs_area = blob
        iou = mask_iou(obs_mask, pred)
        if iou < TARGET_MIN_IOU:
            frame_gate.append({
                "frame": rec["file"], "reason": "target_iou", "iou": iou,
                "observed_area_px": obs_area,
                "predicted_area_px": int(pred.sum()),
                "n_visible_triangles": stats.get("n_visible_triangles"),
                "n_blue_triangles": stats.get("n_blue_triangles"),
            })
            continue
        try:
            depth = bbox_depth(cam, corners)
        except ValueError:
            frame_gate.append({"frame": rec["file"], "reason": "bad_bbox"})
            continue
        fit_visible = _visible_for_residual(rec, view, visible)
        ys, xs = np.nonzero(obs_mask)
        bbox = (float(xs.min()), float(xs.max()),
                float(ys.min()), float(ys.max()))
        contour = outer_contour(obs_mask)
        if contour is None or len(contour) < MIN_CONTOUR_POINTS:
            frame_gate.append({"frame": rec["file"],
                               "reason": "invalid_contour",
                               "contour_points": (0 if contour is None
                                                  else int(len(contour)))})
            continue
        frame_gate.append({
            "frame": rec["file"], "reason": "ok", "iou": iou,
            "observed_area_px": obs_area,
            "predicted_area_px": int(pred.sum()),
            "n_visible_triangles": stats.get("n_visible_triangles"),
            "n_blue_triangles": stats.get("n_blue_triangles"),
            "contour_points": int(len(contour)),
        })
        ok.append({"rec": rec, "corners": corners, "depth": depth,
                   "observed_bbox": bbox, "observed_area_px": obs_area,
                   "observed_contour": contour,
                   "mesh_visible": fit_visible,
                   "predicted_area_px": int(pred.sum()), "iou": iou})
    row = {
        "site": site, "pose_index": pose_index, "role": view["role"],
        "measurement": TARGET_MEASUREMENT_MESH,
        "n_frames": len(recs), "n_ok": len(ok),
        "frame_gate": frame_gate,
    }
    if len(ok) < TARGET_MIN_FRAMES:
        row.update({"accepted": False,
                    "reason": "insufficient_target_frames",
                    "median_iou": None, "ious": []})
        return None, row
    areas = [item["observed_area_px"] for item in ok]
    median_area = float(np.median(areas))
    pick = min(ok, key=lambda item: (
        abs(item["observed_area_px"] - median_area), item["rec"]["file"]))
    ious = [float(item["iou"]) for item in ok]
    sample = {
        "site": site, "pose_index": pose_index, "role": view["role"],
        "measurement": TARGET_MEASUREMENT_MESH,
        "observed_bbox": pick["observed_bbox"],
        "observed_contour": pick["observed_contour"],
        "observed_area_px": pick["observed_area_px"],
        "predicted_area_px": pick["predicted_area_px"],
        "mesh_visible": pick["mesh_visible"],
        "target_yaw_deg": panel_yaw_deg(pick["corners"]),
        "depth_m": pick["depth"], "rec": pick["rec"], "view": view,
        "corners": np.asarray(pick["corners"], float),
        "median_iou": float(np.median(ious)),
        "pose_station_m": pick["rec"]["pose_station_m"],
        "pose_lateral_m": pick["rec"]["pose_lateral_m"],
        "pose_yaw_deg": pick["rec"]["pose_yaw_deg"],
    }
    row.update({"accepted": True, "reason": "ok",
                "median_iou": sample["median_iou"], "ious": ious,
                "observed_area_px": int(pick["observed_area_px"]),
                "predicted_area_px": int(pick["predicted_area_px"]),
                "contour_points": int(len(pick["observed_contour"]))})
    return sample, row


def load_attempt(attempt: Path, site: str | None = None,
                 measurement_gate: bool = False,
                 target: bool = False,
                 target_measurement: str = TARGET_MEASUREMENT_BBOX,
                 target_asset: str | None = None,
                 beamng_home: str | Path | None = None
                 ) -> tuple[list[dict], dict, dict, list[dict]]:
    if target_measurement not in TARGET_MEASUREMENTS:
        raise ValueError(f"unknown target measurement: {target_measurement}")
    attempt = Path(attempt)
    manifest_data: dict = {}
    try:
        manifest_data = json.loads(
            (attempt / "attempt_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest_data = {}
    if site is None:
        site = str(manifest_data.get("site") or "unknown")
    if target_asset is None:
        target_asset = str(
            (manifest_data.get("target") or {}).get("asset")
            or DEFAULT_PANEL_ASSET)
    mesh = None
    mesh_error = None
    if target and target_measurement == TARGET_MEASUREMENT_MESH:
        try:
            mesh = load_panel_mesh(str(target_asset),
                                   beamng_home=beamng_home)
        except (OSError, ValueError, KeyError) as exc:
            mesh_error = f"{type(exc).__name__}: {exc}"
    probe = json.loads((attempt / "probe.json").read_text(encoding="utf-8"))
    cal = probe.get("calibration") or {}
    lines = _load_lines(attempt / "probe.built.json")
    frames_dir = attempt / "probe.frames"
    by_pose_role: dict[tuple[int, str], list[dict]] = {}
    for fp in sorted(frames_dir.glob("frame_*.npz")):
        with np.load(fp, allow_pickle=True) as z:
            rec = {
                "file": fp.name,
                "frame": np.asarray(z["frame"], np.uint8),
                "pos": np.asarray(z["pos"], float),
                "heading": float(z["heading"]),
                "role": str(z["role"]),
                "mount_offset": np.asarray(z["mount_offset"], float),
                "mount_fwd": np.asarray(z["mount_fwd"], float),
                "mount_up": np.asarray(z["mount_up"], float),
                "fov_deg": float(z["fov_deg"]),
                "pose_station_m": float(z["pose_station_m"]),
                "pose_lateral_m": float(z["pose_lateral_m"]),
                "pose_yaw_deg": float(z["pose_yaw_deg"]),
                "target_present": (bool(np.asarray(z["target_present"]).item())
                                   if "target_present" in z.files else False),
                "target_bbox": (np.asarray(z["target_bbox"], float)
                                if "target_bbox" in z.files else None),
                "target_depth_m": (float(np.asarray(z["target_depth_m"]).item())
                                   if "target_depth_m" in z.files else None),
                "target_id": (str(np.asarray(z["target_id"]).item())
                              if "target_id" in z.files else ""),
            }
        pi = int(fp.name.split("_")[1])
        by_pose_role.setdefault((pi, rec["role"]), []).append(rec)

    samples, errors = [], []
    gate_samples: list[dict] = []
    target_samples: list[dict] = []
    target_rows: list[dict] = []
    for (pi, role), recs in sorted(by_pose_role.items()):
        view = declared_view(recs[0])
        if target:
            if target_measurement == TARGET_MEASUREMENT_MESH:
                t_sample, t_row = _target_sample_mesh(
                    recs, view, site, pi, mesh, mesh_error)
            elif target_measurement == TARGET_MEASUREMENT_VISIBLE:
                t_sample, t_row = _target_sample_visible(
                    recs, view, site, pi)
            elif target_measurement == TARGET_MEASUREMENT_SIZE:
                # Stage 3l reuses the Stage 3 gate observation (largest
                # blue blob + IoU against the engine-corner box) and only
                # changes the residual after the gate.
                t_sample, t_row = _target_sample(recs, view, site, pi)
                t_row["measurement"] = TARGET_MEASUREMENT_SIZE
                if t_sample is not None:
                    t_sample["measurement"] = TARGET_MEASUREMENT_SIZE
            elif target_measurement == TARGET_MEASUREMENT_SIZE_LAMBDA:
                # Stage 3p: same IoU gate, then the lambda-corrected 50%
                # blueness edges replace the integer bbox.
                t_sample, t_row = _target_sample(recs, view, site, pi)
                t_row["measurement"] = TARGET_MEASUREMENT_SIZE_LAMBDA
                if t_sample is not None:
                    t_sample["measurement"] = TARGET_MEASUREMENT_SIZE_LAMBDA
                    _apply_lambda_observation(recs, view, t_sample, t_row)
            else:
                t_sample, t_row = _target_sample(recs, view, site, pi)
            target_rows.append(t_row)
            if t_sample is not None:
                target_samples.append(t_sample)
        for line_role, line in lines.items():
            per_frame = []
            frame_gate = []
            for rec in recs:
                sample = _precompute(rec, line, view)
                if sample is None:
                    frame_gate.append({"frame": rec["file"],
                                       "reason": "no_sample"})
                    continue
                if measurement_gate:
                    gate = _gate_sample(sample)
                    if not gate["ok"]:
                        frame_gate.append({
                            "frame": rec["file"], "reason": gate["reason"],
                            "node_range": gate["node_range"],
                            "node_mad_max": gate["node_mad_max"],
                        })
                        continue
                    val = gate["value"]
                else:
                    val = measure(sample, {})
                if val is None:
                    frame_gate.append({"frame": rec["file"],
                                       "reason": "no_value"})
                    continue
                per_frame.append((val, sample))
                if measurement_gate:
                    frame_gate.append({"frame": rec["file"],
                                       "reason": "ok"})
            min_frames = GATE_MIN_FRAMES if measurement_gate else MIN_FRAMES
            reason = None
            if len(per_frame) < min_frames:
                reason = ("insufficient_gate_frames" if measurement_gate
                          else "insufficient_measurements")
            vals = [v for v, _ in per_frame]
            if reason is None and measurement_gate and vals \
                    and max(vals) - min(vals) > GATE_FRAME_AGREEMENT_M:
                reason = "frame_disagreement"
            if reason is not None:
                errors.append({"pose_index": pi, "role": role,
                               "line_role": line_role, "error": reason})
                if measurement_gate:
                    gate_samples.append({
                        "site": site, "pose_index": pi, "role": role,
                        "line_role": line_role, "accepted": False,
                        "reason": reason, "n_frames": len(recs),
                        "n_gate_ok": len(per_frame),
                        "frame_gate": frame_gate,
                    })
                continue
            samples.append({
                "site": site,
                "pose_index": pi, "role": role, "line_role": line_role,
                "value": float(np.median(vals)),
                "values": vals,
                "sample": per_frame[0][1],
                "pose_station_m": recs[0]["pose_station_m"],
                "pose_lateral_m": recs[0]["pose_lateral_m"],
                "pose_yaw_deg": recs[0]["pose_yaw_deg"],
            })
            if measurement_gate:
                gate_samples.append({
                    "site": site, "pose_index": pi, "role": role,
                    "line_role": line_role, "accepted": True,
                    "reason": "ok", "n_frames": len(recs),
                    "n_gate_ok": len(per_frame),
                    "frame_gate": frame_gate,
                })
    meta = {"errors": errors, "n_frames": len(by_pose_role), "site": site}
    if measurement_gate:
        meta["gate"] = {"enabled": True, "constants": _gate_constants(),
                        "samples": gate_samples}
    if target:
        meta["target"] = {
            "enabled": True,
            "constants": _target_constants(target_measurement, mesh),
            "samples": target_rows,
        }
        if target_measurement == TARGET_MEASUREMENT_MESH:
            meta["target"]["mesh"] = ({
                "asset": mesh.get("asset"),
                "sha256": mesh.get("sha256"),
                "geometries": list(mesh.get("geometries") or []),
                "scale": list(mesh.get("scale") or []),
                "blue_material": mesh.get("blue_material"),
                "blue_normal_z_max": mesh.get("blue_normal_z_max"),
            } if mesh is not None else {"error": mesh_error})
    return samples, cal, meta, target_samples


def _keys(samples: list[dict]) -> list[str]:
    return [f"{s['pose_index']}/{s['role']}/{s['line_role']}" for s in samples]


def _param_spec(roles: list[str], *, pitch: bool = False,
                roll: bool = False, lateral: bool = False
                ) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    names, lo, hi, defaults = [], [], [], {}
    for role in roles:
        names += [f"fx_{role}", f"cx_{role}"]
    names.append("gz_off")
    if lateral:
        names.append(CAM_DX_PARAM)
    if pitch:
        names += [f"pitch_off_{r}" for r in roles]
    if roll:
        names += [f"roll_off_{r}" for r in roles]
    for name in names:
        if name.startswith("fx_"):
            role = name[3:]
            f0 = _role_fx(role)
            lo.append(f0 * 0.80); hi.append(f0 * 1.25); defaults[name] = f0
        elif name.startswith("cx_"):
            lo.append(WIDTH / 2 - 25.0); hi.append(WIDTH / 2 + 25.0)
            defaults[name] = WIDTH / 2.0
        elif name == "gz_off":
            lo.append(-0.5); hi.append(0.5); defaults[name] = 0.0
        elif name == CAM_DX_PARAM:
            lo.append(-CAM_DX_BOUND); hi.append(CAM_DX_BOUND)
            defaults[name] = 0.0
        elif name.startswith("pitch_off_"):
            lo.append(-3.0); hi.append(3.0); defaults[name] = 0.0
        elif name.startswith("roll_off_"):
            lo.append(-15.0); hi.append(15.0); defaults[name] = 0.0
    return names, np.asarray(lo), np.asarray(hi), defaults


def _role_fx(role: str) -> float:
    from beamng_autopilot.vision.ring import CALIBRATION_RING, CAMERA_RING
    mount = next((m for m in CAMERA_RING + CALIBRATION_RING
                  if m.role == role), None)
    if mount is None:
        raise KeyError(f"unknown camera role: {role}")
    return (HEIGHT / 2.0) / np.tan(np.deg2rad(mount.fov_deg) / 2.0)


def predict(samples: list[dict], params: dict) -> list[float | None]:
    return [measure(s["sample"], params) for s in samples]


def fit(samples: list[dict], roles: list[str], *, pitch=False,
        roll=False, lateral=False, train_index=None, init: dict | None = None,
        targets: list[dict] | None = None,
        target_measurement: str = TARGET_MEASUREMENT_BBOX,
        line_keep: set[int] | None = None) -> dict:
    if target_measurement not in TARGET_MEASUREMENTS:
        raise ValueError(f"unknown target measurement: {target_measurement}")
    names, lo, hi, defaults = _param_spec(
        roles, pitch=pitch, roll=roll, lateral=lateral)
    p0 = np.array([defaults[n] for n in names], float)
    if init:
        p0 = np.clip(np.array([float(init.get(n, defaults[n]))
                               for n in names], float), lo, hi)
    use = range(len(samples)) if train_index is None else train_index
    use = list(use)
    if line_keep is not None:
        use = [i for i in use if i in line_keep]
    if not use:
        return {"status": "empty", "params": {}, "values": []}
    initial = predict(samples, _params_dict(p0, names))
    if any(initial[i] is None for i in use):
        return {"status": "unknown_missing", "params": {},
                "values": initial, "missing": [i for i in use
                                               if initial[i] is None]}

    def residual(vec):
        params = _params_dict(vec, names)
        vals = predict(samples, params)
        base = np.asarray([vals[i] for i in use], float)
        if targets:
            return np.concatenate([
                base, target_residuals(targets, params,
                                       measurement=target_measurement)])
        return base

    result = least_squares(
        residual, p0, bounds=(lo, hi), x_scale="jac",
        max_nfev=FIT_MAX_NFEV, ftol=FIT_TOL, xtol=FIT_TOL, gtol=FIT_TOL)
    params = _params_dict(result.x, names)
    vals = predict(samples, params)
    jac = np.asarray(result.jac, float) * np.array(
        [max(abs(hi[k] - lo[k]), 1e-9) for k in range(len(names))]
    )[None, :]
    try:
        cond = float(np.linalg.cond(jac))
    except np.linalg.LinAlgError:
        cond = float("inf")
    bound_hit = [
        n for n, v, l, h in zip(names, result.x, lo, hi)
        if (v <= l + 1e-6 * (h - l) or v >= h - 1e-6 * (h - l))
    ]
    print(f"[fit] n={len(use)} k={len(names)} nfev={int(result.nfev)} "
          f"status={int(result.status)} cost={float(result.cost):.6g}",
          flush=True)
    return {"status": int(result.status), "params": params, "values": vals,
            "condition_number": cond, "bound_hit": bound_hit,
            "cost": float(result.cost), "nfev": int(result.nfev)}


def _params_dict(vec, names) -> dict:
    return {n: float(v) for n, v in zip(names, vec)}


def _gz_line_keep(samples: list[dict]) -> set[int]:
    """Indices of the lines allowed to estimate gz in Stage 3l.

    Pre-registered model: lines observed at lateral=0, yaw=0 poses from
    front_main, front_narrow and cal_high only.  cal_low and every +/-2 m
    line stay out of the fit and are reported as validation diagnostics.
    """
    return {
        i for i, s in enumerate(samples)
        if s["role"] in TARGET_PRIMARY_GZ_ROLES
        and abs(float(s.get("pose_lateral_m") or 0.0)) <= 1e-9
        and abs(float(s.get("pose_yaw_deg") or 0.0)) <= 1e-9
    }


def _fx_spread_ratio(starts: list[dict], roles: list[str]) -> dict:
    out = {}
    for role in roles:
        vals = [float(s["params"][f"fx_{role}"])
                for s in starts if s.get("params")]
        if len(vals) < 2:
            out[role] = None
        else:
            mean = float(np.mean(vals))
            out[role] = (float(max(vals) - min(vals)) / mean
                         if abs(mean) > 1e-9 else None)
    return out


def fit_multistart(samples: list[dict], roles: list[str], *,
                   targets: list[dict],
                   target_measurement: str = TARGET_MEASUREMENT_SIZE,
                   line_keep: set[int] | None = None,
                   lateral: bool = False,
                   factors=TARGET_PRIMARY_START_FACTORS) -> dict:
    """Fit from declared/0.95x/1.05x fx and keep the lowest-cost start."""
    names, _lo, _hi, defaults = _param_spec(roles, lateral=lateral)
    starts = []
    for factor in factors:
        init = {n: defaults[n] for n in names}
        for role in roles:
            init[f"fx_{role}"] = defaults[f"fx_{role}"] * float(factor)
        rec = fit(samples, roles, init=init, targets=targets,
                  target_measurement=target_measurement,
                  line_keep=line_keep, lateral=lateral)
        starts.append({
            "factor": float(factor),
            "status": rec.get("status"),
            "cost": rec.get("cost"),
            "nfev": rec.get("nfev"),
            "bound_hit": rec.get("bound_hit"),
            "params": rec.get("params"),
        })
    valid = [s for s in starts if s.get("cost") is not None and s.get("params")]
    if not valid:
        return {"status": "empty", "params": {}, "values": [],
                "starts": starts, "selected_factor": None,
                "fx_spread_ratio": {r: None for r in roles}}
    pick = min(valid, key=lambda s: float(s["cost"]))
    params = dict(pick["params"])
    return {
        "status": pick.get("status"),
        "params": params,
        "values": predict(samples, params),
        "cost": float(pick["cost"]),
        "nfev": pick.get("nfev"),
        "bound_hit": list(pick.get("bound_hit") or []),
        "selected_factor": pick["factor"],
        "starts": starts,
        "fx_spread_ratio": _fx_spread_ratio(starts, roles),
    }


def _fit_converged(rec: dict | None) -> bool:
    """A usable least-squares result must have parameters and status 1-4."""
    return bool(rec and rec.get("params")
                and rec.get("status") in (1, 2, 3, 4))


def _param_range_report(params_list: list[dict], roles: list[str], *,
                        lateral: bool = True) -> dict:
    """Cross-fit parameter stability for Stage 3n (pre-registered §5).

    ``params_list`` is one parameter dict per independent fit (four site
    fits or four leave-one-site folds).  The caller keeps every fit; this
    helper only reports and evaluates ranges, never selects a best fit.
    """
    params_list = [p for p in params_list if p]
    ranges: dict[str, float] = {}
    if params_list:
        for name in params_list[0]:
            vals = [float(p[name]) for p in params_list if name in p]
            if len(vals) >= 2:
                ranges[name] = float(max(vals) - min(vals))
    fx_rel = {}
    fx_ok = True
    for role in roles:
        vals = [float(p[f"fx_{role}"]) for p in params_list
                if f"fx_{role}" in p]
        if len(vals) < 2 or abs(float(np.mean(vals))) <= 1e-9:
            fx_rel[role] = None
            fx_ok = False
            continue
        fx_rel[role] = float(max(vals) - min(vals)) / float(np.mean(vals))
        fx_ok = fx_ok and fx_rel[role] <= 0.05
    cx_ranges = {f"cx_{r}": ranges.get(f"cx_{r}") for r in roles}
    cx_ok = all(v is not None and v <= 2.0 for v in cx_ranges.values())
    gz_range = ranges.get("gz_off")
    gz_ok = gz_range is not None and gz_range <= GZ_RANGE_MAX
    dx_range = ranges.get(CAM_DX_PARAM) if lateral else None
    dx_ok = (not lateral
             or (dx_range is not None and dx_range <= CAM_DX_RANGE_MAX))
    return {
        "n_fits": len(params_list),
        "param_ranges": ranges,
        "fx_relative_ranges": fx_rel,
        "cx_ranges": cx_ranges,
        "gz_range": gz_range,
        "cam_dx_range": dx_range,
        "pass": bool(fx_ok and cx_ok and gz_ok and dx_ok),
    }


def _stage3n_site_check(attempts: list[Path], sites: list[str]) -> None:
    if len(attempts) != len(STAGE3N_SITES):
        raise SystemExit(
            "Stage 3n 需要且只接受 S1/S2/S3/P 四个 attempt")
    if len({str(Path(a)) for a in attempts}) != len(attempts):
        raise SystemExit("Stage 3n attempt 路径重复")
    if len(set(sites)) != len(sites):
        raise SystemExit("Stage 3n site 标签重复")
    if list(sites) != list(STAGE3N_SITES):
        raise SystemExit(
            f"Stage 3n site 顺序/集合必须是 {list(STAGE3N_SITES)}，"
            f"实际 {sites}")


def _stage3n_target_counts(targets: list[dict], roles: list[str],
                           sites: list[str]) -> dict:
    out = {}
    for site in sites:
        out[site] = {}
        for role in roles:
            out[site][role] = sum(
                1 for t in targets
                if str(t.get("site")) == site and t.get("role") == role)
    return out


def _stage3n_early_payload(*, sites: list[str], roles: list[str],
                           source: dict, prereg: str,
                           data_gate: dict, target: dict | None,
                           reason: str, n_samples: int = 0,
                           n_targets: int = 0) -> dict:
    payload = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "prereg": prereg,
        "solver": {"four_site": True,
                   "lateral_offset_param": CAM_DX_PARAM,
                   "start_factors": list(TARGET_PRIMARY_START_FACTORS),
                   "gz_line_roles": list(TARGET_PRIMARY_GZ_ROLES)},
        "tool_sha256": _sha256(Path(__file__)),
        "roles": roles,
        "sites": sites,
        "n_samples": n_samples,
        "n_targets": n_targets,
        "n_params": 10,
        "data_gate": data_gate,
        "target": target,
        "target_measurement": TARGET_MEASUREMENT_SIZE,
        "full_fit": {"status": "not_run_data_gate", "params": {},
                     "values": []},
        "view_holdout": {},
        "pose_folds": {},
        "site_fits": {},
        "site_holdout": {},
        "site_coverage": {},
        "site_stability": {},
        "fold_stability": {},
        "multi_start": {},
        "fx_profile": {},
        "validation_lines": {},
        "target_fit": None,
        "criteria": {},
        "verdict": {"verdict": "UNKNOWN", "reason": reason},
    }
    payload.update(source)
    return payload


def _target_component_stats(targets: list[dict], params: dict) -> dict:
    """Unweighted Stage 3l target residuals in metres, per component."""
    comps: dict[str, list[float]] = {
        "width_m": [], "height_m": [], "center_u_m": []}
    for t in targets:
        comp = _size_residual_components(t, params)
        if comp is None:
            for key in comps:
                comps[key].append(TARGET_INVALID_M)
            continue
        for key, val in zip(comps, comp):
            comps[key].append(float(val))
    out = {}
    all_vals: list[float] = []
    for key, vals in comps.items():
        arr = np.asarray(vals, float)
        all_vals.extend(np.abs(arr).tolist())
        out[key] = {
            "median": float(np.median(np.abs(arr))) if len(arr) else None,
            "max": float(np.max(np.abs(arr))) if len(arr) else None,
            "n": int(len(arr)),
        }
    all_arr = np.asarray(all_vals, float)
    out["combined"] = {
        "median": float(np.median(all_arr)) if len(all_arr) else None,
        "max": float(np.max(all_arr)) if len(all_arr) else None,
        "n": int(len(all_arr)),
    }
    return out


def _abs_median(vals: list[float]) -> float | None:
    arr = np.asarray([abs(float(v)) for v in vals if v is not None], float)
    return float(np.median(arr)) if len(arr) else None


def _abs_stats(vals) -> tuple[float | None, float | None]:
    arr = np.asarray([abs(v) for v in vals if v is not None], float)
    if not len(arr):
        return None, None
    return float(np.median(arr)), float(np.max(arr))


def _heldout(samples: list[dict], rec: dict, predicate) -> tuple[float | None, float | None]:
    idx = [i for i, s in enumerate(samples) if predicate(s)]
    vals = [rec["values"][i] for i in idx]
    return _abs_stats(vals)


def _fx_profile(samples: list[dict], roles: list[str], full: dict,
                targets: list[dict] | None = None,
                target_measurement: str = TARGET_MEASUREMENT_BBOX) -> dict:
    out = {}
    for role in roles:
        base_fx = full["params"][f"fx_{role}"]
        names, lo, hi, _ = _param_spec(roles)
        keep = [names.index(f"cx_{role}"), names.index("gz_off")]
        idx = [i for i, s in enumerate(samples) if s["role"] == role]
        own = [samples[i] for i in idx]
        own_targets = [t for t in (targets or []) if t["role"] == role]
        base = _abs_stats([full["values"][i] for i in idx])[0]
        rows = []
        # 预注册 §4.4：固定该视角 fx，只重拟合该视角 cx 与共享 gz，
        # 且只用该视角样本；其余视角参数保持联合拟合值。
        # 判据只读 ±5%/±10%；±15%/±20% 仅检查脊外是否有第二个盆地。
        for factor in (0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10,
                       1.15, 1.20, 1.25):
            if factor == 1.0:
                rows.append({"factor": factor, "fx": base_fx,
                             "abs_median": base,
                             "target_weighted_abs_median": (
                                 _abs_stats(target_residuals(
                                     own_targets, full["params"],
                                     measurement=target_measurement))[0]
                                 if own_targets else None)})
                continue
            fixed = base_fx * factor
            p0 = np.array([full["params"][names[k]] for k in keep], float)

            def residual(vec, _keep=keep, _names=names, _fixed=fixed):
                params = dict(full["params"])
                params.update({n: float(v) for n, v in zip(
                    [_names[k] for k in _keep], vec)})
                params[f"fx_{role}"] = _fixed
                vals = predict(own, params)
                base_vals = np.asarray(
                    [v for v in vals if v is not None], float)
                if own_targets:
                    return np.concatenate([
                        base_vals, target_residuals(
                            own_targets, params,
                            measurement=target_measurement)])
                return base_vals

            r = least_squares(residual, p0,
                              bounds=(np.asarray(lo)[keep],
                                      np.asarray(hi)[keep]),
                              x_scale="jac",
                              max_nfev=PROFILE_MAX_NFEV,
                              ftol=PROFILE_TOL, xtol=PROFILE_TOL,
                              gtol=PROFILE_TOL)
            params = dict(full["params"])
            params.update({n: float(v) for n, v in zip(
                [names[k] for k in keep], r.x)})
            params[f"fx_{role}"] = fixed
            med, _ = _abs_stats(predict(own, params))
            rows.append({"factor": factor, "fx": fixed, "abs_median": med,
                         "target_weighted_abs_median": (
                             _abs_stats(target_residuals(
                                 own_targets, params,
                                 measurement=target_measurement))[0]
                             if own_targets else None),
                         "nfev": int(r.nfev), "status": int(r.status)})
        for r in rows:
            r["ratio_vs_base"] = (None if base in (None, 0)
                                  else float(r["abs_median"] / base))
        out[role] = rows
        r5 = [r["ratio_vs_base"] for r in rows
              if r["factor"] in (0.95, 1.05)]
        print(f"[profile] {role} ±5%={r5}", flush=True)
    return out


def _fx_profile_target_primary(
        samples: list[dict], roles: list[str], full: dict,
        targets: list[dict],
        target_measurement: str = TARGET_MEASUREMENT_SIZE,
        line_keep: set[int] | None = None,
        lateral: bool = False) -> dict:
    """Stage 3l/3m profile: refit cx/gz (and dx) at every factor.

    The reported statistic is the median of |eligible line residual| plus
    |target size/centre residual|; both components are unweighted metres.
    cal_low has no eligible line, so its profile is target-only.
    """
    if line_keep is None:
        line_keep = _gz_line_keep(samples)
    out = {}
    names, lo, hi, _ = _param_spec(roles, lateral=lateral)
    keep = [names.index("gz_off")]
    if lateral:
        keep.append(names.index(CAM_DX_PARAM))
    for role in roles:
        base_fx = full["params"][f"fx_{role}"]
        keep_role = [names.index(f"cx_{role}")] + keep
        own = [s for s in samples if s["role"] == role]
        own_line = [s for i, s in enumerate(samples)
                    if s["role"] == role and i in line_keep]
        own_targets = [t for t in targets if t["role"] == role]
        rows = []
        for factor in (0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10,
                       1.15, 1.20, 1.25):
            fixed = base_fx * factor
            p0 = np.array([full["params"][names[k]] for k in keep_role],
                          float)

            def residual(vec, _keep=keep_role, _fixed=fixed):
                params = dict(full["params"])
                params.update({n: float(v) for n, v in zip(
                    [names[k] for k in _keep], vec)})
                params[f"fx_{role}"] = _fixed
                line_vals = np.asarray(
                    [v for v in predict(own_line, params)
                     if v is not None], float)
                if own_targets:
                    return np.concatenate([
                        line_vals,
                        target_residuals(own_targets, params,
                                         measurement=target_measurement)])
                return line_vals

            r = least_squares(
                residual, p0,
                bounds=(np.asarray(lo)[keep_role],
                        np.asarray(hi)[keep_role]),
                x_scale="jac", max_nfev=PROFILE_MAX_NFEV,
                ftol=PROFILE_TOL, xtol=PROFILE_TOL, gtol=PROFILE_TOL)
            params = dict(full["params"])
            params.update({n: float(v) for n, v in zip(
                [names[k] for k in keep_role], r.x)})
            params[f"fx_{role}"] = fixed
            line_vals = [v for v in predict(own_line, params)
                         if v is not None]
            target_stats = _target_component_stats(own_targets, params)
            target_vals = []
            for t in own_targets:
                comp = _size_residual_components(t, params)
                target_vals.extend(
                    [TARGET_INVALID_M] * 3 if comp is None else comp)
            combined = ([abs(float(v)) for v in line_vals]
                        + [abs(float(v)) for v in target_vals])
            rows.append({
                "factor": factor,
                "fx": fixed,
                "line_median_m": _abs_median(line_vals),
                "target_median_m": target_stats["combined"]["median"],
                "target_max_m": target_stats["combined"]["max"],
                "combined_median_m": _abs_median(combined),
                "target_components": target_stats,
                "n_line": len(line_vals),
                "n_targets": len(own_targets),
                "nfev": int(r.nfev),
                "status": int(r.status),
                "bound_hit": [
                    n for n, v, l, h in zip(
                        [names[k] for k in keep_role], r.x,
                        np.asarray(lo)[keep_role],
                        np.asarray(hi)[keep_role])
                    if (v <= l + 1e-6 * (h - l)
                        or v >= h - 1e-6 * (h - l))],
            })
        base = next(r["combined_median_m"] for r in rows
                    if r["factor"] == 1.0)
        # A perfect synthetic baseline can be exactly zero.  Treat
        # zero/zero as ratio 1 and any movement as maximally inconsistent
        # so the ratio stays finite and JSON-safe.
        for row in rows:
            combined = row["combined_median_m"]
            if combined is None:
                row["ratio_vs_base"] = None
            elif base is not None and base > 1e-9:
                row["ratio_vs_base"] = float(combined / base)
            else:
                row["ratio_vs_base"] = 1.0 if combined <= 1e-12 else 1e9
        out[role] = rows
        r5 = [round(r["ratio_vs_base"], 3) for r in rows
              if r["factor"] in (0.95, 1.05)
              and r["ratio_vs_base"] is not None]
        print(f"[profile3l] {role} ±5%={r5}", flush=True)
    return out


def _check_out_path(path: Path) -> Path:
    resolved = path.resolve()
    blocked = (X.CAP_DIR.resolve(),
               (ROOT / "logs" / "m5_seg" / "proving_pool").resolve(),
               (ROOT / "logs" / "m5_seg" / "trainset_t16v2").resolve(),
               CAL_DIR.resolve())
    for root in blocked:
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        raise SystemExit(f"拒绝写入池/采集/标定目录: {resolved}")
    return resolved


def _target_summary(target_meta: dict, sites: list[str],
                    roles: list[str]) -> dict:
    """Aggregate the Stage 3 target feasibility gate.

    Pre-registered floors (Stage 3 §3.1): each site/view must have at
    least six usable poses and IoU median >= 0.55, and each site must
    contribute at least 24 usable target frames.  A row is one pose/view;
    only rows accepted by the 2/3-frame gate contribute frames.
    """
    rows = [r for r in (target_meta.get("samples") or [])
            if r.get("role") in roles and str(r.get("site")) in sites]
    by_site_role: dict = {s: {r: {"attempted": 0, "accepted": 0,
                                  "frames_ok": 0, "ious": []}
                              for r in roles} for s in sites}
    reject_reasons: dict[str, int] = {}
    for row in rows:
        site = str(row.get("site"))
        role = str(row.get("role"))
        rec = by_site_role[site][role]
        rec["attempted"] += 1
        if row.get("accepted"):
            rec["accepted"] += 1
            rec["frames_ok"] += int(row.get("n_ok") or 0)
            rec["ious"].extend(float(v) for v in (row.get("ious") or []))
        else:
            reason = str(row.get("reason") or "unknown")
            reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
            for fg in row.get("frame_gate") or []:
                fr = str(fg.get("reason") or "unknown")
                if fr != "ok":
                    reject_reasons[fr] = reject_reasons.get(fr, 0) + 1
    failures: list[str] = []
    by_site: dict = {}
    for site in sites:
        frames_ok = sum(by_site_role[site][r]["frames_ok"] for r in roles)
        by_site[site] = {"frames_ok": frames_ok}
        if frames_ok < TARGET_MIN_SAMPLES:
            failures.append(f"{site}:target_frames={frames_ok}")
        for role in roles:
            rec = by_site_role[site][role]
            med_iou = (float(np.median(rec["ious"])) if rec["ious"]
                       else None)
            rec["median_iou"] = med_iou
            if rec["accepted"] < TARGET_MIN_POSES:
                failures.append(f"{site}/{role}:poses={rec['accepted']}")
            if med_iou is None or med_iou < TARGET_MIN_IOU:
                failures.append(f"{site}/{role}:iou={med_iou}")
    if not rows:
        failures.append("no_target_rows")
    return {
        "enabled": True,
        "constants": target_meta.get("constants") or _target_constants(),
        "by_site_role": by_site_role,
        "by_site": by_site,
        "reject_reasons": reject_reasons,
        "pass": not failures,
        "failures": failures,
    }


def _target_early_payload(samples: list[dict], cal: dict, load_meta: dict,
                          target: dict, sites: list[str], roles: list[str],
                          source: dict, prereg: str,
                          reason: str) -> dict:
    payload = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "prereg": prereg,
        "solver": {"max_nfev": FIT_MAX_NFEV, "tol": FIT_TOL,
                   "profile_max_nfev": PROFILE_MAX_NFEV,
                   "profile_tol": PROFILE_TOL,
                   "warm_start": "full_fit_params"},
        "tool_sha256": _sha256(Path(__file__)),
        "probe_calibration": cal,
        "load": load_meta,
        "n_samples": len(samples),
        "roles": roles,
        "sites": sites,
        "full_fit": {"status": "not_run_target_gate", "params": {},
                     "values": []},
        "view_holdout": {},
        "pose_holdout": {},
        "site_holdout": {},
        "site_coverage": {},
        "site_stability": {},
        "fx_profile": {},
        "gz_range": None,
        "measurement_gate": None,
        "target": target,
        "target_measurement": ((target.get("constants") or {}).get(
            "measurement", TARGET_MEASUREMENT_BBOX)),
        "target_fit": None,
        "partial_identification": {},
        "verdict": {"verdict": "UNKNOWN", "reason": reason},
    }
    payload.update(source)
    return payload


def _line_stats(values: list[float | None]) -> dict:
    med, mx = _abs_stats(values)
    return {"median": med, "max": mx,
            "n": sum(1 for v in values if v is not None)}


def _validation_line_report(samples: list[dict], values: list,
                            line_keep: set[int]) -> dict:
    """Report fit and validation lines without letting them change verdict."""
    def grouped(predicate) -> dict:
        idx = [i for i, s in enumerate(samples) if predicate(i, s)]
        return _line_stats([values[i] for i in idx])

    def center(s: dict) -> bool:
        return (abs(float(s.get("pose_lateral_m") or 0.0)) <= 1e-9
                and abs(float(s.get("pose_yaw_deg") or 0.0)) <= 1e-9)

    groups = {
        "fit_center": grouped(
            lambda i, s: center(s) and s["role"] in TARGET_PRIMARY_GZ_ROLES),
        "cal_low_center": grouped(
            lambda i, s: center(s) and s["role"] == "cal_low"),
        "lat_pos": grouped(
            lambda i, s: float(s.get("pose_lateral_m") or 0.0) > 0),
        "lat_neg": grouped(
            lambda i, s: float(s.get("pose_lateral_m") or 0.0) < 0),
    }
    by_role = {}
    for role in sorted({s["role"] for s in samples}):
        by_role[role] = grouped(lambda i, s, r=role: s["role"] == r)
    validation = {
        "in_fit": grouped(lambda i, s: i in line_keep),
        "validation_only": grouped(lambda i, s: i not in line_keep),
        "groups": groups,
        "by_role": by_role,
        "note": ("fit_center 参与 gz 拟合；cal_low_center 与 ±2 m 仅验证，"
                 "不进入拟合或 verdict。"),
    }
    return validation


def _analyze_target_primary(samples: list[dict], cal: dict,
                            load_meta: dict, roles: list[str],
                            sites: list[str], source: dict, prereg: str,
                            targets: list[dict],
                            target_summary: dict,
                            target_measurement: str,
                            lateral: bool = False) -> dict:
    """Stage 3l/3m target-primary fit: size/centre + centre lines."""
    missing_roles = [r for r in (cal.get("roles") or roles)
                     if r not in roles]
    line_keep = _gz_line_keep(samples)
    if not targets:
        return _target_early_payload(
            samples, cal, load_meta, target_summary, sites, roles, source,
            prereg, "target_feasibility_without_targets")
    if not line_keep:
        return _target_early_payload(
            samples, cal, load_meta, target_summary, sites, roles, source,
            prereg, "target_feasibility_without_center_lines")
    full = fit_multistart(
        samples, roles, targets=targets,
        target_measurement=target_measurement, line_keep=line_keep,
        lateral=lateral)
    if full.get("status") in ("empty", "unknown_missing"):
        raise SystemExit(f"target-primary 全数据拟合失败: {full.get('status')}")

    poses = sorted({int(s["pose_index"]) for s in samples}
                   | {int(t["pose_index"]) for t in targets})
    pose_folds = {}
    for pose in poses:
        train = [i for i, s in enumerate(samples)
                 if int(s["pose_index"]) != pose]
        held_targets = [t for t in targets
                        if int(t["pose_index"]) == pose]
        train_targets = [t for t in targets
                         if int(t["pose_index"]) != pose]
        if not train:
            pose_folds[str(pose)] = {
                "pose_index": pose, "n_targets": len(held_targets),
                "median_m": None, "max_m": None, "components": None,
                "status": "empty", "params": {}, "bound_hit": [],
            }
            continue
        rec = fit(samples, roles, train_index=train,
                  init=full["params"], targets=train_targets,
                  target_measurement=target_measurement,
                  line_keep=line_keep, lateral=lateral)
        stats = (_target_component_stats(held_targets, rec["params"])
                 if rec.get("params") else None)
        pose_folds[str(pose)] = {
            "pose_index": pose,
            "n_targets": len(held_targets),
            "median_m": (stats["combined"]["median"] if stats else None),
            "max_m": (stats["combined"]["max"] if stats else None),
            "components": stats,
            "status": rec.get("status"),
            "params": rec.get("params"),
            "bound_hit": rec.get("bound_hit"),
        }
    fold_ok = bool(pose_folds) and all(
        f["median_m"] is not None and f["median_m"] <= CAL_MED_MAX
        and f["max_m"] is not None and f["max_m"] <= CAL_MAX_MAX
        for f in pose_folds.values())
    fold_params = [f.get("params") for f in pose_folds.values()
                   if f.get("params")]
    param_ranges = {}
    if fold_params:
        for name in fold_params[0]:
            vals = [p[name] for p in fold_params if name in p]
            if len(vals) >= 2:
                param_ranges[name] = float(max(vals) - min(vals))
    fx_rel = {}
    fx_range_ok = True
    for role in roles:
        vals = [p[f"fx_{role}"] for p in fold_params if f"fx_{role}" in p]
        if len(vals) < 2 or abs(float(np.mean(vals))) <= 1e-9:
            fx_rel[role] = None
            fx_range_ok = False
            continue
        fx_rel[role] = float(max(vals) - min(vals)) / float(np.mean(vals))
        fx_range_ok = fx_range_ok and fx_rel[role] <= 0.05
    cx_range_ok = all(param_ranges.get(f"cx_{r}", float("inf")) <= 2.0
                      for r in roles)
    gz_range = param_ranges.get("gz_off")
    gz_range_ok = gz_range is not None and gz_range <= GZ_RANGE_MAX
    dx_range = param_ranges.get(CAM_DX_PARAM) if lateral else None
    dx_range_ok = (not lateral
                   or (dx_range is not None
                       and dx_range <= CAM_DX_RANGE_MAX))
    param_ok = bool(fx_range_ok and cx_range_ok and gz_range_ok
                    and dx_range_ok)

    profile = _fx_profile_target_primary(
        samples, roles, full, targets,
        target_measurement=target_measurement, line_keep=line_keep,
        lateral=lateral)
    profile_5 = {}
    fx_ok = True
    for role, rows in profile.items():
        ratios = [r["ratio_vs_base"] for r in rows
                  if r["factor"] in (0.95, 1.05)
                  and r["ratio_vs_base"] is not None]
        profile_5[role] = max(ratios) if ratios else None
        fx_ok = fx_ok and bool(ratios) and max(ratios) >= FX_PROFILE_RATIO
    spread = full.get("fx_spread_ratio") or {}
    starts = full.get("starts") or []
    valid_starts = sum(1 for s in starts if s.get("params"))
    dx_starts = [float(s["params"][CAM_DX_PARAM]) for s in starts
                 if s.get("params") and CAM_DX_PARAM in s["params"]]
    dx_spread = ((max(dx_starts) - min(dx_starts))
                 if len(dx_starts) >= 2 else None)
    spread_ok = (valid_starts == len(TARGET_PRIMARY_START_FACTORS)
                 and bool(spread)
                 and all(v is not None and v <= 0.05
                         for v in spread.values())
                 and (not lateral
                      or (dx_spread is not None
                          and dx_spread <= CAM_DX_RANGE_MAX)))
    bound_hit = list(full.get("bound_hit") or [])
    for fold in pose_folds.values():
        bound_hit.extend(fold.get("bound_hit") or [])

    validation = _validation_line_report(
        samples, full.get("values") or [], line_keep)
    target_stats = _target_component_stats(targets, full["params"])
    weighted_med, weighted_max = _abs_stats(target_residuals(
        targets, full["params"], measurement=target_measurement))
    target_fit = {
        "measurement": target_measurement,
        "n_targets": len(targets),
        "n_residuals": 3 * len(targets),
        "weight": TARGET_WEIGHT,
        "median_m": target_stats["combined"]["median"],
        "max_m": target_stats["combined"]["max"],
        "components": target_stats,
        "weighted_median_m": weighted_med,
        "weighted_max_m": weighted_max,
        "note": ("Stage 3l/3m 目标残差：宽/高/中心 u，单位米；判据用"
                 "未加权值，拟合内部乘权重 0.5。v 中心不进入拟合。"),
    }
    stage_name = "Stage 3m" if lateral else "Stage 3l"
    partial = {
        "target_feasibility_pass": bool(target_summary.get("pass")),
        "pose_fold_pass": bool(fold_ok),
        "fx_profile_5pct": profile_5,
        "param_ranges": param_ranges,
        "fx_relative_ranges": fx_rel,
        "gz_range": gz_range,
        "cam_dx_range": dx_range,
        "multi_start_pass": bool(spread_ok),
        "multi_start_fx_spread": spread,
        "multi_start_cam_dx_spread": dx_spread,
        "bound_hit": sorted(set(bound_hit)),
        "note": (f"{stage_name} 只以目标尺寸/中心折与参数稳定性判定；线位"
                 "（cal_low、±2 m）只报告，不参与 verdict。"),
    }
    if missing_roles:
        verdict, reason = "UNKNOWN", "missing_roles:" + ",".join(missing_roles)
    elif bound_hit:
        verdict, reason = "NOT_IDENTIFIED", "bound"
    elif not fold_ok:
        verdict, reason = "NOT_IDENTIFIED", "target_holdout"
    elif not fx_ok:
        verdict, reason = "NOT_IDENTIFIED", "fx_ridge"
    elif not param_ok:
        verdict, reason = "NOT_IDENTIFIED", "param_stability"
    elif not spread_ok:
        verdict, reason = "NOT_IDENTIFIED", "multistart_unstable"
    else:
        verdict, reason = "UNKNOWN", "single_site_target_feasibility"
    payload = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "prereg": prereg,
        "solver": {"max_nfev": FIT_MAX_NFEV, "tol": FIT_TOL,
                   "profile_max_nfev": PROFILE_MAX_NFEV,
                   "profile_tol": PROFILE_TOL,
                   "warm_start": "full_fit_params",
                   "target_primary": True,
                   "lateral_offset_param": CAM_DX_PARAM if lateral else None,
                   "start_factors": list(TARGET_PRIMARY_START_FACTORS),
                   "gz_line_roles": list(TARGET_PRIMARY_GZ_ROLES)},
        "tool_sha256": _sha256(Path(__file__)),
        "probe_calibration": cal,
        "load": load_meta,
        "n_samples": len(samples),
        "n_params": 10 if lateral else 9,
        "roles": roles,
        "sites": sites,
        "full_fit": full,
        "view_holdout": {},
        "pose_holdout": {},
        "pose_folds": pose_folds,
        "site_holdout": {},
        "site_coverage": {},
        "site_stability": {},
        "multi_start": {
            "factors": list(TARGET_PRIMARY_START_FACTORS),
            "selected_factor": full.get("selected_factor"),
            "starts": full.get("starts"),
            "valid_starts": valid_starts,
            "start_bound_hits": {
                str(s["factor"]): list(s.get("bound_hit") or [])
                for s in starts},
            "fx_spread_ratio": spread,
            "cam_dx_spread_m": dx_spread,
            "pass": bool(spread_ok),
        },
        "fx_profile": profile,
        "validation_lines": validation,
        "gz_range": gz_range,
        "cam_dx_range": dx_range,
        "measurement_gate": None,
        "target": target_summary,
        "target_measurement": target_measurement,
        "target_fit": target_fit,
        "partial_identification": partial,
        "verdict": {"verdict": verdict, "reason": reason},
    }
    payload.update(source)
    return payload


def _analyze_stage3n(samples: list[dict], targets: list[dict],
                     target_rows: list[dict], roles: list[str],
                     sites: list[str], source: dict, prereg: str,
                     data_gate: dict | None = None,
                     target_measurement: str = TARGET_MEASUREMENT_SIZE) -> dict:
    """Stage 3n/p four-site joint fit, LOSO and cross-site stability."""
    data_gate = dict(data_gate or {})
    counts = _stage3n_target_counts(targets, roles, sites)
    counts_ok = bool(sites) and all(
        counts[site].get(role) == 8 for site in sites for role in roles)
    target_summary = _target_summary(
        {"constants": _target_constants(target_measurement),
         "samples": target_rows}, sites, roles)
    data_gate["target_counts"] = counts
    data_gate["target_counts_ok"] = counts_ok
    data_gate["target_gate"] = target_summary
    data_gate["pass"] = bool(data_gate.get("pass", True)
                             and counts_ok and target_summary.get("pass"))
    if not data_gate["pass"]:
        reason = ("target_not_usable"
                  if not counts_ok or not target_summary.get("pass")
                  else "data_not_ready")
        return _stage3n_early_payload(
            sites=sites, roles=roles, source=source, prereg=prereg,
            data_gate=data_gate, target=target_summary, reason=reason,
            n_samples=len(samples), n_targets=len(targets))
    line_keep = _gz_line_keep(samples)
    if not line_keep or not targets:
        return _stage3n_early_payload(
            sites=sites, roles=roles, source=source, prereg=prereg,
            data_gate=data_gate, target=target_summary,
            reason="target_feasibility_without_center_lines",
            n_samples=len(samples), n_targets=len(targets))

    full = fit_multistart(
        samples, roles, targets=targets,
        target_measurement=target_measurement,
        line_keep=line_keep, lateral=True)
    if not _fit_converged(full):
        raise SystemExit("Stage 3n 联合拟合未收敛")

    site_fits = {}
    site_params = []
    site_bound: list[str] = []
    for site in sites:
        own = [s for s in samples if str(s.get("site")) == site]
        own_t = [t for t in targets if str(t.get("site")) == site]
        own_keep = _gz_line_keep(own)
        rec = fit_multistart(
            own, roles, targets=own_t,
            target_measurement=target_measurement,
            line_keep=own_keep, lateral=True)
        stats = (_target_component_stats(own_t, rec["params"])
                 if rec.get("params") else None)
        site_fits[site] = {
            "n_samples": len(own), "n_targets": len(own_t),
            "status": rec.get("status"), "cost": rec.get("cost"),
            "params": rec.get("params"),
            "bound_hit": list(rec.get("bound_hit") or []),
            "target_fit": stats,
        }
        if rec.get("params"):
            site_params.append(rec["params"])
        site_bound.extend(rec.get("bound_hit") or [])

    site_holdout = {}
    fold_params = []
    fold_bound: list[str] = []
    for held in sites:
        train = [s for s in samples if str(s.get("site")) != held]
        train_t = [t for t in targets if str(t.get("site")) != held]
        held_t = [t for t in targets if str(t.get("site")) == held]
        held_s = [s for s in samples if str(s.get("site")) == held]
        rec = fit_multistart(
            train, roles, targets=train_t,
            target_measurement=target_measurement,
            line_keep=_gz_line_keep(train), lateral=True)
        stats = (_target_component_stats(held_t, rec["params"])
                 if rec.get("params") else None)
        held_vals = (predict(held_s, rec["params"])
                     if rec.get("params") else [])
        line_report = (_validation_line_report(
            held_s, held_vals, _gz_line_keep(held_s))
            if rec.get("params") else {})
        site_holdout[held] = {
            "n_samples": len(train), "n_targets": len(held_t),
            "median_m": (stats["combined"]["median"] if stats else None),
            "max_m": (stats["combined"]["max"] if stats else None),
            "components": stats,
            "line_validation": line_report,
            "status": rec.get("status"), "cost": rec.get("cost"),
            "params": rec.get("params"),
            "bound_hit": list(rec.get("bound_hit") or []),
        }
        if rec.get("params"):
            fold_params.append(rec["params"])
        fold_bound.extend(rec.get("bound_hit") or [])
    fold_ok = bool(site_holdout) and all(
        f["median_m"] is not None and f["median_m"] <= CAL_MED_MAX
        and f["max_m"] is not None and f["max_m"] <= CAL_MAX_MAX
        for f in site_holdout.values())

    profile = _fx_profile_target_primary(
        samples, roles, full, targets,
        target_measurement=target_measurement,
        line_keep=line_keep, lateral=True)
    profile_5 = {}
    fx_ok = True
    profile_bound: list[str] = []
    for role, rows in profile.items():
        ratios = [r["ratio_vs_base"] for r in rows
                  if r["factor"] in (0.95, 1.05)
                  and r["ratio_vs_base"] is not None]
        both = len(ratios) == 2 and min(ratios) >= FX_PROFILE_RATIO
        profile_5[role] = {
            "ratios": ratios,
            "min": min(ratios) if ratios else None,
            "max": max(ratios) if ratios else None,
            "pass": bool(both),
        }
        fx_ok = fx_ok and both
        for row in rows:
            if row["factor"] in (0.95, 1.0, 1.05):
                profile_bound.extend(row.get("bound_hit") or [])

    starts = full.get("starts") or []
    spread = full.get("fx_spread_ratio") or {}
    valid_starts = sum(1 for s in starts if _fit_converged(s))
    dx_starts = [float(s["params"][CAM_DX_PARAM]) for s in starts
                 if s.get("params") and CAM_DX_PARAM in s["params"]]
    dx_spread = ((max(dx_starts) - min(dx_starts))
                 if len(dx_starts) >= 2 else None)
    spread_ok = (valid_starts == len(TARGET_PRIMARY_START_FACTORS)
                 and bool(spread)
                 and all(v is not None and v <= 0.05
                         for v in spread.values())
                 and dx_spread is not None
                 and dx_spread <= CAM_DX_RANGE_MAX)

    site_stability = _param_range_report(site_params, roles, lateral=True)
    fold_stability = _param_range_report(fold_params, roles, lateral=True)
    site_fits_ok = all(
        _fit_converged({"params": f.get("params"),
                        "status": f.get("status")})
        for f in site_fits.values())
    fold_fits_ok = all(
        _fit_converged({"params": f.get("params"),
                        "status": f.get("status")})
        for f in site_holdout.values())
    bound_hit = sorted(set(
        list(full.get("bound_hit") or []) + site_bound + fold_bound
        + profile_bound))
    criteria = {
        "data_gate": bool(data_gate.get("pass")),
        "target_gate": bool(target_summary.get("pass")),
        "target_counts": bool(counts_ok),
        "site_fits_converged": bool(site_fits_ok),
        "site_holdout": bool(fold_ok),
        "fx_profile": bool(fx_ok),
        "site_stability": bool(site_stability.get("pass")),
        "fold_stability": bool(fold_stability.get("pass")),
        "multi_start": bool(spread_ok),
        "no_bound": not bound_hit,
    }
    if bound_hit:
        verdict, reason = "NOT_IDENTIFIED", "bound"
    elif not fold_ok:
        verdict, reason = "NOT_IDENTIFIED", "site_holdout"
    elif not fx_ok:
        verdict, reason = "NOT_IDENTIFIED", "fx_ridge"
    elif (not site_fits_ok or not fold_fits_ok
          or not site_stability.get("pass")
          or not fold_stability.get("pass")):
        verdict, reason = "NOT_IDENTIFIED", "site_stability"
    elif not spread_ok:
        verdict, reason = "NOT_IDENTIFIED", "multistart_unstable"
    elif all(criteria.values()):
        verdict, reason = "CALIBRATED_STAGE3", "four_site_confirmation"
    else:
        verdict, reason = "NOT_IDENTIFIED", "criteria"

    target_stats = _target_component_stats(targets, full["params"])
    weighted_med, weighted_max = _abs_stats(target_residuals(
        targets, full["params"], measurement=target_measurement))
    validation = {}
    for site in sites:
        own = [s for s in samples if str(s.get("site")) == site]
        validation[site] = _validation_line_report(
            own, predict(own, full["params"]), _gz_line_keep(own))
    payload = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "prereg": prereg,
        "solver": {"four_site": True,
                   "max_nfev": FIT_MAX_NFEV, "tol": FIT_TOL,
                   "profile_max_nfev": PROFILE_MAX_NFEV,
                   "profile_tol": PROFILE_TOL,
                   "lateral_offset_param": CAM_DX_PARAM,
                   "start_factors": list(TARGET_PRIMARY_START_FACTORS),
                   "gz_line_roles": list(TARGET_PRIMARY_GZ_ROLES)},
        "tool_sha256": _sha256(Path(__file__)),
        "roles": roles,
        "sites": sites,
        "n_samples": len(samples),
        "n_targets": len(targets),
        "n_params": 10,
        "data_gate": data_gate,
        "target": target_summary,
        "target_measurement": target_measurement,
        "full_fit": full,
        "view_holdout": {},
        "pose_folds": {},
        "site_fits": site_fits,
        "site_holdout": site_holdout,
        "site_coverage": {},
        "site_stability": site_stability,
        "fold_stability": fold_stability,
        "multi_start": {
            "factors": list(TARGET_PRIMARY_START_FACTORS),
            "selected_factor": full.get("selected_factor"),
            "starts": starts,
            "valid_starts": valid_starts,
            "fx_spread_ratio": spread,
            "cam_dx_spread_m": dx_spread,
            "pass": bool(spread_ok),
        },
        "fx_profile": profile,
        "fx_profile_5pct": profile_5,
        "validation_lines": validation,
        "target_fit": {
            "measurement": target_measurement,
            "n_targets": len(targets),
            "n_residuals": 3 * len(targets),
            "weight": TARGET_WEIGHT,
            "median_m": target_stats["combined"]["median"],
            "max_m": target_stats["combined"]["max"],
            "components": target_stats,
            "weighted_median_m": weighted_med,
            "weighted_max_m": weighted_max,
        },
        "criteria": criteria,
        "bound_hit": bound_hit,
        "verdict": {"verdict": verdict, "reason": reason},
    }
    payload.update(source)
    return payload


def _analyze(samples: list[dict], cal: dict, load_meta: dict,
             roles_filter: list[str] | None, source: dict,
             prereg: str, targets: list[dict] | None = None,
             target_measurement: str = TARGET_MEASUREMENT_BBOX,
             target_primary: bool = False,
             shared_dx: bool = False) -> dict:
    if target_measurement not in TARGET_MEASUREMENTS:
        raise ValueError(f"unknown target measurement: {target_measurement}")
    if target_primary and target_measurement != TARGET_MEASUREMENT_SIZE:
        raise ValueError("target_primary requires mesh_size measurement")
    if shared_dx and not target_primary:
        raise ValueError("shared_dx requires target_primary")
    targets = list(targets or [])
    if roles_filter:
        samples = [s for s in samples if s["role"] in roles_filter]
        targets = [t for t in targets if t["role"] in roles_filter]
    target_meta = load_meta.get("target") or {}
    target_enabled = bool(target_meta.get("enabled"))
    target_rows = [r for r in (target_meta.get("samples") or [])
                   if not roles_filter or r["role"] in roles_filter]
    if not samples and not (target_enabled and target_rows):
        raise SystemExit("没有可用标定样本")
    if samples:
        roles = sorted({s["role"] for s in samples})
        sites = sorted({str(s.get("site") or "unknown") for s in samples})
    else:
        roles = sorted({t["role"] for t in (targets or target_rows)})
        sites = sorted({str(t.get("site") or "unknown")
                        for t in (targets or target_rows)})
    target_summary = None
    if target_enabled:
        target_summary = _target_summary(
            {"constants": target_meta.get("constants"),
             "samples": target_rows}, sites, roles)
        if not target_summary["pass"]:
            return _target_early_payload(
                samples, cal, load_meta, target_summary, sites, roles,
                source, prereg, "target_not_usable")
        if not samples:
            return _target_early_payload(
                samples, cal, load_meta, target_summary, sites, roles,
                source, prereg, "target_feasibility_without_lines")
    if target_primary:
        if target_summary is None:
            raise SystemExit("target_primary 需要 --target")
        return _analyze_target_primary(
            samples, cal, load_meta, roles, sites, source, prereg, targets,
            target_summary, target_measurement, lateral=shared_dx)
    expected_roles = [r for r in (cal.get("roles") or roles)
                      if not roles_filter or r in roles_filter]
    missing_roles = [r for r in expected_roles if r not in roles]
    full = fit(samples, roles, targets=targets,
               target_measurement=target_measurement)
    if full.get("status") in ("empty", "unknown_missing"):
        raise SystemExit(f"全数据拟合失败: {full.get('status')}")
    view_holds = {}
    for held in roles:
        train = [i for i, s in enumerate(samples) if s["role"] != held]
        train_targets = [t for t in targets if t["role"] != held]
        rec = fit(samples, roles, train_index=train, init=full["params"],
                  targets=train_targets,
                  target_measurement=target_measurement)
        vals = [rec["values"][i] for i, s in enumerate(samples)
                if s["role"] == held]
        view_holds[held] = {
            "median": _abs_stats(vals)[0], "max": _abs_stats(vals)[1],
            "params": rec.get("params"), "status": rec.get("status"),
            "bound_hit": rec.get("bound_hit"),
        }
    groups = {
        "lat_pos": lambda s: s["pose_lateral_m"] > 0,
        "lat_neg": lambda s: s["pose_lateral_m"] < 0,
        "yaw_pos": lambda s: s["pose_yaw_deg"] > 0,
        "yaw_neg": lambda s: s["pose_yaw_deg"] < 0,
        "center": lambda s: (s["pose_lateral_m"] == 0
                             and s["pose_yaw_deg"] == 0),
    }
    # Stage 2c gate accounting.  The loader drops rejected samples, so
    # this summary is the only place that shows what the gate removed.
    gate_meta = load_meta.get("gate") or {}
    gate_summary = None
    gate_ok = True
    if gate_meta.get("enabled"):
        by_site_role_line: dict = {}
        reject_reasons: dict[str, int] = {}
        for row in gate_meta.get("samples") or []:
            site = str(row.get("site") or "unknown")
            role = str(row["role"])
            line = str(row["line_role"])
            rec = (by_site_role_line.setdefault(site, {})
                   .setdefault(role, {})
                   .setdefault(line, {"attempted": 0, "accepted": 0}))
            rec["attempted"] += 1
            if row.get("accepted"):
                rec["accepted"] += 1
            else:
                reason = str(row.get("reason") or "unknown")
                reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
        by_site_role: dict = {}
        for site, role_map in by_site_role_line.items():
            by_site_role[site] = {}
            for role, line_map in role_map.items():
                attempted = sum(v["attempted"] for v in line_map.values())
                accepted = sum(v["accepted"] for v in line_map.values())
                rate = accepted / attempted if attempted else 0.0
                by_site_role[site][role] = {
                    "attempted": attempted, "accepted": accepted,
                    "rate": rate,
                }
                if (accepted < GATE_MIN_ACCEPTED_SAMPLES
                        or rate < GATE_MIN_ACCEPT_RATE):
                    gate_ok = False
                for line, rec in line_map.items():
                    rec["rate"] = (rec["accepted"] / rec["attempted"]
                                   if rec["attempted"] else 0.0)
                    if (rec["accepted"] < GATE_MIN_ACCEPTED_POSES
                            or rec["rate"] < GATE_MIN_ACCEPT_RATE):
                        gate_ok = False
        pose_group_accepted = {
            name: sum(1 for s in samples if pred(s))
            for name, pred in groups.items()
        }
        if any(n < GATE_MIN_GROUP_SAMPLES
               for n in pose_group_accepted.values()):
            gate_ok = False
        gate_summary = {
            "enabled": True,
            "constants": gate_meta.get("constants"),
            "by_site_role_line": by_site_role_line,
            "by_site_role": by_site_role,
            "pose_group_accepted": pose_group_accepted,
            "reject_reasons": reject_reasons,
            "pass": gate_ok,
        }
    pose_holds = {}
    for name, pred in groups.items():
        train = [i for i, s in enumerate(samples) if not pred(s)]
        hold = [i for i, s in enumerate(samples) if pred(s)]
        if not hold or not train:
            pose_holds[name] = {"median": None, "max": None,
                                "status": "unknown_empty"}
            continue
        rec = fit(samples, roles, train_index=train, init=full["params"],
                  targets=[t for t in targets if not pred(t)],
                  target_measurement=target_measurement)
        vals = [rec["values"][i] for i in hold]
        pose_holds[name] = {
            "median": _abs_stats(vals)[0], "max": _abs_stats(vals)[1],
            "status": rec.get("status"), "bound_hit": rec.get("bound_hit"),
            "params": rec.get("params"),
        }
    # Site holdout is the Stage 2 identification test: camera intrinsics
    # and the shared ground offset are fitted on three sites and must
    # predict the fourth.  A single-site attempt keeps this empty so the
    # Stage 1 verdict path is unchanged.
    site_holds = {}
    if len(sites) > 1:
        for held in sites:
            train = [i for i, s in enumerate(samples)
                     if str(s.get("site") or "unknown") != held]
            hold = [i for i, s in enumerate(samples)
                    if str(s.get("site") or "unknown") == held]
            rec = fit(samples, roles, train_index=train,
                      init=full["params"],
                      targets=[t for t in targets
                               if str(t.get("site") or "unknown") != held],
                      target_measurement=target_measurement)
            vals = [rec["values"][i] for i in hold]
            site_holds[held] = {
                "median": _abs_stats(vals)[0], "max": _abs_stats(vals)[1],
                "status": rec.get("status"),
                "bound_hit": rec.get("bound_hit"),
                "params": rec.get("params"),
            }
    site_coverage = {}
    coverage_ok = True
    if site_holds:
        for held in sites:
            site_coverage[held] = {}
            for role in roles:
                n_poses = len({s["pose_index"] for s in samples
                               if str(s.get("site") or "unknown") == held
                               and s["role"] == role})
                site_coverage[held][role] = n_poses
                coverage_ok = coverage_ok and n_poses >= MIN_SITE_POSES
    profile = _fx_profile(samples, roles, full, targets,
                          target_measurement=target_measurement)
    view_ok = all(v["median"] is not None and v["median"] <= CAL_MED_MAX
                  and v["max"] is not None and v["max"] <= CAL_MAX_MAX
                  for v in view_holds.values())
    pose_ok = all(v["median"] is None or (
        v["median"] <= CAL_MED_MAX and v["max"] <= CAL_MAX_MAX)
        for v in pose_holds.values())
    site_ok = all(v["median"] is not None and v["median"] <= CAL_MED_MAX
                  and v["max"] is not None and v["max"] <= CAL_MAX_MAX
                  for v in site_holds.values())
    site_param_ranges = {}
    site_gz_range = None
    site_stable = None
    if site_holds:
        site_stable = False
        site_params = [v.get("params") for v in site_holds.values()
                       if v.get("params")]
        if len(site_params) >= 2:
            for name in site_params[0]:
                vals = [p[name] for p in site_params if name in p]
                if len(vals) >= 2:
                    site_param_ranges[name] = float(max(vals) - min(vals))
            fx_rel_ok = all(
                site_param_ranges.get(f"fx_{r}", float("inf"))
                / max(abs(float(np.mean([p[f"fx_{r}"] for p in site_params]))),
                      1e-9) <= 0.05
                for r in roles)
            cx_ok = all(site_param_ranges.get(f"cx_{r}", float("inf")) <= 2.0
                        for r in roles)
            site_gz_range = site_param_ranges.get("gz_off")
            site_stable = bool(fx_rel_ok and cx_ok
                               and site_gz_range is not None
                               and site_gz_range <= 0.05)
    fx_ok = all(any(r["factor"] in (0.95, 1.05)
                    and r["ratio_vs_base"] is not None
                    and r["ratio_vs_base"] >= FX_PROFILE_RATIO
                    for r in rows)
                for rows in profile.values())
    gz_vals = [v["params"].get("gz_off") for v in view_holds.values()
               if v.get("params")]
    gz_range = (max(gz_vals) - min(gz_vals)) if len(gz_vals) >= 2 else None
    bound = any(v.get("bound_hit") for v in view_holds.values()) or \
        any(v.get("bound_hit") for v in pose_holds.values()) or \
        any(v.get("bound_hit") for v in site_holds.values()) or \
        full.get("bound_hit")
    if missing_roles:
        verdict = "UNKNOWN"
        reason = "missing_roles:" + ",".join(missing_roles)
    elif site_holds and not coverage_ok:
        verdict = "UNKNOWN"
        reason = "insufficient_site_poses"
    elif gate_summary is not None and not gate_ok:
        verdict = "UNKNOWN"
        reason = "insufficient_measurement_quality"
    elif site_holds and not site_ok:
        verdict = "NOT_IDENTIFIED"
        reason = "site_holdout"
    elif bound or (not site_holds and not view_ok) or not pose_ok or not fx_ok:
        verdict = "NOT_IDENTIFIED"
        reason = ("bound" if bound else
                  "view_holdout" if (not site_holds and not view_ok) else
                  "pose_holdout" if not pose_ok else "fx_ridge")
    elif site_holds and site_stable is False:
        verdict = "NOT_IDENTIFIED"
        reason = "site_unstable"
    elif gz_range is not None and gz_range > GZ_RANGE_MAX:
        verdict = "NOT_IDENTIFIED"
        reason = "gz_unstable"
    else:
        verdict = ("CALIBRATED_STAGE3" if target_enabled
                   else "CALIBRATED_MULTIVIEW")
        reason = ("target+site/pose holdout and fx profile pass"
                  if target_enabled
                  else "site/pose holdout and fx profile pass")
    # A single site cannot satisfy Stage 3's four-site identification
    # design; label it explicitly instead of borrowing Stage 1's verdict.
    if (target_enabled and not site_holds
            and verdict in ("CALIBRATED_MULTIVIEW", "CALIBRATED_STAGE3")):
        verdict = "UNKNOWN"
        reason = "single_site_target_feasibility"
    profile_5 = {
        role: max((r["ratio_vs_base"] for r in rows
                   if r["factor"] in (0.95, 1.05)
                   and r["ratio_vs_base"] is not None), default=None)
        for role, rows in profile.items()
    }
    pose_params = [v.get("params") for v in pose_holds.values()
                   if v.get("params")]
    param_ranges = {}
    if pose_params:
        for name in pose_params[0]:
            vals = [p[name] for p in pose_params if name in p]
            if len(vals) >= 2:
                param_ranges[name] = float(max(vals) - min(vals))
    declared = {r: _role_fx(r) for r in roles}
    fx_close = all(abs(full["params"][f"fx_{r}"] - declared[r]) / declared[r]
                   <= 0.05 for r in roles)
    ridge_weakened = bool(
        pose_ok and fx_close and all(
            v is not None and v >= 1.30 for v in profile_5.values()))
    target_fit = None
    if target_enabled:
        by_role = {}
        for role in roles:
            arr = target_residuals(
                [t for t in targets if t["role"] == role], full["params"],
                measurement=target_measurement)
            med, mx = _abs_stats(arr)
            by_role[role] = {"n_targets": sum(
                1 for t in targets if t["role"] == role),
                "weighted_median_m": med, "weighted_max_m": mx}
        med, mx = _abs_stats(target_residuals(
            targets, full["params"], measurement=target_measurement))
        target_fit = {
            "measurement": target_measurement,
            "n_targets": len(targets),
            "n_residuals": 4 * len(targets),
            "weight": TARGET_WEIGHT,
            "weighted_median_m": med,
            "weighted_max_m": mx,
            "by_role": by_role,
            "note": ("目标残差已乘预注册权重 0.5，单位仍为米；"
                     "只在训练残差中使用，不改变线位留出判据。"
                     + (" 该批为目标框四边残差。"
                        if target_measurement == TARGET_MEASUREMENT_BBOX
                        else (" 该批为网格蓝色材质掩码轮廓弧段残差。"
                              if target_measurement == TARGET_MEASUREMENT_MESH
                              else " 该批为可见面轮廓弧段残差。"))),
        }
    partial = {
        "pose_holdout_pass": bool(pose_ok),
        "site_holdout_pass": (bool(site_ok) if site_holds else None),
        "site_stability_pass": site_stable,
        "target_feasibility_pass": (bool(target_summary["pass"])
                                    if target_summary else None),
        "fx_profile_5pct": profile_5,
        "param_ranges": param_ranges,
        "fx_within_5pct_of_declared": bool(fx_close),
        "ridge_weakened": ridge_weakened,
        "note": ("预注册判据未通过时，仅用这些相对量描述退化是否减弱；"
                 "不改变 verdict，也不作为门禁/标签依据。"),
    }
    payload = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "prereg": prereg,
        "solver": {"max_nfev": FIT_MAX_NFEV, "tol": FIT_TOL,
                   "profile_max_nfev": PROFILE_MAX_NFEV,
                   "profile_tol": PROFILE_TOL,
                   "warm_start": "full_fit_params"},
        "tool_sha256": _sha256(Path(__file__)),
        "probe_calibration": cal,
        "load": load_meta,
        "n_samples": len(samples),
        "roles": roles,
        "sites": sites,
        "full_fit": full,
        "view_holdout": view_holds,
        "pose_holdout": pose_holds,
        "site_holdout": site_holds,
        "site_coverage": site_coverage,
        "site_stability": ({
            "param_ranges": site_param_ranges,
            "gz_range": site_gz_range,
            "stable": site_stable,
        } if site_holds else {}),
        "fx_profile": profile,
        "gz_range": gz_range,
        "measurement_gate": gate_summary,
        "target": target_summary,
        "target_measurement": target_measurement,
        "target_fit": target_fit,
        "partial_identification": partial,
        "verdict": {"verdict": verdict, "reason": reason},
    }
    payload.update(source)
    return payload


def run(attempt: Path, roles_filter: list[str] | None = None,
        measurement_gate: bool = False, target: bool = False,
        target_measurement: str = TARGET_MEASUREMENT_BBOX,
        target_asset: str | None = None,
        beamng_home: str | Path | None = None,
        target_primary: bool = False,
        shared_dx: bool = False) -> dict:
    samples, cal, load_meta, targets = load_attempt(
        attempt, measurement_gate=measurement_gate, target=target,
        target_measurement=target_measurement, target_asset=target_asset,
        beamng_home=beamng_home)
    if target_primary and target_measurement not in (
            TARGET_MEASUREMENT_SIZE, TARGET_MEASUREMENT_SIZE_LAMBDA):
        raise SystemExit("--target-primary 只接受 mesh_size/mesh_size_lambda")
    if shared_dx and not target_primary:
        raise SystemExit("--target-shared-dx 需要 --target-primary")
    if shared_dx:
        prereg = "docs/T16_CALIBRATION_STAGE3M_PREREG_20261113.md"
    elif target_measurement == TARGET_MEASUREMENT_SIZE_LAMBDA:
        prereg = "docs/T16_CALIBRATION_STAGE3P_PREREG_20261114.md"
    elif target_measurement == TARGET_MEASUREMENT_SIZE:
        prereg = "docs/T16_CALIBRATION_STAGE3L_PREREG_20261113.md"
    elif target_measurement == TARGET_MEASUREMENT_MESH:
        prereg = "docs/T16_CALIBRATION_STAGE3D_PREREG_20261113.md"
    elif target_measurement == TARGET_MEASUREMENT_VISIBLE:
        prereg = "docs/T16_CALIBRATION_STAGE3C_PREREG_20261113.md"
    elif target:
        prereg = "docs/T16_CALIBRATION_STAGE3_PREREG_20261113.md"
    else:
        prereg = "docs/T16_CALIBRATION_LIVE_PREREG_20261112.md"
    return _analyze(samples, cal, load_meta, roles_filter,
                    {"attempt": str(attempt)}, prereg, targets=targets,
                    target_measurement=target_measurement,
                    target_primary=target_primary, shared_dx=shared_dx)


def _attempt_ready(attempt: Path) -> dict:
    """Refuse a Stage 2 attempt unless its own result gate says READY.

    The fit must not turn a partial capture, an un-cleaned engine or an
    invalid frame manifest into a calibration sample; those are UNKNOWN,
    not extra evidence.  This is intentionally stricter than
    ``run_multi``'s site/role checks.
    """
    path = Path(attempt) / "attempt_result.json"
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"attempt 缺 attempt_result.json: {attempt}") from exc
    if rec.get("status") != "EVIDENCE_READY":
        raise SystemExit(f"attempt 未就绪({rec.get('status')}): {attempt}")
    if rec.get("engine_gone") is not True:
        raise SystemExit(f"attempt engine_gone 非 true: {attempt}")
    if rec.get("ownership_verified") is not True:
        raise SystemExit(f"attempt ownership_verified 非 true: {attempt}")
    fv = rec.get("frame_verification") or {}
    if fv.get("valid") is not True:
        raise SystemExit(f"attempt 帧清单无效: {attempt}")
    frames = rec.get("frame_count")
    if type(frames) is not int or frames <= 0:
        raise SystemExit(f"attempt 帧数无效: {attempt}")
    saved = (rec.get("calibration") or {}).get("saved")
    if saved is not None and int(saved) != frames:
        raise SystemExit(
            f"attempt 帧数不一致({saved}!={frames}): {attempt}")
    target_materials = rec.get("target_materials") or {}
    if (target_materials.get("required") is True
            and target_materials.get("response") != "ok"):
        raise SystemExit(
            f"attempt 目标材质未应用({target_materials.get('response')}): "
            f"{attempt}")
    environment = rec.get("environment") or {}
    if environment and (environment.get("tod_matches") is not True
                        or environment.get("valid") is not True):
        raise SystemExit(f"attempt 环境读回无效: {attempt}")
    return {"status": rec["status"], "frame_count": frames,
            "engine_gone": True, "ownership_verified": True,
            "local_mod_sha256": (rec.get("local_mod") or {}).get("sha256"),
            "target_materials": target_materials or None,
            "environment": environment or None}


def run_multi(attempts: list[Path],
              roles_filter: list[str] | None = None,
              prereg: str | None = None,
              measurement_gate: bool = False,
              target: bool = False,
              target_measurement: str = TARGET_MEASUREMENT_BBOX,
              target_asset: str | None = None,
              beamng_home: str | Path | None = None,
              target_primary: bool = False,
              shared_dx: bool = False) -> dict:
    """Fit one model across several site attempts (Stage 2)."""
    if len(attempts) < 2:
        raise SystemExit("跨站点拟合至少需要两个 attempt")
    if target_primary or target_measurement in (
            TARGET_MEASUREMENT_SIZE, TARGET_MEASUREMENT_SIZE_LAMBDA) \
            or shared_dx:
        raise SystemExit("mesh_size/target-primary 只按 Stage 3l/3m/3p 单站预注册执行")
    samples: list[dict] = []
    targets: list[dict] = []
    cals: list[dict] = []
    load_metas: list[dict] = []
    attempt_results: list[dict] = []
    role_sets = set()
    declared_sets = set()
    sites = []
    for attempt in attempts:
        attempt_results.append({"attempt": str(attempt),
                                **_attempt_ready(attempt)})
        part, cal, load_meta, part_targets = load_attempt(
            attempt, measurement_gate=measurement_gate, target=target,
            target_measurement=target_measurement,
            target_asset=target_asset, beamng_home=beamng_home)
        if roles_filter:
            part = [s for s in part if s["role"] in roles_filter]
            part_targets = [t for t in part_targets
                            if t["role"] in roles_filter]
        if not part:
            raise SystemExit(f"attempt 没有可用样本: {attempt}")
        observed = frozenset(s["role"] for s in part)
        role_sets.add(observed)
        declared = frozenset(
            r for r in (cal.get("roles") or [])
            if not roles_filter or r in roles_filter)
        declared_sets.add(declared or observed)
        sites.append(load_meta.get("site"))
        samples.extend(part)
        targets.extend(part_targets)
        cals.append(cal)
        load_metas.append(load_meta)
    if len(role_sets) != 1:
        raise SystemExit("跨站点 attempt 的视角集合不一致")
    if len(declared_sets) != 1:
        raise SystemExit("跨站点 attempt 的声明视角集合不一致")
    if len({str(s) for s in sites}) != len(attempts):
        raise SystemExit("跨站点 attempt 的 site 标签重复或缺失")
    declared_roles = declared_sets.pop()
    first = cals[0]
    combined_cal = {
        "saved": sum(int(c.get("saved") or 0) for c in cals),
        # Declared roles, not the roles that happened to yield samples:
        # a view with zero usable samples must surface as missing -> UNKNOWN.
        "roles": sorted(declared_roles),
        "frames_per_pose": first.get("frames_per_pose"),
        "settle_s": first.get("settle_s"),
        "poses": first.get("poses"),
        "per_site": [{"site": m.get("site"), "saved": c.get("saved"),
                      "n_frames": m.get("n_frames")}
                     for c, m in zip(cals, load_metas)],
    }
    combined_load = {
        "errors": [e for m in load_metas for e in (m.get("errors") or [])],
        "n_frames": sum(int(m.get("n_frames") or 0) for m in load_metas),
        "sites": sites,
        "attempt_results": attempt_results,
    }
    if measurement_gate:
        combined_load["gate"] = {
            "enabled": True,
            "constants": _gate_constants(),
            "samples": [row for m in load_metas
                        for row in ((m.get("gate") or {}).get("samples") or [])],
        }
    if target:
        first_constants = next(
            (m["target"]["constants"] for m in load_metas
             if m.get("target") and m["target"].get("constants")), None)
        combined_load["target"] = {
            "enabled": True,
            "constants": (first_constants
                          or _target_constants(target_measurement)),
            "samples": [row for m in load_metas
                        for row in ((m.get("target") or {}).get("samples")
                                    or [])],
        }
    if prereg is None:
        if target and target_measurement == TARGET_MEASUREMENT_MESH:
            prereg = "docs/T16_CALIBRATION_STAGE3D_PREREG_20261113.md"
        elif target and target_measurement == TARGET_MEASUREMENT_VISIBLE:
            prereg = "docs/T16_CALIBRATION_STAGE3C_PREREG_20261113.md"
        elif target:
            prereg = "docs/T16_CALIBRATION_STAGE3_PREREG_20261113.md"
        elif measurement_gate:
            prereg = "docs/T16_CALIBRATION_STAGE2C_PREREG_20261113.md"
        elif "cal_low" in declared_roles:
            prereg = "docs/T16_CALIBRATION_STAGE2B_PREREG_20261113.md"
        else:
            prereg = "docs/T16_CALIBRATION_STAGE2_PREREG_20261112.md"
    return _analyze(samples, combined_cal, combined_load, roles_filter,
                    {"attempts": [str(p) for p in attempts]}, prereg,
                    targets=targets,
                    target_measurement=target_measurement)


def run_four_site(attempts: list[Path],
                  roles_filter: list[str] | None = None,
                  target_asset: str | None = None,
                  beamng_home: str | Path | None = None,
                  prereg: str | None = None,
                  target_measurement: str = TARGET_MEASUREMENT_SIZE) -> dict:
    """Stage 3n: load four fresh attempts and run the frozen confirmation."""
    if len(attempts) != len(STAGE3N_SITES):
        raise SystemExit("Stage 3n 需要 S1/S2/S3/P 四个 attempt")
    if prereg is None:
        prereg = "docs/T16_CALIBRATION_STAGE3N_PREREG_20261113.md"
    attempt_results = []
    errors: list[str] = []
    for attempt in attempts:
        try:
            ready = _attempt_ready(attempt)
        except SystemExit as exc:
            ready = None
            errors.append(str(exc))
        attempt_results.append({
            "attempt": str(attempt),
            **(ready or {}),
            "error": None if ready else errors[-1],
        })
        if ready and ready.get("frame_count") != STAGE3N_FRAMES_PER_SITE:
            errors.append(
                f"{attempt}:frame_count={ready.get('frame_count')}"
                f"!={STAGE3N_FRAMES_PER_SITE}")
        if ready and ready.get("local_mod_sha256") != STAGE3N_TARGET_MOD_SHA:
            errors.append(
                f"{attempt}:target_mod_sha256="
                f"{ready.get('local_mod_sha256')}")
    if errors:
        return _stage3n_early_payload(
            sites=[], roles=list(roles_filter or []),
            source={"attempts": [str(p) for p in attempts]},
            prereg=prereg,
            data_gate={"pass": False, "attempts": attempt_results,
                       "errors": errors},
            target=None, reason="data_not_ready")

    samples: list[dict] = []
    targets: list[dict] = []
    target_rows: list[dict] = []
    sites: list[str] = []
    roles_seen: set[str] = set()
    for attempt in attempts:
        part, _cal, meta, part_targets = load_attempt(
            attempt, target=True,
            target_measurement=target_measurement,
            target_asset=target_asset, beamng_home=beamng_home)
        if roles_filter:
            part = [s for s in part if s["role"] in roles_filter]
            part_targets = [t for t in part_targets
                            if t["role"] in roles_filter]
        site = str(meta.get("site") or "unknown")
        sites.append(site)
        roles_seen.update(s["role"] for s in part)
        samples.extend(part)
        targets.extend(part_targets)
        target_rows.extend(
            row for row in ((meta.get("target") or {}).get("samples") or [])
            if not roles_filter or row.get("role") in roles_filter)
    _stage3n_site_check(attempts, sites)
    roles = sorted(roles_seen)
    if set(roles) != set(STAGE3N_ROLES):
        return _stage3n_early_payload(
            sites=sites, roles=roles,
            source={"attempts": [str(p) for p in attempts]},
            prereg=prereg,
            data_gate={"pass": False, "attempts": attempt_results,
                       "errors": [f"roles={roles}"]},
            target=None, reason="data_not_ready")
    if not samples or not targets:
        return _stage3n_early_payload(
            sites=sites, roles=roles,
            source={"attempts": [str(p) for p in attempts]},
            prereg=prereg,
            data_gate={"pass": False, "attempts": attempt_results,
                       "errors": ["no_samples_or_targets"]},
            target=None, reason="data_not_ready")
    frames_per_site = {
        str(r["attempt"]): r.get("frame_count") for r in attempt_results}
    return _analyze_stage3n(
        samples, targets, target_rows, roles, sites,
        {"attempts": [str(p) for p in attempts]}, prereg,
        data_gate={"pass": True, "attempts": attempt_results,
                   "frames_per_site": frames_per_site, "sites": sites},
        target_measurement=target_measurement)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--attempt", type=Path)
    group.add_argument("--attempts", nargs="+", type=Path,
                       help="多个站点的 attempt（Stage 2 跨站点留出）")
    ap.add_argument("--roles", nargs="+", default=None,
                    help="只用这些视角（默认全部；鱼眼不是针孔，建议排除）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--prereg", default=None,
                    help="写入 JSON 的预注册路径（默认按 cal_low 自动选择）")
    ap.add_argument("--measurement-gate", action="store_true",
                    help="启用 Stage 2c 可见性/单峰性测量门（拟合前拒样本）")
    ap.add_argument("--target", action="store_true",
                    help="启用 Stage 3 竖直目标：读取 target_* 帧并加入残差")
    ap.add_argument("--target-measurement", default=TARGET_MEASUREMENT_BBOX,
                    choices=TARGET_MEASUREMENTS,
                    help=("目标观测：bbox=Stage 3b 框边，"
                          "visible_face=Stage 3c 可见面轮廓，"
                          "mesh_material=Stage 3d 网格蓝色材质，"
                          "mesh_size=Stage 3l 目标尺寸/中心"))
    ap.add_argument("--target-primary", action="store_true",
                    help=("Stage 3l：目标尺寸/中心 + 中心直线 gz；"
                          "cal_low 与 ±2 m 线位只验证"))
    ap.add_argument("--target-shared-dx", action="store_true",
                    help="Stage 3m：在 target-primary 上加共享 cam_dx_off")
    ap.add_argument("--four-site", action="store_true",
                    help=("Stage 3n：--attempts 为 S1/S2/S3/P 四个全新"
                          " attempt，联合 10 参数 + LOSO + 站间稳定性"))
    ap.add_argument("--target-asset", default=None,
                    help="目标资产（默认从 attempt_manifest 读取）")
    ap.add_argument("--beamng-home", type=Path, default=None,
                    help="BeamNG 安装目录（读取目标 DAE；默认自动探测）")
    args = ap.parse_args()
    out = _check_out_path(args.out)
    if args.attempt:
        if args.four_site:
            raise SystemExit("--four-site 只接受 --attempts")
        payload = run(args.attempt, args.roles, args.measurement_gate,
                      args.target, args.target_measurement, args.target_asset,
                      args.beamng_home, args.target_primary,
                      args.target_shared_dx)
    elif args.four_site:
        if not (args.target and args.target_primary and args.target_shared_dx
                and args.target_measurement in (
                    TARGET_MEASUREMENT_SIZE,
                    TARGET_MEASUREMENT_SIZE_LAMBDA)):
            raise SystemExit(
                "--four-site 需要 --target --target-measurement "
                "mesh_size|mesh_size_lambda --target-primary "
                "--target-shared-dx")
        payload = run_four_site(
            args.attempts, args.roles, args.target_asset,
            args.beamng_home, args.prereg, args.target_measurement)
    else:
        payload = run_multi(args.attempts, args.roles, args.prereg,
                            args.measurement_gate, args.target,
                            args.target_measurement, args.target_asset,
                            args.beamng_home, args.target_primary,
                            args.target_shared_dx)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "n_samples": payload.get("n_samples"),
        "sites": payload.get("sites"),
        "full_params": (payload.get("full_fit") or {}).get("params"),
        "view_holdout": payload.get("view_holdout"),
        "site_holdout": payload.get("site_holdout"),
        "site_stability": payload.get("site_stability"),
        "site_coverage": payload.get("site_coverage"),
        "target": payload.get("target"),
        "target_measurement": payload.get("target_measurement"),
        "target_fit": payload.get("target_fit"),
        "pose_folds": payload.get("pose_folds"),
        "multi_start": payload.get("multi_start"),
        "validation_lines": payload.get("validation_lines"),
        "criteria": payload.get("criteria"),
        "verdict": payload.get("verdict"),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
