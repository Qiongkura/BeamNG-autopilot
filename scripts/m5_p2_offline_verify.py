# -*- coding: utf-8 -*-
"""P2 离线独立核实：相机模型 / 右线真值定义 / 场景与构建几何。

预注册：``docs/T16_P2_OFFLINE_VERIFY_PREREG_20261112.md``。本工具只读，
不启动 BeamNG，不读写训练池，不改变阈值/池状态/模型；右线渲染偏移
保持 UNKNOWN，不在单相机离线数据上重新归因。

用法::

    python scripts/m5_p2_offline_verify.py --all
    python scripts/m5_p2_offline_verify.py --site S1 --cell noon_clear
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))
import m5_proving_export as X  # noqa: E402
import m5_controlled_scenes as C  # noqa: E402
from m5_proving_capture import (  # noqa: E402
    P_CELLS, PROVING_LANE_LENGTH_M, SITES, TODS, WEATHERS, site_doc)
from beamng_autopilot.vision.ring import (  # noqa: E402
    FRONT_MAIN, camera_ring_models)

DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
MATRIX_SITES = ("S1", "S2", "S3", "P")
SCHEMA = "proving_p2_offline_verify_v1"
FRAME_W, FRAME_H = 536, 403
SITE_HALF_WIDTH_M = 3.5
CAM_ATOL = 1e-9
PROJ_ATOL_PX = 1e-6
GROUND_ATOL_M = 1e-6
LATERAL_ATOL_M = 1e-3
Z_ATOL_M = 1e-9
STATION_ATOL_M = 0.05
LAT_JITTER_MAX_M = 0.26
YAW_JITTER_MAX_DEG = 2.05
FLAT_Z_SPAN_MAX_M = 0.05


def matrix_cells() -> dict[str, tuple[str, ...]]:
    full = tuple(f"{tod}_{weather}" for tod in TODS for weather in WEATHERS)
    return {site: (P_CELLS if site == "P" else full) for site in MATRIX_SITES}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        raise ValueError("degenerate vector")
    return a / n


def _check(check_id: str, ok: bool | None, detail: str = "",
           **values) -> dict:
    status = "UNKNOWN" if ok is None else ("PASS" if ok else "FAIL")
    return {"id": check_id, "status": status, "detail": detail,
            "values": _json_safe(values)}


def _camera_expected(width=FRAME_W, height=FRAME_H):
    return camera_ring_models(int(width), int(height))[FRONT_MAIN]


def _camera_pose_axes(cam, pos, heading):
    return cam.camera_pose(np.asarray(pos, float), float(heading))


def _world_to_pixel_hand(cam, pos, heading, world):
    C, r, f, up = _camera_pose_axes(cam, pos, heading)
    d = np.asarray(world, float) - C
    x = float(d @ r)
    depth = float(d @ f)
    z = float(d @ up)
    if depth <= 1e-9:
        return float("nan"), float("nan"), False
    return (float(cam.cx) + float(cam.fx) * x / depth,
            float(cam.cy) - float(cam.fy) * z / depth, True)


def _pixel_to_world(cam, pos, heading, u, v, depth):
    C, r, f, up = _camera_pose_axes(cam, pos, heading)
    x = (float(u) - float(cam.cx)) / float(cam.fx) * float(depth)
    z = (float(cam.cy) - float(v)) / float(cam.fy) * float(depth)
    return C + r * x + f * float(depth) + up * z


def _pixel_to_ground(cam, pos, heading, u, v, ground_z):
    C, r, f, up = _camera_pose_axes(cam, pos, heading)
    ray = (f + r * ((float(u) - float(cam.cx)) / float(cam.fx))
           + up * ((float(cam.cy) - float(v)) / float(cam.fy)))
    if abs(float(ray[2])) < 1e-12:
        return None
    t = (float(ground_z) - float(C[2])) / float(ray[2])
    if not math.isfinite(t) or t <= 0:
        return None
    return C + t * ray


def _load_attempt(site: str, cell: str) -> dict:
    src = X.CAP_DIR / site / cell
    cap_path = src / "capture.json"
    if not cap_path.is_file():
        raise ValueError(f"缺采集清单 {cap_path}")
    cap = json.loads(cap_path.read_text(encoding="utf-8"))
    try:
        frames_dir, attempt_rec = X.resolve_attempt_frames(src)
    except SystemExit as exc:
        raise ValueError(str(exc)) from None
    attempt = frames_dir.parent
    paths = {
        "built": attempt / "probe.built.json",
        "probe": attempt / "probe.json",
        "manifest": attempt / "attempt_manifest.json",
        "result": attempt / "attempt_result.json",
    }
    for name, path in paths.items():
        if not path.is_file():
            raise ValueError(f"缺 {name}: {path}")
    built = json.loads(paths["built"].read_text(encoding="utf-8"))
    probe = json.loads(paths["probe"].read_text(encoding="utf-8"))
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    result = json.loads(paths["result"].read_text(encoding="utf-8"))
    site_path = ROOT / "logs" / "m5_seg" / "proving_sites" / f"{site}.json"
    if not site_path.is_file():
        raise ValueError(f"缺站点 JSON {site_path}")
    site_json = json.loads(site_path.read_text(encoding="utf-8"))
    frames = sorted(frames_dir.glob("frame_*.npz"))
    if not frames:
        raise ValueError(f"无帧文件 {frames_dir}")
    return {
        "src": src, "cap": cap, "frames_dir": frames_dir,
        "attempt": attempt.name, "attempt_rec": attempt_rec,
        "built": built, "probe": probe, "manifest": manifest,
        "result": result, "site_json": site_json, "frames": frames,
    }


def _built_truth_points(built: dict) -> list[tuple[str, np.ndarray]]:
    out = []
    for line in built.get("lines") or []:
        role = str(line.get("role"))
        for pt in line.get("truth_points") or []:
            out.append((role, np.asarray(pt["world"], float)))
    return out


def check_camera(loaded: dict) -> list[dict]:
    expected = _camera_expected()
    truth = _built_truth_points(loaded["built"])
    failures = {f"CAM-{i}": [] for i in range(1, 8)}
    max_roundtrip_px = 0.0
    max_hand_px = 0.0
    max_ground_m = 0.0
    checked = 0
    projectable = 0
    behind = 0
    for fp in loaded["frames"]:
        with np.load(fp, allow_pickle=True) as z:
            rgb = np.asarray(z["frame"], np.uint8)
            cam = z["cam"][0]
            pos = np.asarray(z["pos"], float)
            heading = float(z["heading"])
        checked += 1

        # CAM-1
        if tuple(rgb.shape[:2]) != (FRAME_H, FRAME_W):
            failures["CAM-1"].append(f"{fp.name}: shape={rgb.shape[:2]}")
        if (int(getattr(cam, "width", -1)), int(getattr(cam, "height", -1))) != (
                FRAME_W, FRAME_H):
            failures["CAM-1"].append(
                f"{fp.name}: cam={getattr(cam, 'width', None)}x"
                f"{getattr(cam, 'height', None)}")

        # CAM-2
        for name in ("offset", "fwd_local", "up_local"):
            a = np.asarray(getattr(cam, name, np.nan), float)
            b = np.asarray(getattr(expected, name), float)
            if a.shape != b.shape or not np.allclose(
                    a, b, rtol=0.0, atol=CAM_ATOL):
                failures["CAM-2"].append(
                    f"{fp.name}: {name} maxdiff="
                    f"{float(np.max(np.abs(a - b)) if a.shape == b.shape else 'shape')}")
        for name in ("fov_deg", "width", "height"):
            a, b = getattr(cam, name, None), getattr(expected, name)
            if a is None or abs(float(a) - float(b)) > CAM_ATOL:
                failures["CAM-2"].append(f"{fp.name}: {name}={a} != {b}")

        # CAM-3
        fx_expect = (float(cam.height) / 2.0) / math.tan(
            math.radians(float(cam.fov_deg)) / 2.0)
        for name, got, want in (
                ("fx", float(cam.fx), fx_expect),
                ("fy", float(cam.fy), float(cam.fx)),
                ("cx", float(cam.cx), float(cam.width) / 2.0),
                ("cy", float(cam.cy), float(cam.height) / 2.0)):
            if abs(got - want) > 1e-9 * max(1.0, abs(want)):
                failures["CAM-3"].append(f"{fp.name}: {name}={got} want={want}")

        # CAM-4
        try:
            _, r, f, up = _camera_pose_axes(cam, pos, heading)
            axes = (("r", r), ("f", f), ("up", up))
            for i in range(3):
                for j in range(i, 3):
                    dot = float(axes[i][1] @ axes[j][1])
                    want = 1.0 if i == j else 0.0
                    if abs(dot - want) > CAM_ATOL:
                        failures["CAM-4"].append(
                            f"{fp.name}: {axes[i][0]}·{axes[j][0]}={dot}")
            for name, axis in axes:
                if abs(float(np.linalg.norm(axis)) - 1.0) > CAM_ATOL:
                    failures["CAM-4"].append(f"{fp.name}: |{name}|")
        except Exception as exc:  # noqa: BLE001
            failures["CAM-4"].append(f"{fp.name}: {type(exc).__name__}: {exc}")

        # CAM-5
        for u in (0.0, cam.width - 1.0, cam.width / 2.0, cam.width / 4.0):
            for v in (0.0, cam.height - 1.0, cam.height / 2.0,
                      cam.height / 3.0):
                for depth in (5.0, 10.0, 25.0):
                    world = _pixel_to_world(cam, pos, heading, u, v, depth)
                    uu, vv, ok = cam.project([world], pos, heading)
                    if not ok[0]:
                        failures["CAM-5"].append(f"{fp.name}: invalid ray")
                        continue
                    err = math.hypot(float(uu[0]) - u, float(vv[0]) - v)
                    max_roundtrip_px = max(max_roundtrip_px, err)
                    if err > PROJ_ATOL_PX:
                        failures["CAM-5"].append(
                            f"{fp.name}: u={u} v={v} d={depth} err={err}")

        # CAM-6 / CAM-7：仅对相机前方点定义；背后点计数，不判 PASS/FAIL
        for role, world in truth:
            uu, vv, ok = cam.project(
                np.asarray([world], float), pos, heading)
            if not ok[0]:
                behind += 1
                continue
            projectable += 1
            hu, hv, hok = _world_to_pixel_hand(cam, pos, heading, world)
            if not hok:
                failures["CAM-6"].append(
                    f"{fp.name}: {role} hand projection invalid")
                continue
            err6 = math.hypot(float(uu[0]) - hu, float(vv[0]) - hv)
            max_hand_px = max(max_hand_px, err6)
            if err6 > PROJ_ATOL_PX:
                failures["CAM-6"].append(
                    f"{fp.name}: {role} hand err={err6}")
            back = _pixel_to_ground(cam, pos, heading, float(uu[0]),
                                    float(vv[0]), float(world[2]))
            if back is None:
                failures["CAM-7"].append(
                    f"{fp.name}: {role} ground ray invalid")
                continue
            err7 = float(np.linalg.norm(back - world))
            max_ground_m = max(max_ground_m, err7)
            if err7 > GROUND_ATOL_M:
                failures["CAM-7"].append(
                    f"{fp.name}: {role} ground err={err7}")

    details = {"frames_checked": checked,
               "projectable_points": projectable,
               "behind_points": behind,
               "max_pixel_roundtrip_px": max_roundtrip_px,
               "max_hand_projection_px": max_hand_px,
               "max_ground_roundtrip_m": max_ground_m}
    if projectable == 0:
        failures["CAM-6"].append("no projectable truth point")
        failures["CAM-7"].append("no projectable truth point")
    checks = []
    for cid in [f"CAM-{i}" for i in range(1, 8)]:
        bad = failures[cid]
        checks.append(_check(
            cid, not bad,
            "" if not bad else f"{len(bad)} 处；首处: {bad[0]}",
            **details))
    return checks


def check_right(loaded: dict) -> list[dict]:
    built = loaded["built"]
    site = loaded["site_json"]
    scene = site.get("scene") or {}
    cap = site.get("capture") or {}
    lines = built.get("lines") or []
    by_role = {str(line.get("role")): line for line in lines}
    checks = []

    # R-1
    roles = [str(line.get("role")) for line in lines]
    ok = (len(lines) == 2 and set(roles) == {"left", "right"}
          and by_role["left"].get("id", "").endswith("left")
          and by_role["right"].get("id", "").endswith("right"))
    checks.append(_check("R-1", ok, f"roles={roles}"))

    # R-2
    try:
        half = float(scene["half_width_m"])
        edge = float(cap["edge_margin_m"])
        lat_left, lat_right = C.right_lane_lats(half, edge_margin_m=edge)
        mid = np.asarray(scene["mid"], float)[:2]
        d = _unit(np.asarray(scene["dir"], float)[:2])
        left_axis = np.array([-d[1], d[0]])
        errs = []
        for role, want in (("left", lat_left), ("right", lat_right)):
            line = by_role.get(role) or {}
            got = line.get("lateral_m")
            if got is None:
                errs.append(f"{role}: lateral_m missing")
                continue
            if abs(float(got) - want) > LATERAL_ATOL_M:
                errs.append(f"{role}: lateral={got} want={want}")
            for node in line.get("nodes") or []:
                lat = float((np.asarray(node, float)[:2] - mid) @ left_axis)
                if abs(lat - want) > LATERAL_ATOL_M:
                    errs.append(f"{role}: node lat={lat} want={want}")
                    break
        sep = abs(float(lat_left) - float(lat_right))
        if abs(sep - 3.6) > LATERAL_ATOL_M:
            errs.append(f"separation={sep}")
        checks.append(_check(
            "R-2", not errs, "" if not errs else "；".join(errs),
            left_lat=lat_left, right_lat=lat_right, separation_m=sep))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("R-2", None,
                             f"{type(exc).__name__}: {exc}"))

    # R-3
    errs = []
    try:
        left, right = by_role["left"], by_role["right"]
        ln, rn = left.get("nodes") or [], right.get("nodes") or []
        if len(ln) != len(rn) or len(ln) != 47:
            errs.append(f"node counts left={len(ln)} right={len(rn)}")
        lz = np.asarray([n[2] for n in ln], float)
        rz = np.asarray([n[2] for n in rn], float)
        if lz.size != rz.size or not np.allclose(
                lz, rz, rtol=0.0, atol=Z_ATOL_M):
            errs.append("left/right z differ")
        if ln:
            span = float(np.linalg.norm(
                np.asarray(ln[-1], float)[:2] - np.asarray(ln[0], float)[:2]))
            if abs(span - 46.0) > 1e-6:
                errs.append(f"span={span}")
            if abs(float(ln[1][2] - ln[0][2])) > 1e-9 and len(ln) > 1:
                # z step is checked through generation equality below
                pass
        for line in (left, right):
            role = str(line["role"])
            exp_nodes = C._line_nodes(
                scene, float(line["lateral_m"]))
            got_nodes = np.asarray(line.get("nodes") or [], float)
            exp_arr = np.asarray(exp_nodes, float)
            if got_nodes.shape != exp_arr.shape or not np.allclose(
                    got_nodes, exp_arr, rtol=0.0, atol=Z_ATOL_M):
                errs.append(f"{role}: nodes != _line_nodes")
            exp_truth = C._line_truth(exp_nodes, role)
            got_truth = line.get("truth_points") or []
            if len(got_truth) != len(exp_truth):
                errs.append(f"{role}: truth count {len(got_truth)}")
            else:
                g = np.asarray([p["world"] for p in got_truth], float)
                e = np.asarray([p["world"] for p in exp_truth], float)
                if not np.allclose(g, e, rtol=0.0, atol=Z_ATOL_M):
                    errs.append(f"{role}: truth != _line_truth")
        checks.append(_check("R-3", not errs,
                             "" if not errs else "；".join(errs)))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("R-3", None, f"{type(exc).__name__}: {exc}"))

    # R-4 report-only
    try:
        attrs = {
            role: {
                "width_m": line.get("width_m"),
                "material": line.get("material"),
                "render_priority": line.get("render_priority"),
                "drivability": line.get("drivability"),
            }
            for role, line in by_role.items()
        }
        width_ok = all(
            a.get("width_m") is not None
            and abs(float(a["width_m"]) - 0.225) <= 1e-9
            for a in attrs.values())
        same_mat = (len(attrs) == 2
                    and all(a.get("material") is not None
                            for a in attrs.values())
                    and len({a.get("material")
                             for a in attrs.values()}) == 1)
        same_priority = len({a.get("render_priority")
                             for a in attrs.values()}) == 1
        same_drive = len({a.get("drivability")
                          for a in attrs.values()}) == 1
        checks.append(_check(
            "R-4", width_ok and same_mat,
            "" if width_ok and same_mat else "width/material mismatch",
            attributes=attrs, same_render_priority=same_priority,
            same_drivability=same_drive,
            note="priority/drivability report-only"))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("R-4", None, f"{type(exc).__name__}: {exc}"))

    checks.append(_check(
        "R-5", None, "not_adjudicated_offline: 单相机离线反投影不能区分"
        "线宽/材质/遮挡与真实横向偏移；保持 UNKNOWN，需 live 对象分离对照"))
    return checks


def check_scene(loaded: dict, site: str, cell: str) -> list[dict]:
    scene = loaded["site_json"].get("scene") or {}
    cap = loaded["site_json"].get("capture") or {}
    built = loaded["built"]
    probe = loaded["probe"]
    manifest = loaded["manifest"]
    result = loaded["result"]
    capture = loaded["cap"]
    checks = []

    # S-1
    errs = []
    try:
        expected = site_doc(site)
        exp_scene = expected["scene"]
        for key in ("mid", "dir", "half_width_m", "length_m",
                    "slope_pct", "curve_deg"):
            if not np.allclose(np.asarray(scene.get(key), float),
                               np.asarray(exp_scene[key], float),
                               rtol=0.0, atol=1e-9):
                errs.append(f"scene.{key}={scene.get(key)}")
        if scene.get("road_id") != exp_scene["road_id"]:
            errs.append(f"scene.road_id={scene.get('road_id')}")
        if loaded["site_json"].get("scene_type") != "proving_lane":
            errs.append("scene_type")
        if (loaded["site_json"].get("asset") or {}).get("map") != "gridmap_v2":
            errs.append("asset.map")
        if abs(float(scene.get("length_m")) - PROVING_LANE_LENGTH_M) > 1e-9:
            errs.append("length_m")
        if abs(float(cap.get("edge_margin_m", float("nan")))
               - float(SITES[site]["edge_margin_m"])) > 1e-9:
            errs.append("capture.edge_margin_m")
        if abs(float(manifest.get("edge_margin_m", float("nan")))
               - float(SITES[site]["edge_margin_m"])) > 1e-9:
            errs.append("manifest.edge_margin_m")
        checks.append(_check("S-1", not errs,
                             "" if not errs else "；".join(errs)))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("S-1", None, f"{type(exc).__name__}: {exc}"))

    # S-2/S-3 built nodes/truth vs generation
    errs2, errs3 = [], []
    try:
        for line in built.get("lines") or []:
            role = str(line.get("role"))
            lat = float(line.get("lateral_m"))
            exp = C._line_nodes(scene, lat)
            got = np.asarray(line.get("nodes") or [], float)
            e = np.asarray(exp, float)
            if got.shape != e.shape or not np.allclose(
                    got, e, rtol=0.0, atol=1e-9):
                errs2.append(f"{role}: nodes != generation")
            if got.shape[0] != 47:
                errs2.append(f"{role}: n_nodes={got.shape[0]}")
            if got.size:
                span = float(np.linalg.norm(got[-1, :2] - got[0, :2]))
                if abs(span - 46.0) > 1e-6:
                    errs2.append(f"{role}: span={span}")
            exp_truth = C._line_truth(exp, role)
            gt = line.get("truth_points") or []
            if len(gt) != len(exp_truth):
                errs3.append(f"{role}: n_truth={len(gt)}")
            else:
                g = np.asarray([p["world"] for p in gt], float)
                t = np.asarray([p["world"] for p in exp_truth], float)
                if not np.allclose(g, t, rtol=0.0, atol=1e-9):
                    errs3.append(f"{role}: truth != generation")
                if any(int(p.get("class", 0)) != 2 for p in gt):
                    errs3.append(f"{role}: class != 2")
                if any(str(p.get("role")) != role for p in gt):
                    errs3.append(f"{role}: truth role mismatch")
        checks.append(_check("S-2", not errs2,
                             "" if not errs2 else "；".join(errs2)))
        checks.append(_check("S-3", not errs3,
                             "" if not errs3 else "；".join(errs3)))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("S-2", None, f"{type(exc).__name__}: {exc}"))
        checks.append(_check("S-3", None, f"{type(exc).__name__}: {exc}"))

    # S-3 flat z span
    try:
        zs = [float(n[2]) for line in built.get("lines") or []
              for n in line.get("nodes") or []]
        z_span = (max(zs) - min(zs)) if zs else None
        checks.append(_check(
            "S-3-flat", z_span is not None and z_span <= FLAT_Z_SPAN_MAX_M,
            f"z_span={z_span}", z_span_m=z_span))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("S-3-flat", None,
                             f"{type(exc).__name__}: {exc}"))

    # S-4 kinematic metadata + file hashes
    errs = []
    try:
        kin = probe.get("kinematic") or {}
        expected_kin = {"saved": len(loaded["frames"]),
                        "stations": 27, "step_m": 1.0, "span_m": 30.0,
                        "lateral_jitter_m": 0.25, "yaw_jitter_deg": 2.0}
        for key, want in expected_kin.items():
            got = kin.get(key)
            if isinstance(want, int):
                good = int(got) == want
            else:
                good = got is not None and abs(float(got) - want) <= 1e-9
            if not good:
                errs.append(f"kinematic.{key}={got} want={want}")
        if int(kin.get("saved", -1)) != 27:
            errs.append(f"kinematic.saved={kin.get('saved')}")
        declared = {str(e.get("file")): str(e.get("sha256"))
                    for e in (kin.get("files") or [])}
        actual = {fp.name for fp in loaded["frames"]}
        if set(declared) != actual:
            errs.append("file list mismatch")
        for fp in loaded["frames"]:
            if declared.get(fp.name) != _sha256_file(fp):
                errs.append(f"{fp.name}: sha256 mismatch")
                break
        checks.append(_check("S-4", not errs,
                             "" if not errs else "；".join(errs)))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("S-4", None, f"{type(exc).__name__}: {exc}"))

    # S-5 frame poses vs kinematic stations
    errs = []
    try:
        mid = np.asarray(scene["mid"], float)[:2]
        d = _unit(np.asarray(scene["dir"], float)[:2])
        left_axis = np.array([-d[1], d[0]])
        yaw0 = math.degrees(math.atan2(float(d[1]), float(d[0])))
        expected_s = [4.0 + i for i in range(27)]
        if len(loaded["frames"]) != 27:
            errs.append(f"n_frames={len(loaded['frames'])}")
        last_s = -1e9
        for i, fp in enumerate(loaded["frames"]):
            with np.load(fp, allow_pickle=True) as z:
                pos = np.asarray(z["pos"], float)
                heading = float(z["heading"])
            rel = pos[:2] - mid
            s = float(rel @ d)
            lat = float(rel @ left_axis)
            dyaw = (math.degrees(heading) - yaw0 + 180.0) % 360.0 - 180.0
            if i < len(expected_s):
                if abs(s - expected_s[i]) > STATION_ATOL_M:
                    errs.append(f"{fp.name}: s={s} want={expected_s[i]}")
            if abs(lat) > LAT_JITTER_MAX_M:
                errs.append(f"{fp.name}: lat={lat}")
            if abs(dyaw) > YAW_JITTER_MAX_DEG:
                errs.append(f"{fp.name}: dyaw={dyaw}")
            if s <= last_s:
                errs.append(f"{fp.name}: s not increasing")
            last_s = s
        checks.append(_check("S-5", not errs,
                             "" if not errs else "；".join(errs)))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("S-5", None, f"{type(exc).__name__}: {exc}"))

    # S-6 provenance identity/env
    errs = []
    try:
        for key, src in (("site", "site"), ("cell", "cell"),
                         ("tod", "tod"),
                         ("weather_preset", "weather_preset")):
            if capture.get(key) != manifest.get(src):
                errs.append(f"capture.{key} != manifest.{src}")
        if capture.get("split") not in (None, manifest.get("split")):
            errs.append("split mismatch")
        if result.get("status") != "EVIDENCE_READY":
            errs.append(f"attempt status={result.get('status')}")
        env = capture.get("env") or {}
        if env.get("valid") is not True:
            errs.append("capture.env.valid")
        if env.get("tod_matches") is not True:
            errs.append("capture.env.tod_matches")
        if env.get("weather_matches") is not True:
            errs.append("capture.env.weather_matches")
        if result.get("environment") != env:
            errs.append("attempt environment != capture.env")
        checks.append(_check("S-6", not errs,
                             "" if not errs else "；".join(errs)))
    except Exception as exc:  # noqa: BLE001
        checks.append(_check("S-6", None, f"{type(exc).__name__}: {exc}"))

    return checks


REQUIRED = ([f"CAM-{i}" for i in range(1, 8)]
            + ["R-1", "R-2", "R-3", "S-1", "S-2", "S-3",
               "S-3-flat", "S-4", "S-5", "S-6"])


def cell_status(checks: list[dict]) -> str:
    got = {c["id"]: c["status"] for c in checks}
    if any(got.get(cid) == "FAIL" for cid in REQUIRED):
        return "FAIL"
    if any(got.get(cid) != "PASS" for cid in REQUIRED):
        return "UNKNOWN"
    return "PASS"


def verify_cell(site: str, cell: str) -> dict:
    loaded = _load_attempt(site, cell)
    checks = []
    checks.extend(check_camera(loaded))
    checks.extend(check_right(loaded))
    checks.extend(check_scene(loaded, site, cell))
    return {
        "site": site, "cell": cell, "attempt": loaded["attempt"],
        "frames_dir": str(loaded["frames_dir"]),
        "source_binding": "read_from_capture_attempt",
        "status": cell_status(checks),
        "checks": checks,
    }


def summarize(cells: list[dict]) -> dict:
    status = {"PASS": 0, "FAIL": 0, "UNKNOWN": 0}
    check_counts: dict[str, dict[str, int]] = {}
    failures = []
    for c in cells:
        status[c.get("status", "UNKNOWN")] += 1
        for chk in c.get("checks", []):
            slot = check_counts.setdefault(
                chk["id"], {"PASS": 0, "FAIL": 0, "UNKNOWN": 0})
            slot[chk["status"]] += 1
            if chk["status"] != "PASS":
                failures.append({
                    "site": c["site"], "cell": c["cell"],
                    "id": chk["id"], "status": chk["status"],
                    "detail": chk.get("detail")})
    return {"n_cells": len(cells), "status": status,
            "checks": check_counts, "non_pass": failures}


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _guard_out(path: Path) -> Path:
    resolved = path.resolve()
    for root in (X.POOL_DIR, X.CAP_DIR):
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        raise SystemExit(f"诊断输出不得写入证据/池目录: {resolved}")
    return resolved


def _targets(args) -> list[tuple[str, str]]:
    matrix = matrix_cells()
    if args.cell and not args.site:
        raise SystemExit("--cell 需要同时给 --site")
    if args.all:
        return [(site, cell) for site in MATRIX_SITES for cell in matrix[site]]
    if not args.site:
        raise SystemExit("需要 --all 或 --site")
    if args.cell:
        if args.cell not in matrix[args.site]:
            raise SystemExit(f"{args.site}/{args.cell} 不在预注册矩阵内")
        return [(args.site, args.cell)]
    return [(args.site, cell) for cell in matrix[args.site]]


def build_doc(cells: list[dict], targets: list[tuple[str, str]],
              *, complete: bool) -> dict:
    return {
        "schema": SCHEMA,
        "prereg": "docs/T16_P2_OFFLINE_VERIFY_PREREG_20261112.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "command": " ".join(sys.argv),
        "scope": "offline_read_only_no_live_no_pool_write",
        "complete": complete,
        "progress": {"done": len(cells), "total": len(targets)},
        "summary": summarize(cells),
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", choices=MATRIX_SITES)
    ap.add_argument("--cell")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    targets = _targets(args)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out = _guard_out(Path(args.out))
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        fd, name = tempfile.mkstemp(
            prefix="p2_offline_verify_", suffix=".json", dir=str(DIAG_DIR))
        os.close(fd)
        out = Path(name)

    cells = []
    for index, (site, cell) in enumerate(targets, 1):
        print(f"[p2] {site}/{cell} ({index}/{len(targets)}) ...", flush=True)
        try:
            cells.append(verify_cell(site, cell))
        except Exception as exc:  # noqa: BLE001
            cells.append({
                "site": site, "cell": cell, "attempt": None,
                "frames_dir": None, "status": "UNKNOWN",
                "checks": [{
                    "id": "LOAD", "status": "UNKNOWN",
                    "detail": f"{type(exc).__name__}: {exc}", "values": {}}]})
        out.write_text(
            json.dumps(_json_safe(build_doc(cells, targets, complete=False)),
                       ensure_ascii=False, indent=1),
            encoding="utf-8")
        last = cells[-1]
        print(f"  -> {last['status']}", flush=True)

    doc = build_doc(cells, targets, complete=True)
    out.write_text(json.dumps(_json_safe(doc), ensure_ascii=False, indent=1),
                   encoding="utf-8")
    s = doc["summary"]
    print(f"[p2] -> {out}")
    print(f"[p2] cells={s['n_cells']} PASS={s['status']['PASS']} "
          f"FAIL={s['status']['FAIL']} UNKNOWN={s['status']['UNKNOWN']}")
    if s["status"]["FAIL"]:
        return 1
    if s["status"]["UNKNOWN"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
