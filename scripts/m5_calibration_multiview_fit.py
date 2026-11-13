# -*- coding: utf-8 -*-
"""独立物理标定 live 数据的离线多视角拟合（只读诊断）。

读取 ``logs/m5_seg/calibration_live/attempt_*/`` 的帧与 ``probe.built.json``，
按视角分别测量漆线横向偏移，拟合：

* 每个视角独立 ``fx``、``cx``；
* 所有视角共享 ``gz_off``；
* 可选每视角 ``pitch_off``/``roll_off``（敏感性）。

验证：留一视角、留一姿态组、固定 fx 剖面。判定见
``docs/T16_CALIBRATION_LIVE_PREREG_20261112.md``。不写池/采集/训练集，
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
    C = np.asarray(rec["pos"], float) + Rv @ np.asarray(view["offset"], float)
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


def load_attempt(attempt: Path, site: str | None = None,
                 measurement_gate: bool = False
                 ) -> tuple[list[dict], dict, dict]:
    attempt = Path(attempt)
    if site is None:
        manifest = attempt / "attempt_manifest.json"
        try:
            site = str((json.loads(manifest.read_text(encoding="utf-8"))
                        or {}).get("site") or "unknown")
        except (OSError, ValueError):
            site = "unknown"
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
            }
        pi = int(fp.name.split("_")[1])
        by_pose_role.setdefault((pi, rec["role"]), []).append(rec)

    samples, errors = [], []
    gate_samples: list[dict] = []
    for (pi, role), recs in sorted(by_pose_role.items()):
        view = declared_view(recs[0])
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
    return samples, cal, meta


def _keys(samples: list[dict]) -> list[str]:
    return [f"{s['pose_index']}/{s['role']}/{s['line_role']}" for s in samples]


def _param_spec(roles: list[str], *, pitch: bool = False,
                roll: bool = False) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    names, lo, hi, defaults = [], [], [], {}
    for role in roles:
        names += [f"fx_{role}", f"cx_{role}"]
    names.append("gz_off")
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
        roll=False, train_index=None, init: dict | None = None) -> dict:
    names, lo, hi, defaults = _param_spec(roles, pitch=pitch, roll=roll)
    p0 = np.array([defaults[n] for n in names], float)
    if init:
        p0 = np.clip(np.array([float(init.get(n, defaults[n]))
                               for n in names], float), lo, hi)
    use = range(len(samples)) if train_index is None else train_index
    use = list(use)
    if not use:
        return {"status": "empty", "params": {}, "values": []}
    initial = predict(samples, _params_dict(p0, names))
    if any(initial[i] is None for i in use):
        return {"status": "unknown_missing", "params": {},
                "values": initial, "missing": [i for i in use
                                               if initial[i] is None]}

    def residual(vec):
        vals = predict(samples, _params_dict(vec, names))
        return np.asarray([vals[i] for i in use], float)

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


def _abs_stats(vals) -> tuple[float | None, float | None]:
    arr = np.asarray([abs(v) for v in vals if v is not None], float)
    if not len(arr):
        return None, None
    return float(np.median(arr)), float(np.max(arr))


def _heldout(samples: list[dict], rec: dict, predicate) -> tuple[float | None, float | None]:
    idx = [i for i, s in enumerate(samples) if predicate(s)]
    vals = [rec["values"][i] for i in idx]
    return _abs_stats(vals)


def _fx_profile(samples: list[dict], roles: list[str], full: dict) -> dict:
    out = {}
    for role in roles:
        base_fx = full["params"][f"fx_{role}"]
        names, lo, hi, _ = _param_spec(roles)
        keep = [names.index(f"cx_{role}"), names.index("gz_off")]
        idx = [i for i, s in enumerate(samples) if s["role"] == role]
        own = [samples[i] for i in idx]
        base = _abs_stats([full["values"][i] for i in idx])[0]
        rows = []
        # 预注册 §4.4：固定该视角 fx，只重拟合该视角 cx 与共享 gz，
        # 且只用该视角样本；其余视角参数保持联合拟合值。
        # 判据只读 ±5%/±10%；±15%/±20% 仅检查脊外是否有第二个盆地。
        for factor in (0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10,
                       1.15, 1.20, 1.25):
            if factor == 1.0:
                rows.append({"factor": factor, "fx": base_fx,
                             "abs_median": base})
                continue
            fixed = base_fx * factor
            p0 = np.array([full["params"][names[k]] for k in keep], float)

            def residual(vec, _keep=keep, _names=names, _fixed=fixed):
                params = dict(full["params"])
                params.update({n: float(v) for n, v in zip(
                    [_names[k] for k in _keep], vec)})
                params[f"fx_{role}"] = _fixed
                vals = predict(own, params)
                return np.asarray([v for v in vals if v is not None], float)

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
                         "nfev": int(r.nfev), "status": int(r.status)})
        for r in rows:
            r["ratio_vs_base"] = (None if base in (None, 0)
                                  else float(r["abs_median"] / base))
        out[role] = rows
        r5 = [r["ratio_vs_base"] for r in rows
              if r["factor"] in (0.95, 1.05)]
        print(f"[profile] {role} ±5%={r5}", flush=True)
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


def _analyze(samples: list[dict], cal: dict, load_meta: dict,
             roles_filter: list[str] | None, source: dict,
             prereg: str) -> dict:
    if roles_filter:
        samples = [s for s in samples if s["role"] in roles_filter]
    if not samples:
        raise SystemExit("没有可用标定样本")
    roles = sorted({s["role"] for s in samples})
    expected_roles = [r for r in (cal.get("roles") or roles)
                      if not roles_filter or r in roles_filter]
    missing_roles = [r for r in expected_roles if r not in roles]
    sites = sorted({str(s.get("site") or "unknown") for s in samples})
    full = fit(samples, roles)
    if full.get("status") in ("empty", "unknown_missing"):
        raise SystemExit(f"全数据拟合失败: {full.get('status')}")
    view_holds = {}
    for held in roles:
        train = [i for i, s in enumerate(samples) if s["role"] != held]
        rec = fit(samples, roles, train_index=train, init=full["params"])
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
        rec = fit(samples, roles, train_index=train, init=full["params"])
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
                      init=full["params"])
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
    profile = _fx_profile(samples, roles, full)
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
        verdict = "CALIBRATED_MULTIVIEW"
        reason = "site/pose holdout and fx profile pass"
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
    partial = {
        "pose_holdout_pass": bool(pose_ok),
        "site_holdout_pass": (bool(site_ok) if site_holds else None),
        "site_stability_pass": site_stable,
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
        "partial_identification": partial,
        "verdict": {"verdict": verdict, "reason": reason},
    }
    payload.update(source)
    return payload


def run(attempt: Path, roles_filter: list[str] | None = None,
        measurement_gate: bool = False) -> dict:
    samples, cal, load_meta = load_attempt(
        attempt, measurement_gate=measurement_gate)
    return _analyze(samples, cal, load_meta, roles_filter,
                    {"attempt": str(attempt)},
                    "docs/T16_CALIBRATION_LIVE_PREREG_20261112.md")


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
    return {"status": rec["status"], "frame_count": frames,
            "engine_gone": True, "ownership_verified": True}


def run_multi(attempts: list[Path],
              roles_filter: list[str] | None = None,
              prereg: str | None = None,
              measurement_gate: bool = False) -> dict:
    """Fit one model across several site attempts (Stage 2)."""
    if len(attempts) < 2:
        raise SystemExit("跨站点拟合至少需要两个 attempt")
    samples: list[dict] = []
    cals: list[dict] = []
    load_metas: list[dict] = []
    attempt_results: list[dict] = []
    role_sets = set()
    declared_sets = set()
    sites = []
    for attempt in attempts:
        attempt_results.append({"attempt": str(attempt),
                                **_attempt_ready(attempt)})
        part, cal, load_meta = load_attempt(
            attempt, measurement_gate=measurement_gate)
        if roles_filter:
            part = [s for s in part if s["role"] in roles_filter]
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
    if prereg is None:
        if measurement_gate:
            prereg = "docs/T16_CALIBRATION_STAGE2C_PREREG_20261113.md"
        elif "cal_low" in declared_roles:
            prereg = "docs/T16_CALIBRATION_STAGE2B_PREREG_20261113.md"
        else:
            prereg = "docs/T16_CALIBRATION_STAGE2_PREREG_20261112.md"
    return _analyze(samples, combined_cal, combined_load, roles_filter,
                    {"attempts": [str(p) for p in attempts]}, prereg)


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
    args = ap.parse_args()
    out = _check_out_path(args.out)
    payload = (run(args.attempt, args.roles, args.measurement_gate)
               if args.attempt
               else run_multi(args.attempts, args.roles, args.prereg,
                              args.measurement_gate))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "n_samples": payload["n_samples"],
        "sites": payload.get("sites"),
        "full_params": payload["full_fit"]["params"],
        "view_holdout": payload["view_holdout"],
        "site_holdout": payload.get("site_holdout"),
        "site_stability": payload.get("site_stability"),
        "site_coverage": payload.get("site_coverage"),
        "verdict": payload["verdict"],
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
