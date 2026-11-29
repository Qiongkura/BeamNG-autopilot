# -*- coding: utf-8 -*-
"""相机-渲染对齐标定（只读诊断；预注册见
``docs/T16_CAMERA_RENDER_CALIBRATION_PREREG_20261112.md``）。

用现有 proving noon_clear 帧，把橙色漆像素反投影到对应线节点的中位
高程，测量“渲染线中心 - 构建节点”的横向偏移；再用留一站交叉验证
（LOSO）拟合一个物理可解释的相机模型：

* 主模型（判定）：``fx``、``cx``、``gz_off``；
* 敏感性模型（只报告）：再加 ``fwd_off``、``pitch_off``。

不写池、不重导出、不改门禁/阈值/模型、不训练/评测/晋级。输出 JSON
只允许写到 ``logs/m5_seg/proving_diagnostics``（除非显式覆盖，仍拒绝
池/采集/训练集目录）。

用法::

    python scripts/m5_camera_render_calibration.py
    python scripts/m5_camera_render_calibration.py --sites S1 S2 S3 P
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

from beamng_autopilot.vision.projection import CameraModel  # noqa: E402

SCHEMA = "proving_camera_render_calibration_v1"
DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
DEFAULT_OUT = DIAG_DIR / "camera_render_calibration_20261112.json"
SITES = ("S1", "S2", "S3", "P")
CELL = "noon_clear"
FRAMES_PER_LINE = 3
MIN_DEPTH_M = 5.0
MAX_DEPTH_M = 25.0
RADIUS_M = 1.6
MAX_NODES = 8
MAX_PIXELS_PER_NODE = 150
MIN_PIXELS_PER_NODE = 20
MIN_FRAMES = 2

PRIMARY = ("fx", "cx", "gz_off")
SENSITIVITY = PRIMARY + ("fwd_off", "pitch_off")
BOUNDS = {
    "fx": (300.0, 450.0),
    "cx": (240.0, 300.0),
    "gz_off": (-0.5, 0.5),
    "fwd_off": (-0.5, 0.5),
    "pitch_off": (-2.0, 2.0),
}
#: 条件数用参数尺度归一化（fx 百像素、cx 几十像素、gz 半米）。
PARAM_SCALE = {"fx": 100.0, "cx": 30.0, "gz_off": 1.0,
               "fwd_off": 1.0, "pitch_off": 2.0}
CALIBRATED_MED_MAX = 0.10
CALIBRATED_MAX_MAX = 0.20
NOT_IDENTIFIED_MED = 0.20
COND_MAX = 1.0e4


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


def _load_cell(site: str, cell: str) -> dict:
    """定位 EVIDENCE_READY attempt 并做与导出器同一套绑定校验。"""
    src = X.CAP_DIR / site / cell
    capture_path = src / "capture.json"
    if not capture_path.is_file():
        raise ValueError(f"缺采集清单 {capture_path}")
    cap = json.loads(capture_path.read_text(encoding="utf-8"))
    try:
        frames_dir, attempt_rec = X.resolve_attempt_frames(src)
    except SystemExit as exc:
        raise ValueError(str(exc)) from None
    built_file = frames_dir.parent / "probe.built.json"
    if not built_file.is_file():
        raise ValueError(f"缺构建记录 {built_file}")
    built_doc = json.loads(built_file.read_text(encoding="utf-8"))
    geom = X.geometry_from_built(X.validate_built_lines(built_doc))
    binding = X.validate_attempt_binding(
        site, cell, cap, frames_dir, built_file, attempt_rec)
    frame_check = X.verify_attempt_frames(frames_dir, attempt_rec)
    return {
        "src": src,
        "frames_dir": frames_dir,
        "attempt": frames_dir.parent.name if attempt_rec else None,
        "built_source": str(built_file),
        "source_binding_status": binding,
        "frame_manifest_reverification": frame_check,
        "geom": geom,
        "frames": sorted(frames_dir.glob("frame_*.npz")),
    }


def _line_normal(nodes: np.ndarray) -> np.ndarray:
    d = np.diff(np.asarray(nodes, float)[:, :2], axis=0)
    seg = d[np.linalg.norm(d, axis=1) > 1e-6]
    if not len(seg):
        raise ValueError("degenerate node chain")
    fwd = seg[len(seg) // 2]
    fwd = fwd / np.linalg.norm(fwd)
    return np.array([-fwd[1], fwd[0]])


def _candidate_camera(base: CameraModel, params: dict) -> CameraModel:
    off = np.asarray(base.offset, float).copy()
    off[1] += float(params.get("fwd_off", 0.0))
    dp = np.deg2rad(float(params.get("pitch_off", 0.0)))
    f0 = np.asarray(base.fwd_local, float)
    u0 = np.asarray(base.up_local, float)
    f0 = f0 / np.linalg.norm(f0)
    u0 = u0 / np.linalg.norm(u0)
    f_new = f0 * np.cos(dp) + u0 * np.sin(dp)
    return CameraModel(offset=off, fwd_local=f_new, up_local=u0,
                       fov_deg=base.fov_deg, width=base.width,
                       height=base.height)


def _project(cam: CameraModel, pos, heading, pts, fx: float, cx: float):
    C, r, f, u_axis = cam.camera_pose(pos, heading)
    pts = np.atleast_2d(np.asarray(pts, float))
    d = pts - C
    x = d @ r
    depth = d @ f
    z = d @ u_axis
    valid = depth > 0.1
    u = np.full(len(pts), np.nan)
    v = np.full(len(pts), np.nan)
    u[valid] = cx + fx * x[valid] / depth[valid]
    v[valid] = cam.height / 2.0 - fx * z[valid] / depth[valid]
    return u, v, valid


def back_project(cam: CameraModel, pos, heading, pixels: np.ndarray,
                 z_plane: float, *, fx: float, cx: float) -> np.ndarray:
    """像素 -> 世界地面点（z=z_plane）。返回 (N,3)，无效点含 NaN。"""
    C, r, f, u_axis = cam.camera_pose(pos, heading)
    px = np.atleast_2d(np.asarray(pixels, float))
    x = (px[:, 0] - cx) / fx
    y = (cam.height / 2.0 - px[:, 1]) / fx
    rays = f[None, :] + x[:, None] * r[None, :] + y[:, None] * u_axis[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (float(z_plane) - C[2]) / rays[:, 2]
    out = C[None, :] + t[:, None] * rays
    out[~np.isfinite(out).all(axis=1) | (t <= 0)] = np.nan
    return out


def _params_vector(params: dict, names: tuple[str, ...]) -> np.ndarray:
    return np.array([float(params[n]) for n in names], float)


def _params_dict(vec, names: tuple[str, ...]) -> dict:
    return {n: float(v) for n, v in zip(names, vec)}


def measure_frame(sample: dict, params: dict) -> float | None:
    """一帧一线：每节点反投影漆像素的中位横向坐标，再取节点中位。"""
    fx = float(params["fx"])
    cx = float(params["cx"])
    cam = _candidate_camera(sample["cam"], params)
    z_plane = sample["z_plane"] + float(params.get("gz_off", 0.0))
    world = back_project(cam, sample["pos"], sample["heading"],
                         sample["pixels"], z_plane, fx=fx, cx=cx)
    node_xy = sample["nodes"][:, :2]
    lat = (world[:, :2] - node_xy[sample["pixel_node"]]) @ sample["normal"]
    vals = []
    for k in range(len(sample["nodes"])):
        v = lat[(sample["pixel_node"] == k) & np.isfinite(lat)]
        if len(v) >= MIN_PIXELS_PER_NODE:
            vals.append(float(np.median(v)))
    if not vals:
        return None
    return float(np.median(vals))


def precompute_frame(site: str, role: str, fp: Path, geom: dict,
                     *, max_nodes: int, max_pixels: int) -> dict | None:
    with np.load(fp, allow_pickle=True) as z:
        rgb = np.asarray(z["frame"], np.uint8)
        cam = z["cam"][0]
        pos = np.asarray(z["pos"], float)
        heading = float(z["heading"])
    nodes = np.asarray(geom["center"], float)
    normal = _line_normal(nodes)
    fx0, cx0 = float(cam.fx), float(cam.cx)
    u, v, ok = _project(cam, pos, heading, nodes, fx0, cx0)
    depth = np.linalg.norm(nodes[:, :2] - pos[None, :2], axis=1)
    h, w = rgb.shape[:2]
    sel = (ok & np.isfinite(u) & np.isfinite(v)
           & (u >= 0) & (u < w) & (v >= 0) & (v < h)
           & (depth >= MIN_DEPTH_M) & (depth <= MAX_DEPTH_M))
    idx = np.flatnonzero(sel)
    if not len(idx):
        return None
    if len(idx) > max_nodes:
        pick = np.linspace(0, len(idx) - 1, max_nodes).round().astype(int)
        idx = idx[np.unique(pick)]
    nodes_sel = nodes[idx]
    u_sel, v_sel = u[idx], v[idx]
    z_plane = float(np.median(nodes_sel[:, 2]))

    paint_v, paint_u = np.nonzero(X.paint_mask(rgb))
    paint = np.column_stack([paint_u, paint_v]).astype(float)
    if not len(paint):
        return None

    chunks = []
    owner = []
    for k, (uk, vk, dk) in enumerate(zip(u_sel, v_sel, depth[idx])):
        radius = float(np.clip(RADIUS_M * fx0 / max(dk, 1.0) + 4.0,
                               12.0, 80.0))
        d2 = (paint[:, 0] - uk) ** 2 + (paint[:, 1] - vk) ** 2
        near = np.flatnonzero(d2 <= radius * radius)
        if len(near) < MIN_PIXELS_PER_NODE:
            continue
        if len(near) > max_pixels:
            near = near[np.argsort(d2[near])[:max_pixels]]
        chunks.append(paint[near])
        owner.append(np.full(len(near), k, np.int32))
    if not chunks:
        return None
    pixels = np.concatenate(chunks, axis=0)
    pixel_node = np.concatenate(owner)
    sample = {
        "site": site,
        "role": role,
        "frame": fp.name,
        "cam": cam,
        "pos": pos,
        "heading": heading,
        "nodes": nodes_sel,
        "normal": normal,
        "z_plane": z_plane,
        "pixels": pixels,
        "pixel_node": pixel_node,
    }
    sample["baseline"] = measure_frame(
        sample, {"fx": fx0, "cx": cx0, "gz_off": 0.0})
    return sample


def _sample_key(site: str, role: str) -> str:
    return f"{site}/{role}"


def predict(samples: list[dict], params: dict) -> dict[str, float | None]:
    grouped: dict[str, list[float]] = {}
    for s in samples:
        value = measure_frame(s, params)
        if value is not None and np.isfinite(value):
            grouped.setdefault(_sample_key(s["site"], s["role"]), []).append(value)
    out: dict[str, float | None] = {}
    for site in SITES:
        for role in ("left", "right"):
            vals = grouped.get(_sample_key(site, role), [])
            out[_sample_key(site, role)] = (
                float(np.median(vals)) if len(vals) >= MIN_FRAMES else None)
    return out


def fit(samples: list[dict], names: tuple[str, ...],
        train_sites: tuple[str, ...]) -> dict:
    """在训练站点上拟合；返回参数、残差、条件数、贴边标记。"""
    lo = np.array([BOUNDS[n][0] for n in names], float)
    hi = np.array([BOUNDS[n][1] for n in names], float)
    defaults = {"fx": 316.2916, "cx": 268.0, "gz_off": 0.0,
                "fwd_off": 0.0, "pitch_off": 0.0}
    p0 = np.array([defaults[n] for n in names], float)
    p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
    keys = [_sample_key(s, r) for s in train_sites
            for r in ("left", "right")]
    initial = predict(samples, _params_dict(p0, names))
    missing = [k for k in keys if initial.get(k) is None]
    if missing:
        return {
            "params": _params_dict(p0, names),
            "train_values": {k: initial.get(k) for k in keys},
            "train_abs_median": None,
            "train_abs_max": None,
            "condition_number": float("inf"),
            "bound_hit": [],
            "status": "unknown_missing",
            "missing": missing,
            "nfev": 0,
            "cost": None,
            "optimality": None,
        }

    def residual(vec):
        values = predict(samples, _params_dict(vec, names))
        return np.asarray([values[k] for k in keys], float)

    result = least_squares(
        residual, p0, bounds=(lo, hi), x_scale="jac",
        max_nfev=2000, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    params = _params_dict(result.x, names)
    values = predict(samples, params)
    train_res = {
        k: values.get(k) for k in keys
    }
    jac = np.asarray(result.jac, float) * np.array(
        [PARAM_SCALE[n] for n in names])[None, :]
    try:
        cond = float(np.linalg.cond(jac))
    except np.linalg.LinAlgError:
        cond = float("inf")
    bound_hit = [
        n for n, v, l, h in zip(names, result.x, lo, hi)
        if (v <= l + 1e-6 * (h - l) or v >= h - 1e-6 * (h - l))
    ]
    known = [v for v in train_res.values() if v is not None]
    return {
        "params": params,
        "train_values": train_res,
        "train_abs_median": float(np.median(np.abs(known))) if known else None,
        "train_abs_max": float(np.max(np.abs(known))) if known else None,
        "condition_number": cond,
        "bound_hit": bound_hit,
        "status": result.status,
        "nfev": int(result.nfev),
        "cost": float(result.cost),
        "optimality": float(result.optimality),
    }


def _fold(samples: list[dict], names: tuple[str, ...], held: str) -> dict:
    train = tuple(s for s in SITES if s != held)
    rec = fit(samples, names, train)
    if rec.get("status") == "unknown_missing":
        held_vals = [None, None]
    else:
        values = predict(samples, rec["params"])
        held_vals = [values.get(_sample_key(held, r))
                     for r in ("left", "right")]
    known = [abs(v) for v in held_vals if v is not None]
    rec.update({
        "held_out": held,
        "train_sites": list(train),
        "held_values": {
            "left": held_vals[0], "right": held_vals[1],
        },
        "held_abs_median": float(np.median(known)) if known else None,
        "held_abs_max": float(np.max(known)) if known else None,
        "held_unknown": sum(v is None for v in held_vals),
    })
    return rec


def _stability(folds: list[dict], names: tuple[str, ...]) -> dict:
    ok = [f for f in folds if f.get("held_abs_median") is not None]
    if len(ok) < 2:
        return {"status": "unknown", "reasons": ["不足 2 折"]}
    reasons = []
    ranges = {}
    for n in names:
        vals = [f["params"][n] for f in ok]
        rng = float(max(vals) - min(vals))
        ranges[n] = rng
        if n == "fx" and abs(np.median(vals)) > 1e-9 and \
                rng / abs(np.median(vals)) > 0.20:
            reasons.append(f"fx 极差/中位 {rng / abs(np.median(vals)):.3f} > 0.20")
        if n == "cx" and rng > 20.0:
            reasons.append(f"cx 极差 {rng:.2f}px > 20")
        if n == "gz_off" and rng > 0.20:
            reasons.append(f"gz_off 极差 {rng:.3f}m > 0.20")
        if n == "fwd_off" and rng > 0.20:
            reasons.append(f"fwd_off 极差 {rng:.3f}m > 0.20")
        if n == "pitch_off" and rng > 1.0:
            reasons.append(f"pitch_off 极差 {rng:.3f}deg > 1.0")
    return {"status": "unstable" if reasons else "stable",
            "ranges": ranges, "reasons": reasons}


def _verdict(folds: list[dict], stability: dict,
             names: tuple[str, ...]) -> dict:
    if any(f.get("held_abs_median") is None for f in folds):
        return {"verdict": "UNKNOWN", "reason": "至少一折缺测"}
    if any(f.get("bound_hit") for f in folds):
        return {"verdict": "NOT_IDENTIFIED", "reason": "拟合参数贴边"}
    if any(f["held_abs_median"] > NOT_IDENTIFIED_MED for f in folds):
        return {"verdict": "NOT_IDENTIFIED",
                "reason": f"留出站中位 > {NOT_IDENTIFIED_MED} m"}
    if any(f["condition_number"] >= COND_MAX for f in folds):
        return {"verdict": "DEGENERATE", "reason": "条件数 >= 1e4"}
    if stability.get("status") == "unstable":
        return {"verdict": "DEGENERATE",
                "reason": "参数跨折不稳定: " + "; ".join(stability["reasons"])}
    if all(f["held_abs_median"] <= CALIBRATED_MED_MAX
           and f["held_abs_max"] <= CALIBRATED_MAX_MAX for f in folds):
        return {"verdict": "CALIBRATED",
                "reason": "留出站中位 <= 0.10 m 且最大 <= 0.20 m"}
    return {"verdict": "NOT_CALIBRATED",
            "reason": "未达 CALIBRATED，但未触发 NOT_IDENTIFIED/DEGENERATE"}


def _check_out_path(path: Path) -> Path:
    resolved = path.resolve()
    blocked = (X.CAP_DIR.resolve(),
               (ROOT / "logs" / "m5_seg" / "proving_pool").resolve(),
               (ROOT / "logs" / "m5_seg" / "trainset_t16v2").resolve())
    for root in blocked:
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        raise SystemExit(f"拒绝写入池/采集/训练集目录: {resolved}")
    return resolved


def run(sites: tuple[str, ...], cell: str, frames_per_line: int,
        max_nodes: int, max_pixels: int) -> dict:
    cells = {}
    samples: list[dict] = []
    errors = []
    for site in sites:
        try:
            loaded = _load_cell(site, cell)
        except (OSError, ValueError) as exc:
            errors.append({"site": site, "error": f"{type(exc).__name__}: {exc}"})
            continue
        frames = loaded["frames"]
        if not frames:
            errors.append({"site": site, "error": "no frames"})
            continue
        pick = np.linspace(0, len(frames) - 1, frames_per_line)
        pick = np.unique(pick.round().astype(int))
        use = [frames[int(i)] for i in pick]
        cell_samples = []
        for role in ("left", "right"):
            geom = next(g for g in loaded["geom"] if g["role"] == role)
            for fp in use:
                try:
                    s = precompute_frame(site, role, fp, geom,
                                         max_nodes=max_nodes,
                                         max_pixels=max_pixels)
                except Exception as exc:  # noqa: BLE001 - 诊断记录不掩盖
                    errors.append({"site": site, "role": role,
                                   "frame": fp.name,
                                   "error": f"{type(exc).__name__}: {exc}"})
                    continue
                if s is None:
                    errors.append({"site": site, "role": role,
                                   "frame": fp.name, "error": "no usable paint"})
                    continue
                cell_samples.append(s)
                samples.append(s)
        cells[site] = {
            "attempt": loaded["attempt"],
            "frames_dir": str(loaded["frames_dir"]),
            "built_source": loaded["built_source"],
            "source_binding_status": loaded["source_binding_status"],
            "frame_manifest_reverification": loaded["frame_manifest_reverification"],
            "frames_selected": [f.name for f in use],
            "samples": len(cell_samples),
        }
    if not samples:
        raise SystemExit("没有可用样本")
    baseline = predict(samples, {"fx": 316.2916, "cx": 268.0, "gz_off": 0.0,
                                 "fwd_off": 0.0, "pitch_off": 0.0})
    folds_primary = [_fold(samples, PRIMARY, s) for s in sites]
    stability_primary = _stability(folds_primary, PRIMARY)
    verdict_primary = _verdict(folds_primary, stability_primary, PRIMARY)
    folds_sens = [_fold(samples, SENSITIVITY, s) for s in sites]
    stability_sens = _stability(folds_sens, SENSITIVITY)
    full_primary = fit(samples, PRIMARY, sites)
    full_sens = fit(samples, SENSITIVITY, sites)
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "prereg": "docs/T16_CAMERA_RENDER_CALIBRATION_PREREG_20261112.md",
        "tool_sha256": _sha256(Path(__file__)),
        "settings": {
            "sites": list(sites), "cell": cell,
            "frames_per_line": frames_per_line,
            "min_depth_m": MIN_DEPTH_M, "max_depth_m": MAX_DEPTH_M,
            "radius_m": RADIUS_M, "max_nodes": max_nodes,
            "max_pixels_per_node": max_pixels,
            "primary": list(PRIMARY), "sensitivity": list(SENSITIVITY),
            "bounds": {k: list(v) for k, v in BOUNDS.items()},
            "calibrated_med_max": CALIBRATED_MED_MAX,
            "calibrated_max_max": CALIBRATED_MAX_MAX,
            "not_identified_med": NOT_IDENTIFIED_MED,
            "cond_max": COND_MAX,
        },
        "cells": cells,
        "errors": errors,
        "n_samples": len(samples),
        "baseline": baseline,
        "folds_primary": folds_primary,
        "stability_primary": stability_primary,
        "verdict_primary": verdict_primary,
        "full_fit_primary": full_primary,
        "folds_sensitivity": folds_sens,
        "stability_sensitivity": stability_sens,
        "full_fit_sensitivity": full_sens,
        "notes": [
            "只读现有 noon_clear 帧；不写池/采集/训练集。",
            "右线偏移在标定前仍是模型相对量；本结果不改变 R-5/P1/P2/P3。",
            "LOSO 每折只用 3 站 6 个线位拟合 3 个参数；留出站 2 个线位。",
            "5 参数模型只作敏感性，不作为 CALIBRATED 依据。",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites", nargs="+", default=list(SITES))
    ap.add_argument("--cell", default=CELL)
    ap.add_argument("--frames-per-line", type=int, default=FRAMES_PER_LINE)
    ap.add_argument("--max-nodes", type=int, default=MAX_NODES)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS_PER_NODE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = _check_out_path(args.out)
    payload = run(tuple(args.sites), args.cell, args.frames_per_line,
                  args.max_nodes, args.max_pixels)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "n_samples": payload["n_samples"],
        "baseline": payload["baseline"],
        "verdict": payload["verdict_primary"],
        "folds": [
            {"held_out": f["held_out"],
             "held_abs_median": f["held_abs_median"],
             "held_abs_max": f["held_abs_max"],
             "params": f["params"],
             "condition_number": f["condition_number"],
             "bound_hit": f["bound_hit"]}
            for f in payload["folds_primary"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
