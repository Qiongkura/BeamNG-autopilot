# -*- coding: utf-8 -*-
"""相机-渲染标定的**事后**敏感性检查（不属于预注册判定）。

预注册实验 ``m5_camera_render_calibration.py`` 只用线位拟合 3 个参数，
按判据得到 ``CALIBRATED``。本工具回答两个预注册未覆盖的问题：

1. **固定 fx 剖面**：把 fx 固定在若干值，只拟合 cx/gz，看残差是否
   对 fx 不敏感（参数脊）。
2. **消失点约束**：用既有诊断测得的消失点 ``u≈275.5`` 与 ego-线夹角
   ``1.44°``，令 ``cx = vp_u - fx*tan(yaw)``，只拟合 fx/gz，看线位
   是否还能对齐。

输出只写 ``logs/m5_seg/proving_diagnostics``；不写池/采集/训练集，
不改预注册判定、门禁、阈值或模型。这里的数字是**事后诊断**，不能
反过来改写预注册结论。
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

SCHEMA = "proving_camera_render_calibration_sensitivity_v1"
DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
DEFAULT_OUT = DIAG_DIR / "camera_render_calibration_sensitivity_20261112.json"
DEFAULT_FX = (300.0, 316.2916, 340.0, 360.0, 380.0, 388.1573,
              400.0, 420.7, 450.0)
DEFAULT_VP_U = 275.5
DEFAULT_YAW_DEG = 1.44


def _load_cal():
    spec = importlib.util.spec_from_file_location(
        "m5_camera_render_calibration_sens",
        str(ROOT / "scripts" / "m5_camera_render_calibration.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def load_samples(cal) -> list[dict]:
    samples: list[dict] = []
    for site in cal.SITES:
        loaded = cal._load_cell(site, cal.CELL)
        frames = loaded["frames"]
        pick = np.unique(np.linspace(0, len(frames) - 1, 3).round().astype(int))
        for role in ("left", "right"):
            geom = next(g for g in loaded["geom"] if g["role"] == role)
            for i in pick:
                s = cal.precompute_frame(
                    site, role, frames[int(i)], geom,
                    max_nodes=cal.MAX_NODES,
                    max_pixels=cal.MAX_PIXELS_PER_NODE)
                if s is not None:
                    samples.append(s)
    return samples


def _keys(cal) -> list[str]:
    return [cal._sample_key(s, r) for s in cal.SITES
            for r in ("left", "right")]


def _fit_cx_gz(cal, samples: list[dict], keys: list[str],
               fx: float) -> dict:
    def residual(x):
        values = cal.predict(samples, {"fx": fx, "cx": x[0],
                                       "gz_off": x[1]})
        return np.asarray([values[k] for k in keys], float)

    result = least_squares(
        residual, [268.0, 0.0], bounds=([240.0, -0.5], [300.0, 0.5]),
        x_scale="jac", max_nfev=2000, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    values = cal.predict(samples, {"fx": fx, "cx": result.x[0],
                                   "gz_off": result.x[1]})
    arr = np.asarray([values[k] for k in keys], float)
    return {
        "fx": float(fx),
        "cx": float(result.x[0]),
        "gz_off": float(result.x[1]),
        "abs_median": float(np.median(np.abs(arr))),
        "abs_max": float(np.max(np.abs(arr))),
        "values": {k: float(v) for k, v in zip(keys, arr)},
        "status": int(result.status),
    }


def fixed_fx_profile(cal, samples: list[dict], fx_values) -> list[dict]:
    keys = _keys(cal)
    return [_fit_cx_gz(cal, samples, keys, float(fx)) for fx in fx_values]


def loso_fixed_fx(cal, samples: list[dict], fx_values) -> list[dict]:
    """固定 fx，只在训练站拟合 cx/gz，留出站预测；检验脊是否可迁移。"""
    out = []
    for fx in fx_values:
        sites = {}
        for held in cal.SITES:
            train = tuple(s for s in cal.SITES if s != held)
            keys = [cal._sample_key(s, r) for s in train
                    for r in ("left", "right")]
            rec = _fit_cx_gz(cal, samples, keys, float(fx))
            values = cal.predict(samples, {"fx": rec["fx"], "cx": rec["cx"],
                                           "gz_off": rec["gz_off"]})
            held_vals = [abs(values[cal._sample_key(held, r)])
                         for r in ("left", "right")]
            sites[held] = {
                "mean_abs": float(np.mean(held_vals)),
                "max_abs": float(np.max(held_vals)),
                "cx": rec["cx"], "gz_off": rec["gz_off"],
            }
        means = [v["mean_abs"] for v in sites.values()]
        out.append({
            "fx": float(fx),
            "held_site_mean_abs_median": float(np.median(means)),
            "held_site_mean_abs_max": float(np.max(means)),
            "sites": sites,
        })
    return out


def _fit_vp(cal, samples: list[dict], keys: list[str], vp_u: float,
            yaw_deg: float) -> dict:
    tn = float(np.tan(np.deg2rad(yaw_deg)))

    def residual(x):
        fx, gz = x
        cx = vp_u - fx * tn
        values = cal.predict(samples, {"fx": fx, "cx": cx, "gz_off": gz})
        return np.asarray([values[k] for k in keys], float)

    result = least_squares(
        residual, [300.0, 0.4], bounds=([150.0, -1.0], [600.0, 2.0]),
        x_scale="jac", max_nfev=5000, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    fx, gz = float(result.x[0]), float(result.x[1])
    cx = vp_u - fx * tn
    values = cal.predict(samples, {"fx": fx, "cx": cx, "gz_off": gz})
    arr = np.asarray([values[k] for k in keys], float)
    return {
        "vp_u": float(vp_u), "yaw_deg": float(yaw_deg),
        "fx": fx, "cx": cx, "gz_off": gz,
        "abs_median": float(np.median(np.abs(arr))),
        "abs_max": float(np.max(np.abs(arr))),
        "values": {k: float(v) for k, v in zip(keys, arr)},
        "status": int(result.status),
    }


def vp_profile(cal, samples: list[dict], vp_u: float,
               yaw_degrees) -> list[dict]:
    keys = _keys(cal)
    return [_fit_vp(cal, samples, keys, vp_u, float(y))
            for y in yaw_degrees]


def run(cal, fx_values=DEFAULT_FX, vp_u=DEFAULT_VP_U,
        yaw_degrees=(1.0, 1.44, 2.0)) -> dict:
    samples = load_samples(cal)
    if not samples:
        raise SystemExit("没有可用样本")
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "calibration_tool_sha256": _sha256(
            ROOT / "scripts" / "m5_camera_render_calibration.py"),
        "settings": {
            "fx_values": [float(v) for v in fx_values],
            "vp_u": float(vp_u),
            "yaw_degrees": [float(v) for v in yaw_degrees],
        },
        "n_samples": len(samples),
        "fixed_fx_profile": fixed_fx_profile(cal, samples, fx_values),
        "loso_fixed_fx": loso_fixed_fx(cal, samples, fx_values),
        "vp_constrained": vp_profile(cal, samples, vp_u, yaw_degrees),
        "notes": [
            "事后敏感性检查，不属于预注册判定；不改变 CALIBRATED 标签。",
            "固定 fx 剖面若在宽 fx 范围内残差都小，说明 fx/gz 不可识别。",
            "loso_fixed_fx 在训练站拟合 cx/gz，预测留出站；检验脊的可迁移性。",
            "消失点约束用既有诊断的 u≈275.5、ego-线夹角 1.44°；"
            "未重新测量 VP。",
            "只读现有 noon_clear 帧；不写池/采集/训练集。",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fx-values", nargs="+", type=float, default=list(DEFAULT_FX))
    ap.add_argument("--vp-u", type=float, default=DEFAULT_VP_U)
    ap.add_argument("--yaw-deg", nargs="+", type=float,
                    default=[1.0, 1.44, 2.0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    cal = _load_cal()
    out = cal._check_out_path(args.out)
    payload = run(cal, args.fx_values, args.vp_u, args.yaw_deg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "fixed_fx_profile": payload["fixed_fx_profile"],
        "vp_constrained": payload["vp_constrained"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
