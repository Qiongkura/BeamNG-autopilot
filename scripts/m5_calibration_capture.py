# -*- coding: utf-8 -*-
"""独立物理标定 live 采集编排（Stage 1；预注册见
``docs/T16_CALIBRATION_LIVE_PREREG_20261112.md``）。

复用 ``m5_proving_capture`` 的引擎空检查、独立 attempt 目录、帧清单
核对、环境读回与按记录 PID 清理；只把探针参数换成
``--calibration-capture``（同一姿态抓 front_main / front_narrow /
front_fisheye）。产物只写 ``logs/m5_seg/calibration_live/``，不写
proving_capture / proving_pool / 训练集。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CAL_DIR = ROOT / "logs" / "m5_seg" / "calibration_live"
SITE = "S1"
CELL = "noon_clear"
DEFAULT_ROLES = ("front_main", "front_narrow", "front_fisheye")
DEFAULT_STATIONS = (10.0, 14.0, 18.0, 26.0)
DEFAULT_LATERALS = (-2.0, 0.0, 2.0)
DEFAULT_YAWS = (-6.0, 0.0, 6.0)
TOD = "12:00"
MODEL = "logs/m5_seg/seg_model_v28_sslA/best.pt"


def _load_capture_module():
    path = ROOT / "scripts" / "m5_proving_capture.py"
    spec = importlib.util.spec_from_file_location("m5_proving_capture_cal", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _csv(values) -> str:
    return ",".join(f"{float(v):g}" for v in values)


def capture_cmd(out: Path, *, roles, stations, laterals, yaws,
                frames_per_pose: int, settle_s: float,
                site: str = SITE,
                target: dict | None = None) -> list[str]:
    cap = _load_capture_module()
    if site not in cap.SITES:
        raise ValueError(f"unknown calibration site: {site}")
    scene = cap.SITES_DIR / f"{site}.json"
    if not scene.is_file():
        # 站点 JSON 是采集输入，不是证据；缺失时按现有生成器重建。
        cap.build_sites()
    cmd = [
        sys.executable, str(ROOT / "scripts" / "m5_pairing_probe.py"),
        "--map", "gridmap_v2", "--scene", str(scene),
        "--scene-type", "proving_lane",
        "--line-convention", "right_lane",
        "--edge-margin-m", "0.8",
        "--mat-white", "line_yellow_double",
        "--mat-yellow", "line_yellow_double",
        "--mat-pave", "m_road_asphalt_rough_01",
        "--mat-gravel", "m_dirt_road_gravels",
        "--model", MODEL,
        "--frames", "240",
        "--calibration-capture",
        "--calibration-stations=" + _csv(stations),
        "--calibration-laterals=" + _csv(laterals),
        "--calibration-yaws=" + _csv(yaws),
        "--calibration-roles=" + ",".join(roles),
        "--calibration-frames-per-pose", str(int(frames_per_pose)),
        "--calibration-settle-s", f"{float(settle_s):g}",
        "--tod", TOD,
        "--out", str(out),
    ]
    if target:
        cmd += [
            "--calibration-target",
            "--calibration-target-kind", str(target.get("kind") or "vehicle"),
            "--calibration-target-asset",
            str(target.get("asset") or "modular_01_blue"),
            "--calibration-target-station", f"{float(target['station_m']):g}",
            "--calibration-target-lateral", f"{float(target['lateral_m']):g}",
            "--calibration-target-yaw", f"{float(target.get('yaw_deg', 0.0)):g}",
            "--calibration-target-model", str(target.get("model") or "pickup"),
            "--calibration-target-color", str(target.get("color") or "Blue"),
        ]
        if str(target.get("kind")) == "panel":
            from m5_vertical_target import PANEL_ASSETS
            spec = PANEL_ASSETS.get(str(target.get("asset") or "")) or {}
            mats = spec.get("materials_vfs_path")
            if mats:
                cmd += [
                    "--calibration-target-materials", str(mats),
                    "--calibration-target-material",
                    str(spec.get("blue_material") or ""),
                ]
    return cmd


def capture(*, site: str = SITE, roles=DEFAULT_ROLES,
            stations=DEFAULT_STATIONS,
            laterals=DEFAULT_LATERALS, yaws=DEFAULT_YAWS,
            frames_per_pose: int = 2, settle_s: float = 0.6,
            timeout_s: float = 1200.0,
            target: dict | None = None) -> int:
    cap = _load_capture_module()
    if site not in cap.SITES:
        raise ValueError(f"unknown calibration site: {site}")
    if not cap._CAPTURE_ENABLED:
        raise RuntimeError("BLOCKED: 采集门禁未启用")
    if not cap._engine_ready():
        print("[FAIL] engine state unknown before attempt; refusing", flush=True)
        return 1
    pre_pids = cap._game_pids()
    if pre_pids is None:
        print("[FAIL] engine enumeration unknown before attempt; refusing",
              flush=True)
        return 1
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    attempt = cap.create_attempt_dir(CAL_DIR)
    from beamng_autopilot import config
    from m5_vertical_target import ensure_local_mod
    local_mod = {"required": False}
    target_asset = str((target or {}).get("asset") or "")
    if target and str(target.get("kind")) == "panel" and target_asset:
        try:
            local_mod = ensure_local_mod(target_asset, config.runtime_user())
        except (OSError, ValueError, KeyError) as exc:
            cap._write_attempt_result(attempt, {
                "schema": "calibration_attempt_result_v1",
                "status": "UNKNOWN",
                "reasons": [f"local_mod:{type(exc).__name__}: {exc}"],
                "target": target,
                "local_mod": {"required": True, "staged": False},
            })
            print(f"[FAIL] local mod staging failed: {exc}", flush=True)
            return 1
    cap.write_attempt_manifest(attempt, {
        "schema": "calibration_attempt_v1",
        "site": site, "cell": CELL, "tod": TOD,
        "roles": list(roles),
        "stations_m": [float(v) for v in stations],
        "laterals_m": [float(v) for v in laterals],
        "yaws_deg": [float(v) for v in yaws],
        "frames_per_pose": int(frames_per_pose),
        "settle_s": float(settle_s),
        "target": target,
        "local_mod": local_mod,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                        time.gmtime()),
    })
    out = attempt / "probe.json"
    print(f"[calibration] site={site} roles={roles} poses="
          f"{len(stations) + len(laterals) * len(yaws) - 1} "
          f"attempt={attempt.name}", flush=True)
    cmd = capture_cmd(out, roles=roles, stations=stations,
                      laterals=laterals, yaws=yaws,
                      frames_per_pose=frames_per_pose,
                      settle_s=settle_s, site=site, target=target)
    rc, timed_out = cap.run_probe_attempt(
        cmd, attempt / "probe.log", timeout_s=timeout_s)

    report = {}
    if out.exists():
        try:
            report = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
    engine_pid = report.get("engine_pid")
    cal = report.get("calibration") or {}
    materials_load = (report.get("calibration_target_materials")
                      or {"required": False})
    declared = cal.get("files") or []
    frames_dir = out.with_suffix(".frames")
    fver = cap.verify_frame_manifest(frames_dir, declared)
    frame_count = int(fver.get("declared_count") or 0) if fver["valid"] \
        else int(fver.get("actual_count") or 0)

    cleanup_ok = None
    if engine_pid:
        cleanup_ok = cap._kill_pid_tree(int(engine_pid))
    sweep_ok = cap._engine_diff_cleanup(pre_pids)
    engine_gone = cap.wait_engine_gone()
    ownership_verified = engine_gone is True and (
        cleanup_ok is True or sweep_ok is True)
    env = report.get("environment") or {}
    result = cap.assess_capture_result(
        returncode=rc, timed_out=timed_out, frame_count=frame_count,
        environment=env, ownership_verified=ownership_verified,
        minimum_frames=20)
    expected = (len(cal.get("poses") or []) * len(cal.get("roles") or roles)
                * int(frames_per_pose))
    if expected and int(cal.get("saved") or 0) < expected:
        result["reasons"].append(
            f"incomplete_calibration_frames:{cal.get('saved')}/{expected}")
        result["status"] = "INCOMPLETE"
    if not fver["valid"]:
        result["reasons"].extend(f"frame_manifest:{e}"
                                 for e in fver["errors"][:8])
        result["status"] = "INCOMPLETE"
    if not declared:
        result["reasons"].append("no_calibration_manifest")
        result["status"] = "INCOMPLETE"
    if materials_load.get("required") and str(
            materials_load.get("response")) != "ok":
        result["reasons"].append(
            "target_materials:" + str(materials_load.get("response")
                                      or materials_load.get("error")))
        result["status"] = "UNKNOWN"

    cap._write_attempt_result(attempt, {
        "schema": "calibration_attempt_result_v1",
        "status": result["status"],
        "reasons": result["reasons"],
        "probe": {"returncode": rc, "timed_out": timed_out},
        "environment": env,
        "frame_verification": {"valid": fver["valid"],
                               "declared": fver.get("declared_count") or 0,
                               "actual": fver.get("actual_count") or 0,
                               "errors": fver["errors"][:8]},
        "frame_count": frame_count,
        "calibration": {
            "saved": cal.get("saved"),
            "poses": cal.get("poses"),
            "roles": cal.get("roles"),
            "frames_per_pose": cal.get("frames_per_pose"),
            "target": cal.get("target"),
        },
        "local_mod": local_mod,
        "target_materials": materials_load,
        "engine_pid": engine_pid,
        "engine_cleanup_ok": cleanup_ok,
        "engine_sweep_ok": sweep_ok,
        "engine_gone": engine_gone,
        "ownership_verified": ownership_verified,
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         time.gmtime()),
    })
    print(json.dumps({
        "attempt": str(attempt),
        "status": result["status"],
        "reasons": result["reasons"],
        "frames": frame_count,
        "engine_gone": engine_gone,
        "ownership_verified": ownership_verified,
    }, ensure_ascii=False, indent=1), flush=True)
    return 0 if result["status"] == "EVIDENCE_READY" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", required=True,
                    help="执行一次标定采集")
    ap.add_argument("--site", default=SITE,
                    help="站点（S1/S2/S3/P；Stage 2 跨站点用）")
    ap.add_argument("--roles", nargs="+", default=list(DEFAULT_ROLES))
    ap.add_argument("--stations", nargs="+", type=float,
                    default=list(DEFAULT_STATIONS))
    ap.add_argument("--laterals", nargs="+", type=float,
                    default=list(DEFAULT_LATERALS))
    ap.add_argument("--yaws", nargs="+", type=float, default=list(DEFAULT_YAWS))
    ap.add_argument("--frames-per-pose", type=int, default=2)
    ap.add_argument("--settle-s", type=float, default=0.6)
    ap.add_argument("--timeout-s", type=float, default=1200.0)
    ap.add_argument("--target", action="store_true",
                    help="Stage 3：生成标定目标并逐帧记录 bbox")
    ap.add_argument("--target-kind", default="vehicle",
                    choices=("vehicle", "panel"),
                    help="目标类型：车辆或静态蓝色靶面")
    ap.add_argument("--target-asset", default="modular_01_blue",
                    help="静态靶面资产名（Stage 3b）")
    ap.add_argument("--target-station", type=float, default=35.0)
    ap.add_argument("--target-lateral", type=float, default=0.0)
    ap.add_argument("--target-yaw", type=float, default=0.0,
                    help="静态靶面相对站点方向的额外 yaw（Stage 3d 用 -90）")
    ap.add_argument("--target-model", default="pickup")
    ap.add_argument("--target-color", default="Blue")
    args = ap.parse_args()
    target = ({
        "id": "cal_target", "kind": str(args.target_kind),
        "station_m": float(args.target_station),
        "lateral_m": float(args.target_lateral),
        "yaw_deg": float(args.target_yaw),
        "model": str(args.target_model), "color": str(args.target_color),
        "asset": str(args.target_asset),
    } if args.target else None)
    return capture(site=args.site, roles=tuple(args.roles),
                   stations=tuple(args.stations),
                   laterals=tuple(args.laterals), yaws=tuple(args.yaws),
                   frames_per_pose=args.frames_per_pose,
                   settle_s=args.settle_s, timeout_s=args.timeout_s,
                   target=target)


if __name__ == "__main__":
    raise SystemExit(main())
