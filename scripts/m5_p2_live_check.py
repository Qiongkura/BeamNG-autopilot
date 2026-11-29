# -*- coding: utf-8 -*-
"""P2 live 复核编排：S-5 指令/实际航向，右线对象分离对照。

预注册：
- ``docs/T16_P2_LIVE_S5_PREREG_20261112.md``
- ``docs/T16_P2_LIVE_RIGHTLINE_PREREG_20261112.md``

只读分析 + live 编排；不写 ``proving_capture`` / ``proving_pool``，
不重导出，不改默认门禁/阈值/模型。

用法::

    python scripts/m5_p2_live_check.py --mode s5 --dry-run
    python scripts/m5_p2_live_check.py --mode s5
    python scripts/m5_p2_live_check.py --mode rightline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m5_proving_capture as C  # noqa: E402
import m5_proving_diag_a1 as A1  # noqa: E402

DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
S5_OUT_DIR = DIAG_DIR / "p2_live_s5_20261112"
RIGHTLINE_OUT_DIR = DIAG_DIR / "p2_live_rightline_20261112"
SCHEMA_S5 = "proving_p2_live_s5_v1"
SCHEMA_RIGHTLINE = "proving_p2_live_rightline_v1"

STATION_INDEX = 24
STATION_M = 28.0
COMMAND_SEED = 20261106
COMMAND_LAT_JITTER = 0.25
COMMAND_YAW_JITTER = 2.0
COMMAND_DELTA_MAX_DEG = 0.15
S_TOL_M = 0.05
LAT_TOL_M = 0.26
FRAMES_PER_CELL = 27

S5_CELLS = (
    ("S1", "dawn_fog"), ("S1", "noon_fog"),
    ("S1", "dusk_clear"), ("S1", "night_fog"),
    ("S2", "noon_clear"), ("S2", "noon_rain"),
    ("S2", "dusk_rain"), ("S2", "dusk_fog"),
    ("S2", "night_clear"),
    ("S3", "noon_clear"), ("S3", "noon_fog"),
    ("S3", "dusk_fog"), ("S3", "night_rain"),
    ("S3", "night_fog"),
)

RIGHTLINE_ARMS = (
    ("B", "proving_lane", "left+right"),
    ("L", "proving_lane_left", "left_only"),
    ("R", "proving_lane_right", "right_only"),
)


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


def command_at(index: int) -> dict:
    """复算冻结采集序列第 ``index`` 站的指令 lat/dyaw。

    与 ``m5_pairing_probe.kinematic_capture`` 完全相同的抽取顺序：
    每站先 lat、再 dyaw，种子 20261106。测试钉住第 25 站的值。
    """
    if not isinstance(index, int) or index < 0:
        raise ValueError("index must be a non-negative int")
    rng = np.random.default_rng(COMMAND_SEED)
    lat = dyaw = None
    for _ in range(index + 1):
        lat = float(rng.uniform(-COMMAND_LAT_JITTER, COMMAND_LAT_JITTER))
        dyaw = float(rng.uniform(-COMMAND_YAW_JITTER, COMMAND_YAW_JITTER))
    return {"lat_m": lat, "dyaw_deg": dyaw}


def _scene_cmd(site: str, cell: str, out: Path, scene_type: str) -> list[str]:
    cmd = C.capture_cmd(site, cell, out, frames=60)
    at = cmd.index("--scene-type")
    cmd[at + 1] = scene_type
    return cmd


def _guard_out(path: Path) -> Path:
    resolved = path.resolve()
    for root in (C.CAP_DIR, ROOT / "logs" / "m5_seg" / "proving_pool"):
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        raise SystemExit(f"诊断输出不得写入证据/池目录: {resolved}")
    return resolved


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _preflight() -> set[int]:
    """必须明确读到空的 BeamNG 进程集合；未知/占用都拒绝启动。"""
    if not C._engine_ready():
        raise RuntimeError("engine state not proven empty before attempt")
    pids = C._game_pids()
    if pids is None or pids:
        raise RuntimeError(f"engine preflight failed: {pids!r}")
    return set()


def _cleanup_after(probe: dict, pre_pids: set[int]) -> dict:
    engine_pid = probe.get("engine_pid")
    cleanup_ok = (C._kill_pid_tree(int(engine_pid))
                  if engine_pid is not None else None)
    sweep_ok = C._engine_diff_cleanup(pre_pids)
    gone = C.wait_engine_gone()
    return {
        "engine_pid": engine_pid,
        "engine_cleanup_ok": cleanup_ok,
        "engine_sweep_ok": sweep_ok,
        "engine_gone": gone,
        "ownership_verified": bool(
            gone is True and (cleanup_ok is True or sweep_ok is True)),
    }


def run_live(site: str, cell: str, out_dir: Path, scene_type: str,
             *, timeout_s: float) -> dict:
    out_dir = _guard_out(out_dir)
    if out_dir.exists():
        raise SystemExit(f"拒绝覆盖已有诊断目录: {out_dir}")
    out_dir.mkdir(parents=True)
    out = out_dir / "probe.json"
    pre_pids = _preflight()
    cmd = _scene_cmd(site, cell, out, scene_type)
    log = out_dir / "probe.log"
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    rc, timed_out = C.run_probe_attempt(cmd, log, timeout_s=timeout_s)
    probe = {}
    if out.is_file():
        try:
            probe = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            probe = {}
    cleanup = _cleanup_after(probe, pre_pids)
    frames_dir = out.with_suffix(".frames")
    kin = probe.get("kinematic") or {}
    fver = C.verify_frame_manifest(frames_dir, kin.get("files") or [])
    env = probe.get("environment") or {}
    valid = (not timed_out and rc == 0 and fver["valid"]
             and env.get("valid") is True
             and cleanup["ownership_verified"] is True)
    return {
        "site": site, "cell": cell, "scene_type": scene_type,
        "out_dir": str(out_dir), "command": cmd,
        "started_at": started, "returncode": rc, "timed_out": timed_out,
        "environment": env, "frame_verification": fver,
        "cleanup": cleanup, "valid": bool(valid),
        "frames_dir": str(frames_dir),
    }


def _load_frames(frames_dir: Path) -> list[dict]:
    recs = []
    for fp in sorted(Path(frames_dir).glob("frame_*.npz")):
        with np.load(fp, allow_pickle=True) as z:
            recs.append({
                "file": fp.name,
                "pos": np.asarray(z["pos"], float).tolist(),
                "heading": float(z["heading"]),
            })
    return recs


def analyze_s5_frames(frames_dir: Path, site: str) -> list[dict]:
    scene = C.SITES[site]
    mid = np.asarray(scene["mid"], float)[:2]
    d = np.asarray(scene["dir"], float)[:2]
    d = d / np.linalg.norm(d)
    left = np.array([-d[1], d[0]])
    yaw0 = math.degrees(math.atan2(float(d[1]), float(d[0])))
    out = []
    for i, rec in enumerate(_load_frames(frames_dir)):
        pos = np.asarray(rec["pos"], float)
        rel = pos[:2] - mid
        cmd = command_at(i)
        dyaw = (math.degrees(rec["heading"]) - yaw0 + 180.0) % 360.0 - 180.0
        out.append({
            "file": rec["file"], "index": i,
            "s_m": float(rel @ d), "lat_m": float(rel @ left),
            "actual_dyaw_deg": dyaw,
            "commanded_lat_m": cmd["lat_m"],
            "commanded_dyaw_deg": cmd["dyaw_deg"],
            "delta_cmd_deg": dyaw - cmd["dyaw_deg"],
        })
    return out


def _s5_status(rec: dict) -> dict:
    problems = []
    if not rec["valid"]:
        problems.append("attempt_invalid")
    fver = rec.get("frame_verification") or {}
    if int(fver.get("declared_count") or 0) != FRAMES_PER_CELL:
        problems.append(f"declared_frames={fver.get('declared_count')}")
    frames = rec.get("frames") or []
    if len(frames) != FRAMES_PER_CELL:
        problems.append(f"frames={len(frames)}")
    if problems:
        return {"status": "UNKNOWN", "problems": problems}
    target = frames[STATION_INDEX]
    if target["file"] != "frame_00024.npz":
        return {"status": "UNKNOWN",
                "problems": [f"frame24_name={target['file']}"]}
    pos_problems = []
    if abs(target["s_m"] - STATION_M) > S_TOL_M:
        pos_problems.append(f"s={target['s_m']:.4f}")
    if abs(target["lat_m"] - target["commanded_lat_m"]) > LAT_TOL_M:
        pos_problems.append(f"lat={target['lat_m']:.4f}")
    if pos_problems:
        return {"status": "UNKNOWN", "problems": pos_problems,
                "target": target}
    if abs(target["delta_cmd_deg"]) > COMMAND_DELTA_MAX_DEG:
        return {"status": "COMMAND_DRIFT_EXCEEDED",
                "problems": [f"delta_cmd={target['delta_cmd_deg']:.4f}deg"],
                "target": target}
    return {"status": "COMMAND_CONSISTENT", "problems": [], "target": target}


def run_s5(*, dry_run: bool, timeout_s: float, out_path: Path,
           cells: tuple[tuple[str, str], ...] | None = None,
           tag: str | None = None) -> int:
    targets = cells or S5_CELLS
    out_path = _guard_out(out_path)
    cells_done = []
    for index, (site, cell) in enumerate(targets, 1):
        suffix = f"_{tag}" if tag else ""
        out_dir = S5_OUT_DIR / f"{site}_{cell}{suffix}"
        print(f"[s5] {index}/{len(targets)} {site}/{cell} -> {out_dir}",
              flush=True)
        if dry_run:
            continue
        try:
            rec = run_live(site, cell, out_dir, "proving_lane",
                           timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001 - 记录并停止整批
            rec = {"site": site, "cell": cell, "scene_type": "proving_lane",
                   "valid": False,
                   "error": f"{type(exc).__name__}: {exc}"}
        if rec.get("frames_dir"):
            try:
                rec["frames"] = analyze_s5_frames(
                    Path(rec["frames_dir"]), site)
            except Exception as exc:  # noqa: BLE001
                rec["frame_analysis_error"] = (
                    f"{type(exc).__name__}: {exc}")
                rec["frames"] = []
        rec["s5"] = _s5_status(rec) if rec.get("frames") is not None else {
            "status": "UNKNOWN", "problems": ["no_frames"]}
        cells_done.append(rec)
        print(f"  -> {rec['s5']['status']} "
              f"{(rec['s5'].get('target') or {}).get('delta_cmd_deg')}",
              flush=True)
        doc = {
            "schema": SCHEMA_S5,
            "prereg": "docs/T16_P2_LIVE_S5_PREREG_20261112.md",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(),
            "scope": "live_read_only_no_pool_write",
            "complete": False,
            "cells": cells_done,
        }
        _write(out_path, doc)
        if not rec.get("cleanup", {}).get("ownership_verified"):
            print("[s5] cleanup/ownership failure: stopping batch", flush=True)
            break
    summary = {}
    for rec in cells_done:
        key = (rec.get("s5") or {}).get("status", "UNKNOWN")
        summary[key] = summary.get(key, 0) + 1
    doc = {
        "schema": SCHEMA_S5,
        "prereg": "docs/T16_P2_LIVE_S5_PREREG_20261112.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "scope": "live_read_only_no_pool_write",
        "complete": bool(not dry_run and len(cells_done) == len(targets)),
        "target": {"station_index": STATION_INDEX,
                   "station_m": STATION_M,
                   **command_at(STATION_INDEX)},
        "summary": summary, "cells": cells_done,
    }
    _write(out_path, doc)
    print(f"[s5] -> {out_path} summary={summary}", flush=True)
    if dry_run:
        return 0
    return 0 if doc["complete"] else 2


def _rightline_tags(baseline: dict, left_only: dict,
                    right_only: dict) -> dict:
    tags, reasons = [], []
    for name, arm in (("B", baseline), ("L", left_only), ("R", right_only)):
        if not arm.get("valid"):
            tags.append(f"{name}_INVALID")
    b_scan = (baseline.get("scan") or {}).get("right") or {}
    b_off = b_scan.get("offset_median_m")
    if not tags and (b_off is None or float(b_off) > -0.50):
        tags.append("BASELINE_NOT_REPRODUCED")
        reasons.append(f"baseline_right_offset={b_off}")
    if not tags:
        l_scan = (left_only.get("scan") or {}).get("left") or {}
        l_off = l_scan.get("offset_median_m")
        l_phantom = (((left_only.get("phantom") or {}).get("right")
                      or {}).get("coverage"))
        if (l_off is not None and abs(float(l_off)) <= 0.10
                and l_phantom is not None and float(l_phantom) <= 0.05):
            tags.append("LEFT_ONLY_ZERO_AND_RIGHT_ABSENT")
        else:
            tags.append("LEFT_ONLY_ANOMALY")
            reasons.append(f"left_only_offset={l_off} "
                           f"right_phantom={l_phantom}")
        r_scan = (right_only.get("scan") or {}).get("right") or {}
        r_off = r_scan.get("offset_median_m")
        r_left_phantom = (((right_only.get("phantom") or {}).get("left")
                           or {}).get("coverage"))
        if r_left_phantom is not None and float(r_left_phantom) > 0.05:
            tags.append("RIGHT_ONLY_LEFT_PRESENT")
            reasons.append(f"right_only_left_phantom={r_left_phantom}")
        if r_off is not None and abs(float(r_off)) <= 0.10:
            tags.append("RIGHT_ONLY_ZERO")
        elif r_off is not None and float(r_off) <= -0.50:
            tags.append("RIGHT_ONLY_INTRINSIC")
        else:
            tags.append("RIGHT_ONLY_INTERMEDIATE")
            reasons.append(f"right_only_offset={r_off}")
        if ("LEFT_ONLY_ZERO_AND_RIGHT_ABSENT" in tags
                and "RIGHT_ONLY_ZERO" in tags):
            tags.append("TWO_LINE_INTERACTION_SUPPORTED")
        elif ("LEFT_ONLY_ZERO_AND_RIGHT_ABSENT" in tags
              and "RIGHT_ONLY_INTRINSIC" in tags):
            tags.append("TWO_LINE_INTERACTION_REFUTED")
        else:
            tags.append("INCONCLUSIVE")
    return {"tags": tags, "reasons": reasons,
            "baseline_right_offset_m": b_off}


def _analyze_rightline_arm(rec: dict, baseline_built: Path | None) -> dict:
    out = dict(rec)
    if not rec.get("valid"):
        return out
    frames_dir = Path(rec["frames_dir"])
    built_path = frames_dir.parent / "probe.built.json"
    built_doc = json.loads(built_path.read_text(encoding="utf-8"))
    out["built"] = str(built_path)
    out["scan"] = A1.analyze_frames(
        frames_dir, built_doc, "scan", None, "right", max_frames=40)["scan"]
    if baseline_built is not None:
        base_doc = json.loads(baseline_built.read_text(encoding="utf-8"))
        out["phantom"] = {}
        for role in ("left", "right"):
            ph = A1.analyze_frames(
                frames_dir, built_doc, "phantom", base_doc, role,
                max_frames=40)["phantom"]
            out["phantom"][role] = ph
    return out


def run_rightline(*, dry_run: bool, timeout_s: float,
                  out_path: Path) -> int:
    out_path = _guard_out(out_path)
    arms = {}
    site, cell = "S1", "noon_clear"
    for index, (name, scene_type, desc) in enumerate(RIGHTLINE_ARMS, 1):
        out_dir = RIGHTLINE_OUT_DIR / name
        print(f"[rightline] {index}/{len(RIGHTLINE_ARMS)} {name} "
              f"({desc}) -> {out_dir}", flush=True)
        if dry_run:
            continue
        try:
            rec = run_live(site, cell, out_dir, scene_type,
                           timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001
            rec = {"site": site, "cell": cell, "scene_type": scene_type,
                   "valid": False,
                   "error": f"{type(exc).__name__}: {exc}"}
        arms[name] = rec
        doc = {
            "schema": SCHEMA_RIGHTLINE,
            "prereg": "docs/T16_P2_LIVE_RIGHTLINE_PREREG_20261112.md",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(),
            "scope": "live_read_only_no_pool_write",
            "complete": False, "arms": arms,
        }
        _write(out_path, doc)
        if not rec.get("valid") or not rec.get("cleanup", {}).get(
                "ownership_verified"):
            print("[rightline] invalid/cleanup failure: stopping batch",
                  flush=True)
            break
    baseline_built = None
    if arms.get("B", {}).get("frames_dir"):
        baseline_built = (Path(arms["B"]["frames_dir"]).parent
                          / "probe.built.json")
    analyzed = {}
    for name in ("B", "L", "R"):
        if name in arms:
            try:
                analyzed[name] = _analyze_rightline_arm(
                    arms[name], baseline_built if name != "B" else None)
            except Exception as exc:  # noqa: BLE001
                analyzed[name] = dict(arms[name])
                analyzed[name]["analysis_error"] = (
                    f"{type(exc).__name__}: {exc}")
    tags = (_rightline_tags(analyzed.get("B", {}), analyzed.get("L", {}),
                            analyzed.get("R", {}))
            if len(analyzed) == 3 else {"tags": ["INCOMPLETE"]})
    doc = {
        "schema": SCHEMA_RIGHTLINE,
        "prereg": "docs/T16_P2_LIVE_RIGHTLINE_PREREG_20261112.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "scope": "live_read_only_no_pool_write",
        "complete": bool(not dry_run and len(analyzed) == 3
                         and all(a.get("valid") for a in analyzed.values())),
        "site": site, "cell": cell,
        "arms": analyzed, "interpretation": tags,
    }
    _write(out_path, doc)
    print(f"[rightline] -> {out_path} tags={tags.get('tags')}", flush=True)
    return 0 if doc["complete"] else 2


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(doc), ensure_ascii=False, indent=1),
                    encoding="utf-8")


def _parse_cells(text: str | None) -> tuple[tuple[str, str], ...] | None:
    if not text:
        return None
    wanted = []
    for part in text.split(","):
        site, _, cell = part.strip().partition(":")
        pair = (site, cell)
        if pair not in S5_CELLS:
            raise SystemExit(f"不在 S-5 预注册格内: {part!r}")
        wanted.append(pair)
    if len(set(wanted)) != len(wanted):
        raise SystemExit("--cells 有重复格")
    return tuple(wanted)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("s5", "rightline"), required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cells", default=None,
                    help="S-5 子集，如 S1:night_fog,S3:noon_fog")
    ap.add_argument("--tag", default=None,
                    help="子集重试的输出目录后缀，如 retry1")
    args = ap.parse_args()
    if args.mode == "s5":
        out = Path(args.out) if args.out else (
            DIAG_DIR / "p2_live_s5_20261112_v1.json")
        return run_s5(dry_run=args.dry_run, timeout_s=args.timeout,
                      out_path=out, cells=_parse_cells(args.cells),
                      tag=args.tag)
    if args.cells or args.tag:
        raise SystemExit("--cells/--tag 只用于 --mode s5")
    out = Path(args.out) if args.out else (
        DIAG_DIR / "p2_live_rightline_20261112_v1.json")
    return run_rightline(dry_run=args.dry_run, timeout_s=args.timeout,
                         out_path=out)


if __name__ == "__main__":
    raise SystemExit(main())
