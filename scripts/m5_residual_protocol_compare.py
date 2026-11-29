# -*- coding: utf-8 -*-
"""左线残差协议对照：像素门 vs 米制门（只读诊断，绝不写训练池）。

原预注册 ``T16_PROVING_CAPTURE_PREREG_20261105.md`` §3.3 冻结的是左线
像素残差：中位 ≤1 px、最大 ≤2 px。当前导出器实际按
``dmin * depth / fx`` 的米制折算值判定：中位 ≤0.080 m、最大 ≤0.160 m。
两者不等价。本工具对同一批采集源帧逐帧重算两种口径，回答：

- 只比较残差时，两种判据各有多少帧通过、分歧多少；
- 保持**其他门禁不变**，仅把残差判据替换成另一种，池的入池帧会怎样变化；
- 差异集中在哪些格、哪些帧、哪些深度。

结果写到 ``logs/m5_seg/proving_diagnostics/`` 下的独立 JSON；不读取也不
写 ``proving_pool``，不重导出，不修改阈值，不产生训练资格。这里得到的
任何数字都只是协议差异诊断，不能替代正式批准的协议修订。

用法::

    python scripts/m5_residual_protocol_compare.py --all
    python scripts/m5_residual_protocol_compare.py --site S1
    python scripts/m5_residual_protocol_compare.py --site S1 --cell dawn_clear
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
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))
import m5_proving_export as X  # noqa: E402

DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
MATRIX_SITES = ("S1", "S2", "S3", "P")
SCHEMA = "proving_residual_protocol_compare_v1"

#: 两种残差判据（只读副本；不修改导出器常量）。
PIXEL_MED_MAX = X.LEFT_RESIDUAL_MED_MAX_PX
PIXEL_MAX_MAX = X.LEFT_RESIDUAL_MAX_PX
METRIC_MED_MAX = X.LEFT_RESIDUAL_MED_MAX_M
METRIC_MAX_MAX = X.LEFT_RESIDUAL_MAX_M

CATEGORIES = ("both", "pixel_only", "metric_only", "neither", "unknown")
FULL_CATEGORIES = ("both_ok", "pixel_only_ok", "metric_only_ok", "neither_ok")


def matrix_cells() -> dict[str, tuple[str, ...]]:
    """预注册 40 格矩阵（S1/S2/S3 各 12 格 + P 4 个 holdout）。"""
    from scripts.m5_proving_capture import P_CELLS, TODS, WEATHERS

    full = tuple(f"{tod}_{weather}" for tod in TODS for weather in WEATHERS)
    return {site: (P_CELLS if site == "P" else full) for site in MATRIX_SITES}


def _json_safe(value):
    """把 numpy / 非有限浮点转成 JSON 可移植值（inf -> None）。"""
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


def _finite(value) -> bool:
    return value is not None and math.isfinite(float(value))


def exact_left_residual(rgb, cam, pos, heading, geom) -> dict:
    """按导出器同一循环重算左线残差，保留未舍入值。

    只复现 ``label_and_gate_frame`` 的左线残差段，不复制其他门禁；
    调用方会用导出器返回的舍入指标交叉核对，防止两处实现漂移。
    """
    height, width = rgb.shape[:2]
    paint = X.paint_mask(rgb)
    ys, xs = np.nonzero(paint)
    paint_pts = (np.column_stack([xs, ys]).astype(float)
                 if len(xs) else np.zeros((0, 2), float))
    fx = float(cam.fx)
    pos2 = np.asarray(pos, float)[:2]
    left_g = next(g for g in geom if g["role"] == "left")

    depths: list[float] = []
    res_px: list[float] = []
    res_m: list[float] = []
    hits = 0
    for pt in left_g["truth_points"]:
        world = np.asarray(pt["world"], float)
        depth = float(np.linalg.norm(world[:2] - pos2))
        if not (X.CHECK_MIN_M <= depth <= X.CHECK_MAX_M):
            continue
        u, v, ok = X._project(cam, pos, heading, [world])
        if not ok[0] or not np.isfinite(u[0]):
            continue
        uu, vv = float(u[0]), float(v[0])
        if not (0 <= uu < width and 0 <= vv < height):
            continue
        depths.append(depth)
        if not paint_pts.size:
            continue
        dmin = float(np.hypot(paint_pts[:, 0] - uu,
                              paint_pts[:, 1] - vv).min())
        res_px.append(dmin)
        res_m.append(dmin * depth / fx)
        if dmin <= X.RADIUS_PX:
            hits += 1

    n_points = len(depths)
    coverage = (hits / n_points) if n_points else 0.0
    return {
        "n_points": n_points,
        "n_residuals": len(res_px),
        "coverage": coverage,
        "med_px": float(np.median(res_px)) if res_px else float("inf"),
        "max_px": float(np.max(res_px)) if res_px else float("inf"),
        "med_m": float(np.median(res_m)) if res_m else float("inf"),
        "max_m": float(np.max(res_m)) if res_m else float("inf"),
        "depth_min_m": min(depths) if depths else None,
        "depth_max_m": max(depths) if depths else None,
    }


def _metric_checks(exact: dict, reported: dict) -> list[str]:
    """核对重算值与导出器舍入指标；任何漂移都让该格失败。"""
    specs = (
        ("left_coverage", "coverage", 3, 0.0006),
        ("left_residual_med_px", "med_px", 2, 0.006),
        ("left_residual_max_px", "max_px", 2, 0.006),
        ("left_residual_med_m", "med_m", 4, 0.00006),
        ("left_residual_max_m", "max_m", 4, 0.00006),
    )
    problems = []
    for reported_key, exact_key, digits, tol in specs:
        raw = exact[exact_key]
        got = reported.get(reported_key)
        if not _finite(raw):
            if _finite(got):
                problems.append(f"{reported_key}: exact=inf reported={got}")
            continue
        if not _finite(got):
            problems.append(f"{reported_key}: exact={raw} reported={got}")
            continue
        if abs(round(float(raw), digits) - float(got)) > tol:
            problems.append(
                f"{reported_key}: exact={raw!r} reported={got!r}")
    return problems


def classify_residual(med_px, max_px, med_m, max_m) -> dict:
    """只按残差判据分类；非有限值单列 unknown，不猜通过。"""
    if not all(_finite(v) for v in (med_px, max_px, med_m, max_m)):
        return {"category": "unknown", "pixel_pass": None,
                "metric_pass": None}
    pixel = float(med_px) <= PIXEL_MED_MAX and float(max_px) <= PIXEL_MAX_MAX
    metric = (float(med_m) <= METRIC_MED_MAX
              and float(max_m) <= METRIC_MAX_MAX)
    if pixel and metric:
        category = "both"
    elif pixel:
        category = "pixel_only"
    elif metric:
        category = "metric_only"
    else:
        category = "neither"
    return {"category": category, "pixel_pass": pixel,
            "metric_pass": metric}


def _residual_reason(reason: str) -> bool:
    return (reason.startswith("left_residual_med_m=")
            or reason.startswith("left_residual_max_m="))


def analyze_frame(rgb, cam, pos, heading, geom) -> dict:
    """单帧：重算两种残差，并用同一帧的导出器门结果做交叉核对。"""
    gate = X.label_and_gate_frame(rgb, cam, pos, heading, geom)
    exact = exact_left_residual(rgb, cam, pos, heading, geom)
    problems = _metric_checks(exact, gate["metrics"])
    if problems:
        raise ValueError("residual recompute mismatch: " + "; ".join(problems))

    cls = classify_residual(exact["med_px"], exact["max_px"],
                            exact["med_m"], exact["max_m"])
    coverage_pass = exact["coverage"] >= X.LEFT_COVERAGE_MIN
    other_reasons = [r for r in gate["reasons"] if not _residual_reason(r)]
    # 其他门保持不变，仅替换残差判据。
    pixel_ok = (not other_reasons) and bool(cls["pixel_pass"])
    metric_ok = (not other_reasons) and bool(cls["metric_pass"])
    # 当前代码的实际结果应当等于米制反事实；不等就是交叉核对失败。
    if bool(gate["ok"]) != bool(metric_ok):
        raise ValueError(
            f"gate/counterfactual mismatch: actual={gate['ok']} "
            f"metric={metric_ok}")
    if cls["pixel_pass"] is None:
        full_category = "neither_ok"
    elif pixel_ok and metric_ok:
        full_category = "both_ok"
    elif pixel_ok:
        full_category = "pixel_only_ok"
    elif metric_ok:
        full_category = "metric_only_ok"
    else:
        full_category = "neither_ok"

    return {
        "residual_category": cls["category"],
        "pixel_residual_pass": cls["pixel_pass"],
        "metric_residual_pass": cls["metric_pass"],
        "coverage_pass": bool(coverage_pass),
        "pixel_gate_ok": bool(pixel_ok),
        "metric_gate_ok": bool(metric_ok),
        "actual_gate_ok": bool(gate["ok"]),
        "full_gate_category": full_category,
        "full_gate_decision_changed": bool(pixel_ok) != bool(metric_ok),
        "other_gate_reasons": other_reasons,
        "gate_reasons": list(gate["reasons"]),
        "exact": exact,
        "reported_metrics": _json_safe(gate["metrics"]),
    }


def _empty_counts(keys: tuple[str, ...]) -> dict[str, int]:
    return {k: 0 for k in keys}


def summarize(records: list[dict]) -> dict:
    """逐帧记录 -> 残差分类与整门反事实计数。"""
    residual = Counter(r["residual_category"] for r in records)
    full = Counter(r["full_gate_category"] for r in records)
    changed = [r.get("file") for r in records
               if r.get("full_gate_decision_changed")]
    measurable = [r for r in records if r["residual_category"] != "unknown"]
    return {
        "n_frames": len(records),
        "n_measurable": len(measurable),
        "residual_only": {k: residual.get(k, 0) for k in CATEGORIES},
        "full_gate": {k: full.get(k, 0) for k in FULL_CATEGORIES},
        "actual_kept": sum(1 for r in records if r["actual_gate_ok"]),
        "pixel_counterfactual_kept": sum(1 for r in records
                                         if r["pixel_gate_ok"]),
        "metric_counterfactual_kept": sum(1 for r in records
                                          if r["metric_gate_ok"]),
        "full_gate_changed": len(changed),
        "changed_frames": changed,
    }


def _load_cell(site: str, cell: str):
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


def compare_cell(site: str, cell: str) -> dict:
    """一格：逐帧对照；单帧错误记录后继续，格级汇总包含 errors。"""
    loaded = _load_cell(site, cell)
    records: list[dict] = []
    errors: list[dict] = []
    for fp in loaded["frames"]:
        try:
            z = np.load(fp, allow_pickle=True)
            rgb = np.asarray(z["frame"], np.uint8)
            cam = z["cam"][0]
            pos = np.asarray(z["pos"], float)
            heading = float(z["heading"])
            rec = analyze_frame(rgb, cam, pos, heading, loaded["geom"])
            rec["file"] = fp.name
            records.append(rec)
        except Exception as exc:  # noqa: BLE001 - 诊断需记录而不掩盖
            errors.append({"file": fp.name,
                           "error": f"{type(exc).__name__}: {exc}"})
    summary = summarize(records)
    summary["errors"] = errors
    return {
        "site": site,
        "cell": cell,
        "frames_dir": str(loaded["frames_dir"]),
        "attempt": loaded["attempt"],
        "built_source": loaded["built_source"],
        "source_binding_status": loaded["source_binding_status"],
        "frame_manifest_reverification": loaded["frame_manifest_reverification"],
        "summary": summary,
        "frames": records,
    }


def aggregate(cells: list[dict]) -> dict:
    records = [rec for c in cells for rec in c.get("frames", [])]
    summary = summarize(records)
    summary["n_cells"] = len(cells)
    summary["cells_with_errors"] = sum(
        1 for c in cells if c.get("summary", {}).get("errors"))
    summary["errors"] = sum(
        len(c.get("summary", {}).get("errors", [])) for c in cells)
    summary["by_cell"] = {
        f"{c['site']}/{c['cell']}": c.get("summary", {})
        for c in cells
    }
    return summary


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def build_doc(cells: list[dict], targets: list[tuple[str, str]],
              *, complete: bool) -> dict:
    """构造诊断文档；运行中也可写出，崩溃后仍保留已完成格。"""
    summary = aggregate(cells)
    summary["cells_total"] = len(targets)
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "command": " ".join(sys.argv),
        "scope": "read_only_diagnostic_not_training_evidence",
        "pool_written": False,
        "complete": complete,
        "progress": {"done": len(cells), "total": len(targets)},
        "pixel_gate": {
            "med_px_max": PIXEL_MED_MAX,
            "max_px_max": PIXEL_MAX_MAX,
            "source": "T16_PROVING_CAPTURE_PREREG_20261105.md §3.3 / A1",
        },
        "metric_gate": {
            "med_m_max": METRIC_MED_MAX,
            "max_m_max": METRIC_MAX_MAX,
            "method": "pixel_distance_times_depth_over_fx",
            "source": "current m5_proving_export.py implementation",
            "replacement_approval": "unverified",
        },
        "method": (
            "recompute exact left residual from each source frame; hold all "
            "other gates fixed; cross-check against label_and_gate_frame"),
        "summary": summary,
        "cells": cells,
    }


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
            prefix="residual_protocol_compare_", suffix=".json",
            dir=str(DIAG_DIR))
        os.close(fd)
        out = Path(name)

    cells = []
    for index, (site, cell) in enumerate(targets, 1):
        print(f"[residual] {site}/{cell} ({index}/{len(targets)}) ...",
              flush=True)
        try:
            cells.append(compare_cell(site, cell))
        except Exception as exc:  # noqa: BLE001 - 记录格级失败并继续
            cells.append({"site": site, "cell": cell,
                          "summary": {"errors": [{
                              "file": None,
                              "error": f"{type(exc).__name__}: {exc}"}]},
                          "frames": []})
        out.write_text(
            json.dumps(_json_safe(build_doc(cells, targets, complete=False)),
                       ensure_ascii=False, indent=1),
            encoding="utf-8")
    summary = aggregate(cells)
    out.write_text(
        json.dumps(_json_safe(build_doc(cells, targets, complete=True)),
                   ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"[residual] -> {out}")
    for site, cell in targets:
        rec = next((c for c in cells if c["site"] == site and c["cell"] == cell), None)
        if rec is None:
            continue
        s = rec.get("summary", {})
        if s.get("errors"):
            print(f"  {site}/{cell}: ERROR {s['errors'][0]['error']}")
        else:
            print(f"  {site}/{cell}: residual={s['residual_only']} "
                  f"full_changed={s['full_gate_changed']} "
                  f"actual={s['actual_kept']} pixel={s['pixel_counterfactual_kept']}")
    print(f"[residual] totals: residual={summary['residual_only']} "
          f"full_changed={summary['full_gate_changed']} "
          f"actual={summary['actual_kept']} "
          f"pixel={summary['pixel_counterfactual_kept']} "
          f"errors={summary['errors']}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
