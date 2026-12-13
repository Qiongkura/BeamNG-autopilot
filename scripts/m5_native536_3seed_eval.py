"""Evaluate the deployed model and the three frozen native-536 seeds.

Default protocol: ``docs/T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md``
(AMEND 1).  ``--base-dir`` and ``--prereg-doc`` select another frozen round;
their defaults preserve the Round-1 invocation.

The seven checkpoints are the deployed weights plus ``best.pt`` and
``checkpoint_last.pt`` of seeds 42 / 1337 / 2026.  The **only promotion
candidates are the three ``checkpoint_last.pt`` files**; ``best.pt`` is
diagnostic.  All three lasts must pass criteria 1-3 and all three last pairs
must pass criterion 4.  Nothing is selected after seeing the result.

Primary-candidate C2 failures additionally produce read-only four-panel
overlays and deployed-minus-candidate BEV cell coordinates.  This evidence is
generated after the frozen verdict and never changes C1-C4.

The evaluator never reuses an output file: every invocation writes a new
``eval_<UTC timestamp>`` directory and records the full identity of its inputs.
Missing frames, NaNs, non-finite metrics, a changed dataset or a changed
reference file make the evaluation INCOMPLETE (exit 2), never a silent pass.

    .venv\\Scripts\\python.exe scripts\\m5_native536_3seed_eval.py
    .venv\\Scripts\\python.exe scripts\\m5_native536_3seed_eval.py --gate

Exit codes: 0 = measurement complete (and, with ``--gate``, promotion passes);
1 = measurement complete but ``--gate`` promotion fails; 2 = incomplete input
or measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import m5_native536_3seed_train as train_tool  # noqa: E402

BASE = ROOT / "logs" / "experiments" / "native536_3seed"
DEPLOYED = ROOT / "logs" / "m5_seg" / "seg_model" / "best.pt"
DEPLOYED_SHA = train_tool.DEPLOYED_SHA
SEEDS = train_tool.SEEDS

PREREG_REF = ROOT / "logs" / "experiments" / "shadow_fix" / "clean_retrain_prereg.json"
PREREG_REF_SHA = "24ee6584f8cdcf06e8af75a3e16e4210fdf2220d56f7ae0d4224256f2fecd6eb"
PREREG_DOC = ROOT / "docs" / "T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md"
RUNNER = ROOT / "scripts" / "m5_native536_3seed_train.py"
LANE_REF = (ROOT / "logs" / "experiments" / "shadow_fix"
            / "lane_ahead_deployed_repro.json")
LANE_REF_SHA = "d26f0a3bdb57795db87ccaba20172cb4039d6ac4651122c762ff5a5ba349bca6"
CLASS_REF = (ROOT / "logs" / "experiments" / "native536_retrain"
             / "eval" / "class_counts_deployed.json")
CLASS_REF_SHA = "49f61609533da019197e563df1790540954549037048fe9246e5d2a96ed38a32"
BANDS_REF = (ROOT / "logs" / "experiments" / "native536_retrain"
             / "eval" / "bands_series_deployed.json")
BANDS_REF_SHA = "0c043cec09805a0cfe2b9b66e814d0dfcd3ed2df9544209bd8c4265103b56abe"
HOLDOUT_JSON = ROOT / "logs" / "experiments" / "shadow_fix" / "audit_runs_holdout_west.json"
HOLDOUT_JSON_SHA = "1fde9b1274e02c344dde8318ae564d07156b380982ace3a81595511265dfe9b1"
P_FOLD = [ROOT / "logs/m5_seg/trainset_t16v2/holdout_p/P" / name
          for name in ("noon_clear", "night_clear")]
TRIP_FRAMES = ROOT / "logs" / "experiments" / "s51_x236_frames"
TRIP_TRACE = ROOT / "logs" / "stage16" / "s51_x236_frames_trace" / "track_trace.jsonl"
EXPECTED_TRIP_FRAMES = 69
EXPECTED_HOLDOUT_FRAMES = 30
EXPECTED_P_FRAMES = 13
C1_FRAMES = tuple(range(46, 69)) + (38, 40)
C2_FRAMES = tuple(i for i in range(46) if i not in (3, 38, 40))
C4_FRAMES = tuple(range(46, 69))
BAND_FRAMES = tuple(range(44, 69))
BAND_CELLS = 60
C2_MIN_CELLS = 36                 # 0.6 * 60
C2_MAX_DROP_CELLS = 3             # 3/60 = 0.05 exactly
C4_MAX_DIFF = 0.1
TOL = 1e-9

MATRIX_NUMERIC = ("line_iou", "line_precision", "line_recall",
                  "road_iou", "road_precision")
CLASS_NUMERIC = ("miou", "pixel_accuracy", "asphalt_precision",
                 "asphalt_recall", "background_called_asphalt")


class EvalIncomplete(RuntimeError):
    """The measurement cannot be trusted; this must never look like a pass."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_repo_path(path: Path) -> Path:
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def repo_relative(path: Path) -> str:
    try:
        return resolve_repo_path(path).relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise EvalIncomplete(f"path must be inside the repo: {path}") from exc


def write_json(path: Path, blob: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, path)


def require_file(path: Path, expected_sha: str | None = None) -> None:
    if not path.is_file():
        raise EvalIncomplete(f"missing required file: {path}")
    if expected_sha is not None and sha256_file(path) != expected_sha:
        raise EvalIncomplete(f"frozen file changed: {path}")


def source_identity(prereg_doc: Path = PREREG_DOC) -> dict:
    """Hashes of the prereg (JSON + doc) and both versioned entry points."""
    return {
        "prereg_sha256": sha256_file(PREREG_REF),
        "doc_prereg_sha256": sha256_file(prereg_doc),
        "runner_sha256": sha256_file(RUNNER),
        "evaluator_sha256": sha256_file(Path(__file__).resolve()),
    }


def models(base_dir: Path = BASE) -> dict[str, Path]:
    out = {"deployed": DEPLOYED}
    for seed in SEEDS:
        out[f"s{seed}_best"] = base_dir / f"seed{seed}" / "best.pt"
        out[f"s{seed}_last"] = base_dir / f"seed{seed}" / "checkpoint_last.pt"
    return out


def primary_models(base_dir: Path = BASE) -> dict[str, Path]:
    return {name: path for name, path in models(base_dir).items()
            if name.endswith("_last")}


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def cell_count(share: object) -> int:
    """Convert a 60-cell share to integer cells; reject non-grid values."""
    if not finite(share):
        raise EvalIncomplete(f"non-finite asphalt share: {share!r}")
    value = float(share) * BAND_CELLS
    cells = int(round(value))
    if abs(value - cells) > 1e-6:
        raise EvalIncomplete(
            f"asphalt share {share!r} is not a 1/{BAND_CELLS} grid value")
    if not 0 <= cells <= BAND_CELLS:
        raise EvalIncomplete(f"asphalt share out of range: {share!r}")
    return cells


def frame_map(rows: list[dict], expected: int, label: str) -> dict[int, dict]:
    if len(rows) != expected:
        raise EvalIncomplete(
            f"{label}: {len(rows)} rows, expected {expected}")
    out = {}
    for row in rows:
        try:
            index = int(row["frame"])
        except (KeyError, TypeError, ValueError) as exc:
            raise EvalIncomplete(f"{label}: bad frame row") from exc
        if index in out:
            raise EvalIncomplete(f"{label}: duplicate frame {index}")
        out[index] = row
    if set(out) != set(range(expected)):
        raise EvalIncomplete(f"{label}: frames are not exactly 0..{expected - 1}")
    return out


def criteria_c1(rows: list[dict]) -> dict:
    by_frame = frame_map(rows, EXPECTED_TRIP_FRAMES, "lane ahead")
    bad = {}
    for index in C1_FRAMES:
        cells = cell_count(by_frame[index].get("asphalt_share"))
        if cells < C2_MIN_CELLS:
            bad[index] = cells / BAND_CELLS
    values = [float(by_frame[i]["asphalt_share"]) for i in C1_FRAMES]
    return {"pass": not bad, "bad": bad,
            "min": min(values), "min_frame": min(C1_FRAMES,
                                                 key=lambda i: float(
                                                     by_frame[i]["asphalt_share"]))}


def criteria_c2(rows: list[dict], reference: list[dict]) -> dict:
    by_frame = frame_map(rows, EXPECTED_TRIP_FRAMES, "lane ahead candidate")
    ref = frame_map(reference, EXPECTED_TRIP_FRAMES, "lane ahead reference")
    bad = {}
    for index in C2_FRAMES:
        cells = cell_count(by_frame[index].get("asphalt_share"))
        ref_cells = cell_count(ref[index].get("asphalt_share"))
        reasons = []
        if cells < C2_MIN_CELLS:
            reasons.append("below 0.6")
        if cells <= ref_cells - C2_MAX_DROP_CELLS:
            reasons.append(f"drops {ref_cells - cells} cells vs deployed")
        if reasons:
            bad[index] = {"cells": cells, "deployed_cells": ref_cells,
                          "reason": "; ".join(reasons)}
    return {"pass": not bad, "bad": bad}


def _class_row(row: dict, name: str) -> dict:
    if not isinstance(row, dict):
        raise EvalIncomplete(f"{name}: missing class-count set")
    frames = row.get("frames")
    expected = (EXPECTED_HOLDOUT_FRAMES if name == "holdout_west_clean"
                else EXPECTED_P_FRAMES)
    if frames != expected:
        raise EvalIncomplete(
            f"{name}: class-count frames={frames}, expected {expected}")
    iou = row.get("iou_background_asphalt_line")
    if not isinstance(iou, list) or len(iou) != 3 or not all(map(finite, iou)):
        raise EvalIncomplete(f"{name}: invalid IoU triple")
    for key in CLASS_NUMERIC:
        if not finite(row.get(key)):
            raise EvalIncomplete(f"{name}: non-finite {key}")
    return row


def criteria_c3(counts: dict, reference: dict) -> dict:
    parts = {}
    ok = True
    for set_name in ("holdout_west_clean", "P_fold"):
        candidate = _class_row((counts.get("sets") or {}).get(set_name),
                               set_name)
        deployed = _class_row((reference.get("sets") or {}).get(set_name),
                              set_name)
        row = {}
        for index, label in enumerate(("background_iou", "asphalt_iou",
                                       "line_iou")):
            delta = candidate["iou_background_asphalt_line"][index] \
                - deployed["iou_background_asphalt_line"][index]
            row[label] = {"value": candidate[
                "iou_background_asphalt_line"][index],
                "delta": delta, "pass": delta >= -0.03 - TOL}
            ok &= row[label]["pass"]
        for key in ("miou", "asphalt_precision"):
            delta = candidate[key] - deployed[key]
            row[key] = {"value": candidate[key], "delta": delta,
                        "pass": delta >= -0.03 - TOL}
            ok &= row[key]["pass"]
        delta = candidate["background_called_asphalt"] \
            - deployed["background_called_asphalt"]
        row["background_called_asphalt"] = {
            "value": candidate["background_called_asphalt"],
            "delta": delta, "pass": delta <= 0.02 + TOL}
        ok &= row["background_called_asphalt"]["pass"]
        parts[set_name] = row
    return {"pass": ok, "sets": parts}


def trip_mean_46_68(rows: list[dict]) -> float:
    by_frame = frame_map(rows, EXPECTED_TRIP_FRAMES, "lane ahead")
    values = [float(by_frame[i]["asphalt_share"]) for i in C4_FRAMES]
    if not all(map(finite, values)):
        raise EvalIncomplete("trip 46-68 contains a non-finite share")
    return sum(values) / len(values)


def criteria_c4(lane_rows: dict[str, list[dict]]) -> dict:
    pairs = {}
    ok = True
    for index, seed_a in enumerate(SEEDS):
        for seed_b in SEEDS[index + 1:]:
            a = trip_mean_46_68(lane_rows[f"s{seed_a}_last"])
            b = trip_mean_46_68(lane_rows[f"s{seed_b}_last"])
            diff = abs(a - b)
            passed = diff <= C4_MAX_DIFF + TOL
            pairs[f"s{seed_a}_vs_s{seed_b}"] = {
                "mean_a": a, "mean_b": b, "abs_diff": diff,
                "pass": passed}
            ok &= passed
    return {"pass": ok, "pairs": pairs}


def promotion_verdict(criteria: dict) -> tuple[bool, list[str]]:
    failures = []
    for seed in SEEDS:
        name = f"s{seed}_last"
        for criterion in ("1", "2", "3"):
            if not criteria[name][criterion]["pass"]:
                failures.append(f"{name} C{criterion} FAIL")
    if not criteria["_c4"]["pass"]:
        for pair, row in criteria["_c4"]["pairs"].items():
            if not row["pass"]:
                failures.append(f"last C4 {pair} |diff|={row['abs_diff']:.6f}")
    return not failures, failures


def reference_lane() -> list[dict]:
    require_file(LANE_REF, LANE_REF_SHA)
    rows = json.loads(LANE_REF.read_text(encoding="utf-8"))
    frame_map(rows, EXPECTED_TRIP_FRAMES, "frozen lane reference")
    return rows


def reference_classes() -> dict:
    require_file(CLASS_REF, CLASS_REF_SHA)
    return json.loads(CLASS_REF.read_text(encoding="utf-8"))


def reference_bands() -> list[dict]:
    require_file(BANDS_REF, BANDS_REF_SHA)
    return json.loads(BANDS_REF.read_text(encoding="utf-8"))


def holdout_runs() -> list[Path]:
    require_file(HOLDOUT_JSON, HOLDOUT_JSON_SHA)
    runs = [ROOT / p for p in json.loads(
        HOLDOUT_JSON.read_text(encoding="utf-8"))]
    if len(runs) != 10:
        raise EvalIncomplete(f"holdout runs={len(runs)}, expected 10")
    return runs


def _compare_numeric(got: dict, ref: dict, keys, label: str,
                     tolerance: float = 1e-9) -> None:
    for key in keys:
        a, b = got.get(key), ref.get(key)
        if not finite(a) or not finite(b) or abs(float(a) - float(b)) > tolerance:
            raise EvalIncomplete(
                f"{label}: {key} {a!r} differs from reference {b!r}")


def verify_deployed_class_reference(fresh: dict) -> None:
    ref = reference_classes()
    for set_name in ("holdout_west_clean", "P_fold"):
        a = _class_row((fresh.get("sets") or {}).get(set_name), set_name)
        b = _class_row((ref.get("sets") or {}).get(set_name), set_name)
        if a.get("table_true_rows_predicted_columns") != \
                b.get("table_true_rows_predicted_columns"):
            raise EvalIncomplete(
                f"deployed class-count table changed on {set_name}")
        _compare_numeric(a, b, CLASS_NUMERIC,
                         f"deployed class-count {set_name}", tolerance=1e-9)


def verify_deployed_lane_reference(fresh: list[dict], ref: list[dict]) -> None:
    got = frame_map(fresh, EXPECTED_TRIP_FRAMES, "fresh deployed lane")
    frozen = frame_map(ref, EXPECTED_TRIP_FRAMES, "frozen deployed lane")
    for index in range(EXPECTED_TRIP_FRAMES):
        _compare_numeric({"v": got[index]["asphalt_share"]},
                         {"v": frozen[index]["asphalt_share"]}, ("v",),
                         f"deployed lane frame {index}")


def verify_deployed_band_reference(fresh: list[dict], ref: list[dict]) -> None:
    got = {int(row["frame"]): row for row in fresh}
    frozen = {int(row["frame"]): row for row in ref}
    if set(got) != set(BAND_FRAMES) or set(frozen) != set(BAND_FRAMES):
        raise EvalIncomplete("deployed band frames differ from 44..68")
    for index in BAND_FRAMES:
        for key in ("own", "right_half", "grass"):
            _compare_numeric({key: got[index].get(key)},
                             {key: frozen[index].get(key)}, (key,),
                             f"deployed band frame {index}", tolerance=1e-9)


def _run(argv: list[str], log: Path) -> None:
    res = subprocess.run([sys.executable] + argv, cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONUTF8": "1",
                              "PYTHONIOENCODING": "utf-8"})
    log.write_text(res.stdout + "\n--- stderr ---\n" + res.stderr,
                   encoding="utf-8")
    if res.returncode != 0:
        raise EvalIncomplete(f"{argv[0]} exited {res.returncode}; see {log}")


def _matrix_env(paths: dict[str, Path], tag: str, out_dir: Path) -> dict:
    model_args = [part for name, path in paths.items()
                  for part in ("--model", f"{name}={path}")]
    out = out_dir / f"matrix_{tag}.json"
    _run([str(SCRIPTS / "m5_seg_eval_matrix.py")] + model_args
         + ["--runs"] + [str(p) for p in holdout_runs()]
         + ["--dev-runs"] + [str(p) for p in P_FOLD]
         + ["--json", str(out)], out_dir / f"matrix_{tag}.log")
    return json.loads(out.read_text(encoding="utf-8"))


def validate_matrix(matrix: dict, names: list[str]) -> dict:
    frozen = matrix.get("frozen") or {}
    dev = matrix.get("dev") or {}
    if set(frozen) != set(names) or set(dev) != set(names):
        raise EvalIncomplete("matrix model set differs from the seven models")
    for name in names:
        for label, row, expected in (
                ("frozen", frozen[name], EXPECTED_HOLDOUT_FRAMES),
                ("dev", dev[name], EXPECTED_P_FRAMES)):
            if not isinstance(row, dict) or row.get("error"):
                raise EvalIncomplete(f"matrix {label} {name}: {row}")
            if row.get("n_frames") != expected:
                raise EvalIncomplete(
                    f"matrix {label} {name}: n_frames={row.get('n_frames')}, "
                    f"expected {expected}")
            for key in MATRIX_NUMERIC:
                if not finite(row.get(key)):
                    raise EvalIncomplete(
                        f"matrix {label} {name}: non-finite {key}")
            for key in ("inference_ms_p50", "inference_ms_p95"):
                if not finite(row.get(key)) or float(row[key]) <= 0:
                    raise EvalIncomplete(
                        f"matrix {label} {name}: invalid {key}")
    return {"frozen": frozen, "dev": dev}


def class_counts_for(seg, runs: list[Path]) -> dict:
    table = np.zeros((3, 3), dtype=np.int64)
    files = [f for directory in runs
             for f in sorted(Path(directory).glob("frame_*.npz"))]
    if not files:
        raise EvalIncomplete("class-count input has no frames")
    for path in files:
        with np.load(path) as data:
            colour = np.asarray(data["colour"])
            label = np.asarray(data["label"])
        known = label != 255
        road, line = seg.predict(colour)
        pred = np.zeros(label.shape, dtype=np.uint8)
        pred[line] = 2
        pred[road] = 1
        for true_class in range(3):
            for pred_class in range(3):
                table[true_class, pred_class] += int(
                    ((label == true_class) & (pred == pred_class) & known).sum())
    iou = []
    for cls in range(3):
        denominator = (table[cls, :].sum() + table[:, cls].sum()
                       - table[cls, cls])
        iou.append(float(table[cls, cls] / denominator)
                   if denominator else 0.0)
    called = table[:, 1].sum()
    really = table[1, :].sum()
    out = {
        "frames": len(files),
        "table_true_rows_predicted_columns": table.tolist(),
        "iou_background_asphalt_line": iou,
        "miou": float(np.mean(iou)),
        "pixel_accuracy": float(np.trace(table) / max(1, table.sum())),
        "asphalt_precision": float(table[1, 1] / called) if called else 0.0,
        "asphalt_recall": float(table[1, 1] / really) if really else 0.0,
        "background_called_asphalt": (
            float(table[0, 1] / table[0, :].sum())
            if table[0, :].sum() else 0.0),
    }
    for key in CLASS_NUMERIC:
        if not finite(out[key]):
            raise EvalIncomplete(f"class counts produced non-finite {key}")
    return out


def band_ahead(grid) -> np.ndarray:
    fwd = grid.extent - (np.arange(grid.n_rows) + 0.5) * grid.res
    lat = grid.extent - (np.arange(grid.n_cols) + 0.5) * grid.res
    return ((fwd[:, None] >= 5.0) & (fwd[:, None] < 10.0)
            & (np.abs(lat)[None, :] <= 1.5))


def band_measure(seg, frame, cam, pos, heading) -> dict:
    from beamng_autopilot.occupancy import (OccupancyGrid,
                                            project_road_mask_to_grid)
    from beamng_autopilot.vision.segmentation import strip_soil_from_road
    probs = seg.probability_maps_small(frame)
    road = strip_soil_from_road(probs.argmax(axis=0) == 1, frame)
    grid = OccupancyGrid(n_rows=60, n_cols=60, res=0.5, origin=tuple(pos[:2]),
                         heading=heading)
    project_road_mask_to_grid(grid, road, cam, pos, heading, step=4,
                              ground_z=float(pos[2]) - 0.17)
    forward = grid.extent - (np.arange(grid.n_rows) + 0.5) * grid.res
    lateral = grid.extent - (np.arange(grid.n_cols) + 0.5) * grid.res
    ahead = (forward[:, None] >= 5.0) & (forward[:, None] < 10.0)
    out = {}
    for name, low, high in (("own", -1.5, 1.5),
                            ("right_half", -3.0, -1.5),
                            ("grass", -6.0, -3.5)):
        band = ahead & (lateral[None, :] >= low) & (lateral[None, :] < high)
        out[name] = round(float((grid.drivable[band] > 0).mean()), 4)
        if not finite(out[name]):
            raise EvalIncomplete(f"band {name} is non-finite")
    return out


def trip_metrics(seg) -> list[dict]:
    if not TRIP_TRACE.is_file():
        raise EvalIncomplete(f"missing trip trace: {TRIP_TRACE}")
    trace = [json.loads(line) for line in
             TRIP_TRACE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(trace) != EXPECTED_TRIP_FRAMES:
        raise EvalIncomplete(
            f"trip trace has {len(trace)} rows, expected {EXPECTED_TRIP_FRAMES}")
    rows = []
    for index in range(EXPECTED_TRIP_FRAMES):
        path = TRIP_FRAMES / f"frame_d{index + 1:05d}.npz"
        if not path.is_file():
            raise EvalIncomplete(f"missing trip frame: {path}")
        with np.load(path, allow_pickle=True) as data:
            frame = np.asarray(data["frame"], dtype=np.uint8)
            pos = np.asarray(data["pos"], dtype=float)
            heading = float(data["heading"])
            cam = data["cam"][0]
        rows.append({"frame": index, "x": float(pos[0]),
                     "speed": float(trace[index]["ego_speed"]),
                     "asphalt_share": _lane_share(seg, frame, cam, pos,
                                                  heading)})
    return rows


def _lane_share(seg, frame, cam, pos, heading) -> float:
    from beamng_autopilot.occupancy import (OccupancyGrid,
                                            project_road_mask_to_grid)
    from beamng_autopilot.vision.segmentation import strip_soil_from_road
    probs = seg.probability_maps_small(frame)
    road = strip_soil_from_road(probs.argmax(axis=0) == 1, frame)
    grid = OccupancyGrid(n_rows=60, n_cols=60, res=0.5, origin=tuple(pos[:2]),
                         heading=heading)
    project_road_mask_to_grid(grid, road, cam, pos, heading, step=4,
                              ground_z=float(pos[2]) - 0.17)
    band = band_ahead(grid)
    share = float((grid.drivable[band] > 0).mean())
    cell_count(share)
    return share


def band_frame_path(index: int) -> Path:
    """Frozen band diagnostics number frames 1-based: frame 56 -> d00056.

    This differs from ``lane_ahead.py``'s 0-based row index (frame 0 ->
    d00001) and is exactly how ``bands_series_deployed.json`` was made.
    """
    return TRIP_FRAMES / f"frame_d{index:05d}.npz"


def bands_for(seg) -> list[dict]:
    rows = []
    for index in BAND_FRAMES:
        path = band_frame_path(index)
        if not path.is_file():
            raise EvalIncomplete(f"missing band frame: {path}")
        with np.load(path, allow_pickle=True) as data:
            frame = np.asarray(data["frame"], dtype=np.uint8)
            pos = np.asarray(data["pos"], dtype=float)
            heading = float(data["heading"])
            cam = data["cam"][0]
        rows.append({"frame": index,
                     **band_measure(seg, frame, cam, pos, heading)})
    return rows


def trip_frame_path(index: int) -> Path:
    """C2/lane_ahead uses 0-based rows: frame 15 -> frame_d00016.npz."""
    return TRIP_FRAMES / f"frame_d{index + 1:05d}.npz"


def load_trip_frame(index: int) -> dict:
    path = trip_frame_path(index)
    if not path.is_file():
        raise EvalIncomplete(f"missing C2 evidence frame: {path}")
    with np.load(path, allow_pickle=True) as data:
        return {"frame": np.asarray(data["frame"], dtype=np.uint8),
                "pos": np.asarray(data["pos"], dtype=float),
                "heading": float(data["heading"]), "cam": data["cam"][0],
                "filename": path.name}


def road_grid_evidence(seg, sample: dict):
    """Read-only copy of the C2 projection, retaining image and BEV masks."""
    from beamng_autopilot.occupancy import (OccupancyGrid,
                                            project_road_mask_to_grid)
    from beamng_autopilot.vision.segmentation import strip_soil_from_road
    frame, pos = sample["frame"], sample["pos"]
    probs = seg.probability_maps_small(frame)
    road = strip_soil_from_road(probs.argmax(axis=0) == 1, frame)
    grid = OccupancyGrid(n_rows=60, n_cols=60, res=0.5, origin=tuple(pos[:2]),
                         heading=sample["heading"])
    project_road_mask_to_grid(grid, road, sample["cam"], pos,
                              sample["heading"], step=4,
                              ground_z=float(pos[2]) - 0.17)
    return road, grid


def missing_band_cells(deployed_grid, candidate_grid) -> list[dict]:
    """Cells supported by deployed but absent in the candidate's C2 band."""
    if deployed_grid.drivable.shape != candidate_grid.drivable.shape:
        raise EvalIncomplete("C2 evidence grids have different shapes")
    grid = candidate_grid
    missing = (band_ahead(grid) & (deployed_grid.drivable > 0)
               & (candidate_grid.drivable <= 0))
    forward = grid.extent - (np.arange(grid.n_rows) + 0.5) * grid.res
    lateral = grid.extent - (np.arange(grid.n_cols) + 0.5) * grid.res
    return [{"row": int(row), "col": int(col),
             "fwd": round(float(forward[row]), 3),
             "lat": round(float(lateral[col]), 3)}
            for row, col in zip(*np.nonzero(missing))]


def write_c2_overlay(path: Path, frame: np.ndarray,
                     deployed_mask: np.ndarray,
                     candidate_mask: np.ndarray) -> None:
    """Write original / deployed / candidate / dep-minus-candidate panels."""
    import cv2
    height, width = frame.shape[:2]

    def enlarged(mask):
        return cv2.resize(np.asarray(mask, dtype=np.uint8), (width, height),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    def tinted(mask, colour):
        out = frame.copy()
        mask = enlarged(mask)
        out[mask] = np.clip(out[mask].astype(float) * 0.35
                            + np.asarray(colour) * 0.65, 0, 255).astype(np.uint8)
        return out

    deployed = enlarged(deployed_mask)
    candidate = enlarged(candidate_mask)
    panels = [frame.copy(), tinted(deployed_mask, (40, 140, 255)),
              tinted(candidate_mask, (40, 220, 60)), frame.copy()]
    difference = deployed & ~candidate
    panels[3][difference] = (235, 35, 35)
    labels = ("original", "deployed class-1 road",
              "candidate class-1 road", "red = deployed=1 candidate=0")
    for panel, label in zip(panels, labels):
        cv2.rectangle(panel, (0, 0), (width, 28), (0, 0, 0), thickness=-1)
        cv2.putText(panel, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, cv2.LINE_AA)
    canvas = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok = cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    except cv2.error as exc:
        raise EvalIncomplete(f"cannot render C2 overlay {path}: {exc}") from exc
    if not ok:
        raise EvalIncomplete(f"cannot write C2 overlay: {path}")


def c2_failure_evidence(criteria: dict, out_dir: Path,
                        base_dir: Path = BASE) -> dict:
    """Export visual/coordinate evidence for primary C2 failures only."""
    jobs = {name: sorted(int(index) for index in criteria[name]["2"]["bad"])
            for name in primary_models(base_dir)}
    jobs = {name: indices for name, indices in jobs.items() if indices}
    if not jobs:
        return {}
    from beamng_autopilot.vision.segmentation import Segmenter
    indices = sorted({index for rows in jobs.values() for index in rows})
    samples = {index: load_trip_frame(index) for index in indices}
    deployed_seg = Segmenter(model_path=str(DEPLOYED))
    deployed = {index: road_grid_evidence(deployed_seg, samples[index])
                for index in indices}
    del deployed_seg
    report = {}
    for name, rows in jobs.items():
        seg = Segmenter(model_path=str(models(base_dir)[name]))
        records = []
        for index in rows:
            candidate_mask, candidate_grid = road_grid_evidence(
                seg, samples[index])
            deployed_mask, deployed_grid = deployed[index]
            band = band_ahead(candidate_grid)
            candidate_cells = int((candidate_grid.drivable[band] > 0).sum())
            deployed_cells = int((deployed_grid.drivable[band] > 0).sum())
            verdict = criteria[name]["2"]["bad"][index]
            if candidate_cells != verdict["cells"] or \
                    deployed_cells != verdict["deployed_cells"]:
                raise EvalIncomplete(
                    f"C2 evidence projection differs at {name} frame {index}")
            missing = missing_band_cells(deployed_grid, candidate_grid)
            overlay = out_dir / "c2_fail_overlays" / f"{name}_f{index}.png"
            write_c2_overlay(overlay, samples[index]["frame"],
                             deployed_mask, candidate_mask)
            records.append({"frame": index,
                            "frame_npz": samples[index]["filename"],
                            "cells": candidate_cells,
                            "deployed_cells": deployed_cells,
                            "reason": verdict["reason"],
                            "missing_vs_deployed_count": len(missing),
                            "missing_vs_deployed_cells": missing,
                            "overlay": overlay.relative_to(out_dir).as_posix()})
            print(f"[eval] C2 evidence {name} f{index}: "
                  f"{len(missing)} missing cells", flush=True)
        report[name] = records
        del seg
    return report


def check_training_summary(paths: dict[str, Path], base_dir: Path = BASE,
                           prereg_doc: Path = PREREG_DOC) -> dict:
    path = base_dir / "run_summary.json"
    if not path.is_file():
        raise EvalIncomplete(f"missing training summary: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("input_manifest", {}).get("combined_sha256") != \
            train_tool.COMBINED_SHA:
        raise EvalIncomplete("training summary input manifest differs")
    if summary.get("protocol") != repo_relative(prereg_doc):
        raise EvalIncomplete("training summary protocol differs from --prereg-doc")
    recorded_doc_sha = summary.get("prereg_doc_sha256")
    current_doc_sha = sha256_file(prereg_doc)
    if recorded_doc_sha is None and resolve_repo_path(prereg_doc) != \
            resolve_repo_path(PREREG_DOC):
        raise EvalIncomplete("non-default protocol lacks prereg_doc_sha256")
    if recorded_doc_sha is not None and recorded_doc_sha != current_doc_sha:
        raise EvalIncomplete("training summary prereg document SHA256 differs")
    for seed in SEEDS:
        record = (summary.get("seeds") or {}).get(f"seed{seed}") or {}
        if record.get("errors"):
            raise EvalIncomplete(f"seed{seed} training summary has errors")
        if record.get("last_sha256") != sha256_file(
                paths[f"s{seed}_last"]):
            raise EvalIncomplete(f"seed{seed} last checkpoint changed after "
                                 f"training")
        if int(record.get("steps_done") or 0) != train_tool.EXPECTED_STEPS:
            raise EvalIncomplete(f"seed{seed} steps_done is not 12000")
        if record.get("stopped_by") != "epochs":
            raise EvalIncomplete(f"seed{seed} did not stop by epochs")
    return summary


def check_quiet_environment() -> None:
    """Refuse to measure latency while known CPU-heavy work is running."""
    try:
        import psutil
    except ImportError as exc:
        raise EvalIncomplete("psutil is required for the quiet check") from exc
    markers = ("pytest", "m5_train_seg.py", "m5_seg_eval_matrix.py",
               "m5_native536_3seed_train.py", "m5_native536_round2_explore.py",
               "train_road_perception.py", "eval_cross_domain.py")
    busy = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.pid == os.getpid():
                continue
            cmd = " ".join(proc.info.get("cmdline") or [])
            name = proc.info.get("name") or ""
            low = (name + " " + cmd).lower()
            if any(marker in low for marker in markers) \
                    or "beamng.tech" in low or "beamng.drive" in low:
                busy.append(f"{proc.pid}:{name}")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if busy:
        raise EvalIncomplete("quiet check failed; busy processes: "
                             + ", ".join(busy))


def evaluate(out_dir: Path, base_dir: Path = BASE,
             prereg_doc: Path = PREREG_DOC) -> dict:
    out_dir = resolve_repo_path(out_dir)
    base_dir = resolve_repo_path(base_dir)
    prereg_doc = resolve_repo_path(prereg_doc)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise EvalIncomplete(f"{out_dir} already holds files")
    require_file(PREREG_REF, PREREG_REF_SHA)
    require_file(prereg_doc)
    if sha256_file(DEPLOYED) != DEPLOYED_SHA:
        raise EvalIncomplete("deployed weights SHA256 changed")
    check_quiet_environment()
    train, val = train_tool.curate_dirs()
    manifest = train_tool.build_input_manifest(train, val)
    errors = train_tool.verify_input_manifest(manifest)
    identity = train_tool.verify_dataset_identity(train, val)
    errors += identity["errors"]
    if errors:
        raise EvalIncomplete("input identity failed: " + "; ".join(errors))
    paths = models(base_dir)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise EvalIncomplete(f"missing checkpoints: {missing}")
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    training_summary = check_training_summary(paths, base_dir, prereg_doc)
    ref_lane = reference_lane()
    ref_classes = reference_classes()
    ref_bands = reference_bands()
    out_dir.mkdir(parents=True, exist_ok=True)
    identity_blob = {
        "protocol": repo_relative(prereg_doc),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_id": train_tool.DATASET_ID,
        "input_manifest": {
            "train_sha256": manifest["train"]["sha256"],
            "val_sha256": manifest["val"]["sha256"],
            "combined_sha256": manifest["combined_sha256"]},
        "model_sha256": hashes,
        "trainer_sha256": sha256_file(
            ROOT / "scripts/m5_train_seg.py"),
        "training_summary_sha256": sha256_file(
            base_dir / "run_summary.json"),
        "lane_reference_sha256": sha256_file(LANE_REF),
        "class_reference_sha256": sha256_file(CLASS_REF),
        "band_reference_sha256": sha256_file(BANDS_REF),
        "holdout_list_sha256": sha256_file(HOLDOUT_JSON),
        "argv": sys.argv,
    }
    identity_blob.update(source_identity(prereg_doc))
    write_json(out_dir / "run_identity.json", identity_blob)

    m1 = _matrix_env(paths, "run1", out_dir)
    m2 = _matrix_env(paths, "run2", out_dir)
    mm1 = validate_matrix(m1, list(paths))
    mm2 = validate_matrix(m2, list(paths))
    for name in paths:
        for part in ("frozen", "dev"):
            _compare_numeric(mm1[part][name], mm2[part][name],
                             MATRIX_NUMERIC,
                             f"matrix repeat {part} {name}", tolerance=1e-9)

    from beamng_autopilot.vision.segmentation import Segmenter
    lanes, counts, bands = {}, {}, {}
    for name, path in paths.items():
        print(f"[eval] {name}: loading {path}", flush=True)
        seg = Segmenter(model_path=str(path))
        lanes[name] = trip_metrics(seg)
        all_counts: dict[str, dict] = {}
        for set_name, set_runs, expected in (
                ("holdout_west_clean", holdout_runs(), EXPECTED_HOLDOUT_FRAMES),
                ("P_fold", P_FOLD, EXPECTED_P_FRAMES)):
            rows = class_counts_for(seg, set_runs)
            if rows["frames"] != expected:
                raise EvalIncomplete(
                    f"{name} {set_name}: {rows['frames']} frames, expected "
                    f"{expected}")
            all_counts[set_name] = rows
        counts[name] = {"model": str(path), "model_sha256": hashes[name],
                        "sets": all_counts}
        bands[name] = bands_for(seg)
        write_json(out_dir / f"metrics_{name}.json",
                   {"lane_ahead": lanes[name], "class_counts": counts[name],
                    "bands": bands[name]})
        print(f"[eval] {name}: lane/class/band done", flush=True)

    verify_deployed_lane_reference(lanes["deployed"], ref_lane)
    verify_deployed_class_reference(counts["deployed"])
    verify_deployed_band_reference(bands["deployed"], ref_bands)

    criteria: dict[str, dict] = {}
    for name in paths:
        criteria[name] = {
            "1": criteria_c1(lanes[name]),
            "2": criteria_c2(lanes[name], ref_lane),
            "3": criteria_c3(counts[name], counts["deployed"]),
            "trip_mean_46_68": trip_mean_46_68(lanes[name]),
            "trip_min_46_68": min(
                float(row["asphalt_share"])
                for row in frame_map(lanes[name], EXPECTED_TRIP_FRAMES,
                                     "lane ahead").values()
                if row["frame"] in C4_FRAMES),
        }
    criteria["_c4"] = criteria_c4(lanes)
    promotion, failures = promotion_verdict(criteria)
    if sha256_file(DEPLOYED) != DEPLOYED_SHA:
        raise EvalIncomplete("deployed weights SHA256 changed during eval")
    c2_evidence = c2_failure_evidence(criteria, out_dir, base_dir)
    report = {
        "evaluation_completed": True,
        "promotion_pass": promotion,
        "promotion_failures": failures,
        "primary_models": sorted(primary_models(base_dir)),
        "dataset_id": train_tool.DATASET_ID,
        "model_sha256": hashes,
        "matrix": {
            name: {
                "frozen": {key: mm1["frozen"][name].get(key)
                           for key in ("n_frames", *MATRIX_NUMERIC)},
                "dev": {key: mm1["dev"][name].get(key)
                        for key in ("n_frames", *MATRIX_NUMERIC)},
                "latency_ms": {
                    "p50": min(float(mm1["frozen"][name]["inference_ms_p50"]),
                               float(mm2["frozen"][name]["inference_ms_p50"])),
                    "p95": min(float(mm1["frozen"][name]["inference_ms_p95"]),
                               float(mm2["frozen"][name]["inference_ms_p95"])),
                },
            } for name in paths},
        "criteria": criteria,
        "c2_fail_evidence": c2_evidence,
        "lane_ahead": lanes,
        "class_counts": counts,
        "bands": bands,
        "training": {
            "last_sha256": {f"s{seed}": training_summary["seeds"][
                f"seed{seed}"]["last_sha256"] for seed in SEEDS},
        },
    }
    write_json(out_dir / "summary.json", report)
    (out_dir / "summary.md").write_text(render_markdown(report),
                                        encoding="utf-8")
    return report


def _fmt(value: object) -> str:
    if not finite(value):
        return "UNKNOWN"
    return f"{float(value):.4f}"


def render_markdown(report: dict) -> str:
    lines = [
        "# native536 three-seed evaluation",
        "",
        f"- evaluation_completed: **{report['evaluation_completed']}**",
        f"- promotion_pass: **{report['promotion_pass']}**",
        f"- dataset_id: `{report['dataset_id']}`",
        "",
        "| model | trip 46-68 mean | min | C1 | C2 | C3 | "
        "holdout line IoU | P line IoU | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in report["model_sha256"]:
        c = report["criteria"][name]
        m = report["matrix"][name]
        lines.append(
            f"| {name} | {_fmt(c['trip_mean_46_68'])} | "
            f"{_fmt(c['trip_min_46_68'])} | "
            f"{'PASS' if c['1']['pass'] else 'FAIL'} | "
            f"{'PASS' if c['2']['pass'] else 'FAIL'} | "
            f"{'PASS' if c['3']['pass'] else 'FAIL'} | "
            f"{_fmt(m['frozen']['line_iou'])} | "
            f"{_fmt(m['dev']['line_iou'])} | "
            f"{m['latency_ms']['p50']:.2f} | {m['latency_ms']['p95']:.2f} |")
    lines += ["", "## Criterion 4 (checkpoint_last only)", ""]
    for pair, row in report["criteria"]["_c4"]["pairs"].items():
        lines.append(f"- {pair}: |diff|={row['abs_diff']:.6f} -> "
                     f"{'PASS' if row['pass'] else 'FAIL'}")
    lines += ["", "## Promotion failures", ""]
    if report["promotion_failures"]:
        lines += [f"- {item}" for item in report["promotion_failures"]]
    else:
        lines.append("- none")
    lines += ["", "## C2 failure evidence (primary candidates only)", ""]
    evidence = report.get("c2_fail_evidence") or {}
    if not evidence:
        lines.append("- no primary C2 failures; no overlays required")
    for name, records in evidence.items():
        for row in records:
            coords = [(cell["fwd"], cell["lat"])
                      for cell in row["missing_vs_deployed_cells"]]
            lines.append(
                f"- {name} f{row['frame']} ({row['frame_npz']}): "
                f"{row['cells']}/{row['deployed_cells']} cells; "
                f"missing vs deployed={row['missing_vs_deployed_count']}; "
                f"coords={coords}; overlay=`{row['overlay']}`")
    lines += ["", "## f56 / right shoulder-grass diagnostic (frames 44-68)", "",
              "| model | own median | right_half median | grass max | "
              "f56 own | f56 right_half | f56 grass |",
              "|---|---|---|---|---|---|---|"]
    for name, rows in report["bands"].items():
        own = sorted(row["own"] for row in rows)
        right = sorted(row["right_half"] for row in rows)
        grass = max(row["grass"] for row in rows)
        median = (own[len(own) // 2] if len(own) % 2
                  else (own[len(own) // 2 - 1] + own[len(own) // 2]) / 2)
        rmedian = (right[len(right) // 2] if len(right) % 2
                   else (right[len(right) // 2 - 1]
                         + right[len(right) // 2]) / 2)
        frame56 = next(row for row in rows if row["frame"] == 56)
        lines.append(f"| {name} | {median:.4f} | {rmedian:.4f} | "
                     f"{grass:.4f} | {frame56['own']:.4f} | "
                     f"{frame56['right_half']:.4f} | "
                     f"{frame56['grass']:.4f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--base-dir", type=Path, default=BASE,
                    help="directory containing the three seed outputs")
    ap.add_argument("--prereg-doc", type=Path, default=PREREG_DOC,
                    help="versioned protocol for this evaluation")
    ap.add_argument("--gate", action="store_true",
                    help="return 1 when the measurement is complete but the "
                         "three last checkpoints do not pass C1-C4")
    args = ap.parse_args(argv)
    stamp = time.strftime("eval_%Y%m%d_%H%M%S", time.localtime())
    base_dir = resolve_repo_path(args.base_dir)
    out_dir = args.out_dir or (base_dir / stamp)
    try:
        report = evaluate(out_dir, base_dir, args.prereg_doc)
    except EvalIncomplete as exc:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "summary.json", {
            "evaluation_completed": False,
            "promotion_pass": False,
            "error": str(exc),
        })
        print(f"[eval] INCOMPLETE: {exc}", file=sys.stderr)
        return 2
    print(render_markdown(report), flush=True)
    print(f"[eval] written {out_dir / 'summary.json'}", flush=True)
    if args.gate and not report["promotion_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
