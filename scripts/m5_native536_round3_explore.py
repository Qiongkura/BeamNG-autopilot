"""Round-3 single-seed lowlight exploration (diagnostic only).

Protocol: ``docs/T16_NATIVE536_ROUND3_LOWLIGHT_PREREG_20261215.md``.

This is NOT a promotion run.  It trains exactly one diagnostic checkpoint in
an isolated directory (seed 2026, frozen 2558-frame pool, control-arm
parameters plus ``--aug-lowlight``) and evaluates it read-only against the
deployed model and the frozen Round-2 ``s2026_last`` checkpoint.  It never
writes deployed weights, never changes C1-C4, and never enters the Round-2
three-seed matrix.

The primary Round-3 question is whether lowlight augmentation removes the
``P_fold/night_clear`` dark-background -> asphalt spike that failed C3 for
Round-2 seed 2026, while keeping C1, P_noon, holdout_west_clean and the f56
shoulder/grass diagnostic at least as good as their frozen baselines.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402
import m5_native536_3seed_train as train_tool  # noqa: E402
import m5_native536_round1_diagnostics as diag  # noqa: E402
import m5_native536_round2_diagnostics as r2d  # noqa: E402

DEFAULT_OUT = ROOT / "logs" / "experiments" / "native536_round3_explore"
DEFAULT_PREREG = (
    ROOT / "docs" / "T16_NATIVE536_ROUND3_LOWLIGHT_PREREG_20261215.md")
RUN_NAME = "seed2026_lowlight"
SEED = 2026
WHITE_LINE_AUG = 0.0
EXPECTED_TRAINER_SHA = (
    "3a0f6a5ddddeac67d33f778afaff5cccacbb85a53e3d0d6d37038c9e2165e4cc")
EXPECTED_INIT_SHA = (
    "cec09dacbc238edfd6a01c7a276675203231d5fb4555145e73a89a4679b88dd2")
ROUND2_S2026_LAST = (
    ROOT / "logs" / "experiments" / "native536_round2_3seed"
    / "seed2026" / "checkpoint_last.pt")
ROUND2_S2026_SHA = (
    "020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e")
NIGHT_BG_ASPHALT_MAX = 0.08
F56_OWN_MIN = 1.0
F56_RIGHT_HALF_MIN = 1.0
F56_GRASS_MAX = 0.14
F56_GRASS_SERIES_MAX = 0.18


# ---------------------------------------------------------------------------
# Protocol and training provenance
# ---------------------------------------------------------------------------

def lowlight_models(explore_ckpt: Path) -> dict[str, Path]:
    """Fixed comparison set: deployed, Round-2 s2026_last, Round-3 explore."""
    return {"deployed": ev.DEPLOYED,
            "s2026_last": ROUND2_S2026_LAST,
            "explore": Path(explore_ckpt)}


def _argv(train: list[Path], val: list[Path], out_dir: Path) -> list[str]:
    return (train_tool._common_argv(train, val)
            + ["--white-line-aug", repr(WHITE_LINE_AUG),
               "--aug-lowlight", "--seed", str(SEED), "--out", str(out_dir)])


def verify_lowlight_checkpoint(ckpt: dict, *, final: bool = True) -> list[str]:
    """Check the fields that make this a Round-3 lowlight checkpoint."""
    args = ckpt.get("train_args") or {}
    errors = []
    if args.get("seed") != SEED:
        errors.append(f"seed={args.get('seed')!r}, expected {SEED!r}")
    if args.get("aug_lowlight") is not True:
        errors.append(f"aug_lowlight={args.get('aug_lowlight')!r}, "
                      "expected True")
    if args.get("white_line_aug") != WHITE_LINE_AUG:
        errors.append(f"white_line_aug={args.get('white_line_aug')!r}, "
                      f"expected {WHITE_LINE_AUG!r}")
    if args.get("aug_dappled_shadow") is not True:
        errors.append(f"aug_dappled_shadow={args.get('aug_dappled_shadow')!r}, "
                      "expected True")
    if args.get("line_weight") != 2.0:
        errors.append(f"line_weight={args.get('line_weight')!r}, expected 2.0")
    if args.get("paint_source") != "engine_verified":
        errors.append(f"paint_source={args.get('paint_source')!r}, "
                      "expected 'engine_verified'")
    if final:
        if ckpt.get("steps_done", args.get("steps_done")) != \
                train_tool.EXPECTED_STEPS:
            errors.append(
                f"steps_done={ckpt.get('steps_done', args.get('steps_done'))!r}, "
                f"expected {train_tool.EXPECTED_STEPS!r}")
        if ckpt.get("stopped_by", args.get("stopped_by")) != "epochs":
            errors.append(
                f"stopped_by={ckpt.get('stopped_by', args.get('stopped_by'))!r}, "
                "expected 'epochs'")
    return errors


def _preflight(prereg_doc: Path) -> dict:
    prereg = train_tool.prereg_identity(prereg_doc)
    train, val = train_tool.curate_dirs()
    manifest = train_tool.build_input_manifest(train, val)
    errors = train_tool.verify_input_manifest(manifest)
    errors += train_tool.verify_dataset_identity(train, val)["errors"]
    if ev.sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        errors.append("deployed weights SHA256 changed")
    if ev.sha256_file(train_tool.TRAINER) != EXPECTED_TRAINER_SHA:
        errors.append("trainer SHA256 differs from the Round-3 protocol")
    if ev.sha256_file(train_tool.INIT) != EXPECTED_INIT_SHA:
        errors.append("init checkpoint SHA256 differs from the protocol")
    if not ROUND2_S2026_LAST.is_file():
        errors.append(f"missing frozen Round-2 baseline: {ROUND2_S2026_LAST}")
    elif ev.sha256_file(ROUND2_S2026_LAST) != ROUND2_S2026_SHA:
        errors.append("frozen Round-2 s2026 checkpoint SHA256 changed")
    games = train_tool.running_game_processes()
    if games:
        errors.append(f"game is running: {games}")
    if errors:
        raise SystemExit("preflight failed:\n- " + "\n- ".join(errors))
    return {"prereg": prereg, "train": train, "val": val,
            "manifest": manifest}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _inspect_artifacts(out_dir: Path, *, trainer_sha: str,
                       init_sha16: str) -> tuple[dict, list[str]]:
    inspected = train_tool.inspect_seed_output(
        out_dir, SEED, trainer_sha=trainer_sha, init_sha16=init_sha16,
        expected_white_line_aug=WHITE_LINE_AUG)
    errors = list(inspected["errors"])
    if not inspected["errors"]:
        import torch
        for name, final in (("best.pt", False),
                            ("checkpoint_last.pt", True)):
            path = out_dir / name
            if path.is_file():
                ckpt = torch.load(path, map_location="cpu",
                                  weights_only=False)
                errors.extend(f"{name}: {e}" for e in
                              verify_lowlight_checkpoint(ckpt, final=final))
    return inspected, errors


def _run(train: list[Path], val: list[Path], out_dir: Path,
         prereg: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=False)
    log = out_dir / "train.log"
    argv = _argv(train, val, out_dir)
    t0 = time.time()
    res = subprocess.run(
        [sys.executable, str(train_tool.TRAINER)] + argv,
        cwd=train_tool.ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONUTF8": "1",
             "PYTHONIOENCODING": "utf-8"})
    log.write_text(res.stdout + "\n--- stderr ---\n" + res.stderr,
                   encoding="utf-8")
    record = {
        "protocol": prereg,
        "exploration": True,
        "promotion_eligible": False,
        "seed": SEED,
        "white_line_aug": WHITE_LINE_AUG,
        "aug_lowlight_requested": True,
        "argv": argv,
        "returncode": res.returncode,
        "seconds": round(time.time() - t0, 1),
        "log": str(log),
        "out_dir": str(out_dir),
        "dataset_id": train_tool.DATASET_ID,
        "deployed_sha256_before": ev.sha256_file(ev.DEPLOYED),
        "errors": [],
    }
    if res.returncode != 0:
        record["errors"].append(f"trainer exited with {res.returncode}")
        return record
    try:
        counts = train_tool.parse_counts(res.stdout)
        record["printed_counts"] = counts
        if counts != train_tool.EXPECTED:
            record["errors"].append(
                f"printed counts {counts} != {train_tool.EXPECTED}")
        inspected, errors = _inspect_artifacts(
            out_dir, trainer_sha=EXPECTED_TRAINER_SHA,
            init_sha16=EXPECTED_INIT_SHA[:16])
        record["errors"].extend(errors)
        record["checkpoint_sha256"] = inspected["last_sha256"]
        record["best_sha256"] = inspected["best_sha256"]
        hist = inspected["train_hist"]
        record["steps_done"] = hist.get("steps_done")
        record["stopped_by"] = hist.get("stopped_by")
        record["qualification"] = hist.get("channel_qualification")
        record["source_unchanged"] = hist.get("source_unchanged")
        record["lowlight_provenance_verified"] = not errors
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        record["errors"].append(
            f"inspection failed: {type(exc).__name__}: {exc}")
        record["lowlight_provenance_verified"] = False
    if ev.sha256_file(train_tool.TRAINER) != EXPECTED_TRAINER_SHA:
        record["errors"].append("trainer SHA256 changed during training")
    if ev.sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        record["errors"].append("deployed weights SHA256 changed during training")
    record["deployed_sha256_after"] = ev.sha256_file(ev.DEPLOYED)
    return record


# ---------------------------------------------------------------------------
# Read-only diagnostics
# ---------------------------------------------------------------------------

def p_split_from_sets(sets: dict) -> dict:
    """Extract noon/night split metrics and bg->asphalt pixel counts."""
    out = {}
    for split in ("noon_clear", "night_clear"):
        key = f"P_{split}"
        row = sets.get(key)
        if not isinstance(row, dict):
            raise ev.EvalIncomplete(f"missing {key} class counts")
        metric = r2d.metrics_from_table(
            row.get("table_true_rows_predicted_columns"),
            row.get("frames", 0))
        mismatches = r2d.compare_class_counts(metric, row, key)
        if mismatches:
            raise ev.EvalIncomplete("; ".join(mismatches))
        if metric.get("table_true_rows_predicted_columns") != \
                row.get("table_true_rows_predicted_columns"):
            raise ev.EvalIncomplete(f"{key}: confusion table changed")
        table = row["table_true_rows_predicted_columns"]
        out[split] = {
            **row,
            "bg_to_asphalt_px": int(table[0][1]),
            "bg_px": int(sum(table[0])),
            "asphalt_px": int(sum(table[1])),
            "line_px": int(sum(table[2])),
        }
    return out


def f56_summary(seg, *, verify_deployed: bool = False) -> dict:
    rows = ev.bands_for(seg)
    if verify_deployed:
        ev.verify_deployed_band_reference(rows, ev.reference_bands())
    frame = next((row for row in rows if row["frame"] == 56), None)
    if frame is None:
        raise ev.EvalIncomplete("f56 band frame missing")
    own_median = float(np.median([float(r["own"]) for r in rows]))
    right_median = float(np.median([float(r["right_half"]) for r in rows]))
    return {
        "frames": len(rows),
        "own_median": round(own_median, 6),
        "right_half_median": round(right_median, 6),
        "grass_max": max(float(r["grass"]) for r in rows),
        "f56": frame,
    }


def c3_flat(c3: dict) -> dict:
    items = {}
    for set_name, row in (c3.get("sets") or {}).items():
        for key, value in row.items():
            items[f"{set_name}.{key}"] = dict(value)
    return {
        "pass": bool(c3.get("pass")),
        "n_items": len(items),
        "n_pass": sum(1 for value in items.values() if value.get("pass")),
        "items": items,
    }


def _trip_rows(seg) -> list[dict]:
    rows = diag.trip_rows(seg)
    if len(rows) != ev.EXPECTED_TRIP_FRAMES:
        raise ev.EvalIncomplete("trip row count changed")
    return [{**row, "asphalt_share": row["c1"]} for row in rows]


def _c2_c12_bad(rows: list[dict], reference: list[dict]) -> list[int]:
    bad = []
    for index in ev.C2_FRAMES:
        cells = rows[index]["c12_cells"]
        ref_cells = reference[index]["c12_cells"]
        if cells < ev.C2_MIN_CELLS or cells <= ref_cells - ev.C2_MAX_DROP_CELLS:
            bad.append(index)
    return bad


def _add_criteria(records: dict) -> dict:
    if "deployed" not in records:
        raise ev.EvalIncomplete("deployed reference missing")
    dep = records["deployed"]
    for rec in records.values():
        c1 = ev.criteria_c1(rec["trip"])
        c2 = ev.criteria_c2(rec["trip"], dep["trip"])
        rec["c1"] = c1
        rec["c2"] = c2
        rec["c2_c12_bad"] = _c2_c12_bad(rec["trip"], dep["trip"])
        rec["c3"] = c3_flat(ev.criteria_c3(
            {"sets": rec["sets"]}, {"sets": dep["sets"]}))
        rec["split_criteria"] = {
            split: r2d.split_criteria(rec["split"][split],
                                      dep["split"][split])
            for split in ("noon_clear", "night_clear")
        }
        means = [float(rec["trip"][i]["asphalt_share"]) for i in ev.C4_FRAMES]
        rec["trip_mean_46_68"] = round(sum(means) / len(means), 6)
        rec["trip_min_46_68"] = round(min(means), 6)
    return records


def _s51_summary(seg, frames: list[dict]) -> dict:
    sm = r2d.replay_s51_model(seg, frames, enable_evidence=False)["summary"]
    keys = ("frames", "markings_present_frames", "frame_present_frames",
            "paired_frames", "two_sided_frames", "usable_frames",
            "mode_counts", "span_m", "width_m", "confidence",
            "line_only_px", "drivable")
    return {key: sm.get(key) for key in keys}


def diagnose_models(paths: dict[str, Path],
                    s51_frames: list[dict] | None = None) -> dict:
    from beamng_autopilot.vision.segmentation import Segmenter
    records = {}
    for name in ("deployed", "s2026_last", "explore"):
        path = paths[name]
        if not path.is_file():
            raise ev.EvalIncomplete(f"missing checkpoint: {path}")
        print(f"[round3] loading {name}: {path}", flush=True)
        seg = Segmenter(model_path=str(path))
        report = diag.model_report(seg)
        trip = [{**row, "asphalt_share": row["c1"]}
                for row in report["trip"]]
        split = p_split_from_sets(report["sets"])
        if name == "deployed":
            ev.verify_deployed_lane_reference(trip, ev.reference_lane())
            ev.verify_deployed_class_reference({"sets": report["sets"]})
        records[name] = {
            "path": str(path),
            "sha256": ev.sha256_file(path),
            "trip": trip,
            "sets": report["sets"],
            "line": report["line"],
            "split": split,
            "f56": f56_summary(seg, verify_deployed=(name == "deployed")),
            "s51_x236_evidence_off": (
                _s51_summary(seg, s51_frames)
                if s51_frames is not None else None),
        }
        del seg
    return _add_criteria(records)


# ---------------------------------------------------------------------------
# Frozen Round-3 diagnostic verdict
# ---------------------------------------------------------------------------

def evaluate_verdict(training: dict, diagnostics: dict) -> dict:
    dep = diagnostics["deployed"]
    ex = diagnostics["explore"]
    criteria = {}

    def add(name: str, passed: bool, value, threshold) -> None:
        criteria[name] = {"pass": bool(passed), "value": value,
                          "threshold": threshold}

    training_ok = (not training.get("errors")
                   and training.get("lowlight_provenance_verified") is True)
    add("training_valid", training_ok, training.get("errors"), [])
    add("c1_pass", ex["c1"].get("pass") is True,
        {"pass": ex["c1"].get("pass"), "bad": ex["c1"].get("bad"),
         "min": ex["c1"].get("min")}, "criteria_c1")
    c3 = ex["c3"]
    add("c3_12_of_12", c3.get("pass") is True
        and c3.get("n_items") == 12 and c3.get("n_pass") == 12,
        {"n_pass": c3.get("n_pass"), "n_items": c3.get("n_items")}, 12)
    night_asph = ex["split"]["night_clear"]["background_called_asphalt"]
    add("night_clear_bg_to_asphalt_le_0_08",
        night_asph <= NIGHT_BG_ASPHALT_MAX + ev.TOL,
        night_asph, NIGHT_BG_ASPHALT_MAX)
    p_noon = ex["line"]["P_noon_clear"]["line_iou"]
    p_noon_deployed = dep["line"]["P_noon_clear"]["line_iou"]
    add("p_noon_line_iou_ge_deployed",
        p_noon >= p_noon_deployed - ev.TOL, p_noon, p_noon_deployed)
    holdout = ex["line"]["holdout_west_clean"]["line_iou"]
    holdout_deployed = dep["line"]["holdout_west_clean"]["line_iou"]
    add("holdout_west_clean_line_iou_ge_deployed",
        holdout >= holdout_deployed - ev.TOL, holdout, holdout_deployed)
    f56 = ex["f56"]
    f56_ok = (
        f56["own_median"] >= F56_OWN_MIN - ev.TOL
        and f56["right_half_median"] >= F56_RIGHT_HALF_MIN - ev.TOL
        and f56["f56"]["own"] >= F56_OWN_MIN - ev.TOL
        and f56["f56"]["right_half"] >= F56_RIGHT_HALF_MIN - ev.TOL
        and f56["f56"]["grass"] <= F56_GRASS_MAX + ev.TOL
        and f56["grass_max"] <= F56_GRASS_SERIES_MAX + ev.TOL)
    add("f56_no_regression", f56_ok, f56, {
        "own_median_min": F56_OWN_MIN,
        "right_half_median_min": F56_RIGHT_HALF_MIN,
        "f56_own_min": F56_OWN_MIN,
        "f56_right_half_min": F56_RIGHT_HALF_MIN,
        "f56_grass_max": F56_GRASS_MAX,
        "grass_max": F56_GRASS_SERIES_MAX})
    failures = [name for name, row in criteria.items() if not row["pass"]]
    return {"pass": not failures, "failures": failures,
            "criteria": criteria}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(value, spec=".4f") -> str:
    if value is None:
        return "—"
    return format(float(value), spec)


def render(record: dict, diagnostics: dict, verdict: dict) -> str:
    lines = [
        "# Round-3 lowlight single-seed exploration (diagnostic only)",
        "",
        "- protocol: `" + str(record.get("protocol", {}).get("protocol", ""))
        + "`",
        "- training errors: " + str(record.get("errors")),
        "- promotion: **never** (this checkpoint cannot be deployed)",
        "- scope: single seed 2026, frozen 2558-frame pool, diagnostic only;",
        "  no dynamic closed-loop or physical vehicle claim.",
        "",
        "## Primary Round-3 diagnostic verdict",
        "",
        f"- diagnostic_target_pass: **{verdict.get('pass')}**",
        f"- failures: {verdict.get('failures')}",
        "",
        "| criterion | pass | value | threshold |",
        "|---|---|---|---|",
    ]
    for name, row in (verdict.get("criteria") or {}).items():
        lines.append(f"| {name} | {row['pass']} | {row['value']} "
                     f"| {row['threshold']} |")
    lines += [
        "",
        "## P_fold split (noon_clear / night_clear)",
        "",
        "| model | split | frames | bg->asphalt px | bg-called-asphalt "
        "| line IoU | split C3 pass |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for name in ("deployed", "s2026_last", "explore"):
        rec = diagnostics.get(name)
        if not rec:
            continue
        for split in ("noon_clear", "night_clear"):
            row = rec["split"][split]
            lines.append(
                f"| {name} | {split} | {row['frames']} "
                f"| {row['bg_to_asphalt_px']} "
                f"| {_fmt(row['background_called_asphalt'])} "
                f"| {_fmt(row['iou_background_asphalt_line'][2])} "
                f"| {rec['split_criteria'][split]['pass']} |")
    ex = diagnostics.get("explore") or {}
    lines += [
        "",
        "## Explore C3 detail (12 frozen items vs deployed)",
        "",
        "| item | value | delta | pass |",
        "|---|---:|---:|---|",
    ]
    for name, row in (ex.get("c3", {}).get("items") or {}).items():
        lines.append(f"| {name} | {_fmt(row.get('value'))} "
                     f"| {_fmt(row.get('delta'), '+.4f')} | {row.get('pass')} |")
    lines += [
        "",
        "## C1 / C2 and line metrics",
        "",
        "| model | C1 pass | C1 min | C2 pass | C2 c1 bad | C2 c12 bad "
        "| trip mean 46-68 | trip min 46-68 |",
        "|---|---|---:|---|---|---|---:|---:|",
    ]
    for name in ("deployed", "s2026_last", "explore"):
        rec = diagnostics.get(name)
        if not rec:
            continue
        lines.append(
            f"| {name} | {rec['c1']['pass']} "
            f"| {_fmt(rec['c1'].get('min'))} "
            f"| {rec['c2']['pass']} "
            f"| {sorted(int(k) for k in rec['c2'].get('bad', {}))} "
            f"| {rec['c2_c12_bad']} | {rec['trip_mean_46_68']} "
            f"| {rec['trip_min_46_68']} |")
    lines += [
        "",
        "| model | set | line IoU | precision | recall | pred/true px |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("deployed", "s2026_last", "explore"):
        rec = diagnostics.get(name)
        if not rec:
            continue
        for set_name in ("holdout_west_clean", "P_noon_clear",
                         "P_night_clear"):
            row = rec["line"][set_name]
            ratio = (row["pred_line_px"] / row["true_line_px"]
                     if row["true_line_px"] else 0.0)
            lines.append(
                f"| {name} | {set_name} | {row['line_iou']:.4f} "
                f"| {row['line_precision']:.4f} | {row['line_recall']:.4f} "
                f"| {ratio:.4f} |")
    lines += [
        "",
        "## f56 / shoulder-grass diagnostic",
        "",
        "| model | own median | right_half median | grass max "
        "| f56 own | f56 right_half | f56 grass |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("deployed", "s2026_last", "explore"):
        rec = diagnostics.get(name)
        if not rec:
            continue
        f = rec["f56"]
        lines.append(
            f"| {name} | {_fmt(f['own_median'])} "
            f"| {_fmt(f['right_half_median'])} | {_fmt(f['grass_max'])} "
            f"| {_fmt(f['f56'].get('own'))} "
            f"| {_fmt(f['f56'].get('right_half'))} "
            f"| {_fmt(f['f56'].get('grass'))} |")
    lines += [
        "",
        "## s51_x236 evidence-off summary (read-only diagnostic)",
        "",
        "| model | paired | usable | road_plane c1 checked/pass "
        "| road_plane c12 checked/pass |",
        "|---|---:|---:|---|---|",
    ]
    for name in ("deployed", "s2026_last", "explore"):
        rec = diagnostics.get(name)
        if not rec or not rec.get("s51_x236_evidence_off"):
            continue
        sm = rec["s51_x236_evidence_off"]
        d = (sm.get("drivable") or {}).get("road_plane_eval") or {}
        lines.append(
            f"| {name} | {sm.get('paired_frames')} "
            f"| {sm.get('usable_frames')} "
            f"| {(d.get('c1') or {}).get('checked_frames')}/"
            f"{(d.get('c1') or {}).get('pass_frames')} "
            f"| {(d.get('c12') or {}).get('checked_frames')}/"
            f"{(d.get('c12') or {}).get('pass_frames')} |")
    lines += [
        "",
        "## Scope notes",
        "",
        "- This is a single-seed diagnostic exploration; it is not an",
        "  independent final test set and does not authorize deployment.",
        "- The old P_fold/holdout/s51 sets were already used for protocol",
        "  selection and are not an untouched final confirmation set.",
        "- No criterion, threshold, deployed checkpoint, or frozen Round-2",
        "  artifact was modified.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-base", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--prereg-doc", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--verify-only", action="store_true",
                    help="verify inputs and protocol without training")
    args = ap.parse_args(argv)
    pre = _preflight(args.prereg_doc)
    if args.verify_only:
        print(json.dumps({
            "verified": True,
            "protocol": pre["prereg"],
            "dataset_id": train_tool.DATASET_ID,
            "input": {key: pre["manifest"][key] for key in
                      ("train", "val", "combined_sha256")},
            "deployed_sha256": ev.sha256_file(ev.DEPLOYED),
            "trainer_sha256": ev.sha256_file(train_tool.TRAINER),
            "init_sha256": ev.sha256_file(train_tool.INIT),
            "round2_s2026_sha256": ev.sha256_file(ROUND2_S2026_LAST),
        }, ensure_ascii=False, indent=1))
        return 0
    out_dir = args.out_base / RUN_NAME
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files; refusing to reuse")
    ev.check_quiet_environment()
    record = _run(pre["train"], pre["val"], out_dir, pre["prereg"])
    if record["errors"]:
        (out_dir / "summary.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1),
            encoding="utf-8")
        raise SystemExit("exploration rejected: " + "; ".join(record["errors"]))
    s51_paths, s51_ignored = r2d.s51_frame_paths()
    s51_frames = r2d.load_s51_frames(s51_paths)
    paths = lowlight_models(out_dir / "checkpoint_last.pt")
    diagnostics = diagnose_models(paths, s51_frames=s51_frames)
    verdict = evaluate_verdict(record, diagnostics)
    (out_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=1),
        encoding="utf-8")
    summary = {**record, "diagnostics": verdict,
               "s51_ignored_files": s51_ignored}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    text = render(record, diagnostics, verdict)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
