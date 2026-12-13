"""Round-2 single-seed exploration: white-line augmentation only.

This is NOT a promotion run.  It keeps the frozen data, architecture,
init, optimizer, epochs, line weight and seed protocol, and changes one
training-time pixel augmentation (``--white-line-aug``).  The produced
checkpoint is diagnostic: it never replaces deployed weights and never
enters the three-seed promotion matrix.

The report compares the exploration checkpoint with the deployed model
and, when available, the frozen seed-42 last checkpoint on:

* P_fold ``noon_clear`` / ``night_clear`` line IoU, precision, recall;
* holdout_west_clean line metrics;
* C1 and C2 on both the pure-asphalt and asphalt+line definitions;
* the f56 shoulder/grass diagnostic.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402
import m5_native536_3seed_train as train_tool  # noqa: E402
import m5_native536_round1_diagnostics as diag  # noqa: E402

DEFAULT_OUT = ROOT / "logs" / "experiments" / "native536_round2_explore"
SEED = 42
AUG = 0.35


def _argv(train: list[Path], val: list[Path], out_dir: Path,
          aug: float) -> list[str]:
    return (train_tool._common_argv(train, val)
            + ["--white-line-aug", repr(aug),
               "--seed", str(SEED), "--out", str(out_dir)])


def _run(train: list[Path], val: list[Path], out_dir: Path,
         aug: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=False)
    log = out_dir / "train.log"
    t0 = time.time()
    res = subprocess.run(
        [sys.executable, str(train_tool.TRAINER)]
        + _argv(train, val, out_dir, aug),
        cwd=train_tool.ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONUTF8": "1",
             "PYTHONIOENCODING": "utf-8"})
    log.write_text(res.stdout + "\n--- stderr ---\n" + res.stderr,
                   encoding="utf-8")
    record = {"returncode": res.returncode, "seconds": round(time.time() - t0, 1),
              "log": str(log), "out_dir": str(out_dir), "errors": []}
    if res.returncode != 0:
        record["errors"].append(f"trainer exited with {res.returncode}")
        return record
    try:
        counts = train_tool.parse_counts(res.stdout)
        record["printed_counts"] = counts
        if counts != train_tool.EXPECTED:
            record["errors"].append(
                f"printed counts {counts} != {train_tool.EXPECTED}")
        inspected = train_tool.inspect_seed_output(
            out_dir, SEED,
            trainer_sha=ev.sha256_file(train_tool.TRAINER),
            init_sha16=ev.sha256_file(train_tool.INIT)[:16],
            expected_white_line_aug=aug)
        record["errors"].extend(inspected["errors"])
        record["checkpoint_sha256"] = inspected["last_sha256"]
        hist = inspected["train_hist"]
        record["steps_done"] = hist.get("steps_done")
        record["stopped_by"] = hist.get("stopped_by")
        record["qualification"] = hist.get("channel_qualification")
        record["source_unchanged"] = hist.get("source_unchanged")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        record["errors"].append(f"inspection failed: {type(exc).__name__}: {exc}")
    return record


def _c1_bad(rows: list[dict], key: str) -> list[int]:
    return [i for i in ev.C1_FRAMES
            if rows[i][f"{key}_cells"] < ev.C2_MIN_CELLS]


def _c2_bad(rows: list[dict], ref: list[dict], key: str) -> list[int]:
    bad = []
    for i in ev.C2_FRAMES:
        cells = rows[i][f"{key}_cells"]
        ref_cells = ref[i][f"{key}_cells"]
        if cells < ev.C2_MIN_CELLS or cells <= ref_cells - ev.C2_MAX_DROP_CELLS:
            bad.append(i)
    return bad


def _compare(explore: dict, deployed: dict, s42_last: dict | None) -> dict:
    reports = [("explore", explore), ("deployed", deployed)]
    if s42_last is not None:
        reports.append(("s42_last", s42_last))
    out = {}
    for name, report in reports:
        trip = report.get("trip")
        out[name] = {
            "c1_bad": _c1_bad(trip, "c1") if trip else None,
            "c2_c1_bad": (_c2_bad(trip, deployed["trip"], "c1")
                          if trip else None),
            "c2_c12_bad": (_c2_bad(trip, deployed["trip"], "c12")
                           if trip else None),
            "line": {key: report["line"][key] for key in
                     ("holdout_west_clean", "P_noon_clear", "P_night_clear")
                     if key in report["line"]},
        }
    return out


def _s42_last_report() -> dict | None:
    """Best-effort frozen baseline from the latest diagnostics artifact."""
    for path in sorted(ev.BASE.glob("diagnostics_*/diagnostics.json"),
                       reverse=True):
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
            line = blob["s42_last"]["line"]
        except (OSError, KeyError, ValueError):
            continue
        return {"line": line}
    return None


def _f56(seg) -> dict:
    rows = ev.bands_for(seg)
    frame = next(row for row in rows if row["frame"] == 56)
    return {"own_median": sorted(r["own"] for r in rows)[len(rows) // 2],
            "grass_max": max(r["grass"] for r in rows),
            "f56": frame}


def render(record: dict, comparison: dict) -> str:
    lines = [
        "# Round-2 white-line-aug single-seed exploration (diagnostic only)",
        "",
        f"- seed: {SEED}",
        f"- white_line_aug: {record.get('white_line_aug', AUG)}",
        f"- promotion: **never** (this checkpoint cannot be deployed)",
        f"- training errors: {record.get('errors')}",
        "",
        "## Line metrics",
        "",
        "| model | set | IoU | precision | recall | pred/true px |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("deployed", "s42_last", "explore"):
        if name not in comparison:
            continue
        for set_name in ("holdout_west_clean", "P_noon_clear", "P_night_clear"):
            row = comparison[name]["line"].get(set_name)
            if not row:
                continue
            ratio = (row["pred_line_px"] / row["true_line_px"]
                     if row["true_line_px"] else 0.0)
            lines.append(
                f"| {name} | {set_name} | {row['line_iou']:.4f} | "
                f"{row['line_precision']:.4f} | {row['line_recall']:.4f} | "
                f"{ratio:.4f} |")
    lines += ["", "## C1 / C2 (bad frame indices)", ""]
    for name in ("deployed", "s42_last", "explore"):
        row = comparison.get(name)
        if not row:
            continue
        lines.append(
            f"- {name}: C1 bad={row['c1_bad']}; C2 c1 bad={row['c2_c1_bad']}; "
            f"C2 c12 bad={row['c2_c12_bad']}")
    lines += ["", "## f56 diagnostic", "", "```json",
              json.dumps(record.get("f56", {}), ensure_ascii=False),
              "```"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-base", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--aug", type=float, default=AUG,
                    help="white-line brightness/contrast jitter (0=control)")
    args = ap.parse_args(argv)
    if not 0.0 <= args.aug <= 1.0:
        raise SystemExit("--aug must be within [0, 1]")
    out_dir = args.out_base / f"seed{SEED}_whiteaug{int(args.aug * 100):03d}"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files; refusing to reuse")
    train, val = train_tool.curate_dirs()
    manifest = train_tool.build_input_manifest(train, val)
    errors = train_tool.verify_input_manifest(manifest)
    errors += train_tool.verify_dataset_identity(train, val)["errors"]
    if errors:
        raise SystemExit("input identity failed: " + "; ".join(errors))
    if ev.sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        raise SystemExit("deployed weights SHA256 changed before exploration")
    games = train_tool.running_game_processes()
    if games:
        raise SystemExit(f"game is running before exploration: {games}")
    record = _run(train, val, out_dir, args.aug)
    if record["errors"]:
        (out_dir / "summary.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        raise SystemExit("exploration rejected: " + "; ".join(record["errors"]))
    from beamng_autopilot.vision.segmentation import Segmenter
    ckpt = out_dir / "checkpoint_last.pt"
    seg = Segmenter(model_path=str(ckpt))
    explore = diag.model_report(seg)
    record["f56"] = _f56(seg)
    del seg
    seg = Segmenter(model_path=str(ev.DEPLOYED))
    deployed = diag.model_report(seg)
    del seg
    s42 = _s42_last_report()
    comparison = _compare(explore, deployed, s42)
    record.update({"exploration": True, "seed": SEED,
                   "white_line_aug": args.aug,
                   "checkpoint": str(ckpt),
                   "deployed_sha256": ev.DEPLOYED_SHA,
                   "dataset_id": train_tool.DATASET_ID,
                   "comparison": comparison,
                   "trip": explore["trip"]})
    (out_dir / "summary.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text(render(record, comparison),
                                        encoding="utf-8")
    print(render(record, comparison), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
