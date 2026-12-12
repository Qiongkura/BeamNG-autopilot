"""Round-1 diagnostics for the native536 three-seed failure (read-only).

The frozen evaluation is already complete and promotion is false.  This
tool does not change any criterion; it explains the observed failures:

* C2: pure-asphalt (class 1) versus asphalt+line (class 1|2) in the same
  60-cell band, so a better line recall is not mistaken for lost road;
* C3: P_fold split into ``noon_clear`` and ``night_clear``;
* line area: predicted line pixels versus ground truth on the labelled
  sets, and versus the deployed model on the unlabelled trip.

Outputs ``diagnostics.json`` and ``diagnostics.md``.  Never writes a
checkpoint and never touches the deployed weights.
"""
from __future__ import annotations

import argparse
import json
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

TRIP_FRAMES = ev.TRIP_FRAMES
P_NAMES = ("noon_clear", "night_clear")


def models(extra: list[str] | None = None,
           skip_defaults: bool = False) -> dict[str, Path]:
    out = {} if skip_defaults else {"deployed": ev.DEPLOYED}
    if not skip_defaults:
        for seed in ev.SEEDS:
            out[f"s{seed}_last"] = ev.BASE / f"seed{seed}" / "checkpoint_last.pt"
    for spec in extra or []:
        name, sep, value = spec.partition("=")
        if not sep or not name or not value:
            raise SystemExit(f"--model expects NAME=PATH, got {spec!r}")
        out[name] = Path(value)
    return out


def band_mask(grid) -> np.ndarray:
    fwd = grid.extent - (np.arange(grid.n_rows) + 0.5) * grid.res
    lat = grid.extent - (np.arange(grid.n_cols) + 0.5) * grid.res
    return ((fwd[:, None] >= 5.0) & (fwd[:, None] < 10.0)
            & (np.abs(lat)[None, :] <= 1.5))


def share_for(mask, frame, cam, pos, heading) -> float:
    from beamng_autopilot.occupancy import (OccupancyGrid,
                                            project_road_mask_to_grid)
    from beamng_autopilot.vision.segmentation import strip_soil_from_road
    paved = strip_soil_from_road(mask, frame)
    grid = OccupancyGrid(n_rows=60, n_cols=60, res=0.5, origin=tuple(pos[:2]),
                         heading=heading)
    project_road_mask_to_grid(grid, paved, cam, pos, heading, step=4,
                              ground_z=float(pos[2]) - 0.17)
    band = band_mask(grid)
    share = float((grid.drivable[band] > 0).mean())
    return share


def trip_shares(seg, frame, cam, pos, heading) -> dict:
    probs = seg.probability_maps_small(frame)
    pred = probs.argmax(axis=0)
    c1 = share_for(pred == 1, frame, cam, pos, heading)
    c12 = share_for((pred == 1) | (pred == 2), frame, cam, pos, heading)
    return {"c1": c1, "c1_cells": ev.cell_count(c1),
            "c12": c12, "c12_cells": ev.cell_count(c12),
            "line_px": int((pred == 2).sum()),
            "px": int(pred.size)}


def line_metrics(table) -> dict:
    table = np.asarray(table, dtype=np.int64)
    tp = int(table[2, 2])
    pred = int(table[:, 2].sum())
    true = int(table[2, :].sum())
    union = pred + true - tp
    return {"line_iou": (tp / union) if union else 0.0,
            "line_precision": (tp / pred) if pred else 0.0,
            "line_recall": (tp / true) if true else 0.0,
            "pred_line_px": pred, "true_line_px": true}


def trip_rows(seg) -> list[dict]:
    rows = []
    for index in range(ev.EXPECTED_TRIP_FRAMES):
        path = TRIP_FRAMES / f"frame_d{index + 1:05d}.npz"
        if not path.is_file():
            raise ev.EvalIncomplete(f"missing trip frame: {path}")
        with np.load(path, allow_pickle=True) as data:
            frame = np.asarray(data["frame"], dtype=np.uint8)
            pos = np.asarray(data["pos"], dtype=float)
            heading = float(data["heading"])
            cam = data["cam"][0]
        rows.append({"frame": index,
                     **trip_shares(seg, frame, cam, pos, heading)})
    return rows


def labelled_sets(seg) -> dict:
    out = {}
    for name, runs, expected in (
            ("holdout_west_clean", ev.holdout_runs(),
             ev.EXPECTED_HOLDOUT_FRAMES),
            ("P_fold", ev.P_FOLD, ev.EXPECTED_P_FRAMES)):
        counts = ev.class_counts_for(seg, runs)
        if counts["frames"] != expected:
            raise ev.EvalIncomplete(
                f"{name}: {counts['frames']} frames, expected {expected}")
        out[name] = counts
    for name in P_NAMES:
        counts = ev.class_counts_for(seg, [d for d in ev.P_FOLD
                                           if d.name == name])
        out[f"P_{name}"] = counts
    return out


def model_report(seg) -> dict:
    trip = trip_rows(seg)
    sets = labelled_sets(seg)
    return {"trip": trip, "sets": sets,
            "line": {name: line_metrics(row[
                "table_true_rows_predicted_columns"])
                for name, row in sets.items()}}


def _c2_table(report: dict, names: list[str]) -> list[str]:
    if "deployed" not in report:
        return ["(no deployed reference in this run; C2 table omitted)"]
    lines = ["| frame | dep c1 | dep c12 | " + " | ".join(
        f"{n} c1 / Δ / c12 / Δ" for n in names) + " |",
        "|---|---|---|" + "---|" * len(names)]
    for frame in ev.C2_FRAMES:
        dep = report["deployed"]["trip"][frame]
        cells = [f"| {frame} | {dep['c1_cells']} | {dep['c12_cells']}"]
        for name in names:
            row = report[name]["trip"][frame]
            cells.append(
                f" {row['c1_cells']} / {row['c1_cells'] - dep['c1_cells']:+d}"
                f" / {row['c12_cells']}"
                f" / {row['c12_cells'] - dep['c12_cells']:+d} |")
        lines.append("".join(cells))
    return lines


def render(report: dict, names: list[str]) -> str:
    lines = [
        "# native536 Round-1 diagnostics (read-only)",
        "",
        "No criterion was changed; the frozen Round-1 evaluation remains",
        "`promotion_pass=false`.",
        "",
        "## C2: pure asphalt vs asphalt+line (60-cell band)",
        "",
        "`c1` = class 1 only; `c12` = class 1|2.  Δ is versus deployed.",
        "",
        *_c2_table(report, names),
        "",
        "## P_fold split and line metrics",
        "",
        "| model | set | line IoU | precision | recall | pred/true px |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        for set_name in ("holdout_west_clean", "P_noon_clear", "P_night_clear"):
            row = report[name]["line"][set_name]
            ratio = (row["pred_line_px"] / row["true_line_px"]
                     if row["true_line_px"] else 0.0)
            lines.append(
                f"| {name} | {set_name} | {row['line_iou']:.4f} | "
                f"{row['line_precision']:.4f} | {row['line_recall']:.4f} | "
                f"{ratio:.4f} |")
    if "deployed" in report:
        lines += [
            "",
            "## Trip line area vs deployed (unlabelled s51_x236)",
            "",
            "| model | pred line px / frame | ratio vs deployed |",
            "|---|---|---|",
        ]
        dep = sum(row["line_px"] for row in report["deployed"]["trip"])
        for name in names:
            total = sum(row["line_px"] for row in report[name]["trip"])
            lines.append(f"| {name} | {total / ev.EXPECTED_TRIP_FRAMES:.1f} | "
                         f"{total / dep if dep else 0.0:.4f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                    help="extra checkpoint to diagnose (repeatable)")
    ap.add_argument("--skip-defaults", action="store_true",
                    help="diagnose only --model checkpoints")
    args = ap.parse_args(argv)
    stamp = time.strftime("diagnostics_%Y%m%d_%H%M%S", time.localtime())
    out_dir = args.out_dir or (ev.BASE / stamp)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files")
    out_dir.mkdir(parents=True, exist_ok=True)
    from beamng_autopilot.vision.segmentation import Segmenter
    paths = models(args.model, args.skip_defaults)
    if not paths:
        raise SystemExit("no checkpoints selected")
    report = {}
    for name, path in paths.items():
        print(f"[diag] {name}: {path}", flush=True)
        seg = Segmenter(model_path=str(path))
        report[name] = model_report(seg)
        del seg
    names = list(paths)
    (out_dir / "diagnostics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "diagnostics.md").write_text(
        render(report, names), encoding="utf-8")
    print(f"[diag] written {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
