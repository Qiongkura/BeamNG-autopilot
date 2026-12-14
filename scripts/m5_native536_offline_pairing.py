"""Read-only native536 checkpoint replay through the production lane pipeline.

Hypothesis: better pixel metrics alone do not prove that a checkpoint produces
usable lane references.  This tool measures, without changing any threshold,
the existing ``SemanticHead -> pair_lane_markings -> lane_frame_usable ->
LaneTopologyHead`` path on the frozen 1,685-frame proving-conditions input.

It is a fixed/near-fixed-spawn, open-loop diagnostic, never a dynamic
closed-loop driving evaluation or a promotion gate.  Placement changes only
coordinates; it does not re-render the camera or run the planner, safety monitor,
or control loop.  This tool does not train, connect to the game, write
checkpoints, or touch deployed weights.  Every run records model, input and
source hashes and starts with ``completed=false``; partial results cannot be
mistaken for a completed report.

Example::

    .venv\\Scripts\\python.exe scripts\\m5_native536_offline_pairing.py \
      --model deployed=logs/m5_seg/seg_model/best.pt \
      --model control=logs/experiments/native536_round2_explore/\
seed42_whiteaug000/checkpoint_last.pt
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402

DEFAULT_COND_DIR = (ROOT / "logs" / "m5_seg"
                    / "proving_conditions_recheck_final_20261112")
DEFAULT_OUT = ROOT / "logs" / "experiments" / "native536_offline_pairing"
EXPECTED_COUNTS = {
    "gridmap_dawn_clear.frames": 364,
    "gridmap_dawn_fog.frames": 479,
    "gridmap_dawn_rain.frames": 389,
    "gridmap_noon_clear.frames": 379,
    "gridmap_noon_rain.frames": 74,
}
EXPECTED_FRAMES = sum(EXPECTED_COUNTS.values())
RATE_KEYS = (
    "overall_markings_present_rate", "overall_raw_spawn_usable_rate",
    "overall_plc_placement_unlock_rate", "overall_usable_lane_rate",
    "overall_two_sided_rate",
)


def models(specs: list[str]) -> dict[str, Path]:
    out = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep or not name or not value:
            raise SystemExit(f"--model expects NAME=PATH, got {spec!r}")
        if name in out:
            raise SystemExit(f"duplicate model name: {name}")
        path = Path(value)
        out[name] = path if path.is_absolute() else ROOT / path
    if not out:
        raise SystemExit("at least one --model is required")
    return out


def frame_files(cond_dir: Path, expected: dict[str, int] | None = None
                ) -> dict[str, list[Path]]:
    expected = EXPECTED_COUNTS if expected is None else expected
    if not cond_dir.is_dir():
        raise ev.EvalIncomplete(f"missing replay input: {cond_dir}")
    actual_dirs = {path.name for path in cond_dir.glob("gridmap_*.frames")
                   if path.is_dir()}
    if actual_dirs != set(expected):
        raise ev.EvalIncomplete(
            f"replay conditions differ: {sorted(actual_dirs)} != "
            f"{sorted(expected)}")
    files = {}
    for name, count in expected.items():
        paths = sorted((cond_dir / name).glob("frame_*.npz"))
        if len(paths) != count:
            raise ev.EvalIncomplete(
                f"{name}: {len(paths)} frames, expected {count}")
        files[name] = paths
    return files


def input_identity(files: dict[str, list[Path]]) -> dict:
    entries = []
    for paths in files.values():
        for path in paths:
            try:
                name = path.resolve().relative_to(ROOT.resolve()).as_posix()
            except ValueError:
                name = str(path.resolve())
            entries.append((name, ev.sha256_file(path)))
    entries.sort()
    text = "".join(f"{name}\t{digest}\n" for name, digest in entries)
    return {"frames": len(entries),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "files": [{"path": name, "sha256": digest}
                      for name, digest in entries]}


def source_identity() -> dict:
    paths = {
        "offline_pairing_script": Path(__file__).resolve(),
        "replay_script": SCRIPTS / "eval_beamng_lane_pairing.py",
        "segmentation": ROOT / "beamng_autopilot" / "vision" / "segmentation.py",
        "semantic": ROOT / "beamng_autopilot" / "vision" / "heads" / "semantic.py",
        "pairing": ROOT / "beamng_autopilot" / "lane" / "pairing.py",
        "topology": ROOT / "beamng_autopilot" / "vision" / "heads" / "topology.py",
        "painted_center": ROOT / "beamng_autopilot" / "vision" / "lanes.py",
    }
    return {name: ev.sha256_file(path) for name, path in paths.items()}


def validate_result(result: dict, expected_total: int = EXPECTED_FRAMES,
                    expected_counts: dict[str, int] | None = None) -> None:
    if result.get("total_frames") != expected_total:
        raise ev.EvalIncomplete(
            f"replay consumed {result.get('total_frames')} frames, "
            f"expected {expected_total}")
    if expected_counts is not None:
        actual = {f"{name}.frames": row.get("n_frames")
                  for name, row in result.get("by_condition", {}).items()}
        if actual != expected_counts:
            raise ev.EvalIncomplete(
                f"replay condition counts differ: {actual} != {expected_counts}")
    for key in RATE_KEYS:
        value = result.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) \
                or not 0.0 <= float(value) <= 1.0:
            raise ev.EvalIncomplete(f"invalid replay metric {key}: {value!r}")


def identity_record(summary: dict) -> dict:
    """Keep run identity immutable and separate from mutable run status."""
    return {key: value for key, value in summary.items()
            if key not in {"completed", "models", "error"}}


def render(summary: dict) -> str:
    lines = [
        "# native536 offline lane-pairing replay (diagnostic only)",
        "",
        "- no training, no game connection, no promotion decision",
        "- fixed/near-fixed-spawn open-loop pairing diagnostic; not dynamic closed-loop",
        f"- completed: **{summary['completed']}**",
        f"- input frames: **{summary['input']['frames']}**",
        f"- input SHA256: `{summary['input']['sha256']}`",
        "",
        "| model | markings | raw usable | PLC unlock | post-PLC usable | two-sided | width mean / std m |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, row in summary["models"].items():
        lines.append(
            f"| {name} | {row['overall_markings_present_rate']:.4f} | "
            f"{row['overall_raw_spawn_usable_rate']:.4f} | "
            f"{row['overall_plc_placement_unlock_rate']:.4f} | "
            f"{row['overall_usable_lane_rate']:.4f} | "
            f"{row['overall_two_sided_rate']:.4f} | "
            f"{row['overall_width_mean_m']} / {row['overall_width_std_m']} |")
    for name, row in summary["models"].items():
        lines += ["", f"## {name} by condition", "",
                  "| condition | frames | post-PLC usable | two-sided | width mean m |",
                  "|---|---|---|---|---|"]
        for condition, values in row["by_condition"].items():
            lines.append(
                f"| {condition} | {values['n_frames']} | "
                f"{values['post_placement_usable_lane_rate']:.4f} | "
                f"{values['two_sided_measured_rate']:.4f} | "
                f"{values['mean_width_m']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", required=True,
                    metavar="NAME=PATH", help="checkpoint to replay (repeatable)")
    ap.add_argument("--cond-dir", type=Path, default=DEFAULT_COND_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    stamp = time.strftime("pairing_%Y%m%d_%H%M%S", time.localtime())
    out_dir = args.out_dir or (DEFAULT_OUT / stamp)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files")
    paths = models(args.model)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    if ev.DEPLOYED in paths.values() and \
            ev.sha256_file(ev.DEPLOYED) != ev.DEPLOYED_SHA:
        raise SystemExit("deployed weights SHA256 changed")
    ev.check_quiet_environment()
    files = frame_files(args.cond_dir)
    identity = input_identity(files)
    if identity["frames"] != EXPECTED_FRAMES:
        raise SystemExit(f"input identity frames={identity['frames']}")
    summary = {
        "completed": False,
        "diagnostic_only": True,
        "evaluation_scope": "fixed_or_near_fixed_spawn_offline_open_loop",
        "promotion_eligible": False,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "input": {key: identity[key] for key in ("frames", "sha256")},
        "input_counts": {name: len(paths) for name, paths in files.items()},
        "model_sha256": {name: ev.sha256_file(path)
                         for name, path in paths.items()},
        "source_sha256": source_identity(),
        "models": {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    ev.write_json(out_dir / "input_manifest.json", identity)
    ev.write_json(out_dir / "run_identity.json", identity_record(summary))
    ev.write_json(out_dir / "summary.json", summary)
    try:
        from beamng_autopilot.vision.heads.semantic import SemanticHead
        from beamng_autopilot.vision.segmentation import Segmenter
        from eval_beamng_lane_pairing import eval_closed_loop_pairing_replay
        for name, path in paths.items():
            print(f"[pairing] {name}: {path}", flush=True)
            seg = Segmenter(model_path=str(path))
            head = SemanticHead(segmenter=seg, enable_evidence=False)
            result = eval_closed_loop_pairing_replay(head, args.cond_dir)
            validate_result(result, expected_counts={
                name: len(paths) for name, paths in files.items()})
            summary["models"][name] = result
            ev.write_json(out_dir / "summary.json", summary)
            print(f"[pairing] {name}: usable="
                  f"{result['overall_usable_lane_rate']:.4f}, two-sided="
                  f"{result['overall_two_sided_rate']:.4f}", flush=True)
            del head, seg
    except (OSError, ValueError, RuntimeError) as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        ev.write_json(out_dir / "summary.json", summary)
        print(f"[pairing] INCOMPLETE: {exc}", file=sys.stderr)
        return 2
    summary["completed"] = True
    ev.write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(render(summary), encoding="utf-8")
    print(render(summary), flush=True)
    print(f"[pairing] written {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
