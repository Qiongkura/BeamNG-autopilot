"""Extract a read-only DecalRoad geometry snapshot from BeamNG.tech.

Why this exists: the C2 truth audit needs pavement geometry that is
independent of every model output.  This script starts (or attaches to) a
fresh ``east_coast_usa`` Tech session and saves the raw result of
``scenario.get_road_network(include_edges=True, drivable_only=True)`` as a
canonical JSON snapshot.  The snapshot is an input artifact only; it is
never written into a training pool, and this script never touches
``tech.key``, the clock, or any model/checkpoint/evaluation file.

Usage::

    .venv\\Scripts\\python.exe scripts\\m5_extract_road_geometry.py
    .venv\\Scripts\\python.exe scripts\\m5_extract_road_geometry.py --attach

The output is refused if it already exists: a geometry snapshot must not
be silently replaced.  If the game cannot start (for example an expired
license), the script fails closed with the real error and writes nothing.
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
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAP_NAME = "east_coast_usa"
DEFAULT_OUT = (ROOT / "logs" / "experiments" / "native536_c2_truth"
               / "road_geometry_east_coast_usa.json")
SNAPSHOT_SCHEMA = "native536-road-geometry-v1"
GAME_EXES = ("BeamNG.tech.exe", "BeamNG.drive.x64.exe")


class ExtractError(RuntimeError):
    """The snapshot cannot be trusted; nothing is written."""


def running_game_processes() -> list[str]:
    found = []
    for exe in GAME_EXES:
        res = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {exe}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30)
        if exe.casefold() in (res.stdout or "").casefold():
            found.append(exe)
    return found


def canonical_sha256(blob: object) -> str:
    text = json.dumps(blob, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sanitize(value, stats: dict):
    """Convert numpy scalars/arrays and non-finite floats to JSON values.

    Non-finite coordinates are kept as ``None`` so the truth parser can
    count and skip them fail-closed instead of crashing on JSON output.
    """
    if isinstance(value, dict):
        return {str(key): _sanitize(item, stats)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, stats) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        number = float(value) if isinstance(value, float) else value
        if isinstance(number, float) and not math.isfinite(number):
            stats["nonfinite_sanitized"] = stats.get(
                "nonfinite_sanitized", 0) + 1
            return None
        return value
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _sanitize(tolist(), stats)
    raise ExtractError(f"unsupported geometry value type: {type(value)!r}")


def roadmap_summary(roads: dict) -> dict:
    if not isinstance(roads, dict) or not roads:
        raise ExtractError("road network is empty")
    rows = 0
    roads_with_edges = 0
    finite_rows = 0
    for meta in roads.values():
        if not isinstance(meta, dict):
            continue
        edges = meta.get("edges")
        if not isinstance(edges, list) or not edges:
            continue
        roads_with_edges += 1
        rows += len(edges)
        for row in edges:
            if not isinstance(row, dict):
                continue
            left, right = row.get("left"), row.get("right")
            if (isinstance(left, (list, tuple)) and len(left) >= 2
                    and isinstance(right, (list, tuple)) and len(right) >= 2):
                try:
                    lx, ly = float(left[0]), float(left[1])
                    rx, ry = float(right[0]), float(right[1])
                except (TypeError, ValueError):
                    continue
                if all(math.isfinite(v) for v in (lx, ly, rx, ry)):
                    finite_rows += 1
    if rows == 0:
        raise ExtractError("road network has no edge rows")
    return {"roads": len(roads), "roads_with_edges": roads_with_edges,
            "edge_rows": rows, "finite_bound_rows": finite_rows}


def build_snapshot(roads: dict, *, map_name: str, map_source: str,
                   stats: dict, extra: dict | None = None) -> dict:
    clean = _sanitize(roads, stats)
    summary = roadmap_summary(clean)
    blob = {
        "schema": SNAPSHOT_SCHEMA,
        "map": str(map_name),
        "map_source": str(map_source),
        "source": ("scenario.get_road_network("
                   "include_edges=True, drivable_only=True)"),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "sanitize": dict(stats),
        "roads": clean,
    }
    if extra:
        blob.update(extra)
    # canonical_sha256 rejects NaN/inf; a valid snapshot must serialize.
    blob["snapshot_content_sha256"] = canonical_sha256(
        {key: value for key, value in blob.items()
         if key != "snapshot_content_sha256"})
    return blob


def write_snapshot(path: Path, blob: dict) -> str:
    if path.exists():
        raise ExtractError(f"refusing to overwrite existing snapshot: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(blob, ensure_ascii=False, indent=1, sort_keys=True,
                      allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def session_map_name(bng, fallback: str = "") -> tuple[str, str]:
    try:
        sc = getattr(bng, "scenario", None)
        cur = sc.get_current() if sc is not None else None
        level = str(getattr(cur, "level", "") or "")
        if level:
            return level, "session.get_current().level"
    except Exception:                       # noqa: BLE001
        pass
    return str(fallback), "argument-fallback"


def _query_roads(conn, retries: int = 3) -> dict:
    last = None
    for attempt in range(retries):
        try:
            with conn.io_lock:
                roads = conn.bng.scenario.get_road_network(
                    include_edges=True, drivable_only=True)
            if isinstance(roads, dict) and roads:
                return roads
            last = "empty road network"
        except Exception as exc:            # noqa: BLE001
            last = exc
        time.sleep(1.0)
    raise ExtractError(f"get_road_network failed: {last}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", choices=("tech",), default="tech")
    ap.add_argument("--map", default=MAP_NAME)
    ap.add_argument("--vehicle", default="etk800")
    ap.add_argument("--attach", action="store_true",
                    help="attach to an already running session (map must match)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    if args.map != MAP_NAME:
        raise SystemExit(f"[geometry] unsupported map {args.map!r}; "
                         f"the frozen C2 truth protocol uses {MAP_NAME!r}")
    if not args.attach:
        games = running_game_processes()
        if games:
            raise SystemExit(f"[geometry] game already running: {games}; "
                             "close it or use --attach explicitly")
    if args.out.exists():
        raise SystemExit(f"[geometry] snapshot already exists: {args.out}")

    from beamng_autopilot import config
    from beamng_autopilot.connector import BeamNGConnector

    conn = BeamNGConnector(
        args.map, args.vehicle,
        port=config.runtime_port(args.runtime),
        home=config.runtime_home(args.runtime))
    print(f"[geometry] connecting ({'attach' if args.attach else 'launch'}) "
          f"map={args.map}", flush=True)
    try:
        conn.open(launch=not args.attach)
        try:
            conn.attach_vehicle(already_open=True)
        except Exception:
            if args.attach:
                raise
            conn.map_name = str(args.map)
            conn.load_scenario()
            conn.step(60)
        map_name, map_source = session_map_name(conn.bng, "")
        if map_name != args.map:
            raise ExtractError(
                f"session map is {map_name!r} ({map_source}), expected "
                f"{args.map!r}")
        roads = _query_roads(conn)
    finally:
        close_record = conn.close()
        print(f"[geometry] close: {close_record}", flush=True)

    stats: dict = {}
    try:
        beamng_home = Path(config.runtime_home(args.runtime)).name
    except Exception:                       # noqa: BLE001
        beamng_home = ""
    try:
        from importlib.metadata import version as _pkg_version
        beamngpy_version = _pkg_version("beamngpy")
    except Exception:                       # noqa: BLE001
        beamngpy_version = ""
    extra = {
        "beamngpy_version": beamngpy_version,
        "beamng_home_name": beamng_home,
        "script_sha256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()).hexdigest(),
    }
    blob = build_snapshot(roads, map_name=map_name, map_source=map_source,
                          stats=stats, extra=extra)
    digest = write_snapshot(args.out, blob)
    summary = blob["summary"]
    print(f"[geometry] wrote {args.out}", flush=True)
    print(f"[geometry] roads={summary['roads']} "
          f"with_edges={summary['roads_with_edges']} "
          f"edge_rows={summary['edge_rows']} "
          f"finite_bound_rows={summary['finite_bound_rows']} "
          f"sha256={digest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
