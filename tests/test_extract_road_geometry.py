"""Pure unit tests for the read-only road geometry snapshot extractor."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def tool():
    name = "_extract_road_geometry_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_extract_road_geometry.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _roads():
    return {
        "roadA": {
            "lanesLeft": 1, "lanesRight": 1, "name": "A",
            "edges": [
                {"middle": [0.0, 0.0, 1.0], "left": [0.0, 3.0, 1.0],
                 "right": [0.0, -3.0, 1.0]},
                {"middle": [10.0, 0.0, 1.0], "left": [10.0, 3.0, 1.0],
                 "right": [10.0, -3.0, 1.0]},
            ],
        },
        "roadB": {"edges": []},
    }


def test_roadmap_summary_counts_edges_and_bounds(tool):
    summary = tool.roadmap_summary(_roads())
    assert summary == {
        "roads": 2, "roads_with_edges": 1, "edge_rows": 2,
        "finite_bound_rows": 2,
    }
    with pytest.raises(tool.ExtractError):
        tool.roadmap_summary({})
    with pytest.raises(tool.ExtractError):
        tool.roadmap_summary({"r": {"edges": []}})


def test_snapshot_sanitizes_nonfinite_and_refuses_empty(tool):
    roads = _roads()
    roads["roadA"]["edges"][0]["left"] = [0.0, float("nan"), 1.0]
    stats: dict = {}
    blob = tool.build_snapshot(roads, map_name=tool.MAP_NAME,
                               map_source="session.get_current().level",
                               stats=stats,
                               extra={"script_sha256": "x"})
    assert blob["schema"] == tool.SNAPSHOT_SCHEMA
    assert blob["map"] == tool.MAP_NAME
    assert blob["sanitize"]["nonfinite_sanitized"] == 1
    assert blob["roads"]["roadA"]["edges"][0]["left"][1] is None
    assert blob["summary"]["finite_bound_rows"] == 1
    assert len(blob["snapshot_content_sha256"]) == 64
    # valid JSON, no NaN literal
    json.dumps(blob, allow_nan=False)
    with pytest.raises(tool.ExtractError):
        tool.build_snapshot({}, map_name=tool.MAP_NAME,
                            map_source="x", stats={})


def test_write_snapshot_refuses_overwrite(tool, tmp_path):
    out = tmp_path / "geom.json"
    blob = tool.build_snapshot(_roads(), map_name=tool.MAP_NAME,
                               map_source="session", stats={})
    digest = tool.write_snapshot(out, blob)
    assert len(digest) == 64
    assert out.is_file()
    with pytest.raises(tool.ExtractError):
        tool.write_snapshot(out, blob)


def test_canonical_hash_is_order_independent(tool):
    a = {"b": 1, "a": [1, 2]}
    b = {"a": [1, 2], "b": 1}
    assert tool.canonical_sha256(a) == tool.canonical_sha256(b)
    with pytest.raises(ValueError):
        tool.canonical_sha256({"bad": float("nan")})
