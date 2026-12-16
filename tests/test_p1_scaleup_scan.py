"""Pure unit tests for the read-only P1 scaleup geometry scanner."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def tool():
    name = "_p1_scaleup_scan_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_scaleup_scan.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_schema_and_default_maps(tool):
    assert tool.SCHEMA == "native536-p1-scaleup-scan-v1"
    assert "industrial" in tool.DEFAULT_MAPS
    assert "italy" in tool.DEFAULT_MAPS
    assert "glow_city" in tool.DEFAULT_MAPS
    assert "gridmap_v2" not in tool.DEFAULT_MAPS


def test_failure_and_material_counts(tool):
    records = [
        {"geometry_ok": False, "material": "AsphaltRoad",
         "failures": ["length_below_500m", "overlapping_decalroad"]},
        {"geometry_ok": False, "material": "AsphaltRoad",
         "failures": ["length_below_500m", "min_dist_below_500m"]},
        {"geometry_ok": True, "material": "road_invisible",
         "failures": []},
    ]
    assert tool.failure_counts(records) == {
        "length": 2, "min_dist": 1, "overlapping_decalroad": 1}
    assert tool.material_counts(records) == {
        "AsphaltRoad": 2, "road_invisible": 1}


def test_summarize_records_filters_and_sorts_eligible(tool):
    records = [
        {"road_id": "20", "geometry_ok": False, "polyline_length_m": 999.0,
         "material": "x", "failures": ["bad"]},
        {"road_id": "10", "geometry_ok": True, "polyline_length_m": 800.0,
         "material": "a", "failures": []},
        {"road_id": "11", "geometry_ok": True, "polyline_length_m": 800.0,
         "material": "a", "failures": []},
        {"road_id": "12", "geometry_ok": True, "polyline_length_m": 1200.0,
         "material": "b", "failures": []},
    ]
    out = tool.summarize_records("hirochi_raceway", records)
    assert out["map"] == "hirochi_raceway"
    assert out["roads_total"] == 4
    assert out["roads_geometry_ok"] == 3
    assert [r["road_id"] for r in out["eligible"]] == ["12", "10", "11"]
    assert out["failure_counts"] == {"bad": 1}
    assert out["material_counts"] == {"a": 2, "b": 1, "x": 1}
    # Summary copies records; mutating output must not mutate inputs.
    out["eligible"][0]["road_id"] = "changed"
    assert records[3]["road_id"] == "12"


def test_summarize_records_handles_missing_length(tool):
    records = [
        {"road_id": "1", "geometry_ok": True, "failures": []},
        {"road_id": "2", "geometry_ok": True, "polyline_length_m": 1.0,
         "failures": []},
    ]
    out = tool.summarize_records("italy", records)
    assert [r["road_id"] for r in out["eligible"]] == ["2", "1"]
