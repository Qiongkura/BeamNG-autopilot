"""Pure unit tests for the read-only P1 exclusion registry builder."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def tool():
    name = "_p1_exclusion_registry_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_exclusion_registry.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_npz(path: Path, *, colour=None, label=None, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "colour": (colour if colour is not None
                   else np.arange(12, dtype=np.uint8).reshape(2, 2, 3)),
        "label": (label if label is not None
                  else np.array([[0, 1], [1, 0]], dtype=np.uint8)),
    }
    if extra:
        arrays.update(extra)
    np.savez(path, **arrays)


def test_rid_and_map_normalisation(tool):
    assert tool.rid_norm("road30193") == "30193"
    assert tool.rid_norm("59537.0") == "59537"
    assert tool.rid_norm(59537) == "59537"
    assert tool.rid_norm(None) == ""
    assert tool.map_key("west_coast_usa") == "west_coast_usa"
    assert tool.map_key("", "run_t16_utah_a") == "utah"
    assert tool.map_key("", "run_native536_pool_east_a") == "east_coast_usa"
    assert tool.map_key("gridmap_dawn_clear.frames") == "gridmap_v2"
    assert tool.map_key("hirochi_raceway") == "hirochi_raceway"
    assert tool.map_key("JungleRockIsland") == "jungle_rock_island"
    assert tool.map_key("johnson_valley") == "johnson_valley"
    assert tool.map_key("small_island") == "small_island"
    assert tool.map_key("Industrial") == "industrial"
    assert tool.map_key("glow_city") == "glow_city"


def test_inspect_frame_hashes_and_pose(tool, tmp_path):
    frame = tmp_path / "frame_00007.npz"
    colour = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    label = np.array([[0, 1, 2, 0], [1, 1, 0, 2]], dtype=np.uint8)
    _write_npz(frame, colour=colour, label=label, extra={
        "pos": np.array([1.5, -2.25, 3.0]),
        "heading": np.array(0.5),
        "t": np.array(12.5),
        "source": np.array("P_noon_clear_0000.npz"),
    })
    out = tool.inspect_frame(frame, tmp_path)
    assert out["path"] == "frame_00007.npz"
    assert out["file_sha256"] == hashlib.sha256(
        frame.read_bytes()).hexdigest()
    assert out["image_sha"] == hashlib.sha256(
        np.ascontiguousarray(colour).tobytes()).hexdigest()
    assert out["label_sha"] == hashlib.sha256(
        np.ascontiguousarray(label).tobytes()).hexdigest()
    assert out["shape"] == [2, 4, 3]
    assert out["npz_pos"] == [1.5, -2.25]
    assert out["npz_heading"] == 0.5
    assert out["npz_t"] == 12.5
    assert out["npz_extra"]["source"] == "P_noon_clear_0000.npz"
    assert tool.frame_index(Path("frame_d00015.npz")) == "15"


def test_scene_resolver_resolves_ego_and_road(tool, tmp_path):
    (tmp_path / "logs/experiments/batch_x").mkdir(parents=True)
    (tmp_path / "logs/experiments/batch_x/scene_report.json").write_text(
        json.dumps({
            "map": "west_coast_usa",
            "scenes": {
                "known_line_a0s0": {
                    "ego_pos": [-10.0, 20.0, 3.0],
                    "generated": {"road_id": "59537.0"},
                }
            },
        }), encoding="utf-8")
    export_dir = tmp_path / "logs/experiments/export_1"
    scene_dir = export_dir / "m5auto_a0_known_line_a0s0" / "front_main"
    scene_dir.mkdir(parents=True)
    (export_dir / "export_report.json").write_text(json.dumps({
        "batch": "logs\\experiments\\batch_x",
        "map": "west_coast_usa",
    }), encoding="utf-8")
    cache = tool.SceneCache(tmp_path)
    hit = cache.resolve_dir(scene_dir)
    assert hit["map"] == "west_coast_usa"
    assert hit["ego_pos"] == [-10.0, 20.0]
    assert hit["road_id"] == "59537"
    assert hit["scene"] == "known_line_a0s0"
    # reclaim path also resolves without an export_report
    other = tmp_path / "logs/experiments/other/front_main"
    other.mkdir(parents=True)
    hit2 = cache.resolve_dir(other, {
        "batch": "logs/experiments/batch_x",
        "scene": "known_line_a0s0",
        "road_id": "59537.0",
    })
    assert hit2["ego_pos"] == [-10.0, 20.0]


def test_reserved_targets_validate_distance_and_overlap(tool, tmp_path):
    rf = tmp_path / "logs/experiments/shadow_fix"
    rf.mkdir(parents=True)
    (rf / "roadnet_utah.json").write_text(json.dumps({
        "nodes": [[0.0, 0.0], [10.0, 0.0], [1000.0, 0.0], [1010.0, 0.0]],
        "node_roads": ["1.0", "1.0", "2.0", "2.0"],
    }), encoding="utf-8")
    spec = {"targets": [
        {"id": "A1", "asset": "A", "stratum": "day", "map": "utah",
         "road_id": "2"},
        {"id": "B1", "asset": "B", "stratum": "night", "map": "utah",
         "road_id": "2"},
    ]}
    # duplicate reserved road id fails
    out = tool.enrich_reserved_targets(
        tmp_path, spec, {"utah": [[0.0, 5.0]]}, {"utah": {"1"}})
    assert out["status"] == "validation_failed"
    assert any("duplicate reserved road_id" in x
               for x in out["validation"]["failures"])

    # overlap with exclusion road id fails
    spec = {"targets": [{"id": "A1", "asset": "A", "stratum": "day",
                         "map": "utah", "road_id": "2"}]}
    out = tool.enrich_reserved_targets(
        tmp_path, spec, {"utah": [[1000.0, 0.0]]}, {"utah": {"2"}})
    t = out["targets"][0]
    assert t["road_id_overlap"] is True
    assert out["status"] == "validation_failed"

    # 10 m distance fails the 500 m gate
    out = tool.enrich_reserved_targets(
        tmp_path, spec, {"utah": [[990.0, 0.0]]}, {"utah": {"1"}})
    assert out["targets"][0]["min_distance_to_exclusions_m"] < tool.MIN_DIST_M
    assert out["status"] == "validation_failed"

    # far road passes and geometry is enriched
    out = tool.enrich_reserved_targets(
        tmp_path, spec, {"utah": [[0.0, 0.0]]}, {"utah": {"1"}})
    assert out["status"] == "locked"
    t = out["targets"][0]
    assert t["center"] == [1005.0, 0.0]
    assert t["bounds"] == [1000.0, 0.0, 1010.0, 0.0]
    assert t["radius_m"] == 5.0
    assert t["polyline_length_m"] == 10.0
    assert t["min_distance_to_exclusions_m"] >= tool.MIN_DIST_M


def test_reserved_target_rejects_overlapping_decalroads(tool, tmp_path):
    rf = tmp_path / "logs/experiments/shadow_fix"
    rf.mkdir(parents=True)
    target_nodes = [[1000.0 + 10.0 * i, 0.0] for i in range(10)]
    # road 11 hits exactly one of 10 target nodes -> 10% within 5 m
    (rf / "roadnet_utah.json").write_text(json.dumps({
        "nodes": target_nodes + [[1000.0, 0.0], [2000.0, 0.0],
                                 [5000.0, 0.0]],
        "node_roads": (["10.0"] * 10
                       + ["11.0", "11.0", "12.0"]),
    }), encoding="utf-8")
    spec = {"targets": [{
        "id": "A1", "asset": "A", "stratum": "day", "map": "utah",
        "road_id": "10"}]}
    out = tool.enrich_reserved_targets(
        tmp_path, spec, {"utah": [[0.0, 0.0]]}, {"utah": {"1"}})
    t = out["targets"][0]
    assert t["overlapping_decalroads"] == [{
        "road_id": "11", "fraction_nodes_within_5m": 0.1,
        "min_distance_m": 0.0}]
    assert out["status"] == "validation_failed"
    assert any("overlapping DecalRoad" in x
               for x in out["validation"]["failures"])

    # 1 of 20 nodes (5%) is below the 10% rejection threshold
    many_nodes = [[1000.0 + 10.0 * i, 0.0] for i in range(20)]
    (rf / "roadnet_utah.json").write_text(json.dumps({
        "nodes": many_nodes + [[1000.0, 0.0], [2000.0, 0.0]],
        "node_roads": ["10.0"] * 20 + ["11.0", "11.0"],
    }), encoding="utf-8")
    out2 = tool.enrich_reserved_targets(
        tmp_path, spec, {"utah": [[0.0, 0.0]]}, {"utah": {"1"}})
    assert out2["targets"][0]["overlapping_decalroads"] == []
    assert out2["status"] == "locked"


def test_reserved_target_v2_locked_start_and_prescreen_evidence(tool,
                                                               tmp_path):
    root = tmp_path
    net_dir = root / "logs/experiments/native536_p1"
    net_dir.mkdir(parents=True)
    nodes = [[0.0, 0.0], [10.0, 0.0],
             [1000.0, 0.0], [1010.0, 0.0], [1020.0, 0.0],
             [1030.0, 0.0]]
    (net_dir / "roadnet_utah.json").write_text(json.dumps({
        "nodes": nodes,
        "heights": [1.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "node_roads": ["1.0", "1.0", "2.0", "2.0", "2.0", "2.0"],
    }), encoding="utf-8")
    prescreen_dir = net_dir / "prescreen"
    prescreen_dir.mkdir(parents=True)
    report = prescreen_dir / "report.json"
    report.write_text(json.dumps({"schema": "prescreen"}), encoding="utf-8")
    report_sha = hashlib.sha256(report.read_bytes()).hexdigest()
    item = {
        "id": "A1", "asset": "A", "stratum": "day", "map": "utah",
        "road_id": "2", "start_node_index": 3, "start_direction": 1,
        "prescreen_report": "logs/experiments/native536_p1/prescreen/report.json",
        "prescreen_sha256": report_sha,
        "prescreen": {"candidate_id": "utah:2"},
    }
    out = tool.enrich_reserved_targets(
        root, {"targets": [item]}, {"utah": [[0.0, 0.0]]},
        {"utah": {"1"}}, schema=tool.SCHEMA_V2)
    assert out["status"] == "locked", out["validation"]
    t = out["targets"][0]
    assert t["start_node_index"] == 3
    assert t["start_direction"] == 1
    assert t["start_node_xy"] == [1010.0, 0.0]
    assert t["start_z"] == 3.0
    assert t["start_heading"] == pytest.approx(0.0)
    assert t["start_edge_neighbor_index"] == 4
    assert t["start_edge_kind"] == "adjacent"
    assert t["prescreen_evidence"]["verified"] is True
    assert t["prescreen"] == {"candidate_id": "utah:2"}
    assert out["policy"]["locked_start_pose_required"] is True

    # missing start pose or evidence fails v2 validation
    bad_missing = dict(item)
    bad_missing.pop("start_node_index")
    out2 = tool.enrich_reserved_targets(
        root, {"targets": [bad_missing]}, {"utah": [[0.0, 0.0]]},
        {"utah": {"1"}}, schema=tool.SCHEMA_V2)
    assert out2["status"] == "validation_failed"
    assert any("missing locked start" in x
               for x in out2["validation"]["failures"])
    # either locked-start field alone must fail v2 validation
    for key in ("start_node_index", "start_direction"):
        partial = dict(item)
        partial.pop(key)
        out_partial = tool.enrich_reserved_targets(
            root, {"targets": [partial]}, {"utah": [[0.0, 0.0]]},
            {"utah": {"1"}}, schema=tool.SCHEMA_V2)
        assert out_partial["status"] == "validation_failed"
        assert any("missing locked start" in x
                   for x in out_partial["validation"]["failures"])
    bad_ev = dict(item, prescreen_sha256="0" * 64)
    out3 = tool.enrich_reserved_targets(
        root, {"targets": [bad_ev]}, {"utah": [[0.0, 0.0]]},
        {"utah": {"1"}}, schema=tool.SCHEMA_V2)
    assert out3["status"] == "validation_failed"
    assert any("sha mismatch" in x
               for x in out3["validation"]["failures"])
    # start node belonging to another road fails
    bad_start = dict(item, start_node_index=1)
    out4 = tool.enrich_reserved_targets(
        root, {"targets": [bad_start]}, {"utah": [[0.0, 0.0]]},
        {"utah": {"1"}}, schema=tool.SCHEMA_V2)
    assert out4["status"] == "validation_failed"
    assert any("belongs to road" in x
               for x in out4["validation"]["failures"])
    # a map absent from all exclusion sets passes with an explicit vacuous flag
    hirochi_path = root / "logs/experiments/native536_p1/roadnet_hirochi_raceway.json"
    hirochi_path.write_text(json.dumps({
        "nodes": [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]],
        "heights": [1.0, 1.0, 1.0],
        "node_roads": ["7.0", "7.0", "7.0"],
    }), encoding="utf-8")
    new_item = dict(item, map="hirochi_raceway", road_id="7",
                    start_node_index=1, start_direction=1)
    out5 = tool.enrich_reserved_targets(
        root, {"targets": [new_item]}, {"utah": [[0.0, 0.0]]},
        {"utah": {"1"}}, schema=tool.SCHEMA_V2)
    assert out5["status"] == "locked", out5["validation"]
    assert out5["targets"][0]["no_same_map_exclusions"] is True
    assert out5["targets"][0]["min_distance_to_exclusions_m"] is None
    # partial exclusion metadata (map has IDs but no positions) still fails
    out6 = tool.enrich_reserved_targets(
        root, {"targets": [new_item]}, {}, {"hirochi_raceway": {"9"}},
        schema=tool.SCHEMA_V2)
    assert out6["status"] == "validation_failed"
    assert any("no same-map exclusion positions" in x
               for x in out6["validation"]["failures"])


def test_write_registry_refuses_overwrite_and_writes_sidecar(tool, tmp_path):
    out = tmp_path / "registry.json"
    blob = {"schema": tool.SCHEMA, "b": 1, "a": [2]}
    digest, sidecar = tool.write_registry(out, blob)
    assert len(digest) == 64
    assert sidecar.read_text(encoding="utf-8").startswith(digest)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == tool.SCHEMA
    with pytest.raises(tool.RegistryError):
        tool.write_registry(out, blob)


def test_set_summary_aggregates_maps_roads_positions(tool):
    records = [
        {"map": "utah", "road_id": "1", "pos": [0, 0],
         "image_sha": "a", "file_sha256": "f1"},
        {"map": "utah", "road_id": "2", "pos": [5, 5],
         "image_sha": "b", "file_sha256": "f2"},
        {"map": "east_coast_usa", "road_id": "1", "pos": None,
         "image_sha": "a", "file_sha256": "f3"},
    ]
    summary = tool._set_summary(records, role="test")
    assert summary["frame_count"] == 3
    assert summary["maps"] == ["east_coast_usa", "utah"]
    assert summary["road_ids_by_map"] == {
        "east_coast_usa": ["1"], "utah": ["1", "2"]}
    assert summary["positions_by_map"] == {"utah": [[0, 0], [5, 5]]}
    assert summary["content_hashes"] == ["a", "a", "b"]
    assert summary["file_hashes"] == ["f1", "f2", "f3"]
