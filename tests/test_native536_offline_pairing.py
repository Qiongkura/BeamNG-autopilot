"""Unit tests for the read-only native536 pairing diagnostic.

The replay itself is deliberately not run here: these tests must not load a
checkpoint, import the model stack, or connect to BeamNG.
"""
from __future__ import annotations

import hashlib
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
    name = "_native536_offline_pairing_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_offline_pairing.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_model_specs_are_named_and_repo_relative(tool):
    paths = tool.models(["deployed=logs/m5_seg/seg_model/best.pt"])
    assert paths == {"deployed": ROOT / "logs/m5_seg/seg_model/best.pt"}
    with pytest.raises(SystemExit):
        tool.models(["missing_separator"])
    with pytest.raises(SystemExit):
        tool.models(["x=a", "x=b"])


def test_frame_inventory_rejects_missing_or_unexpected_conditions(tool, tmp_path):
    expected = {"gridmap_test.frames": 2}
    condition = tmp_path / "gridmap_test.frames"
    condition.mkdir()
    (condition / "frame_00000.npz").write_bytes(b"a")
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.frame_files(tmp_path, expected)
    (condition / "frame_00001.npz").write_bytes(b"b")
    files = tool.frame_files(tmp_path, expected)
    assert [p.name for p in files["gridmap_test.frames"]] == [
        "frame_00000.npz", "frame_00001.npz"]
    (tmp_path / "gridmap_extra.frames").mkdir()
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.frame_files(tmp_path, expected)


def test_input_hash_is_path_and_byte_sensitive(tool, tmp_path):
    condition = tmp_path / "gridmap_test.frames"
    condition.mkdir()
    frame = condition / "frame_00000.npz"
    frame.write_bytes(b"one")
    files = {"gridmap_test.frames": [frame]}
    first = tool.input_identity(files)
    assert first["frames"] == 1
    frame.write_bytes(b"two")
    assert tool.input_identity(files)["sha256"] != first["sha256"]
    renamed = condition / "frame_00001.npz"
    frame.rename(renamed)
    assert tool.input_identity(
        {"gridmap_test.frames": [renamed]})["sha256"] != first["sha256"]


def _result(tool, total=2):
    return {
        "total_frames": total,
        "overall_markings_present_rate": 0.5,
        "overall_raw_spawn_usable_rate": 0.25,
        "overall_plc_placement_unlock_rate": 0.5,
        "overall_usable_lane_rate": 0.5,
        "overall_two_sided_rate": 0.25,
        "overall_width_mean_m": 3.4,
        "overall_width_std_m": 0.1,
        "by_condition": {},
    }


def test_result_validation_fails_closed(tool):
    tool.validate_result(_result(tool), expected_total=2)
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.validate_result(_result(tool, total=1), expected_total=2)
    bad = _result(tool)
    bad["overall_usable_lane_rate"] = float("nan")
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.validate_result(bad, expected_total=2)


def test_markdown_is_explicitly_diagnostic(tool):
    row = _result(tool)
    row["by_condition"] = {"gridmap_test": {
        "n_frames": 2, "post_placement_usable_lane_rate": 0.5,
        "two_sided_measured_rate": 0.25, "mean_width_m": 3.4}}
    summary = {"completed": True, "input": {"frames": 2, "sha256": "abc"},
               "models": {"control": row}}
    text = tool.render(summary)
    assert "diagnostic only" in text
    assert "no promotion decision" in text
    assert "open-loop pairing diagnostic" in text
    assert "not dynamic closed-loop" in text
    assert "| control |" in text
    assert "gridmap_test" in text


def test_identity_record_excludes_mutable_status(tool):
    summary = {"completed": False, "models": {"old": {}}, "error": "bad",
               "input": {"frames": 2}, "diagnostic_only": True}
    assert tool.identity_record(summary) == {
        "input": {"frames": 2}, "diagnostic_only": True}


def test_semantic_head_is_part_of_source_identity(tool):
    identity = tool.source_identity()
    assert "semantic" in identity
    assert len(identity["semantic"]) == 64


def test_input_identity_matches_manifest_hash_convention(tool, tmp_path):
    frame = tmp_path / "frame_00000.npz"
    frame.write_bytes(b"payload")
    identity = tool.input_identity({"gridmap_test.frames": [frame]})
    expected_text = (f"{frame.resolve()}\t"
                     + hashlib.sha256(b"payload").hexdigest() + "\n")
    assert identity["sha256"] == hashlib.sha256(
        expected_text.encode("utf-8")).hexdigest()
