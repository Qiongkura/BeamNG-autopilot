"""Unit tests for the post-scaleup exclusion registry builder v6."""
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
    name = "_p1_scaleup_registry_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_scaleup_registry_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _npz(path: Path, val: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colour = np.full((2, 2, 3), val, dtype=np.uint8)
    label = np.zeros((2, 2), dtype=np.uint8)
    np.savez_compressed(path, colour=colour, label=label)


def _write_raw(root: Path, rel: str, map_name: str, cell: str,
               road_id: str, val: int = 10) -> Path:
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    cell_dir = d / cell
    _npz(cell_dir / "frame_00000.npz", val)
    meta = {
        "schema": "native536-p1-scaleup-collect-v1",
        "map": map_name,
        "cells": [{
            "cell": cell, "asset": "A", "stratum": "s1",
            "registry_target_id": "T1", "map": map_name,
            "road_id": road_id, "status": "collected",
            "requested": {"drive_in_lane": False},
        }],
        "frames": [{
            "cell": cell, "i": 0, "path": f"{cell}/frame_00000.npz",
            "pos": [1.0, 2.0, 3.0], "heading": 0.5,
            "t_wall": 123.0, "road_id_target": road_id,
            "road_id_live": road_id,
        }],
    }
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def _write_curated(root: Path, rel: str, *, asset: str, target: str,
                   stratum: str, map_name: str, road_id: str,
                   val: int = 20) -> Path:
    run = root / rel
    run.mkdir(parents=True, exist_ok=True)
    _npz(run / "frame_00000.npz", val)
    (run / "annotation.json").write_text(
        json.dumps({"label_source": "engine_verified"}), encoding="utf-8")
    meta = {
        "schema": "native536-p1-scaleup-curated-meta-v1",
        "asset": asset, "asset_role": f"asset_{asset.lower()}",
        "target_id": target, "stratum": stratum, "map_name": map_name,
        "road_id": road_id, "cell": run.name,
        "usage_policy": {"allowed_use": "test"},
        "frames": [{
            "frame_id": 0, "source_frame_index": 0,
            "pos": [3.0, 4.0], "heading": 0.1, "t_wall": 456.0,
            "source_path": "src/frame_00000.npz",
        }],
    }
    (run / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run


def _mini_root(tmp_path: Path, tool):
    root = tmp_path / "root"
    root.mkdir()
    base = {
        "schema": "native536-p1-exclusion-registry-v2",
        "sets": {"base_set": {
            "role": "base", "frame_count": 1, "maps": ["italy"],
            "road_ids_by_map": {"italy": ["1"]},
            "positions_by_map": {"italy": [[0.0, 0.0]]},
            "content_hashes": ["h0"], "file_hashes": ["f0"],
            "records": [{"map": "italy", "road_id": "1",
                         "pos": [0.0, 0.0], "image_sha": "h0",
                         "file_sha256": "f0"}],
        }},
        "union": {"frame_count": 1},
        "policy": {"min_spatial_distance_m": 500.0},
    }
    base_path = tmp_path / "base_registry.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    _write_raw(root, "logs/experiments/native536_p1/scaleup_20261216/"
                     "asset_a/raw_a", "italy", "cell_a", "111", 10)
    _write_raw(root, "logs/experiments/native536_p1/scaleup_20261216/"
                     "asset_b/raw_b", "hirochi_raceway", "cell_b", "222", 11)
    _write_curated(
        root, "logs/m5_seg/curated_p1_asset_a_20261216/run_a_demo",
        asset="A", target="T_A", stratum="s_a", map_name="italy",
        road_id="111", val=12)
    b_root = "logs/m5_seg/curated_p1_asset_b_20261216"
    _write_curated(root, f"{b_root}/run_b_dark_lowlight_train_italy",
                   asset="B", target="T_B1",
                   stratum="dark_background_lowlight_training",
                   map_name="italy", road_id="45157", val=13)
    _write_curated(
        root, f"{b_root}/run_b_right_dirt_shoulder_italy_45057_fwd",
        asset="B", target="T_B2", stratum="right_dirt_shoulder_negative",
        map_name="italy", road_id="45057", val=14)
    _write_curated(
        root, f"{b_root}/run_b_right_dirt_shoulder_italy_45057_rev",
        asset="B", target="T_B2", stratum="right_dirt_shoulder_negative",
        map_name="italy", road_id="45057", val=15)
    _write_curated(
        root, f"{b_root}/run_b_dark_lowlight_jungle_49495_jungle",
        asset="B", target="T_B3",
        stratum="dark_background_lowlight_training",
        map_name="jungle_rock_island", road_id="49495", val=16)
    config = {
        "clean_runs": [
            ("run_b_dark_lowlight_train_italy", 1),
            ("run_b_right_dirt_shoulder_italy_45057_fwd", 1),
            ("run_b_right_dirt_shoulder_italy_45057_rev", 1),
        ],
        "stopped_runs": [
            ("run_b_dark_lowlight_jungle_49495_jungle", 1),
        ],
        "expected_clean_total": 3,
        "curated_b_rel": b_root,
    }
    counts = {
        "scaleup_asset_a_sources": 1,
        "scaleup_asset_b_sources": 1,
        "scaleup_asset_a_curated_locked": 1,
        "scaleup_asset_b_clean_reused": 3,
        "scaleup_asset_b_stopped_jungle": 1,
    }
    return root, base_path, config, counts


def test_registry_v6_adds_scaleup_sets_and_preserves_base(tool, tmp_path):
    root, base_path, config, counts = _mini_root(tmp_path, tool)
    base_sha = _sha(base_path)
    blob = tool.build_registry_v6(
        root, script_path=ROOT / "scripts" /
        "m5_native536_p1_scaleup_registry_v2.py",
        base_registry_path=base_path, expected_base_sha=base_sha,
        expected_base_union_frames=1, expected_new_counts=counts,
        reuse_config=config)
    assert blob["schema"] == "native536-p1-exclusion-registry-v2"
    assert blob["supersedes"]["sha256"] == base_sha
    assert blob["supersedes"]["sets_preserved"] is True
    assert blob["sets"]["base_set"]["frame_count"] == 1
    for name, count in counts.items():
        assert blob["sets"][name]["frame_count"] == count
    assert blob["union"]["frame_count"] == 8
    assert blob["reserved_targets"]["status"] == "not_configured"
    assert blob["reserved_targets"]["validation"]["passed"] is False
    reuse = blob["scaleup_reuse"]
    assert reuse["frames_total"] == 3
    assert reuse["by_stratum"] == {
        "dark_background_lowlight_training": 1,
        "right_dirt_shoulder_negative": 2,
    }
    assert reuse["new_prereg_frozen"] is False
    assert len(reuse["clean_runs"]) == 3
    assert reuse["excluded_stop_loss_runs"][0]["not_for_training"] is True
    assert _sha(base_path) == base_sha

    out = tmp_path / "exclusion_registry_v6.json"
    digest, sidecar = tool.legacy.write_registry(out, blob)
    assert digest == _sha(out)
    assert digest in sidecar.read_text(encoding="utf-8")
    with pytest.raises(tool.RegistryError, match="refusing to overwrite"):
        tool.legacy.write_registry(out, blob)


def test_registry_v6_fail_closed_on_base_and_counts(tool, tmp_path):
    root, base_path, config, counts = _mini_root(tmp_path, tool)
    with pytest.raises(tool.RegistryError, match="SHA mismatch"):
        tool.build_registry_v6(
            root, script_path=Path(__file__),
            base_registry_path=base_path, expected_base_sha="0" * 64,
            expected_base_union_frames=1, expected_new_counts=counts,
            reuse_config=config)
    bad = dict(counts, scaleup_asset_a_sources=99)
    with pytest.raises(tool.RegistryError, match="frame_count"):
        tool.build_registry_v6(
            root, script_path=Path(__file__),
            base_registry_path=base_path,
            expected_base_sha=_sha(base_path),
            expected_base_union_frames=1, expected_new_counts=bad,
            reuse_config=config)
    with pytest.raises(tool.RegistryError, match="base union"):
        tool.build_registry_v6(
            root, script_path=Path(__file__),
            base_registry_path=base_path,
            expected_base_sha=_sha(base_path),
            expected_base_union_frames=2, expected_new_counts=counts,
            reuse_config=config)
