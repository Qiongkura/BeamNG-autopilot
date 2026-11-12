"""`beamng_autopilot.drive.scene`: strict scenario-reference geometry.

The reference must stop where the generated road stops.  A fixed +80 m
window claims road that does not exist and lets the strict lateral gate
trust it (TRANSITION_20261107 §6.3); `scenario_reference_exhausted` is the
runtime half of the same contract.
"""

from __future__ import annotations

import json

import numpy as np

from beamng_autopilot.drive import scene as drive_scene


def test_scenario_reference_clips_to_declared_scene_extent(tmp_path):
    scene = {"scene": {
        "mid": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
        "lines": [{"role": "left",
                   "nodes": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0],
                             [30.0, 0.0, 0.0]]}]}}
    p = tmp_path / "scene.json"
    p.write_text(json.dumps(scene), encoding="utf-8")
    ref = drive_scene._scenario_road_reference(
        str(p), np.array([0.0, 0.0, 0.0]))
    assert ref is not None and len(ref) >= 4
    # the generated road stops at x=30; the reference must not claim +80m
    assert float(ref[:, 0].max()) <= 30.0 + 1e-6


def test_scenario_reference_without_line_nodes_keeps_fixed_window(tmp_path):
    scene = {"scene": {"mid": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0]}}
    p = tmp_path / "scene.json"
    p.write_text(json.dumps(scene), encoding="utf-8")
    ref = drive_scene._scenario_road_reference(
        str(p), np.array([0.0, 0.0, 0.0]))
    assert ref is not None
    # no node extent and no length_m: legacy -10..+80 window
    assert float(ref[:, 0].max()) > 40.0


def test_scenario_reference_uses_declared_length_without_nodes(tmp_path):
    scene = {"scene": {"mid": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
                       "length_m": 30.0}}
    p = tmp_path / "scene.json"
    p.write_text(json.dumps(scene), encoding="utf-8")
    ref = drive_scene._scenario_road_reference(
        str(p), np.array([0.0, 0.0, 0.0]))
    assert ref is not None
    assert float(ref[:, 0].max()) <= 30.0 + 1e-6
    assert drive_scene._scenario_along_extent(scene) == 30.0


def test_scenario_invalid_declared_length_is_ignored():
    for bad in (0, -5, "x", None):
        scene = {"scene": {"mid": [0.0, 0.0, 0.0],
                           "dir": [1.0, 0.0, 0.0], "length_m": bad}}
        assert drive_scene._scenario_along_extent(scene) is None
    # nodes win over a declared length when both exist
    scene = {"scene": {"mid": [0.0, 0.0, 0.0], "dir": [1.0, 0.0, 0.0],
                       "length_m": 100.0,
                       "lines": [{"nodes": [[0, 0, 0], [20, 0, 0]]}]}}
    assert drive_scene._scenario_along_extent(scene) == 20.0


def test_scenario_reference_exhausted_at_scene_end():
    ref = np.column_stack([np.arange(0.0, 31.0), np.zeros(31)])
    assert not drive_scene.scenario_reference_exhausted(ref, [10.0, 0.0])
    assert not drive_scene.scenario_reference_exhausted(ref, [27.0, 0.0])
    assert drive_scene.scenario_reference_exhausted(ref, [29.5, 0.0])
    assert drive_scene.scenario_reference_exhausted(ref, [31.0, 0.0])
    assert drive_scene.scenario_reference_exhausted(None, [0.0, 0.0])
