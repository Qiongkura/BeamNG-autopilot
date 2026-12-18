"""A completed job and a usable range observation are distinct contracts."""
from __future__ import annotations

import pytest

from beamng_autopilot.runtime import RangeSample, range_quality


def sample(lidar=True, lua=True, **kw):
    return RangeSample(meta={"source_valid": {"lidar": lidar, "lua": lua},
                             "source_poll_started_t": 1.0, **kw})


def test_receipts_are_mandatory_for_tech_but_explicitly_legacy_otherwise():
    assert range_quality(RangeSample()).state == "legacy"
    assert not range_quality(RangeSample(), require_sources=True).usable
    assert not range_quality(sample(), require_sources=True).usable
    assert not range_quality(sample()).usable
    assert range_quality(sample(lua=False)).reason == "lidar"
    assert range_quality(sample(lidar=False)).reason == "lua"
    assert range_quality(sample(source_errors={"lidar_fusion": "boom"})).state == "single"
    assert not range_quality(sample(source_errors={"unknown": "boom"})).usable


@pytest.mark.parametrize("value", [
    None, object(), sample(False, False), sample(1, 0),
    RangeSample(meta={"source_errors": {"lua": "gone"}}),
    RangeSample(meta={"source_valid": None}), RangeSample(meta=None),
    sample(source_poll_started_t=float("nan")), sample(source_poll_started_t=float("inf")),
    sample(source_poll_started_t=True), sample(source_poll_started_t=-1),
    RangeSample(ray_hits=[(float("nan"), 1)]), RangeSample(ray_hits=[(1,)]),
    RangeSample(obstacles=None), RangeSample(obstacles=[object()]),
])
def test_invalid_results_never_clear_a_wall(value):
    assert not range_quality(value).usable


@pytest.mark.parametrize("bad", [
    {"schema": None}, {"schema": "unversioned"}, {"source_errors": None},
    {"lidar_bumper_m": None}, {"lidar_bumper_m": float("nan")}, {"lidar_bumper_m": -1.},
    {"source_started_t": {}}, {"source_started_t": {"lidar": 1.5, "lua": 1.1}},
    {"fetch_finished_t": float("nan")}, {"finite_cloud_points": 0},
    {"finite_cloud_points": True}, {"lua_fan": {"ok": 1}}, {"scan_radius_m": 0.},
    {"scan_radius_m": float("inf")}, {"source_poll_started_t": 1 << 2000},
])
def test_booleans_alone_cannot_prove_tech_coverage(bad):
    s = sample(schema="range-timing-v1", source_errors={},
               source_started_t={"lidar": 1., "lua": 1.1},
               fetch_finished_t=1.2, finite_cloud_points=1, scan_radius_m=55.,
               lua_fan={"ok": True})
    assert range_quality(s, require_sources=True).state == "valid"
    s.meta.update(bad)
    assert not range_quality(s, require_sources=True).usable
