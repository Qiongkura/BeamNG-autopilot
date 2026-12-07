"""Tech LiDAR obstacle pipeline regression (pure logic, no game).

Covers the ground-removal clustering (``lidar_obstacles``), the fusion
rules in ``merge_obstacles`` (lidar boxes merge with vehicles / walls) and
the centroid velocity tracker (``LidarClusterTracker``).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from beamng_autopilot.perception import (
    LidarClusterTracker,
    Obstacle,
    _cluster_points,
    _principal_axis,
    downsample_cloud,
    lidar_obstacles,
    merge_obstacles,
)


def _ground_ring(ox=0.0, oy=0.0, r0=4.0, r1=30.0, z=0.0, step=1.0):
    """Dense flat ground ring around the ego at height ``z``."""
    pts = []
    for r in np.arange(r0, r1, step):
        for ang in np.arange(0.0, 360.0, 5.0):
            a = math.radians(ang)
            pts.append((ox + r * math.cos(a), oy + r * math.sin(a), z))
    return np.asarray(pts, dtype=float)


def _box_wall(x0, x1, y, z=1.5, step=0.7):
    pts = []
    for x in np.arange(x0, x1, step):
        pts.append((x, y, z))
        pts.append((x, y, z + 0.8))
    return np.asarray(pts, dtype=float)


class TestDownsample:
    def test_small_cloud_untouched(self):
        c = np.zeros((10, 3))
        assert downsample_cloud(c, max_points=100).shape == (10, 3)

    def test_big_cloud_capped(self):
        rng = np.random.default_rng(0)
        c = rng.uniform(0.0, 50.0, size=(5000, 3))
        out = downsample_cloud(c, max_points=500)
        assert len(out) <= 500

    @staticmethod
    def _sort_based(points, max_points, voxel):
        """The original selection: sort every packed key, keep the first."""
        kx = np.floor(points[:, 0] / voxel).astype(np.int64)
        ky = np.floor(points[:, 1] / voxel).astype(np.int64)
        keys = (kx << 32) | (ky & 0xFFFFFFFF)
        sampled = points[np.unique(keys, return_index=True)[1]]
        if len(sampled) > max_points:
            sampled = sampled[::int(np.ceil(len(sampled) / max_points))][:max_points]
        return sampled

    @pytest.mark.parametrize("voxel", [0.75, 1.0, 2.0])
    def test_keeps_the_same_points_in_the_same_order_as_sorting(self, voxel):
        """One point per cell: the first in cloud order, cells in key order.

        The fast path collects the first point per cell on the small cell
        grid; this pins it to the sort-based selection it replaced.
        """
        rng = np.random.default_rng(1)
        # points far denser than the cells, so many share a cell
        cloud = rng.uniform(-20.0, 20.0, size=(20000, 3))
        out = downsample_cloud(cloud, max_points=3000, voxel=voxel)
        ref = self._sort_based(cloud, 3000, voxel)
        np.testing.assert_array_equal(out, ref)

    def test_negative_cell_coordinates_keep_their_key_order(self):
        """Negative cell y packs as unsigned, which the fast path must copy."""
        rng = np.random.default_rng(2)
        cloud = rng.uniform(-900.0, -800.0, size=(15000, 3))
        out = downsample_cloud(cloud, max_points=3000, voxel=0.75)
        ref = self._sort_based(cloud, 3000, 0.75)
        np.testing.assert_array_equal(out, ref)

    def test_spread_cloud_takes_the_sort_based_path(self):
        """A cloud too spread out for the small grid falls back to sorting."""
        rng = np.random.default_rng(3)
        cloud = np.vstack([rng.uniform(-100.0, 100.0, (5000, 3)),
                           rng.uniform(1e6, 1e6 + 100.0, (5000, 3))])
        out = downsample_cloud(cloud, max_points=3000, voxel=0.75)
        ref = self._sort_based(cloud, 3000, 0.75)
        np.testing.assert_array_equal(out, ref)

    def test_cap_still_applies_after_the_cell_pick(self):
        rng = np.random.default_rng(4)
        cloud = rng.uniform(0.0, 60.0, size=(20000, 3))
        assert len(downsample_cloud(cloud, max_points=200, voxel=0.5)) == 200


class TestClusterAxis:
    """The obstacle's orientation is the axis the lengths were measured on."""

    BLOB_CENTRES = ((0.0, 0.0), (40.0, 0.0), (0.0, 40.0))

    @staticmethod
    def _blobs(seed=7):
        rng = np.random.default_rng(seed)
        pts = []
        for cx, cy in ((0.0, 0.0), (40.0, 0.0), (0.0, 40.0)):
            pts += [(float(x), float(y)) for x, y in
                    rng.normal((cx, cy), 0.4, (25, 2))]
        return pts

    def test_axis_matches_the_principal_axis(self):
        """One box per blob, each turned the way its points are spread.

        The clustering walks the grid, so it hands its points to the axis
        computation in another order than the cloud was built in; the
        sum then differs in the last bit, so the directions are compared
        as parallel (either sign) rather than bit for bit.
        """
        pts = self._blobs()
        boxes = _cluster_points(pts)
        assert len(boxes) == 3
        for box in boxes:
            near = min(self.BLOB_CENTRES, key=lambda c: math.hypot(
                box.x - c[0], box.y - c[1]))
            comp = [p for p in pts
                    if math.hypot(p[0] - near[0], p[1] - near[1]) < 3.0]
            expected = _principal_axis(comp)
            assert abs(float(np.dot(box.axis, expected))) > 1.0 - 1e-9

    def test_axis_computed_once_per_component(self, monkeypatch):
        """Lengths and orientation come from one eigen decomposition.

        They used to be computed separately from the same points, which
        cost a second decomposition per component and could, after a
        change to only one of the two, make the box disagree with the
        extent published for it.
        """
        calls = []
        real = np.linalg.eigh

        def spy(m):
            calls.append(1)
            return real(m)

        monkeypatch.setattr(np.linalg, "eigh", spy)
        boxes = _cluster_points(self._blobs())
        assert len(boxes) == 3
        assert len(calls) == 3

    def test_wall_split_segments_keep_the_wall_axis(self):
        """A long thin wall split into segments: every segment lies on it."""
        wall = [(float(x), 3.0 + 0.5 * x) for x in np.arange(0.0, 30.0, 0.3)]
        wall_dir = np.array([1.0, 0.5]) / math.hypot(1.0, 0.5)
        boxes = _cluster_points(wall, split_walls=True)
        assert len(boxes) >= 2
        for box in boxes:
            # distance from the wall line y = 3 + 0.5x, i.e. 0.5x - y + 3 = 0
            dist = abs(0.5 * box.x - box.y + 3.0) / math.hypot(0.5, 1.0)
            assert dist < 0.2
            assert box.label == "wall"
            # the axis sign is arbitrary; the direction is the wall's
            assert abs(float(np.dot(box.axis, wall_dir))) > 1.0 - 1e-9
        assert all(box.category == "raycast" for box in boxes)


class TestLidarObstacles:
    def test_flat_ground_is_removed(self):
        ground = _ground_ring(z=0.0)
        cloud = np.vstack([ground, _box_wall(10.0, 16.0, 6.0, z=1.5)])
        boxes = lidar_obstacles(cloud, (0.0, 0.0, 0.3), radius=45.0,
                                self_rect=(3.0, 1.5, 0.0))
        # the wall is the only above-ground object
        assert len(boxes) == 1, boxes
        b = boxes[0]
        assert b.category == "lidar"
        assert abs(b.x - 13.0) < 2.0 and abs(b.y - 6.0) < 2.0
        assert b.half_len > 2.0  # wall footprint, not a speck

    def test_self_points_removed(self):
        # points inside the ego footprint must not become obstacles; the
        # far cluster needs ground hits in its bin to survive (the local
        # ground reference comes from the road surface below it)
        rng = np.random.default_rng(1)
        far_ground = np.column_stack([
            rng.uniform(27.0, 33.0, 300), rng.uniform(-2.0, 2.0, 300),
            rng.normal(0.0, 0.03, 300)])
        far_obj = np.array([[30.0, 0.0, 2.0], [30.0, 0.5, 2.0],
                            [30.5, 0.0, 2.0], [30.5, 0.5, 2.0],
                            [30.0, 0.0, 1.5], [30.0, 0.5, 1.5],
                            [30.5, 0.0, 1.5], [30.5, 0.5, 1.5]])
        cloud = np.vstack([far_ground, far_obj])
        boxes = lidar_obstacles(cloud, (0.0, 0.0, 0.3), radius=45.0,
                                self_rect=(3.0, 1.5, 0.0))
        assert len(boxes) == 1
        assert math.hypot(boxes[0].x, boxes[0].y) > 20.0

    def test_empty_and_garbage_inputs(self):
        assert lidar_obstacles(np.empty((0, 3)), (0.0, 0.0, 0.3)) == []
        assert lidar_obstacles(np.full((5, 3), np.nan), (0.0, 0.0, 0.3)) == []


class TestMergeLidar:
    def test_lidar_vehicle_merges_with_registry_vehicle(self):
        lua = Obstacle(x=10.0, y=0.0, half_w=1.0, half_h=2.2,
                       category="vehicle", velocity=np.array([5.0, 0.0]),
                       heading=0.0, vehicle_id="veh-1")
        lid = Obstacle(x=11.0, y=0.2, half_w=1.1, half_h=1.1,
                       category="lidar")
        out = merge_obstacles([lua, lid])
        assert len(out) == 1
        assert out[0].velocity is not None  # registry velocity survives

    def test_lidar_wall_merges_with_raycast_wall(self):
        ray = Obstacle(x=20.0, y=0.0, half_w=4.0, half_h=0.5,
                       category="raycast", label="wall")
        lid = Obstacle(x=21.0, y=0.0, half_w=3.5, half_h=0.5,
                       category="lidar", label="wall")
        out = merge_obstacles([ray, lid])
        assert len(out) == 1

    def test_wall_never_merges_with_vehicle(self):
        wall = Obstacle(x=20.0, y=0.0, half_w=2.0, half_h=2.0,
                        category="wall", label="wall")
        veh = Obstacle(x=21.0, y=0.0, half_w=2.3, half_h=1.1,
                       category="vehicle")
        assert len(merge_obstacles([wall, veh])) == 2


class TestLidarClusterTracker:
    def _boxes(self, xy):
        return [Obstacle(x=x, y=y, half_w=1.0, half_h=1.0,
                         category="lidar") for x, y in xy]

    def test_moving_cluster_gets_velocity(self):
        tr = LidarClusterTracker(min_matches=2)
        t = 100.0
        tr.update(self._boxes([(10.0, 0.0)]), t)
        tr.update(self._boxes([(10.5, 0.0)]), t + 0.1)   # 5 m/s
        tr.update(self._boxes([(11.0, 0.0)]), t + 0.2)   # 5 m/s
        boxes = self._boxes([(11.5, 0.0)])
        tr.update(boxes, t + 0.3)
        assert boxes[0].velocity is not None
        # EMA (k=0.5) converges toward 5 m/s within a few polls
        assert boxes[0].velocity[0] == pytest.approx(5.0, abs=1.5)

    def test_static_cluster_gets_no_velocity(self):
        tr = LidarClusterTracker(min_matches=2)
        t = 100.0
        for i in range(4):
            boxes = self._boxes([(10.0, 0.0)])
            tr.update(boxes, t + i * 0.1)
        assert boxes[0].velocity is None  # jitter stays below min_speed

    def test_slow_jitter_phantom_is_filtered(self):
        # a static object whose centroid wanders ~1 m/s (voxel resampling
        # jitter) must not be reported as a moving vehicle
        tr = LidarClusterTracker(min_matches=2, min_speed=2.0)
        t = 100.0
        seq = [(10.0, 0.0), (10.05, 0.02), (10.08, -0.01), (10.02, 0.03)]
        for i, xy in enumerate(seq):
            boxes = self._boxes([xy])
            tr.update(boxes, t + i * 0.2)
        assert boxes[0].velocity is None

    def test_new_cluster_has_no_velocity_yet(self):
        tr = LidarClusterTracker(min_matches=2)
        boxes = self._boxes([(10.0, 0.0)])
        tr.update(boxes, 100.0)
        assert boxes[0].velocity is None

    def test_teleport_gets_no_phantom_velocity(self):
        tr = LidarClusterTracker(min_matches=1, ttl_s=1.0)
        tr.update(self._boxes([(10.0, 0.0)]), 100.0)
        tr.update(self._boxes([(30.0, 0.0)]), 101.5)  # 20 m jump: new track
        boxes = self._boxes([(30.0, 0.0)])
        tr.update(boxes, 102.0)
        # the jump must not look like a 40 m/s vehicle
        assert boxes[0].velocity is None \
            or math.hypot(*boxes[0].velocity) < 1.0