"""Only measured elevated LiDAR cells must reach the swept-path guard."""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.fsd_stack import _fuse_lidar_corridor
from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planner.obstacles import path_grid_clearance_m


def test_only_elevated_hits_stamp_the_grid_and_only_the_executed_arc_is_blocked():
    grid = OccupancyGrid(60, 60, .5, origin=(0., 0.), heading=0.)
    grid.drivable[:] = 1.
    hits = [(3., 0.), (5.71, 0.), (5.71, .1), (2.8, 0.)]
    timing = dict(lidar_corridor_start=1, lidar_corridor_points=2)
    assert _fuse_lidar_corridor(grid, hits, timing) == 2
    assert grid.obstacle[grid.world_to_cell(5.71, 0.)]
    assert grid.occupancy[grid.world_to_cell(5.71, 0.)] >= .9
    assert not grid.obstacle[grid.world_to_cell(3., 0.)]
    assert np.all(grid.drivable == 1.)
    straight = np.array([[0., 0.], [10., 0.]])
    away = np.array([[0., 0.], [1., 0.], [2., 2.], [3., 8.]])
    assert 2.9 < path_grid_clearance_m(straight, grid, from_bumper=True) < 4.
    assert np.isinf(path_grid_clearance_m(away, grid, from_bumper=True))


@pytest.mark.parametrize("first,count", [(-1, 1), (0, 2), (1, 1), (0, True), (0, -1)])
def test_malformed_sensor_slice_cannot_claim_a_valid_grid(first, count):
    grid = OccupancyGrid(60, 60, .5, origin=(0., 0.), heading=0.)
    with pytest.raises(ValueError):
        _fuse_lidar_corridor(grid, [(5., 0.)],
                             dict(lidar_corridor_start=first, lidar_corridor_points=count))
    assert not grid.obstacle.any()


def test_legacy_and_unfiltered_returns_do_not_change_the_grid():
    grid = OccupancyGrid(60, 60, .5, origin=(0., 0.), heading=0.)
    assert _fuse_lidar_corridor(grid, [(2., 0.)], {}) == 0
    assert not grid.obstacle.any()
