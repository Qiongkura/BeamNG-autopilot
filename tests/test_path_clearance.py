# -*- coding: utf-8 -*-
"""Offline regression for path clearance helpers (raw-hit + grid)."""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planner import (
    path_forward_clearance_m,
    path_grid_clearance_m,
)


def _grid_with_obstacle(ox: float, oy: float) -> OccupancyGrid:
    """60x60 grid, res 0.5, ego at world (30,30) heading 0."""
    g = OccupancyGrid(60, 60, 0.5, origin=(30.0, 30.0), heading=0.0)
    # occupy a cell at world (ox, oy): world (x,y) -> ego (x-30, y-30)
    # grid row 0 is forward (+x), col 0 is left (+y); row = (extent-ex)/res
    # but simplest: mark via world_to_cell
    cell = g.world_to_cell(ox, oy)
    assert cell is not None
    g.obstacle[cell] = 1
    g.occupancy[cell] = 1.0
    return g


class TestPathGridClearance:
    def test_empty_grid_infinite(self):
        g = OccupancyGrid(60, 60, 0.5, origin=(30.0, 30.0), heading=0.0)
        path = np.array([[30, 30], [40, 30]], dtype=float)
        assert np.isinf(path_grid_clearance_m(path, g))

    def test_wall_ahead_returns_distance(self):
        # obstacle at world (37, 30), path along +x from (30,30)
        g = _grid_with_obstacle(37.0, 30.0)
        path = np.array([[30, 30], [45, 30]], dtype=float)
        c = path_grid_clearance_m(path, g)
        assert 6.0 < c < 8.0, c

    def test_wall_off_path_ignored(self):
        g = _grid_with_obstacle(37.0, 34.0)  # 4 m left of straight path
        path = np.array([[30, 30], [45, 30]], dtype=float)
        c = path_grid_clearance_m(path, g)
        assert np.isinf(c)

    def test_none_grid_infinite(self):
        path = np.array([[0, 0], [5, 0]], dtype=float)
        assert np.isinf(path_grid_clearance_m(path, None))

    def test_none_path_infinite(self):
        g = OccupancyGrid(60, 60, 0.5, origin=(0.0, 0.0), heading=0.0)
        assert np.isinf(path_grid_clearance_m(None, g))

    def test_path_through_empty_corridor_of_occupied_sides(self):
        # occupied cells 1.5 m either side of the straight path
        g = OccupancyGrid(60, 60, 0.5, origin=(30.0, 30.0), heading=0.0)
        for y in (32.2, 27.8):
            cell = g.world_to_cell(35.0, y)
            g.obstacle[cell] = 1
            g.occupancy[cell] = 1.0
        path = np.array([[30, 30], [40, 30]], dtype=float)
        c = path_grid_clearance_m(path, g)
        # Both occupied cells are wholly outside this 1.6 m half-corridor.
        assert np.isinf(c)


class TestPathRawClearance:
    def test_wall_ahead_returns_distance(self):
        path = np.array([[0, 0], [10, 0]], dtype=float)
        hits = [(5.0, 0.0), (6.0, 0.3)]
        c = path_forward_clearance_m(path, hits, half_width=1.5)
        assert np.isclose(c, 5.0)

    def test_turn_away_from_nose_wall(self):
        # path turns right immediately; a wall straight ahead is outside
        # the swept corridor of the path
        path = np.array([[0, 0], [2, 3], [5, 5]], dtype=float)
        hits = [(4.0, 0.0)]
        assert np.isinf(path_forward_clearance_m(path, hits, half_width=1.5))

    def test_hit_behind_ignored(self):
        path = np.array([[0, 0], [10, 0]], dtype=float)
        assert np.isinf(path_forward_clearance_m(path, [(-3.0, 0.0)],
                                                 half_width=1.5))


@pytest.mark.parametrize("offset", [-.65, .65])
@pytest.mark.parametrize("points", [2, 7, 101])
def test_offset_post_contact_uses_width_and_subtracts_overhang_once(offset, points):
    from beamng_autopilot.vehicle_body import HALF_LENGTH_M

    g = _grid_with_obstacle(33., 30. + offset)
    path = np.column_stack([np.linspace(30., 40., points), np.full(points, 30.)])
    assert np.isinf(path_grid_clearance_m(path, g, half_width=.1))
    # x=3 lies on the closed edge of the cell [2.5, 3.0].
    assert path_grid_clearance_m(path, g, half_width=.9) == pytest.approx(2.5)
    assert path_grid_clearance_m(path, g, half_width=.9,
                                 from_bumper=True) == pytest.approx(2.5 - HALF_LENGTH_M)


def test_collision_between_corner_samples_and_existing_footprint():
    path = np.array([[30., 30.], [44., 30.]])
    for x in (31., 32.25, 32.45):
        g = _grid_with_obstacle(x, 30.55)
        assert path_grid_clearance_m(path, g, half_width=.9, from_bumper=True) == 0.


def test_true_cell_faces_and_rotated_vehicle_frame():
    g = OccupancyGrid(60, 60, .5, origin=(30., 30.), heading=np.pi / 2)
    g.obstacle[g.world_to_cell(29.35, 34.)] = 1
    path = np.array([[30., 30.], [30., 43.]])
    assert path_grid_clearance_m(path, g, half_width=.9, from_bumper=True) == pytest.approx(1.3)


def test_turns_sweep_the_front_corner_between_perpendicular_segments():
    g = OccupancyGrid(140, 140, .1)
    # At a 45-degree yaw the front left corner is on this cell. Neither
    # the incoming nor the outgoing straight strip covers the entire cell.
    g.obstacle[g.world_to_cell(5.3, 1.65)] = 1
    path = np.array([[0., 0.], [4., 0.], [4., 4.]])
    assert np.isinf(path_grid_clearance_m(path[:2], g, half_width=.9))
    assert path_grid_clearance_m(path, g, half_width=.9, from_bumper=True) == pytest.approx(4.)


def test_real_gap_is_passable_and_no_width_check_reads_past_horizon():
    g = OccupancyGrid(60, 60, .5)
    g.obstacle[:, :27] = g.obstacle[:, 33:] = 1
    path = np.array([[0., 0.], [13., 0.]])
    assert np.isinf(path_grid_clearance_m(path, g, half_width=.9))
    g.obstacle[g.world_to_cell(10., 0.)] = 1
    assert np.isinf(path_grid_clearance_m(path, g, half_width=.9, max_dist=4.))
    assert np.isfinite(path_grid_clearance_m(path, g, half_width=.9))


def test_sweep_starts_at_the_ego_even_when_the_sensor_path_starts_ahead():
    from beamng_autopilot.vehicle_body import forward_sweep_path

    ahead = np.asarray([[6., 0.], [12., 0.]])
    grid = OccupancyGrid(60, 60, .5)
    grid.obstacle[grid.world_to_cell(3., .65)] = 1.
    sweep = forward_sweep_path(ahead, (0., 0.))
    assert path_grid_clearance_m(sweep, grid, half_width=.9,
                                 from_bumper=True) == pytest.approx(.30)


def test_sparse_path_straddling_ego_does_not_sweep_backwards():
    from beamng_autopilot.vehicle_body import forward_sweep_path

    grid = OccupancyGrid(60, 60, .5)
    grid.obstacle[grid.world_to_cell(-3.5, 0.)] = 1.
    for xs in ([-4., 12.], [-4., -2., 0., 3., 12.], [-4., -4., 8., 12.]):
        sweep = forward_sweep_path(np.column_stack((xs, np.zeros(len(xs)))), (0., 0.))
        assert np.all(sweep[:, 0] >= 0.)
        assert np.isinf(path_grid_clearance_m(sweep, grid, half_width=.9))


@pytest.mark.parametrize("yaw", [0., np.pi / 2, -.6])
def test_only_returns_beyond_the_body_inside_the_unclustered_band_count(yaw):
    from beamng_autopilot.planner.obstacles import near_bumper_clearance_m

    p = np.array([10., 23.])
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    cloud = lambda points: np.asarray(points) @ axes + p
    outside = cloud([[2.1, 0.], [-2.3, 0.], [2.25, 1.], [2.4, .8], [3.1, 0.]])
    assert np.isinf(near_bumper_clearance_m(outside, p, yaw))
    for side in (-1., 1.):
        hit = cloud([[2.3, .65 * side]])
        assert near_bumper_clearance_m(hit, p, yaw) == pytest.approx(.1)
    shifted = cloud([[2.01, 0.], [2.15, .4], [2.44, .1]])
    assert near_bumper_clearance_m(shifted, p, yaw, front_m=2.059) == pytest.approx(.091)
    assert near_bumper_clearance_m(shifted, p, yaw, front_m=2.333) == pytest.approx(.107)
