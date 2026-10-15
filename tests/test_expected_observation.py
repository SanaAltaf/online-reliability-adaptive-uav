"""
Tests for predicting what the range sensor should see (models/expected_observation.py).

As in test_occupancy.py, the grid is 10 x 10 x 10 voxels of 1 m, and one ray starts at
(0.5, 0.5, 0.5) pointing along +x, so voxel i covers x in [i, i+1).
Run with:  python -m pytest -v
"""

import numpy as np
import pytest

from models.expected_observation import predict_ranges
from models.occupancy_grid import OccupancyGrid
from simulator.scene import Scene
from simulator.sensors import Pose, RangeCamera

ORIGIN = (0.5, 0.5, 0.5)
X = np.array([[1.0, 0.0, 0.0]])


def grid_with_wall_at(i_wall):
    """Voxels 0..i_wall-1 observed free, voxel i_wall believed occupied."""
    grid = OccupancyGrid((10, 10, 10), voxel_size=1.0)
    grid.log_odds[:i_wall, 0, 0] = -1.0
    grid.log_odds[i_wall, 0, 0] = 2.0
    grid.observed[: i_wall + 1, 0, 0] = True
    return grid


def test_predicts_distance_to_front_face_of_occupied_voxel():
    # The ray enters voxel 4 at x = 4.0, i.e. 3.5 m from the sensor.
    predicted, hits = predict_ranges(grid_with_wall_at(4), ORIGIN, X, max_range=8)
    assert predicted[0] == pytest.approx(3.5)
    assert hits[0] == (4, 0, 0)


def test_unknown_space_gives_no_prediction():
    grid = OccupancyGrid((10, 10, 10), voxel_size=1.0)
    grid.observed[0:2, 0, 0] = True  # only the first two voxels have ever been seen (free)
    grid.log_odds[0:2, 0, 0] = -1.0
    predicted, hits = predict_ranges(grid, ORIGIN, X, max_range=8)
    assert np.isnan(predicted[0])
    assert hits[0] is None


def test_all_free_gives_no_return():
    grid = OccupancyGrid((10, 10, 10), voxel_size=1.0)
    grid.observed[:, 0, 0] = True
    grid.log_odds[:, 0, 0] = -1.0
    predicted, _ = predict_ranges(grid, ORIGIN, X, max_range=5)
    assert np.isinf(predicted[0])


def test_leaving_the_map_gives_no_return():
    grid = OccupancyGrid((10, 10, 10), voxel_size=1.0)
    grid.observed[:, 0, 0] = True
    grid.log_odds[:, 0, 0] = -1.0
    predicted, _ = predict_ranges(grid, (8.5, 0.5, 0.5), X, max_range=20)  # exits at x = 10
    assert np.isinf(predicted[0])


def test_prediction_agrees_with_measurement_after_mapping():
    # Map one clean frame, then predict that same frame. Nearly every hit should be predicted within one
    # voxel. A few rays that graze a corner pass through a voxel a NEIGHBOURING ray marked occupied, so
    # the map predicts a surface too early for them - a known limit of voxel maps - hence "95%", not "all".
    scene, camera = Scene(), RangeCamera()
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    pose = Pose(2.0, 10.0, 3.0, yaw=0.0)
    dirs = camera.model.ray_directions(pose)
    measured = camera.capture(scene, pose).ravel()
    grid.integrate_scan(pose.position, dirs, measured, camera.model.max_range)
    predicted, _ = predict_ranges(grid, pose.position, dirs, camera.model.max_range)
    both = np.isfinite(measured) & np.isfinite(predicted)
    assert both.mean() > 0.6
    residual = measured[both] - predicted[both]
    assert np.all(residual >= -1e-6)                      # the front face is never behind the surface
    within_one_voxel = residual <= np.sqrt(3) * scene.voxel_size  # one voxel diagonal
    assert within_one_voxel.mean() >= 0.95
