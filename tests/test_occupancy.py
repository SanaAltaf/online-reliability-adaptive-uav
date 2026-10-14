"""
Tests for the log-odds occupancy grid (models/occupancy_grid.py).

The grid in most tests is 10 x 10 x 10 voxels of 1 m, so voxel (i, j, k)
covers x in [i, i+1), y in [j, j+1), z in [k, k+1). That makes answers easy
to check by hand. Run with:  python -m pytest -v
"""

import numpy as np
import pytest

from models.occupancy_grid import L_HIT, L_MAX, L_MIN, L_MISS, OccupancyGrid

X = np.array([[1.0, 0.0, 0.0]])  # one ray pointing along +x


def make_grid():
    return OccupancyGrid((10, 10, 10), voxel_size=1.0)


# ---- traversal --------------------------------------------------------------

def test_traverse_straight_line_visits_each_voxel_in_order():
    voxels = make_grid().traverse((0.5, 0.5, 0.5), (4.5, 0.5, 0.5))
    assert voxels == [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)]


def test_traverse_diagonal_has_no_gaps():
    voxels = make_grid().traverse((0.2, 0.3, 0.1), (7.9, 5.6, 3.3))
    assert voxels[0] == (0, 0, 0) and voxels[-1] == (7, 5, 3)
    # Consecutive voxels must be face-neighbours: exactly one index changes, by exactly 1.
    steps = np.abs(np.diff(np.array(voxels), axis=0))
    assert np.all(steps.sum(axis=1) == 1)


def test_traverse_negative_direction():
    voxels = make_grid().traverse((3.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert voxels == [(3, 0, 0), (2, 0, 0), (1, 0, 0), (0, 0, 0)]


# ---- Bayesian update ----------------------------------------------------------

def test_new_grid_is_unknown():
    grid = make_grid()
    assert np.allclose(grid.probability(), 0.5)
    assert not grid.observed.any()


def test_single_hit_updates_free_and_occupied_voxels():
    # Sensor at x = 0.5, wall measured 4 m away -> hit at x = 4.5, i.e. voxel (4, 0, 0).
    grid = make_grid()
    grid.integrate_scan((0.5, 0.5, 0.5), X, [4.0], max_range=10)
    assert grid.log_odds[0:4, 0, 0] == pytest.approx([L_MISS] * 4)  # passed through: more likely free
    assert grid.log_odds[4, 0, 0] == pytest.approx(L_HIT)          # end point: more likely occupied
    assert np.all(grid.log_odds[5:, 0, 0] == 0)                    # beyond the hit: still unknown
    assert grid.observed.sum() == 5


def test_hit_on_voxel_wall_lands_inside_surface():
    # Regression test: a surface exactly on a voxel wall (x = 4.0) must mark voxel 4, not voxel 3.
    grid = make_grid()
    grid.integrate_scan((0.5, 0.5, 0.5), X, [3.5], max_range=10)
    assert grid.log_odds[4, 0, 0] == pytest.approx(L_HIT)
    assert grid.log_odds[3, 0, 0] == pytest.approx(L_MISS)


def test_no_return_marks_free_up_to_max_range():
    grid = make_grid()
    grid.integrate_scan((0.5, 0.5, 0.5), X, [np.inf], max_range=3.0)
    assert grid.log_odds[0:4, 0, 0] == pytest.approx([L_MISS] * 4)  # x from 0.5 to 3.5
    assert not (grid.log_odds > 0).any()                           # nothing marked occupied


def test_missing_reading_is_ignored():
    grid = make_grid()
    grid.integrate_scan((0.5, 0.5, 0.5), X, [np.nan], max_range=10)
    assert not grid.observed.any()


def test_repeated_hits_add_in_log_odds():
    # Bayes' rule in log-odds form: two identical, independent readings add.
    grid = make_grid()
    for _ in range(2):
        grid.integrate_scan((0.5, 0.5, 0.5), X, [4.0], max_range=10)
    assert grid.log_odds[4, 0, 0] == pytest.approx(2 * L_HIT)
    p = 1 / (1 + np.exp(-2 * L_HIT))
    assert grid.probability()[4, 0, 0] == pytest.approx(p)


def test_log_odds_are_clamped():
    grid = make_grid()
    for _ in range(50):
        grid.integrate_scan((0.5, 0.5, 0.5), X, [4.0], max_range=10)
    assert grid.log_odds[4, 0, 0] == pytest.approx(L_MAX)
    assert grid.log_odds[0, 0, 0] == pytest.approx(L_MIN)


def test_voxel_both_passed_and_hit_in_one_scan_counts_as_hit():
    # Ray A passes through voxel (2,0,0); ray B (same direction, shorter) ends in it.
    grid = make_grid()
    grid.integrate_scan((0.5, 0.5, 0.5), np.vstack([X, X]), [4.0, 2.0], max_range=10)
    assert grid.log_odds[2, 0, 0] == pytest.approx(L_HIT)


def test_rays_leaving_the_grid_do_not_crash():
    grid = make_grid()
    grid.integrate_scan((8.5, 0.5, 0.5), X, [5.0], max_range=10)  # hit point x = 13.5 is outside
    assert grid.log_odds[8:, 0, 0] == pytest.approx([L_MISS] * 2)
    assert not (grid.log_odds > 0).any()
