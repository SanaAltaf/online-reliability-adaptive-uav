"""
Tests for the Phase 4 planner pieces: energy model, map-based safety, information gain, planners
and the closed-loop mission.
Run with:  python -m pytest -v
"""

import numpy as np
import pytest

from experiments.mission import run_closed_loop
from models.occupancy_grid import OccupancyGrid
from planner.baselines import SAFETY_MARGIN, FollowPath, RandomSafeMoves
from planner.candidates import SafetyMap, candidate_positions
from planner.energy import EnergyModel
from planner.frontier import FrontierPlanner, frontier_voxels
from planner.information_gain import entropy_bits, expected_gain_per_voxel, view_gains
from planner.nbv import NextBestView
from simulator.scene import Scene
from simulator.sensors import Pose, RangeCamera


def looked_around_grid(scene, pose, headings=(0, 90, 180, 270)):
    """A map built from a few clean frames taken while turning on the spot."""
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    camera = RangeCamera()
    for deg in headings:
        p = Pose(*pose.position, yaw=np.radians(deg))
        grid.integrate_scan(p.position, camera.model.ray_directions(p), camera.capture(scene, p).ravel(),
                            camera.model.max_range)
    return grid


# ---- energy -------------------------------------------------------------------------------

def test_hover_power_matches_momentum_theory():
    m = EnergyModel(mass=1.0, n_rotors=1, rotor_radius=1.0, air_density=1.0, figure_of_merit=1.0)
    weight = 9.81
    assert m.hover_power == pytest.approx(weight ** 1.5 / np.sqrt(2 * np.pi))


def test_energy_grows_with_distance_and_climb():
    m = EnergyModel()
    here = Pose(5, 5, 4)
    stay = m.move_energy(here, Pose(5, 5, 4))
    assert stay == pytest.approx(m.hover_power * m.dwell_time)          # hovering for one frame
    assert m.move_energy(here, Pose(7, 5, 4)) > m.move_energy(here, Pose(6, 5, 4)) > stay
    assert m.move_energy(here, Pose(5, 5, 5)) > m.move_energy(here, Pose(5, 5, 3))  # climbing costs extra


def test_turning_takes_the_short_way_round():
    m = EnergyModel()
    here = Pose(0, 0, 4, yaw=np.radians(350))
    assert m.move_time(here, Pose(0, 0, 4, yaw=np.radians(10))) == pytest.approx(
        np.radians(20) / np.radians(m.yaw_rate_deg) + m.dwell_time)


# ---- safety ---------------------------------------------------------------------------------

def test_empty_map_only_allows_the_start_bubble():
    scene = Scene()
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    safety = SafetyMap(grid, np.array([2.0, 10.0, 4.0]), scene.size)
    assert safety.point_is_safe((2.0, 10.0, 4.0))
    assert not safety.point_is_safe((8.0, 10.0, 4.0))  # never observed: treated as possibly blocked


def test_map_safe_moves_are_safe_in_the_true_scene():
    scene = Scene()
    start = Pose(2.0, 10.0, 4.0)
    grid = looked_around_grid(scene, start)
    safety = SafetyMap(grid, start.position, scene.size)
    moves = safety.safe_positions(start.position)
    assert len(moves) > 1
    assert all(scene.is_free(p, SAFETY_MARGIN) for p in moves)


def test_known_obstacle_blocks_paths_through_it():
    grid = OccupancyGrid((40, 40, 20), voxel_size=0.5)
    grid.observed[:] = True
    grid.log_odds[:] = -2.0                     # everything known free...
    grid.log_odds[12, :, :] = 3.5               # ...except a wall at x = 6.0 to 6.5 m
    safety = SafetyMap(grid, np.array([3.0, 10.0, 4.0]), (20, 20, 10))
    assert safety.path_is_safe((3.0, 10.0, 4.0), (4.0, 10.0, 4.0))      # free space: fine
    assert not safety.path_is_safe((3.0, 10.0, 4.0), (9.0, 10.0, 4.0))  # through the wall: refused


def test_escape_rule_lets_a_cornered_drone_move_away():
    grid = OccupancyGrid((20, 20, 20), voxel_size=0.5)
    grid.observed[:] = True
    grid.log_odds[:] = -2.0                     # everything known free...
    grid.log_odds[10, 10, 8] = 3.5              # ...except one occupied voxel at (5.25, 5.25, 4.25)
    grid.observed[10, 10, 8] = True
    safety = SafetyMap(grid, np.array([1.0, 1.0, 4.0]), (10, 10, 10))
    here = np.array([4.5, 5.25, 4.25])          # less than the required distance from it
    assert not safety.point_is_safe(here)
    assert safety.path_is_safe(here, here + [-1.0, 0, 0])      # moving away is allowed
    assert not safety.path_is_safe(here, here + [0.5, 0, 0])   # moving closer is not


def test_candidate_positions_include_staying_put():
    c = candidate_positions((5.0, 5.0, 4.0))
    assert len(c) == 49 and np.allclose(c[0], (5.0, 5.0, 4.0))


def test_travel_distance_goes_around_a_known_wall():
    grid = OccupancyGrid((20, 10, 10), voxel_size=1.0)
    grid.observed[:] = True
    grid.log_odds[:] = -2.0
    grid.log_odds[10, :8, :] = 3.5               # a wall with a gap at y >= 8
    safety = SafetyMap(grid, np.array([2.5, 2.5, 4.5]), (20, 10, 10), margin=0.0, z_limits=(0, 10))
    d = safety.travel_distances((2.5, 2.5, 4.5))
    assert np.isfinite(d[17, 2, 4])
    assert d[17, 2, 4] > 15.0                    # longer than the straight line (15 m): it must detour


# ---- information gain -------------------------------------------------------------------------

def test_entropy_is_one_bit_when_unknown():
    assert entropy_bits(np.array(0.0)) == pytest.approx(1.0)
    assert entropy_bits(np.array(5.0)) < 0.1


def test_gain_is_largest_for_unknown_voxels_and_never_negative():
    grid = OccupancyGrid((3, 1, 1), voxel_size=1.0)
    grid.log_odds[:, 0, 0] = [0.0, -2.0, 3.5]    # unknown, sure-free, sure-occupied
    gain = expected_gain_per_voxel(grid)[:, 0, 0]
    assert gain[0] > gain[1] and gain[0] > gain[2]
    assert np.all(gain >= 0)


def test_lower_weight_means_lower_expected_gain():
    grid = OccupancyGrid((1, 1, 1), voxel_size=1.0)
    assert expected_gain_per_voxel(grid, weight=0.1)[0, 0, 0] < expected_gain_per_voxel(grid, weight=1.0)[0, 0, 0]


def test_view_into_unknown_beats_view_of_mapped_space():
    scene = Scene()
    start = Pose(2.0, 10.0, 4.0)
    grid = looked_around_grid(scene, start, headings=(0, 0, 0))  # only east has been seen (three times)
    east, west_north = view_gains(grid, [Pose(*start.position, yaw=0.0), Pose(*start.position, yaw=np.pi / 2)])
    assert west_north > east


# ---- planners and the closed loop ------------------------------------------------------------

def test_follow_path_cycles_through_waypoints():
    poses = [Pose(1, 1, 4), Pose(2, 1, 4), Pose(3, 1, 4)]
    path = FollowPath("test", poses)
    got = [path.next_pose(None, None).x for _ in range(4)]
    assert got == [2, 3, 1, 2]


def test_frontier_voxels_border_unknown_space():
    grid = OccupancyGrid((5, 1, 1), voxel_size=1.0)
    grid.observed[:3] = True
    grid.log_odds[:3] = -1.0
    assert frontier_voxels(grid)[:, 0, 0].tolist() == [False, False, True, False, False]


@pytest.mark.parametrize("make", [
    lambda s, p: NextBestView(s.size, p.position),
    lambda s, p: FrontierPlanner(s.size, p.position),
    lambda s, p: RandomSafeMoves(s.size, p.position, seed=0),
])
def test_closed_loop_flight_is_safe_and_respects_budget(make):
    scene = Scene()
    start = Pose(2.0, 10.0, 4.0)
    result = run_closed_loop(scene, make(scene, start), start, energy_budget=4000)
    assert not result.collided
    assert min(result.clearance) >= SAFETY_MARGIN
    assert result.energy[-1] <= 4000
    assert result.metrics[-1]["coverage"] > result.metrics[0]["coverage"]


def test_nbv_maps_more_than_random_on_the_same_budget():
    scene = Scene()
    start = Pose(2.0, 10.0, 4.0)
    nbv = run_closed_loop(scene, NextBestView(scene.size, start.position), start, energy_budget=8000)
    rnd = run_closed_loop(scene, RandomSafeMoves(scene.size, start.position, seed=0), start, energy_budget=8000)
    assert nbv.metrics[-1]["coverage"] > rnd.metrics[-1]["coverage"]


def test_trust_aware_nbv_uses_bigger_margin_when_trust_is_low():
    scene = Scene()
    planner = NextBestView(scene.size, (2.0, 10.0, 4.0), trust_aware=True)
    w, margin = planner._weight_and_margin({"w_range": 0.1, "trust_range": 0.0})
    assert w == 0.1 and margin == pytest.approx(SAFETY_MARGIN + 0.5)
    w, margin = NextBestView(scene.size, (2.0, 10.0, 4.0))._weight_and_margin({"w_range": 0.1, "trust_range": 0.0})
    assert w == 1.0 and margin == SAFETY_MARGIN  # the geometry-only version ignores trust
