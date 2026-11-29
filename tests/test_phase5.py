"""
Tests for the Phase 5 additions: exposure and noise degradations, trust without temporal smoothing,
precision/recall, the smoothness term in the planner, and the paired statistics.
Run with:  python -m pytest -v
"""

import numpy as np
import pytest

from experiments.stats import holm, paired_difference, wilcoxon_p
from models.fusion import AdaptiveTrust, Oracle
from models.metrics import map_metrics
from models.occupancy_grid import OccupancyGrid
from models.trust import TrustFilter
from planner.nbv import NextBestView
from simulator.degradations import DegradationConfig, Degrader
from simulator.scene import Scene
from simulator.sensors import Pose


def process(config, rgb, steps=1):
    d = Degrader(config, seed=0)
    ranges = np.full((2, 2), 5.0)
    return [d.process(s, Pose(1, 1, 1), ranges, rgb) for s in range(steps)][-1]


# ---- exposure and noise ---------------------------------------------------------------

def test_low_light_darkens_and_overexposure_saturates():
    rgb = np.full((4, 4, 3), 0.5)
    assert np.allclose(process(DegradationConfig(exposure_gain=0.3), rgb).rgb, 0.15)
    assert np.allclose(process(DegradationConfig(exposure_gain=4.0), rgb).rgb, 1.0)  # clipped to white


def test_pixel_noise_is_added_and_stays_in_range():
    rgb = np.full((40, 40, 3), 0.5)
    out = process(DegradationConfig(pixel_noise_std=0.05), rgb).rgb
    assert out.std() == pytest.approx(0.05, rel=0.1)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_exposure_waits_for_start_step_and_leaves_range_alone():
    rgb = np.full((4, 4, 3), 0.5)
    config = DegradationConfig(exposure_gain=0.3, start_step=5)
    assert np.allclose(process(config, rgb, steps=3).rgb, 0.5)
    frame = process(config, rgb, steps=6)
    assert np.allclose(frame.rgb, 0.15) and np.allclose(frame.ranges, 5.0)


def test_oracle_knows_exposure_affects_rgb_only():
    assert Oracle(DegradationConfig(exposure_gain=2.5)).affected == {"rgb"}
    assert Oracle(DegradationConfig(pixel_noise_std=0.02)).affected == {"rgb"}
    assert Oracle(DegradationConfig()).affected == set()  # gain 1 means "off"


# ---- trust without temporal smoothing (ablation) -----------------------------------------

def test_memoryless_trust_depends_only_on_the_current_frame():
    f = TrustFilter(memory=False)
    after_fault = [f.update(8.0) for _ in range(5)][-1]
    first_normal = f.update(1.0)
    fresh = TrustFilter(memory=False).update(1.0)
    assert first_normal == pytest.approx(fresh)          # the fault left no trace
    assert after_fault == pytest.approx(TrustFilter(memory=False).update(8.0))


def test_memoryless_trust_is_bounded_by_the_cap():
    f = TrustFilter(memory=False)
    lowest = f.update(100.0)
    prior = f.prior  # 0.625
    assert lowest == pytest.approx(prior / (prior + (1 - prior) * 10), rel=1e-6)
    assert lowest < 0.5  # it can still raise an alert


def test_smoothed_trust_falls_further_than_memoryless():
    smooth, memoryless = TrustFilter(), TrustFilter(memory=False)
    for _ in range(6):
        smooth.update(8.0), memoryless.update(8.0)
    assert smooth.trust < 0.05 < memoryless.trust


def test_adaptive_policy_names_the_ablation():
    assert AdaptiveTrust(calibration=None).name == "Adaptive trust"
    assert AdaptiveTrust(calibration=None, memory=False).name == "Adaptive, no smoothing"


# ---- precision and recall --------------------------------------------------------------

def test_precision_and_recall():
    scene = Scene()
    truth = np.zeros(scene.grid_shape, dtype=bool)
    truth[0, 0, :4] = True                    # 4 truly occupied voxels
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    grid.log_odds[0, 0, :2] = 2.0             # 2 of them found...
    grid.log_odds[5, 5, 5] = 2.0              # ...plus 1 phantom
    m = map_metrics(grid, truth)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 4)


# ---- smoothness ------------------------------------------------------------------------

def test_turn_counts_heading_change_and_bend():
    planner = NextBestView((20, 20, 10), (5, 5, 4), turn_per_rad=1.0)
    here = Pose(5, 5, 4, yaw=0.0)
    views = [Pose(6, 5, 4, yaw=0.0),              # straight on, same heading
             Pose(6, 5, 4, yaw=np.pi / 2),        # straight on, turn to look left
             Pose(5, 6, 4, yaw=0.0),              # bend 90 degrees, same heading
             Pose(5, 5, 4, yaw=np.pi)]            # hover and turn around
    turn = planner._turn(here, views, last_move=np.array([1.0, 0.0, 0.0]))
    assert np.allclose(turn, [0.0, np.pi / 2, np.pi / 2, np.pi])


def test_smooth_planner_turns_less():
    scene = Scene()
    start = Pose(2.0, 10.0, 4.0, yaw=0.0)
    from experiments.mission import run_closed_loop

    def mean_turn(mu):
        planner = NextBestView(scene.size, start.position, energy_per_joule=0.001, turn_per_rad=mu)
        r = run_closed_loop(scene, planner, start, energy_budget=2500.0)
        return np.mean(np.abs(np.angle(np.exp(1j * np.diff(r.yaws)))))

    assert mean_turn(2.0) < mean_turn(0.0)


# ---- statistics ------------------------------------------------------------------------

def test_paired_difference_and_wilcoxon():
    rng = np.random.default_rng(0)
    b = rng.normal(0.5, 0.1, 10)
    a = b + 0.02
    mean, low, high = paired_difference(a, b)
    assert mean == pytest.approx(0.02) and low == pytest.approx(0.02) and high == pytest.approx(0.02)
    assert wilcoxon_p(a, b) == pytest.approx(2 / 2 ** 10)  # all 10 pairs agree: the smallest possible p
    assert wilcoxon_p(b, b) == 1.0


def test_holm_adjustment():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])  # capped at 1
