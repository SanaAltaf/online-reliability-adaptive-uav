"""
Tests for calibration, the trust filter, weighted map updates and fusion policies (Phase 3).
Run with:  python -m pytest -v
"""

import numpy as np
import pytest

from models.calibration import SENSOR_FEATURES, Calibration
from models.color_map import ColorMap
from models.fusion import AdaptiveTrust, EqualWeight, Oracle, ThresholdRejection
from models.occupancy_grid import L_HIT, L_MISS, OccupancyGrid
from models.trust import W_MIN, TrustFilter, fusion_weight
from simulator.degradations import DegradationConfig

ALL_FEATURES = [n for names in SENSOR_FEATURES.values() for n in names]


def normal_frames(n=200, seed=0):
    """Fake clean frames: every feature ~ bell curve with mean 1 and standard deviation 0.1."""
    rng = np.random.default_rng(seed)
    return [{name: 1.0 + 0.1 * rng.standard_normal() for name in ALL_FEATURES} for _ in range(n)]


def frame_with(**changes):
    frame = {n: 1.0 for n in ALL_FEATURES}
    frame.update(changes)
    return frame


# ---- calibration --------------------------------------------------------------------

def test_calibration_learns_centre_and_spread():
    calib = Calibration.fit(normal_frames(2000))
    for name in ALL_FEATURES:
        assert calib.centre[name] == pytest.approx(1.0, abs=0.02)
        assert calib.spread[name] == pytest.approx(0.1, abs=0.01)  # robust spread matches the std. dev.



def test_sensor_scores_are_small_for_normal_and_large_for_shifted():
    calib = Calibration.fit(normal_frames(2000))
    assert calib.sensor_scores(frame_with())["range"] == pytest.approx(0.0, abs=0.2)
    scores = calib.sensor_scores(frame_with(blur_metric=2.0))  # 10 spreads above normal
    assert scores["rgb"] > 5 and scores["range"] < 0.5       # only the RGB camera looks unusual


def test_scores_ignore_missing_features():
    calib = Calibration.fit(normal_frames())
    scores = calib.sensor_scores({n: np.nan for n in ALL_FEATURES})
    assert np.isnan(scores["range"]) and np.isnan(scores["rgb"])


# ---- trust filter ---------------------------------------------------------------------

def test_one_bad_frame_cannot_destroy_trust():
    f = TrustFilter()
    for _ in range(5):
        f.update(1.0)
    assert f.update(100.0) > 0.4  # the likelihood ratio is capped


def test_persistent_fault_lowers_trust_then_recovers():
    f = TrustFilter()
    for _ in range(5):
        f.update(8.0)
    assert f.trust < 0.05
    for _ in range(10):
        f.update(1.0)
    assert f.trust > 0.9


def test_missing_evidence_only_drifts():
    f = TrustFilter(initial_trust=0.95)
    f.update(np.nan)
    assert f.trust == pytest.approx(0.95 * 0.97 + 0.05 * 0.05)


def test_fusion_weight_is_bounded():
    assert fusion_weight(0.0) == pytest.approx(W_MIN)
    assert fusion_weight(1.0) == pytest.approx(1.0)


# ---- weighted updates ------------------------------------------------------------------

def test_half_weight_gives_half_the_log_odds_change():
    grid = OccupancyGrid((10, 10, 10), voxel_size=1.0)
    grid.integrate_scan((0.5, 0.5, 0.5), np.array([[1.0, 0, 0]]), [4.0], max_range=10, weight=0.5)
    assert grid.log_odds[0, 0, 0] == pytest.approx(0.5 * L_MISS)
    assert grid.log_odds[4, 0, 0] == pytest.approx(0.5 * L_HIT)


def test_zero_weight_leaves_map_unchanged():
    grid = OccupancyGrid((10, 10, 10), voxel_size=1.0)
    grid.integrate_scan((0.5, 0.5, 0.5), np.array([[1.0, 0, 0]]), [4.0], max_range=10, weight=0.0)
    assert not grid.log_odds.any() and not grid.observed.any()


def test_weighted_colour_average():
    cmap = ColorMap((2, 2, 2))
    cmap.integrate([(0, 0, 0)], np.array([[1.0, 1.0, 1.0]]), weight=1.0)
    cmap.integrate([(0, 0, 0)], np.array([[0.0, 0.0, 0.0]]), weight=0.25)
    assert np.allclose(cmap.predict([(0, 0, 0)])[0], 1.0 / 1.25)  # (1*1 + 0.25*0) / (1 + 0.25)


# ---- policies ---------------------------------------------------------------------------

def test_threshold_rejects_only_the_unusual_sensor():
    calib = Calibration.fit(normal_frames(2000))
    w = ThresholdRejection(calib, {"range": 3.0, "rgb": 3.0}).step(0, frame_with(blur_metric=2.0))
    assert w["w_rgb"] == 0.0 and w["w_range"] == 1.0


def test_adaptive_trust_lowers_weight_of_unusual_sensor_over_time():
    policy = AdaptiveTrust(Calibration.fit(normal_frames(2000)))
    for step in range(5):
        w = policy.step(step, frame_with(blur_metric=2.0))
    assert w["w_rgb"] < 0.2 and w["w_range"] > 0.9


def test_oracle_knows_which_sensor_is_affected_and_when():
    policy = Oracle(DegradationConfig(range_bias=0.75, start_step=10))
    assert policy.step(5, None)["w_range"] == 1.0
    after = policy.step(10, None)
    assert after["w_range"] == pytest.approx(W_MIN) and after["w_rgb"] == 1.0


def test_equal_weight_is_always_one():
    w = EqualWeight().step(0, None)
    assert w["w_range"] == 1.0 and w["w_rgb"] == 1.0
