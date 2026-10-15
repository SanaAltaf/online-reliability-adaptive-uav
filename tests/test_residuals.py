"""
Tests for the colour map (models/color_map.py) and residual features (models/residuals.py).
Run with:  python -m pytest -v
"""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from models.color_map import ColorMap, block_average
from models.residuals import (EXTRA_FEATURES, FEATURE_NAMES, blur_metric, missing_frame_features,
                              range_features, rgb_features, sharpness)


# ---- colour map ---------------------------------------------------------------------

def test_block_average_shrinks_and_averages():
    image = np.zeros((6, 6, 3))
    image[:3, :3] = 1.0                      # top-left 3x3 block is white
    small = block_average(image, 3)
    assert small.shape == (2, 2, 3)
    assert np.allclose(small[0, 0], 1.0) and np.allclose(small[1, 1], 0.0)


def test_color_map_averages_colours_per_voxel():
    cmap = ColorMap((4, 4, 4))
    voxel = (1, 2, 3)
    # Same voxel twice in one call (two pixels seeing it) plus a skipped ray (None).
    cmap.integrate([voxel, voxel, None], np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]))
    predicted = cmap.predict([voxel, (0, 0, 0), None])
    assert np.allclose(predicted[0], [0.5, 0.0, 0.5])
    assert np.all(np.isnan(predicted[1])) and np.all(np.isnan(predicted[2]))  # never coloured / no voxel


# ---- range features ---------------------------------------------------------------------

def test_constant_offset_shows_as_signed_residual():
    predicted = np.array([2.0, 4.0, 6.0, 8.0])
    f = range_features(predicted + 1.5, predicted)
    assert f["mean_signed_residual"] == pytest.approx(1.5)
    assert f["median_abs_residual"] == pytest.approx(1.5)
    assert f["large_residual_fraction"] == pytest.approx(1.0)   # all differ by more than 1 m
    assert f["comparable_fraction"] == pytest.approx(1.0)


def test_missing_and_uncomparable_pixels():
    measured = np.array([2.0, np.nan, np.inf, 5.0])
    predicted = np.array([2.0, 3.0, 3.0, np.nan])               # last one: map doesn't know
    f = range_features(measured, predicted)
    assert f["missing_fraction"] == pytest.approx(0.25)
    assert f["comparable_fraction"] == pytest.approx(0.25)      # only the first pixel
    assert f["mean_signed_residual"] == pytest.approx(0.0)


def test_nothing_comparable_gives_nan_not_a_crash():
    f = range_features(np.array([np.nan, np.nan]), np.array([1.0, 2.0]))
    assert np.isnan(f["median_abs_residual"]) and f["missing_fraction"] == 1.0


# ---- RGB features ------------------------------------------------------------------------

def test_blur_lowers_sharpness():
    rng = np.random.default_rng(0)
    image = rng.random((30, 30, 3))
    assert sharpness(gaussian_filter(image, sigma=(2, 2, 0))) < 0.1 * sharpness(image)


def checkerboard(contrast=1.0):
    """A 48 x 48 checkerboard of 16-pixel squares: sharp edges, wider apart than the metric's 9-pixel window."""
    board = (np.indices((48, 48)) // 16).sum(axis=0) % 2
    return contrast * np.repeat(board[..., None], 3, axis=2).astype(float)


def test_blur_metric_separates_sharp_from_blurred():
    assert blur_metric(checkerboard()) < 0.3
    assert blur_metric(gaussian_filter(checkerboard(), sigma=(2, 2, 0))) > 0.6


def test_blur_metric_ignores_how_much_detail_there_is():
    # The same picture at a quarter of the contrast scores the same: it's a ratio.
    assert blur_metric(checkerboard(0.25)) == pytest.approx(blur_metric(checkerboard()))


def test_featureless_view_gives_no_blur_evidence():
    assert np.isnan(blur_metric(np.full((30, 30, 3), 0.5)))


def test_color_residual():
    measured = np.array([[0.5, 0.5, 0.5], [0.2, 0.2, 0.2]])
    predicted = np.array([[0.4, 0.4, 0.4], [np.nan, np.nan, np.nan]])
    f = rgb_features(measured, predicted, np.zeros((6, 6, 3)))
    assert f["color_residual"] == pytest.approx(0.1)


def test_missing_frame_has_only_the_missing_flag():
    f = missing_frame_features()
    assert set(f) == set(FEATURE_NAMES + EXTRA_FEATURES)
    assert f["frame_missing"] == 1.0
    assert all(np.isnan(v) for k, v in f.items() if k != "frame_missing")
