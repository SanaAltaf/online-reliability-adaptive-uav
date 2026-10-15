"""
residuals.py - turn "predicted vs. measured" into a few numbers per frame.

Plain-English summary
---------------------
A residual is  measured - predicted.  A whole image of residuals is too much
to reason about, so each frame is summarised by a handful of "features":

Range camera
  comparable_fraction     share of pixels where BOTH the measurement and the prediction
                          are real distances (so they can be compared)
  median_abs_residual     typical size of the disagreement, metres (the median ignores a few outliers)
  mean_signed_residual    average disagreement WITH its sign, metres: are readings
                          consistently longer (+) or shorter (-) than expected?
  large_residual_fraction share of comparable pixels that disagree by more than 1 m
  missing_fraction        share of pixels with no reading at all (NaN)

RGB (Red-Green-Blue) camera
  color_residual          average |measured colour - predicted colour| (colours 0..1)
  sharpness               variance of the Laplacian of the full image: how much fine
                          detail there is (blur lowers it). Needs no prediction.
  blur_metric             (added in Phase 3) a "no-reference" blur score, 0 = sharp,
                          1 = very blurry (Crete-Roffet et al., 2007). We blur the image a
                          little OURSELVES and measure how much detail that removes: a sharp
                          image loses a lot, an already-blurry one loses almost nothing.
                          Because it is a ratio, it does not depend on how much detail the
                          scene has. A view with almost no detail at all (e.g. plain ground)
                          gets NaN = "no evidence", instead of looking blurry.

Whole frame
  frame_missing           1 if the frame never arrived, else 0. A missing frame has
                          no other features (they are NaN).

These features only MEASURE disagreement. They do not decide why it happened;
a residual can come from a sensor problem, a pose error, or an imperfect map.
"""

import numpy as np
from scipy.ndimage import laplace, uniform_filter1d

LARGE_RESIDUAL = 1.0  # metres; "large" = about two voxels

FEATURE_NAMES = [
    "comparable_fraction", "median_abs_residual", "mean_signed_residual", "large_residual_fraction",
    "missing_fraction", "color_residual", "sharpness", "frame_missing",
]
EXTRA_FEATURES = ["blur_metric"]  # added in Phase 3; not plotted by the Phase 2 script
MIN_DETAIL = 0.002  # mean brightness step between neighbouring pixels below which a view is "featureless"


def range_features(measured, predicted):
    """Features comparing a measured and a predicted range image (any shape, same shape)."""
    measured, predicted = np.ravel(measured), np.ravel(predicted)
    comparable = np.isfinite(measured) & np.isfinite(predicted)
    r = measured[comparable] - predicted[comparable]
    any_r = r.size > 0
    return {
        "comparable_fraction": float(comparable.mean()),
        "median_abs_residual": float(np.median(np.abs(r))) if any_r else np.nan,
        "mean_signed_residual": float(r.mean()) if any_r else np.nan,
        "large_residual_fraction": float(np.mean(np.abs(r) > LARGE_RESIDUAL)) if any_r else np.nan,
        "missing_fraction": float(np.isnan(measured).mean()),
    }


def sharpness(rgb):
    """Variance of the Laplacian of the grey-scale image: a standard focus/blur measure."""
    return float(laplace(np.asarray(rgb).mean(axis=2)).var())


def blur_metric(rgb):
    """No-reference blur score in 0..1 (higher = blurrier), or NaN for a featureless view.

    For each direction (down the columns, along the rows):
      d_f = brightness steps between neighbouring pixels in the image
      d_b = the same after we smooth the image with a 9-pixel average
      the detail our smoothing REMOVED is max(0, d_f - d_b); blur = 1 - removed / total
    The blurrier of the two directions is returned.
    """
    grey = np.asarray(rgb).mean(axis=2)
    scores = []
    for axis in (0, 1):
        d_f = np.abs(np.diff(grey, axis=axis))
        if d_f.mean() < MIN_DETAIL:
            return np.nan
        d_b = np.abs(np.diff(uniform_filter1d(grey, 9, axis=axis), axis=axis))
        removed = np.maximum(0.0, d_f - d_b).sum()
        scores.append(1.0 - removed / d_f.sum())
    return float(max(scores))


def rgb_features(measured_small, predicted_rgb, full_rgb):
    """measured_small and predicted_rgb: (N, 3) colours per range pixel; full_rgb: the full image."""
    comparable = np.all(np.isfinite(predicted_rgb), axis=1) & np.all(np.isfinite(measured_small), axis=1)
    diff = np.abs(measured_small[comparable] - predicted_rgb[comparable]).mean(axis=1)
    return {
        "color_residual": float(diff.mean()) if diff.size else np.nan,
        "sharpness": sharpness(full_rgb),
        "blur_metric": blur_metric(full_rgb),
    }


def missing_frame_features():
    """Feature values for a frame that never arrived."""
    features = {name: np.nan for name in FEATURE_NAMES + EXTRA_FEATURES}
    features["frame_missing"] = 1.0
    return features
