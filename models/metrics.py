"""
metrics.py - numbers that say how good the drone's map is, by comparing it with the true scene.

Plain-English summary
---------------------
The map says, for each voxel (volume pixel), a probability p of being occupied.
We call a voxel "believed occupied" if p > 0.5. Then:

  coverage        Fraction of all voxels the sensor has ever observed. Goes up as the
                  map fills in. (Voxels hidden inside solid objects can never be seen,
                  so this never reaches 100%.)
  occupied IoU    Intersection over Union for the occupied voxels:
                      (voxels believed occupied AND truly occupied)
                      / (voxels believed occupied OR truly occupied).
                  1.0 = the map's occupied set matches reality exactly; 0 = no overlap.
                  It is hurt both by missing objects and by phantom ones.
  false occupied  Number of voxels believed occupied that are really empty air
                  ("phantom obstacles"). These are dangerous: a planner would avoid them.
  accuracy        Among observed voxels, the fraction labelled correctly (occupied or free).
  precision       (Phase 5) Of the voxels believed occupied, the share that really are.
                  Phantom obstacles lower it.
  recall          (Phase 5) Of the truly occupied voxels, the share the map believes occupied.
                  Missed surfaces lower it.

color_view_error (Phase 5) measures the COLOUR map, which the occupancy metrics ignore:
from a few fixed check viewpoints, predict the RGB image from the map (as Phase 2 does)
and compare it with what a clean camera really sees there. It uses the TRUE pose, so it
scores the map itself, not the drone's pose estimate. Lower is better; it is NaN if
the map can't predict any pixel.
"""

import numpy as np


def map_metrics(grid, truth):
    believed = grid.believed_occupied()
    observed = grid.observed
    intersection = np.sum(believed & truth)
    union = np.sum(believed | truth)
    true_positive = np.sum(believed & truth)
    return {
        "coverage": float(observed.mean()),
        "occupied_iou": float(intersection / union) if union else 1.0,
        "false_occupied": int(np.sum(believed & ~truth)),
        "accuracy": float(np.mean(believed[observed] == truth[observed])) if observed.any() else float("nan"),
        "precision": float(true_positive / believed.sum()) if believed.any() else float("nan"),
        "recall": float(true_positive / truth.sum()) if truth.any() else float("nan"),
    }


def color_view_error(grid, colors, scene, poses):
    """Mean |predicted - true colour| (0..1) over the given check poses' range pixels."""
    from models.color_map import block_average
    from models.expected_observation import predict_ranges
    from simulator.sensors import RangeCamera, RgbCamera

    range_cam, rgb_cam = RangeCamera(), RgbCamera()
    factor = rgb_cam.model.width // range_cam.model.width
    errors = []
    for pose in poses:
        _, hits = predict_ranges(grid, pose.position, range_cam.model.ray_directions(pose),
                                 range_cam.model.max_range)
        predicted = colors.predict(hits)
        true = block_average(rgb_cam.capture(scene, pose), factor).reshape(-1, 3)
        ok = np.all(np.isfinite(predicted), axis=1)
        errors.append(np.abs(predicted[ok] - true[ok]).mean(axis=1))
    errors = np.concatenate(errors)
    return float(errors.mean()) if errors.size else float("nan")
