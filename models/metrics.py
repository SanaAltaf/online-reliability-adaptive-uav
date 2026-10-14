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
"""

import numpy as np


def map_metrics(grid, truth):
    believed = grid.probability() > 0.5
    observed = grid.observed
    intersection = np.sum(believed & truth)
    union = np.sum(believed | truth)
    return {
        "coverage": float(observed.mean()),
        "occupied_iou": float(intersection / union) if union else 1.0,
        "false_occupied": int(np.sum(believed & ~truth)),
        "accuracy": float(np.mean(believed[observed] == truth[observed])) if observed.any() else float("nan"),
    }
