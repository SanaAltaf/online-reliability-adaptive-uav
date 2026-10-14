"""
mission.py - fly the drone along a list of poses and build the map, step by step.

Plain-English summary
---------------------
One "mission" is the full loop the project is about, in its simplest form:

  for each time step:
      1. the drone is at its TRUE pose
      2. the sensors capture clean range + RGB data from the true pose
      3. the degrader (possibly) corrupts the data and the reported pose
      4. the map is updated using the data and the pose the drone BELIEVES
      5. we score the map against the ground truth

Later phases will insert the "predict what the sensor should see, compare,
and update trust" step between 3 and 4. Phase 1 has no trust: every frame
that arrives is used at full weight.
"""

from dataclasses import dataclass, field

import numpy as np

from models.metrics import map_metrics
from models.occupancy_grid import OccupancyGrid
from simulator.degradations import Degrader, DegradationConfig
from simulator.sensors import RangeCamera, RgbCamera


@dataclass
class MissionResult:
    metrics: list = field(default_factory=list)     # one dict per step (see models/metrics.py)
    snapshots: dict = field(default_factory=dict)   # step number -> copy of the map's log-odds
    reported_path: list = field(default_factory=list)  # where the drone believed it was
    frames_used: int = 0
    grid: OccupancyGrid = None


def run_mission(scene, poses, degradation=None, seed=0, snapshot_steps=(), capture_rgb=False):
    """Fly `poses` through `scene` and return a MissionResult. `snapshot_steps` are 1-based step counts."""
    range_cam = RangeCamera()
    rgb_cam = RgbCamera()
    degrader = Degrader(degradation or DegradationConfig(), seed=seed)
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    truth = scene.ground_truth_occupancy()
    result = MissionResult(grid=grid)

    for step, pose in enumerate(poses):
        ranges = range_cam.capture(scene, pose)
        # The RGB image does not feed the map in Phase 1, so skip rendering it unless asked (saves time).
        rgb = rgb_cam.capture(scene, pose) if capture_rgb else np.zeros(ranges.shape + (3,))
        frame = degrader.process(step, pose, ranges, rgb)
        if frame is not None:
            dirs = range_cam.model.ray_directions(frame.reported_pose)
            grid.integrate_scan(frame.reported_pose.position, dirs, frame.ranges.ravel(),
                                range_cam.model.max_range)
            result.frames_used += 1
            result.reported_path.append(frame.reported_pose.position)
        result.metrics.append(map_metrics(grid, truth))
        if step + 1 in snapshot_steps:
            result.snapshots[step + 1] = grid.log_odds.copy()
    return result
