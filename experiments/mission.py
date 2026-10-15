"""
mission.py - fly the drone along a list of poses and build the map, step by step.

Plain-English summary
---------------------
One "mission" is the full loop the project is about, in its simplest form:

  for each time step:
      1. the drone is at its TRUE pose
      2. the sensors capture clean range + RGB data from the true pose
      3. the degrader (possibly) corrupts the data and the reported pose
      4. (Phase 2, if predict=True) BEFORE using the frame, predict what the range and
         RGB cameras should see from the map, and record how much the frame disagrees
      5. the map is updated using the data and the pose the drone BELIEVES
      6. we score the map against the ground truth

Step 4 must come before step 5: once a frame is in the map, the map would
simply agree with it. Phase 2 only RECORDS the disagreement.

Phase 3: if a fusion `policy` is given (models/fusion.py), it turns the
step-4 features into a weight per sensor, and step 5 scales the map update by
that weight. Without a policy every frame is used at full weight, as before.
"""

from dataclasses import dataclass, field

import numpy as np

from models.color_map import ColorMap, block_average
from models.expected_observation import predict_ranges
from models.metrics import map_metrics
from models.occupancy_grid import OccupancyGrid
from models.residuals import missing_frame_features, range_features, rgb_features
from simulator.degradations import Degrader, DegradationConfig
from simulator.sensors import RangeCamera, RgbCamera


@dataclass
class MissionResult:
    metrics: list = field(default_factory=list)     # one dict per step (see models/metrics.py)
    snapshots: dict = field(default_factory=dict)   # step number -> copy of the map's log-odds
    reported_path: list = field(default_factory=list)  # where the drone believed it was
    frames_used: int = 0
    grid: OccupancyGrid = None
    features: list = field(default_factory=list)    # Phase 2: one dict per step (see models/residuals.py)
    examples: dict = field(default_factory=dict)    # Phase 2: step -> measured/predicted images
    weights: list = field(default_factory=list)     # Phase 3: one dict per step (see models/fusion.py)


def run_mission(scene, poses, degradation=None, seed=0, snapshot_steps=(), capture_rgb=False,
                predict=False, example_steps=(), policy=None):
    """Fly `poses` through `scene` and return a MissionResult. Step numbers are 1-based."""
    range_cam = RangeCamera()
    rgb_cam = RgbCamera()
    factor = rgb_cam.model.width // range_cam.model.width  # RGB pixels per range pixel, per side (3)
    degrader = Degrader(degradation or DegradationConfig(), seed=seed)
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    colors = ColorMap(scene.grid_shape)
    truth = scene.ground_truth_occupancy()
    result = MissionResult(grid=grid)
    predict = predict or policy is not None
    capture_rgb = capture_rgb or predict

    for step, pose in enumerate(poses):
        ranges = range_cam.capture(scene, pose)
        # Phase 1 doesn't use RGB, so skip rendering it unless asked (saves time).
        rgb = rgb_cam.capture(scene, pose) if capture_rgb else np.zeros(ranges.shape + (3,))
        frame = degrader.process(step, pose, ranges, rgb)
        if frame is None:
            if predict:
                result.features.append(missing_frame_features())
            if policy is not None:
                result.weights.append(policy.step(step, None))
        else:
            dirs = range_cam.model.ray_directions(frame.reported_pose)
            measured = frame.ranges.ravel()
            if predict:
                rgb_small = block_average(frame.rgb, factor).reshape(-1, 3)
                predicted, predicted_hits = predict_ranges(grid, frame.reported_pose.position, dirs,
                                                           range_cam.model.max_range)
                predicted_rgb = colors.predict(predicted_hits)
                features = range_features(measured, predicted)
                features.update(rgb_features(rgb_small, predicted_rgb, frame.rgb))
                features["frame_missing"] = 0.0
                result.features.append(features)
                if step + 1 in example_steps:
                    shape = frame.ranges.shape
                    result.examples[step + 1] = {
                        "measured": frame.ranges.copy(), "predicted": predicted.reshape(shape),
                        "measured_rgb": rgb_small.reshape(shape + (3,)),
                        "predicted_rgb": predicted_rgb.reshape(shape + (3,)),
                    }
            w = policy.step(step, features) if policy is not None else {"w_range": 1.0, "w_rgb": 1.0}
            if policy is not None:
                result.weights.append(w)
            hits = grid.integrate_scan(frame.reported_pose.position, dirs, measured,
                                       range_cam.model.max_range, weight=w["w_range"])
            if predict:
                colors.integrate(hits, rgb_small, weight=w["w_rgb"])
            result.frames_used += 1
            result.reported_path.append(frame.reported_pose.position)
        result.metrics.append(map_metrics(grid, truth))
        if step + 1 in snapshot_steps:
            result.snapshots[step + 1] = grid.log_odds.copy()
    return result
