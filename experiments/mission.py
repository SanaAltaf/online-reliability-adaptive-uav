"""
mission.py - fly the drone and build the map, step by step.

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

Steps 1-6 for one frame live in the `Mapper` class. Two ways to fly:
  run_mission      (Phases 1-3) follows a list of poses fixed before take-off.
  run_closed_loop  (Phase 4) asks a PLANNER for each next pose, using the map built so
                   far, and stops when the battery budget is used up or the planner is
                   finished. It also records energy used and the true clearance to objects.
"""

from dataclasses import dataclass, field

import numpy as np

from models.color_map import ColorMap, block_average
from models.expected_observation import predict_ranges
from models.metrics import map_metrics
from models.occupancy_grid import OccupancyGrid
from models.residuals import missing_frame_features, range_features, rgb_features
from planner.energy import EnergyModel
from simulator.degradations import Degrader, DegradationConfig
from simulator.sensors import Pose, RangeCamera, RgbCamera


@dataclass
class MissionResult:
    metrics: list = field(default_factory=list)     # one dict per step (see models/metrics.py)
    snapshots: dict = field(default_factory=dict)   # step number -> copy of the map's log-odds
    reported_path: list = field(default_factory=list)  # where the drone believed it was
    frames_used: int = 0
    grid: OccupancyGrid = None
    colors: ColorMap = None                         # Phase 5: the colour map, for color_view_error
    features: list = field(default_factory=list)    # Phase 2: one dict per step (see models/residuals.py)
    examples: dict = field(default_factory=dict)    # Phase 2: step -> measured/predicted images
    weights: list = field(default_factory=list)     # Phase 3: one dict per step (see models/fusion.py)
    true_path: list = field(default_factory=list)   # Phase 4: where the drone really was, per step
    yaws: list = field(default_factory=list)        # Phase 5: true heading (radians), per step
    energy: list = field(default_factory=list)      # Phase 4: total joules used up to each step
    clearance: list = field(default_factory=list)   # Phase 4: true distance to nearest object, per step
    plan_time: list = field(default_factory=list)   # Phase 4: seconds the planner took, per step
    collided: bool = False                          # Phase 4: did a move pass through an object?
    end_reason: str = ""                            # Phase 4: why the mission stopped


class Mapper:
    """Steps 1-6 above for one frame at a time; keeps the map, colour map and result."""

    def __init__(self, scene, degradation=None, seed=0, capture_rgb=False, predict=False,
                 example_steps=(), policy=None, occupied_threshold=0.0):
        self.scene = scene
        self.range_cam = RangeCamera()
        self.rgb_cam = RgbCamera()
        self.factor = self.rgb_cam.model.width // self.range_cam.model.width  # RGB pixels per range pixel (3)
        self.degrader = Degrader(degradation or DegradationConfig(), seed=seed)
        self.grid = OccupancyGrid(scene.grid_shape, scene.voxel_size, occupied_threshold=occupied_threshold)
        self.colors = ColorMap(scene.grid_shape)
        self.truth = scene.ground_truth_occupancy()
        self.result = MissionResult(grid=self.grid, colors=self.colors)
        self.policy = policy
        self.predict = predict or policy is not None
        self.capture_rgb = capture_rgb or self.predict
        self.example_steps = example_steps

    def step(self, step, pose, snapshot=False):
        """Process the frame captured at TRUE pose `pose`. Returns the Frame, or None if it was dropped."""
        result, grid, policy = self.result, self.grid, self.policy
        ranges = self.range_cam.capture(self.scene, pose)
        # Phase 1 doesn't use RGB, so skip rendering it unless asked (saves time).
        rgb = self.rgb_cam.capture(self.scene, pose) if self.capture_rgb else np.zeros(ranges.shape + (3,))
        frame = self.degrader.process(step, pose, ranges, rgb)
        if frame is None:
            if self.predict:
                result.features.append(missing_frame_features())
            if policy is not None:
                result.weights.append(policy.step(step, None))
        else:
            dirs = self.range_cam.model.ray_directions(frame.reported_pose)
            measured = frame.ranges.ravel()
            max_range = self.range_cam.model.max_range
            if self.predict:
                rgb_small = block_average(frame.rgb, self.factor).reshape(-1, 3)
                predicted, predicted_hits = predict_ranges(grid, frame.reported_pose.position, dirs, max_range)
                predicted_rgb = self.colors.predict(predicted_hits)
                features = range_features(measured, predicted)
                features.update(rgb_features(rgb_small, predicted_rgb, frame.rgb))
                features["frame_missing"] = 0.0
                result.features.append(features)
                if step + 1 in self.example_steps:
                    shape = frame.ranges.shape
                    result.examples[step + 1] = {
                        "measured": frame.ranges.copy(), "predicted": predicted.reshape(shape),
                        "measured_rgb": rgb_small.reshape(shape + (3,)),
                        "predicted_rgb": predicted_rgb.reshape(shape + (3,)),
                    }
            w = policy.step(step, features) if policy is not None else {"w_range": 1.0, "w_rgb": 1.0}
            if policy is not None:
                result.weights.append(w)
            hits = grid.integrate_scan(frame.reported_pose.position, dirs, measured, max_range,
                                       weight=w["w_range"])
            if self.predict:
                self.colors.integrate(hits, rgb_small, weight=w["w_rgb"])
            result.frames_used += 1
            result.reported_path.append(frame.reported_pose.position)
        result.metrics.append(map_metrics(grid, self.truth))
        if snapshot:
            result.snapshots[step + 1] = grid.log_odds.copy()
        return frame


def run_mission(scene, poses, degradation=None, seed=0, snapshot_steps=(), capture_rgb=False,
                predict=False, example_steps=(), policy=None, occupied_threshold=0.0):
    """Fly `poses` through `scene` and return a MissionResult. Step numbers are 1-based."""
    mapper = Mapper(scene, degradation, seed, capture_rgb, predict, example_steps, policy, occupied_threshold)
    for step, pose in enumerate(poses):
        mapper.step(step, pose, snapshot=step + 1 in snapshot_steps)
    return mapper.result


def run_closed_loop(scene, planner, start, energy_budget, degradation=None, seed=0, policy=None,
                    max_steps=400, energy_model=None, snapshot_steps=(), predict=False, occupied_threshold=0.0):
    """Phase 4: let `planner` choose every move from the drone's own map.

    planner      : object with next_pose(grid, believed_pose, weights) -> Pose, or None when finished
    start        : the TRUE take-off Pose (the drone also believes it is here at first)
    energy_budget: joules; the mission stops before a move that would exceed it

    The drone flies so that it moves by (planned pose - believed pose): if its pose
    estimate has drifted, the TRUE path is shifted by the same amount, as on a real drone.
    """
    import time

    energy_model = energy_model or EnergyModel()
    mapper = Mapper(scene, degradation, seed, predict=predict, policy=policy, occupied_threshold=occupied_threshold)
    result = mapper.result
    true_pose = believed = start
    used = 0.0
    for step in range(max_steps):
        frame = mapper.step(step, true_pose, snapshot=step + 1 in snapshot_steps)
        if frame is not None:
            believed = frame.reported_pose  # the pose estimate that came with the frame
        result.true_path.append(true_pose.position)
        result.yaws.append(true_pose.yaw)
        result.energy.append(used)
        result.clearance.append(scene.clearance(true_pose.position))

        weights = result.weights[-1] if result.weights else None
        t0 = time.perf_counter()
        target = planner.next_pose(mapper.grid, believed, weights)
        result.plan_time.append(time.perf_counter() - t0)
        if target is None:
            result.end_reason = "planner finished"
            break
        cost = energy_model.move_energy(believed, target)
        if used + cost > energy_budget:
            result.end_reason = "battery budget used"
            break
        used += cost

        move = target.position - believed.position
        new_true = Pose(*(true_pose.position + move), yaw=target.yaw)
        # Check the straight TRUE path for contact with any object (every 10 cm).
        n = max(int(np.ceil(np.linalg.norm(move) / 0.1)), 1)
        if any(scene.clearance(true_pose.position + move * t) <= 0.0 for t in np.linspace(0, 1, n + 1)):
            result.collided = True
            result.end_reason = "collision"
            break
        true_pose = new_true
        believed = Pose(*target.position, yaw=target.yaw)  # until the next frame's estimate arrives
    else:
        result.end_reason = "step limit"
    return result
