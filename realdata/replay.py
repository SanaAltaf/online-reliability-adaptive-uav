"""
replay.py - feed RECORDED frames through the unchanged mapping / reliability pipeline (open loop).

Plain-English summary
---------------------
In simulation, `experiments.mission.Mapper` renders each frame from the toy scene and then runs
the per-frame loop: degrade -> predict from the map -> residual features -> trust policy ->
weighted fusion -> score. `ReplayMapper` below runs EXACTLY the same loop, calling the same
functions (Degrader, predict_ranges, ColorMap, range_features, rgb_features, the fusion
policies, integrate_scan, map_metrics), but takes each frame from a recording instead of the
simulator. Nothing in models/ or simulator/ is modified. tests/test_replay.py checks this: replaying
simulator frames through ReplayMapper gives bit-for-bit the same features, weights and map as Mapper.

Only the INPUT side differs from the simulator, in three ways:

1. Full 6-DoF camera. The simulator's Pose is position + yaw with a fixed 20 deg tilt; a handheld
   or flying camera also rolls and pitches. Here each frame carries a 4x4 camera-to-world matrix
   T, and ray directions are  R @ (unit ray through each pixel, from the intrinsics K).
   The Degrader still works on positions only (pose drift is a position random walk, as in the
   paper), so we hand it the position, and rebuild the reported pose as
   (true rotation, degraded position).

2. Resolution. The pipeline works at the paper's sizes: a 32 x 24 range image and a 96 x 72 RGB
   image (3x, so models.color_map.block_average pairs each range pixel with a 3x3 RGB block).
   From a 640 x 480 RGB-D camera each range pixel is one 20 x 20 block:
     * the ray goes through the block's centre;
     * its depth is the median of the valid depths in the central 4 x 4 pixels (a small window, so
       a range pixel almost never mixes the two sides of an object edge); fewer than half valid ->
       missing (NaN);
     * depth (distance along the optical axis, z) becomes range (distance along the ray):
       range = z * |K^-1 [u, v, 1]|.
   The RGB image is area-averaged to 96 x 72, so blur sigma (in pixels) means the same thing as in
   the simulator's 96 x 72 camera.

3. Scale. A desk scene ~1 m away needs smaller voxels and a shorter max range than the 20 m
   simulated world (paper: 0.5 m voxels, 15 m). Defaults here: 5 cm voxels (about the spacing of
   neighbouring rays at 1 m) and 4 m max range (Kinect depth is unreliable beyond that).
   The residual feature "large_residual_fraction" uses a fixed 1 m threshold in models/residuals.py,
   documented as "about two voxels"; `large_residual` lets the replay use two voxels at the real
   scale instead (None = keep the module's 1 m). This changes a scale parameter, not the algorithm.

Missing depth (Kinect value 0) is NaN = "no information" (not inf = "no return"), so a hole in
the depth image never carves free space through real objects.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from experiments.mission import MissionResult
from models.color_map import ColorMap, block_average
from models.expected_observation import predict_ranges
from models.metrics import map_metrics
from models.occupancy_grid import OccupancyGrid
from models.residuals import missing_frame_features, range_features, rgb_features
from simulator.degradations import Degrader, DegradationConfig
from simulator.sensors import Pose


# ---- camera model -------------------------------------------------------------------------------
class RgbdCamera:
    """Maps a full-resolution registered RGB-D frame onto the pipeline's ray grid.

    K            : 3x3 intrinsics of the full-resolution image
    image_size   : (width, height) of the full-resolution image
    range_size   : (width, height) of the range image used by the pipeline (paper: 32 x 24)
    rgb_factor   : RGB pixels per range pixel along each axis (paper: 3 -> 96 x 72)
    depth_window : side of the central window whose median depth is used per range pixel
    """

    def __init__(self, K, image_size=(640, 480), range_size=(32, 24), rgb_factor=3, depth_window=4):
        self.K = np.asarray(K, dtype=float)
        self.image_w, self.image_h = image_size
        self.width, self.height = range_size
        self.rgb_factor = rgb_factor
        self.block_w, self.block_h = self.image_w / self.width, self.image_h / self.height
        # Centre of each block, in full-resolution pixel coordinates (pixel i spans i-0.5 .. i+0.5).
        self.u = (np.arange(self.width) + 0.5) * self.block_w - 0.5
        self.v = (np.arange(self.height) + 0.5) * self.block_h - 0.5
        uu, vv = np.meshgrid(self.u, self.v)  # (height, width), rows top-to-bottom like an image
        pix = np.stack([uu, vv, np.ones_like(uu)], axis=-1).reshape(-1, 3)
        rays = pix @ np.linalg.inv(self.K).T            # z = 1 on every ray
        self.z_to_range = np.linalg.norm(rays, axis=1)  # range = z * this
        self.dirs_cam = rays / self.z_to_range[:, None]  # unit rays, camera optical frame (N, 3)
        self.depth_window = depth_window

    def ray_directions(self, T_world_cam):
        """Unit ray directions in world coordinates, (height*width, 3), same pixel order as the images."""
        return self.dirs_cam @ np.asarray(T_world_cam)[:3, :3].T

    def depth_to_ranges(self, depth):
        """Full-resolution z-depth (metres, NaN = missing) -> (height, width) range image along each ray."""
        h = self.depth_window // 2
        out = np.full((self.height, self.width), np.nan)
        for r, v in enumerate(self.v):
            rows = slice(int(np.floor(v)) - h + 1, int(np.floor(v)) + h + 1)
            for c, u in enumerate(self.u):
                patch = depth[rows, int(np.floor(u)) - h + 1:int(np.floor(u)) + h + 1]
                valid = patch[np.isfinite(patch)]
                if valid.size * 2 >= patch.size:
                    out[r, c] = np.median(valid)
        return out * self.z_to_range.reshape(self.height, self.width)

    def rgb_small(self, rgb_uint8):
        """Full-resolution uint8 RGB -> (rgb_factor*height, rgb_factor*width, 3) float image in 0..1."""
        size = (self.width * self.rgb_factor, self.height * self.rgb_factor)
        return cv2.resize(rgb_uint8, size, interpolation=cv2.INTER_AREA).astype(float) / 255.0


@dataclass
class ReplayFrame:
    """One recorded frame, already at pipeline resolution."""

    T_world_cam: np.ndarray  # (4, 4) ground-truth camera-to-world pose
    ranges: np.ndarray       # (H, W) metres along each ray; inf = no return, NaN = missing
    rgb: np.ndarray          # (3H, 3W, 3) float 0..1
    timestamp: float = np.nan


def prepare_tum(seq, camera, stride=1, cache=None):
    """Convert a TumSequence to a list of ReplayFrames (every `stride`-th frame), optionally cached as .npz."""
    if cache is not None and Path(cache).exists():
        d = np.load(cache)
        return [ReplayFrame(T, r, c, t) for T, r, c, t in zip(d["T"], d["ranges"], d["rgb"], d["t"])]
    frames = []
    for i in range(0, len(seq), stride):
        f = seq[i]
        frames.append(ReplayFrame(f.T_world_cam, camera.depth_to_ranges(f.depth), camera.rgb_small(f.rgb),
                                  f.timestamp))
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, T=np.array([f.T_world_cam for f in frames]),
                            ranges=np.array([f.ranges for f in frames]),
                            rgb=np.array([f.rgb for f in frames]).astype(np.float32),
                            t=np.array([f.timestamp for f in frames]))
    return frames


def grid_for_frames(frames, camera, voxel_size=0.05, max_range=4.0, margin=0.25):
    """An empty OccupancyGrid whose box covers every camera position and every measured point."""
    points = []
    for f in frames:
        dirs = camera.ray_directions(f.T_world_cam)
        r = f.ranges.ravel()
        ok = np.isfinite(r) & (r <= max_range)
        points.append(f.T_world_cam[:3, 3] + dirs[ok] * r[ok, None])
        points.append(f.T_world_cam[:3, 3][None])
    points = np.concatenate(points)
    lo = np.floor((points.min(axis=0) - margin) / voxel_size) * voxel_size
    hi = np.ceil((points.max(axis=0) + margin) / voxel_size) * voxel_size
    shape = tuple(int(round(n)) for n in (hi - lo) / voxel_size)
    return OccupancyGrid(shape, voxel_size, origin=lo)


# ---- the replay loop ----------------------------------------------------------------------------
class ReplayMapper:
    """experiments.mission.Mapper's per-frame loop, fed by recorded frames instead of the simulator."""

    def __init__(self, grid, camera, max_range, degradation=None, seed=0, policy=None, predict=True,
                 truth=None, large_residual=None):
        self.grid = grid
        self.camera = camera
        self.max_range = max_range
        self.colors = ColorMap(grid.shape)
        self.degrader = Degrader(degradation or DegradationConfig(), seed=seed)
        self.policy = policy
        self.predict = predict or policy is not None
        self.truth = truth                    # reference occupancy for scoring (Task 7); None = no metrics
        self.large_residual = large_residual  # None = models.residuals.LARGE_RESIDUAL (1 m)
        self.result = MissionResult(grid=grid, colors=self.colors)

    def step(self, step, frame):
        """Process one recorded frame. Returns the (possibly degraded) Frame, or None if it was dropped."""
        result, grid, policy = self.result, self.grid, self.policy
        T = frame.T_world_cam
        # The Degrader only reads and perturbs the position; the rotation is re-attached below.
        degraded = self.degrader.process(step, Pose(*T[:3, 3]), frame.ranges, frame.rgb)
        if degraded is None:
            if self.predict:
                result.features.append(missing_frame_features())
            if policy is not None:
                result.weights.append(policy.step(step, None))
        else:
            reported_T = T.copy()
            reported_T[:3, 3] = degraded.reported_pose.position
            origin = reported_T[:3, 3]
            dirs = self.camera.ray_directions(reported_T)
            measured = degraded.ranges.ravel()
            rgb_small = block_average(degraded.rgb, self.camera.rgb_factor).reshape(-1, 3)
            features = None
            if self.predict:
                predicted, predicted_hits = predict_ranges(grid, origin, dirs, self.max_range)
                predicted_rgb = self.colors.predict(predicted_hits)
                features = range_features(measured, predicted)
                # Share of rays the current map can predict at all (depends on the map and pose only, not on
                # the measurement), used by the optional overlap check in Calibration.sensor_scores.
                features["map_coverage"] = float(np.isfinite(predicted).mean())
                if self.large_residual is not None:
                    comparable = np.isfinite(measured) & np.isfinite(predicted)
                    r = measured[comparable] - predicted[comparable]
                    features["large_residual_fraction"] = (float(np.mean(np.abs(r) > self.large_residual))
                                                           if r.size else np.nan)
                features.update(rgb_features(rgb_small, predicted_rgb, degraded.rgb))
                features["frame_missing"] = 0.0
                result.features.append(features)
            w = policy.step(step, features) if policy is not None else {"w_range": 1.0, "w_rgb": 1.0}
            if policy is not None:
                result.weights.append(w)
            hits = grid.integrate_scan(origin, dirs, measured, self.max_range, weight=w["w_range"])
            if self.predict:
                self.colors.integrate(hits, rgb_small, weight=w["w_rgb"])
            result.frames_used += 1
            result.reported_path.append(origin.copy())
        result.true_path.append(T[:3, 3].copy())
        if self.truth is not None:
            result.metrics.append(map_metrics(grid, self.truth))
        return degraded


def run_replay(frames, grid, camera, max_range, degradation=None, seed=0, policy=None, predict=True,
               truth=None, large_residual=None, metrics_every_step=False):
    """Replay `frames` (list of ReplayFrame) and return a MissionResult.

    Scoring the whole grid after every frame is slow at fine resolution, so by default the map is
    scored only after the last frame (metrics_every_step=True scores every frame).
    """
    mapper = ReplayMapper(grid, camera, max_range, degradation, seed, policy, predict,
                          truth if metrics_every_step else None, large_residual)
    for step, frame in enumerate(frames):
        mapper.step(step, frame)
    if truth is not None and not metrics_every_step:
        mapper.result.metrics.append(map_metrics(grid, truth))
    return mapper.result


def sim_pose_to_matrix(pose, tilt_down_deg=20.0):
    """4x4 camera-to-world (optical frame) for a simulator Pose, matching simulator.sensors.CameraModel.

    The simulator's camera body frame is x forward, y left, z up; the optical frame is x right,
    y down, z forward, so  body = M @ optical  with the columns of M below.
    """
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    t = np.radians(tilt_down_deg)
    ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    M = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    T = np.eye(4)
    T[:3, :3] = rz @ ry @ M
    T[:3, 3] = pose.position
    return T
