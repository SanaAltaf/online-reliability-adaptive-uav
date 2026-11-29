"""
degradations.py - deliberately corrupt sensor data, so we can study what goes wrong.

Plain-English summary
---------------------
Real sensors do not always deliver clean data. This module sits between the
perfect simulated sensors and the mapping code, and can switch on any mix of
these problems:

  blur          The RGB (colour) image is smeared (like motion blur or a dirty lens).
  dropped frames A whole frame (range + RGB) sometimes never arrives (e.g. packet loss).
  sparse returns Some range pixels come back empty (NaN = "not a number" = missing),
                 like a LiDAR (Light Detection And Ranging) beam that gets no echo.
  range bias    Every distance reads too long (or short) by a fixed amount, like a
                 miscalibrated depth sensor.
  pose drift    The drone's own position estimate slowly wanders away from the truth.
                 The sensor data is fine, but the map places it in the wrong spot.
  time offset   Data arrives late but is stamped as "now", so it gets paired with the
                 wrong pose (a time-synchronisation error).
  exposure      (Phase 5) The RGB image is too dark or too bright. Every pixel is multiplied
                 by `exposure_gain` and clipped to 0..1: a gain below 1 is low light, above 1
                 is overexposure (bright parts saturate to white).
  pixel noise   (Phase 5) Random noise added to every RGB pixel. A dark scene is usually
                 brightened by the camera, which amplifies noise, so low light combines a
                 gain below 1 with noise.

All switches are OFF by default (DegradationConfig()). `start_step` lets a
problem begin partway through a flight. Randomness uses a seeded generator so
every run is repeatable.

Note for Phase 1: the map is built from range data only, so RGB blur does not
change the map yet. It is included so that later phases can use it.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from simulator.sensors import Pose


@dataclass
class DegradationConfig:
    blur_sigma: float = 0.0        # Gaussian blur width on the RGB image, in pixels (0 = off)
    drop_prob: float = 0.0         # probability that a whole frame is lost (0..1)
    sparse_fraction: float = 0.0   # fraction of range pixels that return nothing (0..1)
    range_bias: float = 0.0        # metres added to every valid range reading
    pose_drift_std: float = 0.0    # metres of random position drift added per step
    time_offset_steps: int = 0     # data is this many steps old but stamped as current
    exposure_gain: float = 1.0     # RGB brightness multiplier (1 = off; <1 low light, >1 overexposure)
    pixel_noise_std: float = 0.0   # standard deviation of noise added to each RGB pixel (0..1 scale)
    start_step: int = 0            # degradations are active from this step onward


@dataclass
class Frame:
    """What the mapping code actually receives at one time step."""

    step: int
    reported_pose: Pose   # where the drone THINKS it is
    ranges: np.ndarray    # (H, W) range image, metres; inf = no return, NaN = missing
    rgb: np.ndarray       # (H, W, 3) colour image, 0..1


class Degrader:
    """Applies a DegradationConfig to a stream of clean sensor readings, one step at a time."""

    def __init__(self, config=None, seed=0):
        self.config = config or DegradationConfig()
        self.rng = np.random.default_rng(seed)
        self.drift = np.zeros(3)  # accumulated pose-estimate error, metres
        self.history = deque(maxlen=self.config.time_offset_steps + 1)  # recent clean readings

    def process(self, step, true_pose, ranges, rgb):
        """Turn clean data captured at `true_pose` into a (possibly corrupted) Frame, or None if dropped."""
        c = self.config
        active = step >= c.start_step
        self.history.append((ranges, rgb))

        # Time offset: hand over the OLDEST reading in the buffer, labelled with the current pose.
        if active and c.time_offset_steps > 0:
            ranges, rgb = self.history[0]
        ranges, rgb = ranges.copy(), rgb.copy()

        # Pose drift: a random walk; each step adds a small random nudge that never goes away.
        if active and c.pose_drift_std > 0:
            self.drift += self.rng.normal(0.0, c.pose_drift_std, size=3)
        reported = Pose(*(true_pose.position + self.drift), yaw=true_pose.yaw)

        if not active:
            return Frame(step, reported, ranges, rgb)

        if c.drop_prob > 0 and self.rng.random() < c.drop_prob:
            return None
        if c.sparse_fraction > 0:
            ranges[self.rng.random(ranges.shape) < c.sparse_fraction] = np.nan
        if c.range_bias != 0:
            ranges[np.isfinite(ranges)] += c.range_bias
        if c.blur_sigma > 0:
            rgb = gaussian_filter(rgb, sigma=(c.blur_sigma, c.blur_sigma, 0))  # don't blur across colours
        if c.exposure_gain != 1.0 or c.pixel_noise_std > 0:
            noise = self.rng.normal(0.0, c.pixel_noise_std, rgb.shape) if c.pixel_noise_std > 0 else 0.0
            rgb = np.clip(rgb * c.exposure_gain + noise, 0.0, 1.0)
        return Frame(step, reported, ranges, rgb)


if __name__ == "__main__":
    # Quick self-check: run `python -m simulator.degradations` from the repo root.
    from scipy.ndimage import laplace

    from simulator.scene import Scene
    from simulator.sensors import RangeCamera, RgbCamera

    scene, range_cam, rgb_cam = Scene(), RangeCamera(), RgbCamera()
    pose = Pose(2.0, 10.0, 3.0, yaw=0.0)
    clean_r, clean_rgb = range_cam.capture(scene, pose), rgb_cam.capture(scene, pose)
    centre = (12, 16)

    def sharpness(img):
        """Variance of the Laplacian (a standard focus measure): how much fine detail the image has."""
        return laplace(img.mean(axis=2)).var()

    def show(name, config, steps=1):
        d = Degrader(config, seed=0)
        frames = [d.process(s, pose, clean_r, clean_rgb) for s in range(steps)]
        lost = sum(fr is None for fr in frames)
        f = next(fr for fr in reversed(frames) if fr is not None)  # last frame that arrived
        print(f"{name:<15} -> centre range {f.ranges[centre]:6.2f} m | missing {np.isnan(f.ranges).mean():5.1%} | "
              f"RGB sharpness {sharpness(f.rgb):.4f} | pose error "
              f"{np.linalg.norm(f.reported_pose.position - pose.position):.2f} m | frames lost {lost}/{steps}")

    show("clean", DegradationConfig())
    show("blur", DegradationConfig(blur_sigma=2.0))
    show("sparse 40%", DegradationConfig(sparse_fraction=0.4))
    show("range bias +1m", DegradationConfig(range_bias=1.0))
    show("pose drift", DegradationConfig(pose_drift_std=0.1), steps=30)
    show("dropped 30%", DegradationConfig(drop_prob=0.3), steps=30)
    show("low light", DegradationConfig(exposure_gain=0.3, pixel_noise_std=0.02))
    show("overexposure", DegradationConfig(exposure_gain=2.5))
