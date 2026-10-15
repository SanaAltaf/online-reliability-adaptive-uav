"""
color_map.py - remember a colour for each voxel, so we can predict what the RGB camera should see.

Plain-English summary
---------------------
The occupancy grid only says WHERE things are. To predict an RGB
(Red-Green-Blue) image we also need to know what colour they are.

Pairing colours with voxels: the RGB camera (96 x 72 pixels) and the range
camera (32 x 24) point the same way with the same field of view, so each range
pixel covers exactly a 3 x 3 block of RGB pixels. We average each block
("block_average") to get one colour per range pixel. When that range pixel's
ray hits a voxel, the voxel receives the colour. This is how real RGB-D
(colour + depth) cameras are used: colour and depth are aligned pixel by pixel.

Each voxel keeps a running average of every colour it has received. To predict
an RGB image, we look up the colour of the voxel each ray is predicted to hit
(from models/expected_observation.py).

Note: the simulated camera shades each face of a box differently (sunlit vs.
shadow), so a voxel at a corner sees a mix of colours. Even clean frames
therefore have a small colour residual.
"""

import numpy as np


def block_average(rgb, factor):
    """Shrink an (H, W, 3) image by averaging each `factor` x `factor` block -> (H/factor, W/factor, 3)."""
    h, w, c = rgb.shape
    return rgb.reshape(h // factor, factor, w // factor, factor, c).mean(axis=(1, 3))


class ColorMap:
    def __init__(self, shape):
        self.color_sum = np.zeros(tuple(shape) + (3,))
        self.count = np.zeros(tuple(shape))  # total weight received (a plain count when every weight is 1)

    def integrate(self, hit_voxels, colors, weight=1.0):
        """Add one colour (row of `colors`, shape (N, 3)) to each voxel in `hit_voxels` (None = skip).

        `weight` (0..1) says how much this frame's colours count in the running average (Phase 3 trust).
        """
        if weight <= 0:
            return
        keep = [n for n, v in enumerate(hit_voxels) if v is not None and np.all(np.isfinite(colors[n]))]
        if not keep:
            return
        i, j, k = np.array([hit_voxels[n] for n in keep]).T
        np.add.at(self.color_sum, (i, j, k), weight * colors[keep])  # add.at handles repeated voxels
        np.add.at(self.count, (i, j, k), weight)

    def predict(self, hit_voxels):
        """Average colour of each voxel in `hit_voxels`; NaN where None or never coloured. Shape (N, 3)."""
        out = np.full((len(hit_voxels), 3), np.nan)
        for n, v in enumerate(hit_voxels):
            if v is not None and self.count[v] > 0:
                out[n] = self.color_sum[v] / self.count[v]
        return out


if __name__ == "__main__":
    # Quick self-check: run `python -m models.color_map` from the repo root.
    from scipy.ndimage import gaussian_filter

    from models.expected_observation import predict_ranges
    from models.occupancy_grid import OccupancyGrid
    from planner.baselines import fixed_orbit
    from simulator.scene import Scene
    from simulator.sensors import RangeCamera, RgbCamera

    scene, range_cam, rgb_cam = Scene(), RangeCamera(), RgbCamera()
    factor = rgb_cam.model.width // range_cam.model.width  # 3
    grid, colors = OccupancyGrid(scene.grid_shape, scene.voxel_size), ColorMap(scene.grid_shape)
    poses = fixed_orbit(scene)
    for pose in poses[:40]:
        dirs = range_cam.model.ray_directions(pose)
        hits = grid.integrate_scan(pose.position, dirs, range_cam.capture(scene, pose).ravel(),
                                   range_cam.model.max_range)
        colors.integrate(hits, block_average(rgb_cam.capture(scene, pose), factor).reshape(-1, 3))
    print(f"Voxels with a colour after 40 frames: {(colors.count > 0).sum()}")

    pose = poses[40]
    _, predicted_hits = predict_ranges(grid, pose.position, range_cam.model.ray_directions(pose),
                                       range_cam.model.max_range)
    predicted_rgb = colors.predict(predicted_hits)
    clean = rgb_cam.capture(scene, pose)
    blurred = gaussian_filter(clean, sigma=(2, 2, 0))
    for name, image in [("clean", clean), ("blurred (sigma 2 px)", blurred)]:
        measured = block_average(image, factor).reshape(-1, 3)
        ok = np.all(np.isfinite(predicted_rgb), axis=1)
        err = np.abs(measured[ok] - predicted_rgb[ok]).mean(axis=1)
        print(f"{name:<21} pixels compared {ok.sum()}, mean |colour residual| {err.mean():.4f}, "
              f"95th percentile {np.percentile(err, 95):.4f}  (colours are 0..1)")
