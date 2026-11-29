"""
expected_observation.py - what SHOULD the sensors see, according to the drone's own map?

Plain-English summary
---------------------
Before a new frame is used, we ask the map: "if the world really looks like
you think it does, what would the camera measure from here?" We answer by
ray-casting through the MAP (not the true scene), using the pose the drone
believes it is at. The result is a predicted range image, and, using the
colour map, a predicted RGB (Red-Green-Blue) image.

For each ray we walk voxel by voxel (same Amanatides & Woo walk as the map update),
skipping the sensor's own voxel (the drone is in it, so it must be free):
  * first voxel believed occupied (p > 0.5)   -> predicted distance = where the ray ENTERS it
  * a never-observed voxel comes first        -> prediction "unknown" (NaN); the map can't say
  * all voxels free up to max range           -> prediction "no return" (inf)
  * the ray leaves the mapped area first      -> "no return" (inf); we assume nothing is out there

Because the map is made of 0.5 m cubes, a prediction can be off by up to about
one voxel even when everything is working: the real surface is somewhere INSIDE
the voxel, but we predict the voxel's front face. So clean frames have small,
mostly positive residuals (measured - predicted), not zero.
"""

import numpy as np


def predict_ranges(grid, origin, directions, max_range):
    """Predicted distance along each ray, according to the occupancy grid.

    Returns
      predicted  : (N,) metres; np.inf = no return expected, np.nan = unknown
      hit_voxels : list of N voxel indices (i, j, k) of the predicted surface, or None
    """
    origin = np.asarray(origin, dtype=float)
    believed_occupied = grid.believed_occupied()
    predicted = np.full(len(directions), np.inf)
    hit_voxels = [None] * len(directions)
    for n, direction in enumerate(directions):
        voxels, entries = grid.traverse(origin, origin + direction * max_range, return_entry=True)
        for voxel, entry in zip(voxels[1:], entries[1:]):  # [1:] skips the sensor's own voxel
            if not grid.in_bounds(voxel):
                break                                   # left the mapped area: expect no return
            if not grid.observed[voxel]:
                predicted[n] = np.nan                   # unknown space: no prediction possible
                break
            if believed_occupied[voxel]:
                predicted[n] = entry * max_range        # enter the surface voxel here
                hit_voxels[n] = voxel
                break
    return predicted, hit_voxels


if __name__ == "__main__":
    # Quick self-check: run `python -m models.expected_observation` from the repo root.
    from models.occupancy_grid import OccupancyGrid
    from planner.baselines import fixed_orbit
    from simulator.scene import Scene
    from simulator.sensors import RangeCamera

    scene, camera = Scene(), RangeCamera()
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    poses = fixed_orbit(scene)
    for pose in poses[:40]:  # build a map from the first 40 clean frames
        grid.integrate_scan(pose.position, camera.model.ray_directions(pose),
                            camera.capture(scene, pose).ravel(), camera.model.max_range)

    pose = poses[40]  # a pose the map has not been updated from yet
    dirs = camera.model.ray_directions(pose)
    measured = camera.capture(scene, pose).ravel()
    predicted, _ = predict_ranges(grid, pose.position, dirs, camera.model.max_range)

    both = np.isfinite(measured) & np.isfinite(predicted)
    residual = measured[both] - predicted[both]
    print(f"Pose {pose}")
    print(f"Pixels with a finite prediction AND measurement: {both.sum()} of {len(measured)}")
    print(f"Unknown predictions: {np.isnan(predicted).sum()}, "
          f"no-return predictions: {np.isinf(predicted).sum()} (measured no-return: {np.isinf(measured).sum()})")
    print(f"Residual = measured - predicted (m): median {np.median(residual):.3f}, "
          f"mean {residual.mean():.3f}, 95th percentile of |residual| {np.percentile(np.abs(residual), 95):.3f}")
    print(f"Centre row, measured : {np.round(measured.reshape(24, 32)[12, ::4], 2)}")
    print(f"Centre row, predicted: {np.round(predicted.reshape(24, 32)[12, ::4], 2)}")
