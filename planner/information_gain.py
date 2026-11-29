"""
information_gain.py - how much would a view from here reduce the map's uncertainty?

Plain-English summary
---------------------
Each voxel's uncertainty is measured by its ENTROPY (in bits):
    H(p) = -p log2 p - (1 - p) log2 (1 - p)
H = 1 bit for an unknown voxel (p = 0.5) and close to 0 for a voxel the map is
sure about (p near 0 or 1).

If the camera looks at a voxel, the map update will add L_HIT (if the voxel is
occupied) or L_MISS (if it is free) to its log-odds. The map's own belief says
those happen with probability p and 1 - p, so the EXPECTED entropy afterwards is
    p * H(L + w L_HIT) + (1 - p) * H(L + w L_MISS)
and the expected INFORMATION GAIN of the voxel is H(now) - H(expected after).
`w` is the fusion weight the frame would get: a trusted sensor (w = 1) teaches the
map a lot, a distrusted one (w = 0.1) very little. With w = 1 this is the usual
geometry-only gain; passing the current trust-based weight makes it "trust-aware".

A view's gain is the sum over the voxels its rays would see. A ray can only see
a voxel if nothing in front of it blocks the view: the chance of that is the
product of (1 - p) over the OBSERVED voxels in front. Unknown voxels are treated
as see-through, the common optimistic choice; otherwise a ray could never look
into unexplored space at all.

Speed: instead of the exact voxel walk used for the map, each ray is sampled
every 0.3 m (less than a voxel) and all rays of all candidate views are handled
at once as numpy arrays. A sample is counted only when it enters a new voxel,
so voxels aren't double-counted along a ray. A coarse 8 x 6-ray camera is used:
enough to compare views, much faster than the real 32 x 24.

References (public): S. Isler, R. Sabzevari, J. Delmerico and D. Scaramuzza, "An information gain
formulation for active volumetric 3D reconstruction", ICRA 2016; J. Delmerico, S. Isler,
R. Sabzevari and D. Scaramuzza, "A comparison of volumetric information gain metrics for active
3D object reconstruction", Autonomous Robots, 2018.
"""

import numpy as np

from simulator.sensors import CameraModel, Pose

GAIN_CAMERA = CameraModel(width=8, height=6)  # same field of view and tilt as the real range camera
SAMPLE_STEP = 0.3                             # metres between samples along a ray
CHUNK = 64                                    # views per numpy batch (limits memory use)


_DIRECTION_CACHE = {}


def _directions(camera, yaw):
    """Ray directions for a heading; cached, because the planners reuse the same 8 headings."""
    key = (id(camera), round(float(yaw), 9))
    if key not in _DIRECTION_CACHE:
        if len(_DIRECTION_CACHE) > 1000:
            _DIRECTION_CACHE.clear()
        _DIRECTION_CACHE[key] = camera.ray_directions(Pose(0.0, 0.0, 0.0, yaw))
    return _DIRECTION_CACHE[key]


def entropy_bits(log_odds):
    """Binary entropy (bits) of the occupancy probability with the given log-odds."""
    p = 1.0 / (1.0 + np.exp(-log_odds))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def expected_gain_per_voxel(grid, weight=1.0):
    """Expected entropy reduction (bits) of every voxel if a frame with this weight observed it."""
    L = grid.log_odds
    p = 1.0 / (1.0 + np.exp(-L))
    after_hit = np.clip(L + weight * grid.l_hit, grid.l_min, grid.l_max)
    after_miss = np.clip(L + weight * grid.l_miss, grid.l_min, grid.l_max)
    gain = entropy_bits(L) - (p * entropy_bits(after_hit) + (1 - p) * entropy_bits(after_miss))
    # The map's simple sensor model plus the clamp limits can make this slightly NEGATIVE for voxels
    # the map is already sure about (e.g. a voxel held at the lower limit can only move up). Looking
    # at well-known space should be worth nothing, not a penalty, so negatives become 0.
    return np.maximum(gain, 0.0)


def view_gains(grid, poses, weight=1.0, camera=GAIN_CAMERA, max_range=15.0):
    """Expected information gain (bits) of each pose in `poses` (a list of Pose)."""
    gain_map = expected_gain_per_voxel(grid, weight)
    p = 1.0 / (1.0 + np.exp(-grid.log_odds))
    opacity = np.where(grid.observed, p, 0.0)  # unknown voxels: see-through
    # log(1 - opacity) summed along a ray gives the log of the chance the view is still clear.
    log_clear = np.log(np.clip(1.0 - opacity, 1e-12, 1.0))
    t = np.arange(SAMPLE_STEP / 2, max_range, SAMPLE_STEP)  # sample distances along each ray

    gain_flat, clear_flat = gain_map.ravel(), log_clear.ravel()
    shape = np.array(grid.shape)
    strides = np.array([grid.shape[1] * grid.shape[2], grid.shape[2], 1])  # voxel (i, j, k) -> one number
    n_voxels = int(np.prod(grid.shape))

    gains = np.zeros(len(poses))
    for start in range(0, len(poses), CHUNK):
        batch = poses[start:start + CHUNK]
        origins = (np.array([q.position for q in batch]) - grid.origin) / grid.voxel_size  # in voxel units
        dirs = np.stack([_directions(camera, q.yaw) for q in batch]) / grid.voxel_size     # (V, R, 3)
        points = origins[:, None, None, :] + dirs[:, :, None, :] * t[None, None, :, None]  # (V, R, S, 3)
        idx = np.floor(points).astype(np.int32)
        inside = np.all((idx >= 0) & (idx < shape), axis=-1)  # (V, R, S)
        # Once a ray leaves the grid it stays out (the world is a box), so stop counting there.
        inside = np.cumprod(inside, axis=-1).astype(bool)
        flat = np.where(inside, idx @ strides, 0)
        # A sample is "new" if it is in a different voxel from the previous sample on the same ray.
        new = np.ones(inside.shape, dtype=bool)
        new[..., 1:] = flat[..., 1:] != flat[..., :-1]
        # Skip the sensor's own voxel (the drone is in it, as in expected_observation.py).
        own = np.floor(origins).astype(np.int32) @ strides
        new &= inside & (flat != own[:, None, None])
        g = np.where(new, gain_flat[flat], 0.0)
        lc = np.where(new, clear_flat[flat], 0.0)
        # Chance the view to this voxel is clear = product over the voxels IN FRONT of it.
        value = g * np.exp(np.cumsum(lc, axis=-1) - lc)
        # Neighbouring rays often pass through the same voxel near the camera; count each voxel
        # once per view (with the best chance of seeing it): sort all (view, voxel) pairs of the
        # batch together, then take each group's maximum.
        keep = value > 0
        view = np.broadcast_to(np.arange(len(batch))[:, None, None], flat.shape)[keep]
        keys = view.astype(np.int64) * n_voxels + flat[keep]
        vals = value[keep]
        if keys.size:
            order = np.argsort(keys)
            keys, vals = keys[order], vals[order]
            firsts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
            best = np.maximum.reduceat(vals, firsts)
            gains[start:start + len(batch)] = np.bincount(keys[firsts] // n_voxels, weights=best,
                                                          minlength=len(batch))
    return gains


if __name__ == "__main__":
    # Quick self-check: run `python -m planner.information_gain` from the repo root.
    import time

    from models.occupancy_grid import OccupancyGrid
    from planner.candidates import CANDIDATE_YAWS, candidate_positions
    from simulator.scene import Scene
    from simulator.sensors import Pose, RangeCamera

    scene, camera = Scene(), RangeCamera()
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    here = Pose(2.0, 10.0, 4.0, yaw=0.0)  # west of the building, facing east
    for _ in range(3):
        grid.integrate_scan(here.position, camera.model.ray_directions(here),
                            camera.capture(scene, here).ravel(), camera.model.max_range)

    views = [Pose(*here.position, yaw=yaw) for yaw in CANDIDATE_YAWS]
    print("After 3 frames looking east, gain of each heading from the same spot (bits):")
    for w in (1.0, 0.1):
        gains = view_gains(grid, views, weight=w)
        print(f"  weight {w:3.1f}: " + "  ".join(f"{np.degrees(v.yaw):3.0f} deg {g:6.2f}" for v, g in zip(views, gains)))

    all_views = [Pose(*p, yaw=y) for p in candidate_positions(here.position) for y in CANDIDATE_YAWS]
    t0 = time.perf_counter()
    view_gains(grid, all_views)
    print(f"Time to score all {len(all_views)} candidate views: {time.perf_counter() - t0:.2f} s")
