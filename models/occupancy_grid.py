"""
occupancy_grid.py - the drone's 3D map: a voxel grid of "how likely is this cube occupied?"

Plain-English summary
---------------------
The map splits the world into voxels (volume pixels: small cubes). For each
voxel we store a belief: the probability p that it is occupied. At the start
we know nothing, so p = 0.5 everywhere.

Why "log-odds"?
  odds      = p / (1 - p)          (p = 0.5 -> odds 1, p = 0.9 -> odds 9)
  log-odds  L = ln(odds)           (p = 0.5 -> L = 0)
With Bayes' rule, combining a new independent measurement with the old belief
is a MULTIPLICATION of odds, which becomes a simple ADDITION in log-odds:
      L_new = L_old + L_measurement
So updating the map is just adding numbers, and turning L back into a
probability is p = 1 / (1 + exp(-L)).

What one range reading tells us (the "inverse sensor model")
  * The voxels the ray passed THROUGH were empty -> add L_MISS (a negative number).
  * The voxel where the ray ENDED contains a surface -> add L_HIT (a positive number).
  * If the ray got no return within max range, every voxel along it is free
    and nothing is marked occupied.
  * If a reading is missing (NaN, "not a number"), it tells us nothing; skip it.
We also clamp L between L_MIN and L_MAX so the map never becomes so certain
that it cannot change its mind later. The default numbers follow OctoMap
(Hornung et al., 2013), a widely used open-source 3D mapping library.

Finding which voxels a ray passes through
------------------------------------------
We walk the ray voxel by voxel with the classic Amanatides & Woo (1987)
algorithm: at each step, move to the neighbouring voxel across whichever wall
(x, y or z) the ray reaches first. This visits exactly the voxels the line
touches, without gaps.
"""

import math

import numpy as np

L_HIT = 0.85    # log-odds added for a hit   (p = 0.70 per reading)
L_MISS = -0.4   # log-odds added for a miss  (p = 0.40 per reading)
L_MIN = -2.0    # clamp limits               (p ~ 0.12)
L_MAX = 3.5     #                            (p ~ 0.97)
HIT_NUDGE = 1e-3  # metres; see integrate_scan


class OccupancyGrid:
    def __init__(self, shape, voxel_size, origin=(0.0, 0.0, 0.0),
                 l_hit=L_HIT, l_miss=L_MISS, l_min=L_MIN, l_max=L_MAX, occupied_threshold=0.0):
        self.shape = tuple(shape)
        self.voxel_size = float(voxel_size)
        self.origin = np.asarray(origin, dtype=float)  # world position of the grid's corner
        self.l_hit, self.l_miss, self.l_min, self.l_max = l_hit, l_miss, l_min, l_max
        self.log_odds = np.zeros(self.shape)           # 0 everywhere = "unknown" (p = 0.5)
        self.observed = np.zeros(self.shape, dtype=bool)  # has any ray ever touched this voxel?
        # Minimum evidence: a voxel is "believed occupied" only if its log-odds exceed this (0 = p > 0.5,
        # the usual rule). With weighted fusion, a positive value stops a few low-weight readings from
        # creating surfaces on their own (one full-weight hit adds l_hit = 0.85).
        self.occupied_threshold = float(occupied_threshold)

    # ---- conversions ---------------------------------------------------
    def probability(self):
        """Occupancy probability of every voxel (same shape as the grid)."""
        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def believed_occupied(self):
        """Boolean grid of voxels the map treats as occupied (log-odds above occupied_threshold)."""
        return self.log_odds > self.occupied_threshold

    def in_bounds(self, index):
        return all(0 <= i < n for i, n in zip(index, self.shape))

    # ---- ray traversal (Amanatides & Woo) -------------------------------
    def traverse(self, start, end, return_entry=False):
        """List of voxel indices (i, j, k) a straight segment visits, from start's voxel to end's voxel.

        Indices may lie outside the grid; the caller filters those out.
        With return_entry=True, also returns, for each voxel, the fraction of the segment
        (0 = start, 1 = end) at which the ray enters that voxel.
        """
        s = (np.asarray(start, dtype=float) - self.origin) / self.voxel_size  # in voxel units
        e = (np.asarray(end, dtype=float) - self.origin) / self.voxel_size
        idx = [math.floor(c) for c in s]
        end_idx = [math.floor(c) for c in e]
        step, t_max, t_delta = [0, 0, 0], [math.inf] * 3, [math.inf] * 3
        for a in range(3):
            d = e[a] - s[a]
            if d > 0:
                step[a] = 1
                t_max[a] = (idx[a] + 1 - s[a]) / d   # fraction of the segment until the next x/y/z wall
                t_delta[a] = 1.0 / d                 # fraction of the segment to cross one whole voxel
            elif d < 0:
                step[a] = -1
                t_max[a] = (s[a] - idx[a]) / -d
                t_delta[a] = 1.0 / -d

        voxels, entries = [tuple(idx)], [0.0]
        # The number of walls crossed is fixed, so we know exactly how many steps to take.
        for _ in range(sum(abs(ei - si) for ei, si in zip(end_idx, idx))):
            a = t_max.index(min(t_max))  # axis whose wall comes first
            entries.append(t_max[a])     # we cross that wall (enter the next voxel) at this fraction
            idx[a] += step[a]
            t_max[a] += t_delta[a]
            voxels.append(tuple(idx))
        return (voxels, entries) if return_entry else voxels

    # ---- Bayesian update --------------------------------------------------
    def integrate_scan(self, origin, directions, ranges, max_range, weight=1.0):
        """Fuse one range scan into the map.

        origin     : (3,) sensor position (where the mapper BELIEVES the sensor was)
        directions : (N, 3) unit ray directions in world coordinates
        ranges     : (N,) measured distances; np.inf = no return, np.nan = missing reading
        weight     : 0..1, scales how strongly this scan changes the map (Phase 3 trust);
                     1 = a normal update, 0.5 = half the change, 0 = ignore the scan

        Returns a list with, for each ray, the voxel index where it hit (or None). The colour
        map (models/color_map.py) uses this to know which voxel each pixel's colour belongs to.
        """
        origin = np.asarray(origin, dtype=float)
        free, occupied = set(), set()
        hit_voxels = []
        for direction, r in zip(directions, ranges):
            if np.isnan(r):
                hit_voxels.append(None)
                continue                                   # missing reading: no information
            hit = np.isfinite(r) and r <= max_range
            # A hit lies exactly ON an object's surface. Our boxes line up with voxel walls, so
            # we nudge the end point 1 mm further along the ray to land inside the surface's voxel.
            end = origin + direction * (r + HIT_NUDGE if hit else max_range)
            voxels = self.traverse(origin, end)
            if hit:
                occupied.add(voxels[-1])
                hit_voxels.append(voxels[-1] if self.in_bounds(voxels[-1]) else None)
                voxels = voxels[:-1]
            else:
                hit_voxels.append(None)
            free.update(voxels)

        # If a voxel was both passed through and hit in the same scan, trust the hit.
        # Each voxel is updated at most once per scan.
        free -= occupied
        self._add(free, self.l_miss * weight)
        self._add(occupied, self.l_hit * weight)
        return hit_voxels

    def _add(self, voxel_set, delta):
        if delta == 0:
            return
        inside = [v for v in voxel_set if self.in_bounds(v)]
        if not inside:
            return
        i, j, k = np.array(inside).T
        self.log_odds[i, j, k] = np.clip(self.log_odds[i, j, k] + delta, self.l_min, self.l_max)
        self.observed[i, j, k] = True


if __name__ == "__main__":
    # Quick self-check: run `python -m models.occupancy_grid` from the repo root.
    from simulator.scene import Scene
    from simulator.sensors import Pose, RangeCamera

    scene = Scene()
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    camera = RangeCamera()
    pose = Pose(2.0, 10.0, 3.0, yaw=0.0)
    dirs = camera.model.ray_directions(pose)
    ranges = camera.capture(scene, pose).ravel()

    for scan in range(1, 4):
        grid.integrate_scan(pose.position, dirs, ranges, camera.model.max_range)
        p = grid.probability()
        print(f"After scan {scan}: observed {grid.observed.sum():5d} voxels | "
              f"believed occupied (p>0.5): {(p > 0.5).sum():4d} | "
              f"believed free (p<0.5): {(p < 0.5).sum():5d} | max p = {p.max():.3f}")

    truth = scene.ground_truth_occupancy()
    believed_occ = grid.probability() > 0.5
    print(f"Of the {believed_occ.sum()} voxels believed occupied, {(believed_occ & truth).sum()} really are.")
