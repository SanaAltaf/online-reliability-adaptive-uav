"""
frontier.py - the classic frontier-exploration baseline: "go toward the nearest edge of the known".

Plain-English summary
---------------------
A FRONTIER voxel is a voxel the map knows is free that touches a voxel the map
has never observed: the border between explored and unexplored space. Flying
to frontiers and looking at them keeps pushing that border outward until
everything reachable is explored (Yamauchi, 1997).

Each step this planner:
  1. finds all frontier voxels at least `min_distance` metres away (the camera
     can't see what is right under the drone, so nearer ones would trap it),
  2. keeps its current target while that is still a frontier; otherwise picks the
     nearest one as the new target,
  3. flies to the safe candidate position (candidates.py) closest to the target,
     facing the target.
If it makes no progress toward a target for a few steps (e.g. the target is
behind an obstacle, or the drone is as close as it safely can be but still can't
see it), that target is put on a "give up" list. It stops when no frontier is left.

It ignores information gain, energy and sensor trust entirely, which is what
makes it a useful baseline.

Reference (public): B. Yamauchi, "A frontier-based approach for autonomous exploration",
IEEE CIRA 1997.
"""

import numpy as np
from scipy.ndimage import binary_dilation

from planner.candidates import SafetyMap
from simulator.sensors import Pose

# The 6 face-neighbours of a voxel (left/right, front/back, up/down).
SIX_NEIGHBOURS = np.zeros((3, 3, 3), dtype=bool)
SIX_NEIGHBOURS[1, 1, :] = SIX_NEIGHBOURS[1, :, 1] = SIX_NEIGHBOURS[:, 1, 1] = True


def frontier_voxels(grid):
    """Boolean array: known-free voxels that touch a never-observed voxel."""
    known_free = grid.observed & (grid.log_odds < 0.0)
    return known_free & binary_dilation(~grid.observed, structure=SIX_NEIGHBOURS)


class FrontierPlanner:
    name = "Frontier (nearest)"

    def __init__(self, world_size, start_position, min_distance=3.0, patience=3):
        self.world_size = world_size
        self.start_position = np.asarray(start_position, dtype=float)
        self.min_distance = min_distance
        self.patience = patience
        self.given_up = set()
        self.target, self.best_distance, self.stuck = None, np.inf, 0

    def next_pose(self, grid, believed, weights=None):
        position = believed.position
        frontier = frontier_voxels(grid)
        # Keep the current target until it stops being a frontier (explored) or we give up on it;
        # re-choosing every step makes the drone flip between two targets and never reach either.
        if self.target is not None:
            index = tuple(np.floor((self.target - grid.origin) / grid.voxel_size).astype(int))
            if not frontier[index]:
                self.target = None
        if self.target is None:
            centres = grid.origin + (np.argwhere(frontier) + 0.5) * grid.voxel_size
            centres = np.array([c for c in centres if tuple(np.round(c, 3)) not in self.given_up]).reshape(-1, 3)
            distances = np.linalg.norm(centres - position, axis=1)
            centres, distances = centres[distances >= self.min_distance], distances[distances >= self.min_distance]
            if len(centres) == 0:
                return None  # nothing left to explore
            self.target, self.best_distance, self.stuck = centres[np.argmin(distances)], np.inf, 0
        target = self.target

        # Progress bookkeeping: give up on a target we can't get any closer to.
        safety = SafetyMap(grid, self.start_position, self.world_size)
        options = safety.safe_positions(position) or [position]
        best = min(options, key=lambda p: np.linalg.norm(p - target))
        d = np.linalg.norm(best - target)
        if d < self.best_distance - 0.1:
            self.best_distance, self.stuck = d, 0
        else:
            self.stuck += 1
            if self.stuck >= self.patience:
                self.given_up.add(tuple(np.round(target, 3)))
                self.target = None
        yaw = np.arctan2(target[1] - best[1], target[0] - best[0])
        return Pose(*best, yaw=yaw)
