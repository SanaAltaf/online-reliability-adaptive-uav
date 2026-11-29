"""
candidates.py - which moves could the drone make next, and which are safe according to its OWN map?

Plain-English summary
---------------------
An online planner decides one move at a time. Each step it lists a small set
of "candidate views": a nearby position plus a heading (yaw) to look in.

  positions  stay put, or move 1 m or 2 m in one of 8 compass directions, each
             at the same height, 1 m lower or 1 m higher   (1 + 2 x 8 x 3 = 49)
  headings   8 directions, 45 degrees apart                 (49 x 8 = 392 views)

The planners use only the drone's map, never the true scene. To be safe they
are CONSERVATIVE: a place counts as an obstacle if the map believes it is
occupied OR has never observed it (it might hide something). A move is safe if
every point along the straight line to it stays at least `margin` metres away
from every such voxel, inside the world, and between the height limits.

How "at least margin metres away" is checked quickly
----------------------------------------------------
scipy's Euclidean distance transform (EDT) gives, for every voxel, the distance
from its centre to the centre of the nearest blocked voxel. A point can be up to
half a voxel diagonal (0.43 m) away from its own voxel centre, and a blocked
voxel's surface up to 0.43 m nearer than its centre, so the check adds one full
voxel diagonal to the margin. That makes it slightly over-cautious but never
under-cautious.

The start region: at take-off the drone has seen nothing around itself yet, so
everything nearby is "unknown" and no move would be allowed. Like real systems,
we assume a small bubble around the take-off point is free (the pilot checked it).
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from planner.baselines import SAFETY_MARGIN
from simulator.sensors import Pose

STEP_DISTANCES = (1.0, 2.0)       # metres per move
HEIGHT_CHANGES = (-1.0, 0.0, 1.0)  # metres
N_DIRECTIONS = 8                   # compass directions for moving and for looking
Z_LIMITS = (1.5, 8.0)              # allowed flying heights, metres (same as the random-walk baseline)
START_BUBBLE = 2.5                 # metres around take-off assumed free
PATH_SAMPLE = 0.25                 # metres between checked points along a move


def candidate_positions(position):
    """The 49 nearby positions (including staying put), as an array of shape (49, 3)."""
    position = np.asarray(position, dtype=float)
    out = [position]
    for distance in STEP_DISTANCES:
        for k in range(N_DIRECTIONS):
            angle = 2 * np.pi * k / N_DIRECTIONS
            for dz in HEIGHT_CHANGES:
                out.append(position + [distance * np.cos(angle), distance * np.sin(angle), dz])
    return np.array(out)


CANDIDATE_YAWS = 2 * np.pi * np.arange(N_DIRECTIONS) / N_DIRECTIONS


class SafetyMap:
    """A snapshot of 'where is it safe to fly?' built from the occupancy grid at one moment."""

    def __init__(self, grid, start_position, world_size, margin=SAFETY_MARGIN, z_limits=Z_LIMITS,
                 start_bubble=START_BUBBLE):
        self.grid = grid
        self.margin = margin
        self.world_size = np.asarray(world_size, dtype=float)
        self.z_limits = z_limits
        believed_occupied = grid.believed_occupied()
        blocked = believed_occupied | ~grid.observed
        # Unknown voxels inside the start bubble are assumed free (believed-occupied ones stay blocked).
        centres = grid.origin + (np.indices(grid.shape).reshape(3, -1).T + 0.5) * grid.voxel_size
        in_bubble = (np.linalg.norm(centres - start_position, axis=1) < start_bubble).reshape(grid.shape)
        blocked &= ~(in_bubble & ~believed_occupied)
        self.blocked = blocked
        # Distance (metres) from each voxel centre to the nearest blocked voxel centre.
        self.distance = distance_transform_edt(~blocked) * grid.voxel_size if blocked.any() \
            else np.full(grid.shape, np.inf)
        self.required = margin + np.sqrt(3) * grid.voxel_size  # margin + one voxel diagonal

    def point_is_safe(self, point, required=None):
        p = np.asarray(point, dtype=float)
        if np.any(p[:2] < self.margin) or np.any(p[:2] > self.world_size[:2] - self.margin):
            return False
        if not (self.z_limits[0] <= p[2] <= self.z_limits[1]):
            return False
        index = tuple(np.floor((p - self.grid.origin) / self.grid.voxel_size).astype(int))
        if not self.grid.in_bounds(index):
            return False
        return bool(self.distance[index] >= (self.required if required is None else required))

    def path_is_safe(self, start, end):
        """True if every point on the straight line from start to end (inclusive) is safe.

        Escape rule: new map information can leave the drone where it is already "too close" to
        something (often just an unknown voxel). Then no move would pass the normal check and the
        drone would be stuck, so it may move as long as it never gets CLOSER than it already is.
        """
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        required = self.required
        here = self.voxel_of(start)
        if self.grid.in_bounds(here) and self.distance[here] < required:
            required = self.distance[here]
        n = max(int(np.ceil(np.linalg.norm(end - start) / PATH_SAMPLE)), 1)
        return all(self.point_is_safe(start + (end - start) * t, required) for t in np.linspace(0.0, 1.0, n + 1))

    def safe_positions(self, position):
        """The candidate positions (see candidate_positions) that are safe to fly to from `position`."""
        return [c for c in candidate_positions(position) if self.path_is_safe(position, c)]

    def voxel_of(self, point):
        return tuple(np.floor((np.asarray(point, dtype=float) - self.grid.origin) / self.grid.voxel_size).astype(int))

    def safe_voxels(self):
        """Boolean array: voxels whose CENTRE is a safe place for the drone (same rules as point_is_safe)."""
        grid = self.grid
        centres = grid.origin + (np.indices(grid.shape).transpose(1, 2, 3, 0) + 0.5) * grid.voxel_size
        x, y, z = centres[..., 0], centres[..., 1], centres[..., 2]
        m, size = self.margin, self.world_size
        inside = (x >= m) & (x <= size[0] - m) & (y >= m) & (y <= size[1] - m) & \
                 (z >= self.z_limits[0]) & (z <= self.z_limits[1])
        return inside & (self.distance >= self.required)

    def travel_distances(self, point):
        """Shortest flying distance (metres) from `point` to every voxel, moving only through safe
        voxels (np.inf if unreachable). Dijkstra's shortest-path algorithm on the voxel grid, where each
        safe voxel is joined to its 26 neighbours (faces, edges and corners)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        safe = self.safe_voxels()
        start = self.voxel_of(point)
        if self.grid.in_bounds(start):
            safe[start] = True  # the drone is where it is, even if that voxel is (now) too close to something
        ids = -np.ones(safe.shape, dtype=int)
        ids[safe] = np.arange(safe.sum())
        rows, cols, lengths = [], [], []
        n = np.array(safe.shape)
        for offset in np.argwhere(np.ones((3, 3, 3))) - 1:
            if tuple(offset) <= (0, 0, 0):
                continue  # each pair once; the graph is undirected
            lo, hi = np.maximum(0, -offset), n - np.maximum(0, offset)
            a = ids[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            b = ids[lo[0] + offset[0]:hi[0] + offset[0], lo[1] + offset[1]:hi[1] + offset[1],
                    lo[2] + offset[2]:hi[2] + offset[2]]
            both = (a >= 0) & (b >= 0)
            rows.append(a[both]); cols.append(b[both])
            lengths.append(np.full(both.sum(), np.linalg.norm(offset) * self.grid.voxel_size))
        count = int(safe.sum())
        graph = coo_matrix((np.concatenate(lengths), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(count, count)).tocsr()
        out = np.full(safe.shape, np.inf)
        if not self.grid.in_bounds(start):
            return out
        out[safe] = dijkstra(graph, directed=False, indices=ids[start])
        return out


def views_at(position):
    """All 8 candidate views (Poses) at one position."""
    return [Pose(*position, yaw=yaw) for yaw in CANDIDATE_YAWS]


if __name__ == "__main__":
    # Quick self-check: run `python -m planner.candidates` from the repo root.
    from models.occupancy_grid import OccupancyGrid
    from simulator.scene import Scene
    from simulator.sensors import RangeCamera

    scene, camera = Scene(), RangeCamera()
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    start = Pose(2.0, 10.0, 4.0, yaw=0.0)
    print(f"Candidate positions per step: {len(candidate_positions(start.position))}, "
          f"views per position: {len(CANDIDATE_YAWS)}")
    print(f"Empty map: safe positions = {len(SafetyMap(grid, start.position, scene.size).safe_positions(start.position))} "
          "(only the start bubble is assumed free)")
    for yaw in CANDIDATE_YAWS[[0, 2, 4, 6]]:  # look around: east, north, west, south
        pose = Pose(*start.position, yaw=yaw)
        grid.integrate_scan(pose.position, camera.model.ray_directions(pose),
                            camera.capture(scene, pose).ravel(), camera.model.max_range)
    safety = SafetyMap(grid, start.position, scene.size)
    safe = safety.safe_positions(start.position)
    print(f"After looking around (4 frames): safe positions = {len(safe)} of 49")
    unsafe_truth = [p for p in safe if not scene.is_free(p, SAFETY_MARGIN)]
    print(f"Safe-by-map positions that are actually too close to an object in the true scene: {len(unsafe_truth)}")
    print(f"Point inside the building (10, 10, 3) safe? {safety.point_is_safe((10, 10, 3))}")
