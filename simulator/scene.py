"""
scene.py - the toy 3D world the simulated drone flies in.

Plain-English summary
---------------------
The world is a 20 m x 20 m x 10 m box of air. Inside it are:
  * a flat ground slab,
  * one large box we call "the building",
  * three small boxes (obstacles).

Every object is an "axis-aligned box": its edges are parallel to the x, y and
z axes, so it can be described by just two corners (min and max). This keeps
the maths simple while still giving the drone something to map.

The scene also chops the world into small cubes called *voxels* (volume
pixels), 0.5 m on a side by default. For every voxel we know the true answer:
is it inside an object (occupied) or not (free)? This "ground truth" is what
we later compare the drone's map against.

Coordinates: x and y run along the ground, z points up, all in metres.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Box:
    """An axis-aligned box described by its lowest and highest corners."""

    name: str
    min_corner: tuple  # (x, y, z) of the corner nearest the origin, metres
    max_corner: tuple  # (x, y, z) of the opposite corner, metres
    color: tuple       # (red, green, blue) each 0..1, used by the simulated camera

    def contains(self, points):
        """Return True for each point (shape (N, 3)) that lies inside this box."""
        points = np.asarray(points, dtype=float)
        lo = np.asarray(self.min_corner)
        hi = np.asarray(self.max_corner)
        return np.all((points >= lo) & (points < hi), axis=-1)


def default_boxes():
    """The objects in our toy scene: ground, one building, three small obstacles."""
    return [
        # Objects are deliberately NOT lined up with the 0.5 m voxel walls (note the .1 / .2 values):
        # real surfaces almost never sit exactly on a grid line.
        Box("ground",     (0.0, 0.0, 0.0),   (20.0, 20.0, 0.3), (0.45, 0.55, 0.35)),
        Box("building",   (8.2, 8.2, 0.0),   (12.2, 12.2, 6.1), (0.55, 0.60, 0.70)),
        Box("obstacle_1", (3.1, 3.1, 0.0),   (4.1, 4.1, 3.1),   (0.85, 0.30, 0.25)),
        Box("obstacle_2", (15.1, 5.1, 0.0),  (16.1, 6.1, 4.1),  (0.90, 0.65, 0.20)),
        Box("obstacle_3", (5.1, 15.1, 0.0),  (6.6, 16.1, 2.6),  (0.30, 0.65, 0.40)),
    ]


@dataclass
class Scene:
    """The bounded world: its size, its objects, and its voxel grid."""

    size: tuple = (20.0, 20.0, 10.0)  # world extent in x, y, z (metres), starting at 0
    voxel_size: float = 0.5           # edge length of one voxel (metres)
    boxes: list = field(default_factory=default_boxes)

    @property
    def grid_shape(self):
        """Number of voxels along x, y, z, e.g. (40, 40, 20)."""
        return tuple(int(round(s / self.voxel_size)) for s in self.size)

    def voxel_centers(self):
        """Centre point (x, y, z) of every voxel, as an array of shape (nx, ny, nz, 3)."""
        axes = [(np.arange(n) + 0.5) * self.voxel_size for n in self.grid_shape]
        gx, gy, gz = np.meshgrid(*axes, indexing="ij")
        return np.stack([gx, gy, gz], axis=-1)

    def ground_truth_occupancy(self):
        """True/False grid of shape grid_shape: does any part of each voxel overlap an object?

        "Any part" (rather than "the voxel's centre") matches what a sensor hit means: the voxel
        where a ray stops contains some surface, even if the surface only clips its corner.
        """
        occupied = np.zeros(self.grid_shape, dtype=bool)
        for box in self.boxes:
            # Voxel i spans [i * size, (i + 1) * size); it overlaps the box if the two ranges overlap.
            ranges = []
            for axis in range(3):
                lo = int(np.floor(box.min_corner[axis] / self.voxel_size))
                hi = int(np.ceil(box.max_corner[axis] / self.voxel_size))
                ranges.append(slice(max(lo, 0), min(hi, self.grid_shape[axis])))
            occupied[tuple(ranges)] = True
        return occupied

    def is_free(self, point, margin=0.0):
        """True if `point` is inside the world and at least `margin` metres from every object.

        Used by the planners so the drone never flies into (or too close to) something.
        """
        p = np.asarray(point, dtype=float)
        if np.any(p < margin) or np.any(p > np.asarray(self.size) - margin):
            return False
        for box in self.boxes:
            lo = np.asarray(box.min_corner) - margin
            hi = np.asarray(box.max_corner) + margin
            if np.all((p >= lo) & (p <= hi)):
                return False
        return True

    def clearance(self, point):
        """Straight-line distance (metres) from `point` to the nearest object; 0 if inside one.

        Used only to MEASURE how close a flight came to hitting something (Phase 4); planners
        must not use it, because a real drone doesn't know the true scene.
        """
        p = np.asarray(point, dtype=float)
        distances = []
        for box in self.boxes:
            # Per axis, how far the point is outside the box (0 if within its extent on that axis).
            outside = np.maximum(np.asarray(box.min_corner) - p, 0.0) + np.maximum(p - np.asarray(box.max_corner), 0.0)
            distances.append(np.linalg.norm(outside))
        return float(min(distances))


if __name__ == "__main__":
    # Quick self-check: run `python -m simulator.scene` from the repo root.
    scene = Scene()
    truth = scene.ground_truth_occupancy()
    print(f"World size (m): {scene.size}, voxel size: {scene.voxel_size} m")
    print(f"Voxel grid shape: {scene.grid_shape} -> {truth.size} voxels in total")
    for box in scene.boxes:
        print(f"  {box.name:<11} {box.min_corner} to {box.max_corner}")
    print(f"Occupied voxels (all objects): {truth.sum()} ({100 * truth.mean():.1f}% of the world)")
    print(f"Is (2, 10, 3) free with 1 m margin?    {scene.is_free((2, 10, 3), margin=1.0)}")
    print(f"Is (2.5, 2.5, 3) free with 1 m margin? {scene.is_free((2.5, 2.5, 3), margin=1.0)}  (within 1 m of obstacle_1)")
    print(f"Is (10, 10, 3) free (inside building)? {scene.is_free((10, 10, 3))}")
