"""
sensors.py - simulated sensors that "look" at the scene by ray-casting.

Plain-English summary
---------------------
Ray-casting means: from the sensor, shoot many straight lines ("rays") out
into the world, one per pixel, and find where each line first hits an object.

  * The RANGE camera reports, for each pixel, the distance (metres) along its
    ray to the first hit. This imitates a depth camera or a small LiDAR
    (Light Detection And Ranging) sensor. If nothing is hit within
    `max_range`, the pixel gets `inf` ("no return").
  * The RGB (Red-Green-Blue) camera uses the same rays, but reports the colour
    of whatever was hit, with simple lighting so faces look different. Misses
    show sky colour.

A drone "pose" is where the drone is (x, y, z) and which way it faces (yaw,
the heading angle in the ground plane; 0 = looking along +x). Both cameras
are fixed to the drone and tilted down a little so they see the ground.

How a ray hits a box (the "slab method")
-----------------------------------------
A box is the overlap of three "slabs": lo_x <= x <= hi_x, and the same for y
and z. For a ray  point(t) = origin + t * direction  we compute, for each
axis, the t-values where the ray enters and leaves that slab. The ray is
inside the box only while it is inside all three slabs at once, so:
    t_enter = largest of the three entry values
    t_exit  = smallest of the three exit values
If t_enter <= t_exit (and t_exit is in front of us), the ray hits the box at
distance t_enter. Directions are unit length, so t is in metres.
"""

from dataclasses import dataclass

import numpy as np

NO_HIT = -1  # id used when a ray hits nothing


@dataclass
class Pose:
    """Drone position (metres) and heading `yaw` (radians, 0 = facing +x, counter-clockwise)."""

    x: float
    y: float
    z: float
    yaw: float = 0.0

    def __post_init__(self):
        # Store plain Python numbers so poses print neatly.
        self.x, self.y, self.z, self.yaw = float(self.x), float(self.y), float(self.z), float(self.yaw)

    @property
    def position(self):
        return np.array([self.x, self.y, self.z], dtype=float)


def _rotation_z(angle):
    """Rotation matrix that turns vectors by `angle` radians around the vertical (z) axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_y(angle):
    """Rotation matrix around the y axis; a positive angle tips the +x direction downward."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def cast_rays(boxes, origins, directions, max_range):
    """Find the first box hit by each ray.

    origins, directions : arrays of shape (N, 3); directions must be unit length.
    Returns
      ranges  : shape (N,), distance to the first hit, or np.inf if nothing within max_range
      hit_ids : shape (N,), index into `boxes` of the box that was hit, or NO_HIT
    """
    origins = np.atleast_2d(np.asarray(origins, dtype=float))
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    n = len(directions)
    ranges = np.full(n, np.inf)
    hit_ids = np.full(n, NO_HIT, dtype=int)

    # 1/direction; a zero component becomes +-inf, which the slab maths handles correctly.
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_dir = 1.0 / directions
        for i, box in enumerate(boxes):
            t1 = (np.asarray(box.min_corner) - origins) * inv_dir
            t2 = (np.asarray(box.max_corner) - origins) * inv_dir
            # fmin/fmax ignore NaN, which can appear when a ray lies exactly on a box face.
            t_enter = np.max(np.fmin(t1, t2), axis=1)
            t_exit = np.min(np.fmax(t1, t2), axis=1)
            hits = (t_enter <= t_exit) & (t_enter >= 0.0) & (t_enter < ranges)
            ranges[hits] = t_enter[hits]
            hit_ids[hits] = i

    too_far = ranges > max_range
    ranges[too_far] = np.inf
    hit_ids[too_far] = NO_HIT
    return ranges, hit_ids


@dataclass
class CameraModel:
    """A pinhole camera: an image of `width` x `height` pixels covering `h_fov_deg` degrees sideways."""

    width: int = 32
    height: int = 24
    h_fov_deg: float = 90.0   # horizontal field of view
    tilt_down_deg: float = 20.0  # camera is pitched down this much from level
    max_range: float = 15.0   # metres; anything farther is "no return"

    def ray_directions(self, pose):
        """Unit direction (in world coordinates) of the ray through every pixel. Shape (height*width, 3).

        Rows go top-to-bottom and columns left-to-right, like a normal image.
        """
        focal = (self.width / 2.0) / np.tan(np.radians(self.h_fov_deg) / 2.0)  # in pixels
        u = np.arange(self.width) + 0.5 - self.width / 2.0    # column offset from image centre
        v = np.arange(self.height) + 0.5 - self.height / 2.0  # row offset from image centre
        uu, vv = np.meshgrid(u, v)  # shape (height, width)
        # Camera body frame: +x forward, +y to the left, +z up.
        dirs = np.stack([np.full_like(uu, focal), -uu, -vv], axis=-1).reshape(-1, 3)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rotation = _rotation_z(pose.yaw) @ _rotation_y(np.radians(self.tilt_down_deg))
        return dirs @ rotation.T


class RangeCamera:
    """Simulated depth / LiDAR-like sensor: one distance per pixel."""

    def __init__(self, model=None):
        self.model = model or CameraModel()

    def capture(self, scene, pose):
        """Return a (height, width) image of distances in metres (np.inf = no return)."""
        dirs = self.model.ray_directions(pose)
        origins = np.broadcast_to(pose.position, dirs.shape)
        ranges, _ = cast_rays(scene.boxes, origins, dirs, self.model.max_range)
        return ranges.reshape(self.model.height, self.model.width)


class RgbCamera:
    """Simulated colour camera: colour of the first object along each pixel's ray."""

    SKY = np.array([0.70, 0.82, 0.95])
    LIGHT = np.array([0.4, 0.3, 0.86]) / np.linalg.norm([0.4, 0.3, 0.86])  # direction toward the "sun"

    def __init__(self, model=None):
        # A finer image than the range camera, so blur is easy to see.
        self.model = model or CameraModel(width=96, height=72, max_range=40.0)

    def capture(self, scene, pose):
        """Return a (height, width, 3) image with values 0..1."""
        dirs = self.model.ray_directions(pose)
        origins = np.broadcast_to(pose.position, dirs.shape)
        ranges, hit_ids = cast_rays(scene.boxes, origins, dirs, self.model.max_range)

        image = np.tile(self.SKY, (len(dirs), 1))
        hit = hit_ids != NO_HIT
        points = origins[hit] + dirs[hit] * ranges[hit, None]
        normals = np.zeros_like(points)
        for i, box in enumerate(scene.boxes):
            sel = hit_ids[hit] == i
            if not np.any(sel):
                continue
            p = points[sel]
            # The face we hit is the one the hit point is closest to; its outward normal
            # (the direction the face points) decides how brightly the sun lights it.
            dist = np.concatenate([np.abs(p - box.min_corner), np.abs(p - box.max_corner)], axis=1)
            face = np.argmin(dist, axis=1)
            n = np.zeros_like(p)
            n[np.arange(len(p)), face % 3] = np.where(face < 3, -1.0, 1.0)
            normals[sel] = n
            image[np.flatnonzero(hit)[sel]] = box.color

        brightness = 0.45 + 0.55 * np.clip(normals @ self.LIGHT, 0.0, 1.0)
        image[hit] *= brightness[:, None]
        return image.reshape(self.model.height, self.model.width, 3)


if __name__ == "__main__":
    # Quick self-check: run `python -m simulator.sensors` from the repo root.
    from simulator.scene import Scene

    scene = Scene()
    pose = Pose(2.0, 10.0, 3.0, yaw=0.0)  # west of the building, facing it (+x)
    ranges = RangeCamera().capture(scene, pose)
    rgb = RgbCamera().capture(scene, pose)
    print(f"Pose: {pose}")
    print(f"Range image shape {ranges.shape}, RGB image shape {rgb.shape}")
    print(f"Centre-row ranges (m), every 4th pixel:\n  {np.round(ranges[12, ::4], 2)}")
    print(f"Pixels with no return: {np.isinf(ranges).sum()} of {ranges.size}")
    print("Coarse text view of the range image ('#' < 7 m, '+' < 10 m, '.' farther, ' ' none):")
    for row in ranges[::2]:
        print("  " + "".join("#" if r < 7 else "+" if r < 10 else "." if np.isfinite(r) else " " for r in row))
