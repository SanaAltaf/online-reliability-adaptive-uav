"""
tum_rgbd.py - read a TUM RGB-D sequence as a stream of frames (RGB, depth in metres, pose, intrinsics).

Plain-English summary
---------------------
The TUM RGB-D benchmark (Sturm et al., IROS 2012; data licensed CC BY 4.0) was recorded with
a Microsoft Kinect at 30 Hz, 640 x 480, while a motion-capture system tracked the camera at
100 Hz. It is NOT a UAV dataset: the freiburg1 sequences are handheld. Each extracted sequence
folder contains

  rgb.txt, depth.txt     one line per image: "timestamp filename"   ('#' lines are comments)
  rgb/, depth/           the images (depth: 16-bit PNG)
  groundtruth.txt        one line per mocap sample: "timestamp tx ty tz qx qy qz qw"

Facts used below, from the official file-format page
(https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats, checked 2026-11-17):
  * depth PNG value / 5000 = metres; value 0 = "missing value / no data"
  * depth is already registered to the colour camera (pixel (u, v) in depth = pixel (u, v) in RGB),
    and the freiburg1 depth scale correction (x1.035) is already applied
  * the ground-truth pose is the colour camera's optical centre and orientation in the mocap
    world frame; the quaternion order is qx qy qz qw
  * the page recommends the ROS default intrinsics (fx = fy = 525, cx = 319.5, cy = 239.5, no
    undistortion), because the images were registered with them; the calibrated freiburg1
    values are also provided here

Three clocks have to be lined up (the "association" step):
  1. RGB and depth images are not taken at exactly the same instant. We pair them the same way
     as the benchmark's own associate.py: list every (rgb, depth) pair closer than
     `max_difference` (default 0.02 s), take pairs from the closest upward, and use each
     timestamp at most once.
  2. The ground truth runs at 100 Hz on its own clock. For each RGB timestamp we INTERPOLATE the
     pose between the two surrounding mocap samples (straight line for position, spherical
     "slerp" for rotation). If either neighbour is more than `max_gt_gap` seconds away (a gap in
     tracking), the frame is skipped instead of guessed.
The frame's time is the RGB timestamp; the pose is interpolated to that time.

Camera convention (standard "optical" frame): x to the right in the image, y down, z forward
out of the lens. `T_world_cam` is a 4x4 matrix that maps a point from camera coordinates to
world coordinates:  p_world = R @ p_cam + t.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEPTH_SCALE = 5000.0  # PNG units per metre (official file-format page)

# fx, fy, cx, cy for 640 x 480 images, from the official file-format page.
INTRINSICS = {
    "ros_default": (525.0, 525.0, 319.5, 239.5),          # recommended by the dataset authors
    "freiburg1_calibrated": (517.3, 516.5, 318.6, 255.3),  # colour camera; distortion d0..d4 ignored
}


@dataclass
class TumFrame:
    index: int               # position in the associated list (0, 1, 2, ...)
    timestamp: float         # RGB timestamp, seconds since the Unix epoch
    depth_timestamp: float   # timestamp of the paired depth image
    rgb: np.ndarray          # (480, 640, 3) uint8, channel order R, G, B
    depth: np.ndarray        # (480, 640) float32 metres along the optical axis (z); NaN = no data
    T_world_cam: np.ndarray  # (4, 4) ground-truth camera-to-world pose at `timestamp`
    K: np.ndarray            # (3, 3) camera intrinsics matrix


# ---- file reading and association ---------------------------------------------------------------
def read_file_list(path):
    """Read a TUM text file into {timestamp: [remaining fields as strings]}. Ignores '#' lines."""
    entries = {}
    for line in Path(path).read_text().splitlines():
        line = line.replace(",", " ").strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        entries[float(fields[0])] = fields[1:]
    return entries


def associate(first_stamps, second_stamps, max_difference=0.02, offset=0.0):
    """Pair timestamps as the benchmark's associate.py does.

    Every pair with |a - (b + offset)| < max_difference is a candidate. Candidates are accepted
    from the smallest difference upward, and a timestamp already used is never reused.
    Returns a list of (a, b) sorted by a.
    """
    first = np.sort(np.asarray(list(first_stamps), dtype=float))
    second = np.sort(np.asarray(list(second_stamps), dtype=float))
    candidates = []
    for a in first:
        # Only look at the few `second` stamps near `a` (both lists are sorted).
        lo = np.searchsorted(second, a - offset - max_difference)
        hi = np.searchsorted(second, a - offset + max_difference, side="right")
        candidates.extend((abs(a - (b + offset)), a, b) for b in second[lo:hi]
                          if abs(a - (b + offset)) < max_difference)
    candidates.sort()
    used_a, used_b, matches = set(), set(), []
    for _, a, b in candidates:
        if a not in used_a and b not in used_b:
            used_a.add(a)
            used_b.add(b)
            matches.append((a, b))
    return sorted(matches)


# ---- pose maths -------------------------------------------------------------------------------
def quaternion_to_matrix(qx, qy, qz, qw):
    """3x3 rotation matrix from a unit quaternion given in TUM's order (x, y, z, w)."""
    q = np.array([qx, qy, qz, qw], dtype=float)
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def slerp(q0, q1, f):
    """Spherical interpolation between unit quaternions q0 and q1 (any consistent order), 0 <= f <= 1."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:          # q and -q are the same rotation; take the short way round
        q1, dot = -q1, -dot
    if dot > 0.9995:       # almost identical: plain linear interpolation is accurate and stable
        q = q0 + f * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - f) * theta) * q0 + np.sin(f * theta) * q1) / np.sin(theta)
    return q / np.linalg.norm(q)


class GroundTruth:
    """The mocap trajectory, with pose interpolation at arbitrary timestamps."""

    def __init__(self, path):
        entries = read_file_list(path)
        self.stamps = np.array(sorted(entries))
        data = np.array([[float(v) for v in entries[t]] for t in self.stamps])
        self.positions = data[:, 0:3]
        self.quaternions = data[:, 3:7]  # qx qy qz qw

    def interpolate(self, t, max_gap=0.02):
        """4x4 camera-to-world pose at time t, or None if t is outside the track or in a tracking gap."""
        i = np.searchsorted(self.stamps, t)  # stamps[i-1] <= t < stamps[i] (or t == stamps[i])
        if i < len(self.stamps) and self.stamps[i] == t:
            i0 = i1 = i
        elif 0 < i < len(self.stamps):
            i0, i1 = i - 1, i
        else:
            return None
        if t - self.stamps[i0] > max_gap or self.stamps[i1] - t > max_gap:
            return None
        span = self.stamps[i1] - self.stamps[i0]
        f = 0.0 if span == 0 else (t - self.stamps[i0]) / span
        T = np.eye(4)
        T[:3, :3] = quaternion_to_matrix(*slerp(self.quaternions[i0], self.quaternions[i1], f))
        T[:3, 3] = (1 - f) * self.positions[i0] + f * self.positions[i1]
        return T


# ---- the sequence -------------------------------------------------------------------------------
def intrinsics_matrix(fx, fy, cx, cy):
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def load_depth(path):
    """Depth image in metres (float32); missing pixels (PNG value 0) become NaN."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.dtype != np.uint16:
        raise ValueError(f"{path}: expected a 16-bit depth PNG, got {raw.dtype}")
    depth = raw.astype(np.float32) / DEPTH_SCALE
    depth[raw == 0] = np.nan
    return depth


def load_rgb(path):
    """Colour image as uint8 R, G, B (OpenCV reads B, G, R, so the channels are reversed)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class TumSequence:
    """An extracted TUM RGB-D sequence. Images are read lazily, one frame at a time.

        seq = TumSequence("data/tum/rgbd_dataset_freiburg1_xyz")
        len(seq); frame = seq[0]; for frame in seq: ...
    """

    def __init__(self, root, intrinsics="ros_default", max_difference=0.02, max_gt_gap=0.02):
        self.root = Path(root)
        if isinstance(intrinsics, str):
            intrinsics = INTRINSICS[intrinsics]
        self.K = intrinsics_matrix(*intrinsics)
        rgb = read_file_list(self.root / "rgb.txt")
        depth = read_file_list(self.root / "depth.txt")
        self.groundtruth = GroundTruth(self.root / "groundtruth.txt")

        pairs = associate(rgb, depth, max_difference)
        self.n_rgb, self.n_depth, self.n_pairs = len(rgb), len(depth), len(pairs)
        self._items = []  # (rgb time, depth time, rgb file, depth file, pose)
        for t_rgb, t_depth in pairs:
            pose = self.groundtruth.interpolate(t_rgb, max_gt_gap)
            if pose is not None:
                self._items.append((t_rgb, t_depth, rgb[t_rgb][0], depth[t_depth][0], pose))

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        t_rgb, t_depth, rgb_file, depth_file, pose = self._items[index]
        return TumFrame(index, t_rgb, t_depth, load_rgb(self.root / rgb_file),
                        load_depth(self.root / depth_file), pose.copy(), self.K.copy())

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    @property
    def timestamps(self):
        return np.array([item[0] for item in self._items])

    @property
    def poses(self):
        """(N, 4, 4) ground-truth poses of all frames, without reading any images."""
        return np.array([item[4] for item in self._items])

    def summary(self):
        dt = np.array([abs(a - b) for a, b, *_ in self._items])
        return (f"{self.root.name}: {self.n_rgb} RGB, {self.n_depth} depth -> {self.n_pairs} RGB-depth pairs "
                f"-> {len(self)} frames with ground truth | RGB-depth gap: median {1000 * np.median(dt):.1f} ms, "
                f"max {1000 * dt.max():.1f} ms | duration {self.timestamps[-1] - self.timestamps[0]:.2f} s")


def backproject(depth, K):
    """Camera-frame 3-D points (N, 3) of all pixels with a valid depth."""
    v, u = np.indices(depth.shape)
    ok = np.isfinite(depth)
    z = depth[ok]
    x = (u[ok] - K[0, 2]) * z / K[0, 0]
    y = (v[ok] - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


if __name__ == "__main__":
    # Self-check: python -m realdata.tum_rgbd <path to extracted sequence>
    import sys

    seq = TumSequence(sys.argv[1])
    print(seq.summary())
    f0 = seq[0]
    print(f"Frame 0: RGB {f0.rgb.shape} {f0.rgb.dtype}, depth {f0.depth.shape} {f0.depth.dtype}")
    print(f"  depth valid {np.isfinite(f0.depth).mean():.1%}, metres: "
          f"min {np.nanmin(f0.depth):.2f}, median {np.nanmedian(f0.depth):.2f}, max {np.nanmax(f0.depth):.2f}")
    print(f"  K =\n{f0.K}")
    print(f"  T_world_cam =\n{np.round(f0.T_world_cam, 4)}")
    pos = seq.poses[:, :3, 3]
    print(f"Camera path: extent (m) x {np.ptp(pos[:, 0]):.2f}, y {np.ptp(pos[:, 1]):.2f}, z {np.ptp(pos[:, 2]):.2f}; "
          f"length {np.linalg.norm(np.diff(pos, axis=0), axis=1).sum():.2f} m")

    # Consistency check of depth scale + intrinsics + pose convention all at once: move frame 0's
    # points into the world with its pose, then into frame j's camera, and compare the depth they
    # land at with what frame j actually measured there. Wrong scale/convention -> large errors.
    for j in (10, 30, 90):
        fj = seq[j]
        p_world = f0.T_world_cam[:3, :3] @ backproject(f0.depth, f0.K).T + f0.T_world_cam[:3, 3:4]
        T_cam_world = np.linalg.inv(fj.T_world_cam)
        p = T_cam_world[:3, :3] @ p_world + T_cam_world[:3, 3:4]
        u = np.round(fj.K[0, 0] * p[0] / p[2] + fj.K[0, 2]).astype(int)
        v = np.round(fj.K[1, 1] * p[1] / p[2] + fj.K[1, 2]).astype(int)
        inside = (p[2] > 0) & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
        measured = fj.depth[v[inside], u[inside]]
        err = np.abs(measured - p[2][inside])
        err = err[np.isfinite(err)]
        moved = np.linalg.norm(fj.T_world_cam[:3, 3] - f0.T_world_cam[:3, 3])
        print(f"Reprojection frame 0 -> {j:3d} (camera moved {moved:.3f} m): {err.size} pixels, "
              f"median |depth error| {100 * np.median(err):.1f} cm, within 5 cm: {np.mean(err < 0.05):.1%}")
