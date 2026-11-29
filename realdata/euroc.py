"""
euroc.py - load an EuRoC MAV sequence (ASL folder format) as registered "RGB-D" frames + ground-truth pose.

Plain-English summary
---------------------
EuRoC (Burri et al., "The EuRoC micro aerial vehicle datasets", IJRR 2016) was recorded on board an
AscTec Firefly hexacopter: a grayscale global-shutter STEREO camera pair (752 x 480, 20 Hz), an IMU,
and, in the two Vicon rooms, 6-DoF motion-capture ground truth plus a laser scan of the room
(Leica MS50, `pointcloud0/data.ply`, in the same world frame). Licence (ETH Research Collection):
"In Copyright - Non-Commercial Use Permitted".

There is no depth sensor, so depth comes from the stereo pair:
  1. Undistort + rectify both images (OpenCV, calibration from cam0/cam1 sensor.yaml).
  2. Semi-global block matching (OpenCV StereoSGBM) on the rectified pair -> disparity d (pixels).
  3. depth z = f * baseline / d. Pixels without a valid match, or outside [MIN_DEPTH, MAX_DEPTH], are
     NaN (missing), exactly like a Kinect hole in TUM.
Each frame is expressed in the RECTIFIED LEFT camera: its intrinsics K are the rectified ones, and
its pose is  T_world_rect = T_world_body @ T_body_cam0 @ R_rect^T.

Pose. `state_groundtruth_estimate0/data.csv` is the dataset's post-processed body (IMU) trajectory in
the world frame: timestamp [ns], position, quaternion in the order (w, x, y, z) - NOTE: TUM uses
(x, y, z, w). It is 200 Hz; the pose at each image time is interpolated (slerp) and frames outside the
ground-truth span or in a gap > max_gt_gap are skipped. cam0/cam1 images share timestamps.

Grayscale images are returned as 3 identical channels, so the pipeline's "RGB" features become
brightness features; blur / low light / overexposure act on them exactly as on colour.

    seq = EurocSequence(".../V1_01_easy")
    f = seq[0]           # EurocFrame: .rgb (480, 752, 3) uint8, .depth float32 m (NaN = missing),
                         #             .T_world_cam (4, 4), .K (3, 3), .timestamp (s)
    cloud = load_room_cloud(".../V1_01_easy")   # (N, 3) laser-scan points, world frame
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from realdata.tum_rgbd import GroundTruth

MIN_DEPTH, MAX_DEPTH = 0.3, 8.0  # metres kept from stereo (beyond ~8 m, 1 px of disparity is > 1 m of depth)


def read_sensor_yaml(path):
    with open(path) as fh:
        y = yaml.safe_load(fh)
    out = {"T_BS": np.array(y["T_BS"]["data"], float).reshape(4, 4)}
    if y.get("sensor_type") == "camera":
        fu, fv, cu, cv = y["intrinsics"]
        out["K"] = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1.0]])
        out["dist"] = np.array(y["distortion_coefficients"], float)  # k1 k2 p1 p2 (radial-tangential)
        out["size"] = tuple(y["resolution"])                            # (width, height)
    return out


class EurocGroundTruth(GroundTruth):
    """Body-in-world trajectory from state_groundtruth_estimate0/data.csv (quaternion stored as w, x, y, z)."""

    def __init__(self, path):
        d = np.loadtxt(path, delimiter=",", comments="#")
        self.stamps = d[:, 0] * 1e-9
        self.positions = d[:, 1:4]
        self.quaternions = d[:, [5, 6, 7, 4]]  # -> (x, y, z, w), the order GroundTruth expects


@dataclass
class EurocFrame:
    index: int
    timestamp: float
    rgb: np.ndarray          # (H, W, 3) uint8, grayscale repeated in 3 channels (rectified left image)
    depth: np.ndarray        # (H, W) float32 metres along the optical axis, NaN = missing
    T_world_cam: np.ndarray  # (4, 4) rectified-left-camera-to-world
    K: np.ndarray            # (3, 3) rectified intrinsics


class StereoRectifier:
    """Rectification maps and the SGBM matcher for one cam0/cam1 calibration."""

    def __init__(self, cam0, cam1, num_disparities=96, block_size=5):
        size = cam0["size"]
        T_c1_c0 = np.linalg.inv(cam1["T_BS"]) @ cam0["T_BS"]  # points from cam0 to cam1 coordinates
        R, t = T_c1_c0[:3, :3], T_c1_c0[:3, 3]
        R0, R1, P0, P1, _, _, _ = cv2.stereoRectify(cam0["K"], cam0["dist"], cam1["K"], cam1["dist"], size, R, t,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.maps = [cv2.initUndistortRectifyMap(c["K"], c["dist"], Ri, Pi[:3, :3], size, cv2.CV_32FC1)
                     for c, Ri, Pi in ((cam0, R0, P0), (cam1, R1, P1))]
        self.K = P0[:3, :3].copy()
        self.focal = float(P0[0, 0])
        self.baseline = float(-P1[0, 3] / P1[0, 0])  # metres
        if not (abs(P1[1, 3]) < 1e-9 and self.baseline > 0):
            raise ValueError("expected a horizontal stereo pair with cam1 to the right of cam0")
        self.R_rect = R0  # rectified-left <- cam0 rotation
        self.size = size
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
            P1=8 * block_size ** 2, P2=32 * block_size ** 2, disp12MaxDiff=1, uniquenessRatio=10,
            speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def rectify(self, left, right):
        return tuple(cv2.remap(img, mx, my, cv2.INTER_LINEAR) for img, (mx, my) in zip((left, right), self.maps))

    def depth(self, left_rect, right_rect):
        # EuRoC's two cameras auto-expose independently; equalising both histograms makes matching robust.
        l, r = cv2.equalizeHist(left_rect), cv2.equalizeHist(right_rect)
        disparity = self.matcher.compute(l, r).astype(np.float32) / 16.0  # SGBM returns fixed-point x16
        depth = np.full(disparity.shape, np.nan, np.float32)
        ok = disparity > 0
        depth[ok] = self.focal * self.baseline / disparity[ok]
        depth[(depth < MIN_DEPTH) | (depth > MAX_DEPTH)] = np.nan
        return depth


def read_image_list(path):
    """[(timestamp_ns as str, filename), ...] from an ASL camera data.csv."""
    with open(path) as fh:
        return [tuple(v.strip() for v in line.split(",")) for line in fh if line.strip() and not line.startswith("#")]


class EurocSequence:
    """An extracted EuRoC sequence folder (the one that contains mav0/)."""

    def __init__(self, root, max_gt_gap=0.02):
        self.root = Path(root)
        mav = self.root / "mav0"
        self.cam0, self.cam1 = read_sensor_yaml(mav / "cam0" / "sensor.yaml"), read_sensor_yaml(mav / "cam1" / "sensor.yaml")
        self.stereo = StereoRectifier(self.cam0, self.cam1)
        self.K = self.stereo.K
        self.gt = EurocGroundTruth(mav / "state_groundtruth_estimate0" / "data.csv")
        names0 = read_image_list(mav / "cam0" / "data.csv")
        names1 = dict(read_image_list(mav / "cam1" / "data.csv"))
        T_body_rect = self.cam0["T_BS"].copy()
        T_body_rect[:3, :3] = self.cam0["T_BS"][:3, :3] @ self.stereo.R_rect.T
        self.T_body_rect = T_body_rect
        self._items = []
        for stamp, name in names0:
            if stamp not in names1:
                continue  # no right image with the same timestamp
            T_world_body = self.gt.interpolate(int(stamp) * 1e-9, max_gap=max_gt_gap)
            if T_world_body is None:
                continue  # outside the ground-truth span or in a gap
            self._items.append((int(stamp) * 1e-9, mav / "cam0" / "data" / name, mav / "cam1" / "data" / names1[stamp],
                                T_world_body @ T_body_rect))
        self.n_images = len(names0)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        t, left_path, right_path, T = self._items[index]
        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        left_r, right_r = self.stereo.rectify(left, right)
        depth = self.stereo.depth(left_r, right_r)
        return EurocFrame(index, t, np.repeat(left_r[:, :, None], 3, axis=2), depth, T.copy(), self.K.copy())

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    @property
    def timestamps(self):
        return np.array([it[0] for it in self._items])

    @property
    def poses(self):
        return np.array([it[3] for it in self._items])

    def summary(self):
        t = self.timestamps
        p = self.poses[:, :3, 3]
        return (f"{self.root.name}: {len(self)} stereo frames with ground truth (of {self.n_images} images), "
                f"{t[-1] - t[0]:.1f} s, path {np.linalg.norm(np.diff(p, axis=0), axis=1).sum():.1f} m; "
                f"rectified f = {self.stereo.focal:.1f} px, baseline = {100 * self.stereo.baseline:.1f} cm")


def load_room_cloud(root, cache=True):
    """The room's laser scan (pointcloud0/data.ply, world frame) as an (N, 3) float32 array, cached as .npy."""
    mav = Path(root) / "mav0" / "pointcloud0"
    npy = mav / "points.npy"
    if cache and npy.exists():
        return np.load(npy)
    with open(mav / "data.ply", "rb") as fh:
        n = 0
        for line in fh:
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.strip() == b"end_header":
                break
        pts = np.loadtxt(fh, usecols=(0, 1, 2), dtype=np.float32, max_rows=n)
    T = read_pointcloud_transform(mav / "sensor.yaml")
    pts = pts @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
    if cache:
        np.save(npy, pts)
    return pts


def voxelize_cloud(cloud, grid, min_points=3):
    """Boolean array (grid.shape): voxels containing at least `min_points` laser-scan points.

    The scan is very dense (millimetre spacing on surfaces), so a few points per voxel reliably mean
    "a surface passes through here"; the threshold drops isolated stray returns.
    """
    idx = np.floor((cloud - grid.origin) / grid.voxel_size).astype(int)
    inside = np.all((idx >= 0) & (idx < np.array(grid.shape)), axis=1)
    counts = np.zeros(grid.shape, dtype=np.int32)
    np.add.at(counts, tuple(idx[inside].T), 1)
    return counts >= min_points


def scan_truth(cloud, grid, observed, min_points=3):
    """Laser-scan occupancy restricted to the space a clean full-rate replay observed.

    The scan also covers surfaces the drone's camera never sees (behind furniture, outside the field of
    view); counting those as "missed" would score the flight path, not the mapper. So the truth set is
    the scanned surface voxels INSIDE the observed region. The map's believed-occupied voxels are
    counted everywhere, so phantom voxels outside that region still lower the score.
    """
    return voxelize_cloud(cloud, grid, min_points) & observed


def read_pointcloud_transform(path):
    with open(path) as fh:
        y = yaml.safe_load(fh)
    return np.array(y["T_WR"]["data"], float).reshape(4, 4)


if __name__ == "__main__":
    # Self-check: python -m realdata.euroc <sequence folder>
    # Back-projects stereo depth with the ground-truth pose and measures the distance from each point
    # to the nearest laser-scan point. Small distances = calibration, pose, stereo and scan all agree.
    import sys

    from scipy.spatial import cKDTree

    from realdata.tum_rgbd import backproject

    seq = EurocSequence(sys.argv[1])
    print(seq.summary())
    cloud = load_room_cloud(sys.argv[1])
    print(f"laser scan: {len(cloud)} points, extent {np.ptp(cloud, axis=0).round(2)} m")
    tree = cKDTree(cloud[::4])
    for i in np.linspace(0, len(seq) - 1, 5).astype(int):
        f = seq[i]
        pts = backproject(f.depth, f.K)
        pts = pts @ f.T_world_cam[:3, :3].T + f.T_world_cam[:3, 3]
        d, _ = tree.query(pts[:: max(len(pts) // 5000, 1)])
        print(f"frame {i:5d}: {np.isfinite(f.depth).mean():.0%} valid depth, median {np.nanmedian(f.depth):.2f} m; "
              f"distance to scan: median {100 * np.median(d):.1f} cm, {np.mean(d < 0.05):.0%} within 5 cm")
