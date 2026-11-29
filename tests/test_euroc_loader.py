"""Tests for realdata/euroc.py that do not need the EuRoC download (synthetic files and images)."""

import numpy as np
import pytest

from realdata.euroc import EurocGroundTruth, StereoRectifier, read_image_list


def test_ground_truth_quaternion_order_is_w_first(tmp_path):
    # EuRoC stores (w, x, y, z); a 90 deg yaw is w = cos45, z = sin45.
    c = np.cos(np.pi / 4)
    path = tmp_path / "data.csv"
    path.write_text("#timestamp, p_x, p_y, p_z, q_w, q_x, q_y, q_z, v...\n"
                    f"1000000000,1,2,3,{c},0,0,{c},0,0,0\n"
                    f"2000000000,3,2,3,{c},0,0,{c},0,0,0\n")
    gt = EurocGroundTruth(path)
    T = gt.interpolate(1.5, max_gap=1.0)
    assert np.allclose(T[:3, 3], [2, 2, 3])                     # ns -> s and linear position interpolation
    assert np.allclose(T[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-9)  # yaw +90 deg about z
    assert gt.interpolate(0.5, max_gap=1.0) is None             # before the track


def test_read_image_list(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("#timestamp [ns],filename\n1403715273262142976,1403715273262142976.png\n\n")
    assert read_image_list(path) == [("1403715273262142976", "1403715273262142976.png")]


def _camera(x_offset):
    T = np.eye(4)
    T[0, 3] = x_offset  # identity orientation: camera x (image right) = body x
    return {"T_BS": T, "K": np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]]), "dist": np.zeros(4),
            "size": (640, 480)}


def test_stereo_depth_of_a_shifted_texture():
    # cam1 0.1 m to the right of cam0 (along the image x axis), same orientation. The rectifier works out
    # the geometry; a texture shifted by d pixels between the rectified images must come out at
    # depth f * B / d.
    rect = StereoRectifier(_camera(0.0), _camera(0.1), num_disparities=64)
    assert rect.baseline == pytest.approx(0.1, rel=1e-6)
    rng = np.random.default_rng(0)
    texture = (rng.random((480, 700)) * 255).astype(np.uint8)
    d = 20
    # Texture column c is at x = c in the left image and x = c - d in the right one (disparity d > 0).
    left, right = texture[:, :640].copy(), texture[:, d:d + 640].copy()
    depth = rect.depth(left, right)
    inner = depth[60:-60, 120:-60]
    assert np.isfinite(inner).mean() > 0.9
    assert np.nanmedian(inner) == pytest.approx(rect.focal * rect.baseline / d, rel=0.02)


def test_rectifier_rejects_a_vertical_or_swapped_pair():
    vertical = _camera(0.0)
    vertical["T_BS"] = np.eye(4)
    vertical["T_BS"][1, 3] = 0.1
    with pytest.raises(ValueError):
        StereoRectifier(_camera(0.0), vertical)
    with pytest.raises(ValueError):
        StereoRectifier(_camera(0.1), _camera(0.0))  # cam1 to the LEFT of cam0
