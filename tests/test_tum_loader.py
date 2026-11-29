"""Tests for realdata/tum_rgbd.py, using tiny synthetic sequences written to a temporary folder."""

import cv2
import numpy as np
import pytest

from realdata.tum_rgbd import (DEPTH_SCALE, GroundTruth, TumSequence, associate, backproject,
                               load_depth, quaternion_to_matrix, slerp)


def test_associate_greedy_unique_and_threshold():
    rgb = [1.000, 1.033, 1.066, 2.000]
    depth = [0.995, 1.030, 1.040, 1.500]
    pairs = associate(rgb, depth, max_difference=0.02)
    # 1.033 takes its closest (1.030, 3 ms); 1.066 cannot reuse 1.030 and 1.040 is 26 ms away -> unmatched.
    assert pairs == [(1.000, 0.995), (1.033, 1.030)]
    assert len({b for _, b in pairs}) == len(pairs)


def test_associate_offset():
    assert associate([1.0], [0.9], max_difference=0.02, offset=0.1) == [(1.0, 0.9)]


def test_quaternion_identity_and_90deg_about_z():
    assert np.allclose(quaternion_to_matrix(0, 0, 0, 1), np.eye(3))
    s = np.sqrt(0.5)
    assert np.allclose(quaternion_to_matrix(0, 0, s, s) @ [1, 0, 0], [0, 1, 0])


def test_slerp_halfway_and_sign_flip():
    q0 = np.array([0, 0, 0, 1.0])
    q1 = np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])  # 90 deg about z
    half = quaternion_to_matrix(*slerp(q0, q1, 0.5))
    assert np.allclose(half @ [1, 0, 0], [np.cos(np.pi / 4), np.sin(np.pi / 4), 0])
    assert np.allclose(quaternion_to_matrix(*slerp(q0, -q1, 0.5)), half)  # -q1 is the same rotation


def _write_gt(path, rows):
    path.write_text("# ground truth\n# timestamp tx ty tz qx qy qz qw\n"
                    + "".join(" ".join(f"{v:.6f}" for v in r) + "\n" for r in rows))


def test_groundtruth_interpolation_and_gaps(tmp_path):
    _write_gt(tmp_path / "gt.txt", [(0.00, 0, 0, 0, 0, 0, 0, 1), (0.01, 1, 2, 3, 0, 0, 0, 1),
                                    (0.50, 1, 2, 3, 0, 0, 0, 1)])
    gt = GroundTruth(tmp_path / "gt.txt")
    assert np.allclose(gt.interpolate(0.005)[:3, 3], [0.5, 1.0, 1.5])
    assert np.allclose(gt.interpolate(0.01)[:3, 3], [1, 2, 3])   # exact sample
    assert gt.interpolate(0.25) is None                            # tracking gap > 20 ms
    assert gt.interpolate(-0.1) is None and gt.interpolate(0.6) is None  # outside the track


def test_load_depth_scale_and_missing(tmp_path):
    raw = np.array([[0, 5000], [10000, 2500]], dtype=np.uint16)
    cv2.imwrite(str(tmp_path / "d.png"), raw)
    depth = load_depth(tmp_path / "d.png")
    assert depth.dtype == np.float32
    assert np.isnan(depth[0, 0])
    assert np.allclose(depth[[0, 1, 1], [1, 0, 1]], [1.0, 2.0, 0.5])


def test_load_depth_rejects_8bit(tmp_path):
    cv2.imwrite(str(tmp_path / "d8.png"), np.zeros((2, 2), np.uint8))
    with pytest.raises(ValueError):
        load_depth(tmp_path / "d8.png")


def test_sequence_end_to_end(tmp_path):
    (tmp_path / "rgb").mkdir()
    (tmp_path / "depth").mkdir()
    rgb_t, depth_t = [10.000, 10.033, 10.066], [10.005, 10.031, 10.200]
    for t in rgb_t:
        img = np.zeros((4, 6, 3), np.uint8)
        img[..., 0] = 200  # pure red in R, G, B order
        cv2.imwrite(str(tmp_path / f"rgb/{t:.6f}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    for t in depth_t:
        cv2.imwrite(str(tmp_path / f"depth/{t:.6f}.png"), np.full((4, 6), int(1.5 * DEPTH_SCALE), np.uint16))
    (tmp_path / "rgb.txt").write_text("# rgb\n" + "".join(f"{t:.6f} rgb/{t:.6f}.png\n" for t in rgb_t))
    (tmp_path / "depth.txt").write_text("# depth\n" + "".join(f"{t:.6f} depth/{t:.6f}.png\n" for t in depth_t))
    _write_gt(tmp_path / "groundtruth.txt", [(9.99 + 0.01 * i, 0.01 * i, 0, 0, 0, 0, 0, 1) for i in range(10)])

    seq = TumSequence(tmp_path)
    assert len(seq) == 2  # the third RGB image has no depth within 20 ms
    f = seq[1]
    assert f.timestamp == pytest.approx(10.033) and f.depth_timestamp == pytest.approx(10.031)
    assert f.rgb.shape == (4, 6, 3) and f.rgb[0, 0, 0] == 200 and f.rgb[0, 0, 2] == 0
    assert np.allclose(f.depth, 1.5)
    assert f.T_world_cam[0, 3] == pytest.approx(0.043)  # x = t - 9.99, interpolated at the RGB time
    assert np.allclose(f.K[0, 0], 525.0)


def test_backproject_principal_point():
    K = np.array([[500.0, 0, 1.0], [0, 500.0, 1.0], [0, 0, 1]])
    depth = np.full((3, 3), np.nan, np.float32)
    depth[1, 1] = 2.0
    assert np.allclose(backproject(depth, K), [[0, 0, 2.0]])
