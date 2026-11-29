"""
Tests for realdata/replay.py. The key test replays SIMULATOR frames through ReplayMapper and checks
that features, weights and the map are identical to experiments.mission.Mapper: the replay path
runs the same algorithm, only fed differently.
"""

import numpy as np
import pytest

from experiments.mission import run_mission
from models.calibration import Calibration
from models.fusion import AdaptiveTrust, EqualWeight
from models.occupancy_grid import OccupancyGrid
from planner.baselines import fixed_orbit
from realdata.replay import ReplayFrame, RgbdCamera, run_replay, sim_pose_to_matrix
from simulator.degradations import DegradationConfig
from simulator.scene import Scene
from simulator.sensors import CameraModel, Pose, RangeCamera, RgbCamera


def sim_equivalent_camera():
    """An RgbdCamera whose rays match the simulator's 32 x 24, 90 deg range camera exactly."""
    focal = 16.0 / np.tan(np.radians(45.0))
    K = np.array([[focal, 0, 15.5], [0, focal, 11.5], [0, 0, 1]])  # pixel centres at 0..31, 0..23
    return RgbdCamera(K, image_size=(32, 24), range_size=(32, 24), rgb_factor=3, depth_window=1)


@pytest.mark.parametrize("yaw", [0.0, 1.0, -2.5])
def test_ray_directions_match_simulator_camera(yaw):
    pose = Pose(3.0, 4.0, 5.0, yaw=yaw)
    expected = CameraModel().ray_directions(pose)
    got = sim_equivalent_camera().ray_directions(sim_pose_to_matrix(pose))
    assert np.allclose(got, expected, atol=1e-12)


def test_depth_to_ranges_converts_z_to_ray_length_and_median():
    K = np.array([[10.0, 0, 3.5], [0, 10.0, 3.5], [0, 0, 1]])
    cam = RgbdCamera(K, image_size=(8, 8), range_size=(2, 2), rgb_factor=1, depth_window=2)
    depth = np.full((8, 8), 2.0)
    depth[1, 1] = 9.0           # one outlier in the top-left 2x2 window (pixels 1..2) -> median ignores it
    depth[5:7, 5:7] = np.nan     # the bottom-right window fully missing -> NaN
    r = cam.depth_to_ranges(depth)
    assert r[0, 0] == pytest.approx(2.0 * cam.z_to_range[0])
    assert np.isnan(r[1, 1])
    assert r[0, 1] == pytest.approx(2.0 * cam.z_to_range[1])  # off-axis: range > z
    assert r[0, 1] > 2.0


@pytest.mark.parametrize("config", [DegradationConfig(),
                                    DegradationConfig(range_bias=0.75, start_step=10),
                                    DegradationConfig(pose_drift_std=0.08, start_step=10),
                                    DegradationConfig(time_offset_steps=3, drop_prob=0.3, start_step=10),
                                    DegradationConfig(blur_sigma=2.0, exposure_gain=0.3, pixel_noise_std=0.02,
                                                      start_step=10)])
def test_replay_of_simulator_frames_matches_mapper(config):
    scene = Scene()
    poses = fixed_orbit(scene, n_steps=24)
    calib = Calibration({n: 0.1 for n in ("median_abs_residual", "mean_signed_residual", "large_residual_fraction",
                                          "missing_fraction", "comparable_fraction", "color_residual",
                                          "blur_metric")}, {n: 0.05 for n in ("median_abs_residual",
                                          "mean_signed_residual", "large_residual_fraction", "missing_fraction",
                                          "comparable_fraction", "color_residual", "blur_metric")})
    sim = run_mission(scene, poses, config, seed=3, policy=AdaptiveTrust(calib))

    range_cam, rgb_cam = RangeCamera(), RgbCamera()
    frames = [ReplayFrame(sim_pose_to_matrix(p), range_cam.capture(scene, p), rgb_cam.capture(scene, p))
              for p in poses]
    grid = OccupancyGrid(scene.grid_shape, scene.voxel_size)
    real = run_replay(frames, grid, sim_equivalent_camera(), range_cam.model.max_range, config, seed=3,
                      policy=AdaptiveTrust(calib), truth=scene.ground_truth_occupancy(), metrics_every_step=True)

    assert len(real.features) == len(sim.features)
    for a, b in zip(real.features, sim.features):
        # The replay adds one diagnostic (map_coverage, used only by the optional overlap check).
        assert set(a) - {"map_coverage"} == set(b)
        for k in b:
            assert a[k] == pytest.approx(b[k], nan_ok=True, abs=1e-9), k
    for a, b in zip(real.weights, sim.weights):
        assert a == pytest.approx(b, nan_ok=True)
    assert np.allclose(real.grid.log_odds, sim.grid.log_odds)
    assert np.allclose(real.colors.color_sum, sim.colors.color_sum)
    assert real.metrics[-1] == pytest.approx(sim.metrics[-1], nan_ok=True)


def test_large_residual_override():
    scene = Scene()
    poses = fixed_orbit(scene, n_steps=12)
    range_cam, rgb_cam = RangeCamera(), RgbCamera()
    frames = [ReplayFrame(sim_pose_to_matrix(p), range_cam.capture(scene, p), rgb_cam.capture(scene, p))
              for p in poses]
    kw = dict(camera=sim_equivalent_camera(), max_range=15.0, policy=EqualWeight(),
              degradation=DegradationConfig(range_bias=0.5, start_step=6))
    default = run_replay(frames, OccupancyGrid(scene.grid_shape, 0.5), **kw)
    tight = run_replay(frames, OccupancyGrid(scene.grid_shape, 0.5), large_residual=0.25, **kw)
    d = np.nanmean([f["large_residual_fraction"] for f in default.features[6:]])
    t = np.nanmean([f["large_residual_fraction"] for f in tight.features[6:]])
    assert t > d  # a 0.5 m bias exceeds 0.25 m but not 1 m


def test_overlap_check_turns_low_coverage_range_evidence_into_no_evidence():
    from models.calibration import Calibration
    from models.fusion import ThresholdRejection
    rng = np.random.default_rng(0)
    clean = [{"median_abs_residual": 0.1 + 0.01 * rng.standard_normal(), "mean_signed_residual": 0.0,
              "large_residual_fraction": 0.2, "missing_fraction": 0.2, "comparable_fraction": 0.7,
              "color_residual": 0.08, "blur_metric": 0.3, "map_coverage": 0.9} for _ in range(50)]
    empty_map = {**clean[0], "comparable_fraction": 0.0, "median_abs_residual": np.nan,
                 "mean_signed_residual": np.nan, "large_residual_fraction": np.nan, "map_coverage": 0.0}
    calib = Calibration.fit(clean)
    assert calib.min_coverage is None and calib.sensor_scores(empty_map)["range"] > 5  # off: looks anomalous
    calib.min_coverage = 0.5
    assert np.isnan(calib.sensor_scores(empty_map)["range"])       # on: no evidence
    assert np.isfinite(calib.sensor_scores(clean[0])["range"])     # covered frames are still scored
    out = ThresholdRejection(calib, {"range": 3.0, "rgb": 3.0}).step(0, empty_map)
    assert out["w_range"] == 1.0                                    # the first frame is no longer rejected


def test_minimum_evidence_cut_off():
    from models.metrics import map_metrics
    from models.occupancy_grid import OccupancyGrid
    grid = OccupancyGrid((3, 1, 1), 1.0, occupied_threshold=0.2)
    grid.log_odds[:, 0, 0] = [0.85 * 0.05, 0.85, -0.4]   # one 5 %-weight hit, one full hit, free
    assert grid.believed_occupied()[:, 0, 0].tolist() == [False, True, False]
    truth = np.zeros((3, 1, 1), bool)
    truth[1] = True
    assert map_metrics(grid, truth)["occupied_iou"] == 1.0   # the low-evidence voxel is not a phantom any more
    assert OccupancyGrid((3, 1, 1), 1.0).occupied_threshold == 0.0  # default: the usual p > 0.5 rule
