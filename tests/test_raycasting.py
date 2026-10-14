"""
Tests for ray-casting (simulator/sensors.py).

Each test sets up a situation where we can work out the right answer by hand,
then checks that the code gets the same answer. Run with:  python -m pytest -v
"""

import numpy as np
import pytest

from simulator.scene import Box, Scene
from simulator.sensors import NO_HIT, CameraModel, Pose, RangeCamera, cast_rays

UNIT_BOX = [Box("cube", (0, 0, 0), (1, 1, 1), (1, 0, 0))]


def test_ray_straight_at_box_face():
    # Start 4 m in front of the cube's x=0 face, shoot along +x: the hit is 4 m away.
    ranges, ids = cast_rays(UNIT_BOX, [[-4.0, 0.5, 0.5]], [[1.0, 0.0, 0.0]], max_range=10)
    assert ranges[0] == pytest.approx(4.0)
    assert ids[0] == 0


def test_ray_pointing_away_misses():
    ranges, ids = cast_rays(UNIT_BOX, [[-4.0, 0.5, 0.5]], [[-1.0, 0.0, 0.0]], max_range=10)
    assert np.isinf(ranges[0])
    assert ids[0] == NO_HIT


def test_ray_passing_beside_box_misses():
    # Travels along +x but 1 m to the side of the cube.
    ranges, _ = cast_rays(UNIT_BOX, [[-4.0, 2.0, 0.5]], [[1.0, 0.0, 0.0]], max_range=10)
    assert np.isinf(ranges[0])


def test_hit_beyond_max_range_is_no_return():
    ranges, ids = cast_rays(UNIT_BOX, [[-4.0, 0.5, 0.5]], [[1.0, 0.0, 0.0]], max_range=3.0)
    assert np.isinf(ranges[0])
    assert ids[0] == NO_HIT


def test_diagonal_ray():
    # From (-1,-1,0.5) along the 45-degree diagonal, the ray reaches the corner edge (0,0) after sqrt(2) m.
    d = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    ranges, _ = cast_rays(UNIT_BOX, [[-1.0, -1.0, 0.5]], [d], max_range=10)
    assert ranges[0] == pytest.approx(np.sqrt(2))


def test_nearest_of_two_boxes_wins():
    boxes = [Box("far", (10, 0, 0), (11, 1, 1), (0, 0, 1)), Box("near", (5, 0, 0), (6, 1, 1), (0, 1, 0))]
    ranges, ids = cast_rays(boxes, [[0.0, 0.5, 0.5]], [[1.0, 0.0, 0.0]], max_range=20)
    assert ranges[0] == pytest.approx(5.0)
    assert ids[0] == 1  # the "near" box


def test_looking_straight_down_hits_ground_top():
    # Default scene: the ground slab's top is at z = 0.3 m, so from z = 5 the drop is 4.7 m.
    scene = Scene()
    ranges, ids = cast_rays(scene.boxes, [[1.0, 1.0, 5.0]], [[0.0, 0.0, -1.0]], max_range=20)
    assert ranges[0] == pytest.approx(4.7)
    assert scene.boxes[ids[0]].name == "ground"


def test_camera_rays_are_unit_length_and_centred():
    model = CameraModel(width=33, height=25, tilt_down_deg=0.0)  # odd sizes -> an exact centre pixel
    dirs = model.ray_directions(Pose(0, 0, 0, yaw=np.pi / 2))      # facing +y
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    centre = dirs.reshape(25, 33, 3)[12, 16]
    assert np.allclose(centre, [0.0, 1.0, 0.0], atol=1e-9)


def test_camera_tilt_points_centre_ray_down():
    model = CameraModel(width=33, height=25, tilt_down_deg=30.0)
    centre = model.ray_directions(Pose(0, 0, 0)).reshape(25, 33, 3)[12, 16]
    assert np.allclose(centre, [np.cos(np.radians(30)), 0.0, -np.sin(np.radians(30))])


def test_range_camera_sees_building_face():
    # Facing the building's west face (x = 8.2) from x = 2 with no tilt: the centre pixel reads 6.2 m.
    camera = RangeCamera(CameraModel(width=33, height=25, tilt_down_deg=0.0))
    image = camera.capture(Scene(), Pose(2.0, 10.0, 3.0, yaw=0.0))
    assert image.shape == (25, 33)
    assert image[12, 16] == pytest.approx(6.2)
