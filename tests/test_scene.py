"""
Tests for the ground-truth voxel grid (simulator/scene.py). Run with:  python -m pytest -v
"""

from simulator.scene import Box, Scene


def test_grid_aligned_box_fills_exactly_its_voxels():
    # A 1 m cube from (1,1,1) to (2,2,2) covers exactly 2 x 2 x 2 voxels of 0.5 m.
    scene = Scene(size=(4, 4, 4), voxel_size=0.5, boxes=[Box("cube", (1, 1, 1), (2, 2, 2), (1, 0, 0))])
    truth = scene.ground_truth_occupancy()
    assert truth.sum() == 8
    assert truth[2:4, 2:4, 2:4].all()


def test_voxel_partly_overlapping_a_box_counts_as_occupied():
    # The box reaches only 0.1 m into voxel 2 along x (x from 1.0 to 1.1) - that voxel still counts.
    scene = Scene(size=(4, 4, 4), voxel_size=0.5, boxes=[Box("slab", (0, 0, 0), (1.1, 0.5, 0.5), (1, 0, 0))])
    truth = scene.ground_truth_occupancy()
    assert truth[:, 0, 0].tolist() == [True, True, True] + [False] * 5
