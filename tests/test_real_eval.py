"""Tests for the pieces of experiments/run_real_eval.py that do not need the TUM data."""

import numpy as np
import pytest

from experiments.run_phase5 import DEGRADATIONS, LEVELS, condition_config
from experiments.run_real_eval import (CLEAN, CONDITIONS, REPLICATES, SCALED, SWITCH_FRACS, color_check_error,
                                       config_for, switch_on)
from experiments.mission import run_mission
from models.metrics import color_view_error
from planner.baselines import fixed_orbit
from realdata.replay import ReplayFrame, RgbdCamera, sim_pose_to_matrix
from simulator.scene import Scene
from simulator.sensors import RgbCamera


@pytest.mark.parametrize("degradation", DEGRADATIONS)
def test_paper_conditions_are_the_paper_settings(degradation):
    for lv in LEVELS:
        assert config_for(("paper", degradation, lv), 40) == condition_config(degradation, lv, 40)


def test_condition_list_and_scaled_set():
    assert CONDITIONS[0] == CLEAN and len(CONDITIONS) == 1 + 8 * 3 + 3 * 3
    assert config_for(("scaled", "Range bias", "moderate"), 7).range_bias == 0.15
    assert config_for(("scaled", "Time offset", "severe"), 7).time_offset_steps == 18
    assert config_for(CLEAN, 7).start_step == 0 and config_for(CLEAN, 7).range_bias == 0
    for d, rows in SCALED.items():  # severities increase
        v = [list(r.values())[0] for r in rows]
        assert v == sorted(v) and len(v) == 3


def test_switch_on_varies_by_replicate():
    steps = [switch_on(158, r) for r in range(REPLICATES)]
    assert len(set(steps)) == REPLICATES and steps[2] == 79
    assert len(SWITCH_FRACS) == REPLICATES


def test_color_check_error_matches_simulator_metric():
    """On simulator views, the recorded-view colour error equals models.metrics.color_view_error."""
    scene = Scene()
    r = run_mission(scene, fixed_orbit(scene, n_steps=24), predict=True)
    checks = fixed_orbit(scene, n_steps=6, radius=8.5, altitude=4.0)
    focal = 16.0 / np.tan(np.radians(45.0))
    cam = RgbdCamera(np.array([[focal, 0, 15.5], [0, focal, 11.5], [0, 0, 1]]), image_size=(32, 24),
                     range_size=(32, 24), rgb_factor=3, depth_window=1)
    rgb_cam = RgbCamera()
    frames = [ReplayFrame(sim_pose_to_matrix(p), None, rgb_cam.capture(scene, p)) for p in checks]
    import experiments.run_real_eval as ev
    old, ev.MAX_RANGE = ev.MAX_RANGE, 15.0
    try:
        got = color_check_error(r.grid, r.colors, cam, frames)
    finally:
        ev.MAX_RANGE = old
    assert got == pytest.approx(color_view_error(r.grid, r.colors, scene, checks), rel=1e-9)
