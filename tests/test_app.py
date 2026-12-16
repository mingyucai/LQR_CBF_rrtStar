"""Headless Qt tests for the interactive LQR-CBF-RRT* desktop studio."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

PySide6 = pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from lqr_cbf_rrt_star.app import LQRCBFRRTStarApp  # noqa: E402
from lqr_cbf_rrt_star.config import CircleObstacle, SystemType  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


def test_app_initializes_edits_obstacles_and_toggles_theme(qapp):
    win = LQRCBFRRTStarApp(initial_theme="dark")
    assert win.theme_name == "dark"
    initial_count = len(win.obstacles)
    assert initial_count == 7

    # Add and resize obstacle
    win.obstacles.append(CircleObstacle(20.0, 20.0, 2.5))
    win.selected_obs_idx = len(win.obstacles) - 1
    win._resize_selected_obstacle(4.0)
    assert win.obstacles[-1].radius == pytest.approx(4.0)

    # Switch model and verify preset updates CBF gains
    win.combo_model.setCurrentIndex(2)  # Unicycle Velocity
    assert win._current_system_type() == SystemType.UNICYCLE_VELOCITY
    assert win.spin_alpha1.value() == pytest.approx(4.0)

    # Toggle theme dark -> light
    win._toggle_theme()
    assert win.theme_name == "light"

    # Clear & reload maps
    win._clear_obstacles()
    assert len(win.obstacles) == 0
    win._load_dense_map()
    assert len(win.obstacles) == 8
    win._load_default_map()
    assert len(win.obstacles) == 7
    win.close()


def test_app_plans_and_prepares_execution_playback(qapp):
    win = LQRCBFRRTStarApp(initial_theme="dark")
    win.combo_model.setCurrentIndex(0)  # Single Integrator for fast test
    win.spin_max_iter.setValue(180)
    win.chk_adaptive.setChecked(False)
    win.chk_mpc.setChecked(True)

    cfg = win._build_planner_config()
    env = win._build_env()
    from lqr_cbf_rrt_star.factory import PlannerFactory
    from lqr_cbf_rrt_star.mpc_tracker import MPCTracker

    planner = PlannerFactory.create_planner(win.start_xy, win.goal_xy, config=cfg, env=env)
    res = planner.plan()
    assert res.success
    mpc_res = MPCTracker().track(res.waypoints)
    assert mpc_res.reached_goal

    win._on_planning_finished(planner, res, mpc_res)
    assert win.btn_play.isEnabled()
    assert win.btn_export.isEnabled()
    assert win.slider_timeline.maximum() > 0

    # Scrub through execution frames cleanly
    win._update_execution_frame(0)
    win._update_execution_frame(win.slider_timeline.maximum() // 2)
    win._update_execution_frame(win.slider_timeline.maximum())
    win.close()
