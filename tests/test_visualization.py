"""Unit tests for production visualization, live planning snapshots, and execution animations."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import pytest

from lqr_cbf_rrt_star.cli import main as cli_main
from lqr_cbf_rrt_star.config import PlannerConfig, PlanningSnapshot, SystemType
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.mpc_tracker import MPCTracker
from lqr_cbf_rrt_star.plotting import (
    LivePlanningVisualizer,
    animate_execution,
    get_theme,
    plot_plan,
)
from lqr_cbf_rrt_star.rrt_star import LQRCBFRRTStar


def test_theme_selection_and_validation():
    assert get_theme("light").name == "light"
    assert get_theme("dark").name == "dark"
    with pytest.raises(ValueError):
        get_theme("neon")


def test_planning_progress_snapshots_and_live_gif(tmp_path: Path):
    cfg = PlannerConfig.tuned_for(
        SystemType.SINGLE_INTEGRATOR, max_iter=200, adaptive=True, seed=42
    )
    env = Environment.default(safety_margin=cfg.cbf.safety_margin)
    planner = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), env=env, config=cfg)

    snapshots = []
    viz = LivePlanningVisualizer(
        planner, theme="dark", show_live=False, record_frames=True, dpi=80
    )

    def on_progress(snap: PlanningSnapshot) -> None:
        snapshots.append(snap)
        viz.update(snap)

    result = planner.plan(on_progress=on_progress, progress_interval=50)
    gif_path = viz.save_gif(tmp_path / "planning.gif", fps=6, hold_last_frames=2)
    viz.close()

    assert result.success
    assert len(snapshots) >= 4
    assert [s.iteration for s in snapshots] == sorted(s.iteration for s in snapshots)
    assert snapshots[-1].iteration == cfg.max_iter
    assert snapshots[-1].best_trajectory is not None
    assert len(result.cost_history) >= 1

    assert gif_path.exists()
    with Image.open(gif_path) as im:
        assert im.n_frames >= 5


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("compact", [False, True])
def test_plot_plan_dashboard_and_compact_modes(tmp_path: Path, theme: str, compact: bool):
    cfg = PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR, max_iter=200, seed=42)
    env = Environment.default(safety_margin=cfg.cbf.safety_margin)
    planner = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), env=env, config=cfg)
    result = planner.plan()
    assert result.success

    out = tmp_path / f"plan_{theme}_{compact}.png"
    fig, _ = plot_plan(
        planner,
        result,
        save_path=out,
        show=False,
        theme=theme,
        compact=compact,
    )
    plt.close(fig)
    assert out.exists() and out.stat().st_size > 2000


def test_animate_execution_with_mpc_and_open_loop(tmp_path: Path):
    cfg = PlannerConfig.tuned_for(SystemType.DOUBLE_INTEGRATOR, max_iter=250, seed=42)
    env = Environment.default(safety_margin=cfg.cbf.safety_margin)
    planner = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), env=env, config=cfg)
    result = planner.plan()
    assert result.success

    mpc_res = MPCTracker().track(result.waypoints)
    assert mpc_res.reached_goal
    assert mpc_res.predicted_horizons is not None
    assert mpc_res.predicted_horizons.shape[0] == mpc_res.controls.shape[0]

    gif_mpc = animate_execution(
        planner,
        result,
        mpc_result=mpc_res,
        save_gif_path=tmp_path / "exec_mpc.gif",
        show=False,
        theme="light",
        max_frames=12,
        dpi=80,
    )
    gif_ol = animate_execution(
        planner,
        result,
        mpc_result=None,
        save_gif_path=tmp_path / "exec_ol.gif",
        show=False,
        theme="dark",
        max_frames=12,
        dpi=80,
    )
    assert gif_mpc is not None and gif_mpc.exists()
    assert gif_ol is not None and gif_ol.exists()
    with Image.open(gif_mpc) as im:
        assert im.n_frames >= 10


def test_cli_full_visualization_exports(tmp_path: Path):
    plot_png = tmp_path / "dash.png"
    plan_gif = tmp_path / "plan.gif"
    exec_gif = tmp_path / "exec.gif"
    code = cli_main(
        [
            "--model",
            "single_integrator",
            "--max-iter",
            "160",
            "--seed",
            "42",
            "--theme",
            "dark",
            "--progress-interval",
            "40",
            "--save-plot",
            str(plot_png),
            "--save-planning-gif",
            str(plan_gif),
            "--save-execution-gif",
            str(exec_gif),
        ]
    )
    assert code == 0
    assert plot_png.exists() and plot_png.stat().st_size > 2000
    assert plan_gif.exists() and plan_gif.stat().st_size > 2000
    assert exec_gif.exists() and exec_gif.stat().st_size > 2000
