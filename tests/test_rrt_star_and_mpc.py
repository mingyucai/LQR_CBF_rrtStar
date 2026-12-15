"""End-to-end algorithmic correctness tests for LQRCBFRRTStar, MPCTracker, and CLI."""

import math
from pathlib import Path

import numpy as np
import pytest

from lqr_cbf_rrt_star.cli import main as cli_main
from lqr_cbf_rrt_star.config import PlannerConfig, SystemType
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.mpc_tracker import MPCTracker
from lqr_cbf_rrt_star.rrt_star import LQRCBFRRTStar


def _assert_tree_invariants(planner: LQRCBFRRTStar) -> None:
    """Verify strict tree acyclicity, parent-child bijection, cost consistency, and edge safety."""
    nodes = planner.nodes
    margin = planner.config.cbf.safety_margin
    assert len(nodes) >= 1
    root = nodes[0]
    assert root.parent is None
    assert root.cost == pytest.approx(0.0)
    assert root.path_length == pytest.approx(0.0)

    for idx, node in enumerate(nodes):
        assert node.index == idx
        # Check parent-child bijection
        if idx > 0:
            assert node.parent is not None
            assert idx in node.parent.children
            assert node.edge_states is not None and node.edge_controls is not None
            assert planner.env.is_trajectory_safe(node.edge_states, margin=margin)

            # Verify open-loop edge rollout matches stored edge_states to machine precision
            x = node.edge_states[0].copy()
            dt = planner.config.lqr.dt
            for k in range(node.edge_controls.shape[0]):
                x = planner.model.step(x, node.edge_controls[k], dt)
                np.testing.assert_allclose(x, node.edge_states[k + 1], atol=1e-9)

        for ch_idx in node.children:
            assert nodes[ch_idx].parent is node

        # Verify acyclicity and exact cumulative cost from root
        curr = node
        steps = 0
        recomputed_cost = 0.0
        recomputed_len = 0.0
        while curr.parent is not None:
            steps += 1
            assert steps <= len(nodes), "Cycle detected in RRT* tree!"
            diffs = np.diff(curr.edge_states[:, :2], axis=0)
            edge_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            edge_ctrl = float(np.sum(curr.edge_controls ** 2) * planner.config.lqr.dt)
            recomputed_len += edge_len
            recomputed_cost += edge_len + planner.config.lqr.control_cost_weight * edge_ctrl
            curr = curr.parent

        assert curr is root
        assert node.cost == pytest.approx(recomputed_cost, rel=1e-6, abs=1e-6)
        assert node.path_length == pytest.approx(recomputed_len, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize(
    "system_type",
    [
        SystemType.SINGLE_INTEGRATOR,
        SystemType.DOUBLE_INTEGRATOR,
        SystemType.UNICYCLE_VELOCITY,
        SystemType.UNICYCLE_ACCELERATION,
    ],
)
def test_lqr_cbf_rrt_star_all_models_end_to_end(system_type):
    """Verify planning success, safety clearance, tree invariants, and goal immutability."""
    config = PlannerConfig.tuned_for(system_type, max_iter=350, seed=42)
    env = Environment.default(safety_margin=config.cbf.safety_margin)
    start = (2.0, 2.0)
    goal = (30.0, 24.0)

    planner = LQRCBFRRTStar(start=start, goal=goal, env=env, config=config)
    goal_before = planner.goal_state.copy()
    result = planner.plan()

    # Goal state must never be mutated
    np.testing.assert_array_equal(planner.goal_state, goal_before)

    # Full tree invariant audit
    _assert_tree_invariants(planner)

    # Solution validity and safety audit
    assert result.success
    assert result.path_length >= math.hypot(goal[0] - start[0], goal[1] - start[1]) - 0.5
    assert result.total_cost >= result.path_length
    assert result.gain_cache_hits > 0
    assert result.trajectory.shape[0] == result.controls.shape[0] + 1

    # Endpoints
    np.testing.assert_allclose(result.trajectory[0, :2], start, atol=1e-9)
    goal_err = math.hypot(
        float(result.trajectory[-1, 0] - goal[0]),
        float(result.trajectory[-1, 1] - goal[1]),
    )
    assert goal_err <= config.lqr.goal_pos_tol + 1e-6

    # Complete collision-free safety verification
    assert env.is_trajectory_safe(result.trajectory, margin=config.cbf.safety_margin)
    assert env.min_clearance(result.trajectory) >= config.cbf.safety_margin - 1e-6

    # Controls obey actuator bounds
    assert np.all(result.controls >= planner.model.u_min - 1e-12)
    assert np.all(result.controls <= planner.model.u_max + 1e-12)


def test_reproducibility_with_fixed_seed():
    config1 = PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR, max_iter=250, seed=123)
    config2 = PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR, max_iter=250, seed=123)
    res1 = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), config=config1).plan()
    res2 = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), config=config2).plan()

    assert res1.success and res2.success
    assert res1.tree_size == res2.tree_size
    assert res1.path_length == pytest.approx(res2.path_length, abs=1e-12)
    np.testing.assert_allclose(res1.trajectory, res2.trajectory, atol=1e-12)
    np.testing.assert_allclose(res1.controls, res2.controls, atol=1e-12)


def test_adaptive_cem_sampling_end_to_end():
    config = PlannerConfig.tuned_for(
        SystemType.SINGLE_INTEGRATOR, max_iter=400, adaptive=True, seed=7
    )
    env = Environment.default(safety_margin=config.cbf.safety_margin)
    planner = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), env=env, config=config)
    result = planner.plan()

    assert result.success
    assert result.goal_trajectories_found > 0
    assert env.is_trajectory_safe(result.trajectory, margin=config.cbf.safety_margin)
    _assert_tree_invariants(planner)


def test_cbf_qp_mode_end_to_end():
    config = PlannerConfig.tuned_for(
        SystemType.SINGLE_INTEGRATOR, max_iter=200, solve_qp=True, seed=11
    )
    env = Environment.default(safety_margin=config.cbf.safety_margin)
    planner = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), env=env, config=config)
    result = planner.plan()

    assert result.success
    assert env.is_trajectory_safe(result.trajectory, margin=config.cbf.safety_margin)


def test_asymptotic_optimality_more_iterations_improves_cost():
    """RRT* cost should be non-increasing (on average / with more iterations) as N grows."""
    env = Environment.default(safety_margin=0.5)
    costs_low, costs_high = [], []
    for seed in [1, 2, 3]:
        r_low = LQRCBFRRTStar(
            (2.0, 2.0),
            (30.0, 24.0),
            env=env,
            config=PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR, max_iter=150, seed=seed),
        ).plan()
        r_high = LQRCBFRRTStar(
            (2.0, 2.0),
            (30.0, 24.0),
            env=env,
            config=PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR, max_iter=600, seed=seed),
        ).plan()
        assert r_low.success and r_high.success
        costs_low.append(r_low.total_cost)
        costs_high.append(r_high.total_cost)

    assert np.mean(costs_high) <= np.mean(costs_low)


def test_invalid_start_or_goal_raises():
    env = Environment.default(safety_margin=0.5)
    # Inside circular obstacle (7, 12, r=3)
    with pytest.raises(ValueError):
        LQRCBFRRTStar((7.0, 12.0), (30.0, 24.0), env=env)
    with pytest.raises(ValueError):
        LQRCBFRRTStar((2.0, 2.0), (25.0, 10.0), env=env)
    # Out of bounds
    with pytest.raises(ValueError):
        LQRCBFRRTStar((-1.0, 2.0), (30.0, 24.0), env=env)


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_mpc_tracker_follows_planned_path(interpolation):
    config = PlannerConfig.tuned_for(SystemType.DOUBLE_INTEGRATOR, max_iter=350, seed=42)
    env = Environment.default(safety_margin=config.cbf.safety_margin)
    plan_res = LQRCBFRRTStar((2.0, 2.0), (30.0, 24.0), env=env, config=config).plan()
    assert plan_res.success

    tracker = MPCTracker()
    mpc_res = tracker.track(plan_res.waypoints, interpolation=interpolation)

    assert mpc_res.reached_goal
    assert mpc_res.mean_tracking_error < 0.25
    assert np.all(np.abs(mpc_res.controls) <= tracker.config.u_max + 1e-9)
    final_goal_dist = math.hypot(
        float(mpc_res.states[-1, 0] - plan_res.waypoints[-1, 0]),
        float(mpc_res.states[-1, 1] - plan_res.waypoints[-1, 1]),
    )
    assert final_goal_dist <= tracker.config.goal_tol


def test_cli_headless_plot_and_trajectory_save(tmp_path: Path):
    plot_file = tmp_path / "plan.png"
    traj_dir = tmp_path / "trajs"
    code = cli_main(
        [
            "--model",
            "single_integrator",
            "--max-iter",
            "250",
            "--seed",
            "42",
            "--save-plot",
            str(plot_file),
            "--save-traj",
            str(traj_dir),
            "--track-mpc",
        ]
    )
    assert code == 0
    assert plot_file.exists() and plot_file.stat().st_size > 1000
    assert (traj_dir / "state_single_integrator_traj.npy").exists()
    assert (traj_dir / "control_single_integrator_traj.npy").exists()
