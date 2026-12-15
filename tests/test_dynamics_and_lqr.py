"""Unit tests for dynamical models, DARE LQR stability, and gain caching."""

import math
import numpy as np
import pytest

from lqr_cbf_rrt_star.cbf import CBFSafetyFilter
from lqr_cbf_rrt_star.config import CBFConfig, LQRConfig, PlannerConfig, SystemType
from lqr_cbf_rrt_star.dynamics import (
    DoubleIntegratorModel,
    SingleIntegratorModel,
    UnicycleAccelerationModel,
    UnicycleVelocityModel,
    create_model,
    solve_dlqr,
    wrap_angle,
)
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.lqr_planner import LQRSteerer


def _controllability_rank(A: np.ndarray, B: np.ndarray) -> int:
    n = A.shape[0]
    blocks = [B]
    Ak = np.eye(n)
    for _ in range(1, n):
        Ak = Ak @ A
        blocks.append(Ak @ B)
    C = np.hstack(blocks)
    return int(np.linalg.matrix_rank(C))


def test_wrap_angle():
    assert wrap_angle(0.0) == pytest.approx(0.0)
    assert wrap_angle(2.0 * math.pi) == pytest.approx(0.0, abs=1e-12)
    assert wrap_angle(3.0 * math.pi / 2.0) == pytest.approx(-math.pi / 2.0)
    assert wrap_angle(-3.0 * math.pi / 2.0) == pytest.approx(math.pi / 2.0)


def test_dlqr_closed_loop_stability_all_models():
    """Verify DARE produces strictly Schur-stable closed-loop poles for all 4 models."""
    dt = 0.05
    cfg = LQRConfig(dt=dt)

    si = SingleIntegratorModel(cfg)
    A, B = si.get_discrete_matrices(dt)
    K = solve_dlqr(A, B, si.Q, si.R)
    assert np.max(np.abs(np.linalg.eigvals(A + B @ K))) < 1.0

    di = DoubleIntegratorModel(cfg)
    A, B = di.get_discrete_matrices(dt)
    assert _controllability_rank(A, B) == 4
    K = solve_dlqr(A, B, di.Q, di.R)
    assert np.max(np.abs(np.linalg.eigvals(A + B @ K))) < 1.0

    uv = UnicycleVelocityModel(cfg)
    for theta in [0.0, math.pi / 4, -math.pi / 2, math.pi]:
        A, B = uv.get_linearized_matrices(theta, v_nom=1.5, dt=dt)
        assert _controllability_rank(A, B) == 3
        K = solve_dlqr(A, B, uv.Q, uv.R)
        assert np.max(np.abs(np.linalg.eigvals(A + B @ K))) < 1.0

    ua = UnicycleAccelerationModel(cfg)
    for theta in [0.0, math.pi / 3, -2.0 * math.pi / 3]:
        A, B = ua.get_linearized_matrices(theta, v_nom=1.5, dt=dt)
        assert _controllability_rank(A, B) == 4
        K = solve_dlqr(A, B, ua.Q, ua.R)
        assert np.max(np.abs(np.linalg.eigvals(A + B @ K))) < 1.0


def test_double_integrator_exact_zoh():
    """Verify DoubleIntegratorModel.step matches closed-form constant-acceleration kinematics."""
    model = DoubleIntegratorModel(LQRConfig(dt=0.1))
    s0 = np.array([1.0, 2.0, 0.5, -0.3])
    u = np.array([1.2, -0.8])
    dt = 0.1
    s1 = model.step(s0, u, dt)
    expected = np.array([
        1.0 + 0.5 * dt + 0.5 * 1.2 * dt**2,
        2.0 - 0.3 * dt + 0.5 * (-0.8) * dt**2,
        0.5 + 1.2 * dt,
        -0.3 - 0.8 * dt,
    ])
    np.testing.assert_allclose(s1, expected, atol=1e-12)


def test_unicycle_velocity_exact_arc_matches_fine_rk4():
    """Verify exact analytical arc integration matches fine-step RK4 to < 1e-10."""
    model = UnicycleVelocityModel(LQRConfig(dt=0.1))
    s0 = np.array([1.0, -2.0, 0.4])
    u = np.array([2.0, 1.3])
    dt = 0.1
    s_exact = model.step(s0, u, dt)

    # Fine-step RK4 reference (100 substeps)
    s_ref = s0.copy()
    sub_dt = dt / 100.0
    for _ in range(100):
        def f(st):
            return np.array([u[0] * math.cos(st[2]), u[0] * math.sin(st[2]), u[1]])
        k1 = f(s_ref)
        k2 = f(s_ref + 0.5 * sub_dt * k1)
        k3 = f(s_ref + 0.5 * sub_dt * k2)
        k4 = f(s_ref + sub_dt * k3)
        s_ref = s_ref + (sub_dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    s_ref[2] = wrap_angle(s_ref[2])

    np.testing.assert_allclose(s_exact, s_ref, atol=1e-10)


@pytest.mark.parametrize(
    "system_type",
    [
        SystemType.SINGLE_INTEGRATOR,
        SystemType.DOUBLE_INTEGRATOR,
        SystemType.UNICYCLE_VELOCITY,
        SystemType.UNICYCLE_ACCELERATION,
    ],
)
def test_lqr_steering_converges_and_obeys_actuator_limits(system_type):
    """All 4 models must converge in free space, respect control limits, and match open-loop rollout."""
    cfg = PlannerConfig.tuned_for(system_type)
    env = Environment(x_range=(0.0, 50.0), y_range=(0.0, 30.0), circle_obstacles=())
    model = create_model(system_type, cfg.lqr)
    cbf = CBFSafetyFilter(env, cfg.cbf)
    steerer = LQRSteerer(model, cbf, cfg.lqr)

    start = model.make_state(5.0, 5.0)
    # Test challenging initial orientation pointing opposite to goal for unicycles
    if system_type == SystemType.UNICYCLE_VELOCITY:
        start[2] = math.pi
    elif system_type == SystemType.UNICYCLE_ACCELERATION:
        start[3] = math.pi

    goal = model.target_state_for_steering(start, (11.0, 9.0))
    res = steerer.steer(start, goal, cbf_check=False)

    assert res.reached
    assert math.hypot(res.final_state[0] - 11.0, res.final_state[1] - 9.0) <= cfg.lqr.goal_pos_tol
    assert np.all(res.controls >= model.u_min - 1e-12)
    assert np.all(res.controls <= model.u_max + 1e-12)

    # Open-loop replay must reproduce states to machine precision
    x = start.copy()
    for k in range(res.num_steps):
        x = model.step(x, res.controls[k], cfg.lqr.dt)
        np.testing.assert_allclose(x, res.states[k + 1], atol=1e-10)

    # Second steering call should see heavy gain-cache reuse
    steerer.reset_cache_stats()
    res2 = steerer.steer(start, goal, cbf_check=False)
    assert res2.reached
    assert steerer.cache_hits > 0
    assert steerer.cache_misses == 0
