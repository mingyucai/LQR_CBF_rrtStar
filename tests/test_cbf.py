"""Mathematical verification tests for CBF / HOCBF Lie derivatives and forward invariance."""

import math
import numpy as np
import pytest

from lqr_cbf_rrt_star.cbf import CBFSafetyFilter
from lqr_cbf_rrt_star.config import CBFConfig, CircleObstacle, LQRConfig, PlannerConfig, SystemType
from lqr_cbf_rrt_star.dynamics import create_model
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.lqr_planner import LQRSteerer


def _h_value(state: np.ndarray, obs: CircleObstacle, margin: float) -> float:
    return (float(state[0]) - obs.x) ** 2 + (float(state[1]) - obs.y) ** 2 - (obs.radius + margin) ** 2


@pytest.mark.parametrize(
    "system_type,state,control",
    [
        (SystemType.SINGLE_INTEGRATOR, np.array([14.0, 11.0]), np.array([-1.5, 0.7])),
        (SystemType.DOUBLE_INTEGRATOR, np.array([14.0, 11.0, -1.2, 0.9]), np.array([0.8, -1.1])),
        (SystemType.UNICYCLE_VELOCITY, np.array([14.0, 11.0, 0.6]), np.array([2.0, -1.2])),
        (SystemType.UNICYCLE_ACCELERATION, np.array([14.0, 11.0, 1.8, 0.6]), np.array([-0.9, 1.4])),
    ],
)
def test_cbf_lie_derivatives_match_finite_differences(system_type, state, control):
    """Numerically verify analytical h, h_dot, and h_ddot in CBFSafetyFilter via central differences.

    This proves exact consistency of state indexing and all Lie derivative terms
    (regression test for old double-integrator index swap and unicycle-acceleration dead code).
    """
    obs = CircleObstacle(10.0, 10.0, 2.0)
    margin = 0.5
    alpha1, alpha2 = 1.7, 2.3
    env = Environment(
        x_range=(0.0, 30.0),
        y_range=(0.0, 30.0),
        circle_obstacles=[obs],
        safety_margin=margin,
    )
    cbf = CBFSafetyFilter(
        env,
        CBFConfig(
            alpha1=alpha1,
            alpha2=alpha2,
            sensing_radius=30.0,
            safety_margin=margin,
            enforce_boundary_cbf=False,
        ),
    )
    model = create_model(system_type, LQRConfig(dt=1e-4))

    eps = 1e-4
    s_plus = model.step(state, control, eps)
    s_minus = model.step(state, control, -eps) if system_type != SystemType.UNICYCLE_ACCELERATION else None

    h0 = _h_value(state, obs, margin)
    h_p1 = _h_value(s_plus, obs, margin)
    s_p2 = model.step(s_plus, control, eps)
    h_p2 = _h_value(s_p2, obs, margin)

    if s_minus is not None:
        h_m1 = _h_value(s_minus, obs, margin)
        h_dot_num = (h_p1 - h_m1) / (2.0 * eps)
        h_ddot_num = (h_p1 - 2.0 * h0 + h_m1) / (eps * eps)
    else:
        # Forward 2nd-order differences for RK4 model with non-negative v
        s_p3 = model.step(s_p2, control, eps)
        h_p3 = _h_value(s_p3, obs, margin)
        h_dot_num = (-3.0 * h0 + 4.0 * h_p1 - h_p2) / (2.0 * eps)
        h_ddot_num = (2.0 * h0 - 5.0 * h_p1 + 4.0 * h_p2 - h_p3) / (eps * eps)

    if system_type == SystemType.SINGLE_INTEGRATOR:
        expected_margin = min(h0, h_dot_num + alpha1 * h0)
    else:
        psi1_num = h_dot_num + alpha1 * h0
        psi2_num = h_ddot_num + (alpha1 + alpha2) * h_dot_num + alpha1 * alpha2 * h0
        expected_margin = min(h0, psi1_num, psi2_num)

    analytical_margin = cbf.min_barrier_margin(state, control, system_type)
    assert analytical_margin == pytest.approx(expected_margin, rel=1e-3, abs=1e-3)


def test_double_integrator_state_index_regression():
    """Ensure CBF uses state[1] as y-position (not vx) for DoubleIntegratorModel."""
    obs = CircleObstacle(10.0, 20.0, 2.0)
    env = Environment(
        x_range=(0.0, 40.0),
        y_range=(0.0, 40.0),
        circle_obstacles=[obs],
        safety_margin=0.0,
    )
    cbf = CBFSafetyFilter(env, CBFConfig(safety_margin=0.0, sensing_radius=40.0))
    model = create_model(SystemType.DOUBLE_INTEGRATOR, LQRConfig())

    # Point inside obstacle at (10, 20) with vx=0, vy=0 MUST be unsafe
    assert not cbf.is_safe(np.array([10.0, 20.0, 0.0, 0.0]), np.zeros(2), model)
    # Point at (10, 5) with vx=20 (previously misread as y=20!) MUST be safe
    assert cbf.is_safe(np.array([10.0, 5.0, 20.0, 0.0]), np.zeros(2), model)


@pytest.mark.parametrize(
    "system_type",
    [
        SystemType.SINGLE_INTEGRATOR,
        SystemType.DOUBLE_INTEGRATOR,
        SystemType.UNICYCLE_VELOCITY,
        SystemType.UNICYCLE_ACCELERATION,
    ],
)
def test_cbf_rejects_head_on_obstacle_collision_and_keeps_prefix_safe(system_type):
    """Steering directly through an obstacle must stop safely before penetrating the safety margin."""
    obs = CircleObstacle(10.0, 10.0, 2.5)
    margin = 0.5
    env = Environment(
        x_range=(0.0, 30.0),
        y_range=(0.0, 30.0),
        circle_obstacles=[obs],
        safety_margin=margin,
    )
    cfg = PlannerConfig.tuned_for(system_type, safety_margin=margin)
    model = create_model(system_type, cfg.lqr)
    cbf = CBFSafetyFilter(env, cfg.cbf)
    steerer = LQRSteerer(model, cbf, cfg.lqr)

    start = model.make_state(4.0, 10.0)
    goal = model.target_state_for_steering(start, (16.0, 10.0))

    res = steerer.steer(start, goal, cbf_check=True, solve_qp=False)
    assert res.cbf_violated
    assert not res.reached
    assert env.is_trajectory_safe(res.states, margin=margin)
    assert env.min_clearance(res.states) >= margin - 1e-9


def test_cbf_qp_fallback_finds_safe_control():
    """SciPy SLSQP CBF-QP fallback must modify unsafe reference control into a safe one."""
    obs = CircleObstacle(10.0, 10.0, 2.0)
    env = Environment(
        x_range=(0.0, 30.0),
        y_range=(0.0, 30.0),
        circle_obstacles=[obs],
        safety_margin=0.5,
    )
    cfg = PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR, safety_margin=0.5)
    model = create_model(SystemType.SINGLE_INTEGRATOR, cfg.lqr)
    cbf = CBFSafetyFilter(env, cfg.cbf)

    # State just left of inflated circle (r_eff = 2.5 -> boundary at x=7.5)
    state = np.array([7.3, 10.0])
    # Reference velocity driving straight into the obstacle (violates CBF: 2*(-2.7)*5 + 2.5*1.04 < 0)
    u_unsafe = np.array([5.0, 0.0])
    assert not cbf.is_safe(state, u_unsafe, model)

    u_safe, feasible = cbf.solve_cbf_qp(state, u_unsafe, model)
    assert feasible and u_safe is not None
    assert cbf.is_safe(state, u_safe, model)
    assert u_safe[0] < u_unsafe[0]

    # Exactly on the inflated safety boundary (h = 0): any positive x-velocity is forbidden
    boundary_state = np.array([7.5, 10.0])
    u_bnd, feasible_bnd = cbf.solve_cbf_qp(boundary_state, u_unsafe, model)
    assert feasible_bnd and u_bnd is not None
    assert cbf.is_safe(boundary_state, u_bnd, model)
    assert u_bnd[0] <= 1e-6
