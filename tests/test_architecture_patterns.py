"""Tests verifying Factory/Registry extensibility, Strategy swapping, and Dependency Injection."""

import numpy as np
import pytest

from lqr_cbf_rrt_star import (
    CEMAdaptiveSampler,
    DynamicalModel,
    Environment,
    LQRCBFRRTStar,
    LQRConfig,
    ModelPreset,
    ModelRegistry,
    NoOpSafetyFilter,
    PlannerConfig,
    PlannerFactory,
    QPFreeCBFFilter,
    SLSQPCBFQPFilter,
    SamplingStrategy,
    SystemType,
    UniformGoalBiasedSampler,
)


def test_planner_factory_wires_matched_strategies():
    cfg_uniform = PlannerConfig.tuned_for(
        SystemType.SINGLE_INTEGRATOR, adaptive=False, solve_qp=False, max_iter=50
    )
    p1 = PlannerFactory.create_planner((2.0, 2.0), (10.0, 10.0), config=cfg_uniform)
    assert isinstance(p1.sampler, UniformGoalBiasedSampler)
    assert isinstance(p1.steerer.safety_strategy, QPFreeCBFFilter)

    cfg_adaptive_qp = PlannerConfig.tuned_for(
        SystemType.DOUBLE_INTEGRATOR, adaptive=True, solve_qp=True, max_iter=50
    )
    p2 = PlannerFactory.create_planner((2.0, 2.0), (10.0, 10.0), config=cfg_adaptive_qp)
    assert isinstance(p2.sampler, CEMAdaptiveSampler)
    assert isinstance(p2.steerer.safety_strategy, SLSQPCBFQPFilter)


def test_dependency_injection_custom_sampler_strategy():
    """Verify a custom SamplingStrategy can be injected without modifying LQRCBFRRTStar."""

    class StraightLineCorridorSampler(SamplingStrategy):
        def __init__(self, goal_xy):
            self.goal_xy = goal_xy
            self.calls = 0

        def sample_point(self, rng):
            self.calls += 1
            if self.calls % 3 == 0:
                return self.goal_xy[0], self.goal_xy[1], True
            t = float(rng.uniform(0.0, 1.0))
            return 2.0 + t * (self.goal_xy[0] - 2.0), 2.0 + t * (self.goal_xy[1] - 2.0), False

    env = Environment(x_range=(0.0, 20.0), y_range=(0.0, 20.0), circle_obstacles=())
    cfg = PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR, max_iter=30, seed=0)
    custom_sampler = StraightLineCorridorSampler((15.0, 15.0))

    planner = LQRCBFRRTStar(
        (2.0, 2.0), (15.0, 15.0), env=env, config=cfg, sampler=custom_sampler
    )
    res = planner.plan()
    assert res.success
    assert custom_sampler.calls == 30


def test_open_closed_custom_model_registration():
    """Registering a brand-new DynamicalModel via ModelRegistry automatically works with
    LQR, unified CBF/HOCBF, PlannerFactory, and LQRCBFRRTStar with ZERO edits to core files.
    """
    custom_key = "viscous_double_integrator_test"

    @ModelRegistry.register(custom_key)
    class ViscousDoubleIntegrator(DynamicalModel):
        """2D double integrator with linear viscous drag: p_dot = v, v_dot = -c*v + u."""

        system_type = SystemType.DOUBLE_INTEGRATOR
        state_dim = 4
        control_dim = 2
        relative_degree = 2
        control_labels = ("ax [m/s²]", "ay [m/s²]")
        drag: float = 0.35

        @property
        def default_q_diag(self):
            return (1.5, 1.5, 0.8, 0.8)

        @property
        def default_r_diag(self):
            return (0.10, 0.10)

        @property
        def default_u_min(self):
            return (-5.0, -5.0)

        @property
        def default_u_max(self):
            return (5.0, 5.0)

        @classmethod
        def default_preset(cls):
            return ModelPreset(
                lqr=LQRConfig(dt=0.08, goal_pos_tol=0.25, goal_vel_tol=0.40),
                alpha1=3.0,
                alpha2=3.0,
            )

        def _gain_cache_key(self, state, dt):
            return ("viscous_di", round(dt, 8))

        def _linearized_matrices(self, state, dt):
            damp = 1.0 - self.drag * dt
            A = np.array(
                [
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, damp, 0.0],
                    [0.0, 0.0, 0.0, damp],
                ],
                dtype=np.float64,
            )
            B = np.array(
                [
                    [0.5 * dt * dt, 0.0],
                    [0.0, 0.5 * dt * dt],
                    [dt, 0.0],
                    [0.0, dt],
                ],
                dtype=np.float64,
            )
            return A, B

        def planar_kinematics(self, state, control):
            vx, vy = float(state[2]), float(state[3])
            ax = float(control[0]) - self.drag * vx
            ay = float(control[1]) - self.drag * vy
            return (vx, vy), (ax, ay)

        def step(self, state, control, dt):
            u = self.clip_control(control)
            A, B = self._linearized_matrices(state, dt)
            return A @ state + B @ u

        def make_state(self, x, y, reference=None):
            return np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)

    try:
        assert custom_key in ModelRegistry.registered_types()
        cfg = PlannerConfig.tuned_for(custom_key, max_iter=200, seed=42)
        env = Environment.default(safety_margin=0.5)
        planner = PlannerFactory.create_planner((2.0, 2.0), (18.0, 10.0), config=cfg, env=env)
        assert isinstance(planner.model, ViscousDoubleIntegrator)
        res = planner.plan()
        assert res.success
        assert env.is_trajectory_safe(res.trajectory, margin=0.5)
    finally:
        ModelRegistry._registry.pop(custom_key, None)


def test_noop_safety_filter_allows_unconstrained_steering():
    env = Environment.default(safety_margin=0.5)
    cfg = PlannerConfig.tuned_for(SystemType.SINGLE_INTEGRATOR)
    model = ModelRegistry.create(SystemType.SINGLE_INTEGRATOR, cfg.lqr)
    noop = NoOpSafetyFilter()
    u_ref = np.array([1.0, 0.0])
    u_out, x_next, ok = noop.filter_step(np.array([7.0, 12.0]), u_ref, model, 0.05)
    assert ok and u_out is u_ref and x_next is not None
