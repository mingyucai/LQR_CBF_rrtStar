"""Unit tests for CEM-KDE adaptive importance sampling."""

import numpy as np
import pytest

from lqr_cbf_rrt_star.adaptive_sampling import CEMAdaptiveSampler
from lqr_cbf_rrt_star.config import AdaptiveSamplingConfig
from lqr_cbf_rrt_star.env import Environment


def test_kl_divergence_properties():
    p = np.array([0.2, 0.5, 0.3])
    q = np.array([0.1, 0.6, 0.3])
    assert CEMAdaptiveSampler.compute_kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert CEMAdaptiveSampler.compute_kl_divergence(p, q) > 0.0
    # Zero entries must not produce NaN or Inf
    p_zeros = np.array([0.0, 1.0, 0.0])
    q_zeros = np.array([0.5, 0.5, 0.0])
    kl = CEMAdaptiveSampler.compute_kl_divergence(p_zeros, q_zeros)
    assert np.isfinite(kl) and kl >= 0.0


def test_cem_sampler_fits_concentrates_and_converges():
    env = Environment.default(safety_margin=0.5)
    cfg = AdaptiveSamplingConfig(
        enabled=True,
        min_trajectories=6,
        refit_interval=4,
        elite_quantile=0.5,
        bandwidth=1.5,
        kl_threshold=0.05,
        waypoint_spacing=2.0,
    )
    sampler = CEMAdaptiveSampler(env, cfg)
    assert not sampler.is_ready

    # Add elite trajectories concentrated along the corridor y = 20, plus worse ones along y = 5
    xs = np.linspace(2.0, 30.0, 20)
    rng = np.random.default_rng(7)
    for i in range(16):
        if i % 2 == 0:
            traj = np.column_stack([xs, np.full_like(xs, 20.0) + rng.normal(0, 0.2, size=xs.size)])
            sampler.add_trajectory(cost=30.0 + 0.1 * i, traj_xy=traj)
        else:
            traj = np.column_stack([xs, np.full_like(xs, 5.0) + rng.normal(0, 0.2, size=xs.size)])
            sampler.add_trajectory(cost=80.0 + 0.1 * i, traj_xy=traj)

    assert sampler.is_ready
    assert sampler.fit_iterations >= 2
    assert sampler.last_kl_divergence is not None and sampler.last_kl_divergence >= 0.0

    # Samples must stay strictly inside workspace bounds and concentrate near the elite y=20 corridor
    samples = np.array([sampler.sample(rng) for _ in range(100)])
    m = env.safety_margin
    assert np.all((samples[:, 0] >= env.x_range[0] + m) & (samples[:, 0] <= env.x_range[1] - m))
    assert np.all((samples[:, 1] >= env.y_range[0] + m) & (samples[:, 1] <= env.y_range[1] - m))
    assert float(np.mean(samples[:, 1])) > 16.0

    # Grid density must sum to 1
    grid = sampler.evaluate_grid_density()
    assert grid is not None
    _, _, density = grid
    assert float(np.sum(density)) == pytest.approx(1.0, abs=1e-6)
