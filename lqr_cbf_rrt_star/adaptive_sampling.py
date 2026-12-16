"""Sampling strategies: UniformGoalBiasedSampler and CEM-KDE adaptive importance sampling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from sklearn.neighbors import KernelDensity

from lqr_cbf_rrt_star.config import AdaptiveSamplingConfig
from lqr_cbf_rrt_star.env import Environment


class SamplingStrategy(ABC):
    """Strategy interface for generating 2D sample targets in RRT*."""

    @abstractmethod
    def sample_point(self, rng: np.random.Generator) -> Tuple[float, float, bool]:
        """Return ``(x, y, is_goal)`` target sample."""

    def should_extend_to_goal(self, dist_to_goal: float, goal_radius: float, rng: np.random.Generator) -> bool:
        """Whether the planner should attempt an extra goal extension for this node."""
        return False

    def add_trajectory(self, cost: float, traj_xy: np.ndarray) -> None:
        """Notify strategy when a safe goal-reaching trajectory is found (no-op by default)."""

    def evaluate_grid_density(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Optional ``(xx, yy, density)`` grid for visualization."""
        return None

    @property
    def is_ready(self) -> bool:
        return False


class UniformGoalBiasedSampler(SamplingStrategy):
    """Standard uniform workspace sampler with goal-bias probability."""

    def __init__(
        self,
        env: Environment,
        goal_xy: Tuple[float, float],
        goal_sample_rate: float = 0.10,
        safety_margin: Optional[float] = None,
    ) -> None:
        self.env = env
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.goal_sample_rate = float(goal_sample_rate)
        self.margin = env.safety_margin if safety_margin is None else float(safety_margin)

    def sample_point(self, rng: np.random.Generator) -> Tuple[float, float, bool]:
        if rng.random() < self.goal_sample_rate:
            return self.goal_xy[0], self.goal_xy[1], True
        x = float(rng.uniform(self.env.x_range[0] + self.margin, self.env.x_range[1] - self.margin))
        y = float(rng.uniform(self.env.y_range[0] + self.margin, self.env.y_range[1] - self.margin))
        return x, y, False


@dataclass
class _TrajectoryRecord:
    cost: float
    points_xy: np.ndarray  # shape (K, 2)


class CEMAdaptiveSampler(SamplingStrategy):
    """Cross-Entropy Method (CEM) importance sampler using a Gaussian KDE over elite paths.

    Composes a ``UniformGoalBiasedSampler`` fallback for exploration and goal bias while
    drawing exploitation samples from the fitted KDE with probability ``config.ce_prob``.
    """

    def __init__(
        self,
        env: Environment,
        config: Optional[AdaptiveSamplingConfig] = None,
        goal_xy: Tuple[float, float] = (0.0, 0.0),
        goal_sample_rate: float = 0.10,
        safety_margin: Optional[float] = None,
    ) -> None:
        self.env = env
        self.config = config or AdaptiveSamplingConfig()
        self.margin = env.safety_margin if safety_margin is None else float(safety_margin)
        self._fallback = UniformGoalBiasedSampler(
            env=env,
            goal_xy=goal_xy,
            goal_sample_rate=goal_sample_rate,
            safety_margin=self.margin,
        )
        self._pool: List[_TrajectoryRecord] = []
        self._kde: Optional[KernelDensity] = None
        self._prev_grid_probs: Optional[np.ndarray] = None
        self._last_fit_count: int = 0
        self.fit_iterations: int = 0
        self.converged: bool = False
        self.last_kl_divergence: Optional[float] = None

        n_grid = self.config.grid_resolution
        xg = np.linspace(env.x_range[0], env.x_range[1], n_grid)
        yg = np.linspace(env.y_range[0], env.y_range[1], n_grid)
        xx, yy = np.meshgrid(xg, yg)
        self._grid_xx = xx
        self._grid_yy = yy
        self._grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    @property
    def is_ready(self) -> bool:
        """True once a KDE proposal distribution has been fitted."""
        return self._kde is not None

    @property
    def pool_size(self) -> int:
        return len(self._pool)

    def should_extend_to_goal(
        self, dist_to_goal: float, goal_radius: float, rng: np.random.Generator
    ) -> bool:
        if not self.config.enabled:
            return False
        if dist_to_goal <= goal_radius:
            return True
        return bool(rng.random() <= self.config.goal_extend_prob)

    def sample_point(self, rng: np.random.Generator) -> Tuple[float, float, bool]:
        if rng.random() < self._fallback.goal_sample_rate:
            return self._fallback.goal_xy[0], self._fallback.goal_xy[1], True

        if self.config.enabled and self.is_ready and rng.random() < self.config.ce_prob:
            pt = self.sample(rng)
            if pt is not None:
                return pt[0], pt[1], False

        x = float(rng.uniform(self.env.x_range[0] + self.margin, self.env.x_range[1] - self.margin))
        y = float(rng.uniform(self.env.y_range[0] + self.margin, self.env.y_range[1] - self.margin))
        return x, y, False

    def _subsample_trajectory(self, traj_xy: np.ndarray) -> np.ndarray:
        """Subsample 2D trajectory points spaced by at least waypoint_spacing."""
        if traj_xy.shape[0] <= 2:
            return traj_xy.copy()
        spacing_sq = self.config.waypoint_spacing ** 2
        selected = [traj_xy[0]]
        last = traj_xy[0]
        for pt in traj_xy[1:-1]:
            dx = float(pt[0] - last[0])
            dy = float(pt[1] - last[1])
            if dx * dx + dy * dy >= spacing_sq:
                selected.append(pt)
                last = pt
        selected.append(traj_xy[-1])
        return np.asarray(selected, dtype=np.float64)

    def add_trajectory(self, cost: float, traj_xy: np.ndarray) -> None:
        """Record a safe goal-reaching trajectory and refit KDE if due."""
        if not self.config.enabled or traj_xy.shape[0] < 2:
            return

        subsampled = self._subsample_trajectory(np.asarray(traj_xy[:, :2], dtype=np.float64))
        self._pool.append(_TrajectoryRecord(cost=float(cost), points_xy=subsampled))

        if len(self._pool) > self.config.max_pool_size:
            self._pool.sort(key=lambda r: r.cost)
            self._pool = self._pool[: self.config.max_pool_size]

        should_fit = (
            not self.converged
            and len(self._pool) >= self.config.min_trajectories
            and (
                self._kde is None
                or (len(self._pool) - self._last_fit_count) >= self.config.refit_interval
            )
        )
        if should_fit:
            self._refit_kde()

    def _refit_kde(self) -> None:
        """Fit a Gaussian KDE to the elite quantile of stored trajectories."""
        costs = np.array([r.cost for r in self._pool], dtype=np.float64)
        q_threshold = float(np.quantile(costs, self.config.elite_quantile))
        elites = [r for r in self._pool if r.cost <= q_threshold]
        if len(elites) < 2:
            order = np.argsort(costs)
            elites = [self._pool[int(i)] for i in order[: min(2, len(self._pool))]]

        elite_points = np.vstack([r.points_xy for r in elites])
        if elite_points.shape[0] < 2:
            return

        kde = KernelDensity(kernel="gaussian", bandwidth=self.config.bandwidth)
        kde.fit(elite_points)
        self._kde = kde
        self._last_fit_count = len(self._pool)
        self.fit_iterations += 1

        log_probs = kde.score_samples(self._grid_points)
        log_probs = log_probs - float(np.max(log_probs))
        probs = np.exp(log_probs)
        probs = np.clip(probs, 1e-12, None)
        probs = probs / float(np.sum(probs))

        if self._prev_grid_probs is not None:
            kl = self.compute_kl_divergence(self._prev_grid_probs, probs)
            self.last_kl_divergence = kl
            if kl < self.config.kl_threshold:
                self.converged = True

        self._prev_grid_probs = probs

    @staticmethod
    def compute_kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """Compute non-negative KL divergence D_KL(p || q) in bits with safe smoothing."""
        eps = 1e-12
        p_safe = np.clip(np.asarray(p, dtype=np.float64), eps, None)
        q_safe = np.clip(np.asarray(q, dtype=np.float64), eps, None)
        p_safe = p_safe / float(np.sum(p_safe))
        q_safe = q_safe / float(np.sum(q_safe))
        kl = float(np.sum(p_safe * np.log2(p_safe / q_safe)))
        return max(0.0, kl)

    def sample(self, rng: np.random.Generator) -> Optional[Tuple[float, float]]:
        """Draw an in-bounds (x, y) sample from the fitted KDE proposal distribution."""
        if self._kde is None:
            return None

        m = self.margin
        x_lo, x_hi = self.env.x_range[0] + m, self.env.x_range[1] - m
        y_lo, y_hi = self.env.y_range[0] + m, self.env.y_range[1] - m

        seed = int(rng.integers(0, 2**31 - 1))
        candidates = self._kde.sample(n_samples=8, random_state=seed)
        for pt in candidates:
            x, y = float(pt[0]), float(pt[1])
            if x_lo <= x <= x_hi and y_lo <= y <= y_hi:
                return (x, y)

        x = float(np.clip(candidates[0, 0], x_lo, x_hi))
        y = float(np.clip(candidates[0, 1], y_lo, y_hi))
        return (x, y)

    def evaluate_grid_density(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return (xx, yy, density_2d) for plotting the current KDE distribution."""
        if self._kde is None or self._prev_grid_probs is None:
            return None
        return (
            self._grid_xx,
            self._grid_yy,
            self._prev_grid_probs.reshape(self._grid_xx.shape),
        )
