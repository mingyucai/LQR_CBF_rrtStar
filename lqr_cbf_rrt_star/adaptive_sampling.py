"""Cross-Entropy Method (CEM) adaptive importance sampling with KDE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from sklearn.neighbors import KernelDensity

from lqr_cbf_rrt_star.config import AdaptiveSamplingConfig
from lqr_cbf_rrt_star.env import Environment


@dataclass
class _TrajectoryRecord:
    cost: float
    points_xy: np.ndarray  # shape (K, 2)


class CEMAdaptiveSampler:
    """Importance sampler that fits a Gaussian KDE to elite goal-reaching trajectories.

    Tracks convergence via the normalized discrete KL divergence between consecutive
    proposal distributions over the workspace grid.
    """

    def __init__(
        self,
        env: Environment,
        config: Optional[AdaptiveSamplingConfig] = None,
    ) -> None:
        self.env = env
        self.config = config or AdaptiveSamplingConfig()
        self._pool: List[_TrajectoryRecord] = []
        self._kde: Optional[KernelDensity] = None
        self._prev_grid_probs: Optional[np.ndarray] = None
        self._last_fit_count: int = 0
        self.fit_iterations: int = 0
        self.converged: bool = False
        self.last_kl_divergence: Optional[float] = None

        # Precompute evaluation grid over the workspace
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

        # Keep pool bounded by retaining the lowest-cost trajectories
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

        # Compute normalized discrete distribution on the workspace grid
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

        m = self.env.safety_margin
        x_lo, x_hi = self.env.x_range[0] + m, self.env.x_range[1] - m
        y_lo, y_hi = self.env.y_range[0] + m, self.env.y_range[1] - m

        seed = int(rng.integers(0, 2**31 - 1))
        candidates = self._kde.sample(n_samples=8, random_state=seed)
        for pt in candidates:
            x, y = float(pt[0]), float(pt[1])
            if x_lo <= x <= x_hi and y_lo <= y <= y_hi:
                return (x, y)

        # Fallback: clip first candidate to interior bounds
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
