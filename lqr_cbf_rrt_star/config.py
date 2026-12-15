"""Configuration dataclasses and result containers for LQR-CBF-RRT*."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence, Tuple

import numpy as np


class SystemType(str, Enum):
    """Supported dynamical system models."""

    SINGLE_INTEGRATOR = "single_integrator"
    DOUBLE_INTEGRATOR = "double_integrator"
    UNICYCLE_VELOCITY = "unicycle_velocity"
    UNICYCLE_ACCELERATION = "unicycle_acceleration"


@dataclass(frozen=True)
class CircleObstacle:
    """2D circular obstacle defined by center (x, y) and radius."""

    x: float
    y: float
    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError(f"Obstacle radius must be positive, got {self.radius}")


@dataclass(frozen=True)
class RectangleObstacle:
    """2D axis-aligned rectangular obstacle defined by lower-left (x, y), width, and height."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"Rectangle dimensions must be positive, got ({self.width}, {self.height})"
            )


@dataclass(frozen=True)
class CBFConfig:
    """Control Barrier Function / High-Order CBF parameters.

    For relative-degree-1 systems:
        h_dot(x, u) + alpha1 * h(x) >= 0

    For relative-degree-2 systems (HOCBF):
        psi1(x) = h_dot(x) + alpha1 * h(x) >= 0
        psi2(x, u) = h_ddot(x, u) + (alpha1 + alpha2) * h_dot(x) + alpha1 * alpha2 * h(x) >= 0

    Requiring alpha1 > 0 and alpha2 > 0 guarantees strictly real negative poles
    (-alpha1, -alpha2), preventing underdamped barrier oscillations.
    """

    alpha1: float = 2.5
    alpha2: float = 2.5
    sensing_radius: float = 20.0
    safety_margin: float = 0.5
    enforce_boundary_cbf: bool = True
    check_discrete_safety: bool = True

    def __post_init__(self) -> None:
        if self.alpha1 <= 0 or self.alpha2 <= 0:
            raise ValueError("CBF class-K gains alpha1 and alpha2 must be strictly positive")
        if self.sensing_radius <= 0:
            raise ValueError("sensing_radius must be strictly positive")
        if self.safety_margin < 0:
            raise ValueError("safety_margin must be non-negative")


@dataclass(frozen=True)
class LQRConfig:
    """Discrete-time LQR steering parameters."""

    dt: float = 0.05
    max_time: float = 15.0
    goal_pos_tol: float = 0.15
    goal_vel_tol: float = 0.25
    q_diag: Optional[Tuple[float, ...]] = None
    r_diag: Optional[Tuple[float, ...]] = None
    u_min: Optional[Tuple[float, ...]] = None
    u_max: Optional[Tuple[float, ...]] = None
    control_cost_weight: float = 0.05
    nominal_speed: float = 2.0
    angle_cache_resolution: float = 0.02

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError("dt must be strictly positive")
        if self.max_time <= 0:
            raise ValueError("max_time must be strictly positive")
        if self.goal_pos_tol <= 0:
            raise ValueError("goal_pos_tol must be strictly positive")
        if self.control_cost_weight < 0:
            raise ValueError("control_cost_weight must be non-negative")
        if self.nominal_speed <= 0:
            raise ValueError("nominal_speed must be strictly positive")


@dataclass(frozen=True)
class AdaptiveSamplingConfig:
    """Cross-Entropy Method (CEM) with Kernel Density Estimation (KDE) sampling parameters."""

    enabled: bool = False
    ce_prob: float = 0.5
    elite_quantile: float = 0.25
    min_trajectories: int = 15
    refit_interval: int = 10
    bandwidth: float = 1.8
    kl_threshold: float = 0.05
    grid_resolution: int = 50
    waypoint_spacing: float = 1.5
    goal_extend_prob: float = 0.35
    max_pool_size: int = 200

    def __post_init__(self) -> None:
        if not 0.0 <= self.ce_prob <= 1.0:
            raise ValueError("ce_prob must be in [0, 1]")
        if not 0.0 < self.elite_quantile <= 1.0:
            raise ValueError("elite_quantile must be in (0, 1]")
        if self.min_trajectories < 2:
            raise ValueError("min_trajectories must be at least 2")
        if self.bandwidth <= 0:
            raise ValueError("bandwidth must be strictly positive")


@dataclass(frozen=True)
class PlannerConfig:
    """Top-level LQR-CBF-RRT* planner configuration."""

    system_type: SystemType = SystemType.SINGLE_INTEGRATOR
    step_len: float = 6.0
    goal_radius: float = 6.0
    goal_sample_rate: float = 0.10
    search_radius: float = 45.0
    max_iter: int = 800
    min_edge_length: float = 0.05
    solve_qp: bool = False
    seed: Optional[int] = None
    lqr: LQRConfig = field(default_factory=LQRConfig)
    cbf: CBFConfig = field(default_factory=CBFConfig)
    adaptive_sampling: AdaptiveSamplingConfig = field(default_factory=AdaptiveSamplingConfig)

    @classmethod
    def tuned_for(
        cls,
        system_type: SystemType,
        *,
        max_iter: int = 800,
        adaptive: bool = False,
        solve_qp: bool = False,
        seed: Optional[int] = None,
        step_len: float = 6.0,
        search_radius: float = 45.0,
        safety_margin: float = 0.5,
    ) -> "PlannerConfig":
        """Create a PlannerConfig with empirically tuned LQR, CBF, and sampling parameters."""
        if system_type == SystemType.SINGLE_INTEGRATOR:
            lqr = LQRConfig(
                dt=0.05,
                q_diag=(1.0, 1.0),
                r_diag=(0.05, 0.05),
                u_min=(-5.0, -5.0),
                u_max=(5.0, 5.0),
                goal_pos_tol=0.15,
            )
            cbf = CBFConfig(alpha1=2.5, alpha2=2.5, safety_margin=safety_margin)
        elif system_type == SystemType.DOUBLE_INTEGRATOR:
            lqr = LQRConfig(
                dt=0.08,
                q_diag=(1.5, 1.5, 0.8, 0.8),
                r_diag=(0.10, 0.10),
                u_min=(-5.0, -5.0),
                u_max=(5.0, 5.0),
                goal_pos_tol=0.20,
                goal_vel_tol=0.35,
            )
            cbf = CBFConfig(alpha1=3.0, alpha2=3.0, safety_margin=safety_margin)
        elif system_type == SystemType.UNICYCLE_VELOCITY:
            lqr = LQRConfig(
                dt=0.08,
                q_diag=(1.5, 1.5, 1.0),
                r_diag=(0.15, 0.10),
                u_min=(0.0, -2.2),
                u_max=(2.5, 2.2),
                goal_pos_tol=0.25,
                nominal_speed=1.5,
            )
            cbf = CBFConfig(alpha1=4.0, alpha2=4.0, safety_margin=safety_margin)
        elif system_type == SystemType.UNICYCLE_ACCELERATION:
            lqr = LQRConfig(
                dt=0.08,
                q_diag=(1.5, 1.5, 0.5, 0.6),
                r_diag=(0.15, 0.15),
                u_min=(-3.5, -2.5),
                u_max=(3.5, 2.5),
                goal_pos_tol=0.25,
                goal_vel_tol=0.40,
                nominal_speed=1.8,
            )
            cbf = CBFConfig(alpha1=2.5, alpha2=2.5, safety_margin=safety_margin)
        else:
            raise ValueError(f"Unsupported system type: {system_type}")

        return cls(
            system_type=system_type,
            step_len=step_len,
            goal_radius=6.0,
            goal_sample_rate=0.10,
            search_radius=search_radius,
            max_iter=max_iter,
            solve_qp=solve_qp,
            seed=seed,
            lqr=lqr,
            cbf=cbf,
            adaptive_sampling=AdaptiveSamplingConfig(enabled=adaptive),
        )

    def __post_init__(self) -> None:
        if self.step_len <= 0:
            raise ValueError("step_len must be strictly positive")
        if self.goal_radius <= 0:
            raise ValueError("goal_radius must be strictly positive")
        if not 0.0 <= self.goal_sample_rate <= 1.0:
            raise ValueError("goal_sample_rate must be in [0, 1]")
        if self.search_radius <= 0:
            raise ValueError("search_radius must be strictly positive")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be strictly positive")


@dataclass
class SteerResult:
    """Result of a single LQR-CBF steering call between two states."""

    states: np.ndarray  # shape (T+1, state_dim)
    controls: np.ndarray  # shape (T, control_dim)
    reached: bool
    path_length: float
    control_cost: float
    total_cost: float
    cbf_violated: bool

    @property
    def num_steps(self) -> int:
        return int(self.controls.shape[0])

    @property
    def final_state(self) -> np.ndarray:
        return self.states[-1]


@dataclass
class PlanningSnapshot:
    """Immutable telemetry snapshot emitted periodically during planning."""

    iteration: int
    max_iter: int
    tree_size: int
    elapsed_seconds: float
    edge_segments: np.ndarray  # shape (E, 2, 2): line segments for fast rendering
    edge_costs: np.ndarray  # shape (E,): target node cost for optional color-coding
    best_trajectory: Optional[np.ndarray]  # shape (M, state_dim) if goal connected
    best_waypoints: Optional[np.ndarray]
    best_path_length: float
    best_cost: float
    cost_history: Tuple[Tuple[int, float, float], ...]  # (iter, path_length, cost)
    gain_cache_hits: int
    gain_cache_misses: int
    goal_trajectories_found: int
    kde_grid: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None


@dataclass
class PlanResult:
    """Result returned by LQRCBFRRTStar.plan()."""

    success: bool
    waypoints: np.ndarray  # shape (K, state_dim)
    trajectory: np.ndarray  # shape (M, state_dim) continuous state trajectory
    controls: np.ndarray  # shape (M-1, control_dim) open-loop control sequence
    path_length: float
    total_cost: float
    iterations: int
    tree_size: int
    elapsed_seconds: float
    gain_cache_hits: int
    gain_cache_misses: int
    goal_trajectories_found: int = 0
    cost_history: Tuple[Tuple[int, float, float], ...] = ()
