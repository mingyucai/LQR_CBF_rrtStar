"""Dynamical system models and discrete-time LQR gain synthesis with caching."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Dict, Hashable, Optional, Tuple

import numpy as np
import scipy.linalg

from lqr_cbf_rrt_star.config import LQRConfig, SystemType


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to the half-open interval [-pi, pi)."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def solve_dlqr(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    """Solve infinite-horizon discrete-time LQR via the discrete algebraic Riccati equation.

    For x[k+1] = A x[k] + B u[k] minimizing sum_k (x[k]^T Q x[k] + u[k]^T R u[k]),
    returns the negative feedback gain K such that u[k] = K @ x[k] is optimal and stabilizing.
    """
    P = scipy.linalg.solve_discrete_are(A, B, Q, R)
    K_pos = np.linalg.solve(B.T @ P @ B + R, B.T @ P @ A)
    return -K_pos


class DynamicalModel(ABC):
    """Abstract base class for robot dynamical models used in LQR-CBF-RRT*."""

    system_type: SystemType
    state_dim: int
    control_dim: int

    def __init__(self, lqr_config: LQRConfig) -> None:
        self.lqr_config = lqr_config
        q_diag = lqr_config.q_diag or self.default_q_diag
        r_diag = lqr_config.r_diag or self.default_r_diag
        u_min = lqr_config.u_min or self.default_u_min
        u_max = lqr_config.u_max or self.default_u_max

        if len(q_diag) != self.state_dim:
            raise ValueError(
                f"Expected q_diag length {self.state_dim} for {self.system_type.value}, got {len(q_diag)}"
            )
        if len(r_diag) != self.control_dim:
            raise ValueError(
                f"Expected r_diag length {self.control_dim} for {self.system_type.value}, got {len(r_diag)}"
            )
        if len(u_min) != self.control_dim or len(u_max) != self.control_dim:
            raise ValueError(
                f"Expected control bounds length {self.control_dim} for {self.system_type.value}"
            )

        self.Q = np.diag(np.asarray(q_diag, dtype=np.float64))
        self.R = np.diag(np.asarray(r_diag, dtype=np.float64))
        self.u_min = np.asarray(u_min, dtype=np.float64)
        self.u_max = np.asarray(u_max, dtype=np.float64)

    @property
    @abstractmethod
    def default_q_diag(self) -> Tuple[float, ...]:
        """Default diagonal entries of state cost matrix Q."""

    @property
    @abstractmethod
    def default_r_diag(self) -> Tuple[float, ...]:
        """Default diagonal entries of control cost matrix R."""

    @property
    @abstractmethod
    def default_u_min(self) -> Tuple[float, ...]:
        """Default lower actuator limits."""

    @property
    @abstractmethod
    def default_u_max(self) -> Tuple[float, ...]:
        """Default upper actuator limits."""

    def clip_control(self, u: np.ndarray) -> np.ndarray:
        """Apply actuator saturation limits consistently."""
        return np.clip(np.asarray(u, dtype=np.float64), self.u_min, self.u_max)

    @abstractmethod
    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """Propagate state forward by one time step dt under constant control."""

    @abstractmethod
    def compute_control(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        dt: float,
        gain_cache: Dict[Hashable, np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        """Compute saturated LQR feedback control u(state, goal_state).

        Returns:
            (control, cache_hit): Saturated control vector and whether gain was fetched from cache.
        """

    def state_error(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        """Compute error vector (state - goal_state) with angular wrapping if applicable."""
        return state - goal_state

    def is_goal_reached(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        pos_tol: float,
        vel_tol: float,
    ) -> bool:
        """Check whether state has converged within tolerances of goal_state."""
        pos_err = math.hypot(
            float(state[0] - goal_state[0]), float(state[1] - goal_state[1])
        )
        return pos_err <= pos_tol

    @abstractmethod
    def make_state(
        self,
        x: float,
        y: float,
        reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Construct a full state vector at position (x, y)."""

    def target_state_for_steering(
        self,
        start_state: np.ndarray,
        target_xy: Tuple[float, float],
        exact_goal_state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Construct the steering goal state given start state and target position."""
        if exact_goal_state is not None:
            return exact_goal_state.copy()
        return self.make_state(target_xy[0], target_xy[1], reference=start_state)


class SingleIntegratorModel(DynamicalModel):
    """2D single integrator: state = [x, y], control = [vx, vy]."""

    system_type = SystemType.SINGLE_INTEGRATOR
    state_dim = 2
    control_dim = 2

    @property
    def default_q_diag(self) -> Tuple[float, ...]:
        return (1.0, 1.0)

    @property
    def default_r_diag(self) -> Tuple[float, ...]:
        return (0.05, 0.05)

    @property
    def default_u_min(self) -> Tuple[float, ...]:
        return (-5.0, -5.0)

    @property
    def default_u_max(self) -> Tuple[float, ...]:
        return (5.0, 5.0)

    def get_discrete_matrices(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        A = np.eye(2, dtype=np.float64)
        B = dt * np.eye(2, dtype=np.float64)
        return A, B

    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        u = self.clip_control(control)
        return np.array([state[0] + dt * u[0], state[1] + dt * u[1]], dtype=np.float64)

    def compute_control(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        dt: float,
        gain_cache: Dict[Hashable, np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        key = ("single_integrator", round(dt, 8))
        if key in gain_cache:
            K = gain_cache[key]
            hit = True
        else:
            A, B = self.get_discrete_matrices(dt)
            K = solve_dlqr(A, B, self.Q, self.R)
            gain_cache[key] = K
            hit = False

        err = self.state_error(state, goal_state)
        u = self.clip_control(K @ err)
        return u, hit

    def make_state(
        self,
        x: float,
        y: float,
        reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.array([float(x), float(y)], dtype=np.float64)


class DoubleIntegratorModel(DynamicalModel):
    """2D double integrator: state = [x, y, vx, vy], control = [ax, ay].

    Uses exact zero-order-hold (ZOH) discretization:
        p_{k+1} = p_k + v_k * dt + 0.5 * a_k * dt^2
        v_{k+1} = v_k + a_k * dt
    """

    system_type = SystemType.DOUBLE_INTEGRATOR
    state_dim = 4
    control_dim = 2

    @property
    def default_q_diag(self) -> Tuple[float, ...]:
        return (1.5, 1.5, 0.8, 0.8)

    @property
    def default_r_diag(self) -> Tuple[float, ...]:
        return (0.10, 0.10)

    @property
    def default_u_min(self) -> Tuple[float, ...]:
        return (-5.0, -5.0)

    @property
    def default_u_max(self) -> Tuple[float, ...]:
        return (5.0, 5.0)

    def get_discrete_matrices(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        A = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        half_dt2 = 0.5 * dt * dt
        B = np.array(
            [
                [half_dt2, 0.0],
                [0.0, half_dt2],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        return A, B

    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        u = self.clip_control(control)
        half_dt2 = 0.5 * dt * dt
        return np.array(
            [
                state[0] + state[2] * dt + half_dt2 * u[0],
                state[1] + state[3] * dt + half_dt2 * u[1],
                state[2] + dt * u[0],
                state[3] + dt * u[1],
            ],
            dtype=np.float64,
        )

    def compute_control(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        dt: float,
        gain_cache: Dict[Hashable, np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        key = ("double_integrator", round(dt, 8))
        if key in gain_cache:
            K = gain_cache[key]
            hit = True
        else:
            A, B = self.get_discrete_matrices(dt)
            K = solve_dlqr(A, B, self.Q, self.R)
            gain_cache[key] = K
            hit = False

        err = self.state_error(state, goal_state)
        u = self.clip_control(K @ err)
        return u, hit

    def is_goal_reached(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        pos_tol: float,
        vel_tol: float,
    ) -> bool:
        pos_err = math.hypot(
            float(state[0] - goal_state[0]), float(state[1] - goal_state[1])
        )
        vel_err = math.hypot(
            float(state[2] - goal_state[2]), float(state[3] - goal_state[3])
        )
        return pos_err <= pos_tol and vel_err <= vel_tol

    def make_state(
        self,
        x: float,
        y: float,
        reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)


class UnicycleVelocityModel(DynamicalModel):
    """Nonlinear kinematic unicycle: state = [x, y, theta], control = [v, omega].

    Continuous dynamics:
        x_dot = v * cos(theta)
        y_dot = v * sin(theta)
        theta_dot = omega
    """

    system_type = SystemType.UNICYCLE_VELOCITY
    state_dim = 3
    control_dim = 2

    @property
    def default_q_diag(self) -> Tuple[float, ...]:
        return (1.5, 1.5, 1.0)

    @property
    def default_r_diag(self) -> Tuple[float, ...]:
        return (0.15, 0.10)

    @property
    def default_u_min(self) -> Tuple[float, ...]:
        return (0.0, -2.2)

    @property
    def default_u_max(self) -> Tuple[float, ...]:
        return (2.5, 2.2)

    def get_linearized_matrices(
        self, theta: float, v_nom: float, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact second-order discrete linearization around heading theta and speed v_nom."""
        c = math.cos(theta)
        s = math.sin(theta)
        A = np.array(
            [
                [1.0, 0.0, -v_nom * dt * s],
                [0.0, 1.0, v_nom * dt * c],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        half_v_dt2 = 0.5 * v_nom * dt * dt
        B = np.array(
            [
                [dt * c, -half_v_dt2 * s],
                [dt * s, half_v_dt2 * c],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        return A, B

    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """Exact analytical arc integration for piecewise-constant (v, omega)."""
        u = self.clip_control(control)
        v, omega = float(u[0]), float(u[1])
        x, y, theta = float(state[0]), float(state[1]), float(state[2])

        if abs(omega) < 1e-7:
            mid = theta + 0.5 * omega * dt
            x_next = x + v * dt * math.cos(mid)
            y_next = y + v * dt * math.sin(mid)
        else:
            theta_end = theta + omega * dt
            x_next = x + (v / omega) * (math.sin(theta_end) - math.sin(theta))
            y_next = y + (v / omega) * (-math.cos(theta_end) + math.cos(theta))
        theta_next = wrap_angle(theta + omega * dt)
        return np.array([x_next, y_next, theta_next], dtype=np.float64)

    def state_error(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        return np.array(
            [
                state[0] - goal_state[0],
                state[1] - goal_state[1],
                wrap_angle(float(state[2] - goal_state[2])),
            ],
            dtype=np.float64,
        )

    def compute_control(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        dt: float,
        gain_cache: Dict[Hashable, np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        theta = float(state[2])
        res = self.lqr_config.angle_cache_resolution
        bucket = int(round(theta / res))
        theta_q = wrap_angle(bucket * res)
        v_nom = self.lqr_config.nominal_speed

        key = ("unicycle_vel", bucket, round(dt, 8))
        if key in gain_cache:
            K = gain_cache[key]
            hit = True
        else:
            A, B = self.get_linearized_matrices(theta_q, v_nom, dt)
            K = solve_dlqr(A, B, self.Q, self.R)
            gain_cache[key] = K
            hit = False

        err = self.state_error(state, goal_state)
        u = self.clip_control(K @ err)
        return u, hit

    def make_state(
        self,
        x: float,
        y: float,
        reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if reference is not None:
            dx = float(x) - float(reference[0])
            dy = float(y) - float(reference[1])
            theta = math.atan2(dy, dx) if (dx * dx + dy * dy) > 1e-12 else float(reference[2])
        else:
            theta = 0.0
        return np.array([float(x), float(y), wrap_angle(theta)], dtype=np.float64)

    def target_state_for_steering(
        self,
        start_state: np.ndarray,
        target_xy: Tuple[float, float],
        exact_goal_state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if exact_goal_state is not None:
            return exact_goal_state.copy()
        return self.make_state(target_xy[0], target_xy[1], reference=start_state)


class UnicycleAccelerationModel(DynamicalModel):
    """Nonlinear dynamic unicycle: state = [x, y, v, theta], control = [a, omega].

    Continuous dynamics:
        x_dot = v * cos(theta)
        y_dot = v * sin(theta)
        v_dot = a
        theta_dot = omega
    """

    system_type = SystemType.UNICYCLE_ACCELERATION
    state_dim = 4
    control_dim = 2
    v_min: float = 0.0
    v_max: float = 4.0

    @property
    def default_q_diag(self) -> Tuple[float, ...]:
        return (1.5, 1.5, 0.5, 0.6)

    @property
    def default_r_diag(self) -> Tuple[float, ...]:
        return (0.15, 0.15)

    @property
    def default_u_min(self) -> Tuple[float, ...]:
        return (-3.5, -2.5)

    @property
    def default_u_max(self) -> Tuple[float, ...]:
        return (3.5, 2.5)

    def get_linearized_matrices(
        self, theta: float, v_nom: float, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Second-order ZOH discretization of the linearized dynamic unicycle."""
        c = math.cos(theta)
        s = math.sin(theta)
        A = np.array(
            [
                [1.0, 0.0, dt * c, -v_nom * dt * s],
                [0.0, 1.0, dt * s, v_nom * dt * c],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        half_dt2 = 0.5 * dt * dt
        B = np.array(
            [
                [half_dt2 * c, -v_nom * half_dt2 * s],
                [half_dt2 * s, v_nom * half_dt2 * c],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        return A, B

    @staticmethod
    def _ode(state: np.ndarray, a: float, omega: float) -> np.ndarray:
        v = float(state[2])
        theta = float(state[3])
        return np.array(
            [v * math.cos(theta), v * math.sin(theta), a, omega], dtype=np.float64
        )

    def effective_control(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """Clip control to actuator bounds and respect velocity saturation [v_min, v_max]."""
        u = self.clip_control(control)
        v = float(state[2])
        a_min_v = (self.v_min - v) / dt
        a_max_v = (self.v_max - v) / dt
        u[0] = float(np.clip(u[0], a_min_v, a_max_v))
        return u

    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """4th-order Runge-Kutta integration of nonlinear dynamic unicycle."""
        u = self.effective_control(state, control, dt)
        a, omega = float(u[0]), float(u[1])

        k1 = self._ode(state, a, omega)
        k2 = self._ode(state + 0.5 * dt * k1, a, omega)
        k3 = self._ode(state + 0.5 * dt * k2, a, omega)
        k4 = self._ode(state + dt * k3, a, omega)
        nxt = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        nxt[2] = float(np.clip(nxt[2], self.v_min, self.v_max))
        nxt[3] = wrap_angle(float(nxt[3]))
        return nxt

    def state_error(self, state: np.ndarray, goal_state: np.ndarray) -> np.ndarray:
        return np.array(
            [
                state[0] - goal_state[0],
                state[1] - goal_state[1],
                state[2] - goal_state[2],
                wrap_angle(float(state[3] - goal_state[3])),
            ],
            dtype=np.float64,
        )

    def compute_control(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        dt: float,
        gain_cache: Dict[Hashable, np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        theta = float(state[3])
        res = self.lqr_config.angle_cache_resolution
        bucket = int(round(theta / res))
        theta_q = wrap_angle(bucket * res)
        v_nom = self.lqr_config.nominal_speed

        key = ("unicycle_acc", bucket, round(dt, 8))
        if key in gain_cache:
            K = gain_cache[key]
            hit = True
        else:
            A, B = self.get_linearized_matrices(theta_q, v_nom, dt)
            K = solve_dlqr(A, B, self.Q, self.R)
            gain_cache[key] = K
            hit = False

        err = self.state_error(state, goal_state)
        u = self.effective_control(state, K @ err, dt)
        return u, hit

    def is_goal_reached(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        pos_tol: float,
        vel_tol: float,
    ) -> bool:
        pos_err = math.hypot(
            float(state[0] - goal_state[0]), float(state[1] - goal_state[1])
        )
        vel_err = abs(float(state[2] - goal_state[2]))
        return pos_err <= pos_tol and vel_err <= vel_tol

    def make_state(
        self,
        x: float,
        y: float,
        reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if reference is not None:
            dx = float(x) - float(reference[0])
            dy = float(y) - float(reference[1])
            theta = math.atan2(dy, dx) if (dx * dx + dy * dy) > 1e-12 else float(reference[3])
        else:
            theta = 0.0
        return np.array([float(x), float(y), 0.0, wrap_angle(theta)], dtype=np.float64)


def create_model(system_type: SystemType, lqr_config: LQRConfig) -> DynamicalModel:
    """Factory creating the requested DynamicalModel."""
    if system_type == SystemType.SINGLE_INTEGRATOR:
        return SingleIntegratorModel(lqr_config)
    if system_type == SystemType.DOUBLE_INTEGRATOR:
        return DoubleIntegratorModel(lqr_config)
    if system_type == SystemType.UNICYCLE_VELOCITY:
        return UnicycleVelocityModel(lqr_config)
    if system_type == SystemType.UNICYCLE_ACCELERATION:
        return UnicycleAccelerationModel(lqr_config)
    raise ValueError(f"Unsupported system type: {system_type}")
