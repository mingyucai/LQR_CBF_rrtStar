"""Dynamical system models, Template Method LQR synthesis, and ModelRegistry factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Callable, Dict, Hashable, Optional, Tuple, Type

import numpy as np
import scipy.linalg

from lqr_cbf_rrt_star.config import CBFConfig, LQRConfig, SystemType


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


@dataclass(frozen=True)
class ModelPreset:
    """Empirically tuned default LQR and CBF parameters for a dynamical model."""

    lqr: LQRConfig
    alpha1: float
    alpha2: float

    def make_cbf_config(self, safety_margin: float = 0.5) -> CBFConfig:
        return CBFConfig(alpha1=self.alpha1, alpha2=self.alpha2, safety_margin=safety_margin)


class DynamicalModel(ABC):
    """Abstract base class for robot dynamical models used in LQR-CBF-RRT*.

    Uses the **Template Method** pattern for ``compute_control`` (gain-cache lookup,
    DARE solve on miss, feedback computation, and actuator postprocessing) and exposes
    ``planar_kinematics`` so CBF/HOCBF safety filters work uniformly for any 2D model
    without switching on ``SystemType``.
    """

    system_type: SystemType
    state_dim: int
    control_dim: int
    relative_degree: int = 1
    control_labels: Tuple[str, str] = ("u₁", "u₂")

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

    @classmethod
    @abstractmethod
    def default_preset(cls) -> ModelPreset:
        """Return empirically tuned LQR + CBF defaults for this model."""

    def clip_control(self, u: np.ndarray) -> np.ndarray:
        """Apply actuator saturation limits consistently."""
        return np.clip(np.asarray(u, dtype=np.float64), self.u_min, self.u_max)

    @abstractmethod
    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """Propagate state forward by one time step dt under constant control."""

    @abstractmethod
    def _gain_cache_key(self, state: np.ndarray, dt: float) -> Hashable:
        """Return hashable key identifying the linearization operating point."""

    @abstractmethod
    def _linearized_matrices(
        self, state: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return discrete-time (A, B) linearization around ``state`` for step ``dt``."""

    def _postprocess_control(
        self, state: np.ndarray, raw_control: np.ndarray, dt: float
    ) -> np.ndarray:
        """Hook for state-dependent control clamping (defaults to box saturation)."""
        return self.clip_control(raw_control)

    def compute_control(
        self,
        state: np.ndarray,
        goal_state: np.ndarray,
        dt: float,
        gain_cache: Dict[Hashable, np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        """Template Method: fetch/compute DARE gain K, evaluate u = K(x - x_g), and saturate."""
        key = self._gain_cache_key(state, dt)
        if key in gain_cache:
            K = gain_cache[key]
            hit = True
        else:
            A, B = self._linearized_matrices(state, dt)
            K = solve_dlqr(A, B, self.Q, self.R)
            gain_cache[key] = K
            hit = False

        err = self.state_error(state, goal_state)
        u = self._postprocess_control(state, K @ err, dt)
        return u, hit

    @abstractmethod
    def planar_kinematics(
        self, state: np.ndarray, control: np.ndarray
    ) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
        """Return planar velocity (vx, vy) and optional acceleration (ax, ay) for CBF evaluation.

        Relative-degree-1 models return ``((vx, vy), None)``;
        relative-degree-2 models return ``((vx, vy), (ax, ay))``.
        """

    def extract_speed_and_heading(
        self, states: np.ndarray, controls: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract per-step speed and heading arrays for telemetry and visualization."""
        n = states.shape[0]
        speeds = np.zeros(n, dtype=np.float64)
        headings = np.zeros(n, dtype=np.float64)
        if n >= 2:
            dp = np.diff(states[:, :2], axis=0)
            seg_h = np.arctan2(dp[:, 1], dp[:, 0])
            headings[:-1] = seg_h
            headings[-1] = seg_h[-1]
            step_spd = np.hypot(dp[:, 0], dp[:, 1]) / max(dt, 1e-9)
            speeds[:-1] = step_spd
            speeds[-1] = step_spd[-1]
        return speeds, headings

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


class ModelRegistry:
    """Extensible Registry + Factory mapping ``SystemType`` keys to ``DynamicalModel`` classes."""

    _registry: Dict[Hashable, Type[DynamicalModel]] = {}

    @classmethod
    def register(
        cls, system_type: Hashable
    ) -> Callable[[Type[DynamicalModel]], Type[DynamicalModel]]:
        """Class decorator registering a ``DynamicalModel`` implementation."""

        def decorator(model_cls: Type[DynamicalModel]) -> Type[DynamicalModel]:
            cls._registry[system_type] = model_cls
            return model_cls

        return decorator

    @classmethod
    def get_model_class(cls, system_type: Hashable) -> Type[DynamicalModel]:
        try:
            return cls._registry[system_type]
        except KeyError as exc:
            supported = ", ".join(str(k) for k in cls._registry)
            raise ValueError(
                f"Unsupported system type: {system_type!r}. Registered: [{supported}]"
            ) from exc

    @classmethod
    def create(cls, system_type: Hashable, lqr_config: LQRConfig) -> DynamicalModel:
        model_cls = cls.get_model_class(system_type)
        return model_cls(lqr_config)

    @classmethod
    def get_preset(cls, system_type: Hashable) -> ModelPreset:
        return cls.get_model_class(system_type).default_preset()

    @classmethod
    def registered_types(cls) -> Tuple[Hashable, ...]:
        return tuple(cls._registry.keys())


@ModelRegistry.register(SystemType.SINGLE_INTEGRATOR)
class SingleIntegratorModel(DynamicalModel):
    """2D single integrator: state = [x, y], control = [vx, vy]."""

    system_type = SystemType.SINGLE_INTEGRATOR
    state_dim = 2
    control_dim = 2
    relative_degree = 1
    control_labels = ("vx [m/s]", "vy [m/s]")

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

    @classmethod
    def default_preset(cls) -> ModelPreset:
        return ModelPreset(
            lqr=LQRConfig(
                dt=0.05,
                q_diag=(1.0, 1.0),
                r_diag=(0.05, 0.05),
                u_min=(-5.0, -5.0),
                u_max=(5.0, 5.0),
                goal_pos_tol=0.15,
            ),
            alpha1=2.5,
            alpha2=2.5,
        )

    def get_discrete_matrices(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        return np.eye(2, dtype=np.float64), dt * np.eye(2, dtype=np.float64)

    def _gain_cache_key(self, state: np.ndarray, dt: float) -> Hashable:
        return ("single_integrator", round(dt, 8))

    def _linearized_matrices(
        self, state: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self.get_discrete_matrices(dt)

    def planar_kinematics(
        self, state: np.ndarray, control: np.ndarray
    ) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
        return (float(control[0]), float(control[1])), None

    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        u = self.clip_control(control)
        return np.array([state[0] + dt * u[0], state[1] + dt * u[1]], dtype=np.float64)

    def make_state(
        self,
        x: float,
        y: float,
        reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.array([float(x), float(y)], dtype=np.float64)


@ModelRegistry.register(SystemType.DOUBLE_INTEGRATOR)
class DoubleIntegratorModel(DynamicalModel):
    """2D double integrator: state = [x, y, vx, vy], control = [ax, ay].

    Uses exact zero-order-hold (ZOH) discretization:
        p_{k+1} = p_k + v_k * dt + 0.5 * a_k * dt^2
        v_{k+1} = v_k + a_k * dt
    """

    system_type = SystemType.DOUBLE_INTEGRATOR
    state_dim = 4
    control_dim = 2
    relative_degree = 2
    control_labels = ("ax [m/s²]", "ay [m/s²]")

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

    @classmethod
    def default_preset(cls) -> ModelPreset:
        return ModelPreset(
            lqr=LQRConfig(
                dt=0.08,
                q_diag=(1.5, 1.5, 0.8, 0.8),
                r_diag=(0.10, 0.10),
                u_min=(-5.0, -5.0),
                u_max=(5.0, 5.0),
                goal_pos_tol=0.20,
                goal_vel_tol=0.35,
            ),
            alpha1=3.0,
            alpha2=3.0,
        )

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

    def _gain_cache_key(self, state: np.ndarray, dt: float) -> Hashable:
        return ("double_integrator", round(dt, 8))

    def _linearized_matrices(
        self, state: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self.get_discrete_matrices(dt)

    def planar_kinematics(
        self, state: np.ndarray, control: np.ndarray
    ) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
        return (float(state[2]), float(state[3])), (float(control[0]), float(control[1]))

    def extract_speed_and_heading(
        self, states: np.ndarray, controls: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        _, headings = super().extract_speed_and_heading(states, controls, dt)
        speeds = np.hypot(states[:, 2], states[:, 3])
        return speeds, headings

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


@ModelRegistry.register(SystemType.UNICYCLE_VELOCITY)
class UnicycleVelocityModel(DynamicalModel):
    """Nonlinear kinematic unicycle: state = [x, y, theta], control = [v, omega]."""

    system_type = SystemType.UNICYCLE_VELOCITY
    state_dim = 3
    control_dim = 2
    relative_degree = 2
    control_labels = ("v [m/s]", "ω [rad/s]")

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

    @classmethod
    def default_preset(cls) -> ModelPreset:
        return ModelPreset(
            lqr=LQRConfig(
                dt=0.08,
                q_diag=(1.5, 1.5, 1.0),
                r_diag=(0.15, 0.10),
                u_min=(0.0, -2.2),
                u_max=(2.5, 2.2),
                goal_pos_tol=0.25,
                nominal_speed=1.5,
            ),
            alpha1=4.0,
            alpha2=4.0,
        )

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

    def _gain_cache_key(self, state: np.ndarray, dt: float) -> Hashable:
        bucket = int(round(float(state[2]) / self.lqr_config.angle_cache_resolution))
        return ("unicycle_vel", bucket, round(dt, 8))

    def _linearized_matrices(
        self, state: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        res = self.lqr_config.angle_cache_resolution
        theta_q = wrap_angle(int(round(float(state[2]) / res)) * res)
        return self.get_linearized_matrices(theta_q, self.lqr_config.nominal_speed, dt)

    def planar_kinematics(
        self, state: np.ndarray, control: np.ndarray
    ) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
        theta = float(state[2])
        v, omega = float(control[0]), float(control[1])
        c, s = math.cos(theta), math.sin(theta)
        return (v * c, v * s), (-v * s * omega, v * c * omega)

    def extract_speed_and_heading(
        self, states: np.ndarray, controls: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = states.shape[0]
        speeds = np.zeros(n, dtype=np.float64)
        if controls.shape[0] > 0:
            speeds[: controls.shape[0]] = np.abs(controls[:, 0])
        return speeds, states[:, 2].copy()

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


@ModelRegistry.register(SystemType.UNICYCLE_ACCELERATION)
class UnicycleAccelerationModel(DynamicalModel):
    """Nonlinear dynamic unicycle: state = [x, y, v, theta], control = [a, omega]."""

    system_type = SystemType.UNICYCLE_ACCELERATION
    state_dim = 4
    control_dim = 2
    relative_degree = 2
    control_labels = ("a [m/s²]", "ω [rad/s]")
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

    @classmethod
    def default_preset(cls) -> ModelPreset:
        return ModelPreset(
            lqr=LQRConfig(
                dt=0.08,
                q_diag=(1.5, 1.5, 0.5, 0.6),
                r_diag=(0.15, 0.15),
                u_min=(-3.5, -2.5),
                u_max=(3.5, 2.5),
                goal_pos_tol=0.25,
                goal_vel_tol=0.40,
                nominal_speed=1.8,
            ),
            alpha1=2.5,
            alpha2=2.5,
        )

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

    def _gain_cache_key(self, state: np.ndarray, dt: float) -> Hashable:
        bucket = int(round(float(state[3]) / self.lqr_config.angle_cache_resolution))
        return ("unicycle_acc", bucket, round(dt, 8))

    def _linearized_matrices(
        self, state: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        res = self.lqr_config.angle_cache_resolution
        theta_q = wrap_angle(int(round(float(state[3]) / res)) * res)
        return self.get_linearized_matrices(theta_q, self.lqr_config.nominal_speed, dt)

    def effective_control(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """Clip control to actuator bounds and respect velocity saturation [v_min, v_max]."""
        u = self.clip_control(control)
        v = float(state[2])
        a_min_v = (self.v_min - v) / dt
        a_max_v = (self.v_max - v) / dt
        u[0] = float(np.clip(u[0], a_min_v, a_max_v))
        return u

    def _postprocess_control(
        self, state: np.ndarray, raw_control: np.ndarray, dt: float
    ) -> np.ndarray:
        return self.effective_control(state, raw_control, dt)

    def planar_kinematics(
        self, state: np.ndarray, control: np.ndarray
    ) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]]]:
        v, theta = float(state[2]), float(state[3])
        a, omega = float(control[0]), float(control[1])
        c, s = math.cos(theta), math.sin(theta)
        return (v * c, v * s), (a * c - v * s * omega, a * s + v * c * omega)

    def extract_speed_and_heading(
        self, states: np.ndarray, controls: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        return np.abs(states[:, 2]), states[:, 3].copy()

    @staticmethod
    def _ode(state: np.ndarray, a: float, omega: float) -> np.ndarray:
        v = float(state[2])
        theta = float(state[3])
        return np.array(
            [v * math.cos(theta), v * math.sin(theta), a, omega], dtype=np.float64
        )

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


def create_model(system_type: Hashable, lqr_config: LQRConfig) -> DynamicalModel:
    """Convenience factory delegating to ``ModelRegistry.create``."""
    return ModelRegistry.create(system_type, lqr_config)
