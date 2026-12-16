"""Model-agnostic CBF/HOCBF safety evaluation and SafetyFilter strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from lqr_cbf_rrt_star.config import CBFConfig, LQRConfig, SystemType
from lqr_cbf_rrt_star.dynamics import DynamicalModel, ModelRegistry
from lqr_cbf_rrt_star.env import Environment


class SafetyFilterStrategy(ABC):
    """Strategy interface for enforcing safety during local LQR steering."""

    @abstractmethod
    def filter_step(
        self,
        state: np.ndarray,
        u_ref: np.ndarray,
        model: DynamicalModel,
        dt: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
        """Validate or filter ``u_ref`` and propagate one safe step.

        Returns:
            (u_applied, next_state, safe): When ``safe`` is False, the steerer stops.
        """


class NoOpSafetyFilter(SafetyFilterStrategy):
    """Unconstrained pass-through strategy (used when CBF checking is disabled)."""

    def filter_step(
        self,
        state: np.ndarray,
        u_ref: np.ndarray,
        model: DynamicalModel,
        dt: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
        return u_ref, model.step(state, u_ref, dt), True


class CBFSafetyFilter:
    """Unified, model-agnostic CBF / High-Order CBF (HOCBF) safety evaluator.

    Relies exclusively on ``model.planar_kinematics(state, control) -> (vel_xy, acc_xy)``
    so any 2D relative-degree-1 or relative-degree-2 dynamical model works automatically
    without branching on ``SystemType``.
    """

    def __init__(self, env: Environment, config: Optional[CBFConfig] = None) -> None:
        self.env = env
        self.config = config or CBFConfig(safety_margin=env.safety_margin)
        self._centers = env.circle_centers
        self._eff_radii_sq = (env.circle_radii + self.config.safety_margin) ** 2

    def _resolve_model(self, model_or_type: Union[DynamicalModel, SystemType]) -> DynamicalModel:
        if isinstance(model_or_type, DynamicalModel):
            return model_or_type
        return ModelRegistry.create(model_or_type, LQRConfig())

    def _active_circle_mask(self, x: float, y: float) -> np.ndarray:
        """Boolean mask of circular obstacles within sensing_radius of (x, y)."""
        if self._centers.shape[0] == 0:
            return np.zeros((0,), dtype=bool)
        dx = x - self._centers[:, 0]
        dy = y - self._centers[:, 1]
        r_sense = self.config.sensing_radius
        return (dx * dx + dy * dy) <= r_sense * r_sense

    def _boundary_safe(
        self,
        state: np.ndarray,
        control: np.ndarray,
        model_or_type: Union[DynamicalModel, SystemType],
    ) -> bool:
        """Evaluate 1st/2nd-order CBFs on the 4 workspace boundary half-spaces."""
        if not self.config.enforce_boundary_cbf:
            return True

        model = self._resolve_model(model_or_type)
        m = self.config.safety_margin
        a1, a2 = self.config.alpha1, self.config.alpha2
        x, y = float(state[0]), float(state[1])

        hx_lo = x - (self.env.x_range[0] + m)
        hx_hi = (self.env.x_range[1] - m) - x
        hy_lo = y - (self.env.y_range[0] + m)
        hy_hi = (self.env.y_range[1] - m) - y
        if hx_lo < 0.0 or hx_hi < 0.0 or hy_lo < 0.0 or hy_hi < 0.0:
            return False

        (vx, vy), acc = model.planar_kinematics(state, control)
        psi1_ok = (
            (vx + a1 * hx_lo >= 0.0)
            and (-vx + a1 * hx_hi >= 0.0)
            and (vy + a1 * hy_lo >= 0.0)
            and (-vy + a1 * hy_hi >= 0.0)
        )
        if not psi1_ok or acc is None:
            return psi1_ok

        ax, ay = acc
        k1 = a1 * a2
        k2 = a1 + a2
        return (
            (ax + k2 * vx + k1 * hx_lo >= 0.0)
            and (-ax - k2 * vx + k1 * hx_hi >= 0.0)
            and (ay + k2 * vy + k1 * hy_lo >= 0.0)
            and (-ay - k2 * vy + k1 * hy_hi >= 0.0)
        )

    def min_barrier_margin(
        self,
        state: np.ndarray,
        control: np.ndarray,
        model_or_type: Union[DynamicalModel, SystemType],
    ) -> float:
        """Return the minimum value across all active circular-obstacle CBF/HOCBF constraints.

        Uses the exact planar differential identities:
            h     = ||r||^2 - r_eff^2
            h_dot = 2 <r, v>
            h_dd  = 2 ||v||^2 + 2 <r, a>
        """
        x, y = float(state[0]), float(state[1])
        mask = self._active_circle_mask(x, y)
        if not np.any(mask):
            return float("inf")

        dx = x - self._centers[mask, 0]
        dy = y - self._centers[mask, 1]
        h = dx * dx + dy * dy - self._eff_radii_sq[mask]
        min_h = float(np.min(h))
        if min_h < 0.0:
            return min_h

        model = self._resolve_model(model_or_type)
        (vx, vy), acc = model.planar_kinematics(state, control)

        a1, a2 = self.config.alpha1, self.config.alpha2
        h_dot = 2.0 * (dx * vx + dy * vy)
        psi1 = h_dot + a1 * h
        min_val = min(min_h, float(np.min(psi1)))

        if acc is None:
            return float(min_val)

        ax, ay = acc
        h_ddot = 2.0 * (vx * vx + vy * vy) + 2.0 * (dx * ax + dy * ay)
        psi2 = h_ddot + (a1 + a2) * h_dot + (a1 * a2) * h
        return float(min(min_val, float(np.min(psi2))))

    def is_safe(
        self,
        state: np.ndarray,
        control: np.ndarray,
        model: DynamicalModel,
        next_state: Optional[np.ndarray] = None,
    ) -> bool:
        """Verify CBF/HOCBF safety (and optional discrete-step segment safety)."""
        if not self._boundary_safe(state, control, model):
            return False

        if self.min_barrier_margin(state, control, model) < 0.0:
            return False

        if self.env.rectangle_obstacles:
            if not self.env.is_point_safe(
                float(state[0]), float(state[1]), margin=self.config.safety_margin
            ):
                return False

        if self.config.check_discrete_safety and next_state is not None:
            if not self.env.is_segment_safe(
                state[:2], next_state[:2], margin=self.config.safety_margin
            ):
                return False

        return True

    def solve_cbf_qp(
        self,
        state: np.ndarray,
        u_ref: np.ndarray,
        model: DynamicalModel,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Solve a minimum-deviation CBF-QP using SciPy SLSQP (open-source fallback)."""
        u_ref_clipped = model.clip_control(u_ref)
        if self.min_barrier_margin(state, u_ref_clipped, model) >= 0.0 and self._boundary_safe(
            state, u_ref_clipped, model
        ):
            return u_ref_clipped, True

        x, y = float(state[0]), float(state[1])
        mask = self._active_circle_mask(x, y)
        dx = x - self._centers[mask, 0]
        dy = y - self._centers[mask, 1]
        h = dx * dx + dy * dy - self._eff_radii_sq[mask]
        if h.size > 0 and float(np.min(h)) < 0.0:
            return None, False

        a1, a2 = self.config.alpha1, self.config.alpha2
        k1 = a1 * a2
        k2 = a1 + a2

        def constraint_vec(u: np.ndarray) -> np.ndarray:
            if h.size == 0:
                return np.array([1.0], dtype=np.float64)
            (vx, vy), acc = model.planar_kinematics(state, u)
            h_dot = 2.0 * (dx * vx + dy * vy)
            psi1 = h_dot + a1 * h
            if acc is None:
                return psi1
            ax, ay = acc
            h_ddot = 2.0 * (vx * vx + vy * vy) + 2.0 * (dx * ax + dy * ay)
            psi2 = h_ddot + k2 * h_dot + k1 * h
            return np.concatenate([psi1, psi2])

        bounds = list(zip(model.u_min.tolist(), model.u_max.tolist()))
        slack = 1e-5
        res = minimize(
            fun=lambda u: float(np.sum((u - u_ref_clipped) ** 2)),
            jac=lambda u: 2.0 * (u - u_ref_clipped),
            x0=u_ref_clipped,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": lambda u: constraint_vec(u) - slack}],
            options={"ftol": 1e-8, "maxiter": 80},
        )
        if not res.success:
            return None, False

        u_opt = model.clip_control(res.x)
        if not self.is_safe(state, u_opt, model):
            return None, False
        return u_opt, True


class QPFreeCBFFilter(SafetyFilterStrategy):
    """QP-free CBF verification strategy (rejects any step violating CBF/HOCBF)."""

    def __init__(self, cbf_evaluator: CBFSafetyFilter) -> None:
        self.cbf = cbf_evaluator

    def filter_step(
        self,
        state: np.ndarray,
        u_ref: np.ndarray,
        model: DynamicalModel,
        dt: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
        x_next = model.step(state, u_ref, dt)
        if not self.cbf.is_safe(state, u_ref, model, next_state=x_next):
            return None, None, False
        return u_ref, x_next, True


class SLSQPCBFQPFilter(SafetyFilterStrategy):
    """CBF-QP safety filter strategy using SciPy SLSQP to minimally modify unsafe controls."""

    def __init__(self, cbf_evaluator: CBFSafetyFilter) -> None:
        self.cbf = cbf_evaluator

    def filter_step(
        self,
        state: np.ndarray,
        u_ref: np.ndarray,
        model: DynamicalModel,
        dt: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
        u_safe, feasible = self.cbf.solve_cbf_qp(state, u_ref, model)
        if not feasible or u_safe is None:
            return None, None, False
        x_next = model.step(state, u_safe, dt)
        if not self.cbf.is_safe(state, u_safe, model, next_state=x_next):
            return None, None, False
        return u_safe, x_next, True
