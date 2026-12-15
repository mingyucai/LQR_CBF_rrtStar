"""Control Barrier Function (CBF) and High-Order CBF (HOCBF) safety verification."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from lqr_cbf_rrt_star.config import CBFConfig, SystemType
from lqr_cbf_rrt_star.dynamics import DynamicalModel
from lqr_cbf_rrt_star.env import Environment


class CBFSafetyFilter:
    """Evaluates CBF / HOCBF safety constraints without requiring a QP solver.

    Optionally provides an open-source SciPy SLSQP CBF-QP fallback when ``solve_qp=True``.
    """

    def __init__(self, env: Environment, config: Optional[CBFConfig] = None) -> None:
        self.env = env
        self.config = config or CBFConfig(safety_margin=env.safety_margin)
        self._centers = env.circle_centers
        self._eff_radii_sq = (env.circle_radii + self.config.safety_margin) ** 2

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
        system_type: SystemType,
    ) -> bool:
        """Evaluate 1st/2nd-order CBFs on the 4 workspace boundary walls."""
        if not self.config.enforce_boundary_cbf:
            return True

        m = self.config.safety_margin
        a1 = self.config.alpha1
        a2 = self.config.alpha2
        x, y = float(state[0]), float(state[1])

        hx_lo = x - (self.env.x_range[0] + m)
        hx_hi = (self.env.x_range[1] - m) - x
        hy_lo = y - (self.env.y_range[0] + m)
        hy_hi = (self.env.y_range[1] - m) - y

        if hx_lo < 0.0 or hx_hi < 0.0 or hy_lo < 0.0 or hy_hi < 0.0:
            return False

        if system_type == SystemType.SINGLE_INTEGRATOR:
            vx, vy = float(control[0]), float(control[1])
            return (
                (vx + a1 * hx_lo >= 0.0)
                and (-vx + a1 * hx_hi >= 0.0)
                and (vy + a1 * hy_lo >= 0.0)
                and (-vy + a1 * hy_hi >= 0.0)
            )

        if system_type == SystemType.DOUBLE_INTEGRATOR:
            vx, vy = float(state[2]), float(state[3])
            ax, ay = float(control[0]), float(control[1])
            k1 = a1 * a2
            k2 = a1 + a2
            return (
                (vx + a1 * hx_lo >= 0.0)
                and (-vx + a1 * hx_hi >= 0.0)
                and (vy + a1 * hy_lo >= 0.0)
                and (-vy + a1 * hy_hi >= 0.0)
                and (ax + k2 * vx + k1 * hx_lo >= 0.0)
                and (-ax - k2 * vx + k1 * hx_hi >= 0.0)
                and (ay + k2 * vy + k1 * hy_lo >= 0.0)
                and (-ay - k2 * vy + k1 * hy_hi >= 0.0)
            )

        if system_type == SystemType.UNICYCLE_VELOCITY:
            theta = float(state[2])
            v, omega = float(control[0]), float(control[1])
            vx = v * math.cos(theta)
            vy = v * math.sin(theta)
            ax = -v * math.sin(theta) * omega
            ay = v * math.cos(theta) * omega
            k1 = a1 * a2
            k2 = a1 + a2
            return (
                (vx + a1 * hx_lo >= 0.0)
                and (-vx + a1 * hx_hi >= 0.0)
                and (vy + a1 * hy_lo >= 0.0)
                and (-vy + a1 * hy_hi >= 0.0)
                and (ax + k2 * vx + k1 * hx_lo >= 0.0)
                and (-ax - k2 * vx + k1 * hx_hi >= 0.0)
                and (ay + k2 * vy + k1 * hy_lo >= 0.0)
                and (-ay - k2 * vy + k1 * hy_hi >= 0.0)
            )

        if system_type == SystemType.UNICYCLE_ACCELERATION:
            v, theta = float(state[2]), float(state[3])
            a, omega = float(control[0]), float(control[1])
            c, s = math.cos(theta), math.sin(theta)
            vx, vy = v * c, v * s
            ax = a * c - v * s * omega
            ay = a * s + v * c * omega
            k1 = a1 * a2
            k2 = a1 + a2
            return (
                (vx + a1 * hx_lo >= 0.0)
                and (-vx + a1 * hx_hi >= 0.0)
                and (vy + a1 * hy_lo >= 0.0)
                and (-vy + a1 * hy_hi >= 0.0)
                and (ax + k2 * vx + k1 * hx_lo >= 0.0)
                and (-ax - k2 * vx + k1 * hx_hi >= 0.0)
                and (ay + k2 * vy + k1 * hy_lo >= 0.0)
                and (-ay - k2 * vy + k1 * hy_hi >= 0.0)
            )

        raise ValueError(f"Unsupported system type: {system_type}")

    def min_barrier_margin(
        self,
        state: np.ndarray,
        control: np.ndarray,
        system_type: SystemType,
    ) -> float:
        """Return the minimum value across all active circular-obstacle CBF constraints.

        A non-negative return value indicates all circular-obstacle CBF constraints hold.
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

        a1 = self.config.alpha1
        a2 = self.config.alpha2
        k1 = a1 * a2
        k2 = a1 + a2

        if system_type == SystemType.SINGLE_INTEGRATOR:
            vx, vy = float(control[0]), float(control[1])
            h_dot = 2.0 * (dx * vx + dy * vy)
            psi1 = h_dot + a1 * h
            return float(min(min_h, float(np.min(psi1))))

        if system_type == SystemType.DOUBLE_INTEGRATOR:
            vx, vy = float(state[2]), float(state[3])
            ax, ay = float(control[0]), float(control[1])
            h_dot = 2.0 * (dx * vx + dy * vy)
            psi1 = h_dot + a1 * h
            h_ddot = 2.0 * (vx * vx + vy * vy) + 2.0 * (dx * ax + dy * ay)
            psi2 = h_ddot + k2 * h_dot + k1 * h
            return float(min(min_h, float(np.min(psi1)), float(np.min(psi2))))

        if system_type == SystemType.UNICYCLE_VELOCITY:
            theta = float(state[2])
            v, omega = float(control[0]), float(control[1])
            c, s = math.cos(theta), math.sin(theta)
            proj_along = 2.0 * (dx * c + dy * s)
            proj_perp = 2.0 * (dy * c - dx * s)
            lf_h = v * proj_along
            psi1 = lf_h + a1 * h
            lf2_h = 2.0 * v * v
            lg_lf_h = v * proj_perp
            psi2 = lf2_h + lg_lf_h * omega + k2 * lf_h + k1 * h
            return float(min(min_h, float(np.min(psi1)), float(np.min(psi2))))

        if system_type == SystemType.UNICYCLE_ACCELERATION:
            v, theta = float(state[2]), float(state[3])
            a, omega = float(control[0]), float(control[1])
            c, s = math.cos(theta), math.sin(theta)
            proj_along = 2.0 * (dx * c + dy * s)
            proj_perp = 2.0 * (dy * c - dx * s)
            h_dot = v * proj_along
            psi1 = h_dot + a1 * h
            h_ddot = 2.0 * v * v + a * proj_along + v * omega * proj_perp
            psi2 = h_ddot + k2 * h_dot + k1 * h
            return float(min(min_h, float(np.min(psi1)), float(np.min(psi2))))

        raise ValueError(f"Unsupported system type: {system_type}")

    def is_safe(
        self,
        state: np.ndarray,
        control: np.ndarray,
        model: DynamicalModel,
        next_state: Optional[np.ndarray] = None,
    ) -> bool:
        """Verify CBF/HOCBF safety (and optional discrete-step segment safety)."""
        if not self._boundary_safe(state, control, model.system_type):
            return False

        if self.min_barrier_margin(state, control, model.system_type) < 0.0:
            return False

        # Rectangular obstacles (if present) and discrete-step tunneling protection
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
        """Solve a minimum-deviation CBF-QP using SciPy SLSQP (open-source fallback).

        Minimizes ||u - u_ref||^2 subject to actuator bounds and CBF/HOCBF constraints.
        """
        u_ref_clipped = model.clip_control(u_ref)
        if self.min_barrier_margin(state, u_ref_clipped, model.system_type) >= 0.0 and self._boundary_safe(
            state, u_ref_clipped, model.system_type
        ):
            return u_ref_clipped, True

        x, y = float(state[0]), float(state[1])
        mask = self._active_circle_mask(x, y)
        dx = x - self._centers[mask, 0]
        dy = y - self._centers[mask, 1]
        h = dx * dx + dy * dy - self._eff_radii_sq[mask]
        if h.size > 0 and float(np.min(h)) < 0.0:
            return None, False

        a1 = self.config.alpha1
        a2 = self.config.alpha2
        k1 = a1 * a2
        k2 = a1 + a2
        st = model.system_type

        def constraint_vec(u: np.ndarray) -> np.ndarray:
            if h.size == 0:
                return np.array([1.0], dtype=np.float64)
            if st == SystemType.SINGLE_INTEGRATOR:
                return 2.0 * (dx * u[0] + dy * u[1]) + a1 * h
            if st == SystemType.DOUBLE_INTEGRATOR:
                vx, vy = float(state[2]), float(state[3])
                h_dot = 2.0 * (dx * vx + dy * vy)
                h_ddot = 2.0 * (vx * vx + vy * vy) + 2.0 * (dx * u[0] + dy * u[1])
                return h_ddot + k2 * h_dot + k1 * h
            if st == SystemType.UNICYCLE_VELOCITY:
                theta = float(state[2])
                c, s = math.cos(theta), math.sin(theta)
                proj_along = 2.0 * (dx * c + dy * s)
                proj_perp = 2.0 * (dy * c - dx * s)
                lf_h = u[0] * proj_along
                psi1 = lf_h + a1 * h
                psi2 = 2.0 * u[0] * u[0] + u[0] * proj_perp * u[1] + k2 * lf_h + k1 * h
                return np.concatenate([psi1, psi2])
            if st == SystemType.UNICYCLE_ACCELERATION:
                v, theta = float(state[2]), float(state[3])
                c, s = math.cos(theta), math.sin(theta)
                proj_along = 2.0 * (dx * c + dy * s)
                proj_perp = 2.0 * (dy * c - dx * s)
                h_dot = v * proj_along
                h_ddot = 2.0 * v * v + u[0] * proj_along + v * u[1] * proj_perp
                return h_ddot + k2 * h_dot + k1 * h
            raise ValueError(f"Unsupported system type: {st}")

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
