"""LQR-CBF local steering controller with gain caching and injectable SafetyFilterStrategy."""

from __future__ import annotations

import math
from typing import Dict, Hashable, Optional

import numpy as np

from lqr_cbf_rrt_star.cbf import (
    CBFSafetyFilter,
    NoOpSafetyFilter,
    QPFreeCBFFilter,
    SafetyFilterStrategy,
    SLSQPCBFQPFilter,
)
from lqr_cbf_rrt_star.config import LQRConfig, SteerResult
from lqr_cbf_rrt_star.dynamics import DynamicalModel


class LQRSteerer:
    """Steers a dynamical system from start_state to goal_state via LQR + SafetyFilterStrategy.

    Caches computed discrete-time LQR gain matrices in a hash table to avoid repeated
    Riccati solves during tree expansion and rewiring.
    """

    def __init__(
        self,
        model: DynamicalModel,
        cbf_filter: CBFSafetyFilter,
        config: Optional[LQRConfig] = None,
        safety_strategy: Optional[SafetyFilterStrategy] = None,
    ) -> None:
        self.model = model
        self.cbf_filter = cbf_filter
        self.config = config or model.lqr_config
        self._noop_strategy = NoOpSafetyFilter()
        self._qp_free_strategy = QPFreeCBFFilter(cbf_filter)
        self._qp_strategy = SLSQPCBFQPFilter(cbf_filter)
        self.safety_strategy: SafetyFilterStrategy = safety_strategy or self._qp_free_strategy
        self.gain_cache: Dict[Hashable, np.ndarray] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def reset_cache_stats(self) -> None:
        """Reset gain cache hit/miss counters (keeps cached gains)."""
        self.cache_hits = 0
        self.cache_misses = 0

    def _resolve_strategy(
        self,
        cbf_check: Optional[bool],
        solve_qp: Optional[bool],
    ) -> SafetyFilterStrategy:
        if cbf_check is None and solve_qp is None:
            return self.safety_strategy
        if cbf_check is False:
            return self._noop_strategy
        if solve_qp is True:
            return self._qp_strategy
        if solve_qp is False and cbf_check is True:
            return self._qp_free_strategy
        return self.safety_strategy

    def steer(
        self,
        start_state: np.ndarray,
        goal_state: np.ndarray,
        cbf_check: Optional[bool] = None,
        solve_qp: Optional[bool] = None,
        max_steps: Optional[int] = None,
    ) -> SteerResult:
        """Simulate LQR-CBF trajectory from start_state toward goal_state.

        Uses the injected ``safety_strategy`` by default, or honors explicit
        ``cbf_check`` / ``solve_qp`` overrides for backward compatibility.
        """
        strategy = self._resolve_strategy(cbf_check, solve_qp)
        dt = self.config.dt
        n_steps = (
            max_steps
            if max_steps is not None
            else max(1, int(math.ceil(self.config.max_time / dt)))
        )

        states = np.empty((n_steps + 1, self.model.state_dim), dtype=np.float64)
        controls = np.empty((n_steps, self.model.control_dim), dtype=np.float64)

        x = np.asarray(start_state, dtype=np.float64).copy()
        g = np.asarray(goal_state, dtype=np.float64)
        states[0] = x

        pos_tol = self.config.goal_pos_tol
        vel_tol = self.config.goal_vel_tol

        if self.model.is_goal_reached(x, g, pos_tol, vel_tol):
            return SteerResult(
                states=states[:1],
                controls=controls[:0],
                reached=True,
                path_length=0.0,
                control_cost=0.0,
                total_cost=0.0,
                cbf_violated=False,
            )

        path_length = 0.0
        control_cost = 0.0
        reached = False
        cbf_violated = False
        steps_taken = 0
        stall_steps = 0

        for k in range(n_steps):
            u_ref, hit = self.model.compute_control(x, g, dt, self.gain_cache)
            if hit:
                self.cache_hits += 1
            else:
                self.cache_misses += 1

            u_applied, x_next, safe = strategy.filter_step(x, u_ref, self.model, dt)
            if not safe or u_applied is None or x_next is None:
                cbf_violated = True
                break

            step_dist = math.hypot(
                float(x_next[0] - x[0]), float(x_next[1] - x[1])
            )
            path_length += step_dist
            control_cost += float(np.dot(u_applied, u_applied)) * dt

            controls[k] = u_applied
            states[k + 1] = x_next
            steps_taken = k + 1
            x = x_next

            if self.model.is_goal_reached(x, g, pos_tol, vel_tol):
                reached = True
                break

            if step_dist < 1e-6 and float(np.dot(u_applied, u_applied)) < 1e-8:
                stall_steps += 1
                if stall_steps >= 5:
                    break
            else:
                stall_steps = 0

        total_cost = path_length + self.config.control_cost_weight * control_cost
        return SteerResult(
            states=states[: steps_taken + 1],
            controls=controls[:steps_taken],
            reached=reached,
            path_length=path_length,
            control_cost=control_cost,
            total_cost=total_cost,
            cbf_violated=cbf_violated,
        )
