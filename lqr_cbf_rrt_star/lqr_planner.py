"""LQR-CBF local steering controller with gain hash-table caching."""

from __future__ import annotations

import math
from typing import Dict, Hashable, Optional

import numpy as np

from lqr_cbf_rrt_star.cbf import CBFSafetyFilter
from lqr_cbf_rrt_star.config import LQRConfig, SteerResult
from lqr_cbf_rrt_star.dynamics import DynamicalModel


class LQRSteerer:
    """Steers a dynamical system from start_state to goal_state via LQR with CBF verification.

    Caches computed discrete-time LQR gain matrices in a hash table to avoid repeated
    Riccati solves during tree expansion and rewiring.
    """

    def __init__(
        self,
        model: DynamicalModel,
        cbf_filter: CBFSafetyFilter,
        config: Optional[LQRConfig] = None,
    ) -> None:
        self.model = model
        self.cbf_filter = cbf_filter
        self.config = config or model.lqr_config
        self.gain_cache: Dict[Hashable, np.ndarray] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def reset_cache_stats(self) -> None:
        """Reset gain cache hit/miss counters (keeps cached gains)."""
        self.cache_hits = 0
        self.cache_misses = 0

    def steer(
        self,
        start_state: np.ndarray,
        goal_state: np.ndarray,
        cbf_check: bool = True,
        solve_qp: bool = False,
        max_steps: Optional[int] = None,
    ) -> SteerResult:
        """Simulate LQR-CBF trajectory from start_state toward goal_state.

        If ``cbf_check=True`` and ``solve_qp=False`` (QP-free LQR-CBF-RRT*), rollout
        terminates immediately before any step violating the CBF/HOCBF constraint,
        returning the safe prefix trajectory.
        """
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
            u, hit = self.model.compute_control(x, g, dt, self.gain_cache)
            if hit:
                self.cache_hits += 1
            else:
                self.cache_misses += 1

            if solve_qp and cbf_check:
                u_safe, feasible = self.cbf_filter.solve_cbf_qp(x, u, self.model)
                if not feasible or u_safe is None:
                    cbf_violated = True
                    break
                u = u_safe

            x_next = self.model.step(x, u, dt)

            if cbf_check and not solve_qp:
                if not self.cbf_filter.is_safe(x, u, self.model, next_state=x_next):
                    cbf_violated = True
                    break
            elif cbf_check and solve_qp:
                if not self.cbf_filter.is_safe(x, u, self.model, next_state=x_next):
                    cbf_violated = True
                    break

            step_dist = math.hypot(
                float(x_next[0] - x[0]), float(x_next[1] - x[1])
            )
            path_length += step_dist
            control_cost += float(np.dot(u, u)) * dt

            controls[k] = u
            states[k + 1] = x_next
            steps_taken = k + 1
            x = x_next

            if self.model.is_goal_reached(x, g, pos_tol, vel_tol):
                reached = True
                break

            # Detect stalling (negligible movement and control)
            if step_dist < 1e-6 and float(np.dot(u, u)) < 1e-8:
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
