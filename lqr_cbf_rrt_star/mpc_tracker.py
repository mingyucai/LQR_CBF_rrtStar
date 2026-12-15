"""Double-integrator Model Predictive Control (MPC) trajectory tracker."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.optimize import minimize


@dataclass(frozen=True)
class MPCConfig:
    """Configuration for the receding-horizon double-integrator MPC tracker."""

    horizon: int = 10
    dt: float = 0.08
    q_diag: Tuple[float, float, float, float] = (10.0, 10.0, 2.0, 2.0)
    qf_diag: Tuple[float, float, float, float] = (20.0, 20.0, 4.0, 4.0)
    r_diag: Tuple[float, float] = (0.05, 0.05)
    u_max: float = 10.0
    target_speed: float = 2.0
    interpolation_step: float = 0.15
    goal_tol: float = 0.25
    max_sim_time: float = 40.0


@dataclass
class MPCTrackResult:
    """Result of closed-loop MPC trajectory tracking."""

    reached_goal: bool
    states: np.ndarray  # shape (T+1, 4): [x, y, vx, vy]
    controls: np.ndarray  # shape (T, 2): [ax, ay]
    reference: np.ndarray  # shape (M, 4): [x, y, vx, vy]
    mean_tracking_error: float
    max_tracking_error: float
    predicted_horizons: Optional[np.ndarray] = None  # shape (T, N+1, 2) lookahead arcs
    dt: float = 0.08


class MPCTracker:
    """Condensed-QP receding-horizon MPC tracker for a 2D double integrator.

    State ordering matches ``DoubleIntegratorModel``: ``[x, y, vx, vy]``.
    """

    def __init__(self, config: Optional[MPCConfig] = None) -> None:
        self.config = config or MPCConfig()
        self.state_dim = 4
        self.control_dim = 2
        self._build_prediction_matrices()

    def _build_prediction_matrices(self) -> None:
        N = self.config.horizon
        dt = self.config.dt
        half_dt2 = 0.5 * dt * dt

        self.A = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.B = np.array(
            [
                [half_dt2, 0.0],
                [0.0, half_dt2],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=np.float64,
        )

        # Condensed prediction: X = Sx @ x0 + Su @ U
        self._Sx = np.zeros((4 * N, 4), dtype=np.float64)
        self._Su = np.zeros((4 * N, 2 * N), dtype=np.float64)

        A_pow = np.eye(4, dtype=np.float64)
        for i in range(N):
            A_pow = self.A @ A_pow
            self._Sx[4 * i : 4 * (i + 1), :] = A_pow
            A_k = np.eye(4, dtype=np.float64)
            for j in range(i, -1, -1):
                self._Su[4 * i : 4 * (i + 1), 2 * j : 2 * (j + 1)] = A_k @ self.B
                A_k = self.A @ A_k

        q_blocks = [np.diag(self.config.q_diag) for _ in range(N - 1)]
        q_blocks.append(np.diag(self.config.qf_diag))
        Q_bar = np.zeros((4 * N, 4 * N), dtype=np.float64)
        for i, qm in enumerate(q_blocks):
            Q_bar[4 * i : 4 * (i + 1), 4 * i : 4 * (i + 1)] = qm

        R_bar = np.zeros((2 * N, 2 * N), dtype=np.float64)
        r_mat = np.diag(self.config.r_diag)
        for i in range(N):
            R_bar[2 * i : 2 * (i + 1), 2 * i : 2 * (i + 1)] = r_mat

        self._Q_bar = Q_bar
        self._H = 2.0 * (self._Su.T @ Q_bar @ self._Su + R_bar)
        self._SuT_Q = 2.0 * (self._Su.T @ Q_bar)
        self._bounds = [(-self.config.u_max, self.config.u_max)] * (2 * N)

    @staticmethod
    def build_reference(
        waypoints_xy: np.ndarray,
        interpolation_step: float = 0.15,
        target_speed: float = 2.0,
        interpolation: str = "linear",
    ) -> np.ndarray:
        """Convert (K, 2+) waypoints into an (M, 4) reference trajectory [x, y, vx, vy]."""
        pts = np.asarray(waypoints_xy, dtype=np.float64)[:, :2]
        if pts.shape[0] < 2:
            raise ValueError("At least 2 waypoints are required to build a reference")

        # Remove consecutive duplicate waypoints
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        keep = np.concatenate([[True], seg_lens > 1e-9])
        pts = pts[keep]
        if pts.shape[0] < 2:
            return np.array([[pts[0, 0], pts[0, 1], 0.0, 0.0]], dtype=np.float64)

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(s[-1])

        s_query = np.arange(0.0, total_len, interpolation_step)
        if s_query.size == 0 or (total_len - s_query[-1]) > 1e-6:
            s_query = np.append(s_query, total_len)

        if interpolation == "cubic" and pts.shape[0] >= 3:
            cs_x = CubicSpline(s, pts[:, 0])
            cs_y = CubicSpline(s, pts[:, 1])
            rx = cs_x(s_query)
            ry = cs_y(s_query)
        else:
            fx = interp1d(s, pts[:, 0], kind="linear")
            fy = interp1d(s, pts[:, 1], kind="linear")
            rx = fx(s_query)
            ry = fy(s_query)

        M = rx.shape[0]
        vx = np.zeros(M, dtype=np.float64)
        vy = np.zeros(M, dtype=np.float64)
        if M >= 2:
            dx = np.diff(rx)
            dy = np.diff(ry)
            angles = np.arctan2(dy, dx)
            vx[:-1] = target_speed * np.cos(angles)
            vy[:-1] = target_speed * np.sin(angles)
            # Ramp down smoothly over the final few points toward rest
            ramp = min(5, M - 1)
            for k in range(ramp):
                idx = M - 1 - k
                scale = k / float(ramp)
                vx[idx] *= scale
                vy[idx] *= scale
        vx[-1] = 0.0
        vy[-1] = 0.0
        return np.column_stack([rx, ry, vx, vy])

    def compute_control(
        self,
        x_current: np.ndarray,
        x_ref_horizon: np.ndarray,
        u_warm: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve the box-constrained condensed MPC QP for the next N steps.

        Args:
            x_current: Current state [x, y, vx, vy].
            x_ref_horizon: Target reference states for steps 1..N, shape (N, 4).
            u_warm: Optional warm-start control sequence of shape (2*N,).

        Returns:
            (u0, u_opt_flat): First control input [ax, ay] and full optimal vector.
        """
        N = self.config.horizon
        x_ref_flat = np.asarray(x_ref_horizon, dtype=np.float64).reshape(4 * N)
        free_err = self._Sx @ np.asarray(x_current, dtype=np.float64) - x_ref_flat
        g = self._SuT_Q @ free_err

        u0_init = np.zeros(2 * N, dtype=np.float64) if u_warm is None else u_warm

        def obj_and_grad(U: np.ndarray) -> Tuple[float, np.ndarray]:
            HU = self._H @ U
            val = 0.5 * float(np.dot(U, HU)) + float(np.dot(g, U))
            grad = HU + g
            return val, grad

        res = minimize(
            obj_and_grad,
            x0=u0_init,
            method="L-BFGS-B",
            jac=True,
            bounds=self._bounds,
            options={"ftol": 1e-9, "maxiter": 100},
        )
        u_opt = np.clip(res.x, -self.config.u_max, self.config.u_max)
        return u_opt[:2].copy(), u_opt

    def track(
        self,
        waypoints_xy: np.ndarray,
        x_init: Optional[np.ndarray] = None,
        interpolation: str = "linear",
    ) -> MPCTrackResult:
        """Simulate closed-loop receding-horizon MPC tracking along waypoints."""
        ref = self.build_reference(
            waypoints_xy,
            interpolation_step=self.config.interpolation_step,
            target_speed=self.config.target_speed,
            interpolation=interpolation,
        )
        M = ref.shape[0]
        N = self.config.horizon
        dt = self.config.dt

        if x_init is None:
            x_curr = np.array([ref[0, 0], ref[0, 1], 0.0, 0.0], dtype=np.float64)
        else:
            x_curr = np.asarray(x_init, dtype=np.float64).copy()

        states = [x_curr.copy()]
        controls = []
        predicted_horizons = []
        tracking_errors = []

        target_idx = 0
        u_warm: Optional[np.ndarray] = None
        reached_goal = False
        max_steps = int(math.ceil(self.config.max_sim_time / dt))

        for _ in range(max_steps):
            # Advance closest reference index monotonically within a local search window
            search_end = min(M, target_idx + 15)
            window = ref[target_idx:search_end, :2]
            dists = np.hypot(window[:, 0] - x_curr[0], window[:, 1] - x_curr[1])
            best_rel = int(np.argmin(dists))
            target_idx = target_idx + best_rel
            tracking_errors.append(float(dists[best_rel]))

            # Build horizon reference for steps 1..N ahead of target_idx
            horizon_ref = np.empty((N, 4), dtype=np.float64)
            step_stride = max(1, int(round((self.config.target_speed * dt) / self.config.interpolation_step)))
            for i in range(N):
                ref_i = min(M - 1, target_idx + (i + 1) * step_stride)
                horizon_ref[i] = ref[ref_i]

            u_curr, u_opt = self.compute_control(x_curr, horizon_ref, u_warm=u_warm)
            # Record predicted lookahead XY trajectory for execution visualization
            pred_states = (self._Sx @ x_curr + self._Su @ u_opt).reshape(N, 4)
            horizon_xy = np.vstack([x_curr[:2], pred_states[:, :2]])
            predicted_horizons.append(horizon_xy)

            # Shift warm start for next step
            u_warm = np.concatenate([u_opt[2:], u_opt[-2:]])

            x_curr = self.A @ x_curr + self.B @ u_curr
            states.append(x_curr.copy())
            controls.append(u_curr)

            goal_dist = math.hypot(
                float(x_curr[0] - ref[-1, 0]), float(x_curr[1] - ref[-1, 1])
            )
            if goal_dist <= self.config.goal_tol and target_idx >= M - 5:
                reached_goal = True
                break

        states_arr = np.asarray(states, dtype=np.float64)
        controls_arr = (
            np.asarray(controls, dtype=np.float64)
            if controls
            else np.empty((0, 2), dtype=np.float64)
        )
        horizons_arr = (
            np.asarray(predicted_horizons, dtype=np.float64)
            if predicted_horizons
            else np.empty((0, N + 1, 2), dtype=np.float64)
        )
        mean_err = float(np.mean(tracking_errors)) if tracking_errors else 0.0
        max_err = float(np.max(tracking_errors)) if tracking_errors else 0.0

        return MPCTrackResult(
            reached_goal=reached_goal,
            states=states_arr,
            controls=controls_arr,
            reference=ref,
            mean_tracking_error=mean_err,
            max_tracking_error=max_err,
            predicted_horizons=horizons_arr,
            dt=dt,
        )
