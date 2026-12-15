"""LQR-CBF-RRT*: Safe and optimal kinodynamic motion planning."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import time
from typing import Callable, List, Optional, Sequence, Set, Tuple

import numpy as np

from lqr_cbf_rrt_star.adaptive_sampling import CEMAdaptiveSampler
from lqr_cbf_rrt_star.cbf import CBFSafetyFilter
from lqr_cbf_rrt_star.config import PlannerConfig, PlanningSnapshot, PlanResult, SteerResult
from lqr_cbf_rrt_star.dynamics import DynamicalModel, create_model
from lqr_cbf_rrt_star.env import Environment
from lqr_cbf_rrt_star.lqr_planner import LQRSteerer

logger = logging.getLogger(__name__)


@dataclass
class TreeNode:
    """Node in the LQR-CBF-RRT* search tree."""

    index: int
    state: np.ndarray
    parent: Optional["TreeNode"] = None
    children: Set[int] = field(default_factory=set)
    cost: float = 0.0
    path_length: float = 0.0
    edge_states: Optional[np.ndarray] = None  # shape (T+1, state_dim)
    edge_controls: Optional[np.ndarray] = None  # shape (T, control_dim)

    @property
    def x(self) -> float:
        return float(self.state[0])

    @property
    def y(self) -> float:
        return float(self.state[1])


class LQRCBFRRTStar:
    """Production LQR-CBF-RRT* motion planner.

    Combines RRT* asymptotic optimality with discrete-time LQR steering, hash-table
    gain caching, QP-free CBF/HOCBF safety verification, and optional CEM-KDE
    adaptive importance sampling.
    """

    def __init__(
        self,
        start: Sequence[float],
        goal: Sequence[float],
        env: Optional[Environment] = None,
        config: Optional[PlannerConfig] = None,
    ) -> None:
        self.config = config or PlannerConfig()
        self.env = env or Environment.default(safety_margin=self.config.cbf.safety_margin)
        self.model: DynamicalModel = create_model(self.config.system_type, self.config.lqr)
        self.cbf_filter = CBFSafetyFilter(self.env, self.config.cbf)
        self.steerer = LQRSteerer(self.model, self.cbf_filter, self.config.lqr)
        self.adaptive_sampler = CEMAdaptiveSampler(self.env, self.config.adaptive_sampling)
        self.rng = np.random.default_rng(self.config.seed)

        self.start_state, _ = self._parse_endpoint(start, reference=None)
        self.goal_state, self._goal_heading_specified = self._parse_endpoint(
            goal, reference=self.start_state
        )

        margin = self.config.cbf.safety_margin
        if not self.env.is_point_safe(
            float(self.start_state[0]), float(self.start_state[1]), margin=margin
        ):
            raise ValueError(
                f"Start position ({self.start_state[0]}, {self.start_state[1]}) is in collision or out of bounds"
            )
        if not self.env.is_point_safe(
            float(self.goal_state[0]), float(self.goal_state[1]), margin=margin
        ):
            raise ValueError(
                f"Goal position ({self.goal_state[0]}, {self.goal_state[1]}) is in collision or out of bounds"
            )

        self.nodes: List[TreeNode] = []
        self._pos_capacity = max(256, self.config.max_iter + 16)
        self._positions = np.empty((self._pos_capacity, 2), dtype=np.float64)
        self._goal_trajectories_found = 0
        self._init_tree()

    def _parse_endpoint(
        self,
        endpoint: Sequence[float],
        reference: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(endpoint, dtype=np.float64).ravel()
        if arr.size == self.model.state_dim:
            return arr.copy(), True
        if arr.size == 2:
            return self.model.make_state(float(arr[0]), float(arr[1]), reference=reference), False
        raise ValueError(
            f"Endpoint must have length 2 or {self.model.state_dim}, got {arr.size}"
        )

    def _init_tree(self) -> None:
        root = TreeNode(index=0, state=self.start_state.copy(), parent=None, cost=0.0, path_length=0.0)
        self.nodes = [root]
        self._positions[0, 0] = root.x
        self._positions[0, 1] = root.y
        self._goal_trajectories_found = 0

    def _append_node(self, node: TreeNode) -> None:
        idx = len(self.nodes)
        node.index = idx
        if idx >= self._pos_capacity:
            new_cap = self._pos_capacity * 2
            new_pos = np.empty((new_cap, 2), dtype=np.float64)
            new_pos[: self._pos_capacity] = self._positions
            self._positions = new_pos
            self._pos_capacity = new_cap
        self._positions[idx, 0] = node.x
        self._positions[idx, 1] = node.y
        self.nodes.append(node)

    def _sample_point(self) -> Tuple[float, float, bool]:
        """Sample a target 2D point (x, y, is_goal)."""
        if self.rng.random() < self.config.goal_sample_rate:
            return float(self.goal_state[0]), float(self.goal_state[1]), True

        if (
            self.config.adaptive_sampling.enabled
            and self.adaptive_sampler.is_ready
            and self.rng.random() < self.config.adaptive_sampling.ce_prob
        ):
            pt = self.adaptive_sampler.sample(self.rng)
            if pt is not None:
                return pt[0], pt[1], False

        m = self.config.cbf.safety_margin
        x = float(self.rng.uniform(self.env.x_range[0] + m, self.env.x_range[1] - m))
        y = float(self.rng.uniform(self.env.y_range[0] + m, self.env.y_range[1] - m))
        return x, y, False

    def _nearest_node(self, x: float, y: float) -> TreeNode:
        """Find tree node with minimum Euclidean 2D distance to (x, y)."""
        n = len(self.nodes)
        pts = self._positions[:n]
        dx = pts[:, 0] - x
        dy = pts[:, 1] - y
        idx = int(np.argmin(dx * dx + dy * dy))
        return self.nodes[idx]

    def _near_neighbor_indices(self, x: float, y: float) -> List[int]:
        """Return indices of tree nodes within the RRT* rewiring radius."""
        n = len(self.nodes)
        r = min(
            self.config.search_radius * math.sqrt(math.log(n + 1) / (n + 1)),
            self.config.step_len,
        )
        pts = self._positions[:n]
        dx = pts[:, 0] - x
        dy = pts[:, 1] - y
        dist_sq = dx * dx + dy * dy
        return np.flatnonzero(dist_sq <= r * r).tolist()

    def _goal_state_from(self, from_state: np.ndarray) -> np.ndarray:
        """Build the goal target state when steering from ``from_state``."""
        if self._goal_heading_specified:
            return self.goal_state.copy()
        return self.model.target_state_for_steering(
            from_state,
            (float(self.goal_state[0]), float(self.goal_state[1])),
            exact_goal_state=None,
        )

    def _steer_toward(
        self,
        node_near: TreeNode,
        rx: float,
        ry: float,
        is_goal: bool,
    ) -> Optional[SteerResult]:
        """Steer from node_near toward (rx, ry), clipped to step_len."""
        dx = rx - node_near.x
        dy = ry - node_near.y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return None

        clipped = dist > self.config.step_len
        if clipped:
            scale = self.config.step_len / dist
            tx = node_near.x + dx * scale
            ty = node_near.y + dy * scale
            target = self.model.target_state_for_steering(node_near.state, (tx, ty))
        else:
            if is_goal:
                target = self._goal_state_from(node_near.state)
            else:
                target = self.model.target_state_for_steering(node_near.state, (rx, ry))

        res = self.steerer.steer(
            node_near.state,
            target,
            cbf_check=True,
            solve_qp=self.config.solve_qp,
        )
        if res.num_steps == 0 or res.path_length < self.config.min_edge_length:
            return None
        return res

    def _choose_parent(
        self,
        node_near: TreeNode,
        initial_steer: SteerResult,
        neighbor_indices: List[int],
    ) -> Tuple[TreeNode, SteerResult]:
        """Select lowest-cost CBF-safe parent among node_near and near neighbors."""
        best_parent = node_near
        best_steer = initial_steer
        best_cost = node_near.cost + initial_steer.total_cost
        target_state = initial_steer.final_state

        for idx in neighbor_indices:
            nb = self.nodes[idx]
            if nb.index == node_near.index:
                continue

            # Exact lower-bound pruning using Euclidean triangle inequality
            lb_dist = math.hypot(
                float(target_state[0] - nb.x), float(target_state[1] - nb.y)
            )
            if nb.cost + lb_dist >= best_cost:
                continue

            cand = self.steerer.steer(
                nb.state,
                target_state,
                cbf_check=True,
                solve_qp=self.config.solve_qp,
            )
            if cand.reached and (nb.cost + cand.total_cost) < best_cost - 1e-9:
                best_parent = nb
                best_steer = cand
                best_cost = nb.cost + cand.total_cost

        return best_parent, best_steer

    @staticmethod
    def _is_ancestor(candidate_ancestor: TreeNode, node: TreeNode) -> bool:
        """Return True if candidate_ancestor lies on the path from root to node."""
        curr: Optional[TreeNode] = node
        while curr is not None:
            if curr.index == candidate_ancestor.index:
                return True
            curr = curr.parent
        return False

    def _propagate_cost_delta(
        self, root_node: TreeNode, cost_delta: float, len_delta: float
    ) -> None:
        """Iteratively propagate cost and path-length changes down a rewired subtree."""
        queue = deque(root_node.children)
        while queue:
            child_idx = queue.popleft()
            child = self.nodes[child_idx]
            child.cost += cost_delta
            child.path_length += len_delta
            queue.extend(child.children)

    def _rewire(self, node_new: TreeNode, neighbor_indices: List[int]) -> None:
        """Rewire near neighbors through node_new whenever a lower-cost safe path exists."""
        for idx in neighbor_indices:
            nb = self.nodes[idx]
            if nb.parent is None or nb.index == node_new.index:
                continue
            if node_new.parent is not None and nb.index == node_new.parent.index:
                continue

            # Lower-bound pruning
            lb_dist = math.hypot(nb.x - node_new.x, nb.y - node_new.y)
            if node_new.cost + lb_dist >= nb.cost - 1e-9:
                continue

            # Guard against cycles
            if self._is_ancestor(nb, node_new):
                continue

            cand = self.steerer.steer(
                node_new.state,
                nb.state,
                cbf_check=True,
                solve_qp=self.config.solve_qp,
            )
            new_cost = node_new.cost + cand.total_cost
            if cand.reached and new_cost < nb.cost - 1e-9:
                old_parent = nb.parent
                old_parent.children.discard(nb.index)

                cost_delta = new_cost - nb.cost
                new_len = node_new.path_length + cand.path_length
                len_delta = new_len - nb.path_length

                nb.parent = node_new
                node_new.children.add(nb.index)
                nb.cost = new_cost
                nb.path_length = new_len
                nb.edge_states = cand.states
                nb.edge_controls = cand.controls

                self._propagate_cost_delta(nb, cost_delta, len_delta)

    def _backtrack_xy(self, node: TreeNode, tail_states: np.ndarray) -> np.ndarray:
        """Reconstruct 2D (x, y) trajectory from root to node plus tail_states."""
        segments: List[np.ndarray] = [tail_states[:, :2]]
        curr: Optional[TreeNode] = node
        while curr is not None and curr.parent is not None:
            if curr.edge_states is not None:
                segments.append(curr.edge_states[:-1, :2])
            curr = curr.parent
        segments.reverse()
        return np.vstack(segments)

    def _try_extend_to_goal_for_cem(self, node_new: TreeNode) -> None:
        """Attempt direct LQR-CBF connection to goal to harvest elite trajectories for CEM."""
        dist = math.hypot(
            float(self.goal_state[0]) - node_new.x,
            float(self.goal_state[1]) - node_new.y,
        )
        within_goal_region = dist <= self.config.goal_radius
        if not within_goal_region:
            if self.rng.random() > self.config.adaptive_sampling.goal_extend_prob:
                return

        target_goal = self._goal_state_from(node_new.state)
        goal_steer = self.steerer.steer(
            node_new.state,
            target_goal,
            cbf_check=True,
            solve_qp=self.config.solve_qp,
        )
        if goal_steer.reached:
            self._goal_trajectories_found += 1
            total_cost = node_new.cost + goal_steer.total_cost
            traj_xy = self._backtrack_xy(node_new, goal_steer.states)
            self.adaptive_sampler.add_trajectory(total_cost, traj_xy)

    def _find_best_goal_connection(self) -> Optional[Tuple[TreeNode, SteerResult]]:
        """Find the tree node inside goal_radius yielding the lowest-cost safe path to goal."""
        n = len(self.nodes)
        pts = self._positions[:n]
        dx = pts[:, 0] - float(self.goal_state[0])
        dy = pts[:, 1] - float(self.goal_state[1])
        dists = np.hypot(dx, dy)

        candidates = np.flatnonzero(dists <= self.config.goal_radius)
        if candidates.size == 0:
            # Fallback: try the 5 closest nodes in case step_len > goal_radius
            order = np.argsort(dists)[: min(5, n)]
            candidates = order

        # Sort by optimistic total cost (node.cost + Euclidean distance to goal)
        sorted_candidates = sorted(
            candidates.tolist(),
            key=lambda i: self.nodes[i].cost + float(dists[i]),
        )

        best_node: Optional[TreeNode] = None
        best_steer: Optional[SteerResult] = None
        best_cost = float("inf")

        for idx in sorted_candidates:
            node = self.nodes[idx]
            if node.cost + float(dists[idx]) >= best_cost:
                break

            target_goal = self._goal_state_from(node.state)
            res = self.steerer.steer(
                node.state,
                target_goal,
                cbf_check=True,
                solve_qp=self.config.solve_qp,
            )
            if res.reached:
                total = node.cost + res.total_cost
                if total < best_cost:
                    best_cost = total
                    best_node = node
                    best_steer = res

        if best_node is None or best_steer is None:
            return None
        return best_node, best_steer

    def _extract_solution(
        self, goal_parent: TreeNode, goal_steer: SteerResult
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Extract chronological waypoints, continuous trajectory, controls, length, and cost."""
        chain: List[TreeNode] = []
        curr: Optional[TreeNode] = goal_parent
        while curr is not None:
            chain.append(curr)
            curr = curr.parent
        chain.reverse()

        waypoints_list: List[np.ndarray] = [n.state.copy() for n in chain]
        traj_segments: List[np.ndarray] = []
        ctrl_segments: List[np.ndarray] = []

        for node in chain[1:]:
            if node.edge_states is not None and node.edge_controls is not None:
                if not traj_segments:
                    traj_segments.append(node.edge_states)
                else:
                    traj_segments.append(node.edge_states[1:])
                if node.edge_controls.shape[0] > 0:
                    ctrl_segments.append(node.edge_controls)

        if goal_steer.num_steps > 0:
            waypoints_list.append(goal_steer.final_state.copy())
            if not traj_segments:
                traj_segments.append(goal_steer.states)
            else:
                traj_segments.append(goal_steer.states[1:])
            ctrl_segments.append(goal_steer.controls)
        elif not traj_segments:
            traj_segments.append(goal_parent.state.reshape(1, -1))

        waypoints = np.vstack(waypoints_list)
        trajectory = np.vstack(traj_segments)
        controls = (
            np.vstack(ctrl_segments)
            if ctrl_segments
            else np.empty((0, self.model.control_dim), dtype=np.float64)
        )

        diffs = np.diff(trajectory[:, :2], axis=0)
        path_length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if diffs.shape[0] > 0 else 0.0
        total_cost = goal_parent.cost + goal_steer.total_cost

        return waypoints, trajectory, controls, path_length, total_cost

    def _build_snapshot(
        self,
        iteration: int,
        elapsed: float,
        cost_history: List[Tuple[int, float, float]],
        incumbent: Optional[Tuple[TreeNode, SteerResult]],
    ) -> PlanningSnapshot:
        """Build a lightweight snapshot of the current tree and incumbent solution."""
        edges: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        edge_costs: List[float] = []
        for node in self.nodes[1:]:
            if node.parent is not None:
                edges.append(((node.parent.x, node.parent.y), (node.x, node.y)))
                edge_costs.append(node.cost)

        edge_segments = (
            np.asarray(edges, dtype=np.float64)
            if edges
            else np.empty((0, 2, 2), dtype=np.float64)
        )
        edge_costs_arr = np.asarray(edge_costs, dtype=np.float64)

        best_traj: Optional[np.ndarray] = None
        best_wps: Optional[np.ndarray] = None
        best_len = float("inf")
        best_cost = float("inf")
        if incumbent is not None:
            best_wps, best_traj, _, best_len, best_cost = self._extract_solution(
                incumbent[0], incumbent[1]
            )

        kde_grid = (
            self.adaptive_sampler.evaluate_grid_density()
            if self.config.adaptive_sampling.enabled and self.adaptive_sampler.is_ready
            else None
        )

        return PlanningSnapshot(
            iteration=iteration,
            max_iter=self.config.max_iter,
            tree_size=len(self.nodes),
            elapsed_seconds=elapsed,
            edge_segments=edge_segments,
            edge_costs=edge_costs_arr,
            best_trajectory=best_traj,
            best_waypoints=best_wps,
            best_path_length=best_len,
            best_cost=best_cost,
            cost_history=tuple(cost_history),
            gain_cache_hits=self.steerer.cache_hits,
            gain_cache_misses=self.steerer.cache_misses,
            goal_trajectories_found=self._goal_trajectories_found,
            kde_grid=kde_grid,
        )

    def plan(
        self,
        on_progress: Optional[Callable[[PlanningSnapshot], None]] = None,
        progress_interval: int = 25,
        record_history: bool = True,
    ) -> PlanResult:
        """Run LQR-CBF-RRT* planning for ``config.max_iter`` iterations.

        Args:
            on_progress: Optional callback invoked every ``progress_interval`` iterations
                and upon completion with a ``PlanningSnapshot`` for live visualization or telemetry.
            progress_interval: Number of iterations between progress snapshots.
            record_history: Whether to record periodic incumbent cost convergence points.
        """
        t0 = time.perf_counter()
        self.steerer.reset_cache_stats()
        cost_history: List[Tuple[int, float, float]] = []
        history_interval = (
            max(1, progress_interval)
            if on_progress is not None
            else max(25, self.config.max_iter // 16)
        )

        for k in range(self.config.max_iter):
            rx, ry, is_goal = self._sample_point()
            node_near = self._nearest_node(rx, ry)
            steer_res = self._steer_toward(node_near, rx, ry, is_goal=is_goal)

            if steer_res is not None:
                new_state = steer_res.final_state
                neighbor_indices = self._near_neighbor_indices(
                    float(new_state[0]), float(new_state[1])
                )

                best_parent, best_steer = self._choose_parent(
                    node_near, steer_res, neighbor_indices
                )

                node_new = TreeNode(
                    index=-1,
                    state=best_steer.final_state.copy(),
                    parent=best_parent,
                    cost=best_parent.cost + best_steer.total_cost,
                    path_length=best_parent.path_length + best_steer.path_length,
                    edge_states=best_steer.states,
                    edge_controls=best_steer.controls,
                )
                self._append_node(node_new)
                best_parent.children.add(node_new.index)

                if neighbor_indices:
                    self._rewire(node_new, neighbor_indices)

                if self.config.adaptive_sampling.enabled:
                    self._try_extend_to_goal_for_cem(node_new)

            iter_num = k + 1
            should_emit = on_progress is not None and (
                iter_num == 1 or iter_num % max(1, progress_interval) == 0
            )
            should_record = record_history and (iter_num % history_interval == 0)

            if should_emit or should_record:
                incumbent = self._find_best_goal_connection()
                if incumbent is not None:
                    inc_len = incumbent[0].path_length + incumbent[1].path_length
                    inc_cost = incumbent[0].cost + incumbent[1].total_cost
                    if not cost_history or cost_history[-1][0] != iter_num:
                        cost_history.append((iter_num, inc_len, inc_cost))
                if should_emit and on_progress is not None:
                    snap = self._build_snapshot(
                        iteration=iter_num,
                        elapsed=time.perf_counter() - t0,
                        cost_history=cost_history,
                        incumbent=incumbent,
                    )
                    on_progress(snap)

            if iter_num % 250 == 0:
                logger.debug(
                    "Iteration %d/%d | tree=%d | cache_hits=%d | cache_misses=%d",
                    iter_num,
                    self.config.max_iter,
                    len(self.nodes),
                    self.steerer.cache_hits,
                    self.steerer.cache_misses,
                )

        best_goal = self._find_best_goal_connection()
        elapsed = time.perf_counter() - t0

        if best_goal is not None:
            final_len = best_goal[0].path_length + best_goal[1].path_length
            final_cost = best_goal[0].cost + best_goal[1].total_cost
            if not cost_history or cost_history[-1][0] != self.config.max_iter:
                cost_history.append((self.config.max_iter, final_len, final_cost))

        if on_progress is not None:
            on_progress(
                self._build_snapshot(
                    iteration=self.config.max_iter,
                    elapsed=elapsed,
                    cost_history=cost_history,
                    incumbent=best_goal,
                )
            )

        if best_goal is None:
            return PlanResult(
                success=False,
                waypoints=np.empty((0, self.model.state_dim), dtype=np.float64),
                trajectory=np.empty((0, self.model.state_dim), dtype=np.float64),
                controls=np.empty((0, self.model.control_dim), dtype=np.float64),
                path_length=float("inf"),
                total_cost=float("inf"),
                iterations=self.config.max_iter,
                tree_size=len(self.nodes),
                elapsed_seconds=elapsed,
                gain_cache_hits=self.steerer.cache_hits,
                gain_cache_misses=self.steerer.cache_misses,
                goal_trajectories_found=self._goal_trajectories_found,
                cost_history=tuple(cost_history),
            )

        goal_parent, goal_steer = best_goal
        waypoints, trajectory, controls, path_length, total_cost = self._extract_solution(
            goal_parent, goal_steer
        )

        return PlanResult(
            success=True,
            waypoints=waypoints,
            trajectory=trajectory,
            controls=controls,
            path_length=path_length,
            total_cost=total_cost,
            iterations=self.config.max_iter,
            tree_size=len(self.nodes),
            elapsed_seconds=elapsed,
            gain_cache_hits=self.steerer.cache_hits,
            gain_cache_misses=self.steerer.cache_misses,
            goal_trajectories_found=self._goal_trajectories_found,
            cost_history=tuple(cost_history),
        )
