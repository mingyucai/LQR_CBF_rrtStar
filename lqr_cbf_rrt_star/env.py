"""2D workspace environment and exact geometric collision utilities."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lqr_cbf_rrt_star.config import CircleObstacle, RectangleObstacle


class Environment:
    """2D planning workspace with circular obstacles, rectangular obstacles, and bounds."""

    def __init__(
        self,
        x_range: Tuple[float, float] = (0.0, 50.0),
        y_range: Tuple[float, float] = (0.0, 30.0),
        circle_obstacles: Optional[Sequence[CircleObstacle]] = None,
        rectangle_obstacles: Optional[Sequence[RectangleObstacle]] = None,
        safety_margin: float = 0.5,
    ) -> None:
        if x_range[0] >= x_range[1] or y_range[0] >= y_range[1]:
            raise ValueError(f"Invalid workspace bounds: x={x_range}, y={y_range}")
        if safety_margin < 0:
            raise ValueError(f"safety_margin must be non-negative, got {safety_margin}")

        self.x_range: Tuple[float, float] = (float(x_range[0]), float(x_range[1]))
        self.y_range: Tuple[float, float] = (float(y_range[0]), float(y_range[1]))
        self.circle_obstacles: Tuple[CircleObstacle, ...] = tuple(circle_obstacles or ())
        self.rectangle_obstacles: Tuple[RectangleObstacle, ...] = tuple(
            rectangle_obstacles or ()
        )
        self.safety_margin: float = float(safety_margin)

        # Pre-pack circular obstacles as numpy arrays for fast vectorized queries
        if self.circle_obstacles:
            self._circle_centers = np.array(
                [[o.x, o.y] for o in self.circle_obstacles], dtype=np.float64
            )
            self._circle_radii = np.array(
                [o.radius for o in self.circle_obstacles], dtype=np.float64
            )
        else:
            self._circle_centers = np.empty((0, 2), dtype=np.float64)
            self._circle_radii = np.empty((0,), dtype=np.float64)

    @classmethod
    def default(cls, safety_margin: float = 0.5) -> "Environment":
        """Default 50x30 benchmark environment from the LQR-CBF-RRT* paper/repository."""
        circles = (
            CircleObstacle(7.0, 12.0, 3.0),
            CircleObstacle(46.0, 10.0, 2.0),
            CircleObstacle(25.0, 10.0, 3.0),
            CircleObstacle(15.0, 5.0, 2.0),
            CircleObstacle(15.0, 15.0, 2.0),
            CircleObstacle(37.0, 7.0, 3.0),
            CircleObstacle(37.0, 23.0, 3.0),
        )
        return cls(
            x_range=(0.0, 50.0),
            y_range=(0.0, 30.0),
            circle_obstacles=circles,
            rectangle_obstacles=(),
            safety_margin=safety_margin,
        )

    @classmethod
    def dense_benchmark(cls, safety_margin: float = 0.5) -> "Environment":
        """Tighter multi-obstacle navigation benchmark for stress testing."""
        circles = (
            CircleObstacle(7.0, 12.0, 3.0),
            CircleObstacle(15.0, 5.0, 2.5),
            CircleObstacle(15.0, 15.0, 2.5),
            CircleObstacle(22.0, 22.0, 3.0),
            CircleObstacle(25.0, 10.0, 3.0),
            CircleObstacle(32.0, 17.0, 2.5),
            CircleObstacle(37.0, 7.0, 3.0),
            CircleObstacle(37.0, 23.0, 3.0),
        )
        return cls(
            x_range=(0.0, 50.0),
            y_range=(0.0, 30.0),
            circle_obstacles=circles,
            rectangle_obstacles=(),
            safety_margin=safety_margin,
        )

    @property
    def circle_centers(self) -> np.ndarray:
        return self._circle_centers

    @property
    def circle_radii(self) -> np.ndarray:
        return self._circle_radii

    def is_within_bounds(
        self, x: float, y: float, margin: Optional[float] = None
    ) -> bool:
        """Return True if (x, y) is strictly inside workspace bounds with margin."""
        m = self.safety_margin if margin is None else margin
        return (
            self.x_range[0] + m <= x <= self.x_range[1] - m
            and self.y_range[0] + m <= y <= self.y_range[1] - m
        )

    def is_point_safe(
        self, x: float, y: float, margin: Optional[float] = None
    ) -> bool:
        """Return True if (x, y) is within bounds and clear of all obstacles."""
        m = self.safety_margin if margin is None else margin
        if not self.is_within_bounds(x, y, margin=m):
            return False

        if self._circle_centers.shape[0] > 0:
            dx = self._circle_centers[:, 0] - x
            dy = self._circle_centers[:, 1] - y
            dist_sq = dx * dx + dy * dy
            min_clear = self._circle_radii + m
            if np.any(dist_sq <= min_clear * min_clear):
                return False

        for rect in self.rectangle_obstacles:
            if (
                rect.x - m <= x <= rect.x + rect.width + m
                and rect.y - m <= y <= rect.y + rect.height + m
            ):
                return False

        return True

    @staticmethod
    def _segment_intersects_circle(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        cx: float,
        cy: float,
        radius: float,
    ) -> bool:
        """Exact intersection test between closed segment [p0, p1] and closed disk."""
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        seg_len_sq = dx * dx + dy * dy

        if seg_len_sq == 0.0:
            return (p0[0] - cx) ** 2 + (p0[1] - cy) ** 2 <= radius * radius

        t = ((cx - p0[0]) * dx + (cy - p0[1]) * dy) / seg_len_sq
        t = max(0.0, min(1.0, t))
        closest_x = p0[0] + t * dx
        closest_y = p0[1] + t * dy
        return (closest_x - cx) ** 2 + (closest_y - cy) ** 2 <= radius * radius

    @staticmethod
    def _segment_intersects_aabb(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
    ) -> bool:
        """Exact Kay-Kajiya slab intersection test between segment [p0, p1] and AABB."""
        t_min, t_max = 0.0, 1.0
        for coord0, coord1, bmin, bmax in (
            (p0[0], p1[0], xmin, xmax),
            (p0[1], p1[1], ymin, ymax),
        ):
            d = coord1 - coord0
            if abs(d) < 1e-12:
                if coord0 < bmin or coord0 > bmax:
                    return False
            else:
                inv_d = 1.0 / d
                t1 = (bmin - coord0) * inv_d
                t2 = (bmax - coord0) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return False
        return True

    def is_segment_safe(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        margin: Optional[float] = None,
    ) -> bool:
        """Return True if the entire line segment [p0, p1] is collision-free and in bounds."""
        m = self.safety_margin if margin is None else margin
        pt0 = (float(p0[0]), float(p0[1]))
        pt1 = (float(p1[0]), float(p1[1]))

        if not (self.is_within_bounds(*pt0, margin=m) and self.is_within_bounds(*pt1, margin=m)):
            return False

        for obs in self.circle_obstacles:
            if self._segment_intersects_circle(pt0, pt1, obs.x, obs.y, obs.radius + m):
                return False

        for rect in self.rectangle_obstacles:
            if self._segment_intersects_aabb(
                pt0,
                pt1,
                rect.x - m,
                rect.y - m,
                rect.x + rect.width + m,
                rect.y + rect.height + m,
            ):
                return False

        return True

    def is_trajectory_safe(
        self,
        positions: np.ndarray,
        margin: Optional[float] = None,
    ) -> bool:
        """Verify that every point and connecting segment in an (N, 2+) trajectory is safe."""
        if positions.shape[0] == 0:
            return True
        if positions.shape[0] == 1:
            return self.is_point_safe(float(positions[0, 0]), float(positions[0, 1]), margin=margin)
        for i in range(positions.shape[0] - 1):
            if not self.is_segment_safe(positions[i, :2], positions[i + 1, :2], margin=margin):
                return False
        return True

    def min_clearance(self, positions: np.ndarray) -> float:
        """Compute minimum signed Euclidean clearance from obstacles and workspace walls.

        Positive values indicate safe clearance; negative values indicate penetration.
        """
        pts = np.atleast_2d(positions)[:, :2]
        wall_clearance = np.minimum.reduce(
            [
                pts[:, 0] - self.x_range[0],
                self.x_range[1] - pts[:, 0],
                pts[:, 1] - self.y_range[0],
                self.y_range[1] - pts[:, 1],
            ]
        )
        min_clear = float(np.min(wall_clearance))

        if self._circle_centers.shape[0] > 0:
            diff = pts[:, None, :] - self._circle_centers[None, :, :]
            dists = np.hypot(diff[:, :, 0], diff[:, :, 1]) - self._circle_radii[None, :]
            min_clear = min(min_clear, float(np.min(dists)))

        for rect in self.rectangle_obstacles:
            dx = np.maximum(np.maximum(rect.x - pts[:, 0], 0.0), pts[:, 0] - (rect.x + rect.width))
            dy = np.maximum(np.maximum(rect.y - pts[:, 1], 0.0), pts[:, 1] - (rect.y + rect.height))
            outside_dist = np.hypot(dx, dy)
            inside = (
                (pts[:, 0] >= rect.x)
                & (pts[:, 0] <= rect.x + rect.width)
                & (pts[:, 1] >= rect.y)
                & (pts[:, 1] <= rect.y + rect.height)
            )
            if np.any(inside):
                pen_x = np.minimum(pts[inside, 0] - rect.x, rect.x + rect.width - pts[inside, 0])
                pen_y = np.minimum(pts[inside, 1] - rect.y, rect.y + rect.height - pts[inside, 1])
                inside_dist = -np.minimum(pen_x, pen_y)
                min_clear = min(min_clear, float(np.min(inside_dist)))
            if np.any(~inside):
                min_clear = min(min_clear, float(np.min(outside_dist[~inside])))

        return min_clear

    def find_nearby_circles(
        self, x: float, y: float, sensing_radius: float
    ) -> np.ndarray:
        """Return indices of circular obstacles whose center is within sensing_radius."""
        if self._circle_centers.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)
        dx = self._circle_centers[:, 0] - x
        dy = self._circle_centers[:, 1] - y
        mask = (dx * dx + dy * dy) <= sensing_radius * sensing_radius
        return np.flatnonzero(mask)
