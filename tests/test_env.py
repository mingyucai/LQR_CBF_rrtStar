"""Unit tests for workspace Environment and exact geometric collision checks."""

import numpy as np
import pytest

from lqr_cbf_rrt_star.config import CircleObstacle, RectangleObstacle
from lqr_cbf_rrt_star.env import Environment


def test_invalid_obstacle_and_env_parameters():
    with pytest.raises(ValueError):
        CircleObstacle(0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        CircleObstacle(0.0, 0.0, -1.0)
    with pytest.raises(ValueError):
        RectangleObstacle(0.0, 0.0, -2.0, 1.0)
    with pytest.raises(ValueError):
        Environment(x_range=(10.0, 5.0))
    with pytest.raises(ValueError):
        Environment(safety_margin=-0.1)


def test_point_safety_and_bounds():
    env = Environment(
        x_range=(0.0, 20.0),
        y_range=(0.0, 10.0),
        circle_obstacles=[CircleObstacle(10.0, 5.0, 2.0)],
        rectangle_obstacles=[RectangleObstacle(2.0, 2.0, 3.0, 2.0)],
        safety_margin=0.5,
    )
    # Inside bounds and clear
    assert env.is_point_safe(1.0, 1.0)
    assert env.is_point_safe(15.0, 5.0)
    # Violating workspace boundary margin
    assert not env.is_point_safe(0.3, 5.0)
    assert not env.is_point_safe(19.6, 5.0)
    # Inside circle + margin (r_eff = 2.5)
    assert not env.is_point_safe(10.0, 5.0)
    assert not env.is_point_safe(12.4, 5.0)
    assert env.is_point_safe(12.6, 5.0)
    # Inside inflated rectangle [1.5, 5.5] x [1.5, 4.5]
    assert not env.is_point_safe(1.6, 3.0)
    assert not env.is_point_safe(5.4, 4.4)
    assert env.is_point_safe(6.0, 3.0)


def test_segment_circle_intersection():
    env = Environment(
        x_range=(0.0, 20.0),
        y_range=(0.0, 20.0),
        circle_obstacles=[CircleObstacle(10.0, 10.0, 2.0)],
        safety_margin=0.5,
    )
    # Chord passing straight through center even though both endpoints are safe
    assert not env.is_segment_safe((5.0, 10.0), (15.0, 10.0))
    # Segment grazing within inflated radius (y = 12.4 -> dist 2.4 <= 2.5)
    assert not env.is_segment_safe((5.0, 12.4), (15.0, 12.4))
    # Segment safely above (y = 13.0 -> dist 3.0 > 2.5)
    assert env.is_segment_safe((5.0, 13.0), (15.0, 13.0))
    # Segment pointing away from obstacle (must NOT report false collision)
    assert env.is_segment_safe((5.0, 10.0), (2.0, 10.0))
    # Degenerate zero-length segment
    assert env.is_segment_safe((5.0, 10.0), (5.0, 10.0))
    assert not env.is_segment_safe((10.0, 10.0), (10.0, 10.0))


def test_segment_rectangle_intersection_regression():
    """Verify Kay-Kajiya slab test handles rays pointing away and diagonal crossings."""
    env = Environment(
        x_range=(0.0, 20.0),
        y_range=(0.0, 20.0),
        rectangle_obstacles=[RectangleObstacle(8.0, 8.0, 4.0, 4.0)],
        safety_margin=0.5,
    )
    # Diagonal crossing through rectangle
    assert not env.is_segment_safe((5.0, 5.0), (15.0, 15.0))
    # Ray pointing directly away from rectangle along the same line (regression for old np.cross bug)
    assert env.is_segment_safe((5.0, 5.0), (2.0, 2.0))
    # Parallel horizontal miss above rectangle (rect top + margin = 12.5)
    assert env.is_segment_safe((5.0, 13.0), (15.0, 13.0))
    assert not env.is_segment_safe((5.0, 12.4), (15.0, 12.4))


def test_min_clearance_signed_distance():
    env = Environment(
        x_range=(0.0, 20.0),
        y_range=(0.0, 20.0),
        circle_obstacles=[CircleObstacle(10.0, 10.0, 2.0)],
        safety_margin=0.0,
    )
    assert env.min_clearance(np.array([[10.0, 13.5]])) == pytest.approx(1.5, abs=1e-9)
    assert env.min_clearance(np.array([[10.0, 12.0]])) == pytest.approx(0.0, abs=1e-9)
    assert env.min_clearance(np.array([[10.0, 11.0]])) == pytest.approx(-1.0, abs=1e-9)
    assert env.min_clearance(np.array([[0.8, 10.0]])) == pytest.approx(0.8, abs=1e-9)
