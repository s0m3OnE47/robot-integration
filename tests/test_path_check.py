#!/usr/bin/env python3
"""Tests for the path clearance gate (pipeline/path_check.py).

No ROS: the robot's swept volume comes from the URDF and the obstacles are
plain dataclasses.

    python3 tests/test_path_check.py
    python3 -m pytest tests/test_path_check.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.obstacles import Obstacle, RobotModel  # noqa: E402
from pipeline.path_check import (  # noqa: E402
    PathCollisionError,
    assert_path_clear,
    capsule_points,
    check_path,
    point_box_distance,
    point_cylinder_distance,
)

Q0 = np.zeros(7)
Q1 = np.array([0.1, 0.3, 0.0, 0.6, 0.0, 0.0, 0.0])
PATH = [Q0, Q1]


def far_box() -> Obstacle:
    return Obstacle("far", "box", (1.5, 1.5, 0.5), (0.2, 0.2, 0.2))


def box_at(link: str, size: float = 0.10) -> Obstacle:
    p = RobotModel().forward({})[link][:3, 3]
    return Obstacle(f"at_{link}", "box", tuple(p), (size, size, size))


class TestGeometry:
    def test_point_box_distance(self) -> None:
        d = point_box_distance(np.array([[0.0, 0.0, 0.0]]), (0, 0, 0), (0.2, 0.2, 0.2))
        assert abs(float(d[0])) < 1e-9                     # inside
        d = point_box_distance(np.array([[0.3, 0.0, 0.0]]), (0, 0, 0), (0.2, 0.2, 0.2))
        assert abs(float(d[0]) - 0.2) < 1e-9               # 0.1 outside the face

    def test_point_cylinder_distance(self) -> None:
        d = point_cylinder_distance(np.array([[0.0, 0.0, 0.0]]), (0, 0, 0), 0.1, 0.2)
        assert abs(float(d[0])) < 1e-9
        d = point_cylinder_distance(np.array([[0.15, 0.0, 0.0]]), (0, 0, 0), 0.1, 0.2)
        assert abs(float(d[0]) - 0.05) < 1e-9

    def test_capsule_points_include_ends(self) -> None:
        a, b = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])
        pts = capsule_points(a, b, 0.01)
        assert np.allclose(pts[0], a) and np.allclose(pts[-1], b)
        assert len(pts) >= 11


class TestCheck:
    def test_clear_path_passes(self) -> None:
        r = check_path(PATH, [far_box()])
        assert r.ok
        assert r.min_clearance_m > 1.0
        assert r.n_waypoints == 2

    def test_obstacle_on_the_arm_fails(self) -> None:
        r = check_path(PATH, [box_at("openarm_left_link4")])
        assert not r.ok
        assert r.worst is not None
        assert r.min_clearance_m < 0.02
        assert "threshold" in r.reason

    def test_reports_which_waypoint(self) -> None:
        # obstacle at the link4 position *of the second waypoint only*
        p = RobotModel().forward(
            {f"openarm_left_joint{i + 1}": v for i, v in enumerate(Q1)}
        )["openarm_left_link4"][:3, 3]
        obstacle = Obstacle("late", "box", tuple(p), (0.08, 0.08, 0.08))
        r = check_path(PATH, [obstacle])
        assert not r.ok
        assert r.worst is not None
        assert r.worst.waypoint == 1
        assert r.per_waypoint_m[0] > r.per_waypoint_m[1]

    def test_threshold_is_respected(self) -> None:
        # the far box sits 1.5 m away, so a 0.5 m threshold still passes; a
        # 2 m threshold must refuse
        assert check_path(PATH, [far_box()], threshold_m=0.5).ok
        r = check_path(PATH, [far_box()], threshold_m=2.0)
        assert not r.ok
        assert r.threshold_m == 2.0

    def test_empty_world_refuses(self) -> None:
        r = check_path(PATH, [])
        assert not r.ok
        assert "empty scene" in r.reason

    def test_empty_trajectory_refuses(self) -> None:
        r = check_path([], [far_box()])
        assert not r.ok
        assert "empty trajectory" in r.reason

    def test_cylinder_obstacle(self) -> None:
        p = RobotModel().forward({})["openarm_left_link3"][:3, 3]
        cyl = Obstacle("cyl", "cylinder", tuple(p), radius=0.06, height=0.2)
        r = check_path(PATH, [cyl])
        assert not r.ok

    def test_assert_raises(self) -> None:
        try:
            assert_path_clear(PATH, [box_at("openarm_left_link3")])
        except PathCollisionError as exc:
            assert "threshold" in str(exc)
        else:
            raise AssertionError("expected PathCollisionError")

    def test_dict_joint_states_accepted(self) -> None:
        as_dict = [
            {f"openarm_left_joint{i + 1}": v for i, v in enumerate(Q0)},
            {f"openarm_left_joint{i + 1}": v for i, v in enumerate(Q1)},
        ]
        r = check_path(as_dict, [far_box()])
        assert r.ok
        assert r.n_waypoints == 2
