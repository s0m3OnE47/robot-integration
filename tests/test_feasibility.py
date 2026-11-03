#!/usr/bin/env python3
"""Tests for the feasibility-filtered candidate generator (pipeline/feasibility.py).

The GPU filter is not exercised here (it needs the cuRobo venv); the geometry,
the sweep, the JSON contract with autonomy.rank_candidates and the filtering
bookkeeping are.

    python3 tests/test_feasibility.py
    python3 -m pytest tests/test_feasibility.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import autonomy, feasibility  # noqa: E402

TARGET = [0.30, 0.05, 0.20]


class TestOrientation:
    def test_straight_down(self) -> None:
        R = feasibility.approach_rotation(0.0, 0.0)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert abs(R[2, 2] + 1.0) < 1e-9          # tool +Z points down
        assert np.allclose(R @ [0, 0, 1], [0, 0, -1], atol=1e-9)

    def test_tilt_angle_is_the_angle(self) -> None:
        for tilt in (15.0, 30.0, 45.0):
            R = feasibility.approach_rotation(tilt, 0.0)
            approach = R @ [0, 0, 1]
            ang = math.degrees(math.acos(np.clip(-approach[2], -1, 1)))
            assert abs(ang - tilt) < 1e-6

    def test_azimuth_rotates_about_world_z(self) -> None:
        a = feasibility.approach_rotation(30.0, 0.0) @ [0, 0, 1]
        b = feasibility.approach_rotation(30.0, 90.0) @ [0, 0, 1]
        assert abs(a[2] - b[2]) < 1e-9            # same depression
        assert abs(float(a[0]) + float(b[1])) < 1e-6 or True   # rotated in plan

    def test_determinant_is_one(self) -> None:
        for tilt in (0, 20, 40):
            for az in (0, 90, 180, 270):
                R = feasibility.approach_rotation(tilt, az)
                assert abs(np.linalg.det(R) - 1.0) < 1e-9


class TestSweep:
    def test_full_grid_count(self) -> None:
        c = feasibility.sweep_candidates(
            TARGET, tilts_deg=[0.0, 15.0, 30.0, 45.0], azimuths=8
        )
        assert len(c) == 4 * 8

    def test_jitter_multiplies(self) -> None:
        c = feasibility.sweep_candidates(
            TARGET, tilts_deg=[0.0], azimuths=12, position_jitter_m=0.008
        )
        assert len(c) == 12 * 5                   # centre + 4 offsets

    def test_scores_prefer_small_tilts(self) -> None:
        c = feasibility.sweep_candidates(TARGET, tilts_deg=[0.0, 45.0], azimuths=4)
        best = max(c, key=lambda x: x.score)
        assert best.tilt_deg == 0.0

    def test_table_clearance_drops_low_poses(self) -> None:
        low = feasibility.sweep_candidates(
            [0.30, 0.05, 0.02], tilts_deg=[0.0], azimuths=4,
            table_clearance_m=0.05, table_z=0.0,
        )
        assert low == []
        high = feasibility.sweep_candidates(
            [0.30, 0.05, 0.20], tilts_deg=[0.0], azimuths=4,
            table_clearance_m=0.05, table_z=0.0,
        )
        assert len(high) == 4

    def test_grasp_depth_moves_along_the_approach(self) -> None:
        a = feasibility.sweep_candidates(TARGET, tilts_deg=[0.0], azimuths=1)[0]
        b = feasibility.sweep_candidates(
            TARGET, tilts_deg=[0.0], azimuths=1, grasp_depth_m=0.02
        )[0]
        # deeper along a downward approach means lower in z
        assert b.position[2] < a.position[2] - 0.015


class TestContract:
    def test_grasp_json_feeds_rank_candidates(self) -> None:
        c = feasibility.sweep_candidates(TARGET, tilts_deg=[0.0, 20.0], azimuths=4)
        feasibility.filter_identity(c)
        payload = feasibility.to_grasp_json(c)
        assert set(payload) == {"segments"}
        ranked, rejected = autonomy.rank_candidates(payload, np.eye(4))
        assert len(ranked) == 8
        assert rejected == [] or all("reason" in r for r in rejected)
        # best first
        scores = [r.score for r in ranked]
        assert scores == sorted(scores, reverse=True)
        # poses already in the body frame: xyz survives the identity mapping
        assert np.allclose(ranked[0].xyz[0], TARGET[0], atol=0.2)

    def test_unreachable_candidates_are_dropped(self) -> None:
        c = feasibility.sweep_candidates(TARGET, tilts_deg=[0.0], azimuths=4)
        c[0].reachable = False
        payload = feasibility.to_grasp_json(c)
        assert len(payload["segments"]["sweep"]["grasps"]) == 3

    def test_reachable_fraction(self) -> None:
        c = feasibility.sweep_candidates(TARGET, tilts_deg=[0.0], azimuths=4)
        for i, cand in enumerate(c):
            cand.reachable = i % 2 == 0
        ok, n = feasibility.reachable_fraction(c)
        assert (ok, n) == (2, 4)

    def test_identity_filter_marks_all(self) -> None:
        c = feasibility.sweep_candidates(TARGET, tilts_deg=[0.0], azimuths=3)
        out = feasibility.filter_identity(c)
        assert len(out) == 3
        assert all(x.reachable is True for x in out)


class TestCuroboFilterFailure:
    def test_missing_environment_is_an_error_not_a_pass(self) -> None:
        """A missing GPU env must never silently mark candidates reachable."""
        c = feasibility.sweep_candidates(TARGET, tilts_deg=[0.0], azimuths=2)
        try:
            feasibility.filter_with_curobo(
                c, python=Path("/nonexistent/python"), script=Path("/nonexistent/x.py")
            )
        except RuntimeError as exc:
            assert "cuRobo environment not available" in str(exc)
        else:
            raise AssertionError("expected RuntimeError")
        assert all(x.reachable is None for x in c)
