"""numpy rotation helpers == scipy (the ROS python has no scipy)."""

import numpy as np
import pytest

from pipeline.rotations import R_to_quat_xyzw, rpy_to_R

scipy_rot = pytest.importorskip("scipy.spatial.transform").Rotation


def _same_rotation(q1, q2):
    return abs(abs(float(np.dot(q1, q2))) - 1.0) < 1e-9


def test_random_matrices_match_scipy():
    rng = np.random.default_rng(0)
    for R in scipy_rot.random(500, random_state=1).as_matrix():
        assert _same_rotation(R_to_quat_xyzw(R), scipy_rot.from_matrix(R).as_quat())


@pytest.mark.parametrize("R", [np.eye(3), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]),
                               np.diag([-1.0, -1.0, 1.0])])
def test_singular_cases(R):
    assert _same_rotation(R_to_quat_xyzw(R), scipy_rot.from_matrix(R).as_quat())


def test_rpy_matches_scipy_xyz():
    rng = np.random.default_rng(2)
    for rpy in rng.uniform(-3.1, 3.1, (200, 3)):
        assert np.allclose(rpy_to_R(rpy), scipy_rot.from_euler("xyz", rpy).as_matrix(), atol=1e-12)
