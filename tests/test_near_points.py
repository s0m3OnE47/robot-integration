"""numpy point queries == scipy, and the planner path imports no scipy at all."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import near_points as npt  # noqa: E402
from pipeline.obstacles import _joined  # noqa: E402

# what a real pick imports under the ROS interpreter, which has no scipy
RUNTIME = ("curobo_reach", "curobo_pick", "nudge", "box_push", "layout_preflight", "near_points", "unfold",
           "safe_executor", "table_guard", "moveit_client", "droop", "obstacles")


def _brute(ref, pts, r):
    return np.array([(np.linalg.norm(ref - p, axis=1) < r).any() for p in pts])


@pytest.mark.parametrize("radius", [0.004, 0.02, 0.3])
@pytest.mark.parametrize("dim", [2, 3])
def test_within_matches_brute_force(radius, dim, monkeypatch):
    rng = np.random.default_rng(3)
    ref = rng.uniform(-0.1, 0.1, (400, dim))
    pts = rng.uniform(-0.2, 0.2, (900, dim))
    want = _brute(ref, pts, radius)
    assert np.array_equal(npt.within(ref, pts, radius), want)
    monkeypatch.setattr(npt, "_PAIRS", 50)           # many small batches, same answer
    assert np.array_equal(npt.within(ref, pts, radius), want)


def test_matches_scipy_on_a_dense_cloud():
    tree = pytest.importorskip("scipy.spatial").cKDTree
    rng = np.random.default_rng(5)
    ref = rng.normal(0, (0.02, 0.08, 0.004), (3000, 3))
    pts = rng.uniform(-0.3, 0.3, (60000, 3)) * (1, 1, 0.1)
    d, _ = tree(ref).query(pts, distance_upper_bound=0.02)
    assert np.array_equal(npt.within(ref, pts, 0.02), np.isfinite(d))
    assert npt.min_distance(ref, pts + 0.5) == pytest.approx(tree(ref).query(pts + 0.5)[0].min(), abs=1e-12)


def test_joined_cells_match_scipy_labels():
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(7)
    for fill in (0.03, 0.08, 0.2):
        grid = rng.random((22, 17, 30)) < fill
        start = np.argwhere(grid)[::60]
        lab, _n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        want = np.isin(lab, np.unique(lab[tuple(start.T)])) & grid
        assert np.array_equal(_joined(grid, start), want) and want.any()
    assert not _joined(grid, np.zeros((0, 3))).any()


def test_empty_clouds():
    none, one = np.zeros((0, 3)), np.zeros((1, 3))
    assert npt.within(none, one, 0.1).tolist() == [False]
    assert npt.within(one, none, 0.1).shape == (0,)
    assert npt.min_distance(none, one) == float("inf")


@pytest.mark.parametrize("name", RUNTIME)
def test_the_real_run_path_never_imports_scipy(name):
    src = (ROOT / "pipeline" / f"{name}.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+scipy", src, re.M)
