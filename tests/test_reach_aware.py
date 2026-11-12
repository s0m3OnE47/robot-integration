#!/usr/bin/env python3
"""Jaw-width guard, reach-aware sampler and branch-first reach merge (no GPU: cuRobo is faked)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.grasp_guards import JAW_MAX_OPEN_M, jaw_width_guard, max_opening  # noqa: E402


# ------------------------------------------------------------------------------ jaw-width guard
def _c(w, seg="1", i=0):
    return SimpleNamespace(width_m=w, seg_id=seg, index=i, score=0.9, T_cam=np.eye(4))


def test_jaw_guard_rejects_cgn_brush_widths_and_unknowns():
    cands = [_c(0.040, i=0), _c(0.2048, i=1), _c(0.1942, i=2), _c(0.080, i=3), _c(0.0805, i=4), _c(None, i=5)]
    kept, rej = jaw_width_guard(cands)
    assert [c.index for c in kept] == [0, 3]
    assert max_opening() == pytest.approx(JAW_MAX_OPEN_M - 0.004)
    reasons = {r["index"]: r["reason"] for r in rej}
    assert "205 mm" in reasons[1] and "unknown" in reasons[5]


def test_jaw_guard_measures_a_missing_width(monkeypatch):
    import pipeline.grasp_sampler as gs

    monkeypatch.setattr(gs, "estimate_width_for_pose", lambda *a, **k: 0.150)
    kept, rej = jaw_width_guard([_c(None)], depth=np.zeros((2, 2)), masks={"1": np.ones((2, 2), bool)},
                                K=np.eye(3), T_body_cam=np.eye(4))
    assert not kept and "150 mm" in rej[0]["reason"]


# ------------------------------------------------------------------------------ fakes for cuRobo
class FakeReach:
    """Feasible where ``ok(T)``; records what it was asked."""

    def __init__(self, ok, label="normal"):
        self.ok, self.label, self.calls = ok, label, []

    def reach(self, T, gm, symmetric=False, normal_branch=None, **kw):
        from pipeline.curobo_reach import ReachResult

        T = np.asarray(T).reshape(-1, 4, 4)
        self.calls.append(len(T))
        f = np.array([bool(self.ok(t)) for t in T])
        q = [np.array([-3.3 if self.label == "folded" else 0.1, -0.5, 0, 1.0, 0, 0, 0]) if x else None for x in f]
        return ReachResult(len(T), f.copy(), f.copy(), q, np.where(f, 1.0, np.inf), f.copy(),
                           ["" if x else "unreachable (fake)" for x in f], {"total_ms": 1.0}, np.zeros(len(T), bool))


def test_branch_first_prefers_normal_and_labels_the_fallback():
    from pipeline.curobo_reach import BranchFirstReach

    bf = BranchFirstReach.__new__(BranchFirstReach)
    bf.arm = "left"
    bf.normal = FakeReach(lambda t: t[0, 3] < 0.30)                    # branch solver: near poses only
    bf.free = FakeReach(lambda t: t[0, 3] < 0.40, label="folded")      # free solver: further, but folded
    T = [np.eye(4) for _ in range(3)]
    for t, x in zip(T, (0.25, 0.35, 0.45)):
        t[0, 3] = x
    r = bf.reach(np.stack(T), gm=None)
    assert list(r.feasible) == [True, True, False]
    assert r.solver == ["branch", "free", ""] and r.branch == ["normal", "folded", ""]
    assert bf.free.calls == [2]  # only the poses the branch solver could not do went to the free solver


# ------------------------------------------------------------------------------ reach-aware sampler
H, W = 240, 320
K = np.array([[400.0, 0, W / 2], [0, 400.0, H / 2], [0, 0, 1]])
TOP = 0.2385


def _brush_scene():
    """Top-down camera over (0.30, 0); a brush along body y: 40 mm head at y < 0, 12 mm handle at y > 0."""
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    T[:3, 3] = [0.30, 0.0, 0.80]
    d = T[2, 3] - TOP
    depth = np.full((H, W), d)
    mask = np.zeros((H, W), bool)
    px = 400.0 / d  # pixels per metre at the table
    cx, cy = W / 2, H / 2
    # body y = -(u - cx)/px ; body x = 0.30 - (v - cy)/px
    for y0, y1, w in ((-0.10, 0.0, 0.040), (0.0, 0.10, 0.012)):
        u0, u1 = int(cx - y1 * px), int(cx - y0 * px)
        v0, v1 = int(cy - w / 2 * px), int(cy + w / 2 * px)
        mask[v0:v1, u0:u1] = True
        depth[v0:v1, u0:u1] = d - 0.012
    return depth, mask, T


def test_reach_aware_targets_the_reachable_handle_only():
    from pipeline.grasp_select import cam_grasp_to_base
    from pipeline.reach_aware_sampler import sample_reachable_long

    depth, mask, T = _brush_scene()
    reach = FakeReach(lambda t: t[1, 3] > 0.02)  # only the +y end (the handle) is reachable
    cands, info = sample_reachable_long(depth, mask, K, T, reach, gm=None, table_top_z=TOP, floor_z=0.251)
    assert info["elongation"] > 2.5 and cands, info
    assert info["stage_used"] == "straight" and reach.calls[0] < info["poses"]  # cheapest stage first
    for c in cands:
        Tt = cam_grasp_to_base(c.T_cam, T)
        assert Tt[1, 3] > 0.02                       # on the reachable stretch
        assert c.width_m <= 0.016                    # the handle, not the 40 mm head
        assert abs(Tt[1, 1]) < 0.1                   # jaws (TCP +Y) across the brush, i.e. along body x
        assert Tt[2, 3] == pytest.approx(0.251)      # thin object: at the table-clearance floor
        assert -Tt[2, 2] > 0.99                      # straight down
    assert [c.score for c in cands] == sorted([c.score for c in cands], reverse=True)


def test_reach_aware_leaves_compact_objects_to_other_sources():
    from pipeline.reach_aware_sampler import sample_reachable_long

    depth, _, T = _brush_scene()
    mask = np.zeros((H, W), bool)
    mask[100:140, 140:180] = True  # square
    cands, info = sample_reachable_long(depth, mask, K, T, FakeReach(lambda t: True), gm=None,
                                        table_top_z=TOP, floor_z=0.251)
    assert cands == [] and "not elongated" in info["skipped"]


def test_branch_first_without_folded_never_falls_back():
    from pipeline.curobo_reach import BranchFirstReach

    bf = BranchFirstReach.__new__(BranchFirstReach)
    bf.arm, bf.allow_folded, bf.free = "left", False, None
    bf.normal = FakeReach(lambda t: t[0, 3] < 0.30)
    T = np.stack([np.eye(4), np.eye(4)])
    T[0, 0, 3], T[1, 0, 3] = 0.25, 0.35
    r = bf.reach(T, gm=None)
    assert list(r.feasible) == [True, False] and r.branch == ["normal", ""]
    with pytest.raises(ValueError):
        bf.solver_for("free")
