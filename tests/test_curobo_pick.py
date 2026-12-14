#!/usr/bin/env python3
"""cuRobo in the live pick path (pipeline/curobo_pick.py): planner switch, guarded selection, dry-run hand-off.

cuRobo itself is faked (no GPU); the guard is the real table_guard.TrajectoryGuard where it matters.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import curobo_pick as CP  # noqa: E402
from pipeline.autonomy import GraspCandidate, WorkspaceBox, plan_candidate  # noqa: E402
from pipeline.table_guard import StaticScene  # noqa: E402

TOP = 0.2385
SCENE = StaticScene.from_dict({"table": {"top_z": TOP, "x_near": 0.161, "x_far": 1.0, "y_min": -0.7, "y_max": 0.7,
                                         "measured": True}})
NAMES = [f"openarm_left_joint{k}" for k in range(1, 8)]


def _down(x, y, z):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [x, y, z]
    return T


def _cand(i, x=0.28, y=0.12, z=0.2515, w=0.04):
    return GraspCandidate(seg_id="2", index=i, score=1.0 - 0.1 * i, T_cam=np.eye(4), T_base=_down(x, y, z), width_m=w)


class FakeReach:
    joint_names = NAMES

    def __init__(self, feasible=None):
        self.feasible = feasible
        self.worlds, self.plans = [], []

    def set_world(self, **kw):
        self.worlds.append(kw)
        return {"table": 1, "head_boxes": 2, "scene_voxels": 0}

    def reach(self, T, gm, symmetric=True):
        T = np.asarray(T).reshape(-1, 4, 4)
        f = np.ones(len(T), bool) if self.feasible is None else np.asarray(self.feasible[:len(T)], bool)
        return SimpleNamespace(feasible=f, branch=["normal" if x else "" for x in f], flipped=np.zeros(len(T), bool),
                               q_cmd=[np.full(7, 0.1 * i) if x else None for i, x in enumerate(f)],
                               timing_ms={"total_ms": 1.0})

    def fk(self, q):
        return np.tile(np.eye(4), (len(np.atleast_2d(q)), 1, 1))

    def plan_grasp(self, q0, G, **kw):
        self.plans.append(kw)
        q = [[0.0] * 7, [0.1] * 7]
        return {"success": True, "ms": 250.0, "status": "ok",
                "traj": {"approach": {"q": q, "dt": 0.05}, "grasp": {"q": q, "dt": 0.05}, "lift": {"q": q, "dt": 0.05}}}

    def close(self):
        pass


class FakeGuard:
    """Refuses the grasp phase of the first candidate planned, accepts everything after."""

    def __init__(self, refuse_first=True):
        self.calls, self.refuse_first, self.n = [], refuse_first, 0

    def __call__(self, name, traj):
        self.calls.append((name, len(traj.points), list(traj.joint_names)))
        if name == "curobo_approach":
            self.n += 1
        if self.refuse_first and self.n == 1 and name == "curobo_grasp":
            raise RuntimeError("min clearance +3.6 mm (need 4)")
        return SimpleNamespace(min_clearance_m=0.0054)


def _executor(reach, guard, dry=True):
    inner = CP.DryRunInner([0.0] * 7, log=lambda *_: None)
    return CP.CuroboPickExecutor(inner, SCENE, guard=guard, dry_run=dry, log=lambda *_: None,
                                 reach_factory=lambda: reach, q_home=[0.0] * 7), inner


def _plan_fn(c):
    return plan_candidate(c, box=WorkspaceBox(zmin=0.251))


def test_planner_switch(monkeypatch):
    monkeypatch.delenv("OPENARM_PICK_PLANNER", raising=False)
    assert CP.resolve_planner() == "curobo"
    monkeypatch.setenv("OPENARM_PICK_PLANNER", "moveit")
    assert CP.resolve_planner() == "moveit"
    assert CP.resolve_planner("curobo") == "curobo"
    with pytest.raises(ValueError):
        CP.resolve_planner("ompl")


def test_guard_refusal_moves_on_to_the_next_candidate():
    reach, guard = FakeReach(), FakeGuard()
    ex, inner = _executor(reach, guard)
    perception = SimpleNamespace(candidates=[_cand(0), _cand(1, x=0.29)], run_dir=None, segments={})
    cand, plan, info = ex.select_candidate(perception, [], plan_fn=_plan_fn, box=WorkspaceBox(zmin=0.251))
    assert cand is not None and cand.index == 1
    assert info["tried"][0]["refused"].startswith("grasp refused by the guard")
    assert info["chosen"]["key"] == cand.key() and info["planner"] == "curobo"
    # every phase of the chosen plan went through the guard, as a joint trajectory of the arm's joints
    assert [c[0] for c in guard.calls[-3:]] == ["curobo_approach", "curobo_grasp", "curobo_lift"]
    assert all(c[2] == NAMES for c in guard.calls)
    # MotionGen got the pick's own standoff and lift
    assert reach.plans[-1]["approach"] == pytest.approx(0.08) and reach.plans[-1]["lift"] == pytest.approx(0.08)


def test_no_plan_when_every_candidate_is_refused_or_infeasible():
    ex, _ = _executor(FakeReach(feasible=[False, True]), FakeGuard(refuse_first=True))
    perception = SimpleNamespace(candidates=[_cand(0), _cand(1, x=0.29)], run_dir=None, segments={})
    cand, plan, info = ex.select_candidate(perception, [], plan_fn=_plan_fn, box=WorkspaceBox(zmin=0.251))
    assert cand is None and plan is None and "no candidate" in info["reason"]


def test_without_a_guard_nothing_is_planned():
    ex, _ = _executor(FakeReach(), None)
    perception = SimpleNamespace(candidates=[_cand(0)], run_dir=None, segments={})
    cand, _, info = ex.select_candidate(perception, [], plan_fn=_plan_fn, box=WorkspaceBox(zmin=0.251))
    assert cand is None and "unguarded" in info["tried"][0]["refused"]


def test_dry_run_sends_nothing():
    ex, inner = _executor(FakeReach(), FakeGuard(refuse_first=False))
    perception = SimpleNamespace(candidates=[_cand(0)], run_dir=None, segments={})
    cand, plan, _ = ex.select_candidate(perception, [], plan_fn=_plan_fn, box=WorkspaceBox(zmin=0.251))
    for name in ("pregrasp", "grasp", "lift_short", "lift", "place"):
        ex.move(name, plan.grasp)
    assert inner.requests == []  # not one request reached the inner executor
    assert [h.get("leg") for h in ex.history if "move" in h][:4] == ["approach", "grasp", "lift", "lift"]


def test_a_refused_leg_cannot_be_sent():
    from pipeline.autonomy import ExecutionError

    ex, _ = _executor(FakeReach(), FakeGuard(refuse_first=False), dry=False)
    ex.legs = {"approach": CP.Leg("approach", NAMES, np.zeros((2, 7)), 0.05, guard={"ok": False, "reason": "x"})}
    with pytest.raises(ExecutionError):
        ex.move("pregrasp", np.eye(4))


def test_real_trajectory_guard_reads_a_curobo_leg():
    """The duck-typed leg goes through the real TrajectoryGuard (joint stops + settled table clearance)."""
    from pipeline.table_guard import GuardError, TrajectoryGuard

    guard = TrajectoryGuard(SCENE, "left", droop=False, log=lambda *_: None)
    q_bad = np.zeros((2, 7))
    q_bad[1, 0] = 1.30  # past the measured left J1 stop (1.20 rad, config/static_scene.yaml)
    leg = CP.Leg("approach", NAMES, q_bad, 0.05)
    with pytest.raises(GuardError):
        guard("curobo_approach", leg.as_trajectory())


def test_autonomy_plan_only_uses_the_curobo_selection():
    from pipeline.autonomy import AutonomyLoop

    ex, inner = _executor(FakeReach(), FakeGuard(refuse_first=False))
    perception = SimpleNamespace(candidates=[_cand(0)], run_dir=None, segments={}, notes=[], rejections=[])
    loop = AutonomyLoop(perceive=lambda *a, **k: perception, execute=ex,
                        hand_eye={"placeholder": False, "parent_frame": "openarm_body_link0", "child_frame": "left_camera",
                                  "xyz": [0.12, 0.04, 0.76], "rpy": [-2.55, 0.0, -1.57]},
                        place=False, box=WorkspaceBox(zmin=0.251), log=lambda *_: None)
    cand, plan, info = loop.plan_only("remote control")
    assert cand is not None and info["planner"] == "curobo" and inner.requests == []


def test_builtin_pick_up_plan():
    sys.path.insert(0, str(ROOT / "scripts"))
    import auto_session as A

    ids = ["brush_1", "remote_control_2"]
    p = A.fallback_plans("pick up the remote", ids, ids)["pick up the remote"][0]["plan"]
    assert [s["skill"] for s in p] == ["scan", "grasp", "lift"] and p[1]["args"]["object"] == "remote_control_2"


# ---------------------------------------------------------------- bimanual handoff
class FakeBimanual:
    """Records the legs it is asked about; optionally refuses one."""

    def __init__(self, refuse_from: int | None = None):
        self.calls, self.refuse_from = [], refuse_from

    def __call__(self, name, qs):
        self.calls.append((name, int(len(qs))))
        if self.refuse_from is not None and len(self.calls) >= self.refuse_from:
            raise RuntimeError("left hand touches the right forearm")


def _legs():
    return {n: CP.Leg(n, NAMES, np.zeros((3, 7)), 0.05) for n in ("approach", "grasp", "lift")}


def test_bimanual_failure_refuses_the_candidate():
    bi = FakeBimanual(refuse_from=2)          # approach passes, grasp hits the other arm
    ex, _ = _executor(FakeReach(), FakeGuard(refuse_first=False), dry=False)
    ex.bimanual = bi
    ok, why = ex._guard_legs(_legs())
    assert not ok and "bimanual" in why, why
    assert [c[0] for c in bi.calls] == ["curobo_approach", "curobo_grasp"]


def test_real_execution_without_a_bimanual_check_is_refused():
    ex, _ = _executor(FakeReach(), FakeGuard(refuse_first=False), dry=False)
    ok, why = ex._guard_legs(_legs())
    assert not ok and "bimanual" in why, why


def test_dry_run_records_that_bimanual_was_not_checked():
    ex, _ = _executor(FakeReach(), FakeGuard(refuse_first=False), dry=True)
    legs = _legs()
    ok, why = ex._guard_legs(legs)
    assert ok, why
    assert all("not checked" in lg.guard["bimanual"] for lg in legs.values())


def test_bimanual_evidence_is_required_at_handoff():
    from pipeline.autonomy import ExecutionError

    ex, _ = _executor(FakeReach(), FakeGuard(refuse_first=False), dry=False)
    ex.legs = {"approach": CP.Leg("approach", NAMES, np.zeros((2, 7)), 0.05,
                                  guard={"ok": True, "bimanual": "not checked"})}
    with pytest.raises(ExecutionError, match="bimanual"):
        ex.move("pregrasp", np.eye(4))


def test_moveit_bimanual_check_covers_every_stride_and_names_the_waypoint():
    class Client:
        def __init__(self, bad=None):
            self.bad, self.seen = bad, []

        def state_valid(self, arm, q):
            self.seen.append(float(q[0]))
            return not (self.bad is not None and abs(float(q[0]) - self.bad) < 1e-9)

    qs = np.zeros((9, 7))
    qs[:, 0] = np.arange(9) * 0.01
    check = CP.moveit_bimanual_check(Client(), "left", stride=4)
    check("curobo_approach", qs)
    client = Client()
    CP.moveit_bimanual_check(client, "left", stride=4)("curobo_approach", qs)
    assert client.seen[0] == 0.0 and client.seen[-1] == 0.08    # includes the last waypoint
    assert len(client.seen) == 3                                 # 0, 4, 8
    with pytest.raises(RuntimeError, match="waypoint 4/9"):
        CP.moveit_bimanual_check(Client(bad=0.04), "left", stride=4)("curobo_approach", qs)


def test_model_revision_invalidates_a_cached_plan():
    """A cached plan made on a different robot model is not replayed."""
    ex, _ = _executor(FakeReach(), FakeGuard(refuse_first=False), dry=True)
    ex.scene_key = (("remote", 0.3, 0.0, 0.25, 0.0, None),)
    hit = {"key": ex.scene_key, "model": "stale-model-key", "legs": _legs()}
    assert ex._grasp_cache_hit(hit, run_dir=None, mask=None) is False
    assert CP.model_key() != "stale-model-key"
