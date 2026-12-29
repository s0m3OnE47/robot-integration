#!/usr/bin/env python3
"""Tests for the guarded unfold (pipeline/unfold.py).

Offline: no ROS, no MoveIt. The planner is faked, so these tests pin the
decisions (when to unfold, which via, what is refused) rather than the planner.

    python3 tests/test_unfold.py
    python3 -m pytest tests/test_unfold.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.droop import BIMANUAL_URDF, ChainModel  # noqa: E402
from pipeline.unfold import (  # noqa: E402
    BACK_ROUTES,
    DEFAULT_VIAS,
    _hanging,
    fold_goal,
    home_joints,
    is_below_table,
    lowest_hand_z,
    plan_fold,
    plan_unfold,
)


UNFOLD_LEGS = ["unfold_to_via1", "unfold_to_via2", "unfold_above_home", "unfold_to_home"]


class FakeTraj:
    def __init__(self, q_to, n=5):
        self.points = [type("P", (), {"positions": list(q_to)})() for _ in range(n)]


class FakeClient:
    """Plans everything unless ``fail`` says otherwise; records the order."""

    def __init__(self, fail_via=None, fail_home=False):
        self.calls = []
        self.fail_via = fail_via
        self.fail_home = fail_home

    def plan_joints(self, arm, positions, start_state=None):
        self.calls.append(list(positions))
        if self.fail_home and abs(positions[0] - _hanging(_model())[0]) > 0.05:
            # "home" is anything that is not the hanging pose in this fake
            pass
        if self.fail_via is not None and np.allclose(positions, self.fail_via, atol=1e-6):
            return False, None, "MoveIt error_code=99999"
        return True, FakeTraj(positions), "ok"


class FakeGuard:
    def __init__(self, worst_m=0.06, refuse=()):
        self.worst_m = worst_m
        self.refuse = set(refuse)
        self.seen = []

    def __call__(self, name, traj):
        self.seen.append(name)
        ok = name not in self.refuse
        return type("R", (), {"ok": ok, "min_clearance_m": self.worst_m,
                              "reason": "guard refused" if not ok else "ok"})()


def _model():
    return ChainModel(BIMANUAL_URDF, arm="left")


class TestGeometry:
    def test_hanging_is_below_the_table(self) -> None:
        m = _model()
        q = _hanging(m)
        assert is_below_table(m, q, top_z=0.2240)
        assert lowest_hand_z(m, q) < 0.2240

    def test_home_is_above_the_table(self) -> None:
        m = _model()
        q = home_joints(m, (0.30, 0.30, 0.30))
        assert q is not None, "home must have an IK solution inside the limits"
        assert not is_below_table(m, q, top_z=0.2240)

    def test_home_joints_respect_urdf_limits(self) -> None:
        m = _model()
        q = home_joints(m, (0.30, 0.30, 0.30))
        lo, hi = m.joint_limits()
        assert np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9), (q, lo, hi)


class TestSkip:
    def test_skips_when_already_up(self) -> None:
        m = _model()
        q_home = home_joints(m, (0.30, 0.30, 0.30))
        plan = plan_unfold(FakeClient(), FakeGuard(), q_start=q_home, top_z=0.2240, model=m)
        assert plan.ok and plan.skipped
        assert plan.legs == []

    def test_force_plans_from_above(self) -> None:
        m = _model()
        q_home = home_joints(m, (0.30, 0.30, 0.30))
        client = FakeClient()
        plan = plan_unfold(client, FakeGuard(), q_start=q_home, top_z=0.2240,
                           model=m, force=True)
        assert plan.ok and not plan.skipped
        assert plan.route == "back_two_via"
        assert len(client.calls) == 4


class TestPlanning:
    def test_unfold_prefers_the_back_route_with_every_leg_guarded(self) -> None:
        m = _model()
        guard = FakeGuard(worst_m=0.058)
        plan = plan_unfold(FakeClient(), guard, q_start=_hanging(m), top_z=0.2240, model=m)
        assert plan.ok, plan.reason
        assert plan.route == "back_two_via"
        assert [l.name for l in plan.legs] == UNFOLD_LEGS
        assert plan.worst_clearance_mm == 58.0
        assert guard.seen == UNFOLD_LEGS

    def test_guard_refusal_blocks_the_unfold(self) -> None:
        m = _model()
        guard = FakeGuard(refuse=("unfold_to_via", "unfold_to_via1"))
        plan = plan_unfold(FakeClient(), guard, q_start=_hanging(m), top_z=0.2240, model=m)
        # every route has the same failing first leg in this fake
        assert not plan.ok
        assert "guard refused" in plan.reason

    def test_falling_back_to_the_second_via(self) -> None:
        m = _model()
        first = np.asarray(DEFAULT_VIAS[0], dtype=float)
        client = FakeClient(fail_via=first)
        plan = plan_unfold(client, FakeGuard(), q_start=_hanging(m), top_z=0.2240, model=m, only=("side",))
        assert plan.ok, plan.reason
        assert plan.via_index == 1

    def test_default_is_the_back_route_alone(self) -> None:
        from pipeline.unfold import _routes

        assert [r[0] for r in _routes(_model(), None, None)] == ["back_two_via"]
        names = [r[0] for r in _routes(_model(), None, None, allow_side_swing=True)]
        assert names[0] == "back_two_via" and all(n.startswith("side_") for n in names[1:]) and len(names) == 3
        assert [r[0] for r in _routes(_model(), None, ("back_one_via",))] == ["back_one_via"]

    def _no_back(self):
        class NoBack(FakeClient):
            def plan_joints(self, arm, positions, start_state=None):
                backs = [v for _n, qs in BACK_ROUTES for v in qs]
                if any(np.allclose(positions, v, atol=1e-6) for v in backs):
                    return False, None, "MoveIt error_code=99999"
                return super().plan_joints(arm, positions, start_state=start_state)

        return NoBack()

    def test_no_silent_side_swing_when_the_back_route_fails(self) -> None:
        m = _model()
        client = self._no_back()
        plan = plan_unfold(client, FakeGuard(), q_start=_hanging(m), top_z=0.2240, model=m)
        assert not plan.ok
        assert "--allow-side-swing" in plan.reason
        sides = [np.asarray(v) for v in DEFAULT_VIAS]
        assert not any(np.allclose(c, v, atol=1e-6) for c in client.calls for v in sides)

    def test_side_swing_only_with_the_flag(self) -> None:
        m = _model()
        plan = plan_unfold(self._no_back(), FakeGuard(), q_start=_hanging(m), top_z=0.2240, model=m,
                           allow_side_swing=True)
        assert plan.ok, plan.reason
        assert plan.route.startswith("side_")

    def test_later_legs_start_from_the_sagged_pose(self) -> None:
        from pipeline.droop import GravityModel

        m = _model()
        starts = []

        class Recording(FakeClient):
            def plan_joints(self, arm, positions, start_state=None):
                starts.append(start_state)
                return super().plan_joints(arm, positions, start_state=start_state)

        plan = plan_unfold(Recording(), FakeGuard(), q_start=_hanging(m), top_z=0.2240, model=m)
        assert plan.ok
        via1 = np.asarray(BACK_ROUTES[0][1][0])
        want = via1 - GravityModel(model=m).predict(via1).dq
        if starts[1] is not None:       # None only without ROS message types
            assert np.allclose(starts[1].joint_state.position, want, atol=1e-6)

    def test_back_vias_stay_inside_the_measured_stop(self) -> None:
        m = _model()
        lo, hi = m.joint_limits()
        for _name, qs in BACK_ROUTES:
            for v in qs:
                q = np.asarray(v)
                assert q[0] > _hanging(m)[0], "a back route swings J1 toward its back stop"
                assert q[0] < 1.20
                assert np.all(q > lo) and np.all(q < hi)

    def test_reports_j1_j2_ranges(self) -> None:
        m = _model()
        plan = plan_unfold(FakeClient(), FakeGuard(), q_start=_hanging(m), top_z=0.2240, model=m)
        assert plan.j1_range is not None and plan.j2_range is not None
        assert plan.j1_range[0] <= plan.j1_range[1]

    def test_no_ik_home_is_reported(self) -> None:
        m = _model()
        plan = plan_unfold(FakeClient(), FakeGuard(), q_start=_hanging(m),
                           home_xyz=(3.0, 3.0, 3.0), top_z=0.2240, model=m)
        assert not plan.ok
        assert "no IK" in plan.reason

    def test_unfold_does_not_relax_the_guard(self) -> None:
        """A guard refusal must stop the plan, never be retried with more room."""
        m = _model()
        guard = FakeGuard(refuse=("unfold_to_via", "unfold_to_via1", "unfold_to_home"))
        client = FakeClient()
        plan = plan_unfold(client, guard, q_start=_hanging(m), top_z=0.2240, model=m)
        assert not plan.ok
        # the refusal stands: each height of the edge via goes to the same guard, and nothing goes past it
        assert set(guard.seen) == {"unfold_to_via1"} and len(guard.seen) == 3


class TestRealTable:
    """The routes against the table the robot really has. A straight joint line stands in for the
    planner: on 2026-12-25 it gave the same 33.4 mm as MoveIt on the leg that was refused."""

    # The edge these routes were approved with. The configured edge is nearer: see the refusal test below.
    APPROVED_X_NEAR = 0.161

    # the approved height, and runs that measure it higher; from where a fold leaves the arm, and
    # from where it hung on 2026-12-25
    @pytest.mark.parametrize("higher_m", [0.0, 0.0019, 0.006])
    @pytest.mark.parametrize("q_start", [None, (0.880, -0.025, 0.220, 0.119, -0.287, -0.011, -0.116)])
    def test_unfold_and_fold_clear_the_approved_table(self, higher_m, q_start, monkeypatch) -> None:
        from pipeline import unfold as U
        from pipeline.table_guard import StaticScene, TrajectoryGuard

        class Line:
            def plan_joints(self, arm, positions, start_state=None):
                traj = type("T", (), {})()
                traj.joint_names = [f"openarm_{arm}_joint{i}" for i in range(1, 8)]
                traj.points = [type("P", (), {"positions": list(q)})() for q in np.linspace(start_state, positions, 40)]
                return True, traj, "ok"

        monkeypatch.setattr(U, "_robot_state", lambda _arm, q: q)      # the leg's start, without ROS messages
        raw = yaml.safe_load((ROOT / "config" / "static_scene.yaml").read_text())
        raw["table"]["x_near"] = self.APPROVED_X_NEAR
        raw["table"]["top_z"] += higher_m
        scene = StaticScene.from_dict(raw)
        guard = TrajectoryGuard(scene, "left", log=lambda *_: None)
        m = _model()
        plan = plan_unfold(Line(), guard, q_start=U.settled(m, fold_goal(m)) if q_start is None else q_start,
                           top_z=scene.table_top_z, model=m)
        assert plan.ok, plan.reason
        assert [l.name for l in plan.legs] == UNFOLD_LEGS
        for q_up in (l.q_to for l in plan.legs[-2:]):
            fold = U.plan_fold_from(Line(), guard, U.settled(m, q_up), top_z=scene.table_top_z, model=m, q_held=q_up)
            assert fold.ok, fold.reason

    def test_configured_edge_refuses_unfold_and_lower_at_normal_height(self, monkeypatch) -> None:
        """Known limit of the provisional edge, on purpose not relaxed. Pickup, the bench and Lower the arm use the
        normal height, so they refuse, also after a Stop with the desk low (docs/AIR_OBSERVATION.md)."""
        from pipeline import unfold as U
        from pipeline.table_guard import StaticScene, TrajectoryGuard

        class Line:
            def plan_joints(self, arm, positions, start_state=None):
                traj = type("T", (), {})()
                traj.joint_names = [f"openarm_{arm}_joint{i}" for i in range(1, 8)]
                traj.points = [type("P", (), {"positions": list(q)})() for q in np.linspace(start_state, positions, 40)]
                return True, traj, "ok"

        monkeypatch.setattr(U, "_robot_state", lambda _arm, q: q)
        scene = StaticScene.load()
        guard = TrajectoryGuard(scene, "left", log=lambda *_: None)
        m = _model()
        assert not plan_unfold(Line(), guard, q_start=U.settled(m, fold_goal(m)), top_z=scene.table_top_z, model=m).ok
        from pipeline.air_path import HOME_XYZ
        for xyz in (U.DEFAULT_HOME_XYZ, HOME_XYZ):
            home = U.home_joints(m, xyz)
            for q in (home, U.above_home_joints(m, xyz, home)):
                assert not U.plan_fold_from(Line(), guard, U.settled(m, q), top_z=scene.table_top_z, model=m, q_held=q).ok


class TestFold:
    def test_fold_plans_home_to_via_to_hanging(self) -> None:
        m = _model()
        plan = plan_fold(FakeClient(), FakeGuard(), model=m)
        assert plan.ok, plan.reason
        assert plan.route == "back_two_via"
        assert [l.name for l in plan.legs] == ["fold_to_via2", "fold_to_via1", "fold_to_hanging"]
        assert np.allclose(plan.legs[0].q_to, BACK_ROUTES[0][1][1], atol=1e-6)
        assert np.allclose(plan.legs[-1].q_to, fold_goal(m), atol=1e-6)
        assert np.abs(fold_goal(m) - _hanging(m)).max() < 0.05


# --- compensation, the grasp frame and the fallback, 2026-11-05 --------------------


def _top_down(xyz, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = xyz
    return T


class TestJawAxis:
    def test_urdf_jaws_travel_along_tool_y(self) -> None:
        m = _model()
        q = np.array([0.0, -0.43, 0.0, 0.54, -0.23, -0.36, 1.45])
        f = m.fk(q)
        T = f["openarm_left_hand_tcp"]
        left = T[:3, :3].T @ (f["openarm_left_left_finger"][:3, 3] - T[:3, 3])
        right = T[:3, :3].T @ (f["openarm_left_right_finger"][:3, 3] - T[:3, 3])
        gap = left - right
        assert abs(gap[1]) > 0.009 and abs(gap[0]) < 1e-6 and abs(gap[2]) < 1e-6

    def test_sampler_closing_axis_becomes_the_jaw_axis(self) -> None:
        from pipeline.grasp_sampler import frame_from_axes
        from pipeline.grasp_select import apply_gripper_frame

        closing = np.array([1.0, 0.0, 0.0])
        T = apply_gripper_frame(frame_from_axes(np.array([0.0, 0.0, -1.0]), closing))
        assert abs(float(T[:3, 1] @ closing)) > 0.999, "tool Y must lie along the sampled closing axis"
        assert np.allclose(T[:3, 2], [0.0, 0.0, -1.0])
        assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)

    def test_top_down_keeps_the_closing_line(self) -> None:
        from pipeline.autonomy import top_down_same_closing

        T = np.eye(4)
        T[:3, 1] = [0.94, 0.0, 0.34]            # jaws tilted in the x-z plane
        T[:3, 2] = [0.34, 0.0, -0.94]
        T[:3, 0] = np.cross(T[:3, 1], T[:3, 2])
        T[:3, 3] = [0.27, 0.17, 0.24]
        for flip in (False, True):
            out = top_down_same_closing(T, flip=flip)
            assert np.allclose(out[:3, 3], T[:3, 3])
            assert np.allclose(out[:3, 2], [0.0, 0.0, -1.0])
            assert abs(out[0, 1]) > 0.999, out[:3, 1]
            assert np.isclose(np.linalg.det(out[:3, :3]), 1.0)


class TestCompensation:
    def test_new_home_compensates_with_margin(self) -> None:
        from pipeline.droop import GravityModel

        m = _model()
        gm = GravityModel(model=m)
        q, info = gm.compensate(_top_down((0.30, 0.30, 0.30)), orient=True)
        assert q is not None, info.get("reason")
        assert info["margin_rad"] >= 0.1
        lo, hi = m.joint_limits()
        assert np.all(q > lo) and np.all(q < hi)

    def test_orient_lands_the_settled_tool_on_the_target(self) -> None:
        from pipeline.droop import GravityModel

        m = _model()
        gm = GravityModel(model=m)
        T = _top_down((0.30, 0.30, 0.30))
        q, _ = gm.compensate(T, orient=True)
        settled = m.tcp_pose(q - gm.predict(q).dq)
        assert np.linalg.norm(settled[:3, 3] - T[:3, 3]) < 0.002
        assert np.allclose(settled[:3, :3], T[:3, :3], atol=0.02)
        # without it the position lands but the settled tool hangs off vertical
        q2, _ = gm.compensate(T)
        tilted = m.tcp_pose(q2 - gm.predict(q2).dq)
        assert np.linalg.norm(tilted[:3, 3] - T[:3, 3]) < 0.002
        assert float(tilted[:3, 2] @ T[:3, 2]) < 0.995

    def test_failure_names_every_solver(self) -> None:
        from pipeline.droop import GravityModel

        gm = GravityModel(model=_model())
        T = _top_down((3.0, 3.0, 3.0))
        q, info = gm.compensate(T, seeded_ik={"moveit": lambda _T, _s: None})
        assert q is None
        assert "dls:" in info["reason"] and "moveit:" in info["reason"]
        assert "seeds" in info["reason"]

    def test_stop_riding_and_flipped_solutions_are_refused(self) -> None:
        from pipeline.droop import GravityModel

        m = _model()
        gm = GravityModel(model=m)
        lo, hi = m.joint_limits()
        q_ok = np.array([0.0, -0.43, 0.0, 0.54, -0.23, -0.36, 1.45])
        on_stop = q_ok.copy()
        on_stop[6] = hi[6] - 1e-3
        flipped = q_ok.copy()
        flipped[0], flipped[1] = -3.3, -2.5
        for bad, word in ((on_stop, "of a stop"), (flipped, "off the normal branch")):
            gm._fixed_point = lambda *_a, b=bad, **_k: (b, 0.0)   # converged, on the wrong solution
            q, info = gm.compensate(np.eye(4))
            assert q is None
            assert word in info["reason"], info["reason"]

    def test_margin_decides_then_sag(self) -> None:
        from pipeline.droop import GravityModel

        m = _model()
        gm = GravityModel(model=m)
        T = _top_down((0.30, 0.30, 0.30))
        q_all, info = gm.compensate(T, orient=True)
        lo, hi = m.joint_limits()
        reached = [q_all] if m.correction is None else [q_all, q_all - gm.predict(q_all).dq]     # the resting arm too
        assert info["margin_rad"] == round(min(float(np.min(np.minimum(q - lo, hi - q))) for q in reached), 3)
        assert info["solver"] == "dls"

    def test_accept_can_veto(self) -> None:
        from pipeline.droop import GravityModel

        gm = GravityModel(model=_model())
        q, info = gm.compensate(_top_down((0.30, 0.30, 0.30)), accept=lambda _q: False)
        assert q is None and "rejected" in info["reason"]


class TestReachableCandidate:
    def _cand(self):
        from pipeline.autonomy import GraspCandidate

        T = np.eye(4)
        T[:3, 1] = [1.0, 0.0, 0.0]
        T[:3, 2] = [0.0, 0.0, -1.0]
        T[:3, 0] = np.cross(T[:3, 1], T[:3, 2])
        T[:3, 3] = [0.27, 0.17, 0.2365]
        return GraspCandidate(seg_id="1", index=0, score=0.9, T_cam=T, T_base=T, width_m=0.037)

    def _plan(self, c):
        from pipeline.autonomy import WorkspaceBox, plan_candidate

        return plan_candidate(c, box=WorkspaceBox(zmin=0.20))

    def test_sampled_pose_wins_when_holdable(self) -> None:
        from pipeline.autonomy import reachable_candidate

        c = self._cand()
        out, how = reachable_candidate(c, self._plan, lambda _n, _T: 0.3, log=lambda *_: None)
        assert out is not None and how["variant"] == "sampled"
        assert np.allclose(out.T_base, c.T_base)

    def test_falls_back_closest_to_the_closing_line(self) -> None:
        from pipeline.autonomy import reachable_candidate

        c = self._cand()

        def margin(_name, T):
            # only jaws turned exactly 12 deg off the sampled line can be held
            off = np.degrees(np.arccos(np.clip(abs(float(T[:3, 1] @ c.T_base[:3, 1])), 0, 1)))
            return 0.2 if abs(off - 12.0) < 0.5 else None

        out, how = reachable_candidate(c, self._plan, margin, log=lambda *_: None)
        assert out is not None
        assert abs(how["closing_offset_deg"]) == 12.0

    def test_turns_no_further_than_the_friction_limit(self) -> None:
        from pipeline.autonomy import MAX_CLOSING_OFFSET_DEG, reachable_candidate

        c = self._cand()
        seen = []

        def margin(_name, T):
            seen.append(float(np.degrees(np.arccos(np.clip(abs(float(T[:3, 1] @ c.T_base[:3, 1])), 0, 1)))))
            return None

        out, how = reachable_candidate(c, self._plan, margin, log=lambda *_: None)
        assert out is None and "holdable" in how["reason"]
        assert max(seen) <= MAX_CLOSING_OFFSET_DEG + 1e-6

    def test_loop_rejects_a_grasp_no_variant_can_hold(self) -> None:
        from pipeline.autonomy import AutonomyLoop, Perception, WorkspaceBox

        moved = []

        class Ex:
            def pose_margin(self, _name, _T):
                return None

            def open_gripper(self):
                return True

            def abort(self):
                pass

            def move(self, name, _T):  # pragma: no cover
                moved.append(name)

        perceived = Perception(candidates=[self._cand()], object_centroid_base=np.array([0.27, 0.17, 0.24]))
        loop = AutonomyLoop(perceive=lambda *_a, **_k: perceived, execute=Ex(), box=WorkspaceBox(zmin=0.20),
                            hand_eye={"placeholder": False, "T_body_cam": np.eye(4).tolist()},
                            max_retries=0, log=lambda *_: None)
        result = loop.run("remote")
        assert not result
        assert result.attempts[0].outcome == "rejected_unreachable"
        assert "holdable" in result.attempts[0].reason
        assert moved == []


class TestRoutes:
    def test_home_skill_unfolds_first(self) -> None:
        from pipeline.skills import RealBackend, RegionState, WorldState

        calls = []

        class Ex:
            def unfold_if_needed(self, xyz=None):
                calls.append(("unfold", tuple(xyz)))

            def move(self, name, T):
                calls.append(("move", name))

        world = WorldState(regions={"home": RegionState("home", (0.30, 0.30, 0.30))})
        RealBackend(executor=Ex(), perceive=None, hand_eye={}, world=world).home()
        assert calls == [("unfold", (0.30, 0.30, 0.30)), ("move", "home")]

    def test_executor_plans_to_the_joint_solution_it_chose(self) -> None:
        from pipeline.safe_executor import SafeExecutor
        from pipeline.table_guard import StaticScene

        got = []

        class Inner:
            client = None

            def move_to_config(self, name, T, q):
                got.append((name, np.asarray(q)))

            def move(self, name, T):  # pragma: no cover
                raise AssertionError("a pose goal would not hold the IK branch")

        ex = SafeExecutor(Inner(), StaticScene.load(), arm="left", scene_check=lambda: True, log=lambda *_: None)
        ex.move("home", _top_down((0.30, 0.30, 0.30)))
        assert got and got[0][0] == "home" and ex.history[-1]["margin_rad"] >= 0.1
        assert ex.pose_margin("home", _top_down((0.30, 0.30, 0.30))) >= 0.1
        assert ex.pose_margin("under", _top_down((0.30, 0.30, 0.10))) is None
        assert len(got) == 1, "pose_margin must not move"


