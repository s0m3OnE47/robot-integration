"""The start of a move: from the held command, checked, and never lower than it may be (2026-12-27)."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import autonomy, hold_start as hs, obstacles as ob
from pipeline.droop import BIMANUAL_URDF, LEFT_JOINTS, ChainModel
from pipeline.table_guard import MAX_SINK_M, TrajectoryGuard
from pipeline.unfold import settled

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pick_place_trials import scene_with_top  # noqa: E402

# the arm as it was left on 2026-12-27: what the motors were told, and where the arm sagged to
HELD = np.array([0.0374, -0.8343, 1.0165, 0.9144, -1.2120, 0.0372, -1.1231])
MEASURED = np.array([0.1242, -0.7872, 1.0546, 0.8913, -1.2095, 0.0410, -1.1114])
TOP = 0.2418


class Dur:
    def __init__(self, sec=0, nanosec=0):
        self.sec, self.nanosec = sec, nanosec

    @property
    def s(self):
        return self.sec + self.nanosec * 1e-9


def traj(qs, T=3.0, t0=0.0, names=LEFT_JOINTS, vel=True):
    qs = np.asarray(qs, dtype=float)
    ts = np.linspace(t0, t0 + T, len(qs))
    v = np.gradient(qs, ts, axis=0) if len(qs) > 1 else np.zeros_like(qs)
    pts = []
    for q, t, dq in zip(qs, ts, v):
        ns = int(round(t * 1e9))
        pts.append(NS(positions=list(q), velocities=list(dq) if vel else [], accelerations=[],
                      time_from_start=Dur(ns // 10 ** 9, ns % 10 ** 9)))
    return NS(joint_names=list(names), points=pts, header=NS(stamp=NS(sec=5, nanosec=5)))


def line(a, b, n=40):
    return np.linspace(a, b, n)


class TestJoin:
    def test_starts_at_the_held_command_and_ends_at_the_goal(self):
        goal = MEASURED + 0.3
        plan = traj(line(MEASURED, goal))
        out = hs.join_from_held(plan, LEFT_JOINTS, HELD)
        P = np.array([p.positions for p in out.points])
        assert np.allclose(P[0], HELD) and np.allclose(P[-1], goal)
        assert np.abs(np.diff(P, axis=0)).max() < 0.03                       # no jump anywhere
        assert np.allclose(plan.points[0].positions, MEASURED)               # the plan itself is untouched

    def test_a_short_leg_is_slowed_down_instead_of_rushing_the_fade(self):
        out = hs.join_from_held(traj(line(MEASURED, MEASURED + 0.001), T=0.2), LEFT_JOINTS, HELD)
        P = np.array([p.positions for p in out.points])
        t = np.array([p.time_from_start.s for p in out.points])
        assert t[-1] > 0.2
        assert np.abs(np.diff(P, axis=0) / np.diff(t)[:, None]).max() <= hs.MAX_FADE_RAD_S + 0.02
        V = np.array([p.velocities for p in out.points])
        assert np.allclose(V[1:-1], np.gradient(P, t, axis=0)[1:-1], atol=0.01)

    def test_a_plan_whose_first_point_is_later_starts_at_zero(self):
        out = hs.join_from_held(traj(line(MEASURED, MEASURED + 0.2), t0=0.02, vel=False), LEFT_JOINTS, HELD)
        assert out.points[0].time_from_start.s == 0.0 and out.points[0].velocities == []

    def test_one_point_plan_still_gets_a_smooth_leg(self):
        out = hs.join_from_held(traj([MEASURED]), LEFT_JOINTS, HELD)
        assert np.allclose(out.points[0].positions, HELD) and np.allclose(out.points[-1].positions, MEASURED)

    def test_joint_order_and_foreign_joints(self):
        names = ["other", *reversed(LEFT_JOINTS)]
        q = np.concatenate([[9.0], MEASURED[::-1]])
        out = hs.join_from_held(traj(line(q, q), names=names), LEFT_JOINTS, HELD)
        assert np.allclose(out.points[0].positions, [9.0, *HELD[::-1]])

    def test_without_a_held_command_the_plan_is_returned(self):
        plan = traj([MEASURED, MEASURED])
        assert hs.held_or_plan(plan, LEFT_JOINTS, None) is plan


class TestCheckStart:
    def test_accepts_a_plan_from_the_sagged_or_the_held_pose(self):
        hs.check_start(traj([MEASURED, HELD]), LEFT_JOINTS, HELD, MEASURED)
        hs.check_start(traj([HELD, MEASURED]), LEFT_JOINTS, HELD, MEASURED)

    @pytest.mark.parametrize("first,held,word", [
        (MEASURED + 0.05, HELD, "moved since"),
        (MEASURED, MEASURED + 0.4, "own weight"),
        (MEASURED, HELD * np.nan, "not numbers"),
    ])
    def test_refuses(self, first, held, word):
        with pytest.raises(hs.StartError, match=word):
            hs.check_start(traj([first, MEASURED]), LEFT_JOINTS, held, MEASURED)

    def test_refuses_an_empty_or_foreign_plan(self):
        with pytest.raises(hs.StartError):
            hs.check_start(traj(np.zeros((0, 7))), LEFT_JOINTS, HELD, MEASURED)
        with pytest.raises(hs.StartError, match="no openarm_left_joint1"):
            hs.check_start(traj([MEASURED], names=["x"] * 7), LEFT_JOINTS, HELD, MEASURED)


class TestTheTouchOf20261227:
    """What was sent then drops the hand 4 cm; what is sent now does not, and a dip on the way is refused."""

    def setup_method(self):
        self.model = ChainModel(BIMANUAL_URDF, arm="left")
        self.guard = TrajectoryGuard(scene_with_top(TOP), "left", droop=True, log=lambda *_: None)

    def test_the_drop_at_the_start_is_gone(self):
        plan = traj(line(MEASURED, HELD))
        now = hs.join_from_held(plan, LEFT_JOINTS, HELD)
        z = lambda t: np.array([self.model.tcp_pose(settled(self.model, p.positions))[2, 3] for p in t.points])  # noqa: E731
        rest = float(self.model.tcp_pose(settled(self.model, HELD))[2, 3])
        assert rest - z(plan).min() > 0.03                                   # the drop that touched the table
        assert rest - z(now).min() < 0.008
        self.guard("home", now)

    def test_a_dip_between_two_poses_is_refused(self):
        low = traj(np.vstack([line(HELD, MEASURED, 20), line(MEASURED, HELD, 20)]))
        with pytest.raises(Exception, match="need >="):
            self.guard("home", low)
        assert MAX_SINK_M <= 0.010


# -- the executor, with ROS replaced ------------------------------------------------------------


class Future:
    def __init__(self, value):
        self.value = value

    def done(self):
        return True

    def result(self):
        return self.value


@pytest.fixture
def ex(monkeypatch):
    """A MoveItExecutor without ROS: ``sent`` holds what would reach the motors."""
    class Follow:
        class Goal:
            trajectory = None

        class Result:
            SUCCESSFUL = 0

    class CancelGoal:
        class Request:
            def __init__(self):
                self.goal_info = NS(goal_id=None)
    class UUID:
        def __init__(self, uuid=None):
            self.uuid = uuid
    class CancelServer:
        def wait_for_service(self, timeout_sec=1.0): return True
        def call_async(self, req): return Future(NS(return_code=0, goals_canceling=[]))
    for name, attrs in (("rclpy", {"spin_until_future_complete": lambda *a, **k: None, "spin_once": lambda *a, **k: None}),
                        ("action_msgs", {}), ("control_msgs", {}),
                        ("action_msgs.srv", {"CancelGoal": CancelGoal}),
                        ("unique_identifier_msgs", {}), ("unique_identifier_msgs.msg", {"UUID": UUID}),
                        ("action_msgs.msg", {"GoalStatus": NS(STATUS_SUCCEEDED=4, STATUS_CANCELED=5, STATUS_ABORTED=6)}),
                        ("control_msgs.action", {"FollowJointTrajectory": Follow})):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    e = object.__new__(autonomy.MoveItExecutor)
    e.arm, e.log, e.sent, e.answer, e.valid = "left", (lambda *_: None), [], (4, 0), True
    e.validator = lambda name, t: e.checked.append(t)
    e.checked = []
    e._arm_joints = lambda: list(LEFT_JOINTS)
    e.client = NS(state_valid=lambda arm, q: e.valid, create_client=lambda kind, name: CancelServer(),
                  destroy_client=lambda server: None)
    e.held_joints = lambda: list(HELD)
    e.current_joints = e._read_joints = lambda: list(MEASURED)

    def send(goal, **kw):
        e.sent.append(goal.trajectory)
        res = NS(status=e.answer[0], result=NS(error_code=e.answer[1], error_string=""))
        return Future(NS(accepted=True, get_result_async=lambda: Future(res)))

    e._exec = NS(send_goal_async=send)
    return e


def _go(e):
    e._execute("leg", True, traj(line(MEASURED, MEASURED + 0.2)), "", timeout_s=5.0)


class TestSending:
    def test_the_joined_path_is_what_is_checked_and_sent(self, ex):
        _go(ex)
        assert ex.sent[0] is ex.checked[0] and np.allclose(ex.sent[0].points[0].positions, HELD)
        assert (ex.sent[0].header.stamp.sec, ex.sent[0].header.stamp.nanosec) == (0, 0)

    def test_a_stopped_move_is_not_a_finished_move(self, ex):
        ex.answer = (5, 0)                       # what the controller answers after Stop: cancelled, code 0
        with pytest.raises(autonomy.ExecutionError, match="stopped before its end"):
            _go(ex)

    def test_a_failed_move_is_reported(self, ex):
        ex.answer = (6, -4)
        with pytest.raises(autonomy.ExecutionError, match="error_code=-4"):
            _go(ex)

    @pytest.mark.parametrize("break_it", ["held", "guard", "collision", "moved"])
    def test_nothing_is_sent_after_a_refusal(self, ex, break_it):
        if break_it == "held":
            ex.held_joints = lambda: None
        elif break_it == "collision":
            ex.valid = False
        elif break_it == "moved":
            ex.current_joints = lambda: list(MEASURED + 0.1)
            ex.held_joints = lambda: list(HELD + 0.1)
        else:
            def no(*_a):
                raise RuntimeError("too low")
            ex.validator = no
        with pytest.raises(autonomy.ExecutionError):
            _go(ex)
        assert ex.sent == []


class TestOwnArm:
    q = dict(zip(LEFT_JOINTS, MEASURED))

    def _blob(self, c, r=0.02):
        g = np.linspace(-r, r, 7)
        return np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3) + np.asarray(c)

    def test_the_arm_goes_and_a_separate_object_stays(self):
        hand = ChainModel(BIMANUAL_URDF, arm="left").fk(MEASURED)["openarm_left_hand"][:3, 3]
        arm = self._blob(hand, 0.05)
        box = self._blob(hand + [0.35, -0.3, -0.05])
        own = ob.own_arm_mask(np.vstack([arm, box]), self.q, table_top_z=TOP)
        assert own[:len(arm)].mean() > 0.5 and not own[len(arm):].any()

    def test_nothing_low_on_the_table_is_ever_removed(self):
        tcp = ChainModel(BIMANUAL_URDF, arm="left").tcp_pose(MEASURED)[:3, 3]
        low = self._blob([tcp[0], tcp[1], TOP + 0.01], 0.012)
        assert not ob.own_arm_mask(low, self.q, table_top_z=TOP).any()
        assert not ob.own_arm_mask(np.full((4, 3), np.nan), self.q, table_top_z=TOP).any()
