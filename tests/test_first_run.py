#!/usr/bin/env python3
"""The first-run stop, the corrected between-jaws guard sample, and the descent refusal.

Offline: no ROS, no MoveIt. Planner and hardware are faked.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import planner as P  # noqa: E402
from pipeline import skills as S  # noqa: E402
from pipeline.autonomy import (AutonomyLoop, DescentRefused, GraspCandidate, Perception,  # noqa: E402
                               WorkspaceBox)
from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel  # noqa: E402
from pipeline.safe_executor import SafeExecutor  # noqa: E402
from pipeline.sag_check import measured_sag_report, pad_height_m, report_lines  # noqa: E402
from pipeline.table_guard import (ARM_SAMPLE_POINTS, FINGERTIP_Z, TIP_RADIUS, StaticScene,  # noqa: E402
                                  arm_points, check_target, check_trajectory, target_points, workspace_zmin)

TOP = 0.2240
CAPTURE = ROOT / "outputs" / "grasp_runs" / "20261105_020554"


def _scene() -> StaticScene:
    return StaticScene.from_dict({"table": {"top_z": TOP, "x_near": 0.161, "x_far": 1.0,
                                            "y_min": -0.7, "y_max": 0.7, "measured": True}})


def _model() -> ChainModel:
    return ChainModel(BIMANUAL_URDF, arm="left")


def _down(xyz, yaw=0.0) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = xyz
    return T


# --- the guard sample ----------------------------------------------------------------


class TestBetweenJawsSample:
    def test_matches_check_targets_centre_tip(self) -> None:
        sample = [p for p in ARM_SAMPLE_POINTS if p[0] == "hand_tcp" and not any(p[1])]
        assert len(sample) == 1
        _suffix, _off, radius, category = sample[0]
        assert category == "tip"
        assert radius == pytest.approx(FINGERTIP_Z + TIP_RADIUS)
        # same lowest point as the centre tip of check_target, for a tool pointing down
        T = _down((0.27, 0.17, 0.25))
        pts, radii, cats = target_points(T)
        centre = [i for i, c in enumerate(cats) if c == "tip" and abs(pts[i][1] - T[1, 3]) < 1e-9]
        assert len(centre) == 1
        assert float(pts[centre[0]][2] - radii[centre[0]]) == pytest.approx(T[2, 3] - radius)

    def test_the_two_guards_agree_at_the_grasp_floor(self) -> None:
        from pipeline.curobo_pick import CuroboPickExecutor
        from pipeline.perceive import GRASP_ABOVE_FLOOR_M

        scene = _scene()
        model = _model()
        gm = GravityModel(model=model)
        T = _down((0.2711, 0.174, workspace_zmin(scene) + GRASP_ABOVE_FLOOR_M), yaw=np.radians(-78))
        assert check_target(scene, T).ok
        q, info = gm.compensate(T, orient=True)
        assert q is not None, info.get("reason")
        if model.correction:      # the path guard judges by the lowest fit, so the picker lifts the grasp by what that lacks
            picker = SimpleNamespace(gm=gm, _scene=lambda: scene)
            seen = SimpleNamespace(feasible=np.array([True]), q_cmd=q[None])
            up = CuroboPickExecutor._raise_for_lowest_fit(picker, T[None], seen, TOP + 0.015)[0]
            assert 0.001 < up[2, 3] - T[2, 3] < 0.006
            q, info = gm.compensate(up, orient=True)
        rep = check_trajectory(scene, model, np.vstack([q, q]), gravity=gm)
        assert rep.ok, rep.reason

    def test_a_real_palm_violation_is_still_refused(self) -> None:
        """A real configuration: palm 11.7 mm from the table, pads 28 mm clear."""
        scene = _scene()
        model = _model()
        # joint 7 is negated against the recorded value: the pose was described with the old,
        # reversed joint 7 model, and this keeps the hand where the test means it (DECISIONS D15)
        q = np.array([0.816, -0.215, 0.361, 0.527, -0.769, 0.295, -0.564])
        if model.correction:      # the same for the left-hand correction
            q = q + model.correction.aim.delta + model.correction.aim.bend * model.gravity_torques(q)
        pts, radii, cats, _labels = arm_points(model, q)
        clearance = scene.min_sdf(pts)[0] - radii
        assert min(c for c, k in zip(clearance, cats) if k == "tip") > scene.clearance.fingertip_m
        rep = check_trajectory(scene, model, np.vstack([q, q]))
        assert not rep.ok
        # with the correction the guard knows the whole open finger: its outer face is in the table edge before the palm
        part, need = (("real left_finger", scene.clearance.fingertip_m) if model.correction else
                      ("hand", scene.clearance.palm_m))
        assert rep.worst_point == part
        assert rep.required_m == pytest.approx(need)

    def test_transit_clearance_is_unchanged(self) -> None:
        """Away from both ends of a move the sample still has to clear 40 mm."""
        scene = _scene()
        assert scene.clearance.transit_m == pytest.approx(0.040)
        assert scene.clearance.palm_m == pytest.approx(0.020)
        model = _model()
        gm = GravityModel(model=model)
        # home -> a low pose over the table -> over the tape: the low pose is far from both ends
        # (joint 7 negated with the corrected model, DECISIONS D15)
        home = [0.038, -0.834, 1.017, 0.914, -1.212, 0.037, -1.123]
        low = [0.056, -0.562, 1.387, 1.012, -0.518, -0.611, -0.751]
        tape = [-0.114, 0.082, 1.496, 0.833, -0.819, -0.359, -1.13]
        rep = check_trajectory(scene, model, np.vstack([np.linspace(home, low, 12), np.linspace(low, tape, 12)]),
                               gravity=gm)
        assert not rep.ok
        assert rep.required_m == pytest.approx(0.040, abs=1e-3)


# --- the stop -------------------------------------------------------------------------


def _pick_world() -> S.WorldState:
    return S.WorldState.from_dict({
        "frame": "openarm_body_link0", "scan_age_s": None,
        "objects": {"remote_1": {"label": "remote_1", "xyz": [0.27, 0.17, 0.2425], "graspable": True, "top_z": 0.2425},
                    "tape_2": {"label": "tape_2", "xyz": [0.28, -0.02, 0.259], "top_z": 0.259}},
        "regions": {"home": {"xyz": [0.30, 0.30, 0.30]}}, "held": None})


PLAN = [{"plan": [{"skill": "scan", "args": {}}, {"skill": "grasp", "args": {"object": "remote_1"}},
                  {"skill": "lift", "args": {"dz": 0.06}}, {"skill": "place_on", "args": {"support": "tape_2"}},
                  {"skill": "home", "args": {}}], "reason": "test"}]
INSTRUCTION = "put the remote on top of the tape"


def _scan_objects():
    return {"remote_1": {"label": "remote_1", "xyz": [0.27, 0.17, 0.2425], "width_m": 0.037, "top_z": 0.2425,
                         "graspable": True, "visible": True},
            "tape_2": {"label": "tape_2", "xyz": [0.28, -0.02, 0.259], "top_z": 0.259, "visible": True}}


def _runner(backend):
    world = _pick_world()
    planner = P.Planner(P.ScriptedProposer({INSTRUCTION: PLAN}), log=lambda *_a: None)
    return P.PlanRunner(planner, backend, world, log=lambda *_a: None)


class TestStopWithFakeBackend:
    def test_stops_after_the_approach_and_sends_nothing_else(self) -> None:
        fake = S.FakeBackend(scan_objects=_scan_objects())
        with pytest.raises(S.StagedStop) as caught:
            _runner(S.StopAtPregrasp(fake, log=lambda *_a: None)).run(INSTRUCTION)
        assert caught.value.reached
        assert [c.skill for c in fake.calls] == ["scan", "approach_only"]

    def test_a_failed_approach_gets_no_retry_replan_or_home(self) -> None:
        fake = S.FakeBackend(scan_objects=_scan_objects(),
                             script={"approach_only": [(False, "plan_failed", "no plan")]})
        with pytest.raises(S.StagedStop) as caught:
            _runner(S.StopAtPregrasp(S.RetryingBackend(fake), log=lambda *_a: None)).run(INSTRUCTION)
        assert not caught.value.reached
        assert [c.skill for c in fake.calls] == ["scan", "approach_only"]

    def test_a_failed_scan_ends_the_run_without_motion(self) -> None:
        fake = S.FakeBackend(scan_objects=_scan_objects(), script={"scan": [(False, "no_stream", "no video")]})
        with pytest.raises(S.StagedStop) as caught:
            _runner(S.StopAtPregrasp(fake, log=lambda *_a: None)).run(INSTRUCTION)
        assert not caught.value.reached
        assert [c.skill for c in fake.calls] == ["scan"]

    def test_no_other_skill_runs_ahead_of_the_grasp(self) -> None:
        fake = S.FakeBackend(scan_objects=_scan_objects())
        stop = S.StopAtPregrasp(fake, log=lambda *_a: None)
        ctx = _pick_world().context(S.SCAN_TTL_S)
        with pytest.raises(S.StagedStop) as caught:
            stop.execute(S.SkillCall("place", {"target": "home"}), ctx)
        assert not caught.value.reached and fake.calls == []

    def test_default_run_is_unchanged(self) -> None:
        fake = S.FakeBackend(scan_objects=_scan_objects())
        report = _runner(fake).run(INSTRUCTION)
        assert report
        assert [c.skill for c in fake.calls] == ["scan", "grasp", "lift", "place_on", "home"]

    def test_run_instruction_simulate_writes_the_stop_report(self, tmp_path, monkeypatch) -> None:
        spec = importlib.util.spec_from_file_location("run_instruction", ROOT / "scripts" / "run_instruction.py")
        ri = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ri)
        monkeypatch.setattr(ri, "OUT_ROOT", tmp_path / "runs")
        proposals = tmp_path / "p.json"
        proposals.write_text(json.dumps({INSTRUCTION: [{"plan": [
            {"skill": "scan", "args": {}}, {"skill": "grasp", "args": {"object": "package_1"}},
            {"skill": "lift", "args": {"dz": 0.06}}, {"skill": "place", "args": {"target": "bin"}},
            {"skill": "home", "args": {}}], "reason": "test"}]}))
        world = tmp_path / "w.json"
        world.write_text(json.dumps({"frame": "openarm_body_link0", "scan_age_s": None,
                                     "objects": {"package_1": {"label": "package", "xyz": [0.30, 0.12, 0.237],
                                                               "graspable": True}},
                                     "regions": {"home": {"xyz": [0.30, 0.30, 0.30]}, "bin": {"xyz": [0.24, 0.20, 0.30]}},
                                     "held": None}))
        report = tmp_path / "stop.json"
        rc = ri.main([INSTRUCTION, "--simulate", "--stop-at", "pregrasp", "--proposals", str(proposals),
                      "--world", str(world), "--stop-report", str(report)])
        assert rc == 0
        assert json.loads(report.read_text())["reached"] is True


class _ExecRecorder:
    """Stands where SafeExecutor stands; records every command."""

    def __init__(self):
        self.sent = []

    def pose_margin(self, _name, _T):
        return 0.2

    def move(self, name, _T):
        self.sent.append(("move", name))

    def sag_report(self, T_grasp, *, object_top_z=None):
        self.sent.append(("measure", None))
        return {"pad_height_mm": 4.4}

    def __getattr__(self, item):
        def command(*_a, **_k):
            self.sent.append((item, None))
            return True
        return command


def _candidate() -> GraspCandidate:
    T = _down((0.2711, 0.174, 0.237), yaw=np.radians(-78))
    return GraspCandidate(seg_id="1", index=0, score=0.9, T_cam=T, T_base=T, width_m=0.037)


class TestRealBackendApproach:
    def test_sends_only_the_pregrasp(self) -> None:
        ex = _ExecRecorder()
        perception = Perception(candidates=[_candidate()], object_centroid_base=np.array([0.27, 0.17, 0.24]))
        real = S.RealBackend(executor=ex, perceive=lambda *_a, **_k: perception, hand_eye={"placeholder": False},
                             world=_pick_world(), box=WorkspaceBox(zmin=0.20), log=lambda *_a: None)
        evidence = real.approach_only(object="remote_1")
        assert ex.sent == [("unfold_if_needed", None), ("move", "pregrasp"), ("measure", None)]
        assert evidence["sag"] == {"pad_height_mm": 4.4}


# --- the measured sag, and the refusal ------------------------------------------------


def _report_at(extra_sag_rad=None):
    """Pregrasp and grasp solved for real; the 'measured' state is what the model predicts, plus an error."""
    model = _model()
    gm = GravityModel(model=model)
    T_g = _down((0.2711, 0.174, 0.237), yaw=np.radians(-78))
    T_p = T_g.copy()
    T_p[2, 3] += 0.08
    q_g, _ = gm.compensate(T_g, orient=True)
    q_p, _ = gm.compensate(T_p, orient=True, q0=q_g, continuity=True)
    assert q_g is not None and q_p is not None
    q_m = q_p - gm.predict(q_p).dq
    if extra_sag_rad is not None:
        q_m = q_m + np.asarray(extra_sag_rad)
    return model, gm, T_p, q_p, q_m, T_g, q_g


class TestSagReport:
    def _rep(self, extra=None):
        model, gm, T_p, q_p, q_m, T_g, q_g = _report_at(extra)
        return measured_sag_report(model, gm, T_target=T_p, q_cmd=q_p, q_measured=q_m, T_grasp=T_g, q_grasp_cmd=q_g,
                                   table_top_z=TOP, fingertip_m=0.004, object_top_z=0.2425)

    def test_every_logged_field_is_present(self) -> None:
        rep = self._rep()
        for key in ("target_tcp", "commanded_tcp", "predicted_settled_tcp", "measured_fk_tcp", "predicted_sag_mm",
                    "measured_sag_mm", "pad_height_mm"):
            assert key in rep
        text = "\n".join(report_lines(rep))
        assert "predicted settled TCP" in text and "measured /joint_states" in text and "pad height" in text

    def test_measured_equal_to_predicted_gives_the_model_pad_height(self) -> None:
        rep = self._rep()
        assert rep["measured_sag_mm"] == pytest.approx(rep["predicted_sag_mm"], abs=0.2)
        assert rep["pad_height_mm"] == pytest.approx(rep["pad_height_model_mm"], abs=0.3)
        assert rep["pad_height_model_mm"] == pytest.approx(4.5, abs=0.5)
        assert rep["descent_ok"]

    def test_more_sag_than_predicted_is_refused(self) -> None:
        # 5 mrad more at the shoulder lift: several mm at the hand
        rep = self._rep(extra=[0.0, 0.0, 0.0, 0.005, 0.0, 0.0, 0.0])
        lower = self._rep(extra=[0.0, 0.0, 0.0, -0.005, 0.0, 0.0, 0.0])
        worst = min((rep, lower), key=lambda r: r["pad_height_mm"])
        assert worst["pad_height_mm"] < 4.0
        assert not worst["descent_ok"]

    def test_less_sag_keeps_the_pads_up(self) -> None:
        rep = self._rep(extra=[0.0, 0.0, 0.0, 0.005, 0.0, 0.0, 0.0])
        lower = self._rep(extra=[0.0, 0.0, 0.0, -0.005, 0.0, 0.0, 0.0])
        best = max((rep, lower), key=lambda r: r["pad_height_mm"])
        assert best["descent_ok"]

    def test_pad_height_reads_the_lowest_pad(self) -> None:
        assert pad_height_m(_down((0.27, 0.17, TOP + 0.0130)), TOP) == pytest.approx(0.0045)


class _InnerWithJoints:
    """Measures whatever the test says; records moves."""

    client = None

    def __init__(self, q_measured):
        self.q_measured = q_measured
        self.moves = []

    def move_to_config(self, name, _T, _q):
        self.moves.append(name)

    def measured_joints(self):
        return self.q_measured

    def open_gripper(self):
        return True

    def close_gripper(self, _p):
        self.moves.append("close")
        return True

    def finger_position(self):
        return 0.02

    def retreat(self):
        pass

    def abort(self):
        pass

    def now(self):
        return 0.0


class TestDescentRefusal:
    def _executor(self, q_measured_fn):
        scene = _scene()
        inner = _InnerWithJoints(None)
        ex = SafeExecutor(inner, scene, arm="left", scene_check=lambda: True, log=lambda *_a: None)
        T_g = _down((0.2711, 0.174, 0.237), yaw=np.radians(-78))
        T_p = T_g.copy()
        T_p[2, 3] += 0.08
        ex.move("pregrasp", T_p)
        q_cmd = np.asarray(ex._q_seed)
        inner.q_measured = list(q_measured_fn(q_cmd, ex._gm))
        return ex, inner, T_g

    def test_passes_when_the_arm_sags_as_predicted(self) -> None:
        ex, _inner, T_g = self._executor(lambda q, gm: q - gm.predict(q).dq)
        rep = ex.descent_check(T_g)
        assert rep["descent_ok"]

    def test_refuses_when_the_arm_sags_further(self) -> None:
        """All of the shoulder and elbow lag 10% more than the model says."""
        ex, _inner, T_g = self._executor(lambda q, gm: q - 1.10 * gm.predict(q).dq)
        with pytest.raises(DescentRefused, match="pads would be"):
            ex.descent_check(T_g)

    def test_missing_joint_state_is_not_a_pass(self) -> None:
        from pipeline.autonomy import ExecutionError

        ex, inner, T_g = self._executor(lambda q, gm: q)
        inner.q_measured = None
        with pytest.raises(ExecutionError, match="no joint state"):
            ex.descent_check(T_g)

    def test_the_loop_stops_at_pregrasp_and_does_not_retry(self) -> None:
        moves = []

        class Ex:
            def open_gripper(self):
                return True

            def move(self, name, _T):
                moves.append(name)

            def descent_check(self, _T):
                raise DescentRefused("pads would be 2.0 mm above the table")

            def abort(self):
                pass

        perception = Perception(candidates=[_candidate()], object_centroid_base=np.array([0.27, 0.17, 0.24]))
        loop = AutonomyLoop(perceive=lambda *_a, **_k: perception, execute=Ex(), box=WorkspaceBox(zmin=0.20),
                            hand_eye={"placeholder": False}, log=lambda *_a: None)
        result = loop.run("remote")
        assert not result
        assert result.reason == "descent_refused"
        assert moves == ["pregrasp"]


class TestUnfoldStateKnown:
    def test_no_joint_state_is_not_read_as_already_up(self) -> None:
        from pipeline.autonomy import ExecutionError

        class Inner:
            client = None

            def current_joints(self):
                return None

        ex = SafeExecutor(Inner(), _scene(), arm="left", log=lambda *_a: None)
        with pytest.raises(ExecutionError, match="no joint state"):
            ex.unfold_if_needed()


# --- no side-swing on the first run, and the way back down ------------------------------


class TestSideSwingFlag:
    def test_executor_passes_no_fallback_by_default(self, monkeypatch) -> None:
        import pipeline.unfold as U

        seen = {}

        def fake_plan(*_a, **kw):
            seen.update(kw)
            return U.UnfoldPlan(ok=False, reason="route back_two_via: refused")

        monkeypatch.setattr(U, "plan_unfold", fake_plan)
        from pipeline.autonomy import ExecutionError

        class Inner:
            client = None
            validator = None

            def current_joints(self):
                return [0.842, -0.008, -0.074, 0.021, 0.063, 0.003, -0.012]

            def move_joints(self, *_a):  # pragma: no cover
                raise AssertionError("no leg may move when the back route fails")

        ex = SafeExecutor(Inner(), _scene(), arm="left", log=lambda *_a: None)
        with pytest.raises(ExecutionError, match="unfold not cleared"):
            ex.unfold_if_needed()
        assert seen["allow_side_swing"] is False

    @pytest.mark.parametrize("script", ["run_instruction", "auto_session"])
    def test_first_run_cannot_allow_the_side_swing(self, script) -> None:
        spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        argv = ["--stop-at", "pregrasp", "--allow-side-swing"]
        if script == "run_instruction":
            argv = ["go", *argv]
        with pytest.raises(SystemExit) as caught:
            mod.main(argv)
        assert caught.value.code == 2


class FakeTraj:
    def __init__(self, q):
        self.points = [type("P", (), {"positions": list(q)})() for _ in range(3)]


class FoldClient:
    """Plans anything unless ``fail`` says otherwise."""

    def __init__(self, fail=()):
        self.fail = fail
        self.calls = []

    def plan_joints(self, arm, positions, start_state=None):
        self.calls.append(list(positions))
        for q in self.fail:
            if np.allclose(positions, q, atol=1e-6):
                return False, None, "MoveIt error_code=99999"
        return True, FakeTraj(positions), "ok"


class FoldGuard:
    def __init__(self, refuse=()):
        self.refuse = set(refuse)
        self.seen = []

    def __call__(self, name, _traj):
        self.seen.append(name)
        return type("R", (), {"ok": name not in self.refuse, "min_clearance_m": 0.06,
                              "reason": "guard refused" if name in self.refuse else "ok"})()


class FoldExecutor:
    def __init__(self, q, client=None, fail_at=None):
        self.q = q
        self.client = client or FoldClient()
        self.fail_at = fail_at
        self.moved = []
        self.aborted = False

    def current_joints(self):
        return self.q

    def move_joints(self, name, q):
        from pipeline.autonomy import ExecutionError

        if name == self.fail_at:
            raise ExecutionError(f"{name} refused before execution")
        self.moved.append((name, list(q)))

    def abort(self):
        self.aborted = True


# the pregrasp of the first pick, joint 7 negated with the corrected model (DECISIONS D15)
Q_PREGRASP = [-0.0389, -0.7749, 1.3004, 1.4375, -0.7802, -0.6066, -1.0992]


def _fold_module():
    spec = importlib.util.spec_from_file_location("fold_arm", ROOT / "scripts" / "fold_arm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFoldArm:
    def _run(self, ex, *, answer="GO", guard=None, scene_ok=True, dry_run=False, lines=None):
        mod = _fold_module()
        out = [] if lines is None else lines
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return answer

        rc = mod.run_fold(ex, guard or FoldGuard(), top_z=TOP, scene_ok=lambda: scene_ok, model=_model(),
                          ask=ask, log=out.append, dry_run=dry_run)
        return mod, rc, asked

    def test_folds_in_order_after_a_typed_go(self) -> None:
        from pipeline.unfold import BACK_ROUTES, EDGE_VIA_RAISE_M, fold_goal

        ex = FoldExecutor(Q_PREGRASP)
        mod, rc, asked = self._run(ex)
        assert rc == mod.OK and len(asked) == 1
        assert [n for n, _q in ex.moved] == ["fold_raise", "fold_to_via2", "fold_to_via1", "fold_to_hanging"]
        # it lifts first, and passes over the via by the extra height once the arm has sagged
        m = _model()
        from pipeline.unfold import settled
        z = lambda q: float(m.tcp_pose(settled(m, q))[2, 3])  # noqa: E731
        assert z(ex.moved[0][1]) == pytest.approx(float(m.tcp_pose(np.array(Q_PREGRASP))[2, 3]) + 0.06, abs=2e-3)
        assert z(ex.moved[1][1]) == pytest.approx(
            float(m.tcp_pose(np.array(BACK_ROUTES[0][1][1]))[2, 3]) + EDGE_VIA_RAISE_M[0], abs=2e-3)

    def test_the_plain_via_and_no_lift_stay_as_the_last_try(self) -> None:
        from pipeline.unfold import BACK_ROUTES, fold_goal, plan_fold_from

        class OnlyPlain(FoldClient):
            def plan_joints(self, arm, positions, start_state=None):
                plain = any(np.allclose(positions, q, atol=1e-6) for q in (*BACK_ROUTES[0][1], fold_goal(_model())))
                self.calls.append(list(positions))
                return (True, FakeTraj(positions), "ok") if plain else (False, None, "no")

        plan = plan_fold_from(OnlyPlain(), FoldGuard(), Q_PREGRASP, top_z=TOP, model=_model())
        assert plan.ok, plan.reason
        assert np.allclose(plan.legs[0].q_to, BACK_ROUTES[0][1][1], atol=1e-6) and "leaving straight" in plan.reason

    def test_goal_is_hanging(self) -> None:
        from pipeline.unfold import fold_goal

        ex = FoldExecutor(Q_PREGRASP)
        self._run(ex)
        assert np.allclose(ex.moved[-1][1], fold_goal(_model()), atol=1e-6)

    def test_missing_joint_states_refuse_before_anything(self) -> None:
        ex = FoldExecutor(None)
        mod, rc, asked = self._run(ex)
        assert rc == mod.NO_STATE and asked == [] and ex.moved == [] and ex.client.calls == []

    @pytest.mark.parametrize("answer", ["", "go now", "y", "no"])
    def test_anything_but_go_sends_nothing(self, answer) -> None:
        ex = FoldExecutor(Q_PREGRASP)
        lines = []
        mod, rc, _asked = self._run(ex, answer=answer, lines=lines)
        assert rc == mod.DECLINED and ex.moved == []
        assert any("Do not stop bring-up" in line for line in lines)

    def test_lowercase_go_is_accepted(self) -> None:
        ex = FoldExecutor(Q_PREGRASP)
        mod, rc, _asked = self._run(ex, answer="go")
        assert rc == mod.OK and len(ex.moved) == 4

    def test_dry_run_sends_nothing(self) -> None:
        ex = FoldExecutor(Q_PREGRASP)
        mod, rc, asked = self._run(ex, dry_run=True)
        assert rc == mod.OK and asked == [] and ex.moved == []

    def test_missing_table_refuses(self) -> None:
        ex = FoldExecutor(Q_PREGRASP)
        mod, rc, asked = self._run(ex, scene_ok=False)
        assert rc == mod.REFUSED and asked == [] and ex.moved == []

    def test_a_refused_leg_lifts_first_and_is_never_relaxed(self) -> None:
        guard = FoldGuard()
        calls = {"n": 0}

        def refuse_first(name, traj):
            calls["n"] += 1
            if calls["n"] == 1:
                return type("R", (), {"ok": False, "min_clearance_m": 0.028, "reason": "guard refused"})()
            return guard(name, traj)

        ex = FoldExecutor(Q_PREGRASP)
        mod = _fold_module()
        rc = mod.run_fold(ex, refuse_first, top_z=TOP, scene_ok=lambda: True, model=_model(), ask=lambda _p: "GO",
                          log=lambda *_a: None)
        assert rc == mod.OK
        assert [n for n, _q in ex.moved] == ["fold_raise", "fold_to_via2", "fold_to_via1", "fold_to_hanging"]
        up = _model().tcp_pose(ex.moved[0][1])[2, 3]
        assert up > _model().tcp_pose(Q_PREGRASP)[2, 3]

    def test_every_refusal_ends_with_nothing_sent(self) -> None:
        ex = FoldExecutor(Q_PREGRASP)
        lines = []
        names = ("fold_to_via2", "fold_to_via1", "fold_to_hanging", "fold_raise")
        mod, rc, asked = self._run(ex, guard=FoldGuard(refuse=names), lines=lines)
        assert rc == mod.REFUSED and asked == [] and ex.moved == []
        assert any("--allow-side-swing" in line for line in lines)
        sides = [np.asarray(v) for v in __import__("pipeline.unfold", fromlist=["x"]).DEFAULT_VIAS]
        assert not any(np.allclose(c, v, atol=1e-6) for c in ex.client.calls for v in sides)

    def test_failure_mid_way_stops_there_and_says_hold(self) -> None:
        ex = FoldExecutor(Q_PREGRASP, fail_at="fold_to_via1")
        lines = []
        mod, rc, _asked = self._run(ex, lines=lines)
        assert rc == mod.FAILED
        assert [n for n, _q in ex.moved] == ["fold_raise", "fold_to_via2"] and ex.aborted
        assert any("Do not stop bring-up" in line for line in lines)

    def test_already_hanging_moves_nothing(self) -> None:
        from pipeline.unfold import _hanging

        ex = FoldExecutor(_hanging(_model()).tolist())
        mod, rc, asked = self._run(ex)
        assert rc == mod.OK and asked == [] and ex.moved == [] and ex.client.calls == []

    def test_hand_under_the_table_away_from_hanging_is_refused(self) -> None:
        low = [0.3, -0.008, -0.074, 0.021, 0.063, 0.003, -0.012]
        ex = FoldExecutor(low)
        mod, rc, asked = self._run(ex)
        assert rc == mod.REFUSED and asked == [] and ex.moved == []


class TestStopPrintsTheWayDown:
    def test_warning_names_the_command(self) -> None:
        assert "do not stop bring-up while the arm is raised" in S.RAISED_ARM_WARNING
        assert "python3 scripts/fold_arm.py" in S.RAISED_ARM_WARNING

    def test_run_instruction_prints_it(self, tmp_path, capsys) -> None:
        spec = importlib.util.spec_from_file_location("run_instruction", ROOT / "scripts" / "run_instruction.py")
        ri = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ri)
        args = type("A", (), {"stop_at": "pregrasp", "stop_report": None})()
        ri.finish_staged_stop(S.StagedStop(True, "at pregrasp"), args, tmp_path, print)
        assert S.RAISED_ARM_WARNING in capsys.readouterr().out


class TestDipReport:
    def test_trace_gives_the_start_dip(self) -> None:
        model, gm, T_p, q_p, q_m, T_g, q_g = _report_at()
        start = q_m
        dropped = q_m - gm.predict(q_m).dq
        rep = measured_sag_report(model, gm, T_target=T_p, q_cmd=q_p, q_measured=q_m, T_grasp=T_g, q_grasp_cmd=q_g,
                                  table_top_z=TOP, fingertip_m=0.004, leg_trace=[start, dropped, q_m])
        assert rep["leg_start_dip_mm"] > 20
        assert rep["leg_start_dip_mm"] == pytest.approx(rep["leg_start_dip_model_mm"], abs=3)
        assert "dip at the start" in "\n".join(report_lines(rep))


# --- the session ----------------------------------------------------------------------


def _load_session():
    spec = importlib.util.spec_from_file_location("auto_session", ROOT / "scripts" / "auto_session.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SAG = {"target_tcp": [0.27, 0.17, 0.317], "commanded_tcp": [0.32, 0.17, 0.36], "predicted_settled_tcp": [0.27, 0.17, 0.317],
       "measured_fk_tcp": [0.27, 0.17, 0.316], "measured_minus_target_mm": [0, 0, -1], "measured_tool_tilt_error_deg": 0.2,
       "predicted_sag_mm": [-50, 0, -40], "measured_sag_mm": [-50, 0, -41], "sag_error_mm": [0, 0, -1],
       "sag_ratio_measured_over_predicted": 1.01, "pad_height_mm": 3.5, "pad_height_same_offset_mm": 3.5,
       "pad_height_same_ratio_mm": 3.6, "pad_height_model_mm": 4.5, "required_pad_height_mm": 4.0, "descent_ok": False,
       "pad_minus_object_top_mm": -14.0}


@pytest.mark.skipif(not (CAPTURE / "depth.npy").is_file(), reason="recorded run not present")
class TestSession:
    def _run(self, tmp_path, monkeypatch, argv, reached=True):
        a = _load_session()
        scene = tmp_path / "static_scene.yaml"
        shutil.copy(ROOT / "config" / "static_scene.yaml", scene)
        monkeypatch.setattr(a, "SCENE_YAML", scene)
        monkeypatch.setattr(a, "OUT_ROOT", tmp_path / "out")
        monkeypatch.setattr(a, "ensure_stream", lambda s, j: True)
        monkeypatch.setattr(a.subprocess, "run", lambda *x, **k: None)
        monkeypatch.setattr(a.subprocess, "Popen", lambda *x, **k: None)
        monkeypatch.setattr("builtins.input", lambda *_a: "GO")
        import pipeline.perceive as perceive
        monkeypatch.setattr(perceive, "capture", lambda prompt, jetson=None: CAPTURE)
        cmds = []

        def fake_run(self, cmd, env=None, timeout=None):
            cmds.append([str(c) for c in cmd])
            if "--stop-report" in cmds[-1]:
                path = Path(cmds[-1][cmds[-1].index("--stop-report") + 1])
                path.write_text(json.dumps({"reached": reached, "reason": "at pregrasp; nothing further was sent"
                                            if reached else "approach failed", "evidence": {"sag": SAG}}))
                return 0 if reached else 3
            return 0

        monkeypatch.setattr(a.Session, "run", fake_run)
        # Only the fake session reaches the downstream staging logic.
        monkeypatch.setattr("pipeline.pickup_guard.refusal", lambda arm="left": None)
        rc = a.main(argv)
        execute = [c for c in cmds if "--execute" in c]
        summary = next((tmp_path / "out").glob("*/summary.md")).read_text()
        return rc, execute, summary, a

    def test_first_run_stops_at_pregrasp_and_logs_the_sag(self, tmp_path, monkeypatch) -> None:
        rc, execute, summary, a = self._run(tmp_path, monkeypatch, ["--llm", "none", "--stop-at", "pregrasp"])
        assert rc == 0
        assert len(execute) == 2                    # home, then the pick, and nothing after it
        assert a.HOME in execute[0] and "--stop-at" not in execute[0]
        assert execute[1][execute[1].index("--stop-at") + 1] == "pregrasp"
        for needle in ("target TCP", "commanded TCP", "predicted settled TCP", "measured /joint_states",
                       "sag per axis", "pad height", "arm is holding", "as asked",
                       "do not stop bring-up while the arm is raised", "python3 scripts/fold_arm.py"):
            assert needle in summary, needle

    def test_stopping_short_is_reported_as_such(self, tmp_path, monkeypatch) -> None:
        rc, execute, summary, _a = self._run(tmp_path, monkeypatch, ["--llm", "none", "--stop-at", "pregrasp"],
                                             reached=False)
        assert rc == 7 and "did not reach pregrasp" in summary and len(execute) == 2

    def test_default_session_has_no_stop(self, tmp_path, monkeypatch) -> None:
        rc, execute, summary, _a = self._run(tmp_path, monkeypatch, ["--llm", "none"])
        assert rc == 0 and len(execute) == 2
        assert all("--stop-at" not in c for c in execute)
        assert "all instructions completed" in summary

    def test_session_names_the_back_route(self, tmp_path, monkeypatch) -> None:
        _rc, _ex, summary, _a = self._run(tmp_path, monkeypatch, ["--dry-run", "--llm", "none"])
        assert "back_two_via" in summary and "route the hand sideways" not in summary
        assert "--allow-side-swing" in summary

    def test_side_swing_flag_reaches_a_default_run(self, tmp_path, monkeypatch) -> None:
        rc, execute, _summary, _a = self._run(tmp_path, monkeypatch, ["--llm", "none", "--allow-side-swing"])
        assert rc == 0 and all("--allow-side-swing" in c for c in execute)

    def test_no_side_swing_flag_on_a_default_run(self, tmp_path, monkeypatch) -> None:
        _rc, execute, _summary, _a = self._run(tmp_path, monkeypatch, ["--llm", "none"])
        assert all("--allow-side-swing" not in c for c in execute)
