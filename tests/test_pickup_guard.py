"""Offline regression for the pre-selection table contact. No clients or drivers started."""
from types import SimpleNamespace as NS
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pipeline import pickup_guard as guard, table_guard as tg
from pipeline.autonomy import AutonomyLoop, MoveItExecutor
from pipeline.safe_executor import SafeExecutor
from scripts import auto_session, pick_place_trials, run_instruction, run_plan, transfer_pipeline
from studio import engine, real_pick

ROOT = Path(__file__).resolve().parents[1]
LEFT = [f"openarm_left_joint{i}" for i in range(1, 8)]
RIGHT = [n.replace("left", "right") for n in LEFT]


@pytest.mark.parametrize("mode", ["approach", "full"])
def test_lock_before_studio_start_or_elbow(mode):
    rp = real_pick.RealPick(print, lambda: None, checks=lambda: [])
    good = dict(source="live", prompt="remote control", stages={}, finished=real_pick.time.time())
    assert rp.requirements(good)[-1]["ok"] is False
    assert rp.refusal(mode, dict.fromkeys(real_pick.CONFIRM, True), good) == guard.refusal()
    eng = object.__new__(engine.Engine)
    eng.real, eng.log = rp, print
    eng.robot = NS(status=lambda *_: pytest.fail("reached robot"))
    rp.accept(mode)
    eng._real(mode)
    assert rp.state["phase"] == "failed" and guard.refusal() in rp.state["message"]
    assert not rp.touched
    rp._start_helper = lambda: pytest.fail("started helper")
    assert not rp.bend() and not rp.run(mode)


@pytest.mark.parametrize("mode", ["lower", "marker"])
def test_recovery_available(mode):
    rp = real_pick.RealPick(print, lambda: None, checks=lambda: [])
    assert rp.refusal(mode, dict.fromkeys(real_pick.CONFIRM, True), {}) is None


@pytest.mark.parametrize("module,argv", [
    (auto_session, []), (auto_session, ["--stop-at", "pregrasp"]),
    (run_instruction, ["go to the home position", "--execute", "--skip-preflight", "--yes-to-all"]),
    (run_instruction, ["pick up the remote", "--execute", "--stop-at", "pregrasp"]),
    (pick_place_trials, ["--live", "--live-session", "1", "--dry-gate", "fake"]),
    (transfer_pipeline, ["--execute"]), (run_plan, ["--yes", "--plan", "fake"]),
])
def test_cli_before_preflight(module, argv, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(module, "OUT_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: pytest.fail("child process"))
    assert module.main(argv) == 2
    assert guard.refusal() in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_backend_before_ros():
    with pytest.raises(RuntimeError, match="Left pickup locked"):
        run_instruction.build_real_backend(NS(arm="left"), None, None, print)


@pytest.mark.parametrize("op", ["approach", "run"])
def test_direct_loop(op):
    motor = object.__new__(MoveItExecutor)
    motor.arm = "left"
    wrapped = SafeExecutor(motor, None, droop_compensation=False)
    loop = AutonomyLoop(execute=wrapped, perceive=None, hand_eye={})
    with pytest.raises(RuntimeError, match="Left pickup locked"):
        getattr(loop, op)("remote")


def test_relabelled_plan():
    guard.require_trajectories("right", [{"joint_names": RIGHT}])
    for names in (LEFT, RIGHT[:-1], RIGHT + LEFT, RIGHT[:-1] + [RIGHT[0]]):
        with pytest.raises(RuntimeError, match="joints"):
            guard.require_trajectories("right", [{"joint_names": RIGHT}, {"joint_names": names}])


def test_legacy_and_moveit(monkeypatch, tmp_path):
    ros = pytest.importorskip("rclpy")
    monkeypatch.setattr(ros, "init", lambda: pytest.fail("ROS init"))
    from pipeline import execute_pick
    from pipeline.moveit_client import MoveItPickClient
    from scripts import approach_only
    for arm in ("auto", "left"):
        assert execute_pick.main(["--execute", "--arm", arm, "--run-dir", "fake"]) == 2
    for method in (MoveItPickClient.plan_pose, MoveItPickClient.plan_joints):
        with pytest.raises(RuntimeError, match="locked"):
            method(None, "left", None, plan_only=False)
    leg = {"joint_names": LEFT, "points": [{"time_from_start": 1, "positions": [0]*7}]}
    plan = {"selected_arm": "right", "moveit": {"best": {"arm": "right", "trajectories": {"pregrasp": leg}}}}
    with pytest.raises(RuntimeError, match="joints"):
        execute_pick.execute_plan(plan, execute=True)
    (tmp_path / "pick_plan.json").write_text(json.dumps(plan))
    assert approach_only.main(["--run-dir", str(tmp_path), "--execute"]) == 2
    assert approach_only.main(["--run-dir", str(tmp_path), "--dry-run"]) == 0


def test_launcher_prefix_only():
    src = (ROOT / "scripts/openarm_pick.zsh").read_text()
    gate = src.index('python3 "$REPO_ROOT/pipeline/pickup_guard.py" || exit 2')
    assert gate < src.index("openarm-can-configure") < src.index("ros2 launch")
    assert '"--execute" == "$arg"*' in src[:gate]


def test_settled_approach():
    # outputs/instruction_runs/20261228_022323/dry_run.json legs.approach.q_last
    q = np.array([-.2532, -.7652, 1.5, 1.3333, 1.477, -.7265, .979])
    g = tg.TrajectoryGuard(tg.StaticScene.load(), "left")
    assert tg.check_joint_limits(g.scene, "left", q) is None
    settled = q - g.gravity.predict(q).dq
    assert settled[2] == pytest.approx(1.549, abs=.001)
    with pytest.raises(tg.GuardError, match="settled.*joint3"):
        g("approach", NS(joint_names=LEFT, points=[NS(positions=q)]))
    assert not g.reports[-1]["ok"]


def test_home_and_curobo_construction_before_any_unfold():
    from pipeline.skills import RealBackend
    from pipeline.curobo_pick import CuroboPickExecutor
    motor = object.__new__(MoveItExecutor)
    motor.arm = "left"
    wrapped = SafeExecutor(motor, None, droop_compensation=False)
    with pytest.raises(RuntimeError, match="locked"):
        RealBackend(executor=wrapped, perceive=None, hand_eye={}, world=None, arm="right")
    with pytest.raises(RuntimeError, match="locked"):
        CuroboPickExecutor(wrapped, None)


def test_commanded_and_settled_invalid_inputs():
    scene = tg.StaticScene.load()
    for qs in ([], [np.nan]*7, [np.inf]*7):
        assert tg.check_joint_limits(scene, "left", qs)
