"""Tools that a person starts by hand move only after a typed GO, and never with OPENARM_NO_MOTION set.

No robot software and no hardware: every ROS module is a stand-in, and joining the robot network ends the run.
"""
import builtins
import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import hand_go, table_guard

ROOT = Path(__file__).resolve().parents[1]
RIGHT = [f"openarm_right_joint{i}" for i in range(1, 8)]
LEG = {"joint_names": RIGHT, "ok": True, "points": [{"time_from_start": 1, "positions": [0.] * 7}]}


class Joined(Exception):
    """The tool went past its GO."""


class Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


@pytest.fixture
def ros(monkeypatch):
    for m in ("rclpy", "rclpy.node", "rclpy.action", "sensor_msgs", "sensor_msgs.msg", "control_msgs", "control_msgs.action",
              "trajectory_msgs", "trajectory_msgs.msg", "builtin_interfaces", "builtin_interfaces.msg", "moveit_msgs",
              "moveit_msgs.msg", "moveit_msgs.action", "pipeline.moveit_client"):
        monkeypatch.setitem(sys.modules, m, Stub(m))
    sys.modules["rclpy"].ok = lambda: False
    sys.modules["rclpy"].init = joined
    return sys.modules["rclpy"]


def joined(*_a, **_k):
    raise Joined


def load(monkeypatch, name, folder="scripts"):
    spec = importlib.util.spec_from_file_location(f"{name}_hand_go", ROOT / folder / f"{name}.py")
    tool = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tool)
    spec.loader.exec_module(tool)
    return tool


@pytest.fixture
def person(monkeypatch):
    """A person at a terminal, lock off. `person(answer)` sets what they type, and returns the list of questions."""
    monkeypatch.delenv("OPENARM_NO_MOTION")
    monkeypatch.setattr(sys, "stdin", NS(isatty=lambda: True))
    asked = []

    def types_(answer):
        def ask(*_a):
            asked.append(answer)
            if isinstance(answer, type):
                raise answer
            return answer
        monkeypatch.setattr(builtins, "input", ask)
        return asked
    types_(AssertionError)
    return types_


# ---------------------------------------------------------------- the question itself

@pytest.mark.parametrize("answer, ok", [("GO", True), (" go ", True), ("", False), ("y", False), ("GO!", False), ("NO GO", False),
                                        (EOFError, False), (KeyboardInterrupt, False)])
def test_only_a_typed_go_is_a_yes(person, capsys, answer, ok):
    person(answer)
    assert hand_go.go("The arm will move.") is ok
    out = capsys.readouterr().out
    assert "The arm will move. E-stop in hand. Type GO" in out and ("nothing was sent" in out) is not ok


def test_no_terminal_and_the_lock_are_a_no_without_a_question(monkeypatch, person, capsys):
    asked = person("GO")
    monkeypatch.setattr(sys, "stdin", NS(isatty=lambda: False))
    assert not hand_go.go("x") and "no terminal" in capsys.readouterr().err
    monkeypatch.setattr(sys, "stdin", NS(isatty=lambda: True))
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    assert not hand_go.go("x") and "OPENARM_NO_MOTION" in capsys.readouterr().err and asked == []


# ---------------------------------------------------------------- every tool

def tool_run(name, monkeypatch, tmp_path):
    """The tool's real main, ready to move the arm as soon as nothing stops it."""
    if name == "execute_pick":
        execute_pick = load(monkeypatch, name, "pipeline")
        monkeypatch.setattr(execute_pick, "assert_executable", lambda _h: None)
        monkeypatch.setattr(execute_pick, "plan_pick", lambda **_k: {
            "selected_arm": "right", "hand_eye": {"placeholder": False}, "waypoints": {"seg_id": 1, "score": 1.},
            "moveit": {"best": {"trajectories": {"pregrasp": LEG}}}})
        return lambda: execute_pick.main(["--run-dir", str(tmp_path), "--arm", "right", "--execute"])
    tool = load(monkeypatch, name)
    args = dict(joint_probe=["--arm", "left"], openarm_smoke_move=["--arm", "both", "--gripper"], goto_zero=[],
                set_gripper=["--position", "0.02"], approach_only=["--run-dir", str(tmp_path), "--execute"],
                run_plan=["--plan", str(tmp_path / "plan.json"), "--arm", "right", "--yes"], droop_sweep=["--execute"],
                droop_sweep_fk=["--execute"], transfer_pipeline=["--execute", "--arm", "right", "--out", str(tmp_path / "out"),
                                                                "--reuse-run", str(tmp_path)],
                table_touchoff=["--execute", "--user-present", "--camera-session", "x", "--plan-file", str(tmp_path / "plan.json")])
    if name == "goto_zero":                                    # shows the guard's result first, so it reads the joints before GO
        monkeypatch.setattr(sys.modules["rclpy"], "init", lambda: None)
        monkeypatch.setattr(tool, "GoToZero", lambda: Zero(send=joined))
    if name == "approach_only":
        (tmp_path / "pick_plan.json").write_text(json.dumps({"moveit": {"best": {"arm": "right", "trajectories": {"pregrasp": LEG}}}}))
    if name in ("run_plan", "table_touchoff"):
        (tmp_path / "plan.json").write_text(json.dumps({"legs": {"pregrasp": LEG}}))
    if name == "droop_sweep":
        monkeypatch.setattr(tool, "Sweep", joined)
    if name == "droop_sweep_fk":
        monkeypatch.setattr(tool, "sample_configs", lambda *_a, **_k: [(np.zeros(7), np.eye(4))])
        monkeypatch.setattr(tool, "filter_with_moveit", lambda found, **_k: found)
    if name == "table_touchoff":
        monkeypatch.setattr(tool, "ROOT", tmp_path)
        monkeypatch.setattr(tool, "do_plan", lambda *_a: {"plans": [], "rec": {"surface": [], "ok": True}, "cam": {"top_z": .247}, "gm": None})
        monkeypatch.setattr(tool, "models", lambda _z: (None, table_guard.StaticScene.load()))
        monkeypatch.setattr(tool, "LiveArm", joined)
    if name == "transfer_pipeline":                            # its question is asked by run_plan.py
        monkeypatch.setattr(tool, "ros_env", dict)
        monkeypatch.setattr(tool, "scene_object_count", lambda _e: 3)
        monkeypatch.setattr(tool, "dump_joints", lambda _e: tmp_path / "none")
        monkeypatch.setattr(tool, "start_world_publisher", lambda *_a: NS(terminate=lambda: None))
        monkeypatch.setattr(tool.time, "sleep", lambda _s: None)

        def plan(*_a, **_k):
            (tmp_path / "out/plan.json").write_text(json.dumps({"legs": {"pregrasp": {"ok": True, "min_clearance_m": .05}}}))
            return NS(stdout="planned", stderr="")
        monkeypatch.setattr(tool, "run", plan)
    return lambda: tool.main(args[name])


class Zero:
    """goto_zero's robot side: where the arms are now, and after the wait for GO."""
    def __init__(self, send, later=None):
        self.q, self.later, self.sent = {s: [.05] * 7 for s in ("left", "right")}, later, []
        self.latest, self.send = {}, send

    def wait_ready(self, _s): return True
    def start(self, side): return list(self.q[side])
    def destroy_node(self): pass

    def fresh(self, _s):
        self.q = self.later or self.q
        return True


ASKING = ["joint_probe", "openarm_smoke_move", "goto_zero", "set_gripper", "approach_only", "run_plan", "droop_sweep",
          "droop_sweep_fk", "table_touchoff", "execute_pick"]


@pytest.fixture(autouse=True)
def guard_says_yes(monkeypatch):
    monkeypatch.setattr(table_guard, "check_trajectory", lambda *_a, **_k: NS(ok=True, min_clearance_m=.1, required_m=.02, reason=""))


@pytest.mark.parametrize("name", ASKING + ["transfer_pipeline"])
def test_the_lock_refuses_before_anything_starts(ros, person, monkeypatch, tmp_path, capsys, name):
    asked, main = person("GO"), tool_run(name, monkeypatch, tmp_path)
    monkeypatch.setattr(ros, "init", joined)
    monkeypatch.setattr(subprocess, "Popen", joined)
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    assert main() == 2
    assert "OPENARM_NO_MOTION" in capsys.readouterr().err and asked == []


@pytest.mark.parametrize("answer", ["", "yes", EOFError, KeyboardInterrupt])
@pytest.mark.parametrize("name", ASKING)
def test_without_go_nothing_moves(ros, person, monkeypatch, tmp_path, capsys, name, answer):
    asked, main = person(answer), tool_run(name, monkeypatch, tmp_path)
    assert main() == (1 if name == "execute_pick" else 2)
    assert "Not GO: nothing was sent." in capsys.readouterr().out and len(asked) == 1


@pytest.mark.parametrize("name", ASKING)
def test_without_a_terminal_nothing_moves(ros, person, monkeypatch, tmp_path, name):
    asked, main = person("GO"), tool_run(name, monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "stdin", NS(isatty=lambda: False))
    assert main() == (1 if name == "execute_pick" else 2) and asked == []


@pytest.mark.parametrize("name", ASKING)
def test_after_go_it_goes_on(ros, person, monkeypatch, tmp_path, name):
    """The two tests above would also pass for a tool that never moves."""
    asked, main = person("GO"), tool_run(name, monkeypatch, tmp_path)
    if name == "execute_pick":                                 # it turns every error into a message
        monkeypatch.setattr(ros, "init", lambda: (_ for _ in ()).throw(SystemExit("joined")))
        with pytest.raises(SystemExit, match="joined"):
            main()
    else:
        with pytest.raises(Joined):
            main()
    assert asked == ["GO"]


def test_the_transfer_leaves_the_question_to_run_plan_and_does_not_hide_it(ros, person, monkeypatch, tmp_path):
    asked, main, calls = person("GO"), tool_run("transfer_pipeline", monkeypatch, tmp_path), []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)) or NS(returncode=2))
    assert main() == 1 and asked == []
    (cmd, kw), = calls
    assert cmd[0].endswith("run_plan.py") and "--yes" in cmd
    assert set(kw) == {"env"}, "captured, the question for GO is invisible; with a time limit, the wait could end a movement"


# ---------------------------------------------------------------- dry runs, and what is sent after GO

@pytest.mark.parametrize("name, args", [("joint_probe", ["--dry-run"]), ("goto_zero", ["--dry-run"]),
                                        ("set_gripper", ["--position", "0.02", "--dry-run"])])
def test_a_dry_run_asks_nothing_and_works_under_the_lock(ros, person, monkeypatch, name, args):
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    tool, node = load(monkeypatch, name), Zero(send=joined)
    monkeypatch.setattr(ros, "init", lambda: None)
    q = {f"openarm_left_joint{i}": 0. for i in range(1, 8)}
    node.q = q if name == "joint_probe" else node.q
    node.goto = node.move = joined
    node.latest = {tool.GRIPPER_JOINT[s]: 0. for s in ("left", "right")} if name == "set_gripper" else {}
    monkeypatch.setattr(tool, {"joint_probe": "Prober", "goto_zero": "GoToZero", "set_gripper": "Setter"}[name], lambda: node)
    assert tool.main(args) == 0


def test_the_probe_starts_from_the_joints_read_after_go(ros, person, monkeypatch):
    person("GO")
    tool, sent = load(monkeypatch, "joint_probe"), []
    q = {f"openarm_left_joint{i}": .1 * i for i in range(1, 8)}
    monkeypatch.setattr(ros, "init", lambda: None)
    monkeypatch.setattr(tool, "Prober", lambda: NS(q=q, destroy_node=lambda: None, goto=lambda side, t, _s: sent.append((side, t)) or True))
    assert tool.main(["--arm", "left", "--joints", "4", "--deg", "10", "--hold", "0"]) == 0
    assert [s for s, _t in sent] == ["left", "left"]
    assert np.allclose(sent[1][1], list(q.values())) and np.isclose(sent[0][1][3], .4 + np.radians(10), atol=1e-6)


def test_goto_zero_reads_and_checks_the_path_again_after_go(ros, person, monkeypatch, capsys):
    asked, tool, sent, seen = person("GO"), load(monkeypatch, "goto_zero"), [], []
    monkeypatch.setattr(ros, "init", lambda: None)
    monkeypatch.setattr(tool.time, "sleep", lambda _s: None)
    node = Zero(lambda side, start, *_a: sent.append((side, start)) or True, later={"left": [.2] * 7, "right": [.3] * 7})
    node.latest = dict.fromkeys(sum(tool.ARM_JOINTS.values(), []), 0.)
    monkeypatch.setattr(tool, "GoToZero", lambda: node)
    assert tool.main([]) == 0 and sent == [("left", [.2] * 7), ("right", [.3] * 7)]

    # moved into a bad place during the wait: refused, although it was fine before GO
    def check(_scene, _m, path, **_k):
        seen.append(path[0][0])
        return NS(ok=path[0][0] < .1, min_clearance_m=0., required_m=.02, reason="low")
    monkeypatch.setattr(table_guard, "check_trajectory", check)
    sent.clear()
    node.q = {"left": [.05] * 7, "right": [.05] * 7}
    assert tool.main([]) == 1 and sent == [] and seen == [.05, .05, .2]
    # refused already before GO: no question
    node.q = {"left": [.05] * 7, "right": [.3] * 7}
    asked.clear()
    assert tool.main([]) == 1 and sent == [] and asked == []


def test_no_fresh_joints_after_go_send_nothing(ros, person, monkeypatch):
    person("GO")
    tool = load(monkeypatch, "goto_zero")
    monkeypatch.setattr(ros, "init", lambda: None)
    real, node = tool.GoToZero.fresh, Zero(send=joined)
    monkeypatch.setattr(ros, "spin_once", lambda *_a, **_k: None, raising=False)
    node.latest = dict.fromkeys(sum(tool.ARM_JOINTS.values(), []), 0.)
    node.fresh = lambda sides: real(node, sides, .02)
    monkeypatch.setattr(tool, "GoToZero", lambda: node)
    assert tool.main([]) == 1


# ---------------------------------------------------------------- no other tool was missed

def test_every_file_that_can_send_a_movement_is_known():
    """A new sender must ask for GO and honour the lock, then it is added here."""
    senders = {str(p.relative_to(ROOT)) for d in ("scripts", "pipeline", "studio") for p in (ROOT / d).rglob("*.py")
               if re.search(r"send_goal_async|MoveItExecutor\(|\bSweep\(|[\"']run_plan|run_plan\.py\"", p.read_text())}
    here = {f"scripts/{n}.py" for n in ASKING + ["transfer_pipeline"] if n != "execute_pick"} | {"pipeline/execute_pick.py"}
    assert here <= senders
    # each of these has its own GO or is only a part that such a tool uses; MoveItExecutor itself refuses under the lock
    assert senders - here == {"scripts/fold_arm.py", "scripts/fiducial_calib.py", "scripts/run_instruction.py",
                              "scripts/observe_in_air.py", "scripts/open_left_gripper.py", "scripts/weigh_object.py", "scripts/exercise_moveit_executor.py",
                              "pipeline/autonomy.py", "pipeline/moveit_client.py", "pipeline/openarm_client.py",
                              "pipeline/supervised_goal.py"}
