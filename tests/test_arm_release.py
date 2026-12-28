"""Clean-up before the zero guide reads the motors. No robot, no CAN and no real process is touched."""
import re
from types import SimpleNamespace

import pytest

from pipeline import arm_release as ar

HANG = {f"openarm_{a}_joint{i}": 0. for a in ("left", "right") for i in range(1, 8)}
HANG |= {"openarm_left_joint1": .90, "openarm_right_joint1": -.90, "openarm_left_joint4": .145,
         "openarm_left_joint5": -1.57}                      # a turned forearm still hangs


@pytest.fixture
def rig(monkeypatch):
    r = SimpleNamespace(stack=True, jobs=[], joints=HANG, can=["ok"], ran=[], said=[], sticks=False, proof=True)

    def processes(rx):
        return r.jobs if rx is ar.JOBS else [(1, "x")] if r.stack else []

    def run(cmd, **kw):
        r.ran.append(cmd[-1] if cmd[0] != "zsh" else "teardown")
        assert kw["stdin"] is ar.subprocess.DEVNULL and kw["start_new_session"]
        if cmd[0] == "zsh":
            r.stack = r.sticks
        else:
            r.can = r.can[1:] or r.can
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(ar, "processes", processes)
    monkeypatch.setattr(ar, "can_state", lambda iface: r.can[0])
    monkeypatch.setattr(ar, "before_stop", lambda: "seen" if r.stack else None)
    monkeypatch.setattr(ar, "off_sent", lambda before: before == "seen" and r.proof)
    monkeypatch.setattr(ar, "last_joints", lambda: r.joints)
    monkeypatch.setattr(ar.subprocess, "run", run)
    monkeypatch.setattr(ar.time, "sleep", lambda s: None)
    r.go = lambda allow=True: ar.prepare("can0", allow, r.said.append)
    return r


def test_stops_the_software_then_switches_the_bus_on(rig):
    rig.can = ["off", "ok"]
    assert ar.needs("can0") == ["stop", "can"]
    rig.go()
    assert rig.ran == ["teardown", "can0"] and ar.needs("can0") == []


def test_stops_there_when_the_controller_did_not_report_the_motors_off(rig):
    rig.can, rig.proof = ["off", "ok"], False
    with pytest.raises(RuntimeError, match="Motors not confirmed off"):
        rig.go()
    assert rig.ran == ["teardown"]


def test_nothing_to_do_runs_nothing(rig):
    rig.stack = False
    rig.go(False)
    assert rig.ran == []


@pytest.mark.parametrize("change,why", [
    ({"jobs": [(5, "/usr/bin/python3 scripts/run_instruction.py x")]}, "run_instruction"),
    ({"joints": HANG | {"openarm_left_joint4": 1.4}}, "left arm reads as raised"),
    ({"joints": HANG | {"openarm_right_joint1": 0.}}, "right arm reads as raised"),
])
def test_refuses_to_drop_an_arm(rig, change, why):
    vars(rig).update(change)
    with pytest.raises(RuntimeError, match=why):
        rig.go()
    assert rig.ran == []


def test_software_that_started_after_the_click_is_not_stopped(rig):
    with pytest.raises(RuntimeError, match="started just now"):
        rig.go(False)
    assert rig.ran == []


@pytest.mark.parametrize("change,why", [
    ({"sticks": True}, "did not stop"),
    ({"can": ["missing"]}, "adapter for can0 is not found"),
    ({"can": ["off"]}, "could not be switched on"),
])
def test_a_failed_clean_up_is_reported(rig, change, why):
    vars(rig).update(change)
    with pytest.raises(RuntimeError, match=why):
        rig.go()


@pytest.mark.parametrize("cmd,stack,job", [
    ("/opt/ros/lyrical/lib/controller_manager/ros2_control_node --ros-args", True, False),
    ("/usr/bin/python3 /opt/ros/lyrical/bin/ros2 launch openarm_bringup openarm.bimanual.launch.py", True, False),
    ("vim /x/move_group", False, False),
    ("/usr/bin/python3 scripts/auto_session.py --instruction pick", False, True),
    ("/usr/bin/python3 -u scripts/fold_arm.py --speed 0.05", False, True),
    ("/usr/bin/python3 scripts/calibrate_zero_soft.py --measure --arm left", False, False),
    ("/usr/bin/python3 scripts/publish_static_scene.py --watch --run-table /x/auto_session/t.json", False, False),
])
def test_process_patterns(cmd, stack, job):
    assert bool(re.search(ar.STACK, cmd)) is stack and bool(re.search(ar.JOBS, cmd)) is job
