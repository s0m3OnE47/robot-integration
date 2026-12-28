"""Stopping the robot software: the controller gets its chance to switch the motors off, and only its own log proves it.

2026-12-28: the scene watcher had ended long before Stop. The clean-up's first kill failed on it, ``set -e`` ended the
clean-up there, and systemd killed the controller at once. Studio still said that both arms were limp.

The script runs here as a copy under another name, with dummy programs under names that no robot tool looks for. pgrep
by name finds nothing and pkill only writes down that it was called, so no test can reach another program.
"""
import os
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import arm_release as ar
from studio import robot
from studio.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
DUMMY = {
    # `ros2 launch`: INT goes on to its programs and it waits for them; on TERM it leaves them behind, like the real one
    "ros2": """#!/usr/bin/python3
import os, signal, subprocess, sys, time
if sys.argv[1] == "action":
    print("/move_action /left_joint_trajectory_controller/x"); sys.exit()
kind = "controller" if "openarm_bringup" in sys.argv else "planner"
child = subprocess.Popen([f"{os.environ['BOX']}/bin/dummy_{kind}"])
open(f"{os.environ['BOX']}/{kind}.launch", "w").write(str(os.getpid()))
signal.signal(signal.SIGINT, lambda *a: child.send_signal(signal.SIGINT))
signal.signal(signal.SIGTERM, lambda *a: os._exit(1))
sys.exit(child.wait())
""",
    "dummy_controller": """#!/usr/bin/python3
import os, signal, sys, time
box = os.environ["BOX"]
def end(*a):
    time.sleep(.5)
    open(f"{box}/order", "a").write("motors off\\n"); sys.exit()
signal.signal(signal.SIGINT, end)
open(f"{box}/controller.pid", "w").write(str(os.getpid()))
while True: time.sleep(.05)
""",
    "dummy_planner": """#!/usr/bin/python3
import os, signal, sys, time
signal.signal(signal.SIGINT, lambda *a: sys.exit())
open(f"{os.environ['BOX']}/planner.pid", "w").write(str(os.getpid()))
while True: time.sleep(.05)
""",
    "pgrep": '#!/bin/sh\n[ "$1" = -f ] && exit 1\nexec /usr/bin/pgrep "$@"\n',
    "pkill": '#!/bin/sh\necho "$@" >> "$BOX/pkill"\nexit 1\n',
    "openarm-can-configure-socketcan": "#!/bin/sh\nexit 0\n",
}


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def wait_for(what, seconds=20):
    end = time.time() + seconds
    while not (got := what()):
        assert time.time() < end, "timed out"
        time.sleep(.05)
    return got


@pytest.fixture
def bringup(tmp_path):
    """Starts the copied script with --no-prompt; whatever is left of its own process group ends with the test."""
    started = []

    def start(watcher="import time; time.sleep(600)"):
        for d in ("bin", "scripts", "install"):
            (tmp_path / d).mkdir()
        for name, text in DUMMY.items():
            (tmp_path / "bin" / name).write_text(text)
            (tmp_path / "bin" / name).chmod(0o755)
        (tmp_path / "install/setup.zsh").write_text(f'export PATH="{tmp_path}/bin:$PATH"\n')   # again in front of ROS
        (tmp_path / "scripts/publish_static_scene.py").write_text(watcher)
        (tmp_path / "scripts/dummy_bringup.zsh").write_text((ROOT / "scripts/openarm_pick.zsh").read_text())
        p = subprocess.Popen(["zsh", str(tmp_path / "scripts/dummy_bringup.zsh"), "--no-prompt"], cwd=tmp_path,
                             stdin=subprocess.DEVNULL, stdout=(tmp_path / "log").open("w"), stderr=subprocess.STDOUT,
                             start_new_session=True, env=os.environ | {
                                 "BOX": str(tmp_path), "OPENARM_ROS2": str(tmp_path), "ROS_DOMAIN_ID": "91",
                                 "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"})
        started.append(p)
        wait_for(lambda: "Bringup running" in (tmp_path / "log").read_text())
        pids = [int((tmp_path / n).read_text()) for n in ("controller.pid", "planner.pid")]
        assert all(map(alive, pids))
        return p, pids

    yield start
    for p in started:
        try:
            os.killpg(p.pid, signal.SIGKILL)             # its own session, so only what this test started
        except ProcessLookupError:
            pass
        p.wait()


@pytest.mark.parametrize("watcher", ["pass", "import time; time.sleep(600)"], ids=["watcher ended before", "watcher runs"])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_controller_switches_the_motors_off_before_the_script_ends(bringup, tmp_path, watcher, sig):
    p, pids = bringup(watcher)
    time.sleep(1.2)                                      # the script has seen that the watcher is gone
    p.send_signal(sig)                                   # to the script only, like KillMode=mixed
    p.wait(30)
    assert (tmp_path / "order").exists(), (tmp_path / "log").read_text()
    assert not any(map(alive, pids))
    assert "Bring-up stopped." in (tmp_path / "log").read_text()


def test_a_dead_launch_does_not_leave_its_controller_without_a_stop(bringup, tmp_path):
    p, pids = bringup()
    time.sleep(1.2)
    os.kill(int((tmp_path / "controller.launch").read_text()), signal.SIGKILL)
    assert p.wait(30) == 1
    assert (tmp_path / "order").exists() and not any(map(alive, pids)), (tmp_path / "log").read_text()


def test_the_clean_up_reaches_nothing_outside_its_own_group(bringup, tmp_path):
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        p, _ = bringup("pass")
        p.terminate()
        p.wait(30)
        assert other.poll() is None
        assert (tmp_path / "pkill").read_text().count("publish_static_scene") == 1      # the one known pattern
    finally:
        other.kill()
        other.wait()


# -- what counts as proof ------------------------------------------------------
def line(word, arm):
    return f"[INFO] [1.0] [resource_manager]: Successful '{word}' of hardware 'openarm_{arm}_hardware_interface'\n"


ON = line("activate", "right") + line("activate", "left")
OFF = line("deactivate", "right") + line("deactivate", "left")


@pytest.mark.parametrize("log,proof", [
    (ON + OFF, True), (ON, False), ("", False), (None, False), (ON + line("deactivate", "right"), False),
    (ON + OFF + line("activate", "left"), False),
    (ON + "[OpenArm_v10HW]: Deactivating OpenArm V10...\n", False)])
def test_only_the_controllers_own_log_proves_that_the_motors_were_switched_off(tmp_path, monkeypatch, log, proof):
    monkeypatch.setattr(ar, "processes", lambda rx: [])
    if log is not None:
        (tmp_path / "ros2_control_node_77_1.log").write_text(log)
    (tmp_path / "ros2_control_node_7_1.log").write_text(ON + OFF)                       # another controller's proof
    assert ar.motors_off([(77, tmp_path)]) is proof


def test_no_controller_or_a_running_one_is_no_proof(tmp_path, monkeypatch):
    (tmp_path / "ros2_control_node_77_1.log").write_text(ON + OFF)
    monkeypatch.setattr(ar, "processes", lambda rx: [(77, "x")])
    assert ar.motors_off([]) is False and ar.motors_off([(77, tmp_path)]) is False


@pytest.fixture
def stop(tmp_path, monkeypatch):
    """Engine.stop_robot with a pretend unit. ``log`` is what the controller had written when it ended."""
    def run(log, running=True):
        up, cleared = [running], []

        def sh(*cmd, timeout=10):
            assert cmd[:2] == ("systemctl", "--user")
            if "stop" in cmd:
                up[0] = False
                (tmp_path / "ros2_control_node_77_1.log").write_text(log)
            return SimpleNamespace(returncode=0, stdout="active" if up[0] else "inactive", stderr="")

        monkeypatch.setattr(robot, "sh", sh)
        monkeypatch.setattr(robot, "LOG", tmp_path / "robot.log")
        monkeypatch.setattr(ar, "processes", lambda rx: [(77, "x")] if up[0] and rx in (ar.STACK, ar.CONTROL) else [])
        monkeypatch.setattr(ar, "last_joints", lambda: {})
        monkeypatch.setattr(ar, "controllers", lambda: [(77, tmp_path)] if up[0] else [])
        eng = SimpleNamespace(robot=robot.Robot(), real=SimpleNamespace(note_robot_off=lambda: cleared.append(1)))
        Engine.stop_robot(eng)
        return eng.robot.status(True), cleared
    return run


def test_an_orderly_stop_reports_limp_and_clears_the_open_stop(stop):
    s, cleared = stop(ON + OFF)
    assert s["state"] == "off" and s["limp"] and s["note"].endswith("Both arms are limp") and cleared == [1]


@pytest.mark.parametrize("log", [ON, ON + line("deactivate", "right"), ""])
def test_a_killed_controller_is_not_reported_limp_and_keeps_the_open_stop(stop, log):
    s, cleared = stop(log)
    assert s["state"] == "off" and not s["limp"] and s["note"] == ar.UNCONFIRMED and not cleared


def test_stopping_software_that_is_already_off_proves_nothing(stop):
    s, cleared = stop("", running=False)
    assert not s["limp"] and s["note"] == ar.UNCONFIRMED and not cleared


def test_the_page_says_limp_only_with_proof():
    js = (ROOT / "studio/static/app.js").read_text()
    assert "b.limp ? 'Off, the arms are limp' : 'Off'" in js and js.count("the arms are limp") == 1
