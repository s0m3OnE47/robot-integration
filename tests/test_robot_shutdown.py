"""Stopping the robot software: the controller gets its chance to switch the motors off, and only fresh log lines prove it.

2026-12-28: the scene watcher had ended long before Stop. The clean-up's first kill failed on it, ``set -e`` ended the
clean-up there, and systemd killed the controller at once. Studio still said that both arms were limp.

The script runs here as a copy under another name, with dummy programs under names that no robot tool looks for. pgrep
by name finds nothing and pkill only writes down that it was called, so no test can reach another program.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import arm_release as ar
from studio import power_off, robot
from studio.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
DUMMY = {
    # `ros2 launch`: INT goes on to its programs and it waits for them; on TERM it leaves them behind, like the real one
    "ros2": "#!/bin/sh\nexit 99\n",  # Never fall through to a system binary, even if the script changes.
    "dummy_launch": """#!/usr/bin/python3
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
        # The real Studio watches the process list. A mock named 'ros2 launch openarm_...' cancels a
        # concurrent desk session. Change only the test copy of the command names, never the live checks.
        (tmp_path / "scripts/dummy_scene.py").write_text(watcher)
        script = (ROOT / "scripts/openarm_pick.zsh").read_text()
        script = script.replace("ros2 launch ", "dummy_launch launch ").replace("ros2 action ", "dummy_launch action ")
        script = script.replace("scripts/publish_static_scene.py", "scripts/dummy_scene.py")
        (tmp_path / "scripts/dummy_bringup.zsh").write_text(script)
        p = subprocess.Popen(["zsh", str(tmp_path / "scripts/dummy_bringup.zsh"), "--no-prompt"], cwd=tmp_path,
                             stdin=subprocess.DEVNULL, stdout=(tmp_path / "log").open("w"), stderr=subprocess.STDOUT,
                             start_new_session=True, env=os.environ | {
                                 "BOX": str(tmp_path), "OPENARM_ROS2": str(tmp_path), "ROS_DOMAIN_ID": "91",
                                 "PATH": f"{tmp_path}/bin:{os.environ['PATH']}"})
        started.append(p)
        wait_for(lambda: "Bringup running" in (tmp_path / "log").read_text())
        pids = [int((tmp_path / n).read_text()) for n in ("controller.pid", "planner.pid")]
        assert all(map(alive, pids))
        for name in ("controller.launch", "planner.launch"):
            pid = int((tmp_path / name).read_text())
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
            assert not ar.STACK.search(" ".join(argv)) and not power_off.robot_program(argv)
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
# Stands for the controller: holds its log open like ROS does and adds exactly the bytes it is given.
HOLD = """import sys
f = open(sys.argv[1].replace("PID", str(__import__("os").getpid())), "ab", buffering=0)
print("up", flush=True)
for x in sys.stdin: f.write(bytes.fromhex(x)); print("ok", flush=True)
"""


def line(word, arm, at=None):
    at = time.time_ns() if at is None else at
    return (f"[INFO] [{at // 10**9}.{at % 10**9:09}] [resource_manager]: "
            f"Successful '{word}' of hardware 'openarm_{arm}_hardware_interface'\n")


def both(word, at=None):
    return line(word, "right", at) + line(word, "left", at)


DAY = 86400 * 10**9


class Controller:
    def __init__(self, folder, old):
        self.p = subprocess.Popen([sys.executable, "-c", HOLD, f"{folder}/ros2_control_node_PID_1.log"], text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.p.stdout.readline()
        self.pid, self.log = self.p.pid, folder / f"ros2_control_node_{self.p.pid}_1.log"
        self.write(old)

    def write(self, text):
        self.p.stdin.write(text.encode().hex() + "\n")
        self.p.stdin.flush()
        self.p.stdout.readline()

    def end(self):
        if not self.p.stdin.closed:
            self.p.stdin.close()
        self.p.wait(10)


@pytest.fixture
def node(tmp_path, monkeypatch):
    """Dummy controllers; ``processes`` knows only these."""
    up = []

    def start(old=None):
        up.append(Controller(tmp_path, both("activate", time.time_ns() - DAY) if old is None else old))
        return up[-1]

    monkeypatch.setattr(ar, "processes", lambda rx: [(c.pid, "x") for c in up if c.p.poll() is None]
                        if rx in (ar.CONTROL, ar.STACK) else [])
    start.up = up
    yield start
    for c in up:
        c.end()


@pytest.mark.parametrize("new,proof", [
    (lambda: both("deactivate"), True),
    (lambda: "[INFO] [1.000000001] [x]: other\n" + both("deactivate") + "[INFO] [1.000000001] [x]: end\n", True),
    (lambda: "", False),
    (lambda: line("deactivate", "right"), False),
    (lambda: line("deactivate", "right") * 2, False),
    (lambda: both("deactivate") + line("deactivate", "left"), False),
    (lambda: both("deactivate") + line("activate", "left"), False),
    (lambda: line("activate", "left") + both("deactivate"), False),
    (lambda: both("deactivate")[:-1], False),                                  # the end of the log is missing
    (lambda: both("deactivate", time.time_ns() - DAY), False),                 # old lines that ROS wrote out late
    (lambda: line("deactivate", "right", time.time_ns() - DAY) + line("deactivate", "left"), False),
    (lambda: both("deactivate", time.time_ns() + DAY), False),
    (lambda: both("deactivate").replace("INFO", "WARN"), False),
    (lambda: both("deactivate").replace("Successful", "Failed", 1), False),
    (lambda: "[x]: said " + both("deactivate"), False),
    (lambda: "[OpenArm_v10HW]: Deactivating OpenArm V10...\n", False)])
def test_only_fresh_lines_for_both_arms_are_proof(node, new, proof):
    c = node()
    before = ar.before_stop()
    assert before.log == c.log
    time.sleep(.01)
    c.write(new())
    c.end()
    assert ar.off_sent(before) is proof


def test_old_switch_off_lines_are_no_proof(node):
    """The fault that was found: yesterday's lines under the same process number and not one new byte."""
    c = node(both("activate", time.time_ns() - DAY) + both("deactivate", time.time_ns() - DAY))
    before = ar.before_stop()
    c.end()
    assert before and ar.off_sent(before) is False


def test_an_old_log_under_a_reused_number_is_not_taken(node, tmp_path):
    c = node()
    (tmp_path / f"ros2_control_node_{c.pid}_9.log").write_text(both("activate") + both("deactivate"))   # newest file
    before = ar.before_stop()
    assert before.log == c.log
    c.end()
    assert ar.off_sent(before) is False


def test_a_line_cut_in_half_at_the_start_does_not_hide_the_proof(node):
    c = node("[INFO] [1.000000001] [resource_manager]: Successful 'activ")
    before = ar.before_stop()
    time.sleep(.01)
    c.write("ate' of hardware 'openarm_left_hardware_interface'\n" + both("deactivate"))
    c.end()
    assert ar.off_sent(before)


@pytest.mark.parametrize("harm", ["shorter", "rewritten", "replaced", "gone"])
def test_a_changed_log_is_no_proof(node, harm):
    c = node()
    before = ar.before_stop()
    time.sleep(.01)
    c.write(both("deactivate"))
    c.end()
    good = c.log.read_bytes()
    assert ar.off_sent(before)
    if harm == "shorter":
        c.log.write_text(both("deactivate"))
    elif harm == "rewritten":
        c.log.write_bytes(b"#" + good[1:])
    else:
        c.log.rename(c.log.with_name("kept"))
        if harm == "replaced":
            c.log.write_bytes(good)
    assert ar.off_sent(before) is False


def test_the_same_controller_still_running_is_no_proof(node, monkeypatch):
    c = node()
    before = ar.before_stop()
    c.write(both("deactivate"))
    assert ar.off_sent(before) is False
    monkeypatch.setattr(ar, "processes", lambda rx: [])                      # even if the search misses it
    assert ar.off_sent(before) is False


@pytest.mark.parametrize("ended", [False, True])
def test_a_new_controller_is_no_proof(node, ended):
    c = node()
    before = ar.before_stop()
    time.sleep(.01)
    c.write(both("deactivate"))
    c.end()
    assert ar.off_sent(before)
    new = node("")
    if ended:
        new.end()                                                            # it came and went; its log is left
    assert ar.off_sent(before) is False


def test_without_exactly_one_controller_and_log_there_is_nothing_to_prove(node, tmp_path, monkeypatch):
    assert ar.before_stop() is None and ar.off_sent(None) is False
    c = node()
    assert ar.before_stop()
    with (tmp_path / "ros2_control_node_1_1.log").open("w"):                 # another number, not its log
        assert ar.before_stop()
    node()
    assert ar.before_stop() is None                                          # two controllers
    node.up[-1].end()
    assert ar.before_stop().pid == c.pid
    born = iter(["1", "2"])
    with monkeypatch.context() as m:
        m.setattr(ar, "_born", lambda pid: next(born))                       # another process took the number meanwhile
        assert ar.before_stop() is None
    c.log.unlink()
    assert ar.before_stop() is None


@pytest.fixture
def stop(tmp_path, monkeypatch, node):
    """Engine.stop_robot with a pretend unit around a dummy controller. ``last`` is what it writes while it ends."""
    def run(last, running=True, old=None):
        cleared = []
        c = node(old) if running else None

        def sh(*cmd, timeout=10):
            assert cmd[:2] == ("systemctl", "--user")
            if "stop" in cmd:
                time.sleep(.01)
                c.write(last())
                c.end()
            up = c and c.p.poll() is None
            return SimpleNamespace(returncode=0, stdout="active" if up else "inactive", stderr="")

        monkeypatch.setattr(robot, "sh", sh)
        monkeypatch.setattr(robot, "LOG", tmp_path / "robot.log")
        monkeypatch.setattr(ar, "last_joints", lambda: {})
        eng = SimpleNamespace(robot=robot.Robot(), real=SimpleNamespace(note_robot_off=lambda: cleared.append(1)))
        eng.robot.off_sent = True                                            # left from an earlier, proven stop
        Engine.stop_robot(eng)
        return eng.robot.status(True), cleared
    return run


def test_an_orderly_stop_clears_the_open_stop_and_promises_no_more_than_it_knows(stop):
    s, cleared = stop(lambda: both("deactivate"))
    assert s["state"] == "off" and s["off_sent"] and s["note"] == ar.OFF_SENT and cleared == [1]
    assert "not checked" in ar.OFF_SENT and "nothing about the arm power" in ar.OFF_SENT and "limp" not in ar.OFF_SENT


@pytest.mark.parametrize("last", [lambda: "", lambda: line("deactivate", "right")])
@pytest.mark.parametrize("yesterday", [False, True])
def test_a_killed_controller_keeps_the_open_stop(stop, last, yesterday):
    old = time.time_ns() - DAY
    s, cleared = stop(last, old=both("activate", old) + (both("deactivate", old) if yesterday else ""))
    assert s["state"] == "off" and not s["off_sent"] and s["note"] == ar.UNCONFIRMED and not cleared


def test_stopping_software_that_is_already_off_proves_nothing(stop):
    s, cleared = stop(lambda: "", running=False)
    assert not s["off_sent"] and s["note"] == ar.UNCONFIRMED and not cleared


def test_the_page_never_says_that_the_motors_or_the_power_are_off():
    js = (ROOT / "studio/static/app.js").read_text()
    assert "b.off_sent ? 'Off. The switch-off command was sent to both arms, but not checked at the motors' : 'Off'" in js
    assert "arms are limp" not in js
