"""Clearing an open Stop when the arm power was already cut by hand. Fake /proc, fake CAN counters, fake unit answers.

No ROS, CAN, unit, controller or motor: every command except the one status question fails the test."""
from __future__ import annotations

import http.client
import json
import queue
import re
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from studio import app, power_off, real_pick, robot
from studio.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
YES = {"power_off": True, "both_hang_empty": True}
RECORD = {"latch": True, "reason": "Stop not confirmed", "since": 1798479722.123, "goals": ["b" * 32]}
START = dict.fromkeys(real_pick.CONFIRM, True)


@pytest.fixture
def rig(tmp_path, monkeypatch, request):
    """A real Engine method, RealPick, Robot and HTTP handler around an outside world made of files."""
    live, proc, net = tmp_path / "live", tmp_path / "proc", tmp_path / "net"
    live.mkdir()
    monkeypatch.setenv("OPENARM_STUDIO_LIVE", str(live))
    record = live / "stop_latch.json"
    record.write_text(json.dumps(RECORD))
    w = NS(unit="ActiveState=inactive\nJob=\n", rc=0, cmds=[], on_wait=lambda: None, record=record, proc=proc, net=net)

    def run(pid, *argv, env=b""):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (proc / str(pid) / "environ").write_bytes(env)

    def sh(*cmd, timeout=10):
        w.cmds.append(cmd)
        assert cmd[:2] == ("systemctl", "--user") and cmd[2] in ("is-active", "show"), f"not a question: {cmd}"
        return NS(returncode=w.rc, stdout="inactive" if cmd[2] == "is-active" else w.unit, stderr="")

    def never(*_a, **_k):
        raise AssertionError("the recovery must not start, end or ask anything")

    w.run = run
    run(1, "/sbin/init")
    run(20, "/usr/bin/python3", "-m", "http.server")
    run(21, "/opt/ros/lib/moveit/move_group", env=b"A=1\0ROS_DOMAIN_ID=43\0")     # Studio's own planner
    run(22, "python3", "-m", "studio.app", "--weight-demo")
    run(23, "vim", "scripts/fold_arm.py")
    for c in ("can0", "can1"):
        (net / c / "statistics").mkdir(parents=True)
        for way in ("rx", "tx"):
            (net / c / "statistics" / f"{way}_packets").write_text("500\n")
    monkeypatch.setattr(power_off, "PROC", proc)
    monkeypatch.setattr(power_off, "NET", net)
    monkeypatch.setattr(power_off.time, "sleep", lambda s: None)
    monkeypatch.setattr(power_off, "look", lambda real=power_off.look: real(lambda s: w.on_wait()))
    monkeypatch.setattr(robot, "sh", sh)
    monkeypatch.setattr(robot, "LOG", tmp_path / "robot.log")
    monkeypatch.setattr(robot.arm_release, "processes", lambda rx: [])
    for name in ("last_joints", "teardown", "can_state", "prepare"):
        monkeypatch.setattr(robot.arm_release, name, never)
    monkeypatch.setattr(robot.Robot, "start", never)
    eng = object.__new__(Engine)
    eng.busy, eng.jobs, eng.lines = False, queue.Queue(), []
    eng.log = lambda *a: eng.lines.append(" ".join(map(str, a)))
    eng.real = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [])
    eng.robot = robot.Robot()
    eng.robot.note = "Motors not confirmed off"
    monkeypatch.setattr(eng.real, "_start_helper", never)
    eng.desk_only = bool(getattr(request, "param", False))
    w.eng = eng
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(eng))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(path, body, **headers):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        c.request("POST", path, json.dumps(body), headers)
        r = c.getresponse()
        return r.status, json.loads(r.read())

    w.post = post
    w.clear = lambda confirm=YES, since=RECORD["since"]: post("/api/real/power_off", {"confirm": confirm, "since": since})
    yield w
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("rig", [True], indirect=True)
def test_desk_only_recovery_still_requires_both_current_answers(rig):
    assert rig.clear({"power_off": True})[0] == 409
    assert rig.clear(since=0)[0] == 409
    kept(rig)
    assert rig.clear()[0] == 200 and not rig.eng.real.state["latch"]
    assert rig.post("/api/robot/start", {"confirm": START})[0] == 403


def still_open(w, why=""):
    code, r = w.clear()
    assert code == 409 and why.lower() in r["error"].lower(), r
    kept(w)


def kept(w):
    st = w.eng.real.state
    assert st["latch"] and w.record.exists() and w.eng.real.watched_open == {"b" * 32}
    assert "not confirmed" in w.eng.real.refusal("air", START, {})
    assert not w.eng.robot.lock.locked()


def test_both_answers_with_everything_off_clear_only_the_stop(rig):
    eng = rig.eng
    assert eng.real.state["latch"]
    eng.real.state["raised"] = True
    eng.weight = NS(recovery={"name": "remote"}, demo=False)
    assert rig.clear() == (200, {"ok": True})
    st = eng.real.state
    assert not st["latch"] and st["phase"] == "idle" and not st["raised"] and not rig.record.exists()
    assert "you confirmed that the arm power is off" in st["message"] and not eng.robot.note
    assert not eng.robot.status(True)["off_sent"]             # the operator's word is not the controller's proof
    assert eng.weight.recovery and real_pick.pickup_guard.refusal("left")     # other locks stay
    assert "locked" in eng.real.refusal("full", START, {})
    assert {c[2] for c in rig.cmds} <= {"is-active", "show"}
    assert "cleared" in eng.lines[-1]
    assert not real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: []).state["latch"]    # and after a restart
    assert rig.clear()[0] == 409                             # used up


@pytest.mark.parametrize("confirm", [
    None, True, [], {}, {"held": True}, {"power_off": True}, {"both_hang_empty": True}, {**YES, "power_off": False},
    {**YES, "both_hang_empty": 1}, {**YES, "power_off": "true"}, {**YES, "held": True}, ["power_off", "both_hang_empty"]])
def test_exactly_two_separate_answers_are_needed(rig, confirm):
    assert rig.clear(confirm)[0] == 409
    kept(rig)


@pytest.mark.parametrize("since", [None, True, "1798479722.123", 0, RECORD["since"] - 1, float("nan")])
def test_an_answer_to_another_stop_is_refused(rig, since):
    assert rig.clear(since=since)[0] == 409
    kept(rig)


def test_other_sites_cannot_clear_it(rig):
    assert rig.post("/api/real/power_off", {"confirm": YES, "since": RECORD["since"]}, Origin="http://evil.test")[0] == 403
    kept(rig)


@pytest.mark.parametrize("confirm", [{"held": True}, {"held": True, **YES}])
def test_stop_robot_with_the_software_already_off_never_clears_it(rig, monkeypatch, confirm):
    """The fault that was found: ``held`` alone called both arms limp and cleared the Stop."""
    monkeypatch.setattr(robot.arm_release, "last_joints", lambda: {})
    done, stop = threading.Event(), rig.eng.stop_robot
    rig.eng.stop_robot = lambda: (stop(), done.set())
    assert rig.post("/api/robot/stop", {"confirm": confirm})[0] == 200 and done.wait(5)
    s = rig.eng.robot.status(True)
    assert not s["off_sent"] and s["note"] == robot.arm_release.UNCONFIRMED
    kept(rig)


@pytest.mark.parametrize("argv", [
    ["/opt/ros/lib/controller_manager/ros2_control_node", "--ros-args"], ["/opt/ros/lib/moveit/move_group"],
    ["/usr/bin/python3", "/opt/ros/bin/ros2", "launch", "openarm_bringup", "x.launch.py"],
    ["zsh", "scripts/openarm_pick.zsh", "--no-prompt"], ["/usr/bin/python3", "-u", "studio/stop_helper.py"],
    ["python3", "scripts/calibrate_zero_soft.py"], ["python3", "-m", "pipeline.zero_gui"],
    ["/usr/bin/python3", "-u", "scripts/fold_arm.py", "--speed", "0.05"], ["python3", "/x/scripts/weigh_object.py"],
    ["python3", "-u", "-m", "studio.app"], ["/usr/bin/zsh", "scripts/teardown.sh"]])
def test_any_robot_program_keeps_it_open(rig, argv):
    rig.run(99, *argv)
    still_open(rig, "process 99")


def test_a_controller_in_the_planner_domain_still_counts(rig):
    rig.run(99, "/x/ros2_control_node", env=b"ROS_DOMAIN_ID=43\0")
    still_open(rig, "ros2_control_node")


def test_a_program_whose_domain_cannot_be_read_counts(rig):
    (rig.proc / "21" / "environ").unlink()
    still_open(rig, "move_group")


@pytest.mark.parametrize("unit,rc", [
    ("ActiveState=active\n", 0), ("ActiveState=activating\n", 0), ("ActiveState=deactivating\n", 0), ("", 0), ("", 1),
    ("ActiveState=inactive\n", 1), ("ActiveState=inactive\nJob=4711\n", 0)])
def test_a_unit_that_is_not_surely_off_keeps_it_open(rig, unit, rc):
    rig.unit, rig.rc = unit, rc
    still_open(rig, "robot software")


def test_silence_of_systemd_keeps_it_open(rig, monkeypatch):
    def sh(*cmd, timeout=10):
        raise subprocess.TimeoutExpired(cmd, timeout)
    monkeypatch.setattr(robot, "sh", sh)                     # Robot.status alone would call this "off"
    assert rig.eng.robot.status(True)["state"] == "off"
    still_open(rig, "cannot check")


@pytest.mark.parametrize("hide", ["hidden", "unreadable"])
def test_processes_that_cannot_be_seen_keep_it_open(rig, hide):
    if hide == "hidden":
        shutil.rmtree(rig.proc / "1")
    else:
        (rig.proc / "20" / "cmdline").unlink()
        (rig.proc / "20" / "cmdline").mkdir()                # read_bytes: an OSError that is not "it ended"
    still_open(rig, "cannot check")


@pytest.mark.parametrize("change", ["rx", "tx", "gone", "broken"])
def test_a_talking_or_unclear_can_bus_keeps_it_open(rig, change):
    folder = rig.net / "can1"

    def later():
        if change == "gone":
            shutil.rmtree(folder)
        else:
            f = folder / "statistics" / f"{'tx' if change == 'tx' else 'rx'}_packets"
            f.write_text("?" if change == "broken" else "501")
    rig.on_wait = later
    still_open(rig)


def test_no_adapter_at_all_is_fine(rig):
    shutil.rmtree(rig.net)
    assert rig.clear()[0] == 200


def test_a_program_that_starts_during_the_check_keeps_it_open(rig):
    rig.on_wait = lambda: rig.run(99, "zsh", "scripts/openarm_pick.zsh")
    still_open(rig, "openarm_pick.zsh")


def test_a_stop_pressed_during_the_check_wins(rig):
    rig.on_wait = lambda: rig.eng.real._set_latch("Stop requested")
    still_open(rig, "older Stop")
    assert rig.eng.real.state["latch_since"] != RECORD["since"]


def test_stop_does_not_wait_for_the_check(rig, monkeypatch):
    """The Stop button works in the middle of the check, and its new doubt is what stays."""
    monkeypatch.setattr(rig.eng.real, "_ask_stop", lambda: None)
    seen = []
    rig.on_wait = lambda: seen.append(rig.post("/api/real/stop", {})[1])
    assert rig.clear()[0] == 409 and seen[0]["ok"] is False
    kept(rig)


def alive():
    return NS(poll=lambda: None, pid=0, stdin=None)


@pytest.mark.parametrize("change,why", [
    (lambda e: setattr(e, "busy", True), "job"), (lambda e: e.jobs.put(("real", "air")), "job"),
    (lambda e: e.real.state.update(phase="starting"), "still going"), (lambda e: e.real.state.update(phase="stopping"), "still going"),
    (lambda e: setattr(e.real, "_stop_inflight", 1), "still going"), (lambda e: setattr(e.real, "helper", alive()), "helper"),
    (lambda e: setattr(e.real, "proc", alive()), "helper"), (lambda e: setattr(e.robot, "stopping", True), "not off"),
    (lambda e: setattr(e.robot, "status", lambda f=False: {"state": "starting"}), "not off")])
def test_work_in_this_studio_keeps_it_open(rig, change, why):
    change(rig.eng)
    code, r = rig.clear()
    assert code == 409 and why in r["error"].lower(), r
    assert rig.eng.real.state["latch"] and rig.record.exists()
    rig.eng.real.helper = rig.eng.real.proc = None


def test_a_start_in_progress_keeps_it_open(rig):
    with rig.eng.robot.lock:
        assert "starting or stopping" in rig.clear()[1]["error"]
    kept(rig)


def test_a_record_that_cannot_be_removed_stays_open(rig, monkeypatch):
    def refuse(self, missing_ok=False):
        raise PermissionError("no")
    with monkeypatch.context() as m:
        m.setattr(type(rig.record), "unlink", refuse)
        still_open(rig, "cannot be removed")


def test_a_surprise_keeps_it_open(rig, monkeypatch):
    monkeypatch.setattr(power_off, "look", lambda: 1 / 0)
    still_open(rig, "check failed")


def test_the_page_asks_two_questions_one_by_one():
    js, html = (ROOT / "studio/static/app.js").read_text(), (ROOT / "studio/static/index.html").read_text()
    code = js.split("$('offClear').onclick", 1)[1].split("\n};", 1)[0]
    assert code.count("if (!confirm(") == 2 and code.index("confirm('2 of 2") < code.index("/api/real/power_off")
    assert code.index("latch_since") < code.index("confirm('1 of 2")
    assert re.search(r'id="offRow" hidden', html) and "$('offRow').hidden = !(r.latch && !r.active && b.state === 'off')" in js
    assert js.count("/api/real/power_off") == 1 and all(html.count(f'id="{i}"') == 1 for i in ("offRow", "offClear"))
