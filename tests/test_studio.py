#!/usr/bin/env python3
"""Tests for the Studio web app (studio/). No GPU, ROS, camera or arm needed.

    python3 -m pytest tests/test_studio.py -q
"""

from __future__ import annotations

import http.client
import json
import queue
import re
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import app, engine, real_pick, robot  # noqa: E402

P1 = np.array([[300.0, 0, 320, 0], [0, 300.0, 200, 0], [0, 0, 1, 0]])
T = np.array([[0, 0, 1, 0.1], [-1, 0, 0, 0.2], [0, -1, 0, 0.3], [0, 0, 0, 1.0]])


def test_pixel_chain_matches_hand_calculation():
    r = engine.pixel_chain(np.full((400, 640), 0.6), P1, T, 420, 100, table_z=0.4)
    assert r["cam"] == pytest.approx([0.2, -0.2, 0.6])
    assert r["body"] == pytest.approx([0.7, 0.0, 0.5])
    assert r["above_table_mm"] == pytest.approx(100.0)


def test_pixel_chain_ignores_bad_depth_and_rejects_outside():
    d = np.full((400, 640), np.nan)
    assert engine.pixel_chain(d, P1, T, 5, 5)["valid"] is False
    d[4, 4] = 0.5
    assert engine.pixel_chain(d, P1, T, 5, 5)["z_m"] == 0.5
    for u, v in ((-1, 0), (640, 0), (0, 400)):
        with pytest.raises(ValueError):
            engine.pixel_chain(d, P1, T, u, v)


def test_densify_keeps_ends_and_limits_step():
    q = np.array([[0.0, 0.0], [0.5, -0.1], [0.5, 0.3]])
    s = engine.densify(q, 4.0, step=0.02)
    a = np.array([x["q"] for x in s])
    t = [x["t"] for x in s]
    assert np.allclose(a[0], q[0]) and np.allclose(a[-1], q[-1])
    assert np.abs(np.diff(a, axis=0)).max() <= 0.02 + 1e-9
    assert t[0] == 0 and t[-1] == 4.0 and all(y > x for x, y in zip(t, t[1:]))
    assert len(engine.densify(q[:1], 1.0)) == 1


def test_jsonable_gives_strict_json():
    x = engine.jsonable({"a": np.float32(1.5), "b": np.array([1.0, np.nan]), 3: Path("/x"), "c": (np.int64(2), float("inf"))})
    assert json.loads(json.dumps(x, allow_nan=False)) == {"a": 1.5, "b": [1.0, None], "3": "/x", "c": [2, None]}


@pytest.fixture()
def server():
    eng = SimpleNamespace(busy=False, jobs=queue.Queue(), run_dir=None, traj={}, snapshot=lambda: {"ok": 1},
                          services={k: {"state": "ready", "note": ""} for k in ("camera", "planner", "moveit")},
                          pixel=lambda u, v, live=False: engine.pixel_chain(np.ones((400, 640)), P1, T, u, v))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(eng))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def ask(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        c.request(method, path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()

    yield eng, ask
    srv.shutdown()
    srv.server_close()


def test_other_sites_and_hosts_are_refused(server):
    eng, ask = server
    run = {"prompt": "remote", "source": "live"}
    assert ask("GET", "/api/state")[0] == 200
    assert ask("GET", "/api/state", Host="evil.test")[0] == 403
    assert ask("POST", "/api/run", run, Origin="http://evil.test")[0] == 403
    assert eng.jobs.empty()


def test_run_input_is_checked(server):
    eng, ask = server
    assert ask("POST", "/api/run", {"prompt": "  ", "source": "live"})[0] == 400
    assert ask("POST", "/api/run", {"prompt": "remote", "source": "execute"})[0] == 400
    assert ask("POST", "/api/run", {"prompt": " remote  control. ", "source": "live"})[0] == 200
    assert eng.jobs.get_nowait() == ("run", {"prompt": "remote control.", "source": "live"})
    eng.busy = True
    assert ask("POST", "/api/run", {"prompt": "remote", "source": "live"})[0] == 409
    assert ask("POST", "/api/release")[0] == 409


def test_files_stay_inside_static(server):
    _, ask = server
    assert ask("GET", "/")[0] == 200
    for p in ("/../engine.py", "/%2e%2e/engine.py", "/capture/../../x", "/live/../info.json", "/nope.js"):
        assert ask("GET", p)[0] == 404, p
    assert ask("GET", "/api/pixel?u=700&v=1")[0] == 400
    assert ask("GET", "/api/pixel?u=x")[0] == 400


def test_moveit_worker_refuses_the_robot_domain():
    r = subprocess.run([sys.executable, str(ROOT / "studio" / "moveit_worker.py")], input="", text=True, timeout=30,
                       capture_output=True, env={"PATH": "/usr/bin:/bin", "ROS_DOMAIN_ID": "0"})
    assert r.returncode != 0 and "43" in r.stdout + r.stderr


def test_only_the_supervised_runner_can_reach_the_arm():
    """Everything except real_pick.py (existing scripts, typed GO) and its stop helper (cancel only) is plan-only."""
    src = "\n".join(p.read_text() for p in (ROOT / "studio").glob("*")
                    if p.suffix in (".py", ".zsh") and p.name not in ("real_pick.py", "stop_helper.py", "robot.py"))
    for bad in (r"--execute", r"--live\b", r"ExecuteTrajectory", r"FollowJointTrajectory", r"execute_trajectory",
                r"openarm_pick\.zsh", r"plan_only\s*=\s*False", r"use_fake_hardware:=false", r"\bcan[01]\b"):
        assert not re.search(bad, src), bad
    assert re.search(r"plan_only\s*=\s*True", src)
    runner = (ROOT / "studio" / "real_pick.py").read_text()
    assert "--yes" not in runner and "skip-preflight" not in runner and "--speed\", \"0.05" in runner
    assert "rclpy" not in (ROOT / "studio" / "robot.py").read_text()      # it starts and stops, it sends no moves
    helper = (ROOT / "studio" / "stop_helper.py").read_text()
    assert "ActionClient" not in helper and "SendGoal" not in helper


# --------------------------------------------------------------------------- real pickup, with stand-in scripts
YES = {"clear": True, "beside": True, "power": True}
HELPER = """
import json, sys, time
HEALTH = HEALTH_VALUE
if HEALTH: sys.exit(1)
for l in sys.stdin:
    r = json.loads(l); op = r["op"]; now = time.monotonic()
    if op == "beat":
        print(json.dumps({"beat": now, "health": "", "tripped": False, "armed": True, "proven": False, "reason": ""}), flush=True)
    elif op in ("arm", "watch"):
        print(json.dumps({"answer": r["id"], "kind": op, "ok": True, "why": "", "at": now}), flush=True)
    elif op == "rest":
        print(json.dumps({"answer": r["id"], "kind": "rest", "confirmed": True, "why": "", "at": now}), flush=True)
    elif op == "stop":
        print(json.dumps({"answer": r["id"], "kind": "stop", "confirmed": True, "why": "", "at": now,
                          "ended": {g: "was cancelled" for g in r.get("goals", [])}}), flush=True)
"""
SCRIPT = """
import subprocess, sys, time
print("Type GO and press Enter to start.", flush=True)
if sys.stdin.readline().strip() != "GO": sys.exit(4)
open(sys.argv[1], "w").write("moved")
print("moving", flush=True)
if END: sys.exit(CODE)
subprocess.run(["sleep", "60"])
"""


def good_run(**kw):
    return {"source": "live", "prompt": "remote control.", "finished": time.time() - 5,
            "stages": {"plan": {"status": "done"}, "moveit": {"status": "done"}}, **kw}


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    # Exercise downstream GO/Stop behaviour on fake subprocesses only.
    monkeypatch.setattr(real_pick.pickup_guard, "refusal", lambda arm="left": None)
    def make(ready=("/left_joint_trajectory_controller/x",), end=False, code=0, hw=True):
        def command(args):
            health = "" if ready else "left arm controller unreachable"
            body = (HELPER.replace("HEALTH_VALUE", repr(health)) if "stop_helper" in args[0]
                    else SCRIPT.replace("END", repr(end)).replace("CODE", str(code)))
            return [sys.executable, "-c", body, str(tmp_path / "moved")]

        rp = real_pick.RealPick(lambda *_: None, lambda: None, command=command,
                                checks=lambda: [{"ok": hw, "text": "arm", "fix": "connect the arm"}])
        made.append(rp)
        return rp, tmp_path / "moved"

    made = []
    yield make
    for rp in made:
        rp.stop()


def begin(rp, mode="full"):
    rp.accept(mode)
    t = threading.Thread(target=rp.run, args=(mode,))
    t.start()
    return t


def until(fn, s=8):
    t = time.time()
    while not fn():
        assert time.time() - t < s, "timeout"
        time.sleep(0.02)


def test_real_run_is_refused_unless_everything_is_ready(rig):
    rp, _ = rig()
    assert rp.refusal("full", YES, good_run()) is None
    assert "safety" in rp.refusal("full", {**YES, "power": False}, good_run())
    assert "safety" in rp.refusal("full", None, good_run())
    assert rp.refusal("dance", YES, good_run()) == "unknown mode"
    for bad in ({"source": "recorded"}, {"prompt": "box."}, {"finished": time.time() - 700}, {"finished": None},
                {"stages": {"moveit": {"status": "failed"}}}):
        assert not real_pick.dry_run_ok(good_run(**bad))["ok"], bad
        assert rp.refusal("full", YES, good_run(**bad)) is None               # the start does the dry run itself
    assert rp.refusal("lower", YES, good_run(source="recorded")) is None
    assert rig(hw=False)[0].refusal("full", YES, good_run()) == "connect the arm"


def test_no_motion_before_go(rig):
    rp, moved = rig(end=True)
    assert rp.go()                                            # nothing is asking
    t = begin(rp)
    until(lambda: rp.state["phase"] == "waiting_go")
    assert not moved.exists() and not rp.state["raised"]
    assert rp.go() is None
    t.join(8)
    assert moved.exists() and rp.state["phase"] == "done" and rp.go()


def test_stop_before_go_and_during_motion(rig):
    rp, moved = rig()
    t = begin(rp)
    until(lambda: rp.state["phase"] == "waiting_go")
    assert rp.stop()["ok"]
    t.join(8)
    assert rp.state["phase"] == "stopped" and not moved.exists()
    t = begin(rp)
    until(lambda: rp.state["phase"] == "waiting_go")
    rp.go()
    until(moved.exists)
    p = rp.proc
    assert rp.stop()["ok"] and p.wait(2) != 0
    t.join(8)
    assert rp.state["phase"] == "stopped" and "holds" in rp.state["message"]


def test_stop_while_the_request_is_still_queued(rig):
    rp, moved = rig()
    rp.accept("full")
    rp.stop()
    rp.run("full")
    assert rp.state["phase"] == "stopped" and rp.proc is None and not moved.exists()


def test_no_start_without_a_working_stop(rig):
    rp, moved = rig(ready=())
    begin(rp).join(8)
    assert rp.state["phase"] == "failed" and "Stop button" in rp.state["message"] and not moved.exists()


REFUSED = "    FAIL home() -> exception: ExecutionError: unfold not cleared: back_two_via: guard error"


@pytest.mark.parametrize("lines,ok", [
    ([REFUSED], True),
    ([], False),
    (["    unfold: route back_two_via clears; worst clearance 45 mm", REFUSED], False),
    (["    moved unfold_to_via1 (joint goal)", REFUSED], False),
])
def test_refused_way_up_is_not_a_raised_arm(lines, ok):
    assert real_pick.never_left(lines) is ok


def test_refusal_names_the_real_reason():
    out = "    FAIL  left joint 5 is at -89.9 deg, outside its safe range (limit -88.1 deg), so no move can be planned from here"
    assert real_pick.refusal([out, "  * STOP: preflight failed"]).startswith("Left joint 5 is at -90°, past its limit of -88°")
    planner = real_pick.refusal([REFUSED.replace("guard error", "MoveIt error_code=99999 (no fallback: x)")])
    assert "planner found no way up" in planner and "table" not in planner
    assert "safety check refused" in real_pick.refusal([REFUSED])
    assert real_pick.refusal(["All checks passed."]) == ""


def test_failed_script_is_reported(rig):
    rp, _ = rig(end=True, code=7)
    t = begin(rp)
    until(lambda: rp.state["phase"] == "waiting_go")
    rp.go()
    t.join(8)
    assert rp.state["phase"] == "failed" and rp.state["raised"]


def test_right_arm_hangs_in_every_pose():
    from pipeline.droop import BIMANUAL_URDF, ChainModel
    from pipeline.zero_guide import hanging
    from studio import engine as E

    eng = object.__new__(E.Engine)
    eng.models = {a: ChainModel(BIMANUAL_URDF, arm=a) for a in ("left", "right")}
    eng.home = {"right": hanging(eng.models["right"])}
    hand = np.asarray(eng.frames(np.zeros(7), 0.0)["openarm_right_hand_tcp"]).reshape(3, 4)[:, 3]
    assert abs(hand[0]) < 0.1 and hand[2] < 0.15             # straight below the shoulder, under the table top


def test_live_scene_is_never_an_old_frame(tmp_path, monkeypatch):
    import os

    from studio import engine as E

    monkeypatch.setattr(E, "LIVE", tmp_path)
    eng = object.__new__(E.Engine)
    assert eng.live_scene() is None and (tmp_path / "want_depth").exists()
    np.savez(tmp_path / "scene.npz", depth=np.ones((4, 4), "f4"), bgr=np.zeros((4, 4, 3), "u1"), P1=np.eye(3, 4))
    assert eng.live_scene()["depth"].shape == (4, 4)
    os.utime(tmp_path / "scene.npz", (1, 1))
    assert eng.live_scene() is None


@pytest.mark.parametrize("up,ctl,counts,ok,hint", [
    ([True, True], 1, [[5, 5], [9, 9]], [True, True, True], ""),
    ([True, True], 13, [[5, 5], [9, 9]], [True, False, True], "Press Stop robot"),    # 1 driver, 3 planners
    ([True, True], 1, [[5, 5], [9, 5]], [True, True, False], "frozen"),          # bus is up, one arm is silent
    ([False, False], 1, [], [False, True, False], "dropped off"),                # USB hub lost after the bring-up
    ([False, False], 0, [], [False, False, False], "arm power must be on"),
])
def test_hardware_needs_motor_replies(monkeypatch, up, ctl, counts, ok, hint):
    monkeypatch.setattr(real_pick, "can_up", lambda n: up[int(n[-1])])
    monkeypatch.setattr(real_pick, "process_count", lambda p: min(ctl, 1))
    monkeypatch.setattr(real_pick, "planners", lambda: ctl % 10)
    monkeypatch.setattr(real_pick, "can_packets", lambda: counts.pop(0))
    monkeypatch.setattr(real_pick.Path, "exists", lambda self: True)
    r = real_pick.hardware()
    assert [x["ok"] for x in r] == ok
    assert hint in next((x["fix"] for x in r if not x["ok"]), "")
    assert all(x["auto"] is (ctl == 0) for x in r)           # only a robot that is off is started for the user


# --------------------------------------------------------------------------- the whole routine, with stand-ins
def row(ok=True, auto=False):
    return {"ok": ok, "auto": auto, "text": "arm", "fix": "Check the arm power."}


def test_lowering_needs_a_robot_that_holds_the_arm(rig):
    rp, _ = rig()
    rp.checks = lambda: [row(False, True)]
    assert rp.refusal("full", YES, good_run()) is None
    assert rp.refusal("lower", YES, good_run()) == real_pick.NOT_HELD
    rp.checks = lambda: [row(False)]
    assert rp.refusal("full", YES, good_run()) == "Check the arm power."


def test_elbow_has_its_own_go_and_does_not_count_as_raised(rig):
    rp, moved = rig(end=True)
    rp.accept("approach")
    ok = []
    t = threading.Thread(target=lambda: ok.append(rp.bend()))
    t.start()
    until(lambda: rp.state["phase"] == "waiting_go")
    assert not moved.exists()
    rp.state["lines"].append("The LEFT elbow will bend a little. Type GO and press Enter to start.")
    assert rp.go() is None
    t.join(8)
    assert ok == [True] and moved.exists() and not rp.state["raised"]
    assert rp.active() and rp.state["phase"] == "starting"    # the routine goes on
    rp.stop()
    assert "holds" in rp.state["message"]


ASKS = """
import sys
for q in ("The LEFT arm rises.", "Put the block in. The gripper closes slowly.", "Step back."):
    print(q + " Type GO and press Enter.", flush=True)
    if sys.stdin.readline().strip() != ("GO 25" if "closes" in q else "GO"): sys.exit(4)
print("RESULT: good. Nothing has been applied to the robot.", flush=True)
"""


def test_measuring_asks_before_every_part_and_shows_the_result(rig, monkeypatch):
    rp, _ = rig()
    stand_in = rp.command
    rp.command = lambda a: stand_in(a) if "stop_helper" in a[0] else [sys.executable, "-c", ASKS]
    assert rp.refusal("marker", YES, good_run(finished=None)) is None and len(rp.requirements({}, "marker")) == 1
    t = begin(rp, "marker")
    for text in ("rises. Press GO", "closes slowly. Press GO", "Step back. Press GO"):
        until(lambda: rp.state["phase"] == "waiting_go" and text in rp.state["message"])
        assert rp.go(25) is None                             # the slider's value goes only to the closing
    t.join(8)
    assert rp.state["phase"] == "done" and rp.state["raised"] and rp.state["message"].startswith("RESULT: good.")
    # nobody answers the second question: only that question's own clock ends it, and the arm is up
    monkeypatch.setattr(real_pick, "BLOCK_S", 1)
    t = begin(rp, "marker")
    until(lambda: rp.state["phase"] == "waiting_go")
    time.sleep(0.6)
    rp.go()
    until(lambda: "block in" in rp.state["message"])
    time.sleep(0.6)                                          # the first clock has run out by now
    assert rp.state["phase"] == "waiting_go"
    t.join(8)
    assert rp.state["phase"] == "stopped" and "The arm holds its position" in rp.state["message"]


HOLD = f"""
import sys
def ask(q):
    print(q + " Type GO and press Enter.", flush=True)
    return sys.stdin.readline().strip()
ask("Put the block in. The gripper closes slowly.")
while ask("The block leans 14 degrees. {real_pick.AGAIN} Step back.") == "AGAIN":
    print("asked again", flush=True)
    if ask("Hold the block. The gripper opens.") != "GO": sys.exit(4)
print("RESULT: good.", flush=True)
"""


def test_the_block_can_be_held_again_only_where_the_run_offers_it(rig):
    from pipeline import marker_calib

    assert real_pick.AGAIN == marker_calib.AGAIN
    rp, _ = rig()
    stand_in = rp.command
    rp.command = lambda a: stand_in(a) if "stop_helper" in a[0] else [sys.executable, "-c", HOLD]
    t = begin(rp, "marker")
    until(lambda: rp.state["phase"] == "waiting_go")
    assert not rp.state["again"] and rp.go(again=True) and rp.state["phase"] == "waiting_go"
    rp.go(20)
    for _ in range(5):                                       # the next question comes at once and must not be written over
        until(lambda: rp.state["phase"] == "waiting_go" and rp.state["again"])
        assert rp.state["message"] == "The block leans 14 degrees. Step back. Press GO when ready."
        assert rp.go(again=True) is None
        until(lambda: rp.state["phase"] == "waiting_go" and not rp.state["again"])
        time.sleep(0.05)
        assert rp.state["message"] == "Hold the block. The gripper opens. Press GO when ready."
        assert rp.go() is None
    until(lambda: rp.state["phase"] == "waiting_go" and rp.state["again"])
    rp.go()
    t.join(8)
    assert rp.state["phase"] == "done" and sum("asked again" in x for x in rp.state["lines"]) == 5


class FakeRobot:
    def __init__(self, state="off", err=None):
        self.state, self.err, self.calls = state, err, []

    def status(self, fresh=False):
        return {"state": self.state}

    def start(self):
        self.calls.append("start")
        self.state = "starting"

    def wait_ready(self, stopped):
        self.calls.append("wait")
        if self.err:
            raise RuntimeError(self.err)
        self.state = "on"


@pytest.fixture
def routine(rig, monkeypatch):
    def make(robot_, dry=True, hw=True, bend=True):
        eng = object.__new__(engine.Engine)
        eng.real, _ = rig()
        eng.robot, eng.did, eng.run, eng.log = robot_, [], good_run(finished=time.time() if dry else None), print
        eng.stop_services = lambda: eng.did.append("free")
        eng.real.bend = lambda: eng.did.append("bend") or bend
        eng.real.run = lambda mode: eng.did.append(mode)
        eng._live_dry_run = lambda: eng.did.append("dry")
        monkeypatch.setattr(engine, "hardware", lambda: [row(hw)])
        monkeypatch.setattr(engine.time, "sleep", lambda s: None)
        eng.real.accept("approach")
        return eng

    return make


def test_one_start_does_the_missing_steps_in_order(routine):
    eng = routine(FakeRobot(), dry=False)
    eng._real("approach")
    assert eng.robot.calls == ["start", "wait"] and eng.did == ["bend", "dry", "free", "approach"]
    eng = routine(FakeRobot("on"))                           # a terminal bring-up and a fresh dry run are used as they are
    eng._real("approach")
    assert eng.robot.calls == [] and eng.did == ["bend", "free", "approach"]
    eng = routine(FakeRobot("on"))
    eng._real("lower")
    assert eng.did == ["free", "lower"]
    eng = routine(FakeRobot("on"), dry=False)
    eng._real("marker")
    assert eng.did == ["bend", "free", "marker"]


def test_routine_ends_at_the_first_problem(routine):
    eng = routine(FakeRobot(err="The robot software did not start: Timed out"))
    eng._real("approach")
    assert eng.did == [] and eng.real.state["phase"] == "failed" and "Nothing moved" in eng.real.state["message"]
    eng = routine(FakeRobot("on"), hw=False)
    eng._real("approach")
    assert eng.did == [] and eng.real.state["message"] == "Check the arm power. Nothing moved"
    eng = routine(FakeRobot("on"), bend=False)
    eng._real("approach")
    assert eng.did == ["bend"]


def test_stop_ends_the_routine_between_steps(routine):
    eng = routine(FakeRobot("on"))
    eng.real.bend = lambda: eng.real.stop() and True
    eng._real("approach")
    assert eng.did == [] and eng.real.state["phase"] == "stopped"


# --------------------------------------------------------------------------- robot software on and off
@pytest.fixture
def box(monkeypatch, tmp_path):
    b = SimpleNamespace(unit=False, stack=[], script=[], calib=[], control=[], jobs=[], joints={}, cmds=[], killed=[],
                        can="off")
    ar = robot.arm_release
    kinds = {id(ar.STACK): "stack", id(robot.SCRIPT): "script", id(robot.CALIBRATION): "calib", id(ar.JOBS): "jobs",
             id(ar.CONTROL): "control"}

    def sh(*cmd, timeout=10):
        b.cmds.append(cmd)
        if cmd[0] == "systemd-run":
            b.unit = True
        elif "stop" in cmd:
            b.unit, b.stack = False, []
        return SimpleNamespace(returncode=0, stdout="active" if b.unit else "inactive", stderr="")

    def kill(pid, sig):
        b.killed.append((pid, sig))
        b.stack, b.script = [], []

    monkeypatch.setattr(robot, "sh", sh)
    monkeypatch.setattr(robot.os, "kill", kill)
    monkeypatch.setattr(robot, "LOG", tmp_path / "robot.log")
    monkeypatch.setattr(ar, "processes", lambda rx: getattr(b, kinds[id(rx)]))
    monkeypatch.setattr(ar, "last_joints", lambda: b.joints)
    monkeypatch.setattr(ar, "can_state", lambda i: b.can)
    b.r = robot.Robot()
    return b


def test_robot_starts_as_its_own_unit_and_reports_ready(box):
    r = box.r
    assert r.status(True)["state"] == "off"
    r.start()
    cmd = next(c for c in box.cmds if c[0] == "systemd-run")
    assert cmd[-2:] == ("scripts/openarm_pick.zsh", "--no-prompt") and "KillMode=mixed" in cmd
    assert r.status(True)["state"] == "starting"
    with pytest.raises(RuntimeError, match="already running"):
        r.start()
    robot.LOG.write_text("Configuring\n" + robot.READY + "\n")
    r.wait_ready(lambda: False, 1)
    assert r.status(True)["state"] == "on" and r.status()["where"] == "studio"
    box.unit = False
    robot.LOG.write_text("Part of the bring-up ended by itself. Stopping the rest.\n")
    s = r.status(True)
    assert s["state"] == "off" and "ended by itself" in s["note"]


@pytest.mark.parametrize("change,why", [
    ({"calib": [(1, "x")]}, "calibration window"), ({"can": "missing"}, "not found"),
    ({"stack": [(1, "x")]}, "already running")])
def test_robot_start_is_refused(box, change, why):
    box.__dict__.update(change)
    with pytest.raises(RuntimeError, match=why):
        box.r.start()
    assert not any(c[0] == "systemd-run" for c in box.cmds)


def test_robot_stop_only_when_nothing_can_fall(box):
    box.unit, box.stack = True, [(5, "x")]
    box.joints = {"openarm_left_joint1": 0., "openarm_left_joint2": 0., "openarm_left_joint4": 1.5}
    with pytest.raises(RuntimeError, match="raised"):
        box.r.stop()
    box.jobs, box.joints = [(1, "python3 scripts/fold_arm.py")], {}
    with pytest.raises(RuntimeError, match="fold_arm"):
        box.r.stop()
    assert box.unit and not box.killed and box.r.status(True)["state"] != "stopping"
    box.jobs = []
    box.r.stop()
    assert not box.unit and box.r.status(True)["state"] == "off"


def test_an_ordered_stop_is_not_reported_as_ended_by_itself(box):
    """29 December: move_group crashed while it was being stopped and no page asked for the state meanwhile."""
    box.r.start()
    assert box.r.status(True)["state"] == "starting"
    robot.LOG.write_text("[ERROR] [move_group-6]: process has died [pid 1, exit code -11]\nBring-up stopped.\n")
    box.r.stop()
    s = box.r.status(True)
    assert s["state"] == "off" and s["note"] in (robot.arm_release.OFF_SENT, robot.arm_release.UNCONFIRMED)
    # the next bring-up is watched again
    box.r.start()
    box.r.status(True)
    robot.LOG.write_text("[ERROR] [move_group-6]: process has died [pid 2, exit code -11]\n")
    box.unit = False
    assert "ended by itself" in box.r.status(True)["note"]


def test_robot_stop_ends_a_terminal_bring_up_like_ctrl_c(box):
    box.stack, box.script = [(5, "x")], [(7, "zsh")]
    assert box.r.status(True) == {"state": "on", "where": "terminal", "lines": [], "note": "", "off_sent": False}
    box.r.stop()
    assert box.killed == [(7, robot.signal.SIGINT)]


def test_process_patterns():
    assert robot.SCRIPT.search("zsh scripts/openarm_pick.zsh")
    assert not robot.SCRIPT.search("vim scripts/openarm_pick.zsh")
    assert not robot.SCRIPT.search("zsh -c grep scripts/openarm_pick.zsh x")
    for c in ("python3 scripts/calibrate_zero_soft.py --iface can0", "/usr/bin/python3 -m pipeline.zero_gui"):
        assert robot.CALIBRATION.search(c), c


def test_page_can_start_and_stop_the_robot(server):
    eng, ask = server
    real = SimpleNamespace(active=lambda: False)
    eng.real, eng.robot, done = real, FakeRobot(), []
    eng.stop_robot = lambda: done.append(1)
    assert ask("POST", "/api/robot/start", {"confirm": {**YES, "power": False}})[0] == 409
    assert ask("POST", "/api/robot/stop", {"confirm": ["held"]})[0] == 409
    assert ask("POST", "/api/robot/start", {"confirm": YES}, Origin="http://evil.test")[0] == 403
    assert eng.robot.calls == [] and not done
    assert ask("POST", "/api/robot/start", {"confirm": YES})[0] == 200 and eng.robot.calls == ["start"]
    assert ask("POST", "/api/robot/stop", {"confirm": {"held": True}})[0] == 200
    until(lambda: done)
    eng.robot.state = "stopping"
    assert ask("POST", "/api/real/start", {"mode": "full", "confirm": YES})[0] == 409
    real.active = lambda: True
    assert ask("POST", "/api/robot/stop", {"confirm": {"held": True}})[0] == 409 and len(done) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


@pytest.mark.parametrize("halt", [None, "desk", "place", "home", "read_home", "approach", "read_approach", "return"])
def test_air_http_stops_and_typed_answers(server, halt):
    """Loopback Studio on a random test port. Both worker and cancel server are inert pipes."""
    eng, ask = server
    body = """
import json, sys
for stage in ('desk', 'place', 'home', 'read_home', 'approach', 'read_approach', 'return'):
    print('AIR ' + json.dumps(dict(token=stage, stage=stage, text='question')), flush=True)
    a = json.loads(sys.stdin.readline())
    assert a['token'] == stage
print('AIR_END within_tolerance', flush=True)
"""
    helper = HELPER.replace("HEALTH_VALUE", repr(""))
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [row(True)],
                            command=lambda argv: [sys.executable, "-c", helper if "stop_helper" in argv[0] else body])
    eng.real, eng.robot, eng.run = rp, SimpleNamespace(status=lambda *_: {"state":"on"}), {}
    assert ask("POST", "/api/real/start", {"mode":"air", "confirm":YES})[0] == 200
    assert eng.jobs.get_nowait() == ("real", "air")
    thread = threading.Thread(target=rp.run, args=("air",))
    thread.start()
    try:
        for stage in ("desk", "place", "home", "read_home", "approach", "read_approach", "return"):
            until(lambda: (rp.state.get("air") or {}).get("stage") == stage)
            assert ask("POST", "/api/real/go", {})[0] == 409
            if halt == stage:
                assert ask("POST", "/api/real/stop")[0] == 200
                assert ask("POST", "/api/real/go", {"air":{"token":stage,"data":{"go":True}}})[0] == 409
                break
            data = {"low_before_power":True} if stage == "desk" else {"go":True}
            if stage == "place":
                assert ask("POST", "/api/real/go", {"air":{"token":stage,"data":data}})[0] == 409
                data = {"from_edge":150,"left":178,"measured_before_power":True}
            if stage == "home":
                assert ask("POST", "/api/real/go", {"air":{"token":stage,"data":data}})[0] == 409
                data = {"go":True,"left_hand_clear":True}
            if stage.startswith("read_"):
                data = {"outer":150,"inner":160,"motor":280}
            assert ask("POST", "/api/real/go", {"air":{"token":stage,"data":data}})[0] == 200
        thread.join(5)
        assert not thread.is_alive()
        assert rp.state["phase"] == ("stopped" if halt else "done")
        assert real_pick.pickup_guard.refusal()
    finally:
        rp.stop()
