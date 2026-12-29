"""Open left gripper: small steps from the live finger, both arms hanging. Stand-ins only, no robot."""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
import time
import types
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import air_observation as obs, air_path as air, arm_release, jaw_open as jaw, supervised_goal
from pipeline.scene_guard import CameraError
from pipeline.table_guard import GuardError, StaticScene
from scripts import observe_in_air as worker, open_left_gripper as script
from studio import app, engine, real_pick
from tests.test_air_observation import START, YES, StandIn, confirmed, corrected, frames, saved  # noqa: F401 - fixtures
from tests.test_scene_guard import _fake_station, live_params, write_live_scene
from tests.test_studio import until
from tests.test_tape_first import _chrome, studio  # noqa: F401 - studio is a fixture

GO = {"go": True, "jaw_empty": True}


class Jaw(StandIn):
    """A finger that follows its command, less what friction holds back, and may meet an obstacle."""

    def __init__(self, mm=0., **kw):
        self.go, self.friction, self.wall = kw.pop("go", GO), kw.pop("friction", 0.), kw.pop("wall", 1.)
        self.stop_at, self.fault = kw.pop("stop_at", None), kw.pop("fault", None)
        super().__init__(**kw)
        self.q, self.command, self.t = mm/2000, mm/2000, 0.
        self.here = replace(START, jaw_mm=mm)
        self.sent, self.shown, self.begun, self.ended = [], [], 0, 0

    def clock(self):
        return self.t

    def posture(self, any_width=False):
        self.here = replace(self.here, jaw_mm=2000*self.q)
        self.here.validate(StaticScene.load(), any_width=any_width)
        return self.here

    def ask(self, stage, text, details):
        assert stage == "open" and "nothing is in it" in text and "No arm joint" in text and self.low_desk is not None
        self.visit(stage)
        return self.go

    def begin(self, start):
        self.begun += 1

    def end(self):
        self.ended += 1

    def finger(self):
        return self.q

    def step(self, command):
        assert abs(command - self.q) <= jaw.REACH_M + jaw.TOUCH_M and 0 <= command <= jaw.FINGER_MAX_M
        if self.stop_at == len(self.sent):
            self.aborted = True
        if self.fault and len(self.sent) == 20:
            raise self.fault
        self.sent.append(command)
        self.t += jaw.PERIOD
        lead = command - self.q
        if abs(lead) > self.friction:
            self.q = min(command - np.sign(lead)*self.friction, self.wall)
        return self.q

    def jaw(self, mm):
        self.shown.append(mm)

    def follow(self, leg):
        pytest.fail("no arm joint may be commanded")


def refused(fake, match, sent=False):
    with pytest.raises(Exception, match=match):
        jaw.open_jaw(fake)
    assert fake.data["result"] == "incomplete" and fake.shown == [] and bool(fake.sent) == sent
    assert fake.ended == (1 if fake.begun else 0)


# ---------------------------------------------------------------- opening

@corrected
@pytest.mark.parametrize("mm", [-.5, 0., 40., 83.9])
@pytest.mark.parametrize("friction", [0., .0009])
def test_it_opens_in_small_steps_and_the_result_is_a_new_reading(mm, friction):
    fake = Jaw(mm, friction=friction)
    out = jaw.open_jaw(fake)
    assert out["result"] == "open" and 84 <= out["jaw_mm"] <= 88 and fake.shown == [out["jaw_mm"]] == [2000*fake.q]
    assert fake.events.count("open") == 1 and fake.events[-1].startswith("camera") and fake.ended == 1
    change = np.diff([max(mm, 0)/2000, *fake.sent[:-1]])
    assert change.max() <= jaw.SPEED*jaw.PERIOD + 1e-9 and max(fake.sent) <= jaw.OPEN_M
    assert out["room"]["paired_states"] > 2 and min(out["room"]["room_mm"].values()) >= 40
    strict = replace(START, jaw_mm=out["jaw_mm"])
    strict.validate(StaticScene.load())                        # the air check takes exactly this


@corrected
def test_the_numbers_stay_inside_the_ones_studio_already_uses():
    from pipeline import autonomy, marker_calib
    source = (worker.ROOT / "pipeline/moveit_client.py").read_text()                  # it needs ROS to import
    assert jaw.SPEED <= marker_calib.CLOSE_SPEED and f"\nTOUCH_M = {jaw.TOUCH_M} " in source
    assert jaw.REACH_M*autonomy.FINGER_N_PER_M <= min(marker_calib.GRIP_N) + 1e-9
    assert 84 <= 2000*(jaw.OPEN_M - jaw.REACH_M) and 2000*jaw.OPEN_M < 88 and jaw.NEED_MM == 84


@corrected
def test_an_open_jaw_is_only_reported_and_too_wide_a_reading_is_refused():
    fake = Jaw(86.)
    assert jaw.open_jaw(fake)["result"] == "already_open"
    assert fake.shown == [86.] and not fake.sent and "open" not in fake.events and fake.begun == 0
    with pytest.raises(GuardError, match="valid measured jaw"):
        jaw.open_jaw(Jaw(88.4))


@corrected
@pytest.mark.parametrize("kw", [dict(wall=.02), dict(friction=.0013)])
def test_a_blocked_jaw_stops_and_the_push_is_taken_away(kw):
    fake = Jaw(10., **kw)
    refused(fake, "jaw stopped at .* needs 84", sent=True)
    assert abs(fake.sent[-1] - fake.q) < 1e-9 and len(fake.sent) < 60


@corrected
@pytest.mark.parametrize("move, why", [(lambda q: q + .01, "jumped"), (lambda q: 0., "jumped|wrong way"),
                                       (lambda q: float("nan"), "jumped")])
def test_a_reading_that_jumps_or_turns_back_ends_it(move, why):
    fake = Jaw(20.)
    plain = fake.step
    fake.step = lambda c: move(plain(c)) if len(fake.sent) == 10 else plain(c)
    refused(fake, why, sent=True)


@corrected
def test_it_ends_after_the_time_limit():
    fake = Jaw(0.)
    plain = fake.step

    def slow(command):
        fake.t += 1.
        return plain(command)
    fake.step = slow
    refused(fake, "longer than 25 s", sent=True)


@corrected
@pytest.mark.parametrize("event", ["camera1", "open", "camera2", "camera3"])
def test_stop_at_every_question_and_picture(event):
    fake = Jaw(0., stop=event)
    refused(fake, "Stopped", sent=event == "camera3")
    assert fake.events[-1] == event
    assert jaw.open_jaw(Jaw(2000*fake.q))["result"] in ("open", "already_open")      # and it can be tried again


@corrected
@pytest.mark.parametrize("n", [0, 1, 50])
def test_stop_while_the_jaw_moves_sends_nothing_more(n):
    fake = Jaw(0., stop_at=n)
    refused(fake, "Stopped", sent=True)
    assert len(fake.sent) == n + 1 and fake.ended == 1


@corrected
@pytest.mark.parametrize("fault", [CameraError("Lost Studio camera"), GuardError("Desk height changed during low phase"),
                                   GuardError("Lost joint updates"), GuardError("Left arm moved")])
def test_a_fault_while_the_jaw_moves_ends_it(fault):
    fake = Jaw(0., fault=fault)
    refused(fake, str(fault), sent=True)
    assert len(fake.sent) == 20


@corrected
@pytest.mark.parametrize("low, sent", [(247, False), ([147, 247], False), ([147, 147, 247], True)])
def test_a_desk_that_is_not_low_or_rises(low, sent):
    refused(Jaw(0., low=low), "[Dd]esk|height|drop", sent=sent)


@corrected
def test_both_arms_must_hang_and_stay(monkeypatch):
    up = START.held + np.array([0, 0, 0, .4, 0, 0, 0])
    fake = Jaw(0.)
    fake.here = replace(START, held=up, left=up)
    refused(fake, "left arm does not hang")
    right = START.right.copy()
    right[0] += .4
    fake = Jaw(0.)
    fake.here = replace(START, right=right, right_held=right)
    refused(fake, "right arm does not hang")
    fake = Jaw(0.)
    asked = fake.ask

    def ask(*a):
        q = START.left.copy()
        q[2] += 2*obs.STILL_RAD
        fake.here = replace(fake.here, left=q)
        return asked(*a)
    fake.ask = ask
    refused(fake, "moved|changed|still")


@corrected
@pytest.mark.parametrize("answer", [{"go": True}, {"go": True, "jaw_empty": False}, {"jaw_empty": True}, None,
                                    {"go": True, "left_hand_clear": True}, {"go": 1, "jaw_empty": True}])
def test_go_needs_the_word_about_the_empty_jaw(answer):
    refused(Jaw(0., go=answer), "GO required")


@corrected
def test_missing_desk_setup_and_an_incomplete_collision_check_refuse():
    refused(Jaw(0., desk=None), "Initialize desk")
    fake = Jaw(0.)
    fake.collisions = lambda scene, rows: len(rows) - 1
    refused(fake, "two-arm collision")


def test_an_edge_that_is_not_confirmed_refuses(confirmed, monkeypatch):  # noqa: F811
    """preflight refuses first, as for the other workers. If it were skipped, the collision world refuses as well."""
    monkeypatch.setattr(StaticScene, "load", classmethod(confirmed))
    assert not StaticScene.load().measured
    fake = Jaw(0.)
    refused(fake, "Need a measured table")
    assert "open" not in fake.events and not fake.begun


def test_the_page_says_what_a_stop_does_not_prove():
    page = (app.STATIC / "index.html").read_text()
    note = page[page.index('value="air_open"'):].split("</label>")[0]
    for text in (note, real_pick.JAW_LEFT):
        assert "does not measure the fingers" in text and "calculated push of up to 10 N may remain" in text


def test_the_air_check_still_needs_84_mm():
    scene = StaticScene.load()
    for mm in (83.9, 88.1, 0.):
        with pytest.raises(GuardError, match="already open left jaw"):
            replace(START, jaw_mm=mm).validate(scene)
    assert "any_width" not in inspect.getsource(obs)
    with pytest.raises(GuardError):
        replace(START, jaw_mm=float("nan")).validate(scene, any_width=True)


# ---------------------------------------------------------------- the worker, with stand-in ROS

class Goal:
    def __init__(self):
        self.command = None


def done(value):
    return NS(done=lambda: True, result=lambda: value)


@pytest.fixture
def station(tmp_path, monkeypatch):
    """The real JawStation on a stand-in controller. The camera picture is a real file."""
    for name, inner in (("control_msgs", {}), ("control_msgs.action", dict(ParallelGripperCommand=NS(Goal=Goal))),
                        ("sensor_msgs", {}), ("sensor_msgs.msg", dict(JointState=lambda **k: NS(**k))),
                        ("unique_identifier_msgs", {}), ("unique_identifier_msgs.msg", dict(UUID=lambda **k: NS(**k)))):
        module = types.ModuleType(name)
        module.__dict__.update(inner)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("OPENARM_NO_MOTION", raising=False)
    expected = worker.scene_guard.load_expected_camera()
    write_live_scene(tmp_path / "scene.npz", expected, live_params(), 1, time.time())
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    w = _fake_station(tmp_path, expected, live_params())
    w.__class__ = script.JawStation
    w.check_scene = lambda: None
    w.start, w.revoked, w.goals, w.accept = START, None, [], True

    def check():
        if w.revoked:
            raise w.revoked
    w.link = NS(check=check, close=lambda: w.goals.append("closed"))

    def spin(node, timeout_sec):
        now = time.time()
        stamp = NS(sec=int(now), nanosec=int((now % 1)*1e9))
        w.js.header.stamp = stamp
        time.sleep(.002)

    def send(goal, goal_uuid):
        w.goals.append(goal.command)
        result = done(NS(status=4))
        return done(NS(accepted=w.accept, get_result_async=lambda: result))
    w.executor = NS(_rclpy=NS(spin_once=spin), client=NS(_gripper_clients={"left": NS(send_goal_async=send)},
                                                         destroy_client=lambda s: w.goals.append("destroyed")))
    w.server = object()
    return w


def test_a_step_commands_only_the_left_fingers(station):
    at = .02
    station.js.position[station.js.name.index("leftjaw")] = at
    t = time.monotonic()
    assert station.step(at + .0004) == pytest.approx(at)
    assert time.monotonic() - t >= jaw.PERIOD
    command, = station.goals
    assert command.name == ["leftjaw"] and command.position == [at + .0004]


@pytest.mark.parametrize("change, why", [
    (lambda w: setattr(w, "revoked", supervised_goal.Interrupted("Studio disconnected")), "Studio disconnected"),
    (lambda w: setattr(w, "stopped", lambda: True), "Studio disconnected"),
    (lambda w: setattr(w, "check_scene", lambda: (_ for _ in ()).throw(CameraError("Lost Studio camera"))), "Lost Studio"),
    (lambda w: w.js.position.__setitem__(w.js.name.index("left3"), START.left[3] + .01), "Left arm moved"),
    (lambda w: w.controllers["left"].reference.positions.__setitem__(0, 1.), "Left arm moved"),
    (lambda w: w.controllers["right"].output.positions.__setitem__(0, 1.), "Right arm moved"),
    (lambda w: w.js.position.__setitem__(w.js.name.index("rightjaw"), .02), "Right jaw moved"),
    (lambda w: w.js.position.__setitem__(w.js.name.index("leftjaw"), float("nan")), "No left jaw"),
    (lambda w: setattr(w.js, "header", NS(stamp=NS(sec=int(time.time()) - 2, nanosec=0))), "Lost joint updates"),
    (lambda w: w.controllers.pop("right"), "Missing joint feedback")])
def test_nothing_is_sent_when_anything_is_wrong(station, change, why):
    change(station)
    with pytest.raises(Exception, match=why):
        station.step(START.jaw_mm/2000 + .0004)
    assert station.goals == []


def test_a_step_that_is_too_far_or_in_a_no_motion_session_is_not_sent(station, monkeypatch):
    at = START.jaw_mm/2000
    for command in (at + .003, at - .003, .0441, -.001, float("nan")):
        with pytest.raises(GuardError, match="outside its limits"):
            station.step(command)
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    with pytest.raises(GuardError, match="outside its limits"):
        station.step(at)
    assert station.goals == []


def test_a_refused_step_ends_it(station):
    station.accept = False
    with pytest.raises(GuardError, match="refused a step"):
        station.step(START.jaw_mm/2000)


def test_the_end_targets_exactly_the_last_step_and_closes_the_link(station, monkeypatch):
    seen = []
    said = "goal succeeded"
    monkeypatch.setattr(script, "cancel_and_wait", lambda node, server, goal_id, *a: seen.append(goal_id) or said)
    station.step(START.jaw_mm/2000)
    last = station.goal[0]
    station.end()
    assert seen == [last] and station.goals[-2:] == ["closed", "destroyed"] and station.goal is None
    station.server, said = object(), "goal cancellation NOT confirmed: no answer"
    station.step(START.jaw_mm/2000)
    with pytest.raises(GuardError, match="NOT confirmed"):
        station.end()
    station.end()                                            # after a refused begin there is nothing to cancel
    assert len(seen) == 2


def test_the_worker_has_no_own_start_and_stop_robot_sees_it(monkeypatch):
    with pytest.raises(GuardError, match="supervised Studio"):
        script.main()
    assert arm_release.JOBS.search("/usr/bin/python3 -u scripts/open_left_gripper.py")
    text = inspect.getsource(script)
    assert '"left"' in text and '_gripper_clients["right"]' not in text and "_execute" not in text


# ---------------------------------------------------------------- Studio: real handler and runner, stand-in worker

WORKER = """
import json, sys
print('AIR ' + json.dumps(dict(token='t1', stage='open', text='question')), flush=True)
a = json.loads(sys.stdin.readline())
print('got ' + json.dumps(a), flush=True)
ACT
"""
END = "print('AIR_JAW 86.9', flush=True); print('AIR_END open', flush=True)"


@pytest.fixture
def opener(studio):  # noqa: F811
    base, studio.act = studio.real.command, END
    studio.real.command = lambda argv: base(argv) if "stop_helper" in argv[0] else [
        sys.executable, "-c", WORKER.replace("ACT", studio.act)]

    def begin():
        code, said = studio.ask("/api/real/start", {"mode": "air_open", "confirm": YES, "page": "p"})
        assert code == 200, said
        until(lambda: (studio.real.state.get("air") or {}).get("stage") == "open")
    studio.begin = begin
    return studio


def go(eng, data=GO, token="t1"):
    return eng.ask("/api/real/go", {"air": dict(token=token, data=data), "page": "p"})


def test_one_go_opens_it_and_the_arm_never_counts_as_raised(opener):
    opener.begin()
    assert "empty" in json.loads(go(opener, {"go": True})[1])["error"] and go(opener, token="old")[0] != 200
    assert opener.real.state["phase"] == "waiting_go"
    assert go(opener)[0] == 200
    assert go(opener)[0] != 200                                            # double click or a second tab
    until(lambda: not opener.real.active())
    s = opener.real.state
    assert s["phase"] == "done" and not s["raised"] and "86.9 mm, read from the live joint" in s["message"], s
    assert sum(x.startswith("got ") for x in s["lines"]) == 1 and not s["latch"]


def test_stop_before_and_while_it_opens_and_a_new_try(opener):
    opener.act = "import time; time.sleep(60)"
    for press in (lambda: None, lambda: go(opener)):
        opener.begin()
        press()
        assert opener.ask("/api/real/start", {"mode": "air_open", "confirm": YES})[0] != 200
        assert opener.ask("/api/real/stop", {})[0] == 200
        until(lambda: not opener.real.active())
        s = opener.real.state
        assert s["phase"] == "stopped" and not s["raised"] and not s["latch"], s
        until(lambda: not opener.busy)
    assert "Open left gripper can be started again" in s["message"]
    opener.act = END
    opener.begin()
    assert go(opener)[0] == 200
    until(lambda: opener.real.state["phase"] == "done")


@pytest.mark.parametrize("act", ["sys.exit('STOP: Lost camera')", "pass", "print('AIR_END open', flush=True)",
                                 "print('AIR_JAW 70.0', flush=True); print('AIR_END open', flush=True)",
                                 "print('AIR_JAW 86.0', flush=True); print('AIR_END incomplete', flush=True)"])
def test_only_a_live_reading_of_84_to_88_mm_counts(opener, act):
    opener.act = act
    opener.begin()
    assert go(opener)[0] == 200
    until(lambda: not opener.real.active() and not opener.busy)
    s = opener.real.state
    assert s["phase"] == "failed" and not s["raised"], s


def test_an_old_reading_does_not_count_for_the_next_run(opener):
    opener.begin()
    go(opener)
    until(lambda: not opener.real.active() and not opener.busy)
    assert opener.real.state["jaw_mm"] == 86.9
    opener.act = "print('AIR_END open', flush=True)"
    opener.begin()
    go(opener)
    until(lambda: not opener.real.active() and not opener.busy)
    assert opener.real.state["phase"] == "failed" and opener.real.state["jaw_mm"] is None


def test_open_stop_desk_setup_ticks_and_robot_software(opener):
    opener.real._set_latch("test")
    assert "Stop is not confirmed" in json.loads(opener.ask("/api/real/start", {"mode": "air_open", "confirm": YES})[1])["error"]
    opener.real._clear_latch()
    opener.desk.require = lambda: "Initialize the desk first"
    assert "Initialize the desk" in opener.ask("/api/real/start", {"mode": "air_open", "confirm": YES})[1].decode()
    opener.desk.require = lambda: None
    assert opener.ask("/api/real/start", {"mode": "air_open", "confirm": {}})[0] != 200
    rp = real_pick.RealPick(print, lambda: None, checks=lambda: [dict(ok=False, auto=True)])
    assert rp.refusal("air_open", YES, {}) == real_pick.NOT_HELD
    assert engine.AIR_MODES is app.AIR_MODES is real_pick.AIR_MODES and "air_open" in real_pick.AIR_MODES


PAGE = """
<iframe id="a" src="/" style="width:1400px;height:900px"></iframe><iframe id="b" src="/" style="width:1400px;height:900px"></iframe>
<script>
const nap = (ms) => new Promise((r) => setTimeout(r, ms)), told = {};
const until = async (f, what) => { for (let i = 0; i < 300; i++) { let v; try { v = f(); } catch {} if (v) return v; await nap(50); } throw new Error('timeout: ' + what); };
const [f, g] = ['a', 'b'].map((i) => document.getElementById(i)), $ = (x, id) => x.contentDocument.getElementById(id);
const real = (x) => x.contentWindow.studio.state.real;
const start = async () => {                      // tab g starts it and owns the run, tab f is the second tab
  $(g, 'rp').querySelector('input[value=air_open]').click(); g.contentDocument.querySelectorAll('[data-c]').forEach((c) => { if (!c.checked) c.click(); });
  await until(() => !$(g, 'rpStart').disabled, 'start button'); $(g, 'rpStart').click();
  await until(() => real(g).air?.stage === 'open' && !$(g, 'rpGo').hidden, 'question'); };
(async () => {
  await until(() => real(f) && real(g), 'page'); $(g, 'real').click(); await nap(200); await start();
  told.ask = !$(g, 'airJaw').hidden; told.hand = !$(g, 'airHand').hidden; told.go = $(g, 'rpGo').innerText;
  await until(() => $(f, 'jawYes') && !$(f, 'rpGo').hidden, 'second tab'); $(f, 'jawYes').click();
  f.src = '/?again'; await nap(500); await until(() => real(f)?.air?.stage === 'open' && !$(f, 'rpGo').hidden, 'after reload');
  told.reticked = $(f, 'jawYes').checked; $(f, 'rpGo').click(); await nap(500); told.unticked = real(f).phase;
  [f, g].forEach((x) => { $(x, 'jawYes').click(); $(x, 'rpGo').click(); $(x, 'rpGo').click(); });
  await until(() => $(f, 'safe').innerText === 'GRIPPER IS OPENING', 'opening'); told.raised = real(f).raised;
  await until(() => real(f).phase === 'done', 'done'); told.lines = real(f).lines.filter((x) => x.startsWith('got ')).length;
  await nap(500); await start(); $(g, 'jawYes').checked = true; $(g, 'rpGo').click(); await until(() => real(f).phase === 'moving', 'again');
  g.src = '/?gone'; await until(() => ['stopped', 'failed'].includes(real(f).phase), 'the page that owns the run was reloaded'); told.end = real(f).phase;
})().catch((e) => { told.error = String(e); }).finally(() => fetch('/told', { method: 'POST', body: JSON.stringify(told) }));
</script>"""


@pytest.mark.skipif(not _chrome(), reason="needs Chrome or Chromium")
def test_the_page_asks_two_tabs_send_one_go_and_a_reload_ends_the_run(opener, tmp_path):
    opener.act = "import time; time.sleep(4); " + END
    opener.extra["/driver"], opener.told = PAGE, None
    web = subprocess.Popen([_chrome(), "--headless", "--no-sandbox", "--disable-gpu-sandbox", "--enable-unsafe-swiftshader",
                            "--no-first-run", "--window-size=1500,1900", f"--user-data-dir={tmp_path / 'web'}", opener.url + "/driver"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        until(lambda: opener.told is not None, 60)
    finally:
        web.kill()
        web.wait(10)
    told = opener.told
    assert "error" not in told, told
    assert told["ask"] and not told["hand"] and told["unticked"] == "waiting_go" and not told["reticked"]
    assert told["go"] == "GO, open the gripper" and told["raised"] is False
    assert told["lines"] == 1 and told["end"] == "stopped"


# ---------------------------------------------------------------- real ROS messages, a stand-in controller, own domain

@pytest.mark.parametrize("stuck", [False, True])
def test_with_real_ros_actions_the_last_step_ends_or_is_cancelled(tmp_path, monkeypatch, stuck):
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("control_msgs")
    import os
    import socket
    import threading
    from control_msgs.action import ParallelGripperCommand
    from rclpy.action import ActionClient, ActionServer, CancelResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    if os.environ.get("ROS_DOMAIN_ID", "0") == "0":
        pytest.skip("needs a ROS domain of its own, never the robot's")
    monkeypatch.delenv("OPENARM_NO_MOTION", raising=False)
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    w = _fake_station(tmp_path, worker.scene_guard.load_expected_camera(), live_params())
    w.__class__ = script.JawStation
    w.check_scene = lambda: None
    finger = w.js.name.index("leftjaw")
    w.js.position[finger] = .002
    got, cancelled = [], []

    def execute(handle):
        got.append((list(handle.request.command.name), handle.request.command.position[0]))
        while stuck and len(got) == 6:                       # a step that never ends by itself
            if handle.is_cancel_requested:
                cancelled.append(len(got))
                handle.canceled()
                return ParallelGripperCommand.Result()
            time.sleep(.005)
        w.js.position[finger] = got[-1][1]
        handle.succeed()
        return ParallelGripperCommand.Result()

    mine, theirs = socket.socketpair()
    monkeypatch.setenv(supervised_goal.FD, str(mine.fileno()))
    with rclpy.init():
        there, here = rclpy.create_node("jaw_mock_controller"), rclpy.create_node("jaw_mock_worker")
        server = ActionServer(there, ParallelGripperCommand, script.ACTION, execute_callback=execute,
                              cancel_callback=lambda g: CancelResponse.ACCEPT, callback_group=ReentrantCallbackGroup())
        here._gripper_clients = {"left": ActionClient(here, ParallelGripperCommand, script.ACTION)}
        spinner = MultiThreadedExecutor(2)
        spinner.add_node(there)
        thread = threading.Thread(target=spinner.spin, daemon=True)
        thread.start()

        def spin(node, timeout_sec):
            rclpy.spin_once(node, timeout_sec=timeout_sec)
            now = time.time()
            w.js.header.stamp = NS(sec=int(now), nanosec=int((now % 1)*1e9))
        w.executor = NS(_rclpy=NS(spin_once=spin), client=here)
        w.begin(START)
        try:
            if stuck:
                for _ in range(6):
                    w.step(w.finger() + .0004)
            else:
                command, q = jaw.widen(w, lambda: None)
                assert command == jaw.OPEN_M and 84 <= 2000*q <= 88
        finally:
            w.end()
            spinner.shutdown()
            thread.join(5)
            server.destroy()
            there.destroy_node()
            here.destroy_node()
    assert cancelled == ([6] if stuck else []) and all(names == ["leftjaw"] for names, _ in got)
    assert max(b - a for (_, a), (_, b) in zip(got, got[1:])) <= jaw.SPEED*jaw.PERIOD + 1e-9
    theirs.close()
    mine.close()
