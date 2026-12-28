"""The Initialize desk button: page rules, exclusivity, Stop and restart. No camera, robot, desk or saved Studio state."""
import http.client
import importlib.util
import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest

from pipeline import air_observation as obs
from pipeline import pickup_guard
from pipeline.air_path import GuardError
from scripts import observe_in_air as worker
from scripts import verify_desk
from studio import app, desk, engine, real_pick
from studio.desk_session import DeskError, DeskSession

ROOT = Path(__file__).resolve().parents[1]
OK = {"path": True, "arms": True, "idle": True}
SAFE = {"clear": True, "beside": True, "power": True}


def until(cond, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return
        time.sleep(.01)
    pytest.fail("did not happen in time")


class FakeSession:
    """The interface of DeskSession, with a camera that answers when the test lets it."""
    root = Path("/nonexistent")
    store = {}

    def __init__(self):
        self.on, self.state, self.at, self.error = False, "idle", 0, None
        self.answer, self.calls, self.fail = threading.Event(), [], None

    def start(self):
        self.on, self.state, self.at = True, "waiting", 0
        return self.status()

    def capture(self, h):
        self.calls.append(h)
        self.state = "capturing"
        self.answer.wait(5)
        self.answer.clear()
        if not self.on:
            raise DeskError("Desk initialisation ended. This result was discarded")
        if self.fail:
            self.on, self.state, self.error = False, "failed", self.fail
            raise DeskError(self.fail)
        self.at += 2 if h == 846 else 1
        self.state = "waiting"
        if self.at == 4:
            self.on, self.state = False, "verified"
            self.store["p"] = dict(created_ns=10**18, normal_display_mm=946., low_display_mm=846.,
                                   normal={"table_mm": {"median": 247.}}, low={"table_mm": {"median": 147.}})

    def cancel(self):
        if self.on:
            self.on, self.state = False, "cancelled"
        return self.status()

    def status(self):
        return dict(state=self.state, active=self.on, error=self.error, step=min(self.at + 1, 4), steps=4,
                    next_height_mm=(946, 846, 846, 946)[min(self.at, 3)] if self.on else None)

    def verified_profile(self, controls=None):
        if self.on or "p" not in self.store:
            raise DeskError("The desk is not initialised")
        return self.store["p"]


def rows():
    return [dict(ok=True, text="", fix="fix")] * 3


@pytest.fixture
def studio(monkeypatch):
    """The real page server, conditions and Stop code around inert parts. ``boot`` is a Studio restart."""
    monkeypatch.setattr(FakeSession, "store", {})
    monkeypatch.setattr(desk, "WATCH_S", .02)
    monkeypatch.setattr(desk, "JOBS_S", .02)
    servers = []

    def boot(make=FakeSession, *, desk_only=False):
        eng = NS(busy=False, jobs=queue.Queue(), run_dir=None, run={}, traj={}, lines=[], age=.1, job=None,
                 services={k: {"state": "ready", "note": ""} for k in ("camera", "planner", "moveit")})
        eng.live_age = lambda: eng.age
        eng.log = eng.lines.append
        eng.real = real_pick.RealPick(eng.log, lambda: None, checks=rows)
        eng.robot = NS(state="off", started=0, status=lambda *_: {"state": eng.robot.state},
                       start=lambda: setattr(eng.robot, "started", eng.robot.started + 1))
        eng.stop_robot = lambda: None

        def no_job():
            if eng.job:
                raise RuntimeError(eng.job)
        eng.desk_only = desk_only
        eng.desk = desk.DeskControl(eng, make, no_job)
        eng.snapshot = lambda: {"desk": eng.desk.view()}
        srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(eng))
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append((eng, srv))

        def ask(path, body=None, method="POST", **headers):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            c.request(method, path, json.dumps(body or {}), headers)
            r = c.getresponse()
            return r.status, json.loads(r.read())
        eng.ask = ask
        return eng

    yield boot
    for eng, srv in servers:
        eng.desk.cancel()
        srv.shutdown()
        srv.server_close()


def view(eng):
    return eng.ask("/api/state", method="GET")[1]["desk"]


def begin(eng):
    code, r = eng.ask("/api/desk/start", {"confirm": OK})
    assert code == 200, r
    return r["token"]


def measure(eng, token, height, answer=True):
    v = view(eng)
    code, r = eng.ask("/api/desk/capture", {"token": token, "stage": v["stage"], "height_mm": height})
    if code == 200 and answer:
        s = eng.desk.session
        until(lambda: s.state == "capturing")
        s.answer.set()
        until(lambda: not eng.desk.pending)
    return code, r


# ------------------------------------------------------------------ the guided setup

def test_desk_only_blocks_stale_pages_but_keeps_setup_cancel_and_stop(studio, monkeypatch):
    eng = studio(desk_only=True)
    for path in ("/api/run", "/api/weight", "/api/real/start", "/api/real/go", "/api/robot/start",
                 "/api/robot/stop", "/api/robot/start?force=1", "/api/new-control"):
        assert eng.ask(path, {"confirm": SAFE, "mode": "air"})[0] == 403
    assert eng.jobs.empty() and eng.robot.started == 0
    assert eng.ask("/api/start")[0] == 409
    eng.services["camera"]["state"] = "off"
    assert eng.ask("/api/start")[0] == 200 and eng.jobs.get_nowait() == ("start", None)
    eng.services["camera"]["state"] = "ready"
    monkeypatch.setattr(desk.power_off, "look", lambda: "controller still running")
    assert "controller" in eng.ask("/api/desk/start", {"confirm": OK})[1]["error"]
    monkeypatch.setattr(desk.power_off, "look", lambda: "")
    begin(eng)
    assert eng.ask("/api/release")[0] == 409
    assert eng.ask("/api/desk/cancel")[1]["cancelled"]
    begin(eng)
    assert eng.ask("/api/real/stop")[1]["idle"] and not view(eng)["active"]
    begin(eng)
    eng.robot.state = "on"
    until(lambda: not eng.desk.active())
    assert "must stay off" in view(eng)["error"]


def test_desk_only_loads_only_camera():
    eng = object.__new__(engine.Engine)
    eng.desk_only, eng.jobs = True, queue.Queue()
    eng.services = {k: {"state": "off"} for k in ("camera", "planner", "moveit")}
    eng.service = lambda k, state, note: eng.services[k].update(state=state)
    camera = threading.Event()
    eng._start_camera = camera.set
    eng.start_services()
    assert camera.wait(1) and eng.jobs.empty()
    assert {k for k, v in eng.services.items() if v["state"] != "off"} == {"camera"}


def test_whole_setup_is_done_once_and_survives_reopen_and_restart(studio):
    eng = studio()
    v = view(eng)
    assert v["saved"]["state"] == "missing" and not v["active"] and v["next_height_mm"] is None
    token = begin(eng)
    assert "token" not in view(eng) and token not in json.dumps(view(eng))
    for h, step in ((946, 2), (846, 4)):
        assert view(eng)["next_height_mm"] == h
        assert measure(eng, token, h)[0] == 200
        v = view(eng)
        assert v["step"] == step and v["active"] and v["saved"]["state"] == "running"
    assert measure(eng, token, 946)[0] == 200
    assert eng.desk.session.calls == [946, 846, 946]             # one press for both low checks
    v = view(eng)
    assert v["state"] == "verified" and v["saved"]["state"] == "valid" and v["saved"]["normal_mm"] == 946
    again = studio()                                              # restart: nothing to enter again
    assert view(again)["saved"]["state"] == "valid" and not view(again)["active"]
    assert again.desk.require() is None


@pytest.mark.parametrize("confirm", [None, {}, [], {**OK, "path": False}, {**OK, "arms": 1}, {"path": True, "arms": True}])
def test_no_height_is_shown_before_all_points_are_confirmed(studio, confirm):
    eng = studio()
    assert eng.ask("/api/desk/start", {"confirm": confirm})[0] == 409
    assert view(eng)["next_height_mm"] is None and not view(eng)["active"]


def test_failure_is_actionable_and_starts_over(studio):
    eng = studio()
    token = begin(eng)
    eng.desk.session.fail = "Desk is not stationary"
    measure(eng, token, 946)
    v = view(eng)
    assert v["state"] == "failed" and v["error"] == "Desk is not stationary" and v["saved"]["state"] == "missing"
    code, r = eng.ask("/api/desk/capture", {"token": token, "stage": v["stage"], "height_mm": 946})
    assert code == 409 and "Start it again" in r["error"]
    assert begin(eng) != token


@pytest.mark.parametrize("change,word", [
    (lambda e: e.real.state.update(latch=True), "Stop is not confirmed"),
    (lambda e: e.real.state.update(phase="checking"), "in use"),
    (lambda e: e.services.update(camera={"state": "off"}), "Load models"),
    (lambda e: setattr(e, "age", None), "Jetson"), (lambda e: setattr(e, "age", 9.), "Jetson"),
    (lambda e: setattr(e, "busy", True), "previous job"), (lambda e: e.jobs.put(("planner", None)), "previous job"),
    (lambda e: setattr(e, "weight", NS(recovery={"x": 1})), "may still be held"),
    (lambda e: setattr(e.robot, "state", "starting"), "starting or stopping"),
    (lambda e: setattr(e.robot, "state", "stopping"), "starting or stopping"),
    (lambda e: setattr(e, "job", "A robot job is running (x). End it first."), "robot job"),
])
def test_setup_refuses_to_start_and_says_why(studio, change, word):
    eng = studio()
    change(eng)
    code, r = eng.ask("/api/desk/start", {"confirm": OK})
    assert code == 409 and word in r["error"] and not view(eng)["active"]


@pytest.mark.parametrize("change,word", [
    (lambda e: e.services.update(camera={"state": "error"}), "Load models"),
    (lambda e: setattr(e, "age", 9.), "Jetson"),
    (lambda e: e.real.state.update(latch=True), "Stop is not confirmed"),
    (lambda e: setattr(e, "job", "A robot job is running (x). End it first."), "robot job"),
])
def test_setup_ends_when_a_condition_is_lost(studio, change, word):
    eng = studio()
    begin(eng)
    change(eng)
    until(lambda: not eng.desk.active())
    until(lambda: word in (view(eng)["error"] or ""))


# ------------------------------------------------------------------ nothing overlaps

STARTS = [("/api/run", {"prompt": "remote", "source": "live"}), ("/api/real/start", {"mode": "air", "confirm": SAFE}),
          ("/api/real/start", {"mode": "lower", "confirm": SAFE}), ("/api/real/start", {"mode": "weigh", "confirm": SAFE}),
          ("/api/robot/start", {"confirm": SAFE}), ("/api/release", {}), ("/api/start", {}),
          ("/api/desk/start", {"confirm": OK})]


@pytest.mark.parametrize("path,body", STARTS)
def test_nothing_starts_during_a_setup(studio, path, body):
    eng = studio()
    begin(eng)
    code, r = eng.ask(path, body)
    assert code == 409 and "setup" in r["error"]
    assert eng.jobs.empty() and not eng.robot.started and not eng.real.active() and eng.desk.active()


@pytest.mark.parametrize("path,body", [STARTS[0], STARTS[2], STARTS[7]])
def test_simultaneous_starts_let_exactly_one_through(studio, path, body):
    for _ in range(8):
        eng = studio()
        slow = eng.robot.status
        eng.robot.status = lambda *a: (time.sleep(.01), slow())[1]       # widen the gap between check and start
        go, codes = threading.Barrier(4), []

        def press(p, b):
            go.wait()
            codes.append(eng.ask(p, b)[0])
        ts = [threading.Thread(target=press, args=x) for x in ((path, body), ("/api/desk/start", {"confirm": OK})) * 2]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert sorted(codes) == [200, 409, 409, 409]
        assert eng.desk.active() + (not eng.jobs.empty()) == 1


def test_old_repeated_and_foreign_presses_are_refused(studio):
    eng = studio()
    token = begin(eng)
    first = view(eng)
    ask = lambda **k: eng.ask("/api/desk/capture", {"token": token, "stage": first["stage"], "height_mm": 946, **k})
    for bad in (dict(token="x"), dict(token=None), dict(token="é"), dict(stage="old"), dict(stage=None), dict(height_mm=846),
                dict(height_mm=True), dict(height_mm="946")):
        assert ask(**bad)[0] == 409, bad
    assert eng.desk.session.calls == []
    codes = []
    ts = [threading.Thread(target=lambda: codes.append(ask()[0])) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(codes) == [200] + [409] * 5
    until(lambda: eng.desk.session.calls == [946])
    eng.desk.session.answer.set()
    until(lambda: not eng.desk.pending)
    code, r = ask()                                               # the page still shows the first step
    assert code == 409 and "out of date" in r["error"]


def test_late_camera_result_cannot_reach_a_new_setup(studio):
    eng = studio()
    old_token = begin(eng)
    old = eng.desk.session
    measure(eng, old_token, 946, answer=False)
    until(lambda: old.state == "capturing")
    assert eng.ask("/api/desk/cancel")[1]["cancelled"] is True
    token = begin(eng)
    before = view(eng)
    old.answer.set()
    time.sleep(.1)
    after = view(eng)
    assert after["stage"] == before["stage"] and after["step"] == 1 and after["state"] == "waiting"
    assert eng.ask("/api/desk/capture", {"token": old_token, "stage": after["stage"], "height_mm": 946})[0] == 409
    assert measure(eng, token, 946)[0] == 200


# ------------------------------------------------------------------ Stop

def test_stop_and_cancel_work_during_a_measurement(studio):
    for path in ("/api/real/stop", "/api/desk/cancel"):
        eng = studio()
        token = begin(eng)
        measure(eng, token, 946, answer=False)
        t = time.time()
        code, r = eng.ask(path)
        assert code == 200 and r["ok"] and time.time() - t < 1
        v = view(eng)
        assert v["state"] == "cancelled" and v["saved"]["state"] == "missing"
        if path.endswith("stop"):
            assert "Desk setup cancelled" in r["message"] and "STOP ARM" in v["error"]


def test_stop_is_not_held_up_by_a_start_and_wins_over_it(studio):
    eng = studio()
    looking, go_on = threading.Event(), threading.Event()

    def slow(*_):
        looking.set()
        go_on.wait(5)
        return {"state": "off"}
    eng.robot.status = slow
    out = []
    t = threading.Thread(target=lambda: out.append(eng.ask("/api/desk/start", {"confirm": OK})))
    t.start()
    assert looking.wait(5)
    at = time.time()
    assert eng.ask("/api/real/stop")[0] == 200 and eng.ask("/api/state", method="GET")[0] == 200
    assert time.time() - at < 1
    go_on.set()
    t.join(5)
    assert out[0][0] == 409 and "Stopped before" in out[0][1]["error"] and not eng.desk.active()


def test_a_broken_desk_part_never_blocks_the_arm_stop(studio, monkeypatch):
    eng = studio()
    calls = []
    eng.real.stop = lambda *a: calls.append(1) or {"ok": True, "confirmed": True, "message": "Stopped"}
    monkeypatch.setattr(threading, "excepthook", lambda *a: None)
    with monkeypatch.context() as m:
        m.setattr(eng.desk, "cancel", lambda *a: (_ for _ in ()).throw(OSError("disk")))
        answer = eng.ask("/api/real/stop")
    assert answer == (200, {"ok": True, "confirmed": True, "message": "Stopped"}) and calls == [1]


def test_setup_never_clears_an_unconfirmed_stop(studio):
    eng = studio()
    eng.real._set_latch("a real doubt")
    again = studio()
    assert again.real.state["latch"]
    assert again.ask("/api/desk/start", {"confirm": OK})[0] == 409
    assert again.real.state["latch"] and again.real._latch_file().exists()


def test_stopping_the_robot_software_ends_the_setup(studio):
    eng = studio()
    begin(eng)
    assert eng.ask("/api/robot/stop", {"confirm": {}})[0] == 409 and eng.desk.active()
    assert eng.ask("/api/robot/stop", {"confirm": {"held": True}})[0] == 200 and not eng.desk.active()


# ------------------------------------------------------------------ the saved setup in use

def test_air_check_needs_the_saved_setup_and_other_modes_do_not(studio):
    eng = studio()
    code, r = eng.ask("/api/real/start", {"mode": "air", "confirm": SAFE})
    assert code == 409 and "Initialize desk" in r["error"] and eng.jobs.empty()
    assert eng.ask("/api/real/start", {"mode": "lower", "confirm": SAFE})[0] == 200        # lowering an arm is never held up
    eng = studio()
    FakeSession.store["p"] = dict(created_ns=1, normal_display_mm=946., low_display_mm=846.,
                                  normal={"table_mm": {"median": 247.}}, low={"table_mm": {"median": 147.}})
    assert eng.ask("/api/real/start", {"mode": "air", "confirm": SAFE})[0] == 200
    assert eng.jobs.get_nowait() == ("real", "air")
    assert pickup_guard.refusal()                                 # the saved setup unlocks nothing
    assert not eng.real.state["latch"]


def test_engine_checks_the_saved_setup_again(monkeypatch):
    ran = []
    eng = object.__new__(engine.Engine)
    eng.services = {"camera": {"state": "ready"}}
    eng.real = NS(checks=rows, run=ran.append, state={"phase": "checking"}, fail=lambda m: None, set=lambda **k: None,
                  stopped=False)
    eng.log = lambda *a: None
    for active, why in ((True, None), (False, "not initialised")):
        eng.desk = NS(active=lambda: active, require=lambda: why)
        try:
            eng._real("air")
        except Exception:  # noqa: BLE001
            pass
        assert ran == []
    eng.desk = NS(active=lambda: False, require=lambda: None)
    eng._real("air")
    assert ran == ["air"]


def _summary(top, radius=.5):
    return {k: dict(median=top, radius=radius, span=1.) for k in ("table_mm", "local_mm")}


def test_live_desk_must_also_match_the_saved_setup():
    obs.matches_saved(_summary(248.), _summary(247.), "normal")
    for live in (_summary(252.), _summary(242.), _summary(float("nan")), _summary(250., 2.)):
        with pytest.raises(GuardError, match="Reinitialize desk"):
            obs.matches_saved(live, _summary(247.), "normal")


# ------------------------------------------------------------------ with the real camera backend

@pytest.fixture
def cam(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("desk_camera_fake", ROOT / "tests/test_desk_session.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    c = m.Camera(Path(os.environ["OPENARM_STUDIO_LIVE"]))
    c.CONTROLS = m.CONTROLS
    monkeypatch.setattr(verify_desk, "time", NS(**{k: getattr(time, k) for k in ("time_ns", "monotonic", "time", "strftime", "localtime")},
                                                sleep=c.publish))
    monkeypatch.setattr(verify_desk, "controls", lambda: dict(c.controls))
    return c


def test_real_backend_from_button_to_air_worker(studio, cam, monkeypatch):
    eng = studio(DeskSession)
    token = begin(eng)
    for h in (946, 846, 946):
        cam.display = float(h)
        cam.alive()
        v = view(eng)
        assert v["next_height_mm"] == h, v
        assert not (cam.live / "want_depth").exists() or h != 946 or v["step"] == 4
        assert eng.ask("/api/desk/capture", {"token": token, "stage": v["stage"], "height_mm": h})[0] == 200
        until(lambda: not eng.desk.pending, 30)
        assert (cam.live / "want_depth").exists()                 # depth is asked for without the 3D view
    v = view(eng)
    assert v["state"] == "verified" and v["saved"]["state"] == "valid", v
    assert v["saved"]["normal_table_mm"] == pytest.approx(247, abs=.5)
    assert v["saved"]["low_table_mm"] == pytest.approx(147, abs=.5)

    for f in cam.live.iterdir():                                  # restart with the camera files gone
        f.unlink()
    again = studio(DeskSession)
    assert view(again)["saved"]["state"] == "valid" and again.desk.require() is None

    expected = cam.expected
    profile = worker.saved_desk(expected)
    assert profile["live_clearance"] is False and profile["releases_interlocks"] is False
    cam.controls["gain"] += 1                                     # camera settings changed since
    with pytest.raises(GuardError, match="settings changed.*Initialize desk"):
        worker.saved_desk(expected)
    cam.controls["gain"] -= 1

    for wrong in (ValueError("fixed exposure"), subprocess.TimeoutExpired("ssh", 6), OSError("no ssh")):
        with monkeypatch.context() as m:                          # camera settings unreadable: refused, in plain words
            m.setattr(worker.verify_desk, "controls", mock.Mock(side_effect=wrong))
            with pytest.raises(GuardError, match="settings cannot be checked"):
                worker.saved_desk(expected)

    path = again.desk.session.root / "profile.json"               # calibration changed since
    good = path.read_text()
    current = DeskSession._expected
    monkeypatch.setattr(DeskSession, "_expected", staticmethod(lambda: replace(expected, model_sha256="0" * 64)))
    why = again.desk.require()
    assert "cannot be used" in why and "Reinitialize desk" in why and view(again)["saved"]["state"] == "invalid"
    assert again.ask("/api/real/start", {"mode": "air", "confirm": SAFE})[0] == 409
    monkeypatch.setattr(DeskSession, "_expected", staticmethod(current))
    assert path.read_text() == good
    path.write_text(good[:-40])                                   # damaged file
    assert again.desk.saved(fresh=True)["state"] == "invalid"
    path.unlink()
    assert again.desk.saved(fresh=True)["state"] == "missing"
    with pytest.raises(GuardError, match="Initialize desk"):
        with monkeypatch.context() as m:                          # a missing setup is refused without the camera
            m.setattr(worker.verify_desk, "controls", mock.Mock(side_effect=AssertionError("camera asked")))
            worker.saved_desk(expected)


# ------------------------------------------------------------------ the page

def test_page_has_every_part_and_hides_heights_until_confirmed():
    html = (ROOT / "studio/static/index.html").read_text()
    js = (ROOT / "studio/static/desk.js").read_text()
    for i in set(re.findall(r"\$\('([A-Za-z]\w*)'\)", js)):
        assert f'id="{i}"' in html, i
    assert set(re.findall(r'data-d="(\w+)"', html)) == set(desk.CONFIRM)
    box = html[html.index('<dialog id="desk"'):html.index('<dialog id="rp"')]
    assert re.search(r'id="dkSteps"[^>]*hidden', box) and "946" not in box and "846" not in box
    assert "$('dkSteps').hidden = !on" in js
    assert re.search(r'id="dkRun"[^>]*hidden', box) and "STOP ARM" in box and "Cancel setup" in box
    assert "type=\"number\"" not in box                           # nothing to type in
    assert "$('stop').click()" in js and "S?.desk?.active" in (ROOT / "studio/static/app.js").read_text()


def test_desk_code_has_no_way_to_move_anything():
    for name in ("desk.py", "desk_session.py"):
        text = (ROOT / "studio" / name).read_text()
        assert not re.search(r"rclpy|openarm_can|control_msgs|trajectory_msgs|subprocess|_clear_latch|note_robot_off|PICKUP", text), name
