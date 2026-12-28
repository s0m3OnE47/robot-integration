"""Studio weight panel: demo API, session preparation and the supervised weigh mode.

No arm, CAN or ROS. Every run below uses the demo simulator or a stand-in script.
"""
from __future__ import annotations

from dataclasses import asdict
from http.server import ThreadingHTTPServer
import http.client
import json
import queue
import sys
import threading
import time

import pytest

from pipeline.weight_sim import Arm
from studio import app, real_pick
from studio.weight import Weights

YES = {"clear": True, "beside": True, "power": True}
HELPER = """
import json, sys
ready = ["/left_joint_trajectory_controller/follow_joint_trajectory"]
print(json.dumps({"ready": ready}), flush=True)
for l in sys.stdin:
    if l.strip() == "stop": print(json.dumps({"answered": ready, "cancelled": 1, "ms": 1}), flush=True)
"""


def fake_command(script):
    """Stop helper and weighing script as local stand-ins; nothing real is started."""
    return lambda args: [sys.executable, "-c", HELPER if "stop_helper" in args[0] else script]


class FakeReal:
    def __init__(self):
        self.flag = False
        self.state = {"phase": "idle", "mode": None, "raised": False, "name": None, "lines": []}
        self.calls, self.weigh_result, self.ok, self.side = [], None, True, None

    def active(self):
        return self.flag

    def run(self, mode, args=None):
        self.calls.append((mode, list(args or [])))
        if self.side:
            self.side()
        return self.ok


class FakeRobot:
    def __init__(self, state="off"):
        self.state = state

    def status(self, *a):
        return {"state": self.state}


@pytest.fixture()
def demo(tmp_path):
    class Eng:
        pass
    eng = Eng()
    eng.real, eng.robot, eng.run = FakeReal(), FakeRobot(), {}
    eng.busy, eng.jobs = False, queue.Queue()
    eng.weight = Weights(eng, demo=True, root=tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(eng))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def ask(method, path, body=None, raw=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        data = raw if raw is not None else None if body is None else json.dumps(body)
        c.request(method, path, data, {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        return r.status, json.loads(r.read())

    yield ask, eng
    srv.shutdown()
    srv.server_close()


def test_demo_weight_api_never_reaches_the_arm(demo):
    ask, eng = demo
    code, v = ask("GET", "/api/weight")
    assert code == 200 and v["demo"] and v["scene"] == "ok" and v["reading"]["state"] == "ok"
    assert v["reading"]["grams"] and v["reading"]["plus_minus_g"] > 0 and len(v["reading"]["motors"]) == 7
    for path, body in (("/api/run", {"prompt": "mouse", "source": "live"}),
                       ("/api/real/start", {"mode": "weigh", "step": "empty", "confirm": YES}),
                       ("/api/robot/start", {"confirm": YES})):
        assert ask("POST", path, body)[0] == 403, path
    assert eng.real.calls == [] and eng.jobs.empty()
    assert ask("POST", "/api/weight", raw="not json")[0] == 400
    assert ask("POST", "/api/weight", raw="[1, 2]")[0] == 400
    assert ask("POST", "/api/weight", {"action": "drop table"})[0] == 400
    assert ask("POST", "/api/weight", {"action": "empty"}, Origin="http://evil.test")[0] == 403
    assert ask("GET", "/api/weight", Host="evil.test")[0] == 403
    assert ask("GET", "/api/weight")[1]["empty"] is False
    assert ask("POST", "/api/weight", {"action": "weigh", "name": "mouse", "grams": 100})[0] == 400  # no empty reading yet
    assert ask("POST", "/api/weight", {"action": "empty"})[1] == {"ok": True}
    assert ask("POST", "/api/weight", {"action": "weigh", "name": "mouse", "grams": 0})[0] == 400
    assert ask("POST", "/api/weight", {"action": "weigh", "name": "mouse", "grams": 100})[0] == 200
    v = ask("GET", "/api/weight")[1]
    assert v["reading"]["calibrated"] is False and v["cal"]["pending"]["name"] == "mouse"
    assert v["last"]["grams"] == v["reading"]["grams"] and v["last"]["precise"]


def test_demo_calibration_flow_and_states(demo):
    ask, _ = demo
    W = lambda body: ask("POST", "/api/weight", body)
    assert W({"action": "empty"})[0] == 200
    for name, sim, scale in (("mouse", 100, 100), ("mug", 520, 512), ("remote control", 250, 256)):
        assert W({"action": "weigh", "name": name, "grams": sim})[0] == 200
        got = ask("GET", "/api/weight")[1]
        p = got["cal"]["pending"]
        assert p and p["name"] == name and got["last"]["precise"] and got["last"]["referenced"]
        assert W({"action": "enter", "id": "stale", "grams": scale})[0] == 400
        for bad in (0, -1, 6001, None, "100"):
            assert W({"action": "enter", "id": p["id"], "grams": bad})[0] == 400
        # a second object cannot replace the locked reading, and edits wait until it is entered
        assert "locked object" in W({"action": "weigh", "name": "other", "grams": 200})[1]["error"]
        assert W({"action": "apply"})[0] == 400
        assert W({"action": "enter", "id": p["id"], "grams": scale})[0] == 200
    v = ask("GET", "/api/weight")[1]["cal"]
    assert len(v["pairs"]) == 3 and "all" in v["proposed"] and "level" not in v["proposed"]
    assert set(v["proposed"]["all"]["holdout"]) == {p["id"] for p in v["pairs"]}
    rev = v["revision"]
    assert W({"action": "apply", "revision": rev - 1})[0] == 400
    assert W({"action": "apply", "revision": rev})[0] == 200
    v = ask("GET", "/api/weight")[1]
    assert v["cal"]["active"]["all"]["gain"] == pytest.approx(v["cal"]["proposed"]["all"]["gain"])
    assert v["reading"]["calibrated"] is True and v["scene"] == "weighed"
    # the last weighed object is shown again after applying, now calibrated
    assert v["reading"]["state"] == "ok" and v["reading"]["outside_range"] is False
    # a heavier object outside the fitted range is flagged
    assert W({"action": "weigh", "name": "toolbox", "grams": 750})[0] == 200
    p = ask("GET", "/api/weight")[1]["cal"]["pending"]
    assert W({"action": "discard", "id": p["id"]})[0] == 200
    assert W({"action": "weigh", "name": "toolbox", "grams": 750})[0] == 200
    v = ask("GET", "/api/weight")[1]["cal"]["pending"]
    assert v["raw_g"] > 640
    # an empty hand is not outside the calibration range
    assert W({"action": "scene", "scene": "empty"})[0] == 200
    r = ask("GET", "/api/weight")[1]["reading"]
    assert r["state"] == "empty" and r["calibrated"] is True and r["outside_range"] is False
    assert W({"action": "scene", "scene": "weighed"})[0] == 200
    r = ask("GET", "/api/weight")[1]["reading"]
    assert r["state"] == "heavy" and r["calibrated"] is True and r["outside_range"] is True
    # five objects give a per-pose fit for the pose that has enough examples
    assert W({"action": "discard", "id": ask("GET", "/api/weight")[1]["cal"]["pending"]["id"]})[0] == 200
    for name, sim, scale in (("book", 400, 402), ("bottle", 650, 640)):
        assert W({"action": "weigh", "name": name, "grams": sim})[0] == 200
        assert W({"action": "enter", "id": ask("GET", "/api/weight")[1]["cal"]["pending"]["id"], "grams": scale})[0] == 200
    v = ask("GET", "/api/weight")[1]["cal"]
    assert len(v["pairs"]) == 5 and "level" in v["proposed"] and "all" in v["proposed"]
    assert W({"action": "apply", "revision": v["revision"]})[0] == 200
    # undo restores the previous calibration, then removing a pair turns calibration off
    v = ask("GET", "/api/weight")[1]["cal"]
    assert W({"action": "undo", "revision": v["revision"]})[0] == 200
    v = ask("GET", "/api/weight")[1]
    assert len(v["cal"]["pairs"]) == 5 and "level" not in v["cal"]["active"]
    assert v["reading"]["calibrated"] is True
    victim = v["cal"]["pairs"][0]["id"]
    assert W({"action": "remove", "revision": v["cal"]["revision"], "id": victim})[0] == 200
    v = ask("GET", "/api/weight")[1]
    assert len(v["cal"]["pairs"]) == 4 and v["cal"]["active"] == {} and v["reading"]["calibrated"] is False
    assert victim not in {p["id"] for p in v["cal"]["pairs"]}


@pytest.mark.parametrize("scene,state,shown", [
    ("too light to weigh", "too light to weigh", True), ("heavy", "heavy", True),
    ("too heavy", "too heavy", True), ("slipping", "unreliable", False), ("moving", "unreliable", False),
    ("warm", "unreliable", False), ("frozen", "unreliable", False), ("disagree", "unreliable", False),
    ("robot off", "robot off", False), ("no reading", "no reading", False), ("old reading", "old reading", False),
])
def test_every_simulated_state_is_explicit(demo, scene, state, shown):
    ask, _ = demo
    assert ask("POST", "/api/weight", {"action": "scene", "scene": scene})[0] == 200
    r = ask("GET", "/api/weight")[1]["reading"]
    assert r["state"] == state and r["reason"]
    assert (r["grams"] is not None) == shown
    if shown:
        assert r["plus_minus_g"] > 0
    else:
        assert r["grams"] is None and r["motors"] == []
    assert ask("POST", "/api/weight", {"action": "scene", "scene": "nonsense"})[0] == 400


class SessionEng:
    def __init__(self, tmp_path):
        self.real, self.robot, self.run = FakeReal(), FakeRobot("on"), {}
        self.busy = False
        self.weight = Weights(self, demo=False, root=tmp_path)


def test_prepare_refuses_until_prerequisites_hold(tmp_path, monkeypatch):
    monkeypatch.setattr("studio.weight.permitted", lambda: True)
    eng = SessionEng(tmp_path)
    w = eng.weight
    with pytest.raises(ValueError, match="Choose a weighing step"):
        w.prepare("dance", "mouse")
    eng.robot.state = "off"
    with pytest.raises(ValueError, match="Start the robot separately"):
        w.prepare("empty", "")
    eng.robot.state = "on"
    with pytest.raises(ValueError, match="Take an empty reading first"):
        w.prepare("hand", "mouse")
    w.empty = {"level": (), "down": ()}
    with pytest.raises(ValueError, match="No weighing to unload"):
        w.prepare("release", "")
    w.empty = None
    assert not eng.real.calls
    # empty needs no object name; "ignored" is not used anywhere
    assert w.prepare("empty", "") == "empty"
    cfg = json.loads((w.session / "request.json").read_text())
    assert cfg == {"mode": "empty", "name": "empty", "fit": {}}
    w.request, w.empty = None, {"level": (), "down": ()}
    for bad in ("-bad", "mouse; id", "x" * 81, None, "🐭"):
        with pytest.raises(ValueError, match="object name"):
            w.prepare("hand", bad)


def test_session_runs_empty_then_weighs_and_guards_the_reading(tmp_path, monkeypatch):
    monkeypatch.setattr("studio.weight.permitted", lambda: True)
    monkeypatch.setattr("studio.weight.refusal", lambda arm="left": None)
    eng = SessionEng(tmp_path)
    w = eng.weight
    sim = Arm("left")
    assert w.prepare("empty", "") == "empty"
    def empty_side():
        raw = {k: [asdict(r) for r in rows] for k, rows in sim.empty.items()}
        (w.session / "empty.json").write_text(json.dumps(raw, default=lambda a: a.tolist()))
    eng.real.side = empty_side
    w.run()
    assert w.empty and set(w.empty) == {"level", "down"} and not w.can_release and w.request is None
    assert eng.real.calls[-1][0] == "weigh" and eng.real.calls[-1][1][:2] == ["scripts/weigh_object.py", "empty"]

    assert w.prepare("hand", "  USB-C   mouse ") == "USB-C mouse"
    cfg = json.loads((w.session / "request.json").read_text())
    assert cfg["mode"] == "hand" and cfg["fit"] == {}
    assert eng.real.active() is False
    def weigh_side():
        eng.real.weigh_result = sim.weigh("level", 250)
    eng.real.side = weigh_side
    w.run()
    assert eng.real.calls[-1][1][:2] == ["scripts/weigh_object.py", "hand"]
    assert w.can_release and w.last["name"] == "USB-C mouse" and w.last["grams"] == w.cal.pending["grams"]
    assert w.cal.pending and w.cal.pending["raw_g"] and w.last["precise"] and w.last["referenced"]
    with pytest.raises(ValueError, match="locked scale reading"):
        w.prepare("hand", "another thing")
    with pytest.raises(ValueError, match="locked scale reading"):
        w.prepare("empty", "")
    assert w.prepare("release", "") == "release"
    w.run()
    assert not w.can_release and w.request is None

    # no result from the script: nothing is recorded and the session is released
    w.change({"action": "discard", "id": w.cal.pending["id"]})
    assert w.prepare("hand", "mouse") == "mouse"
    eng.real.side, eng.real.weigh_result = None, None
    with pytest.raises(ValueError, match="no weight reading"):
        w.run()
    assert w.request is None and w.can_release is False
    # a failed run leaves no request behind
    eng.real.ok = False
    assert w.prepare("hand", "mouse") == "mouse"
    w.run()
    assert w.request is None and not w.can_release


def test_live_view_shows_off_and_offline_without_motor_input(tmp_path, monkeypatch):
    eng = SessionEng(tmp_path)
    w = eng.weight
    monkeypatch.setenv("OPENARM_WEIGHING_APPROVED", "1")
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    w.empty = {"level": (), "down": ()}
    r = w.view()["reading"]
    assert r["state"] == "no reading" and "Offline" in r["reason"] and r["grams"] is None
    eng.robot.state = "off"
    r = w.view()["reading"]
    assert r["state"] == "robot off" and r["grams"] is None
    assert w.empty is None                       # an empty reading belongs to one powered session
    assert w.view()["enabled"] is False and w.view()["pickup_locked"] is True


def test_weighing_is_refused_without_approval(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENARM_WEIGHING_APPROVED", raising=False)
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    eng = SessionEng(tmp_path)
    w = eng.weight
    with pytest.raises(ValueError, match="disabled"):
        w.prepare("empty", "")
    monkeypatch.setenv("OPENARM_WEIGHING_APPROVED", "1")
    with pytest.raises(ValueError, match="disabled"):
        w.prepare("empty", "")
    from scripts.weigh_object import permitted
    assert not permitted()                       # NO_MOTION still set
    monkeypatch.delenv("OPENARM_NO_MOTION")
    assert permitted()
    monkeypatch.delenv("OPENARM_WEIGHING_APPROVED")
    assert not permitted()
    # RealPick checks the same permission before it starts any helper or script
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    monkeypatch.setenv("OPENARM_WEIGHING_APPROVED", "1")
    started = []
    def command(args):
        started.append(list(args))
        return fake_command("raise SystemExit(4)")(args)
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [], command=command)
    rp.accept("weigh", "empty")
    assert rp.run("weigh", ["scripts/weigh_object.py", "empty", "--session", str(w.session)]) is False
    assert rp.state["phase"] == "failed" and "disabled" in rp.state["message"] and started == []
    # with approval and motion allowed, the same check lets the helper start
    monkeypatch.delenv("OPENARM_NO_MOTION")
    rp2 = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [], command=command)
    rp2.accept("weigh", "empty")
    assert rp2.run("weigh", ["scripts/weigh_object.py", "empty", "--session", str(w.session)]) is False
    assert "disabled" not in rp2.state["message"] and started[0] == ["studio/stop_helper.py"]
    assert started[1][:2] == ["scripts/weigh_object.py", "empty"]
    rp.stop(); rp2.stop()


def test_pickup_weighing_requires_a_verified_full_pickup(tmp_path, monkeypatch):
    monkeypatch.setattr("studio.weight.permitted", lambda: True)
    monkeypatch.setattr("studio.weight.refusal", lambda arm="left": None)
    eng = SessionEng(tmp_path)
    w = eng.weight
    w.empty = {"level": (), "down": ()}
    base = dict(source="live", prompt="mouse.", finished=time.time(),
                stages={"plan": {"status": "done"}}, held_geometry={"size_m": [.1, .04, .03], "centre_tcp_m": [0, 0, .02]})
    cases = [
        (dict(mode="approach", phase="done", raised=True, name="mouse"), base, "verified pickup"),
        (dict(mode="full", phase="done", raised=False, name="mouse"), base, "verified pickup"),
        (dict(mode="full", phase="done", raised=True, name="cup"), base, "verified pickup"),
        (dict(mode="full", phase="done", raised=True, name="mouse"), {**base, "prompt": "remote control."}, "verified pickup"),
        (dict(mode="full", phase="done", raised=True, name="mouse"), {**base, "held_geometry": None}, "verified pickup"),
        (dict(mode="full", phase="done", raised=True, name="mouse"), base, None),
    ]
    for state, run, error in cases:
        eng.real.state, eng.run = state, run
        if error:
            with pytest.raises(ValueError, match=error):
                w.prepare("pickup", "mouse")
        else:
            assert w.prepare("pickup", "mouse") == "mouse"
            cfg = json.loads((w.session / "request.json").read_text())
            assert cfg["geometry"] == base["held_geometry"] and cfg["mode"] == "pickup"
            w.request = None
    monkeypatch.setattr("studio.weight.refusal", lambda arm="left": "Left pickup is locked")
    with pytest.raises(ValueError, match="locked"):
        w.prepare("pickup", "mouse")


SCRIPT = """
import sys
print("Arm stays still. Type GO and press Enter.", flush=True)
if sys.stdin.readline().strip() != "GO": sys.exit(4)
print('WEIGH_RESULT {"state": "ok", "grams": 250, "plus_minus_g": 55, "precise": true, "referenced": true}', flush=True)
print("RESULT: Two directions averaged. The arm stays raised and keeps its grip.", flush=True)
"""


def test_real_pick_weigh_mode_asks_plain_go_and_captures_result(monkeypatch):
    monkeypatch.setenv("OPENARM_WEIGHING_APPROVED", "1")
    monkeypatch.delenv("OPENARM_NO_MOTION", raising=False)
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [], command=fake_command(SCRIPT))
    # only hardware rows: no dry run and no pickup lock for a weigh step
    rows = [{"ok": True, "auto": False, "text": "arm", "fix": ""}]
    rp.checks = lambda: rows
    assert len(rp.requirements({}, "weigh")) == 1
    assert rp.refusal("weigh", YES, {}) is None
    rows[:] = [{"ok": False, "auto": True, "text": "arm", "fix": "x"}]
    rp._hw = (0.0, [])
    assert rp.refusal("weigh", YES, {}) == real_pick.NOT_HELD
    rows[:] = [{"ok": True, "auto": False, "text": "arm", "fix": ""}]
    rp._hw = (0.0, [])
    rp.accept("weigh", "mouse")
    t = threading.Thread(target=rp.run, args=("weigh", ["scripts/weigh_object.py", "hand", "--session", "s"]))
    t.start()
    deadline = time.time() + 8
    while rp.state["phase"] != "waiting_go" and time.time() < deadline:
        time.sleep(.02)
    assert rp.state["phase"] == "waiting_go" and "Press GO" in rp.state["message"]
    assert rp.go(25) is None                                  # the grip slider must not be sent
    t.join(8)
    assert rp.state["phase"] == "done" and rp.weigh_result["grams"] == 250
    assert rp.state["message"].startswith("RESULT: Two directions")
    assert not any("WEIGH_RESULT" in x for x in rp.state["lines"])   # raw JSON stays out of the log pane

    monkeypatch.delenv("OPENARM_WEIGHING_APPROVED")
    started = []
    def command(args):
        started.append(list(args))
        return fake_command("raise SystemExit(4)")(args)
    rp2 = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [], command=command)
    rp2.accept("weigh", "mouse")
    assert rp2.run("weigh", ["scripts/weigh_object.py", "hand", "--session", "s"]) is False
    assert rp2.state["phase"] == "failed" and "disabled" in rp2.state["message"]
    assert started == []                                     # no helper and no script were started


def test_weight_page_assets_are_wired():
    root = app.STATIC
    html = (root / "index.html").read_text()
    js = (root / "weight.js").read_text()
    css = (root / "weight.css").read_text()
    for needle in ('href="weight.css"', 'src="weight.js"', 'id="weight"', 'id="weightOpen"'):
        assert needle in html, needle
    assert js.count("${") > 5 and "getElementById" in js and "innerHTML" in js
    # every id the weight script reads exists either in the page or in the dialog template it writes
    import re
    ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html + js))
    used = set(re.findall(r"(?:\$|getElementById)\('([A-Za-z0-9_-]+)'\)", js))
    assert used <= ids, sorted(used - ids)
    assert "demoStates" in js and "wScene" in js and "wTableNote" in js
    assert "#weight.light" in css and "#weight::backdrop" in css
    # the API only binds this computer
    assert '127.0.0.1' in (root.parent / "app.py").read_text()
