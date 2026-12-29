"""Lower after a Stop: the way down is planned from the live joints, with the desk low. Stand-ins only, no robot."""
from __future__ import annotations

import json
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from pipeline import air_observation as obs, air_path as air, air_return as down, air_visibility, arm_release, pickup_guard, unfold
from pipeline.table_guard import GuardError, StaticScene
from scripts import lower_in_air, observe_in_air as worker
from studio import app, engine, real_pick
from tests.test_air_faults import EXP, ZERO, shape  # noqa: F401 - shape is a fixture
from tests.test_air_observation import START, YES, StandIn, confirmed, corrected, path, saved  # noqa: F401 - fixtures
from tests.test_studio import until
from tests.test_tape_first import _chrome, answer, stage, studio  # noqa: F401 - studio is a fixture

MODEL = unfold.arm_model()
HANG = unfold.fold_goal(MODEL)
CONFIRM = {"go": True, "left_hand_clear": True}


def stopped_at(held, times=1):
    """The controller then holds where the arm was measured, so its own weight pulls it down once more."""
    for _ in range(times):
        held = unfold.settled(MODEL, held)
    return replace(START, held=held, left=unfold.settled(MODEL, held))


class Down(StandIn):
    def __init__(self, posture, **kw):
        self.go = kw.pop("go", CONFIRM)
        super().__init__(**kw)
        self.here, self.up = posture, 0

    def raised(self):
        self.up += 1

    def ask(self, stage, text, details):
        assert stage == "lower" and "desk staying low" in text and "One GO" in text
        assert self.low_desk is not None and details["legs"] and all(r["room_mm"] for r in details["legs"].values())
        self.visit(stage)
        return self.go


@pytest.fixture
def seen(monkeypatch):
    """The camera view of a way has its own test. The rest of the planning is real."""
    calls = []
    monkeypatch.setattr(air_visibility, "View", lambda *a: None)
    monkeypatch.setattr(air_visibility, "check_way", lambda view, posture, legs, **kw: calls.append(legs) or {"poses": 1})
    return calls


@pytest.fixture
def mid(path):
    return stopped_at(path[3].q[len(path[3].q)//2])


def refused(fake, match):
    with pytest.raises(GuardError, match=match) as e:
        down.bring_down(fake)
    assert fake.data["result"] == "incomplete" and not any(x.startswith("leg_") for x in fake.events)
    return str(e.value)


# ---------------------------------------------------------------- the way down

@corrected
@pytest.mark.parametrize("leg, part", [(i, p) for i in range(5) for p in (.25, .5, 1.)])
def test_every_part_of_the_route_has_a_checked_way_to_hanging(path, seen, leg, part):
    q = path[leg].q
    fake = Down(stopped_at(q[int(part*(len(q)-1))]))
    out = down.bring_down(fake)
    if leg == 0 and out["result"] == "already_hanging":
        return
    assert out["result"] == "hanging" and np.array_equal(fake.here.held, HANG)
    assert out["completed"][-1] == "return_down" and out["completed"] == [n for _, n in down.STOPS][-len(out["completed"]):]
    assert fake.events.count("lower") == 1 and fake.events[:2] == ["camera1", "lower"] and "camera2" in fake.events
    rooms = [v for r in out["plan"]["legs"].values() for v in r["room_mm"].values()]
    assert min(rooms) >= 40 and out["plan"]["speed"] == air.SPEED and out["plan"]["paired_states"] > 100
    assert seen and np.array_equal(seen[-1][0].q[0], out["start"]["held"]) and pickup_guard.refusal()


@corrected
def test_the_way_starts_where_the_arm_is_and_not_at_the_last_command(mid, seen):
    moved = mid.held + np.array([.05, -.03, .02, .03, 0, .02, 0])            # carried by hand, the motors hold there now
    fake = Down(replace(mid, held=moved, left=unfold.settled(MODEL, moved)))
    out = down.bring_down(fake)
    assert out["result"] == "hanging" and np.array_equal(seen[-1][0].q[0], moved)


@corrected
@pytest.mark.parametrize("event", ["camera1", "lower", "camera2", *["leg_"+n for _, n in down.STOPS[1:]]])
def test_a_second_stop_moves_nothing_more_and_can_be_tried_again(mid, seen, event):
    first = Down(mid, stop=event)
    with pytest.raises(GuardError, match="Stopped"):
        down.bring_down(first)
    assert first.events[-1] == event and first.data["result"] == "incomplete"
    again = stopped_at(first.here.held)
    out = down.bring_down(Down(again))
    assert out["result"] in ("hanging", "already_hanging") and out["hanging"]


@corrected
def test_an_arm_that_sank_too_near_the_desk_is_refused_with_the_way_by_hand(path, seen):
    """Each Stop at the lowest point lets the arm sink once more. Under 40 mm there is no way, and no limit gives in."""
    low = path[4].q[-1]
    assert down.bring_down(Down(stopped_at(low)))["result"] == "hanging"
    fake = Down(stopped_at(low, 3))
    text = refused(fake, "No checked way down")
    assert "lower" not in fake.events and fake.up == 1
    for words in ("motors keep holding", "Nobody moves the desk", "with both hands", "never under it",
                  "switches the arm power off", "goes limp"):
        assert words in text


@corrected
def test_an_arm_that_already_hangs_is_only_reported(seen):
    fake = Down(START)
    out = down.bring_down(fake)
    assert out["result"] == "already_hanging" and fake.events == [] and fake.up == 0 and not seen


@corrected
def test_a_touched_or_held_arm_is_refused(mid, seen):
    push = mid.left.copy()
    push[3] += obs.HOLD_RAD * 1.2
    text = refused(Down(replace(mid, left=push)), "does not rest where its own weight")
    assert "Let go of the arm" in text and "by hand" in text and not seen


@corrected
def test_right_arm_must_hang(mid, seen):
    right = START.right.copy()
    right[0] += .4
    refused(Down(replace(mid, right=right, right_held=right)), "right arm does not hang")
    assert not seen


@corrected
def test_the_arm_that_moves_while_planning_is_refused(mid, seen, monkeypatch):
    fake = Down(mid)
    real = down.plan_down

    def slow(*a, **kw):
        plan = real(*a, **kw)
        fake.here = replace(mid, left=mid.left + obs.STILL_RAD * 3)
        return plan
    monkeypatch.setattr(down, "plan_down", slow)
    refused(fake, "changed")
    assert "lower" not in fake.events


# ---------------------------------------------------------------- desk, camera, GO

@corrected
@pytest.mark.parametrize("top", [247, 196.6, 152.1, 141.9, float("nan")])
def test_a_desk_that_is_not_low_never_reaches_go(mid, seen, top):
    text = refused(Down(mid, low=top), "desk is not confirmed at the low height")
    assert "Nobody moves the desk" in text and not seen


@corrected
@pytest.mark.parametrize("tops, legs", [([147, 153], 0), ([147, 247], 0)])
def test_a_desk_that_rises_before_the_way_down_is_refused(mid, seen, tops, legs):
    fake = Down(mid, low=tops)
    with pytest.raises(GuardError, match="Desk height changed|confirm a drop"):
        down.bring_down(fake)
    assert fake.events[-1] == "camera2" and len(fake.data["completed"]) == legs


@corrected
@pytest.mark.parametrize("what", ["posture", "frames", "watched", "follow"])
@pytest.mark.parametrize("why", ["Lost camera", "Stale joint feedback", "Desk height changed"])
def test_a_fault_at_any_step_ends_without_another_move(mid, seen, what, why):
    fake = Down(mid)

    def broken(*_):
        raise GuardError(why)
    setattr(fake, what, broken)
    with pytest.raises(GuardError, match=why):
        down.bring_down(fake)
    assert not any(x.startswith("leg_") for x in fake.events) and fake.data["result"] == "incomplete"


@corrected
def test_missing_desk_setup_is_refused(mid, seen):
    refused(Down(mid, desk=None), "")
    assert not seen


@corrected
@pytest.mark.parametrize("go", [None, {}, {"go": True}, {"go": True, "left_hand_clear": 1}, {**CONFIRM, "x": True}])
def test_one_go_with_the_word_about_the_left_hand(mid, seen, go):
    refused(Down(mid, go=go), "GO required")
    assert obs.valid_go("lower", CONFIRM) and not obs.valid_go("lower", go)


@corrected
def test_arm_that_does_not_arrive_is_not_called_hanging(mid, seen):
    fake = Down(mid)
    follow = fake.follow

    def short(leg):
        follow(leg)
        if leg.name == "return_down":
            fake.here = replace(fake.here, left=fake.here.left + obs.HOLD_RAD * 1.5)
    fake.follow = short
    with pytest.raises(GuardError):
        down.bring_down(fake)
    assert fake.data["result"] == "incomplete" and "return_down" not in fake.data["completed"]


# ---------------------------------------------------------------- the checks themselves

@corrected
def test_verify_refuses_a_way_that_is_cut_short_joined_wrong_or_not_fully_checked(mid, seen):
    scene = air.table(StaticScene.load(), 152)
    legs = next(down.candidates(scene, mid))
    ok = down.verify(scene, mid, legs, lambda s, rows: len(rows), None)
    assert ok["paired_states"] > 100
    for bad, match in ((legs[:-1], "whole way"), (legs[1:], "Discontinuous"), ([], "whole way"),
                       ([*legs[:-1], replace(legs[-1], q=legs[-1].q[:-1])], "not end hanging")):
        with pytest.raises(GuardError, match=match):
            down.verify(scene, mid, bad, lambda s, rows: len(rows), None)
    with pytest.raises(GuardError, match="Incomplete or interrupted"):
        down.verify(scene, mid, legs, lambda s, rows: len(rows) - 1, None)
    with pytest.raises(GuardError, match="Stopped"):
        down.verify(scene, mid, legs, lambda s, rows: len(rows), None, stopped=lambda: True)


@corrected
def test_no_limit_of_the_air_check_is_changed(mid, seen):
    scene = air.table(StaticScene.load(), 152)
    used = []
    down.plan_down(scene, mid, lambda s, rows: (used.append(s.clearance), len(rows))[1], None)
    assert used[0] == air.high(scene).clearance and min(used[0].palm_m, used[0].fingertip_m, used[0].transit_m) >= .04


@corrected
def test_the_camera_must_keep_the_desk_in_view_on_the_way(shape, mid):  # noqa: F811
    scene = air.table(StaticScene.load(), 152)
    view = air_visibility.View(EXP, shape, ZERO, START.jaw_mm)
    legs = next(down.candidates(scene, mid))
    assert air_visibility.check_way(view, mid, legs)["poses"] > 100
    with pytest.raises(GuardError, match="Stopped"):
        air_visibility.check_way(view, mid, legs, stopped=lambda: True)


def test_an_edge_that_is_not_confirmed_refuses(confirmed, monkeypatch):  # noqa: F811
    monkeypatch.setattr(StaticScene, "load", classmethod(confirmed))
    assert not StaticScene.load().measured
    fake = Down(stopped_at(HANG + .3))
    with pytest.raises(GuardError):
        down.bring_down(fake)
    assert not any(x.startswith("leg_") or x == "lower" for x in fake.events)


# ---------------------------------------------------------------- worker

def test_the_worker_has_no_own_start_and_stop_robot_sees_it(monkeypatch):
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    monkeypatch.setattr(worker.preflight, "check_can", lambda: pytest.fail("CAN"))
    with pytest.raises(GuardError, match="Only available"):
        lower_in_air.main()
    assert arm_release.JOBS.search("/usr/bin/python3 scripts/lower_in_air.py")


@pytest.mark.parametrize("up", [True, False])
def test_a_refused_preflight_still_tells_studio_that_the_arm_is_up(monkeypatch, capsys, tmp_path, up):
    """Studio forgets the raised arm when it restarts, and preflight refuses while the edge is not confirmed."""
    monkeypatch.delenv("OPENARM_NO_MOTION", raising=False)
    monkeypatch.setenv(worker.FD, "9")
    monkeypatch.setattr(worker.sys, "argv", ["x"])
    monkeypatch.setattr(worker.stat, "S_ISFIFO", lambda *_: True)
    monkeypatch.setattr(worker.os, "fstat", lambda *_: type("S", (), dict(st_mode=0)))
    monkeypatch.setattr(worker.sys, "stdin", type("F", (), dict(fileno=lambda s: 0))())
    monkeypatch.setattr(worker.sys.stdout, "fileno", lambda: 1, raising=False)
    (tmp_path / "check").write_text("")
    monkeypatch.setattr(worker, "CHECKER", tmp_path / "check")
    monkeypatch.setattr(worker.Path, "read_bytes", lambda s: b"python\0-m\0studio.app\0")
    pf = worker.preflight
    for name in [n for n in dir(pf) if n.startswith("check_")]:
        monkeypatch.setattr(pf, name, lambda *a, **k: None)
    pos = {f"openarm_{s}_joint{i}": 0. for s in ("left", "right") for i in range(1, 8)}
    hang = dict(zip(air.LEFT_JOINTS, map(float, HANG)))
    pos.update(hang)
    if up:
        pos["openarm_left_joint4"] += 1.
    monkeypatch.setattr(pf, "check_joint_states", lambda: pos)
    monkeypatch.setattr(pf, "FAIL", ["The near edge is not confirmed"])
    with pytest.raises(GuardError, match="near edge is not confirmed"):
        lower_in_air.main()
    assert ("AIR_RAISED" in capsys.readouterr().out) == up


# ---------------------------------------------------------------- Studio: real handler and runner, stand-in worker

LOWER = """
import json, sys
print('AIR_RAISED', flush=True)
print('AIR ' + json.dumps(dict(token='t1', stage='lower', text='question', legs=dict(return_down=dict(room_mm=dict(a=80.), stress_room_mm=78.)))), flush=True)
a = json.loads(sys.stdin.readline())
print('got ' + json.dumps(a), flush=True)
ACT
"""
END = "print('AIR_END hanging', flush=True)"


@pytest.fixture
def lower(studio):  # noqa: F811
    """The Studio of the tape tests, with the lowering worker."""
    import sys as _sys
    base = studio.real.command
    studio.act = END
    studio.real.command = lambda argv: base(argv) if "stop_helper" in argv[0] else [
        _sys.executable, "-c", LOWER.replace("ACT", studio.act)]

    def begin():
        code, said = studio.ask("/api/real/start", {"mode": "air_down", "confirm": YES, "page": "p"})
        assert code == 200, said
        until(lambda: (studio.real.state.get("air") or {}).get("stage") == "lower")
    studio.begin = begin
    return studio


def go(eng, data=CONFIRM, token="t1"):
    return eng.ask("/api/real/go", {"air": dict(token=token, data=data), "page": "p"})


def test_one_go_brings_it_down_and_only_the_live_result_ends_raised(lower):
    lower.real.state["raised"] = True
    lower.begin()
    assert lower.real.state["raised"] and not lower.real.place_hidden()
    assert "left hand" in json.loads(go(lower, {"go": True})[1])["error"]
    assert go(lower, token="old")[0] != 200
    assert go(lower)[0] == 200
    assert go(lower)[0] != 200                                             # double click, second tab: the token is used up
    until(lambda: not lower.real.active())
    assert lower.real.state["phase"] == "done" and not lower.real.state["raised"], lower.real.state
    assert "Hanging confirmed from the live joints" in lower.real.state["message"]
    assert sum(x.startswith("got ") for x in lower.real.state["lines"]) == 1


def test_stop_during_the_question_and_during_the_move_keeps_the_arm_raised_and_allows_a_new_try(lower):
    lower.act = "import time; time.sleep(60)"
    for press in (lambda: None, lambda: go(lower)):
        lower.begin()
        press()
        assert lower.ask("/api/real/start", {"mode": "air_down", "confirm": YES})[0] != 200     # a second tab
        assert lower.ask("/api/real/stop", {})[0] == 200
        until(lambda: not lower.real.active())
        s = lower.real.state
        assert s["raised"] and "Nobody moves the desk" in s["message"] and "Lower after a Stop" in s["message"], s
        until(lambda: not lower.busy)
    lower.act = END
    lower.begin()
    assert go(lower)[0] == 200
    until(lambda: lower.real.state["phase"] == "done")


def test_a_worker_that_ends_early_or_says_something_else_is_not_a_lowered_arm(lower):
    for act in ("sys.exit('STOP: Lost camera')", "print('AIR_END incomplete', flush=True)", "pass"):
        lower.act = act
        lower.begin()
        assert go(lower)[0] == 200
        until(lambda: not lower.real.active() and not lower.busy)
        s = lower.real.state
        assert s["phase"] == "failed" and s["raised"] and "supports it by hand" in s["message"], (act, s)
        lower.real._clear_latch()


def test_an_unproven_stop_blocks_the_next_start(lower):
    lower.real._set_latch("test")
    code, said = lower.ask("/api/real/start", {"mode": "air_down", "confirm": YES})
    assert code != 200 and "Stop is not confirmed" in json.loads(said)["error"]
    lower.real._clear_latch()


def test_desk_setup_camera_and_missing_ticks_refuse(lower, monkeypatch):
    lower.desk.require = lambda: "Initialize the desk first"
    code, said = lower.ask("/api/real/start", {"mode": "air_down", "confirm": YES})
    assert code != 200 and "Initialize the desk" in said.decode()
    lower.desk.require = lambda: None
    assert lower.ask("/api/real/start", {"mode": "air_down", "confirm": {}})[0] != 200
    calls = []
    monkeypatch.setattr(lower.real, "run", calls.append)
    for change, why in ((lambda: lower.services["camera"].update(state="off"), "live Studio camera"),
                        (lambda: setattr(lower.desk, "require", lambda: "Reinitialize"), "Reinitialize")):
        lower.services["camera"]["state"] = "ready"
        change()
        lower.real.accept("air_down")
        lower._real("air_down")
        assert lower.real.state["phase"] == "failed" and why in lower.real.state["message"] and not calls


def test_the_runner_treats_it_like_the_air_check():
    assert real_pick.MODES["air_down"][1] == ["scripts/lower_in_air.py"] and "air_down" in real_pick.AIR_MODES
    rp = real_pick.RealPick(print, lambda: None, checks=lambda: [dict(ok=False, auto=True)])
    assert rp.refusal("air_down", YES, {}) == real_pick.NOT_HELD
    assert engine.AIR_MODES is app.AIR_MODES is real_pick.AIR_MODES


def test_the_page_says_what_the_arm_does_after_a_stop():
    page = (app.STATIC / "index.html").read_text()
    note = page[page.index('value="air_down"'):].split("</label>")[0]
    for words in ("Lower after a Stop", "nobody moves it", "motors hold the arm", "sinks a little", "one GO", "by hand",
                  "nothing moves"):
        assert words in note, words
    assert "use Lower after a Stop" in page[page.index('value="air"'):].split("</label>")[0]


PAGE = """
<iframe id="a" src="/" style="width:1400px;height:900px"></iframe><iframe id="b" src="/" style="width:1400px;height:900px"></iframe>
<script>
const nap = (ms) => new Promise((r) => setTimeout(r, ms)), told = {};
const until = async (f, what) => { for (let i = 0; i < 300; i++) { let v; try { v = f(); } catch {} if (v) return v; await nap(50); } throw new Error('timeout: ' + what); };
const [f, g] = ['a', 'b'].map((i) => document.getElementById(i)), $ = (x, id) => x.contentDocument.getElementById(id);
const real = (x) => x.contentWindow.studio.state.real;
(async () => {
  await until(() => real(f) && real(g), 'page'); $(f, 'real').click(); await nap(200);
  $(f, 'rp').querySelector('input[value=air_down]').click(); f.contentDocument.querySelectorAll('[data-c]').forEach((c) => { if (!c.checked) c.click(); });
  await until(() => !$(f, 'rpStart').disabled, 'start button'); $(f, 'rpStart').click();
  await until(() => real(f).air?.stage === 'lower' && !$(f, 'rpGo').hidden, 'question');
  told.hand = !$(f, 'airHand').hidden; told.ticked = $(f, 'handYes').checked; told.room = $(f, 'airRoom').innerText; told.go = $(f, 'rpGo').innerText;
  $(f, 'rpGo').click(); await nap(500); told.unticked = real(f).phase;
  f.src = '/?again'; await nap(500); await until(() => real(f)?.air?.stage === 'lower', 'after reload'); told.raised = real(f).raised; told.safe = $(f, 'safe').innerText;
  $(f, 'real').click(); await until(() => !$(f, 'rpGo').hidden, 'go after reload');
  told.reticked = $(f, 'handYes').checked; $(f, 'handYes').click(); $(f, 'rpGo').click(); $(f, 'rpGo').click();
  await until(() => real(g).phase === 'done', 'done'); told.end = real(g).raised;
})().catch((e) => { told.error = String(e); }).finally(() => fetch('/told', { method: 'POST', body: JSON.stringify(told) }));
</script>"""


@pytest.mark.skipif(not _chrome(), reason="needs Chrome or Chromium")
def test_the_page_asks_shows_and_survives_a_reload(lower, tmp_path):
    lower.extra["/driver"], lower.told = PAGE, None
    web = subprocess.Popen([_chrome(), "--headless", "--no-sandbox", "--disable-gpu-sandbox", "--enable-unsafe-swiftshader",
                            "--no-first-run", "--window-size=1500,1900", f"--user-data-dir={tmp_path / 'web'}", lower.url + "/driver"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        until(lambda: lower.told is not None, 60)
    finally:
        web.kill()
        web.wait(10)
    told = lower.told
    assert "error" not in told, told
    assert told["hand"] and not told["ticked"] and told["unticked"] == "waiting_go" and "78.0" in told["room"]
    assert told["go"] == "GO, lower the arm" and told["raised"] and not told["reticked"] and told["end"] is False
    assert sum(x.startswith("got ") for x in lower.real.state["lines"]) == 1
