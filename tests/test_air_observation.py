"""Air check regressions. The station only records events, never creates a ROS action client."""
from __future__ import annotations

import io
import json
import re
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import air_observation as obs, air_path as air, air_visibility, hand_correction as hc, pickup_guard
from pipeline.table_guard import GuardError, StaticScene
from scripts import observe_in_air as worker
from scripts.check_air_approach import START
from studio import engine, real_pick

corrected = pytest.mark.skipif(hc.require_whole() != hc.CORRECTED, reason="air check requires corrected arm")
YES = dict.fromkeys(real_pick.CONFIRM, True)
TAPE = dict(from_edge=150, left=178, measured_before_power=True)


def frames(top):
    return [dict(table_mm=top, local_mm=top, tilt_deg=0., rms_mm=1.5, slope=[0., 0.]) for _ in range(5)]


def target():
    # Rounded location of the remote in capture 20261228_022056, no room photos.
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [.2496914, .1778479, .235]              # 100 mm lower, with the desk
    return T


def summary(top):
    return obs.desk(frames(247)) if top == 247 else obs.desk(frames(top), obs.desk(frames(247)))


def saved(normal=247, low=147):
    return dict(normal=summary(normal), low=summary(low))


@pytest.fixture(autouse=True)
def confirmed(monkeypatch):
    """The near edge is not confirmed yet, so the real config refuses. These tests look past that one flag only."""
    load = StaticScene.load.__func__
    monkeypatch.setattr(StaticScene, "load", classmethod(lambda cls, *a: replace(load(cls, *a), measured=True)))
    return load


@pytest.fixture(scope="module")
def path():
    return air.plan(air.table(replace(StaticScene.load(), measured=True), 147), START, target())


class StandIn:
    def __init__(self, *, stop=None, miss=None, missing=None, low=147, desk="saved", answer=obs.LOW_ANSWER,
                 tape=(0., 0.), go_home=obs.HOME_ANSWER):
        self.here = START
        self.events = []
        self.stop, self.miss, self.missing, self.low = stop, miss, missing, low
        self.saved_desk = saved() if desk == "saved" else desk
        self.answer, self.tape, self.go_home = answer, tape, go_home
        self.aborted = False
        self.count = 0
        self.data = {}
        self.low_desk = None
        self.model = air.unfold.arm_model()

    def require_low_desk(self, low):
        self.low_desk = low

    def visit(self, event):
        if self.aborted:
            pytest.fail("continued after Stop")
        self.events.append(event)
        self.aborted = self.stop == event

    def stopped(self):
        return self.aborted

    def posture(self):
        return self.here

    def frames(self):
        self.count += 1
        self.visit("camera"+str(self.count))
        heights = self.low if isinstance(self.low, (list, tuple)) else [self.low]
        return frames(heights[min(self.count, len(heights)) - 1])

    def target(self, desk_mm):
        assert desk_mm == 147 and self.low_desk is not None
        self.visit("plan")
        return target()

    def watched(self, work):
        return work()

    def view(self):
        return None, None

    def record(self, data):
        self.data = json.loads(json.dumps(data, allow_nan=False))

    def collisions(self, scene, rows):
        assert all(len(r[2]) == len(r[4]) == 7 and 0 <= r[1] <= .044 and 0 <= r[3] <= .044 for r in rows)
        return len(rows)

    def ask(self, stage, text, details):
        self.visit(stage)
        if stage == "desk":
            assert self.low_desk is not None and "846" in text and "before the motors" in text
            return self.answer
        if stage == "place":                                     # the tape finds the remote a little off
            assert not self.data["completed"] and "Do not reach in" in text
            assert details == {} and "place" not in self.data    # nothing tells where the camera sees the remote
            real = obs.place(StaticScene.load(), target())
            return dict({k: v + d for (k, v), d in zip(real.items(), self.tape)}, measured_before_power=True)
        if stage == "home":
            assert "30 mm or more sideways" in text
            return self.go_home
        if stage in obs.MOTION:
            return {"go": True}
        values = details["prediction_mm"].copy()
        assert set(values) == set(obs.POINTS)
        if self.miss == stage:
            values["motor"] -= 10.01
        if self.missing == stage:
            del values["inner"]
        return values

    def follow(self, leg):
        self.visit("leg_"+leg.name)
        assert np.array_equal(leg.q[0], self.here.held)
        self.here = replace(self.here, held=leg.q[-1], left=air.unfold.settled(self.model, leg.q[-1]))


@pytest.fixture
def fast(monkeypatch, path):
    # The full verification has its own tests. Exercise the actual state machine at every interruption.
    monkeypatch.setattr(air, "plan", lambda *_: path)
    monkeypatch.setattr(air, "verify", lambda *a, **kw: {})
    monkeypatch.setattr(air_visibility, "check", lambda *a, **kw: {})


@corrected
def test_orientation_join_metrology_and_exact_reverse(path, monkeypatch):
    seen = []                                                    # the camera view has its own tests
    monkeypatch.setattr(air_visibility, "check", lambda *a, **kw: seen.append(a) or {"poses": 1})
    fake = StandIn()
    result = obs.observe(fake)
    assert result["hanging"] and result["result"] == "within_tolerance" and pickup_guard.refusal()
    assert result["completed"] == list(air.NAMES + air.BACK)
    assert result["low"]["paired_states"] > 7500 and result["low"]["table_mm"] == 152
    assert "normal" not in result and result["saved_desk"]["normal"]["table_mm"]["median"] == 247
    assert fake.events[:5] == ["camera1", "desk", "plan", "place", "home"]      # low before anything else
    assert fake.low_desk is not None and fake.low_desk["table_mm"]["median"] == 147
    assert len(seen) == 1 and seen[0][2] == fake.low_desk and [leg.name for leg in seen[0][4]] == list(air.NAMES + air.BACK)
    assert result["view"] == {"poses": 1} and result["place"]["distance_mm"] == 0
    assert result["place"]["prediction_mm"] == pytest.approx(dict(from_edge=149.7, left=177.8), abs=.1)
    legs = result["low"]["legs"].values()
    assert max(r["settled_j3_max"] for r in legs) < 1.533 and all(r["stress_margin_rad"] > .01 for r in legs)
    rooms = {k: min(v["room_mm"].values()) for k, v in result["low"]["legs"].items()}
    assert rooms["approach"] == pytest.approx(74.44, abs=.2) and min(rooms.values()) == rooms["approach"]
    assert np.array_equal(fake.here.held, START.held)
    assert np.array_equal(path[4].q[::-1], path[5].q)
    for label, motor in (("home", 274.), ("approach", 208.85)):
        r = result["stops"][label]
        assert r["prediction_mm"]["motor"] == pytest.approx(motor, abs=.2)
        assert len(r["posture"]["left"]) == 7 and r["posture"]["jaw_mm"] == 87.82
        assert r["table"]["table_mm"]["median"] == 147
        assert r["within_10_mm"] and set(r["measured_mm"]) == set(obs.POINTS)


@corrected
@pytest.mark.parametrize("event", ["camera1", "desk", "plan", "place", "home", "camera2", "camera3",
                                    "read_home", "approach", "read_approach", "return",
                                    *["leg_"+k for k in air.NAMES+air.BACK]])
def test_stop_latches_without_return_or_release(fast, event):
    fake = StandIn(stop=event)
    with pytest.raises(GuardError, match="Stopped"):
        obs.observe(fake)
    assert fake.events[-1] == event and fake.data["result"] == "incomplete"
    assert pickup_guard.refusal()


@corrected
@pytest.mark.parametrize("top", [247, 196.6, 167.01, 152.1, 141.9, 125, float("nan")])
def test_wrong_height_never_reaches_first_go(fast, top):
    """Also the normal height: the run never asks for desk travel, because the motors are on."""
    fake = StandIn(low=top)
    with pytest.raises(GuardError, match="Do not move it now. Stop the robot software with both arms hanging"):
        obs.observe(fake)
    assert fake.events == ["camera1"] and not fake.data["completed"] and fake.low_desk is None


@corrected
def test_no_prompt_ever_asks_to_move_the_desk(fast):
    fake, texts = StandIn(), []
    ask = fake.ask
    fake.ask = lambda stage, text, details: (texts.append(text), ask(stage, text, details))[1]
    obs.observe(fake)
    assert len(texts) == 7 and not any(w in t.lower() for t in texts for w in ("set the desk", "lower the desk", "100 mm"))


@corrected
@pytest.mark.parametrize("heights, last", [
    ([147, 152.1], "camera2"), ([147, 141.9], "camera2"), ([147, 247], "camera2"),      # moved before the first leg
    ([147, 147, 153], "camera3"), ([147, 147, 147, 160], "camera4")])                   # rising with the arm raised
def test_a_moving_desk_ends_the_run_without_return(fast, heights, last):
    fake = StandIn(low=heights)
    with pytest.raises(GuardError, match="Desk height changed|confirm a drop"):
        obs.observe(fake)
    assert fake.events[-1] == last and "return" not in fake.events and fake.data["result"] == "incomplete"
    assert ("leg_unfold" in fake.events) == (last != "camera2")


@corrected
def test_desk_travelling_during_the_first_look_is_refused(fast):
    fake = StandIn()
    fake.frames = lambda: [dict(f, table_mm=147 + 1.5*i, local_mm=147 + 1.5*i) for i, f in enumerate(frames(147))]
    with pytest.raises(GuardError, match="not stationary"):
        obs.observe(fake)
    assert not fake.events


@corrected
@pytest.mark.parametrize("change", [
    None, {}, {"normal": None}, {"low": None}, "no low", "nan", "negative", "no direction", "other low", "other normal"])
def test_missing_or_wrong_saved_setup_refuses_before_any_prompt(fast, change):
    desk = change
    if isinstance(change, str) or change and "low" in change or change and "normal" in change:
        desk = saved()
    if isinstance(change, dict) and change:
        desk.update(change)
    elif change == "no low":
        del desk["low"]
    elif change == "nan":
        desk["low"]["local_mm"]["median"] = float("nan")
    elif change == "negative":
        desk["normal"]["table_mm"]["radius"] = -1.
    elif change == "no direction":
        del desk["normal"]["normal"]
    elif change == "other low":
        desk["low"] = summary(153)
    elif change == "other normal":                            # the low height no longer is an 80 to 120 mm drop
        for key in ("table_mm", "local_mm"):
            desk["normal"][key]["median"] = 220.
    fake = StandIn(desk=desk)
    with pytest.raises(GuardError, match="saved desk setup|not confirmed at the low height"):
        obs.observe(fake)
    assert not set(fake.events) - {"camera1"} and pickup_guard.refusal()


def test_a_station_without_a_saved_setup_is_refused():
    with pytest.raises(GuardError, match="Initialize desk"):
        obs.saved_heights(NS())


@corrected
@pytest.mark.parametrize("answer", [None, {}, {"lowered": True}, {"low_before_power": False}, {"go": True}])
def test_operator_must_confirm_the_desk_was_lowered_without_motor_power(fast, answer):
    fake = StandIn(answer=answer)
    with pytest.raises(GuardError, match="Low desk before power not confirmed"):
        obs.observe(fake)
    assert fake.events == ["camera1", "desk"]


@corrected
def test_unconfirmed_edge_refuses_before_the_first_go(confirmed, monkeypatch):
    """preflight refuses first. If it were skipped, the path code refuses as well."""
    monkeypatch.setattr(StaticScene, "load", classmethod(confirmed))
    assert not StaticScene.load().measured, "the edge is confirmed now: remove this test and the fixture above"
    fake = StandIn()
    with pytest.raises(GuardError, match="Need a measured table"):
        obs.observe(fake)
    assert "home" not in fake.events


@corrected
def test_powered_desk_travel_stays_refused_at_this_edge():
    """The limit is not lowered. The run has no powered travel, so it does not need this check to pass."""
    with pytest.raises(GuardError, match="Desk sweep too close"):
        air.desk_sweep(air.table(StaticScene.load(), 247), START, lambda _scene, rows: len(rows))


@corrected
@pytest.mark.parametrize("hold", ["read_home", "read_approach"])
def test_measurement_miss_only_permits_separate_return(fast, hold):
    fake = StandIn(miss=hold)
    result = obs.observe(fake)
    assert result["result"] == "miss" and result["hanging"]
    assert "return" in fake.events and pickup_guard.refusal()
    assert ("approach" in fake.events) == (hold == "read_approach")
    assert np.array_equal(fake.here.held, START.held)


@corrected
@pytest.mark.parametrize("hold", ["read_home", "read_approach"])
def test_missing_reading_never_resumes_or_passes(fast, hold):
    fake = StandIn(missing=hold)
    with pytest.raises(GuardError, match="Three positive"):
        obs.observe(fake)
    assert fake.events[-1] == hold and fake.data["result"] == "incomplete"


@corrected
@pytest.mark.parametrize("tape", [(10.1, 0), (0, -10.1), (7.5, 7.5), (-60, 0)])
def test_remote_not_where_the_camera_says_never_reaches_the_first_go(fast, tape):
    fake = StandIn(tape=tape)
    with pytest.raises(GuardError, match="same spot.*Nothing has moved.*start again with a new picture") as said:
        obs.observe(fake)
    assert fake.events == ["camera1", "desk", "plan", "place"] and not fake.data["completed"]
    # Neither the message nor the record gives the camera's place away: not itself, not as a distance or an offset.
    assert re.findall(r"\d+", str(said.value)) == ["10"]
    assert fake.data["place"] == dict(measured_mm=pytest.approx(dict(from_edge=149.69 + tape[0], left=177.85 + tape[1]), abs=.1),
                                      within_10_mm=False)
    text = json.dumps({k: v for k, v in fake.data.items() if k != "place"})
    assert "prediction_mm" not in text and "149.69" not in text and "177.84" not in text


@corrected
@pytest.mark.parametrize("answer", [None, {}, {"go": True}, {"go": True, "left_hand_clear": False}, {"left_hand_clear": True},
                                    {"go": 1, "left_hand_clear": True}, {**obs.HOME_ANSWER, "more": True}])
def test_first_go_needs_the_word_about_the_left_hand(fast, answer):
    fake = StandIn(go_home=answer)
    with pytest.raises(GuardError, match="left hand confirmed clear"):
        obs.observe(fake)
    assert fake.events[-1] == "home" and not fake.data["completed"]
    assert not any(obs.valid_go(stage, obs.HOME_ANSWER) for stage in ("approach", "return"))


def test_place_limit_is_combined_and_needs_both_readings_taken_before_power():
    want = dict(from_edge=150., left=178.)
    good = dict(from_edge=156, left=186, measured_before_power=True)
    assert obs.compare_place(want, good)["distance_mm"] == pytest.approx(10)
    for bad in (None, {}, want, {**good, "measured_before_power": False}, {**good, "measured_before_power": 1},
                {**good, "left": True}, {**good, "left": "186"}, {**good, "left": float("nan")}, {**good, "left": 1e9}):
        with pytest.raises(GuardError, match="both tape readings"):
            obs.compare_place(want, bad)


@corrected
def test_hidden_desk_is_refused_before_the_first_go(fast, monkeypatch):
    def hidden(*_a, **_k):
        raise GuardError("The arm would hide the desk")
    monkeypatch.setattr(air_visibility, "check", hidden)
    fake = StandIn()
    with pytest.raises(GuardError, match="hide the desk"):
        obs.observe(fake)
    assert fake.events[-1] == "place" and "home" not in fake.events


def test_two_independent_height_estimates_and_drift():
    initial = obs.desk(frames(247))
    low = obs.desk(frames(167), initial)
    assert low["table_mm"]["change"] == -80
    bad = frames(167)
    bad[-1]["local_mm"] += .1
    with pytest.raises(GuardError):
        obs.desk(bad, initial)
    with pytest.raises(GuardError):
        obs.desk(frames(155), initial, low)
    with pytest.raises(GuardError):
        obs.desk(frames(196.6))
    with pytest.raises(GuardError):
        obs.desk(frames(247)[:-1])


def test_limit_is_inclusive_but_readings_must_be_real_numbers():
    expected = dict.fromkeys(obs.POINTS, 200)
    assert obs.compare(expected, {**expected, "outer": 210, "motor": 190})["within_10_mm"]
    assert not obs.compare(expected, {**expected, "inner": 210.001})["within_10_mm"]
    for bad in (None, -10, 0, True, "210", float("nan"), float("inf")):
        with pytest.raises(GuardError):
            obs.compare(expected, {**expected, "inner": bad})


@corrected
def test_discontinuity_and_wrong_return_refused(path):
    def no(*a):
        pytest.fail("collision stage should not be reached")
    changed = path[0].q.copy()
    changed[0, 0] += .001
    first = replace(path[0], q=changed)
    scene = air.table(StaticScene.load(), 147)
    with pytest.raises(GuardError, match="exact reverse"):
        air.verify(scene, START, [first, *path[1:]], no)
    with pytest.raises(GuardError, match="Discontinuous"):
        air.verify(scene, START, [first, *path[1:-1], first.reverse("lower")], no)


@corrected
def test_both_arms_jaws_and_measured_j3(path):
    scene = StaticScene.load()
    for attr in ("left", "held", "right", "right_held"):
        q = getattr(START, attr).copy()
        q[2] = 1.534 if attr in ("left", "held") else 12.
        with pytest.raises(GuardError):
            replace(START, **{attr:q}).validate(scene)
    with pytest.raises(GuardError):
        replace(START, jaw_mm=50).validate(scene)
    with pytest.raises(GuardError):
        obs.unchanged(START, replace(START, right=START.right+.01), START.held, START.left)
    far = replace(scene, table=replace(scene.table, center=(.5805, *scene.table.center[1:]),
                                       size=(.839, *scene.table.size[1:])))          # an edge at 161 mm has room
    with pytest.raises(GuardError, match="incomplete"):
        air.desk_sweep(far, START, lambda *_: 2)


def test_no_motion_worker_refuses_before_preflight(monkeypatch):
    monkeypatch.setenv("OPENARM_NO_MOTION", "1")
    monkeypatch.setattr(worker.preflight, "check_can", lambda: pytest.fail("CAN"))
    with pytest.raises(GuardError, match="Only available"):
        worker.main()


def test_studio_never_activates_or_accepts_ordinary_go():
    checks = lambda: [dict(ok=True, fix="n/a")]
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=checks)
    for mode in ("full", "approach"):
        assert rp.refusal(mode, YES, {}) == pickup_guard.refusal()
    assert rp.refusal("air", YES, {}) is None
    rp.accept("air")
    calls = []
    eng = engine.Engine.__new__(engine.Engine)
    eng.real = rp
    eng.services = {"camera": {"state":"ready"}}
    rp.run = calls.append
    eng._real("air")
    assert calls == ["air"]
    rp.proc, rp.helper = NS(stdin=io.StringIO()), NS(poll=lambda: None)
    rp._helper_alive = lambda: True
    rp._verify_rest = lambda timeout=5.0: (rp._clear_latch(), True)[1]
    for stage, data in (("desk", obs.LOW_ANSWER), ("place", TAPE), ("home", obs.HOME_ANSWER),
                        ("read_home", dict.fromkeys(obs.POINTS, 142)), ("approach", {"go": True}),
                        ("read_approach", dict.fromkeys(obs.POINTS, 172)), ("return", {"go": True})):
        rp._line("AIR " + json.dumps(dict(stage=stage, token=stage, text="question")))
        assert rp.go() and rp.go(air={"token":"other", "data":data})
        if stage == "desk":                                      # also the answer of a page left open before the update
            for bad in ({"lowered": True}, {"low_before_power": 1}, {"go": True}, None):
                assert "before the motors" in rp.go(air={"token": stage, "data": bad})
        if stage == "place":
            for bad in ({"go": True}, {**TAPE, "measured_before_power": False}, {**TAPE, "left": None},
                        {"from_edge": 150, "left": 178}, {**TAPE, "extra": 1}):
                assert "both tape readings" in rp.go(air={"token": stage, "data": bad})
        if stage == "home":                                      # also the answer of a page left open before the update
            for bad in ({"go": True}, {"go": True, "left_hand_clear": 1}, None):
                assert "left hand" in rp.go(air={"token": stage, "data": bad})
        if stage.startswith("read"):
            assert rp.go(air={"token":stage, "data":{"outer":22}})
        assert rp.go(air={"token":stage, "data":data}) is None
        assert rp.go(air={"token":stage, "data":data})
    assert len(rp.proc.stdin.getvalue().splitlines()) == 7
    rp._clear_latch()
    rp = real_pick.RealPick(print, lambda: None, checks=lambda: [dict(ok=False, auto=True)])
    assert rp.refusal("air", YES, {}) == real_pick.NOT_HELD


def test_raw_controller_readings_and_widths():
    names = {a: dict(joints=[a+str(j) for j in range(7)], gripper_joint=a+'g') for a in ("left", "right")}
    ctrls = {}
    pos = {}
    for s, held, q, jaw in (("left", START.held, START.left, START.jaw_mm),
                            ("right", START.right_held, START.right, START.right_jaw_mm)):
        ctrls[s] = NS(joint_names=names[s]["joints"], reference=NS(positions=held), output=NS(positions=held),
                      feedback=NS(positions=q))
        pos.update(zip(ctrls[s].joint_names, q))
        pos[s+'g'] = jaw/2000
    js = NS(name=list(pos), position=list(pos.values()))
    p = worker.pair(ctrls, js, names)
    assert np.array_equal(p.left, START.left) and p.right_jaw_mm == pytest.approx(7.36)
    ctrls["left"].output.positions = START.held+.001
    with pytest.raises(GuardError, match="output"):
        worker.pair(ctrls, js, names)


@corrected
def test_curobo_checks_each_corrected_fit_and_command(tmp_path):
    from pipeline.curobo_pick import moveit_bimanual_check
    seen = []
    g = air.GravityModel(model=air.unfold.arm_model())
    check = moveit_bimanual_check(NS(state_valid=lambda a,q: seen.append(q) or True), "left", gravity=g)
    check("air", [START.held, START.held+.005])
    assert len(seen) == 8
    with pytest.raises(hc.MixedModelError):
        hc.require_whole(curobo=tmp_path)
