"""Air check regressions. The station only records events, never creates a ROS action client."""
from __future__ import annotations

import io
import json
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import air_observation as obs, air_path as air, hand_correction as hc, pickup_guard
from pipeline.table_guard import GuardError, StaticScene
from scripts import observe_in_air as worker
from scripts.check_air_approach import START
from studio import engine, real_pick

corrected = pytest.mark.skipif(hc.require_whole() != hc.CORRECTED, reason="air check requires corrected arm")
YES = dict.fromkeys(real_pick.CONFIRM, True)


def frames(top):
    return [dict(table_mm=top, local_mm=top, tilt_deg=0., rms_mm=1.5, slope=[0., 0.]) for _ in range(5)]


def target():
    # Rounded location of the remote in capture 20261228_022056, no room photos.
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [.2496914, .1778479, .335]
    return T


@pytest.fixture(scope="module")
def path():
    return air.plan(StaticScene.load(), START, target())


class StandIn:
    def __init__(self, *, stop=None, miss=None, missing=None, low=147):
        self.here = START
        self.events = []
        self.stop, self.miss, self.missing, self.low = stop, miss, missing, low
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
        return frames(247 if self.count == 1 else self.low)

    def target(self, normal_mm):
        assert normal_mm == 247
        self.visit("plan")
        return target()

    def record(self, data):
        self.data = json.loads(json.dumps(data, allow_nan=False))

    def collisions(self, scene, rows):
        assert all(len(r[2]) == len(r[4]) == 7 and 0 <= r[1] <= .044 and 0 <= r[3] <= .044 for r in rows)
        return len(rows)

    def ask(self, stage, text, details):
        self.visit(stage)
        if stage == "desk":
            return {"lowered": True}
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
    monkeypatch.setattr(air, "desk_sweep", lambda *_: None)


@corrected
def test_orientation_join_metrology_and_exact_reverse(path):
    fake = StandIn()
    result = obs.observe(fake)
    assert result["hanging"] and result["result"] == "within_tolerance" and pickup_guard.refusal()
    assert result["completed"] == list(air.NAMES + air.BACK)
    assert result["normal"]["paired_states"] > 7500
    assert result["low"]["paired_states"] == result["normal"]["paired_states"]
    assert fake.low_desk is not None and fake.low_desk["table_mm"]["median"] == 147
    for p in (result["normal"], result["low"]):
        assert max(r["settled_j3_max"] for r in p["legs"].values()) < 1.533
        assert all(r["stress_margin_rad"] > .01 for r in p["legs"].values())
    assert min(result["normal"]["legs"]["approach"]["room_mm"].values()) == pytest.approx(40.43, abs=.2)
    assert np.array_equal(fake.here.held, START.held)
    assert np.array_equal(path[4].q[::-1], path[5].q)
    for label, motor in (("home", 274.), ("approach", 309.2)):
        r = result["stops"][label]
        assert r["prediction_mm"]["motor"] == pytest.approx(motor, abs=.2)
        assert len(r["posture"]["left"]) == 7 and r["posture"]["jaw_mm"] == 87.82
        assert r["table"]["table_mm"]["median"] == 147
        assert r["within_10_mm"] and set(r["measured_mm"]) == set(obs.POINTS)


@corrected
@pytest.mark.parametrize("event", ["camera1", "plan", "desk", "camera2", "home", "camera3",
                                    "read_home", "approach", "read_approach", "return",
                                    *["leg_"+k for k in air.NAMES+air.BACK]])
def test_stop_latches_without_return_or_release(fast, event):
    fake = StandIn(stop=event)
    with pytest.raises(GuardError, match="Stopped"):
        obs.observe(fake)
    assert fake.events[-1] == event and fake.data["result"] == "incomplete"
    assert pickup_guard.refusal()


@corrected
@pytest.mark.parametrize("top", [247, 196.6, 167.01, 125, float("nan")])
def test_wrong_height_never_reaches_first_go(fast, top):
    fake = StandIn(low=top)
    with pytest.raises(GuardError):
        obs.observe(fake)
    assert "home" not in fake.events and not fake.data["completed"]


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
    scene = StaticScene.load()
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
    with pytest.raises(GuardError, match="incomplete"):
        air.desk_sweep(scene, START, lambda *_: 2)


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
    for stage, data in (("desk", {"lowered": True}), ("home", {"go": True}),
                        ("read_home", dict.fromkeys(obs.POINTS, 142)), ("approach", {"go": True}),
                        ("read_approach", dict.fromkeys(obs.POINTS, 172)), ("return", {"go": True})):
        rp._line("AIR " + json.dumps(dict(stage=stage, token=stage, text="question")))
        assert rp.go() and rp.go(air={"token":"other", "data":data})
        if stage.startswith("read"):
            assert rp.go(air={"token":stage, "data":{"outer":22}})
        assert rp.go(air={"token":stage, "data":data}) is None
        assert rp.go(air={"token":stage, "data":data})
    assert len(rp.proc.stdin.getvalue().splitlines()) == 6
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
