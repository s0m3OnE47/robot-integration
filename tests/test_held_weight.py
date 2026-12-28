from dataclasses import replace
from types import SimpleNamespace as NS
import json
import time

import numpy as np
import pytest

from pipeline.droop import NOMINAL_KP
from pipeline.held_weight import Sample, equilibrium, held_weight, load_vector
from pipeline.motor_specs import MOTORS, STEP
from pipeline.table_guard import GuardError, StaticScene, TrajectoryGuard
from pipeline.joint_calib import reference_work_pose
from pipeline.weighing import LoadGuard, measure, sweep, vertical, weigh_pose
from pipeline.weight_calibration import Calibration, fits, suggest
from pipeline.weight_feedback import window
from pipeline.weight_sim import Arm
from scripts import weigh_object


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("grams", [0, 100, 250, 500, 1000, 2000])
def test_two_pass_estimate(grams, arm):
    sim = Arm(arm)
    pose = "level" if grams < 800 else "down"
    r = sim.weigh(pose, grams)
    assert r["used"] and abs(r["grams"] - grams) <= r["plus_minus_g"] < 500
    assert len(r["motors"]) == 7 and r["extra_sag_mm"] >= 0
    if grams == 0:
        assert r["state"] == "empty"
    if grams >= 100:
        assert r["extra_sag_mm"] > 0
    for row, motor in zip(r["motors"], MOTORS):
        assert row["calculated_a"] == pytest.approx(row["rated"]*motor.rated_a)
        assert row["peak"] == pytest.approx(abs(row["torque_nm"])/motor.peak_nm)
    assert (STEP > 0).all()


@pytest.mark.parametrize("fault", ["slipping", "moving", "disagree", "warm", "frozen", "old"])
def test_never_show_fault_as_weight(fault):
    r = Arm().weigh("level", 250, fault=fault)
    assert r["state"] == ("old reading" if fault == "old" else "unreliable")
    assert r["grams"] is None


def test_bad_pose_tare_time_and_sign():
    sim = Arm()
    q = weigh_pose(sim.model, "level")
    assert held_weight(sim.model, None, pose="level")["state"] == "robot off"
    pair = sim.pair("level", 400)
    def run(a, b):
        return held_weight(sim.model, a, b, pose="level")["state"]
    assert run(pair, sim.empty["down"]) == "unreliable"
    assert run(pair[::-1], sim.empty["level"]) == "unreliable"
    assert run(pair, None) == "no reading"
    assert run(tuple(replace(r, tau=-r.tau) for r in pair), sim.empty["level"]) == "unreliable"
    assert run((pair[0], replace(pair[1], finger=.002)), sim.empty["level"]) == "unreliable"
    assert run((pair[0], replace(pair[1], tau=q*np.nan)), sim.empty["level"]) == "unreliable"
    assert sim.weigh("level", 1000)["state"] == "too heavy"
    assert sim.weigh("down", 2300)["state"] == "too heavy"
    assert sim.weigh("level", 5)["state"] == "too light to weigh"
    assert sim.weigh("down", 1400)["state"] == "heavy"
    assert not np.allclose(load_vector(sim.model, q), load_vector(sim.model, q, [0,0,.03]))


def frames():
    return [NS(frames=8, error=None, latest={j: NS(position=0., velocity=0., torque=.02,
                t_rotor=32, t_mos=30, stamp=10 + i*.06, state=1) for j in range(8)}) for i in range(6)]


def test_feedback_window():
    ff = frames()
    assert window([]) is None
    assert window(ff, now=10.31).frozen
    ff[0].latest[2].torque = .1
    assert not window(ff, now=10.31).problem(10.31)
    ff[1].latest[7].position = -.04
    assert window(ff, now=10.31).slipping
    ff[0].latest[2].velocity = .3
    assert window(ff, now=10.31).moving
    ff[0].latest[3].state = 9
    assert window(ff, now=10.31).fault
    with pytest.raises(ValueError):
        window(ff, now=11)
    ff[-1].latest.pop(1)
    with pytest.raises(ValueError):
        window(ff, now=10.31)


def test_calibration(tmp_path):
    cal = Calibration(tmp_path, "left")
    sim = Arm()
    for i, g in enumerate([100, 520, 250, 620, 400]):
        r = sim.weigh("level", g)
        cal.lock(r, f"piece {i}")
        token = cal.pending["id"]
        r["grams"] = 9000
        with pytest.raises(ValueError):
            cal.lock(r, "overwrite")
        for bad in (float("nan"), True, -1, "23"):
            with pytest.raises(ValueError):
                cal.enter(token, bad)
        with pytest.raises(ValueError):
            cal.enter("stale", g)
        cal.enter(token, g)
        assert cal.fit("level") is None
        v = cal.view("level")
        assert ("all" in v["proposed"]) == (i >= 2)
        assert ("level" in v["proposed"]) == (i >= 4)
    assert v["next_g"] == suggest(v["pairs"], "level")
    assert all(p["grams"] < 1000 and p["temperature_c"] and p["date"] and p["arm"]=="left" for p in v["pairs"])
    cal.edit("apply", 5)
    assert cal.fit("level")["holdout"] and cal.fit("down")
    assert sim.weigh("level", 750, fit=cal.fit("level"))["outside_range"]
    assert Calibration(tmp_path, "right").view("level")["pairs"] == []
    cal = Calibration(tmp_path, "left")
    with pytest.raises(ValueError):
        cal.edit("remove", 5, token)
    cal.edit("remove", 6, token)
    assert not cal.fit("level") and len(cal.current["pairs"]) == 4
    cal.edit("undo", 7)
    assert cal.fit("level") and len(cal.current["pairs"]) == 5
    cal.edit("undo", 8)
    assert not cal.fit("level") and len(json.loads(cal.path.read_text())) == 9


def test_holdout_is_not_in_sample():
    pairs = [dict(id=str(i), name=str(i), pose="down", raw_g=x, scale_g=y)
             for i, (x,y) in enumerate([(100, 100), (200, 200), (300, 340)])]
    assert fits(pairs)["all"]["holdout"]["2"] == pytest.approx(-40)
    assert not fits([dict(p, name="same") for p in pairs])
    assert not fits([dict(p, raw_g=1) for p in pairs])


class Rig:
    def __init__(self, arm="left", grams=180):
        self.guard = LoadGuard(TrajectoryGuard(StaticScene.load(), arm))
        self.model = self.guard.model
        self.cmd = reference_work_pose(self.model)
        self.grams = grams
        self.moves, self.messages, self.kg = [], [], 0.

    def unfold_if_needed(self, xyz):
        self.moves.append("unfold")

    def open_gripper(self):
        self.kg = 0.
        return True

    def squeeze(self, force, speed):
        self.kg = self.grams / 1000
        return NS(stalled=True)

    def move_joints(self, name, q):
        self.cmd = np.asarray(q)
        self.moves.append(name)
        if self.guard.cap:
            self.guard.check([self.cmd])

    def read(self):
        q = equilibrium(self.model, self.cmd, self.kg)
        return Sample(q, (self.cmd-q)*NOMINAL_KP, time.monotonic(), self.cmd,
                      np.full(7, 30.), .016 if self.kg else .044)

    def go(self, msg):
        self.messages.append((len(self.moves), msg))
        return True

    def run(self, mode, refs=None):
        return measure(self, self.guard, self.read, self.go, mode=mode, empty=refs)


def test_guarded_hand_weigh():
    a = Rig()
    with pytest.raises(GuardError):
        measure(a, a.guard, a.read, lambda _:False, mode="empty")
    assert not a.moves
    with pytest.raises(GuardError):
        a.run("hand")
    refs = a.run("empty")
    result = a.run("hand", refs)
    assert result["state"] == "ok" and abs(result["grams"] - 180) < 2
    before = next(i for i, (_, t) in enumerate(a.messages) if "7 mm" in t)
    assert len({n for n, _ in a.messages[before:before+3]}) == 1
    assert "weigh test lift" in a.moves and a.moves[-1]=="weigh level 4"
    with pytest.raises(RuntimeError, match="locked"):
        a.run("pickup", refs)


def test_guarded_down_weigh_and_lower():
    # Right-arm offline rig, left pickup lock stays intact.
    a = Rig("right")
    refs = a.run("empty")
    a.cmd, a.kg = weigh_pose(a.model, "down"), 1.
    r = a.run("pickup", refs)
    assert r["pose"] == "down" and abs(r["grams"] - 1000) < 2
    # Deliberately marginal test pose: clears the 0.8 kg allowance but not an overload.
    a.cmd, a.kg = vertical(a.model, reference_work_pose(a.model), .010), .25
    read = a.read
    def overload():
        if a.moves[-1] == "weigh test lift":
            a.kg = .6
        return read()
    a.read = overload
    r = a.run("pickup", refs)
    assert r["state"] == "too heavy" and "No cleared return" in r["reason"]
    assert a.moves[-1] == "weigh test lift"
    a.cmd, a.kg = weigh_pose(a.model, "level"), .25
    a.moves.append("fresh pickup")
    r = a.run("pickup", refs)
    assert r["state"] == "too heavy" and a.moves[-1] == "weigh lower back"


def test_loaded_clearance_and_body():
    a = Rig()
    g = a.guard
    g.cap = .8
    q = reference_work_pose(a.model)
    with pytest.raises(GuardError, match="clearance"):
        g.check([q])  # old loading pose, now known to be too low
    for _ in range(5):
        q = vertical(a.model, q, .010)
    g.check([q])
    assert g.minimum > .08
    with pytest.raises(GuardError, match="clearance"):
        g.check(sweep(a.model, q))
    g.cap = 0.
    g.check(sweep(a.model, q))
    g.check_body = lambda _: False
    with pytest.raises(GuardError, match="other arm"):
        g.check([q])
    with pytest.raises(GuardError):
        g.check([np.ones(7)*20])


def test_no_motion(monkeypatch):
    monkeypatch.setenv("OPENARM_WEIGHING_APPROVED","1")
    monkeypatch.setenv("OPENARM_NO_MOTION","1")
    for mode in ("hand", "empty", "pickup", "release"):
        assert weigh_object.main([mode]) == 2
