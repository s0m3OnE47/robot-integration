"""The movement test's motor program, on simulated motors only."""
import json
import os
from pathlib import Path
import signal
import sys
import textwrap
import time

import numpy as np
import pytest

from pipeline import dm_can, motor_move as mm, zero_guide as g
from sim_motors import SimBus

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", params=["left", "right"])
def model(request):
    return g.load_model(request.param)


def start(model):
    """Hanging as the real arm does: J2 a little outward, the elbow not quite straight."""
    q = np.r_[model.guide_rest, 0.]
    q[1] += (-3 if model.arm == "left" else 3)*g.D
    q[3] += 1*g.D
    return q


def left_off(bus, joint):
    """The last word to the motor was "off", and no other motor was ever switched on or commanded."""
    assert not bus.on.any()
    sent = [(can_id, data) for _, can_id, data in bus.sent if can_id != 0x7FF]
    assert {can_id for can_id, _ in sent} <= {joint}
    if sent:
        assert sent[-1][1] == mm.DISABLE


@pytest.mark.parametrize("joint", range(1, 9))
@pytest.mark.parametrize("friction", [1, 2])
def test_each_motor_goes_five_degrees_and_comes_back(model, joint, friction):
    begin, said = start(model), []
    bus = SimBus(model, begin, friction=friction)
    result = mm.drive(bus, model, joint, lambda **m: said.append(m))
    move = g.movements(model)[joint-1]
    assert result["ok"] and result["off"] and not result["problem"], result
    assert result["asked_deg"] == pytest.approx([v/g.D for v in move.legs])
    assert result["reached_deg"] == pytest.approx(result["asked_deg"], abs=.4)
    log = np.array(bus.log)
    turned = (log[:, 1:9]-begin)/g.D
    own = turned[:, joint-1]
    assert abs(own).max() < 5.6 and abs(own[-1]) < .6
    assert abs(np.delete(turned, joint-1, axis=1)).max() < .1
    assert abs(log[:, 9:]).max() <= mm.TORQUE_NM[joint-1]+.3
    assert abs(np.gradient(own, log[:, 0])).max() < 15          # °/s
    assert bus.t < 20
    assert {m["leg"] for m in said} == set(range(len(move.legs)))
    assert all(len(m["q"]) == 8 for m in said) and len(said) > 30
    left_off(bus, joint)


@pytest.mark.parametrize("faults, words", [
    (dict(mute=3), "J3 stopped answering"), (dict(mute=5), "J5 stopped answering"),
    (dict(fault=0xA), "J3 switched itself off"), (dict(heat=80), "too hot"),
    (dict(drag=6), "J6 moved too"), (dict(foreign=True), "Another program"),
    (dict(send_fails=2.), "connection failed"),
])
def test_trouble_ends_the_movement(model, faults, words):
    bus = SimBus(model, start(model), **faults)
    result = mm.drive(bus, model, 3)
    assert not result["ok"] and words in result["problem"], result
    if "send_fails" in faults or faults.get("mute") == 3:
        assert result["off"] is False           # not confirmed: the window must warn
    else:
        assert result["off"]
        left_off(bus, 3)


def test_something_in_the_way_is_pushed_only_a_little(model):
    for joint in range(1, 9):
        first = g.movements(model)[joint-1].legs[0]
        begin = start(model)
        bus = SimBus(model, begin)
        bus.faults["wall"] = (joint, begin[joint-1]-bus.zero[joint-1] + .3*first)
        if abs(bus.faults["wall"][1]) < abs(begin[joint-1]-bus.zero[joint-1]):
            continue
        result = mm.drive(bus, model, joint)
        assert not result["ok"] and result["off"] and "did not reach" in result["problem"], (joint, result)
        assert abs(np.array(bus.log)[:, 9:]).max() <= mm.TORQUE_NM[joint-1]+.3
        left_off(bus, joint)


def test_a_motor_that_stays_on_is_reported(model):
    result = mm.drive(SimBus(model, start(model), stuck_on=True), model, 5)
    assert result["off"] is False


def test_running_away_is_cut(model, monkeypatch):
    """A wrong sign or a lost limit: the motor must be off soon after it leaves its range."""
    real = mm.mit
    monkeypatch.setattr(mm, "mit", lambda kind, kp, kd, q, dq, tau: real(kind, 0, 0, 0, 0, 3. if kp else 0))
    bus = SimBus(model, start(model))
    result = mm.drive(bus, model, 3)
    assert not result["ok"] and result["off"]
    assert "further than asked" in result["problem"] or "too fast" in result["problem"]
    left_off(bus, 3)


@pytest.mark.parametrize("change", ["raised", "open", "on"])
def test_nothing_is_switched_on_from_a_bad_start(model, change):
    q = start(model)
    if change == "raised":
        q[3] += 60*g.D
    if change == "open":
        q[7] = -1.2
    bus = SimBus(model, q, friction=100)        # the arm is held there
    bus.on[4] = change == "on"
    result = mm.drive(bus, model, 1)
    assert not result["ok"] and result["off"] and not result["switched_on"] and result["problem"]
    assert {can_id for _, can_id, _ in bus.sent} == {0x7FF}          # only questions were sent


@pytest.mark.parametrize("after", [0., .6, 3., 6.])
def test_stop_at_any_moment(model, after):
    bus = SimBus(model, start(model))
    result = mm.drive(bus, model, 1, alive=lambda: "You pressed Stop." if bus.t >= after else "")
    assert result["problem"] == "You pressed Stop." and result["off"]
    assert bus.t < after+.1 or after == 0.
    left_off(bus, 1)


def test_command_packing_round_trip():
    for kind, _, _ in dm_can.OPENARM_MOTORS:
        pmax, vmax, tmax = dm_can.LIMITS[kind]
        i = next(k for k, m in enumerate(dm_can.OPENARM_MOTORS) if m[0] == kind)
        for values in ((70, 2.75, .4, -.1, 1.2), (0, 0, 0, 0, 0), (40, .3, -1.1, .05, -1.)):
            got = SimBus.unpack(i, mm.mit(kind, *values))
            step = (500/4095, 5/4095, 2*pmax/65535, 2*vmax/4095, 2*tmax/4095)
            assert all(abs(a-b) <= 1.01*s for a, b, s in zip(got, values, step))
        assert SimBus.unpack(i, mm.mit(kind, 0, 0, 0, 0, 1e6))[4] == pytest.approx(tmax)
    # The zero command as openarm_can packs it (offset binary, middle of each range).
    assert mm.mit(dm_can.OPENARM_MOTORS[0][0], 0, 0, 0, 0, 0) == bytes([0x7F, 0xFF, 0x7F, 0xF0, 0, 0, 0x07, 0xFF])


def test_real_bus_is_blocked_in_tests_and_under_the_robot_software(monkeypatch):
    with pytest.raises(mm.Stop, match="blocked"):
        mm.Bus("can0")
    monkeypatch.delenv("OPENARM_NO_MOTION")
    monkeypatch.setattr(mm.socket, "socket", lambda *a: pytest.fail("Unexpected bus access"))
    with pytest.raises(mm.Stop, match="Unknown"):
        mm.Bus("vcan0")
    monkeypatch.setattr(mm, "bus_is_owned", lambda: True)
    with pytest.raises(mm.Stop, match="robot software"):
        mm.Bus("can0")


@pytest.fixture
def program(monkeypatch, tmp_path):
    """The real separate program and pipe, with simulated motors in real time."""
    script = tmp_path/"simulated.py"
    log = tmp_path/"off.json"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        sys.path[:0] = [{str(ROOT)!r}, {str(ROOT/'tests')!r}]
        import numpy as np
        from pipeline import motor_move as mm, zero_guide as g
        from sim_motors import SimBus
        model = g.load_model("left")
        q = np.r_[model.guide_rest, 0.]
        q[1] -= 3*g.D
        bus = SimBus(model, q, real_time=True)
        code = mm.main(bus=lambda iface: bus)
        json.dump([bool(bus.on.any()), bus.t], open({str(log)!r}, "w"))
        sys.exit(code)
    """))
    monkeypatch.setattr(mm.Mover, "command", [sys.executable, str(script)])
    return log


def follow(mover, until=lambda m: m.get("done"), seconds=30):
    messages, end = [], time.monotonic()+seconds
    while time.monotonic() < end:
        for m in mover.poll():
            messages.append(m)
            if until(m):
                return messages
        time.sleep(.05)
    pytest.fail("No answer from the motor program")


def ended(program, seconds=5):
    end = time.monotonic()+seconds
    while time.monotonic() < end:
        if program.exists() and program.read_text():
            return json.loads(program.read_text())
        time.sleep(.05)
    pytest.fail("The motor program did not end")


def test_the_program_moves_and_reports(program):
    result = follow(mm.Mover("left", 4))[-1]
    assert result["ok"] and result["off"], result
    assert ended(program)[0] is False


@pytest.mark.parametrize("how", ["stop", "silence", "closed", "signal"])
def test_the_program_switches_off_when_the_window_is_gone(program, how):
    mover = mm.Mover("left", 1)
    follow(mover, lambda m: "q" in m)
    if how == "stop":
        mover.stop()
    elif how == "closed":
        mover.program.stdin.close()
    elif how == "signal":
        os.kill(mover.program.pid, signal.SIGTERM)
    on, _ = ended(program, 4)
    assert on is False
    result = follow(mover)[-1]
    assert not result["ok"] and result["off"]
    assert {"stop": "pressed Stop", "silence": "stopped responding", "closed": "window closed",
            "signal": "Stopped"}[how] in result["problem"]


def test_the_shipped_program_starts_and_is_blocked_here():
    result = follow(mm.Mover("left", 1))[-1]
    assert "blocked" in result["problem"] and not result["switched_on"]


def test_a_crashed_program_counts_as_maybe_on(monkeypatch):
    monkeypatch.setattr(mm.Mover, "command", [sys.executable, "-c", "raise SystemExit(3)"])
    result = follow(mm.Mover("left", 1))[-1]
    assert result["off"] is False and "unexpectedly" in result["problem"]
