"""Supervised left-hand metrology. No pickup actions, calibration writes or release decision."""
from __future__ import annotations

from dataclasses import asdict
from typing import Protocol

import numpy as np

from . import air_path as air, air_visibility, hand_correction, hand_room, unfold
from .desk_verification import gate_frames, summarize
from .table_guard import GuardError, StaticScene, check_trajectory

POINTS = ("outer", "inner", "motor")
MOTION = {"home", "approach", "return", "lower", "open"}
# The operator statement the camera cannot replace: low, and lowered with the motors off.
LOW_ANSWER = {"low_before_power": True}
# Before the arm moves for the first time. The camera view check draws the hand without a wrist camera or cables.
HOME_ANSWER = {"go": True, "left_hand_clear": True}
# Before the left jaw opens. No sensor can tell that nothing is held in it.
JAW_ANSWER = {"go": True, "jaw_empty": True}
# Where the remote lies, by tape: from the front edge of the desk, and to the robot's left of its centre line.
PLACE = ("from_edge", "left")
TOLERANCE_MM = 10.
# Observation acceptance gates, not measured limits of the physical system.
STILL_RAD = .005
HOLD_RAD = .02
DESK_DRIFT_MM = 5.


class Station(Protocol):
    def stopped(self) -> bool: ...
    def record(self, data: dict) -> None: ...
    def posture(self) -> air.Posture: ...
    def frames(self) -> list[dict]: ...
    def target(self, desk_mm: float) -> np.ndarray: ...
    def collisions(self, scene, rows) -> int: ...
    def ask(self, stage: str, text: str, details: dict) -> dict: ...
    def follow(self, leg: air.Leg) -> None: ...
    def require_low_desk(self, low: dict) -> None: ...
    def watched(self, work): ...
    def view(self) -> tuple: ...


def desk(frames, initial=None, low=None):
    """Independent plane and central patch must each be low, including observed scatter."""
    return gate_frames(frames, initial, low)


def saved_heights(io):
    """The one-time desk setup is the only height reference of a run that starts low. Never optional."""
    setup = getattr(io, "saved_desk", None)
    try:
        for name in ("normal", "low"):
            for key in ("table_mm", "local_mm"):
                values = [float(setup[name][key][k]) for k in ("median", "radius")]
                if not np.isfinite(values).all() or values[1] < 0:
                    raise ValueError
            if np.shape(setup[name]["normal"]) != (3,) or not np.isfinite(setup[name]["normal"]).all():
                raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise GuardError("Need the saved desk setup. Press Initialize desk in Studio once") from exc
    return setup["normal"], setup["low"]


def upper_top_mm(low):
    """The low desk at its upper observed height plus the drift that the live check allows."""
    return max(low[k]["median"]+low[k]["radius"] for k in ("table_mm", "local_mm")) + DESK_DRIFT_MM


def low_start(frames, normal, saved_low):
    """The desk must already be low: 80 to 120 mm under the saved normal height, and at the saved low height."""
    try:
        return desk(frames, normal, saved_low)
    except GuardError as exc:
        raise GuardError(f"The desk is not confirmed at the low height: {exc}. Do not move it now. Stop the robot "
                         "software with both arms hanging, then set the desk display to 846 mm") from exc


def predict(model, posture, d):
    """Vertical distances from the three ruler landmarks to the measured plane, using actual feedback."""
    q = posture.left
    fingers = hand_room.front_ends(model, q, posture.jaw_mm/2000)["B"]
    outer, inner = sorted(fingers.values(), key=lambda x: -x[1])
    if outer[1] - inner[1] < .02:
        raise GuardError("Cannot distinguish outer and inner ends")
    motor = (model.fk(q)["openarm_left_hand"] @ [0, 0, -.031, 1])[:3]
    n = np.array(d["normal"])
    result = {}
    for label, p in zip(POINTS, (outer, inner, motor)):
        xyz = p * 1000
        top = d["table_mm"]["median"] - float(n[:2] @ (xyz[:2]-[450, 0]))/n[2]
        result[label] = float(xyz[2] - top)
    if not np.isfinite(list(result.values())).all() or min(result.values()) <= 0:
        raise GuardError("Invalid height prediction")
    return result


def valid_readings(values):
    return (isinstance(values, dict) and set(values) == set(POINTS)
            and all(type(x) in (float, int) and 0 < x <= 1000 and np.isfinite(x) for x in values.values()))


def compare(expected, values):
    if not valid_readings(values):
        raise GuardError("Three positive ruler readings in millimetres required")
    errors = {k: values[k]-expected[k] for k in POINTS}
    return dict(measured_mm=values, error_mm=errors,
                within_10_mm=all(abs(e) <= TOLERANCE_MM for e in errors.values()))


def valid_go(stage, data):
    """Every move needs its own GO. The first one of a run also needs the operator's word about the left hand."""
    want = JAW_ANSWER if stage == "open" else HOME_ANSWER if stage in ("home", "lower") else {"go": True}
    return isinstance(data, dict) and set(data) == set(want) and all(x is True for x in data.values())


def place(scene, target):
    """Where the tape should find the middle of the remote, in millimetres."""
    x, y = 1000 * np.asarray(target, float)[:2, 3]
    return dict(from_edge=float(x - 1000 * (scene.table.center[0] - scene.table.size[0] / 2)), left=float(y))


def valid_place(data):
    return (isinstance(data, dict) and set(data) == {*PLACE, "measured_before_power"}
            and data["measured_before_power"] is True
            and all(type(data[k]) in (float, int) and -1000 <= data[k] <= 1000 and np.isfinite(data[k]) for k in PLACE))


def compare_place(expected, data):
    """The camera and the tape must put the remote on the same spot. This is the only check that sees a sideways shift.

    A refusal says nothing about where the camera sees the remote, or somebody could type that in on the next try.
    """
    if not valid_place(data):
        raise GuardError("Need both tape readings of the remote, taken before the robot software was started")
    off = {k: data[k] - expected[k] for k in PLACE}
    distance = float(np.hypot(*off.values()))
    if not distance <= TOLERANCE_MM:
        raise GuardError("The tape and the camera do not put the remote on the same spot, 10 mm allowed. Nothing has moved. "
                         "This run is over. Stop the robot software with both arms hanging, measure with the tape again, "
                         "and start again with a new picture. If the new readings are refused too, the camera, the head "
                         "or the desk was moved: do not go on")
    return dict(measured_mm={k: data[k] for k in PLACE}, error_mm=off, distance_mm=distance)


def snapshot(p):
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(p).items()}


def unchanged(start, now, held, reference):
    if (np.max(abs(now.held - held)) > 1e-7 or np.max(abs(now.left - reference)) > STILL_RAD
            or np.max(abs(now.right_held - start.right_held)) > 1e-7
            or np.max(abs(now.right - start.right)) > STILL_RAD
            or abs(now.jaw_mm - start.jaw_mm) > 1 or abs(now.right_jaw_mm - start.right_jaw_mm) > 1):
        raise GuardError("Held command, resting pose or jaw travel changed")


def fly(io, world, model, start, legs, last, read, check, note):
    """One leg after the other, each from a new resting reading, and with the live joints compared after each."""
    for leg in legs:
        check()
        now = read()
        unchanged(start, now, leg.q[0], last.left)
        check()
        io.follow(leg)
        check()
        last = read()
        unchanged(start, last, leg.q[-1], last.left)
        predicted = unfold.settled(model, leg.q[-1])
        if np.max(abs(last.left - predicted)) > HOLD_RAD:
            raise GuardError("Resting joints disagree with prediction")
        guard = check_trajectory(world, model, [last.left], name=leg.name)
        if not guard.ok or min(guard.room_m.values()) < world.clearance.transit_m:
            raise GuardError("Measured clearance too small")
        note(leg, last)
    return last


def observe(io: Station):
    """Only the three separate motion confirmations permit progress. Stop never initiates a return.

    Every step that takes time runs under ``io.watched``, which keeps looking for Stop and at the low desk.
    """
    evidence = dict(result="incomplete", tolerance_mm=TOLERANCE_MM, correction=hand_correction.load().digest,
                    stops={}, desks=[], completed=[], feedback=[])
    model = unfold.arm_model()
    original = StaticScene.load()
    if model.correction is None or hand_correction.require_whole() != hand_correction.CORRECTED:
        raise GuardError("Need the complete left-hand correction")

    def check():
        if io.stopped():
            raise GuardError("Stopped")

    def save():
        io.record(evidence)
        check()

    def sample(gate, reference):
        check()
        frames = io.frames()
        d = gate(frames, normal, reference)
        evidence["desks"].append(dict(summary=d, frames=frames))
        save()
        return d

    def read():
        check()
        p = io.posture()
        p.validate(original)
        check()
        return p

    def ask(stage, text, details=None):
        evidence["stage"] = stage
        save()
        answer = io.ask(stage, text, details or {})
        check()
        if stage in MOTION and not valid_go(stage, answer):
            raise GuardError("Separate GO required" + (", with the left hand confirmed clear" if stage == "home" else ""))
        return answer

    def follow(legs, last):
        return fly(io, world, model, start, legs, last, read, check, lambda leg, now: (
            evidence["completed"].append(leg.name), evidence["feedback"].append(snapshot(now)), save()))

    def ruler(stage, p):
        d = sample(desk, low)
        rest = read()
        unchanged(start, rest, p.held, p.left)
        expected = predict(model, rest, d)
        stop = dict(posture=snapshot(rest), table=d, prediction_mm=expected)
        evidence["stops"][stage] = stop
        save()
        values = ask("read_"+stage, "Arm holding at " + stage + ". With everyone clear of the arm, read the "
                     "fixed scales at both rounded front centres and the motor centre. Outer is farther left "
                     "from the robot's viewpoint. Enter millimetres. Do not move the desk.", dict(prediction_mm=expected))
        stop.update(compare(expected, values))
        save()
        return stop["within_10_mm"]

    try:
        check()
        normal, saved_low = saved_heights(io)
        evidence["saved_desk"] = dict(normal=normal, low=saved_low)
        # The desk was lowered while the motors were off. That travel is outside this
        # software and is not verified here. No desk travel is part of this run, so
        # the first look already has to find the desk low.
        low = sample(low_start, saved_low)
        # From here on every live camera check, also while waiting for the operator,
        # keeps the measured plane and central patch inside this low window.
        io.require_low_desk(low)
        start = read()
        evidence["start"] = snapshot(start)
        if ask("desk", "The camera sees the desk at the low height. Confirm that the desk display shows 846 mm and that "
               "the desk was lowered before the motors were switched on. From now on nobody moves the desk until both "
               "arms hang and the motors are off. If any of this is not true, press Stop.") != LOW_ANSWER:
            raise GuardError("Low desk before power not confirmed")
        unchanged(start, read(), start.held, start.left)
        top = low["table_mm"]["median"]
        scene = air.table(original, top)
        target = io.target(top)
        check()
        unchanged(start, read(), start.held, start.left)
        # The camera cannot see that it was turned or shifted sideways. The tape can. It was used before the motors
        # were switched on, so nobody reaches in now. No leg can start before the separate GO further down.
        # Nobody may see the camera's own numbers before the answer: not on the page, not in the record. After a refusal
        # the record holds only the tape readings, and the run is over, so the next try needs a new picture.
        spot = place(scene, target)
        readings = ask(
            "place", "The camera has found the remote. Enter the two tape readings of its middle that you took before you "
            "started the robot software. Do not reach in to measure now. If you have no readings or the remote was "
            "touched since, press Stop.")
        if valid_place(readings):
            evidence["place"] = dict(measured_mm={k: readings[k] for k in PLACE}, within_10_mm=False)
        compared = compare_place(spot, readings)
        evidence["place"] = dict(compared, prediction_mm=spot, within_10_mm=True)
        save()
        unchanged(start, read(), start.held, start.left)
        # Guard the low desk at its upper observed height plus allowed drift.
        world = air.table(scene, upper_top_mm(low))

        def prepare():
            legs = air.plan(scene, start, target)
            # The approach would be cancelled with the arm raised if the arm hid the desk from the camera.
            view = air_visibility.check(*io.view(), low, start, legs, stopped=io.stopped)
            return legs, view, air.verify(world, start, legs, io.collisions, air=True, stopped=io.stopped)

        legs, evidence["view"], evidence["low"] = io.watched(prepare)
        check()
        unchanged(start, read(), start.held, start.left)
        ask("home", "Low desk confirmed. Clear all scales and people from the sweep. Look at the left hand from where you "
            "stand: nothing may stick out 30 mm or more sideways. GO to home only.",
            evidence["low"])
        sample(desk, low)
        home = follow(legs[:4], start)
        passed = ruler("home", home)
        last, back = home, legs[6:]
        if passed:
            ask("approach", "Home passed. Desk stays low. Clear scales and people. GO to the open-hand observation.")
            sample(desk, low)
            last = follow(legs[4:5], home)
            passed = ruler("approach", last)
            back = legs[5:]
        ask("return", ("Readings agree. " if passed else "Outside 10 mm. Check failed. ") +
            "Do not move the desk. Remove scales. Clear the sweep. GO for the checked return to hanging only.")
        sample(desk, low)
        end = follow(back, last)
        if np.linalg.norm(end.left - unfold.fold_goal(model)) > unfold.AT_HANGING_RAD:
            raise GuardError("Hanging feedback not confirmed")
        evidence.update(result="within_tolerance" if passed else "miss", hanging=True)
        save()
        return evidence
    except Exception as exc:
        evidence.update(result="incomplete", reason=str(exc))
        io.record(evidence)
        raise
