"""Supervised left-hand metrology. No pickup actions, calibration writes or release decision."""
from __future__ import annotations

from dataclasses import asdict
from typing import Protocol

import numpy as np

from . import air_path as air, hand_correction, hand_room, unfold
from .desk_verification import summarize
from .table_guard import GuardError, StaticScene, check_trajectory

POINTS = ("outer", "inner", "motor")
MOTION = {"home", "approach", "return"}
NORMAL_MM = 247.
DROP_MM = 100.
MIN_DROP_MM = 80.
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
    def target(self, normal_mm: float) -> np.ndarray: ...
    def collisions(self, scene, rows) -> int: ...
    def ask(self, stage: str, text: str, details: dict) -> dict: ...
    def follow(self, leg: air.Leg) -> None: ...


def desk(frames, initial=None, low=None):
    """Independent plane and central patch must each see the drop, including observed scatter."""
    if len(frames) != 5 or any(len(f["slope"]) != 2 or not np.isfinite(
            [f["table_mm"], f["local_mm"], f["tilt_deg"], f["rms_mm"], *f["slope"]]).all()
            for f in frames):
        raise GuardError("Need five valid camera measurements")
    d = summarize(frames, -DROP_MM if initial else 0, initial)
    if (max(f["rms_mm"] for f in frames) > 4 or max(f["tilt_deg"] for f in frames) > 2 or
            abs(d["local_mm"]["median"] - d["table_mm"]["median"]) > DESK_DRIFT_MM or
            d.get("normal_change_deg", 0) > 1):
        raise GuardError("Unstable, tilted or obstructed desk patch")
    for key in ("table_mm", "local_mm"):
        x = d[key]
        if x["span"] > DESK_DRIFT_MM:
            raise GuardError("Desk is not stationary")
        if initial is None:
            if abs(x["median"] - NORMAL_MM) + x["radius"] > DESK_DRIFT_MM:
                raise GuardError("Normal desk height not verified. End this check with the arm hanging")
        elif (-x["change"] - x["observed_uncertainty"] < MIN_DROP_MM or
              -x["change"] + x["observed_uncertainty"] > 120):
            raise GuardError("Camera must confirm a drop of 80 to 120 mm including observed scatter")
        if low and abs(x["median"] - low[key]["median"]) + low[key]["radius"] + x["radius"] > DESK_DRIFT_MM:
            raise GuardError("Desk height changed during the check")
    return d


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


def snapshot(p):
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(p).items()}


def unchanged(start, now, held, reference):
    if (np.max(abs(now.held - held)) > 1e-7 or np.max(abs(now.left - reference)) > STILL_RAD
            or np.max(abs(now.right_held - start.right_held)) > 1e-7
            or np.max(abs(now.right - start.right)) > STILL_RAD
            or abs(now.jaw_mm - start.jaw_mm) > 1 or abs(now.right_jaw_mm - start.right_jaw_mm) > 1):
        raise GuardError("Held command, resting pose or jaw travel changed")


def observe(io: Station):
    """Only the three separate motion confirmations permit progress. Stop never initiates a return."""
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

    def sample(initial=None, low=None):
        check()
        frames = io.frames()
        d = desk(frames, initial, low)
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
        if stage in MOTION and answer != {"go": True}:
            raise GuardError("Separate GO required")
        return answer

    def follow(legs, last):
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
            evidence["completed"].append(leg.name)
            evidence["feedback"].append(snapshot(last))
            save()
        return last

    def ruler(stage, p):
        d = sample(normal, low)
        rest = read()
        unchanged(start, rest, p.held, p.left)
        expected = predict(model, rest, d)
        stop = dict(posture=snapshot(rest), table=d, prediction_mm=expected)
        evidence["stops"][stage] = stop
        save()
        values = ask("read_"+stage, "Arm holding at " + stage + ". With everyone clear of the arm, read the "
                     "fixed scales at both rounded front centres and the motor centre. Outer is farther left "
                     "from the robot's viewpoint. Enter millimetres. Keep the desk low.", dict(prediction_mm=expected))
        stop.update(compare(expected, values))
        save()
        return stop["within_10_mm"]

    try:
        check()
        start = read()
        evidence["start"] = snapshot(start)
        normal = sample()
        top = normal["table_mm"]["median"]
        scene = air.table(original, top)
        target = io.target(top)
        check()
        unchanged(start, read(), start.held, start.left)
        legs = air.plan(scene, start, target)
        evidence["normal"] = air.verify(scene, start, legs, io.collisions, stopped=io.stopped)
        check()
        air.desk_sweep(scene, start, io.collisions)
        unchanged(start, read(), start.held, start.left)
        if ask("desk", "Arm hanging. Check desk travel and clear the sweep. Lower the desk by 100 mm. "
               "Keep it low until hanging is confirmed. Verify with the camera when stationary.",
               evidence["normal"]) != {"lowered": True}:
            raise GuardError("Desk change not confirmed")
        low = sample(normal)
        unchanged(start, read(), start.held, start.left)
        # Guard the low desk at its upper observed height plus allowed drift.
        high = max(low[k]["median"]+low[k]["radius"] for k in ("table_mm", "local_mm")) + DESK_DRIFT_MM
        world = air.table(scene, high)
        evidence["low"] = air.verify(world, start, legs, io.collisions, air=True, stopped=io.stopped)
        ask("home", "Low desk confirmed. Clear all scales and people from the sweep. GO to home only.",
            evidence["low"])
        sample(normal, low)
        home = follow(legs[:4], start)
        passed = ruler("home", home)
        last, back = home, legs[6:]
        if passed:
            ask("approach", "Home passed. Desk stays low. Clear scales and people. GO to the open-hand observation.")
            sample(normal, low)
            last = follow(legs[4:5], home)
            passed = ruler("approach", last)
            back = legs[5:]
        ask("return", ("Readings agree. " if passed else "Outside 10 mm. Check failed. ") +
            "Keep desk low and remove scales. Clear the sweep. GO for the checked return to hanging only.")
        sample(normal, low)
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
