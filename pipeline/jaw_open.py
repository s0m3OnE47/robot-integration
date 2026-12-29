"""Open the left jaw for the air check, slowly and with little force. No ROS here, and no arm joint is ever commanded.

Both arms hang and hold. The gripper has no speed or force setting: its force is the motor's stiffness times how far the
command lies ahead of the fingers. So the command goes ahead in small steps and never further than the least grip force
that Studio already uses. When the program is killed, the fingers stop at the last small step.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import air_observation as obs, air_path as air, air_return, hand_correction, unfold
from .autonomy import FINGER_MAX_M, FINGER_N_PER_M
from .marker_calib import CLOSE_SPEED, GRIP_N
from .table_guard import GuardError, StaticScene, check_trajectory

NEED_MM = 84.                                   # what the air check needs, read from the live joint
SPEED, PERIOD = CLOSE_SPEED, .1                 # m/s per finger, s: the speed of the supervised closing
OPEN_M = .0435                                  # per finger: 87 mm. The air check refuses a reading over 88 mm
REACH_M = GRIP_N[0] / FINGER_N_PER_M            # the command is never further ahead of the finger: 10 N
LIMIT_S = 25.                                   # the whole stroke takes about 11 s
TOUCH_M = .001                                  # as in moveit_client, which needs ROS: the controller's goal tolerance
STILL_M, BLOCKED = .0003, 5                     # less than this in so many steps in a row means that the finger does not move


class Stalled(GuardError):
    """The fingers stopped before the jaw was open."""


def widen(io, check):
    """Step the command ahead of the live finger until the jaw is open. Returns the last command and finger position."""
    q = first = command = io.finger()
    seen, began = [q], io.clock()
    while True:
        check()
        if io.clock() - began > LIMIT_S:
            raise GuardError(f"The jaw took longer than {LIMIT_S:.0f} s. It is at {2000*q:.1f} mm")
        command = float(np.clip(min(command + SPEED*PERIOD, q + REACH_M), 0., OPEN_M))
        q, last = io.step(command), q
        if not np.isfinite(q) or abs(q - last) > REACH_M + TOUCH_M or q < first - TOUCH_M:
            raise GuardError("The jaw reading jumped or went the wrong way")
        seen.append(q)
        if len(seen) > BLOCKED and max(seen[-BLOCKED-1:]) - min(seen[-BLOCKED-1:]) < STILL_M:
            if 2000*q < NEED_MM:
                raise Stalled(f"The jaw stopped at {2000*q:.1f} mm and needs {NEED_MM:.0f} mm. Something may block it. Look "
                              "at the fingers, do not reach in while the motors are on")
            return command, q


def ease(io):
    """Take the push away: the command goes to where the finger is. At most one small step."""
    io.step(float(np.clip(io.finger(), 0., FINGER_MAX_M)))


def room(scene, start, collision, *, stopped=lambda: False):
    """Both hanging arms, with every jaw width from now to fully open, against the desk and each other."""
    model = unfold.arm_model()
    if model.correction is None or hand_correction.require_whole() != hand_correction.CORRECTED:
        raise GuardError("Need the complete left-hand correction")
    air.right_arm_room(scene, start)
    high = air.high(scene)
    report = check_trajectory(high, model, np.array([start.left, unfold.settled(model, start.held)]), name="open")
    if not report.ok or min(report.room_m.values()) < scene.clearance.transit_m:
        raise GuardError(report.reason or "Hanging left hand too close to the desk")
    jaw = max(start.jaw_mm, 0.) / 2000
    rows = []
    for f in np.linspace(jaw, FINGER_MAX_M, max(2, int(np.ceil((FINGER_MAX_M-jaw)/.002)) + 1)):
        rows.append(("open", float(f), start.held, start.right_jaw_mm/2000, start.right_held))
        rows += [("open_"+fit.name, float(f), model.link_joints(start.left, fit), start.right_jaw_mm/2000, start.right)
                 for fit in model.correction.fits]
    if stopped() or collision(high, rows) != len(rows) or stopped():
        raise GuardError("Incomplete or interrupted two-arm collision check")
    return dict(room_mm={k: round(v*1000, 2) for k, v in report.room_m.items()}, paired_states=len(rows))


def open_jaw(io):
    """One supervised GO. It ends as open only when a new resting reading says 84 to 88 mm and both arms still hang."""
    evidence = dict(result="incomplete", desks=[])
    model, original = unfold.arm_model(), StaticScene.load()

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

    def read(any_width):
        check()
        p = io.posture(any_width=any_width)
        p.validate(original, any_width=any_width)
        check()
        air_return.right_hangs(p)
        if not air_return.hangs(p, model):
            raise GuardError("The left arm does not hang. Lower it first")
        return p

    try:
        check()
        start = read(True)
        evidence["start"] = obs.snapshot(start)
        normal, saved_low = obs.saved_heights(io)
        low = sample(obs.low_start, saved_low)
        io.require_low_desk(low)                         # from here on every live camera check watches this height
        if start.jaw_mm >= NEED_MM:
            start.validate(original)
            evidence.update(result="already_open", jaw_mm=start.jaw_mm)
            io.jaw(start.jaw_mm)
            save()
            return evidence
        world = air.table(original, obs.upper_top_mm(low))
        evidence["room"] = io.watched(lambda: room(world, start, io.collisions, stopped=io.stopped))
        save()
        answer = io.ask("open", f"The left jaw is {max(start.jaw_mm, 0):.0f} mm open. It opens slowly to about 87 mm. No arm "
                        "joint is commanded, both arms go on hanging. Look at the left gripper: nothing is in it, on it or "
                        "beside its fingers. An object in it would fall. Keep your hands away.", {})
        check()
        if not obs.valid_go("open", answer):
            raise GuardError("GO required, with the empty jaw confirmed")
        obs.unchanged(start, read(True), start.held, start.left)
        sample(obs.desk, low)
        evidence["stage"] = "open"
        save()
        try:
            io.begin(start)
            command, q = widen(io, check)
            if command - q >= TOUCH_M:
                ease(io)
        except Stalled:
            ease(io)
            raise
        finally:
            io.end()                                     # nothing sent stays active, also after a Stop or a fault
        now = read(False)
        obs.unchanged(replace(start, jaw_mm=now.jaw_mm), now, start.held, start.left)
        sample(obs.desk, low)
        evidence.update(result="open", jaw_mm=now.jaw_mm, end=obs.snapshot(now))
        io.jaw(now.jaw_mm)
        save()
        return evidence
    except Exception as exc:
        evidence.update(result="incomplete", reason=str(exc))
        io.record(evidence)
        raise
