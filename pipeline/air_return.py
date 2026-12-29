"""The checked way down after a Stop of the air check, from wherever the arm stands now. No ROS, no actuator interface.

The desk is low and stays there. The way starts at the live joints and at the command the motors hold now, never at the
last command of the stopped run. It joins the known route home, above home, over the edge, behind the robot, hanging,
and only goes on towards hanging or a step back up. Every room, speed and joint limit is the one of the air check. When
no way passes, the answer is a refusal and nothing moves.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import air_observation as obs, air_path as air, air_visibility, hand_correction, hold_start, unfold
from .arm_release import raised as not_hanging
from .droop import GravityModel, LEFT_JOINTS
from .table_guard import GuardError, StaticScene

# Stops of the route in the order of the way down, and the leg that ends there.
STOPS = (("home", "return_home"), ("above_home", "return_up"), ("edge", "return_edge"),
         ("via", "return_behind"), ("hanging", "return_down"))
BY_HAND = ("The arm stays where it is and the motors keep holding it. Nobody moves the desk. To bring it down by hand: one "
           "person stands beside the arm, never under it, and carries it with both hands, one under the upper arm and one "
           "under the forearm. Only when they say they carry the full weight, a second person switches the arm power off. "
           "The arm then goes limp. They lower it slowly, clear of the desk and its edge, until it hangs. "
           "Then press Stop robot and follow what it says")


class NoWay(GuardError):
    """No checked way down from here."""


def right_hangs(posture):
    q = {f"openarm_right_joint{i+1}": float(v) for i, v in enumerate(posture.right)}
    if not_hanging(q):
        raise GuardError("The right arm does not hang")


def hangs(posture, model=None):
    goal = unfold.fold_goal(model or unfold.arm_model())
    return max(np.linalg.norm(q - goal) for q in (posture.left, posture.held)) <= unfold.AT_HANGING_RAD


def resting(posture, limit):
    """Only its own weight may pull the arm off the held command. A hand, a cable or the desk under it must refuse."""
    off = np.max(abs(posture.left - unfold.settled(unfold.arm_model(), posture.held)))
    if not off <= limit:
        raise NoWay(f"The arm does not rest where its own weight would leave it ({np.degrees(off):.1f} degrees off, "
                    f"{np.degrees(limit):.1f} allowed). Something touches it, holds it or a motor is not holding. Let go "
                    "of the arm and look, then try again")


def nearest(points, q):
    """Index of the route stop that ends the piece of route closest to ``q``. 0: still before home."""
    best, where = np.inf, 0
    for i, (a, b) in enumerate(zip(points, points[1:])):
        d = b - a
        t = float(np.clip((q - a) @ d / (d @ d), 0, 1))
        gap = float(np.linalg.norm(a + t * d - q))
        if gap < best - 1e-9:
            best, where = gap, (0 if i == 0 and t <= 0 else i + 1)
    return where


def candidates(scene, posture):
    """The ways to try, best first: straight on along the route, else first one or more stops back up."""
    model = unfold.arm_model()
    via, edge, above, home = air.waypoints(model, GravityModel(model=model))
    points = [home, above, edge, via, unfold.fold_goal(model)]
    first = nearest(points, posture.held)
    for i in range(first, -1, -1):
        legs, held = [], posture.held
        for (_, name), q in list(zip(STOPS, points))[i:]:
            legs.append(air.segment(name, held, q, scene.clearance.max_step_rad))
            held = q
        yield legs


def verify(scene, posture, legs, collision, view, *, stopped=lambda: False):
    """The checks of the air check, one way: from the live joints down to hanging, every sample, both arms, camera view."""
    posture.validate(scene)
    model = unfold.arm_model()
    g = GravityModel(model=model)
    names = [name for _, name in STOPS]
    if model.correction is None or hand_correction.require_whole() != hand_correction.CORRECTED:
        raise GuardError("Need the complete left-hand correction")
    if not legs or [leg.name for leg in legs] != names[-len(legs):]:
        raise GuardError("Need the whole way to hanging")
    if not np.array_equal(legs[-1].q[-1], unfold.fold_goal(model)):
        raise GuardError("The way does not end hanging")
    right_hangs(posture)
    air.right_arm_room(scene, posture)
    scene = air.high(scene)
    residual = posture.left - unfold.settled(model, posture.held)
    reports, rows, held, measured = {}, [], posture.held, posture.left
    for i, leg in enumerate(legs):
        if stopped():
            raise GuardError("Stopped")
        if not np.array_equal(leg.q[0], held):
            raise GuardError("Discontinuous held command at " + leg.name)
        hold_start.check_start(SimpleNamespace(joint_names=LEFT_JOINTS, points=[SimpleNamespace(positions=leg.q[0])]),
                               LEFT_JOINTS, held, measured)
        reports[leg.name], checked = air.check_leg(scene, model, g, posture, leg, residual,
                                                   posture.left if i == 0 else None, True)
        rows += checked
        held = leg.q[-1]
        measured = unfold.settled(model, held)
    seen = air_visibility.check_way(view, posture, legs, stopped=stopped)
    if stopped() or collision(scene, rows) != len(rows) or stopped():
        raise GuardError("Incomplete or interrupted two-arm collision check")
    return dict(legs=reports, view=seen, paired_states=len(rows), speed=air.SPEED,
                table_mm=round(scene.table_top_z*1000, 2), residual_rad=residual.tolist())


def plan_down(scene, posture, collision, view, *, stopped=lambda: False):
    """The first way that passes every check, or NoWay. No limit is changed between the tries."""
    why = []
    for legs in candidates(scene, posture):
        try:
            return legs, verify(scene, posture, legs, collision, view, stopped=stopped)
        except (GuardError, hold_start.StartError) as exc:
            if stopped():
                raise
            why.append(str(exc))
    raise NoWay("No checked way down from here: " + why[0].rstrip("."))


def bring_down(io):
    """One supervised GO from the live joints to hanging. A Stop or a refusal never starts another move."""
    evidence = dict(result="incomplete", correction=hand_correction.load().digest, desks=[], completed=[], feedback=[])
    model = unfold.arm_model()
    original = StaticScene.load()
    if model.correction is None or hand_correction.require_whole() != hand_correction.CORRECTED:
        raise GuardError("Need the complete left-hand correction")
    up = False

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

    try:
        check()
        start = read()
        evidence["start"] = obs.snapshot(start)
        if hangs(start, model):
            right_hangs(start)
            evidence.update(result="already_hanging", hanging=True)
            save()
            return evidence
        up = True
        io.raised()                                      # Studio treats the arm as raised from here, also after a restart
        right_hangs(start)
        normal, saved_low = obs.saved_heights(io)
        evidence["saved_desk"] = dict(normal=normal, low=saved_low)
        try:
            low = sample(obs.desk, saved_low)
        except GuardError as exc:
            check()
            raise NoWay(f"The desk is not confirmed at the low height: {exc}") from exc
        # From here on every live camera check, also while waiting for GO and on every leg, watches this height.
        io.require_low_desk(low)
        resting(start, obs.HOLD_RAD)
        obs.unchanged(start, read(), start.held, start.left)
        world = air.table(original, obs.upper_top_mm(low))

        def prepare():
            view = air_visibility.View(*io.view(), low, start.jaw_mm)
            return plan_down(world, start, io.collisions, view, stopped=io.stopped)

        legs, evidence["plan"] = io.watched(prepare)
        check()
        obs.unchanged(start, read(), start.held, start.left)
        evidence["stage"] = "lower"
        save()
        answer = io.ask("lower", "A checked way down was found, with the desk staying low. The left arm moves in "
                        f"{len(legs)} parts, one after the other, until it hangs. Nobody touches the arm or the desk. Clear "
                        "scales and people from the sweep, also behind the robot. Look at the left hand from where you stand: "
                        "nothing may stick out 30 mm or more sideways. One GO for the whole way down.", evidence["plan"])
        check()
        if not obs.valid_go("lower", answer):
            raise GuardError("GO required, with the left hand confirmed clear")
        sample(obs.desk, low)
        end = obs.fly(io, world, model, start, legs, start, read, check, lambda leg, now: (
            evidence["completed"].append(leg.name), evidence["feedback"].append(obs.snapshot(now)), save()))
        if np.linalg.norm(end.left - unfold.fold_goal(model)) > unfold.AT_HANGING_RAD:
            raise GuardError("Hanging feedback not confirmed")
        evidence.update(result="hanging", hanging=True)
        save()
        return evidence
    except Exception as exc:
        evidence.update(result="incomplete", reason=str(exc))
        io.record(evidence)
        if up and isinstance(exc, NoWay):
            raise NoWay(f"{exc}. {BY_HAND}") from exc
        raise
