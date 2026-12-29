"""A single open-hand observation, from hanging and back. No ROS or actuator interface.

Plan once, on the desk where it is. The desk does not travel during a run. The
only return is the verified reverse path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import hand_correction, hold_start, unfold
from .curobo_pick import MOVEIT_ACC_LIMITS, MOVEIT_VEL_LIMITS
from .droop import GravityModel, LEFT_JOINTS, is_normal_branch
from .table_guard import StaticScene, GuardError, check_joint_limits, check_trajectory, workspace_zmin

SPEED = 0.05
STANDOFF = 0.075
# Home stop of this route only, 50 mm nearer to the robot than unfold.DEFAULT_HOME_XYZ, which pickup and the other tools
# keep. From there the hand stays clear of the desk patch that the live camera check needs (docs/AIR_OBSERVATION.md).
HOME_XYZ = (0.25, 0.30, 0.30)
NAMES = ("unfold", "edge", "above_home", "home", "approach")
BACK = ("back_to_home", "raise", "back_over_edge", "fold", "lower")


@dataclass(frozen=True)
class Posture:
    left: np.ndarray
    held: np.ndarray
    right: np.ndarray
    right_held: np.ndarray
    jaw_mm: float
    right_jaw_mm: float

    def validate(self, scene, any_width=False):
        """``any_width``: only for opening the left jaw, which starts wherever it is. A closed one may read just under 0."""
        for arm, positions in (("left", (self.left, self.held)), ("right", (self.right, self.right_held))):
            bounds(scene, unfold.arm_model(arm), np.array(positions))
        if not ((-1 if any_width else 84) <= self.jaw_mm <= 88 and 0 <= self.right_jaw_mm <= 88):
            raise GuardError(("Need" if any_width else "Need an already open left jaw and") + " two valid measured jaw openings")
        if np.max(abs(self.left - self.held)) > hold_start.MAX_HELD_OFFSET_RAD:
            raise GuardError("Left feedback is too far from its held command")
        if np.max(abs(self.right - self.right_held)) > hold_start.MAX_HELD_OFFSET_RAD:
            raise GuardError("Right feedback is too far from its held command")


def bounds(scene, model, path):
    q = np.asarray(path, float)
    low, high = (v.copy() for v in model.joint_limits())
    if q.ndim != 2 or q.shape[1] != 7 or not len(q) or not np.isfinite(q).all():
        raise GuardError(f"Invalid {model.arm} encoder samples")
    bad = check_joint_limits(scene, model.arm, q)
    if bad:
        raise GuardError(bad)
    for i, name in enumerate(model.joint_names):
        lo, hi = scene.joint_limits.get(name, (None, None))
        if lo is not None:
            low[i] = max(low[i], lo)
        if hi is not None:
            high[i] = min(high[i], hi)
    margin = np.minimum(q-low, high-q)
    if margin.min() < 0:
        _, j = np.unravel_index(margin.argmin(), margin.shape)
        raise GuardError(f"{model.arm} J{j+1} outside encoder limits")
    return float(margin.min())


def table(scene, top_mm):
    if not np.isfinite(top_mm) or scene.frame != "openarm_body_link0" or not scene.measured:
        raise GuardError("Need a measured table in the body frame")
    b = scene.table
    return replace(scene, table=replace(b, center=(*b.center[:2], top_mm / 1000 - b.size[2] / 2)))


@dataclass(frozen=True)
class Leg:
    name: str
    q: np.ndarray
    dt: float

    def reverse(self, name):
        return Leg(name, self.q[::-1].copy(), self.dt)


def segment(name, start, end, step):
    # Quintic smoothstep on a straight line between HELD commands. Its
    # maximum derivatives are 1.875 and 10/sqrt(3) on the unit interval.
    change = np.abs(end - start)
    duration = max(.5, np.max(1.875 * change / (SPEED * np.array(MOVEIT_VEL_LIMITS))),
                   np.max(np.sqrt(10/math.sqrt(3) * change / (SPEED * np.array(MOVEIT_ACC_LIMITS)))))
    n = max(2, math.ceil(1.875 * float(change.max()) / step), math.ceil(duration / .05))
    t = np.linspace(0., 1., n+1)[:, None]
    q = start + (end-start) * t**3 * (10 + t * (6*t - 15))
    q[-1] = end
    return Leg(name, q, float(duration/n))


def from_capture(run: Path, observed_top_mm: float, scene=None):
    """Use the existing deterministic mask sampler. No GPU service, relabelling or stored plan."""
    from .obstacles import load_T_body_cam
    from .perceive import DEFAULT_WORKSPACE, perception_from_run

    if hand_correction.require_whole() != hand_correction.CORRECTED:
        raise GuardError("Observation requires the complete corrected model")
    scene = table(scene or StaticScene.load(), observed_top_mm)
    p = perception_from_run(run, load_T_body_cam(None),
                            box=replace(DEFAULT_WORKSPACE, zmin=workspace_zmin(scene)),
                            table_top_z=scene.table_top_z, scene=scene, only_label="remote control",
                            grasp_source="analytic")
    if not p.candidates or len({c.seg_id for c in p.candidates}) != 1:
        raise GuardError("Need one visible remote with a reachable observation target")
    target = np.array(p.candidates[0].T_base, float)
    if not np.isfinite(target).all() or target[2, 2] > -.999:
        raise GuardError("Expected a top-down observation")
    target[2, 3] += STANDOFF
    return target


def waypoints(model, g):
    """The fixed held commands of the way out: via, raised over the edge, above home, home."""
    home = unfold.home_joints(model, HOME_XYZ)
    above = None if home is None else unfold.above_home_joints(model, HOME_XYZ, home)
    if above is None:
        raise GuardError("Cannot solve home and above-home poses")
    via, edge = (np.array(q) for q in dict(unfold.BACK_ROUTES)["back_two_via"])
    raised = unfold._raised(g, edge, unfold.EDGE_VIA_RAISE_M[0])
    if raised is None:
        raise GuardError("No raised edge solution")
    # Only the intermediate air waypoint. Keep the wrist off its measured
    # negative stop, even with the Dec 28 hanging residual carried forward.
    raised = raised.copy()
    raised[6] += .04
    return via, raised, above, home


def plan(scene, posture, target):
    """No descent, gripping, automatic preparation or alternate side swing."""
    model = unfold.arm_model()
    posture.validate(scene)
    if model.correction is None or hand_correction.require_whole() != hand_correction.CORRECTED:
        raise GuardError("Missing left-hand correction")
    if max(np.linalg.norm(q - unfold.fold_goal(model)) for q in (posture.left, posture.held)) > unfold.AT_HANGING_RAD:
        raise GuardError("Left arm must already hang, elbow inside its limits")
    if not np.isfinite(target).all() or target[2, 3] < scene.table_top_z + STANDOFF:
        raise GuardError("Observation too low")
    g = GravityModel(model=model)
    via, raised, above, home = waypoints(model, g)
    goal, _ = g.compensate(target, q0=home, orient=True)
    if goal is None or not is_normal_branch(goal):
        raise GuardError("No normal-branch observation solution")
    pose = model.tcp_pose(unfold.settled(model, goal))
    if np.linalg.norm(pose[:3, 3] - target[:3, 3]) > .001 or np.linalg.norm(pose[:3, :3]-target[:3, :3]) > .015:
        raise GuardError("Settled hand misses the target")
    way = [posture.held, via, raised, above, home, goal]
    outward = [segment(name, a, b, scene.clearance.max_step_rad) for name, a, b in zip(NAMES, way, way[1:])]
    return outward + [leg.reverse(name) for name, leg in zip(BACK, reversed(outward))]


def desk_sweep(scene, posture, collision):
    """A stationary pair must clear the entire volume swept by a 0 to 120 mm drop.

    Required before any desk travel with the motors on. The air check has none: it
    starts with the desk already low, so it does not call this and claims nothing
    about the travel made by hand while the motors were off.
    """
    box = scene.table
    volume = replace(box, center=(*box.center[:2], box.center[2] - .060),
                     size=(*box.size[:2], box.size[2] + .120))
    sweep = replace(scene, table=volume)
    rows = []
    for arm, q in (("left", posture.left), ("right", posture.right)):
        m = unfold.arm_model(arm)
        r = check_trajectory(sweep, m, [q])
        if not r.ok or r.min_clearance_m < scene.clearance.transit_m:
            raise GuardError("Desk sweep too close to the hanging " + arm + " arm")
        if arm == "left":
            for fit in m.correction.fits:
                rows.append(("desk_" + fit.name, posture.jaw_mm/2000, m.link_joints(q, fit),
                             posture.right_jaw_mm/2000, posture.right))
    if collision(sweep, rows) != 3:
        raise GuardError("Desk sweep incomplete")


def right_arm_room(scene, posture):
    right = unfold.arm_model("right")
    for q in (posture.right, posture.right_held):
        r = check_trajectory(scene, right, [q])
        if not r.ok or r.min_clearance_m < scene.clearance.transit_m:
            raise GuardError("Stationary right arm too close to the table")


def high(scene):
    """The full transit room for every part of the hand, also where a pickup would allow less."""
    room = scene.clearance.transit_m
    return replace(scene, clearance=replace(scene.clearance, palm_m=room, fingertip_m=room))


def check_leg(scene, model, g, posture, leg, residual, measured_start, air):
    """Limits, speed and room of one leg. Returns its report and the poses for the two-arm check.

    ``measured_start``: the measured joints the leg begins from. Feedback, never a command.
    """
    path = leg.q
    if len(path) < 3 or not np.isfinite(leg.dt) or leg.dt <= 0:
        raise GuardError("Invalid time base")
    if (np.max(abs(np.diff(path, axis=0))) > scene.clearance.max_step_rad + 1e-10 or
            np.any(abs(np.diff(path, axis=0)) > leg.dt * SPEED * np.array(MOVEIT_VEL_LIMITS)) or
            np.any(abs(np.diff(path, n=2, axis=0)) > leg.dt**2 * SPEED * np.array(MOVEIT_ACC_LIMITS))):
        raise GuardError("Step, speed or acceleration limit at " + leg.name)
    cmd = bounds(scene, model, path)
    resting = np.array([q - g.predict(q).dq for q in path])
    read = bounds(scene, model, resting)
    # Stress the whole route with the observed start residual as well.
    # This is a sensitivity check, not a bound on tracking or hysteresis.
    stress = resting + residual
    stress_margin = bounds(scene, model, stress)
    sensitivity = check_trajectory(scene, model, stress, name=leg.name + "_residual")
    if not sensitivity.ok or set(sensitivity.room_m) != {"A", "B", "AB"}:
        raise GuardError("Residual check refused " + leg.name)
    readings = resting if measured_start is None else np.vstack([measured_start, resting])
    report = check_trajectory(scene, model, readings, name=leg.name)
    if not report.ok or set(report.room_m) != {"A", "B", "AB"}:
        raise GuardError(report.reason or "Incomplete correction")
    if air and min(report.room_m.values()) < scene.clearance.transit_m:
        raise GuardError("Not enough room for a high observation")
    rows = [(leg.name, posture.jaw_mm/2000, q, posture.right_jaw_mm/2000, posture.right_held) for q in path]
    for q in np.vstack((readings, stress)):
        for fit in model.correction.fits:
            rows.append((leg.name+"_"+fit.name, posture.jaw_mm/2000, model.link_joints(q, fit),
                         posture.right_jaw_mm/2000, posture.right))
    return dict(stress_margin_rad=round(stress_margin, 6),
                stress_room_mm=round(min(sensitivity.room_m.values())*1000, 2),
                room_mm={k: round(v*1000, 2) for k, v in report.room_m.items()},
                command_margin_rad=round(cmd, 6), settled_margin_rad=round(read, 6),
                command_j3_max=round(float(path[:, 2].max()), 6),
                settled_j3_max=round(float(resting[:, 2].max()), 6), samples=len(path)), rows


def verify(scene, posture, legs, collision, *, air=False, stopped=lambda: False):
    """Check the joined path, both endpoints, every sample and both arms, including the return.

    collision(scene, rows) must verify the paired URDF configurations with MoveIt.
    For a reversal we can reuse identical geometric samples after checking the join.
    """
    posture.validate(scene)
    model = unfold.arm_model()
    g = GravityModel(model=model)
    if model.correction is None or tuple(leg.name for leg in legs) != NAMES + BACK:
        raise GuardError("Need the corrected, complete round trip")
    if any(not np.array_equal(x.q, y.q[::-1]) or x.dt != y.dt for x, y in zip(legs[:5], reversed(legs))):
        raise GuardError("Return is not the exact reverse")
    right_arm_room(scene, posture)
    if air:
        scene = high(scene)
    residual = posture.left - unfold.settled(model, posture.held)
    reports, rows = {}, []
    held, measured = posture.held, posture.left
    for leg in legs:
        if stopped():
            raise GuardError("Stopped")
        path = leg.q
        if not np.array_equal(path[0], held):
            raise GuardError("Discontinuous held command at " + leg.name)
        hold_start.check_start(SimpleNamespace(joint_names=LEFT_JOINTS, points=[SimpleNamespace(positions=path[0])]),
                               LEFT_JOINTS, held, measured)
        held = path[-1]
        measured = unfold.settled(model, held)
        if leg.name in BACK:
            reports[leg.name] = reports[NAMES[-1 - BACK.index(leg.name)]].copy()
            continue
        reports[leg.name], checked = check_leg(scene, model, g, posture, leg, residual,
                                               posture.left if leg.name == NAMES[0] else None, air)
        rows += checked
    if stopped() or collision(scene, rows) != len(rows) or stopped():
        raise GuardError("Incomplete or interrupted two-arm collision check")
    return dict(legs=reports, paired_states=len(rows), speed=SPEED, table_mm=round(scene.table_top_z*1000, 2),
                residual_rad=residual.tolist())
