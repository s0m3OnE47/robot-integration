"""Weighing poses and the small bidirectional measurement path."""
import numpy as np

from .droop import NOMINAL_KP, solve_ik
from .held_weight import CAP_KG, equilibrium, held_weight
from .joint_calib import reference_work_pose
from .marker_calib import SERIES_CLEARANCE_M, FINGER_NOTHING
from .motor_specs import RATED
from .table_guard import (GuardError, arm_points, check_joint_limits, densify,
                          joint_trajectory_positions, resolve_scene)


def weigh_pose(model, pose):
    if pose == "level":
        return vertical(model, reference_work_pose(model), .025)
    if pose != "down":
        raise ValueError("Unknown weighing pose")
    # Above the example table pose. Allow for the loaded hand and the carried object.
    q = np.radians([-16., -55., 72., 100., -74., -22., -80.])
    return q if model.arm == "left" else q * [-1, -1, -1, 1, -1, -1, 1]


def vertical(model, command, dz):
    """A nearby command, shifting only the tool's height. No speed changes."""
    T = model.tcp_pose(command).copy()
    T[2, 3] += dz
    goal = solve_ik(model, T, q0=command)
    if goal is None or max(abs(goal-command)) > .20:
        raise GuardError("No nearby vertical solution")
    return goal


class LoadGuard:
    """Additional checks on the actual joined trajectory, after the normal guard.

    Screen both empty and fully loaded equilibrium for the entire dense path.
    The object is enclosed by a sphere about its estimated centre.
    """
    def __init__(self, guard, centre=(0, 0, 0), radius=.04):
        self.guard = guard
        self.model = guard.model
        self.centre = np.array(centre, dtype=float)
        self.radius = float(radius)
        if (self.centre.shape != (3,) or not np.isfinite(self.centre).all()
                or not np.isfinite(radius) or radius <= 0):
            raise ValueError("Missing object envelope")
        self.cap = 0.
        self.minimum = None
        self.check_body = None

    def check(self, commands):
        scene = resolve_scene(self.guard.scene)
        m = self.model
        points, _ = densify(np.atleast_2d(commands), scene.clearance.max_step_rad)
        lo, hi = m.joint_limits()
        low = np.inf
        for command in points:
            if not np.all((lo <= command) & (command <= hi)) or check_joint_limits(scene, m.arm, [command]):
                raise GuardError("Unsafe weighing command")
            for kg in (0., self.cap):
                q = equilibrium(m, command, kg, self.centre)
                if check_joint_limits(scene, m.arm, [q]) or not np.all((lo <= q) & (q <= hi)):
                    raise GuardError("Loaded resting pose outside joint limits")
                if np.any(abs((command-q)*NOMINAL_KP) >= RATED):
                    raise GuardError("Loaded pose reaches a rated motor limit")
                if self.check_body and not self.check_body(q):
                    raise GuardError("The planner cannot clear the loaded body and the other arm")
                pts, radii, _, _ = arm_points(m, q)
                T = m.tcp_pose(q)
                centre = T[:3, 3] + T[:3, :3] @ self.centre
                dist = scene.min_sdf(np.vstack((pts, centre)))[0] - np.r_[radii, self.radius]
                low = float(min(low, min(dist)))
                if not np.isfinite(dist).all() or low < SERIES_CLEARANCE_M:
                    raise GuardError(f"Loaded arm or object clearance {low*1000:.1f} mm. Need 80 mm")
        self.minimum = low

    def __call__(self, name, traj):
        report = self.guard(name, traj)
        if self.cap:
            self.check(joint_trajectory_positions(traj, self.model.arm))
        return report


def sweep(model, mid):
    """Read at exactly the same command approached from both directions."""
    return [vertical(model, mid, -.008), mid, vertical(model, mid, .008), mid]


def require_sample(sample, start=None):
    import time
    if sample is None:
        raise GuardError("No motor feedback")
    if why := sample.problem(time.monotonic()):
        raise GuardError(why)
    if start is not None and (sample.finger is None or abs(sample.finger - start) > .001):
        raise GuardError("Grip changed. Hold still and check the object")
    if np.any(abs(sample.tau) >= RATED):
        raise GuardError("Rated motor torque reached. Hold still and support the load")
    return sample


def measure(ex, guard, read, ask, *, mode, empty=None, fit=None, scene_ok=lambda: True):
    """Run with a SafeExecutor or its offline stand-in. No automatic opening on refusal."""
    from .marker_calib import CLOSE_SPEED, GRIP_N, RISE_XYZ
    from .pickup_guard import require_pickup

    if mode not in ("empty", "hand", "pickup"):
        raise ValueError("Unknown weighing mode")
    if mode == "pickup":
        require_pickup(guard.model.arm)
    if mode != "empty" and (not empty or not all(p in empty for p in CAP_KG)):
        raise GuardError("Take both empty references first")
    model = guard.model
    if empty:
        for key in CAP_KG:
            pair = empty[key]
            if len(pair) != 2 or any(
                    r.command is None or r.problem(None) or r.temperature is None or
                    np.max(abs(r.command - weigh_pose(model, key))) > .005 for r in pair):
                raise GuardError("Empty reading does not match this pose. Repeat it")

    def go(text):
        if not scene_ok() or not ask(text):
            raise GuardError("No scene or no GO. Hold position")
    def move(command, phase):
        if not scene_ok():
            raise GuardError("Table missing from the planner")
        ex.move_joints(phase, list(command))

    def passes(pose, start=None):
        readings = []
        for i, q in enumerate(sweep(model, weigh_pose(model, pose))):
            move(q, f"weigh {pose} {i+1}")
            r = require_sample(read(), start)
            if r.command is None or np.max(abs(r.command - q)) > .005:
                raise GuardError("Controller did not reach the weighing pose")
            if i in (1, 3):
                readings.append(r)
        return tuple(readings)

    if mode == "empty":
        go("Check that the gripper is empty. The arm rises and visits two poses. Keep clear")
        ex.unfold_if_needed(RISE_XYZ)
        move(reference_work_pose(model), "empty loading pose")
        if not ex.open_gripper():
            raise GuardError("Could not open the empty gripper")
        refs = {}
        for pose in ("down", "level"):
            guard.cap = 0.
            move(weigh_pose(model, pose), f"empty transit {pose}")
            guard.cap = CAP_KG[pose]
            refs[pose] = passes(pose)
            for r in refs[pose]:
                if r.finger is None or r.finger < .040 or r.temperature is None:
                    raise GuardError("Check the empty gripper and temperatures")
                if max(abs(r.tau - model.gravity_torques(r.q))) > 2.5:
                    raise GuardError("Unexpected empty effort. Check torque sign and gripper")
        return refs

    if mode == "hand":
        go("Check the gripper is empty. The arm moves to the level loading pose, then opens")
        ex.unfold_if_needed(RISE_XYZ)
        move(reference_work_pose(model), "loading pose")
        guard.cap = CAP_KG["level"]
        guard.check([reference_work_pose(model)])
        if not ex.open_gripper():
            raise GuardError("Gripper did not open")
        go("Arm stays still. Only use a known light object under 800 g, within 40 mm of the grip centre. "
           "Support it outside the jaws. Expect about 7 mm drop per 100 g when you let go. "
           "Keep fingers clear. The gripper closes slowly")
        close = ex.squeeze(GRIP_N[1], CLOSE_SPEED)
        if not close or not close.stalled:
            raise GuardError("Grip not confirmed. Keep supporting the object")
        go("Check the grip. Let go carefully and step away before GO. The arm stays still for a reading")

    before = require_sample(read())
    if before.command is None or before.finger is None or not FINGER_NOTHING < before.finger < .040:
        raise GuardError("No confirmed hold or controller position")
    if before.temperature is None or any(
            np.max(before.temperature - r.temperature) > 10 for refs in empty.values() for r in refs):
        raise GuardError("Check motor temperature and repeat the empty reading")
    cmd = before.command
    initial = "down" if model.tcp_pose(before.q)[2, 2] < -.90 else "level"
    if mode == "hand" and initial != "level":
        raise GuardError("Not at the level pose")
    guard.cap = CAP_KG[initial]
    def coarse(s):
        r = held_weight(model, s, pose=initial, centre=guard.centre)
        if r["grams"] is None:
            raise GuardError(r["reason"])
        return r
    early = coarse(before)
    if early["state"] == "too heavy" or early["upper_g"] > 1000 * guard.cap:
        # Nothing has moved since receipt of this object. No blind descent.
        return dict(early, state="too heavy", reason="Load may exceed the limit. Support it at the starting pose")
    raised = vertical(model, cmd, .025)
    guard.check([cmd, raised])
    go("Clear the arm. It rises 25 mm for a rough weight check")
    require_sample(read(), before.finger)
    move(raised, "weigh test lift")
    after = require_sample(read(), before.finger)
    coarse_reading = coarse(after)
    if coarse_reading["upper_g"] > guard.cap * 1000 or coarse_reading["state"] == "too heavy":
        guard.cap = max(guard.cap, coarse_reading["upper_g"]/1000)
        try:
            guard.check([raised, cmd])
        except (GuardError, ValueError) as why:
            return dict(coarse_reading, state="too heavy",
                        reason=f"Hold position. No cleared return path. {why}")
        go("Too heavy. Clear the arm. Lower by 25 mm to the original pose, still holding")
        move(cmd, "weigh lower back")
        return dict(coarse_reading, state="too heavy", reason="Returned to the starting pose. Support the object")
    pose = "level" if coarse_reading["upper_g"] <= 800 else "down"
    guard.cap = CAP_KG[pose]
    # Check the destination before the planner may approach it.
    guard.check(sweep(model, weigh_pose(model, pose)))
    go(f"Stand clear. Weigh with the hand {pose}, moving slowly up and down")
    require_sample(read(), before.finger)
    move(weigh_pose(model, pose), "weigh transit")
    require_sample(read(), before.finger)
    pair = passes(pose, before.finger)
    return held_weight(model, pair, empty[pose], pose=pose, centre=guard.centre,
                       fit=(fit or {}).get(pose, (fit or {}).get("all")))
