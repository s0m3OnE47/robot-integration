"""Weighing poses and the small bidirectional measurement path."""
import numpy as np

from .droop import NOMINAL_KP, solve_ik
from .held_weight import CAP_KG, equilibrium, held_weight, load_vector
from .marker_calib import SERIES_CLEARANCE_M, FINGER_NOTHING
from .motor_specs import RATED
from .table_guard import (Box, GuardError, arm_points, check_joint_limits, densify,
                          joint_trajectory_positions, resolve_scene)

# Commanded joints in degrees. "level" is also the pose for loading by hand. Fully loaded and settled, the lowest
# point of all three fits of the left hand keeps over 100 mm to the table here, on both arms, also 8 mm lower
# (tests/test_weighing_room.py). Lifting the arm audit's work pose instead left 1.5 mm to spare before the left-hand
# correction and the taped table, and too little after them.
POSES = {
    "level": dict(left=(47, 0, 0, 109, 0, 0, -21), right=(-46, 0, 0, 107, 0, 0, -21)),
    "down": dict(left=(-17, -71, 68, 109, -71, -22, -80), right=(17, 71, -68, 109, 71, 22, -80)),
}


def weigh_pose(model, pose):
    if pose not in POSES:
        raise ValueError("Unknown weighing pose")
    return np.radians(np.array(POSES[pose][model.arm], dtype=float))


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

    Screen both empty and fully loaded equilibrium for the entire dense path. Every fit of the left-hand
    correction counts, with the outer points of the real hand and with the arm bent by the object too.
    ``box`` is (pose in the tool frame, size) of a measured object. Without it the object is enclosed by a
    ball of ``radius`` about ``centre``.
    """
    def __init__(self, guard, centre=(0, 0, 0), radius=.04, box=None):
        from .hand_room import outer_points

        self.guard = guard
        self.model = guard.model
        self.box = None
        if box is not None:
            T, size = (np.array(v, dtype=float) for v in box)
            if (T.shape != (4, 4) or size.shape != (3,) or not np.isfinite(T).all() or not np.isfinite(size).all()
                    or min(size) <= 0 or not np.allclose(T[3], (0, 0, 0, 1), rtol=0, atol=1e-8)
                    or np.linalg.det(T[:3, :3]) < .999999 or np.max(abs(T[:3, :3] @ T[:3, :3].T - np.eye(3))) > 1e-6):
                raise ValueError("Missing object envelope")
            self.box, centre, radius = (T, size), T[:3, 3], 0.
        self.centre = np.array(centre, dtype=float)
        self.radius = float(radius)
        if (self.centre.shape != (3,) or not np.isfinite(self.centre).all()
                or not np.isfinite(radius) or (radius <= 0 and self.box is None)):
            raise ValueError("Missing object envelope")
        self.hand = {} if self.model.correction is None else outer_points()     # open is the lowest
        self.cap = 0.
        self.minimum = None
        self.check_body = None         # called with the joints for a planner that knows only the URDF

    def room(self, scene, q, frames):
        """Smallest distance of the arm, the real hand and the object to the static boxes, in metres."""
        from .hand_room import distances

        pts, radii, _, _ = arm_points(self.model, q, frames=frames)
        T = frames[self.model.tcp_link]
        centre = T[:3, :3] @ self.centre + T[:3, 3]
        if self.box is None:
            item_room = scene.min_sdf(centre)[0][0] - self.radius
        else:
            # World-axis bounds of all eight corners. Inflate each obstacle by those half-extents.
            # This also covers edges, faces and the interior between any two sampled corners.
            relative, size = self.box
            extent = abs(T[:3, :3] @ relative[:3, :3]) @ size
            item_room = min(Box(b.id, b.center, tuple(b.size + extent)).sdf(centre)[0] for b in scene.boxes)
        dist = np.r_[scene.min_sdf(pts)[0] - radii, item_room]
        hand = distances(scene, frames["openarm_left_hand"], self.hand) if self.hand else {}
        dist = np.r_[dist, [d for d, _ in hand.values()]]
        return float(min(dist)) if np.isfinite(dist).all() else float("nan")

    def check(self, commands):
        self.minimum = None
        if not np.isfinite(self.cap) or self.cap < 0:
            raise GuardError("Missing load allowance")
        scene = resolve_scene(self.guard.scene)
        m = self.model
        points, _ = densify(np.atleast_2d(commands), scene.clearance.max_step_rad)
        lo, hi = m.joint_limits()
        low = np.inf
        for command in points:
            if not np.all((lo <= command) & (command <= hi)) or check_joint_limits(scene, m.arm, [command]):
                raise GuardError("Unsafe weighing command")
            for kg in ((0., self.cap) if self.cap else (0.,)):
                q = equilibrium(m, command, kg, self.centre)
                if check_joint_limits(scene, m.arm, [q]) or not np.all((lo <= q) & (q <= hi)):
                    raise GuardError("Loaded resting pose outside joint limits")
                if np.any(abs((command-q)*NOMINAL_KP) >= RATED):
                    raise GuardError("Loaded pose reaches a rated motor limit")
                fits = m.link_fits(q, kg * load_vector(m, q, self.centre))
                for joints in fits.values():
                    room = self.room(scene, q, m.rigid.fk(joints))
                    low = min(low, room)
                    if not np.isfinite(room) or room < SERIES_CLEARANCE_M:
                        raise GuardError(f"Loaded arm or object clearance {room*1000:.1f} mm. Need 80 mm")
                if self.check_body and not all(self.check_body(joints) for joints in fits.values()):
                    raise GuardError("The planner cannot clear the loaded body and the other arm")
        self.minimum = low

    def __call__(self, name, traj):
        report = self.guard(name, traj)
        if self.cap or name.startswith("empty transit") or name in ("empty loading pose", "loading pose"):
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
    if sample.finger is None or not np.isfinite(sample.finger):
        raise GuardError("Missing finger position")
    if start is not None and (not np.isfinite(start) or abs(sample.finger - start) > .001):
        raise GuardError("Grip changed. Hold still and check the object")
    if np.any(abs(sample.tau) >= RATED):
        raise GuardError("Rated motor torque reached. Hold still and support the load")
    return sample


def measure(ex, guard, read, ask, *, mode, empty=None, fit=None, scene_ok=lambda: True, expected_finger=None):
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
            if len(pair) != 2 or pair[1].stamp <= pair[0].stamp or any(
                    r.finger is None or not np.isfinite(r.finger) or r.finger < .040 or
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
        move(weigh_pose(model, "level"), "empty loading pose")
        if not ex.open_gripper():
            raise GuardError("Could not open the empty gripper")
        refs = {}
        for pose in ("down", "level"):
            guard.cap = 0.
            move(weigh_pose(model, pose), f"empty transit {pose}")
            guard.cap = CAP_KG[pose]
            guard.check(sweep(model, weigh_pose(model, pose)))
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
        move(weigh_pose(model, "level"), "loading pose")
        guard.cap = CAP_KG["level"]
        guard.check([weigh_pose(model, "level")])
        if not ex.open_gripper():
            raise GuardError("Gripper did not open")
        go("Arm stays still. Only use a known light object under 800 g, within 40 mm of the grip centre. "
           "Support it outside the jaws. Expect about 7 mm drop per 100 g when you let go. "
           "Keep fingers clear. The gripper closes slowly")
        close = ex.squeeze(GRIP_N[1], CLOSE_SPEED)
        if not close or not close.stalled:
            raise GuardError("Grip not confirmed. Keep supporting the object")
        go("Check the grip. Let go carefully and step away before GO. The arm stays still for a reading")

    before = require_sample(read(), expected_finger)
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
