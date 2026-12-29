#!/usr/bin/env python3
"""Drive the OpenArm arms to their REST pose (hanging), slowly. Guarded.

2026-11-04: the URDF J1 origin carries a +/-0.878 rad offset, so joint-space
ZERO is no longer "arms hanging": q = 0 now means the arm pitched ~50 deg
FORWARD, towards the table. The default target is therefore ``rest`` -- the
gravity-equilibrium hanging pose computed from the URDF
(``pipeline.joint_calib.rest_pose``). ``--target zero`` still exists for
diagnostics. Every straight joint-space path is checked against the static
table, droop included (``pipeline.table_guard``), before it is sent.

Why: after a zero calibration the motors are released and gravity pulls the
arm off the freshly-calibrated zero. The next bring-up then "holds the encoder
pose on activate", which locks in that droop -- and RViz, quite correctly,
draws the droop. This moves the arm back to the documented zero pose under a
slow, supervised trajectory instead.

Uses the joint_trajectory_controller through /follow_joint_trajectory, so the
normal joint limits and the controller's own interpolation apply.

    python3 scripts/goto_zero.py                      # both arms, 20 s each
    python3 scripts/goto_zero.py --arm left --seconds 30
    python3 scripts/goto_zero.py --arm right --dry-run

Moves only after a typed GO, never with OPENARM_NO_MOTION set.
Ctrl-C aborts the client; use scripts/stop.sh to cancel the accepted goal.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Sequence

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = {
    "left": [f"openarm_left_joint{i}" for i in range(1, 8)],
    "right": [f"openarm_right_joint{i}" for i in range(1, 8)],
}
ARM_ACTION = {
    "left": "/left_joint_trajectory_controller/follow_joint_trajectory",
    "right": "/right_joint_trajectory_controller/follow_joint_trajectory",
}

# Steps are interpolated so the controller never sees a long unconstrained jump.
WAYPOINTS = 20


def _duration(sec: float) -> Duration:
    s = int(sec)
    ns = int(round((sec - s) * 1e9))
    if ns >= 1_000_000_000:
        s += 1
        ns -= 1_000_000_000
    return Duration(sec=s, nanosec=ns)


class GoToZero(Node):
    def __init__(self) -> None:
        super().__init__("openarm_goto_zero")
        self.latest: dict[str, float] = {}
        self.create_subscription(JointState, "/joint_states", self._on_state, 10)
        self._arm_clients = {
            side: ActionClient(self, FollowJointTrajectory, name)
            for side, name in ARM_ACTION.items()
        }

    def _on_state(self, msg: JointState) -> None:
        for name, pos in zip(msg.name, msg.position):
            self.latest[name] = pos

    def wait_ready(self, sides: Sequence[str], timeout: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout
        for side in sides:
            if not self._arm_clients[side].wait_for_server(timeout_sec=timeout):
                self.get_logger().error(f"{side}: action server unavailable")
                return False
        while time.monotonic() < deadline and not all(
            j in self.latest for side in sides for j in ARM_JOINTS[side]
        ):
            rclpy.spin_once(self, timeout_sec=0.1)
        return all(j in self.latest for side in sides for j in ARM_JOINTS[side])

    def fresh(self, sides: Sequence[str], seconds: float = 0.5) -> bool:
        """Forget the joints read before the wait for GO and read them again."""
        self.latest.clear()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
        return all(j in self.latest for side in sides for j in ARM_JOINTS[side])

    def start(self, side: str) -> list[float]:
        return [self.latest[j] for j in ARM_JOINTS[side]]

    def send(self, side: str, start: list[float], seconds: float,
             target: Sequence[float] | None = None) -> bool:
        names = ARM_JOINTS[side]
        target = [0.0] * len(names) if target is None else list(target)
        total = max(abs(t - q) for q, t in zip(start, target))
        self.get_logger().info(
            f"{side}: start {[round(q, 3) for q in start]} -> {[round(t, 3) for t in target]} "
            f"(max travel {total:.3f} rad) over {seconds:.0f}s"
        )
        traj = JointTrajectory()
        traj.joint_names = list(names)
        for i in range(1, WAYPOINTS + 1):
            a = i / WAYPOINTS
            pt = JointTrajectoryPoint()
            pt.positions = [q + (t - q) * a for q, t in zip(start, target)]
            pt.velocities = [0.0] * len(names)
            pt.time_from_start = _duration(seconds * a)
            traj.points.append(pt)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        fut = self._arm_clients[side].send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        handle = fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{side}: goal rejected")
            return False
        res = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res)
        code = res.result().result.error_code
        if code != 0:
            self.get_logger().error(f"{side}: trajectory failed error_code={code}")
            return False
        return True


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["left", "right", "both"], default="both")
    p.add_argument("--seconds", type=float, default=20.0, help="duration per arm [20]")
    p.add_argument("--dry-run", action="store_true", help="print the plan only")
    p.add_argument("--target", choices=["rest", "zero"], default="rest",
                   help="rest = hanging (default); zero = joint-space zero (J1 pitched ~50 deg forward!)")
    p.add_argument("--no-guard", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    sides = ("left", "right") if args.arm == "both" else (args.arm,)

    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.hand_go import go, locked
    from pipeline.joint_calib import rest_pose
    from pipeline.table_guard import StaticScene, check_trajectory, unmeasured_desk

    if not args.dry_run and locked():
        return 2
    models = {s: ChainModel(BIMANUAL_URDF, arm=s) for s in sides}
    targets = {s: (list(rest_pose(models[s])) if args.target == "rest" else [0.0] * 7) for s in sides}
    scene = StaticScene.load()
    print(unmeasured_desk(scene), flush=True)

    rclpy.init()
    node = GoToZero()
    try:
        if not node.wait_ready(sides):
            return 1

        def check(side: str):
            start = node.start(side)
            rep = check_trajectory(scene, models[side], [start, targets[side]],
                                   gravity=GravityModel(model=models[side]),
                                   name=f"{side} -> {args.target}", relax_at_start=False)
            print(f"{side}: {[round(q, 3) for q in start]} -> {args.target} "
                  f"{[round(q, 3) for q in targets[side]]} over {args.seconds:.0f}s")
            print(f"  table guard: min clearance {rep.min_clearance_m * 1000:+.1f} mm "
                  f"(need {rep.required_m * 1000:.0f}) -> {'ok' if rep.ok else 'REFUSED: ' + rep.reason}")
            return start, rep.ok

        def refused(side: str) -> int:
            print(f"{side}: refused by the table guard; move it by hand or plan with MoveIt", file=sys.stderr)
            return 1

        ok = {side: check(side)[1] for side in sides}
        if args.dry_run:
            return 0
        for side in sides:
            if not ok[side] and not args.no_guard:
                return refused(side)
        if not go(f"The {' arm, then the '.join(sides)} arm will move to {args.target}, {args.seconds:.0f} s each."):
            return 2

        for side in sides:
            if not node.fresh(sides):                        # the wait for GO can be long: read and check again
                print("no fresh /joint_states: nothing more is sent", file=sys.stderr)
                return 1
            start, good = check(side)
            if not good and not args.no_guard:
                return refused(side)
            if max(abs(q - t) for q, t in zip(start, targets[side])) < 1e-3:
                print(f"{side}: already at {args.target}, skipping")
                continue
            if not node.send(side, start, args.seconds, targets[side]):
                return 1
            time.sleep(0.5)
            print(f"{side}: now {[round(node.latest[j], 4) for j in ARM_JOINTS[side]]}")
        print("Done.")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted. If a goal was accepted, run scripts/stop.sh.", file=sys.stderr)
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
