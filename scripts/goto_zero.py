#!/usr/bin/env python3
"""Drive the OpenArm arms to their URDF zero pose, slowly.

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

    def start(self, side: str) -> list[float]:
        return [self.latest[j] for j in ARM_JOINTS[side]]

    def send(self, side: str, start: list[float], seconds: float) -> bool:
        names = ARM_JOINTS[side]
        total = max(abs(0.0 - q) for q in start)
        self.get_logger().info(
            f"{side}: start {[round(q, 3) for q in start]} -> 0 (max travel {total:.3f} rad) over {seconds:.0f}s"
        )
        traj = JointTrajectory()
        traj.joint_names = list(names)
        for i in range(1, WAYPOINTS + 1):
            a = i / WAYPOINTS
            pt = JointTrajectoryPoint()
            pt.positions = [q * (1.0 - a) for q in start]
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
    args = p.parse_args(argv)

    sides = ("left", "right") if args.arm == "both" else (args.arm,)

    rclpy.init()
    node = GoToZero()
    try:
        if not node.wait_ready(sides):
            return 1
        if args.dry_run:
            for side in sides:
                start = node.start(side)
                print(f"{side}: {[round(q, 3) for q in start]} -> 0 over {args.seconds:.0f}s")
                print(f"  travel per joint: {[round(-q, 3) for q in start]}")
            return 0

        for side in sides:
            start = node.start(side)
            if max(abs(q) for q in start) < 1e-3:
                print(f"{side}: already at zero, skipping")
                continue
            if not node.send(side, start, args.seconds):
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
