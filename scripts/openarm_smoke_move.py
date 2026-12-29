#!/usr/bin/env python3
"""Small joint nudge to verify OpenArm + ROS 2 Lyrical controllers.

Requires bringup already running (e.g. zsh scripts/openarm_pick.zsh).
Moves only after a typed GO, never with OPENARM_NO_MOTION set.

Examples:
  # Nudge right arm joint4 by +0.15 rad, then back
  python3 scripts/openarm_smoke_move.py --arm right

  # Both arms, smaller motion
  python3 scripts/openarm_smoke_move.py --arm both --delta 0.1

  # Also open/close grippers
  python3 scripts/openarm_smoke_move.py --arm left --gripper
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Dict, List, Optional, Sequence

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, ParallelGripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = {
    "left": [f"openarm_left_joint{i}" for i in range(1, 8)],
    "right": [f"openarm_right_joint{i}" for i in range(1, 8)],
}
GRIPPER_JOINT = {
    "left": "openarm_left_finger_joint1",
    "right": "openarm_right_finger_joint1",
}
ARM_ACTION = {
    "left": "/left_joint_trajectory_controller/follow_joint_trajectory",
    "right": "/right_joint_trajectory_controller/follow_joint_trajectory",
}
GRIPPER_ACTION = {
    "left": "/left_gripper_controller/gripper_cmd",
    "right": "/right_gripper_controller/gripper_cmd",
}


def _duration(sec: float) -> Duration:
    sec = float(sec)
    s = int(sec)
    ns = int(round((sec - s) * 1e9))
    if ns >= 1_000_000_000:
        s += 1
        ns -= 1_000_000_000
    return Duration(sec=s, nanosec=ns)


class SmokeMove(Node):
    def __init__(self) -> None:
        super().__init__("openarm_smoke_move")
        self._latest: Dict[str, float] = {}
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self._arm_clients = {
            side: ActionClient(self, FollowJointTrajectory, ARM_ACTION[side])
            for side in ("left", "right")
        }
        self._grip_clients = {
            side: ActionClient(self, ParallelGripperCommand, GRIPPER_ACTION[side])
            for side in ("left", "right")
        }

    def _on_js(self, msg: JointState) -> None:
        self._latest.update(dict(zip(msg.name, msg.position)))

    def wait_ready(self, sides: Sequence[str], timeout: float = 20.0) -> bool:
        deadline = time.monotonic() + timeout
        for side in sides:
            self.get_logger().info(f"Waiting for {ARM_ACTION[side]}")
            if not self._arm_clients[side].wait_for_server(
                timeout_sec=max(0.1, deadline - time.monotonic())
            ):
                self.get_logger().error(f"Missing arm action: {ARM_ACTION[side]}")
                return False
        while time.monotonic() < deadline:
            if all(n in self._latest for side in sides for n in ARM_JOINTS[side]):
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().error("Timed out waiting for /joint_states")
        return False

    def current_arm(self, side: str) -> List[float]:
        return [float(self._latest[n]) for n in ARM_JOINTS[side]]

    def move_arm(
        self, side: str, positions: Sequence[float], duration_sec: float
    ) -> bool:
        traj = JointTrajectory()
        traj.joint_names = list(ARM_JOINTS[side])
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in positions]
        pt.time_from_start = _duration(duration_sec)
        traj.points = [pt]
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        self.get_logger().info(
            f"{side}: {[round(p, 3) for p in positions]} in {duration_sec:.1f}s"
        )
        fut = self._arm_clients[side].send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        handle = fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{side}: trajectory goal rejected")
            return False
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        result = res_fut.result().result
        if result.error_code != result.SUCCESSFUL:
            self.get_logger().error(
                f"{side}: trajectory failed error_code={result.error_code}"
            )
            return False
        return True

    def set_gripper(self, side: str, position: float) -> bool:
        client = self._grip_clients[side]
        if not client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn(f"{side}: gripper action not available")
            return False
        goal = ParallelGripperCommand.Goal()
        goal.command = JointState()
        goal.command.name = [GRIPPER_JOINT[side]]
        goal.command.position = [float(position)]
        self.get_logger().info(f"{side} gripper → {position:.4f}")
        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        handle = fut.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{side}: gripper goal rejected")
            return False
        res_fut = handle.get_result_async()
        deadline = time.monotonic() + 3.0
        while not res_fut.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        choices=("left", "right", "both"),
        default="right",
        help="Which arm(s) to nudge (default: right)",
    )
    p.add_argument(
        "--joint",
        type=int,
        default=4,
        choices=range(1, 8),
        help="1-based joint index to nudge (default: 4)",
    )
    p.add_argument(
        "--delta",
        type=float,
        default=0.15,
        help="Radians to add then undo (default: 0.15)",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=2.0,
        help="Seconds per segment (default: 2.0)",
    )
    p.add_argument(
        "--gripper",
        action="store_true",
        help="Also open then close the gripper(s) slightly",
    )
    args = p.parse_args(argv)

    sides = ("left", "right") if args.arm == "both" else (args.arm,)
    idx = args.joint - 1

    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.hand_go import go
    from pipeline.table_guard import StaticScene, unmeasured_desk
    print(unmeasured_desk(StaticScene.load()), flush=True)
    if not go(f"The {' arm, then the '.join(sides)} arm will move joint {args.joint} by {args.delta:+.2f} rad and back, "
              f"{args.duration:.0f} s each way{', then open and close the gripper' if args.gripper else ''}."):
        return 2                                             # before the node exists; the joints are read after the GO

    rclpy.init()
    node = SmokeMove()
    try:
        if not node.wait_ready(sides):
            return 1

        for side in sides:
            start = node.current_arm(side)
            nudged = list(start)
            nudged[idx] = start[idx] + args.delta
            node.get_logger().info(
                f"{side}: j{args.joint} {start[idx]:.3f} → {nudged[idx]:.3f} → back"
            )
            if not node.move_arm(side, nudged, args.duration):
                return 1
            if not node.move_arm(side, start, args.duration):
                return 1
            if args.gripper:
                # Finger joint range is roughly [0, 0.044]
                open_pos = min(0.04, node._latest.get(GRIPPER_JOINT[side], 0.02) + 0.015)
                close_pos = max(0.0, open_pos - 0.02)
                node.set_gripper(side, open_pos)
                time.sleep(0.5)
                node.set_gripper(side, close_pos)

        node.get_logger().info("Smoke move OK")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
