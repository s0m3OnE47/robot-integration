#!/usr/bin/env python3
"""Set an OpenArm gripper to an absolute finger position.

The finger joint is reported in metres (about 0.000 closed to 0.044 open), so
0.020 puts the jaws roughly 20 mm apart. The controller is
parallel_gripper_action_controller, whose Lyrical action type is
control_msgs/ParallelGripperCommand carrying a JointState (name + position).

    python3 scripts/set_gripper.py --arm both --position 0.020
    python3 scripts/set_gripper.py --arm left --position 0.020 --dry-run

Moves only after a typed GO, never with OPENARM_NO_MOTION set.
Refuses to move if the requested position is outside [-0.002, 0.044].
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import rclpy
from control_msgs.action import ParallelGripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.hand_go import go  # noqa: E402

GRIPPER_JOINT = {
    "left": "openarm_left_finger_joint1",
    "right": "openarm_right_finger_joint1",
}
GRIPPER_ACTION = {
    "left": "/left_gripper_controller/gripper_cmd",
    "right": "/right_gripper_controller/gripper_cmd",
}
MIN_POS, MAX_POS = -0.002, 0.044


class Setter(Node):
    def __init__(self) -> None:
        super().__init__("openarm_set_gripper")
        self.latest: dict[str, float] = {}
        self.create_subscription(JointState, "/joint_states", self._cb, 10)
        self._grip_clients = {
            side: ActionClient(self, ParallelGripperCommand, name)
            for side, name in GRIPPER_ACTION.items()
        }

    def _cb(self, msg: JointState) -> None:
        for name, pos in zip(msg.name, msg.position):
            self.latest[name] = pos

    def move(self, side: str, position: float, effort: float, wait: float) -> bool:
        client = self._grip_clients[side]
        if not client.wait_for_server(timeout_sec=5.0):
            print(f"{side}: gripper action server unavailable", file=sys.stderr)
            return False
        goal = ParallelGripperCommand.Goal()
        goal.command = JointState()
        goal.command.name = [GRIPPER_JOINT[side]]
        goal.command.position = [float(position)]
        goal.command.effort = [float(effort)]

        send = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=5.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            print(f"{side}: goal rejected", file=sys.stderr)
            return False

        result_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_fut, timeout_sec=wait)
        if not result_fut.done():
            print(f"{side}: no result in {wait:.0f}s, cancelling", file=sys.stderr)
            handle.cancel_goal_async()
            return False

        for _ in range(20):
            rclpy.spin_once(self, timeout_sec=0.02)
        got = self.latest.get(GRIPPER_JOINT[side])
        err = float("nan") if got is None else got - position
        print(
            f"{side}: commanded {position * 1000:.1f} mm, "
            f"now {('%.4f' % got) if got is not None else 'n/a'} m "
            f"(error {err * 1000:+.1f} mm)"
        )
        return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["left", "right", "both"], default="both")
    p.add_argument("--position", type=float, required=True,
                   help="finger position in metres (0.020 = ~20 mm opening)")
    p.add_argument("--effort", type=float, default=5.0, help="max effort [5.0]")
    p.add_argument("--wait", type=float, default=5.0, help="result timeout [5 s]")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    sides = ("left", "right") if args.arm == "both" else (args.arm,)
    if not (MIN_POS <= args.position <= MAX_POS):
        print(f"--position must be within [{MIN_POS}, {MAX_POS}], got {args.position}",
              file=sys.stderr)
        return 2
    if not args.dry_run and not go(f"The {' gripper, then the '.join(sides)} gripper will move to {args.position * 1000:.0f} mm "
                                   "(0 = closed). Hands and objects clear of the fingers."):
        return 2

    rclpy.init()
    node = Setter()
    try:
        for side in sides:
            j = GRIPPER_JOINT[side]
            for _ in range(50):
                if j in node.latest:
                    break
                rclpy.spin_once(node, timeout_sec=0.1)
            cur = node.latest.get(j)
            print(f"{side}: {j} at {cur if cur is not None else 'n/a'} -> {args.position:.4f} m")
            if args.dry_run:
                continue
            if not node.move(side, args.position, args.effort, args.wait):
                return 1
            time.sleep(0.3)
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
