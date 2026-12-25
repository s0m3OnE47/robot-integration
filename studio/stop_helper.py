"""Cancels arm motion fast: connected before the arm moves, one cancel-all per action server on request.

``scripts/estop.py`` first looks for active goals, which takes seconds. This keeps the cancel clients open
and cancels every goal at once. Commands on stdin, one JSON answer per line: ``stop``, ``quit``.
Run by ``real_pick.py`` with ROS sourced, in the robot's own ROS domain.
"""
from __future__ import annotations

import json
import sys
import time

import rclpy
from action_msgs.srv import CancelGoal

ACTIONS = ["/left_joint_trajectory_controller/follow_joint_trajectory",
           "/right_joint_trajectory_controller/follow_joint_trajectory",
           "/left_gripper_controller/gripper_cmd", "/right_gripper_controller/gripper_cmd",
           "/execute_trajectory", "/move_action"]


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("studio_stop")
    cl = {a: node.create_client(CancelGoal, a + "/_action/cancel_goal") for a in ACTIONS}
    end = time.time() + 6
    while time.time() < end and not all(c.service_is_ready() for c in cl.values()):
        rclpy.spin_once(node, timeout_sec=0.1)

    def ready() -> list:
        return [a for a, c in cl.items() if c.service_is_ready()]

    print(json.dumps({"ready": ready()}), flush=True)
    for line in sys.stdin:
        if line.strip() == "quit":
            break
        if line.strip() != "stop":
            continue
        t0, answered, cancelled = time.time(), set(), 0
        for _ in range(3):                                   # again, for a goal accepted during the first pass
            fut = {a: cl[a].call_async(CancelGoal.Request()) for a in ready()}    # zero id and stamp = all goals
            end = time.time() + 0.7
            while time.time() < end and not all(f.done() for f in fut.values()):
                rclpy.spin_once(node, timeout_sec=0.02)
            for a, f in fut.items():
                if f.done() and f.result() is not None:
                    answered.add(a)
                    cancelled += len(f.result().goals_canceling)
            time.sleep(0.1)
        print(json.dumps({"answered": sorted(answered), "cancelled": cancelled,
                          "ms": round((time.time() - t0) * 1e3)}), flush=True)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
