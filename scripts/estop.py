#!/usr/bin/env python3
"""Cancel every active goal on the OpenArm action servers, immediately.

Killing the client process does NOT stop a trajectory that the controller has
already accepted -- the controller keeps executing it. This tool removes the
goals themselves, so the arm holds where it is instead of finishing the motion.

Usage:
    python3 scripts/estop.py                 # cancel everything it can find
    python3 scripts/estop.py --list          # show what is running, cancel nothing
    python3 scripts/estop.py --yes           # no confirmation prompt

Requires ROS 2 sourced:
    source /opt/ros/lyrical/setup.zsh
    source ~/Projects/Work/openarm_ros2/install/setup.zsh
"""

from __future__ import annotations

import argparse
import sys

# Actions that can command physical motion on the bimanual OpenArm.
CANDIDATE_ACTIONS = [
    "/move_action",
    "/execute_trajectory",
    "/left_joint_trajectory_controller/follow_joint_trajectory",
    "/right_joint_trajectory_controller/follow_joint_trajectory",
    "/left_arm_controller/follow_joint_trajectory",
    "/right_arm_controller/follow_joint_trajectory",
    "/left_gripper_controller/gripper_cmd",
    "/right_gripper_controller/gripper_cmd",
]

PAST_STATUS = None  # resolved at runtime


def _discover_actions(node, timeout: float = 3.0) -> list[str]:
    """Action names with at least one server, plus the known candidates."""
    import rclpy

    found: set[str] = set()
    deadline = node.get_clock().now().nanoseconds + int(timeout * 1e9)
    while node.get_clock().now().nanoseconds < deadline:
        for name, types in node.get_action_names_and_types():
            if types:
                found.add(name)
        rclpy.spin_once(node, timeout_sec=0.2)

    # Keep known motion actions even if their server is momentarily absent.
    for name in CANDIDATE_ACTIONS:
        found.add(name)
    return sorted(found)


def _active_goals(node, action: str, timeout: float = 2.0, spin=None) -> list:
    """Return goal_ids currently ACCEPTED or EXECUTING for one action."""
    import rclpy
    from action_msgs.msg import GoalStatusArray

    global PAST_STATUS
    if PAST_STATUS is None:
        from action_msgs.msg import GoalStatus
        PAST_STATUS = GoalStatus

    topic = f"{action}/_action/status"
    seen: list = []
    state: dict = {"msg": None}

    def _cb(msg):
        state["msg"] = msg

    sub = node.create_subscription(GoalStatusArray, topic, _cb, 10)
    spin = spin or rclpy
    deadline = node.get_clock().now().nanoseconds + int(timeout * 1e9)
    try:
        while node.get_clock().now().nanoseconds < deadline and state["msg"] is None:
            if spin is rclpy:
                rclpy.spin_once(node, timeout_sec=0.1)
            else:
                spin.spin_once(node, timeout_sec=0.1)
            if state["msg"] is not None and not state["msg"].status_list:
                break
        msg = state["msg"]
        if msg is None:
            return []
        for st in msg.status_list:
            if st.status in (PAST_STATUS.STATUS_ACCEPTED, PAST_STATUS.STATUS_EXECUTING):
                seen.append(st.goal_info.goal_id)
    finally:
        node.destroy_subscription(sub)
    return seen


def _cancel_all(node, action: str, spin=None) -> bool:
    """Send a CancelGoal request with a zero UUID, which cancels every goal."""
    import rclpy
    from action_msgs.srv import CancelGoal

    svc = f"{action}/_action/cancel_goal"
    client = node.create_client(CancelGoal, svc)
    try:
        if not client.wait_for_service(timeout_sec=1.0):
            return False
        req = CancelGoal.Request()
        # Zero goal_id + zero stamp == cancel all goals on this server.
        req.goal_info.goal_id.uuid = [0] * 16
        req.goal_info.stamp.sec = 0
        req.goal_info.stamp.nanosec = 0
        fut = client.call_async(req)
        if spin is rclpy:
            rclpy.spin_until_future_complete(node, fut, timeout_sec=2.0)
        else:
            spin.spin_until_future_complete(node, fut, timeout_sec=2.0)
        return fut.done() and fut.result() is not None
    except Exception as e:  # noqa: BLE001
        print(f"  ! {action}: {e}", file=sys.stderr)
        return False
    finally:
        node.destroy_client(client)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cancel all OpenArm motion goals.")
    ap.add_argument("--list", action="store_true", help="only report active goals")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args(argv)

    try:
        import rclpy
        from rclpy.node import Node
    except ImportError:
        print(
            "ROS 2 Python not importable. Source first:\n"
            "  source /opt/ros/lyrical/setup.zsh\n"
            "  source ~/Projects/Work/openarm_ros2/install/setup.zsh",
            file=sys.stderr,
        )
        return 2

    rclpy.init()
    node = Node("openarm_estop")
    try:
        actions = _discover_actions(node)

        active: dict[str, list] = {}
        for a in actions:
            goals = _active_goals(node, a)
            if goals:
                active[a] = goals

        if not active:
            print("No active motion goals. Nothing to cancel.")
            print("(The arm is not being commanded by anything right now.)")
            return 0

        print("ACTIVE MOTION GOALS:")
        for a, goals in active.items():
            print(f"  {a}  ({len(goals)} goal(s))")

        if args.list:
            return 0

        if not args.yes:
            print("\nCancel all of the above? The arm will HOLD where it is. [y/N] ", end="", flush=True)
            if (sys.stdin.readline().strip().lower() not in ("y", "yes")):
                print("Aborted; nothing cancelled.")
                return 1

        ok = 0
        for a in active:
            if _cancel_all(node, a):
                print(f"  cancelled: {a}")
                ok += 1
            else:
                print(f"  FAILED to cancel: {a}", file=sys.stderr)

        # Re-check.
        still = {}
        for a in active:
            if _active_goals(node, a, timeout=1.0):
                still[a] = True
        if still:
            print("\nSTILL ACTIVE -- use the hardware e-stop or cut power:", file=sys.stderr)
            for a in still:
                print(f"  {a}", file=sys.stderr)
            return 3

        print(f"\nStopped. {ok} action server(s) cleared; arm holding position.")
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
