"""Thin ROS 2 OpenArm client (FollowJointTrajectory + GripperCommand).

Mirrors the action pattern in ~/Projects/Work/demo/wave_hi.py without importing it.
"""

from __future__ import annotations

import time
from typing import List, Optional, Sequence

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = [
    "openarm_joint1",
    "openarm_joint2",
    "openarm_joint3",
    "openarm_joint4",
    "openarm_joint5",
    "openarm_joint6",
    "openarm_joint7",
]
GRIPPER_JOINT = "openarm_finger_joint1"

ARM_ACTION = "/joint_trajectory_controller/follow_joint_trajectory"
GRIPPER_ACTION = "/gripper_controller/gripper_cmd"

DEFAULT_REST = [
    -0.13370717936980192,
    -3.1252384222171354,
    -0.002861066605630569,
    0.004386968795300206,
    -0.0013351644159609322,
    0.0024795910582131597,
    0.0001907377737087046,
]
DEFAULT_GRIPPER_REST = 0.02073271515060591


def _duration(sec: float) -> Duration:
    sec = float(sec)
    s = int(sec)
    ns = int(round((sec - s) * 1e9))
    if ns >= 1_000_000_000:
        s += 1
        ns -= 1_000_000_000
    return Duration(sec=s, nanosec=ns)


class OpenArmClient(Node):
    def __init__(self, node_name: str = "openarm_pick_client") -> None:
        super().__init__(node_name)
        self._arm_client = ActionClient(self, FollowJointTrajectory, ARM_ACTION)
        self._gripper_client = ActionClient(self, GripperCommand, GRIPPER_ACTION)
        self._joint_sub = self.create_subscription(
            JointState, "/joint_states", self._on_joint_state, 10
        )
        self._latest_arm: Optional[List[float]] = None
        self._latest_gripper: Optional[float] = None

    def _on_joint_state(self, msg: JointState) -> None:
        by_name = dict(zip(msg.name, msg.position))
        try:
            self._latest_arm = [float(by_name[n]) for n in ARM_JOINTS]
        except KeyError:
            pass
        if GRIPPER_JOINT in by_name:
            self._latest_gripper = float(by_name[GRIPPER_JOINT])

    def wait_for_servers(self, timeout_sec: float = 30.0) -> bool:
        self.get_logger().info(f"Waiting for {ARM_ACTION} ...")
        if not self._arm_client.wait_for_server(timeout_sec=timeout_sec):
            self.get_logger().error("Arm trajectory action server not available")
            return False
        self.get_logger().info(f"Waiting for {GRIPPER_ACTION} ...")
        if not self._gripper_client.wait_for_server(timeout_sec=timeout_sec):
            self.get_logger().warn("Gripper action server not available")
        return True

    @property
    def gripper_ready(self) -> bool:
        return self._gripper_client.server_is_ready()

    def read_joint_state(self, wait_sec: float = 3.0) -> tuple[List[float], float]:
        import rclpy

        deadline = time.monotonic() + wait_sec
        while self._latest_arm is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        arm = list(self._latest_arm) if self._latest_arm is not None else list(DEFAULT_REST)
        grip = (
            self._latest_gripper
            if self._latest_gripper is not None
            else DEFAULT_GRIPPER_REST
        )
        if self._latest_arm is None:
            self.get_logger().warn("No /joint_states; using DEFAULT_REST")
        return arm, grip

    def move_arm(
        self,
        positions: Sequence[float],
        duration_sec: float = 3.0,
        *,
        wait: bool = True,
    ) -> bool:
        import rclpy

        positions = [float(x) for x in positions]
        if len(positions) != 7:
            raise ValueError(f"expected 7 joint positions, got {len(positions)}")

        traj = JointTrajectory()
        traj.joint_names = list(ARM_JOINTS)
        pt = JointTrajectoryPoint()
        pt.positions = positions
        pt.time_from_start = _duration(duration_sec)
        traj.points = [pt]

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        self.get_logger().info(
            f"Arm goal → {[round(p, 3) for p in positions]} in {duration_sec:.1f}s"
        )
        send_future = self._arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Arm goal rejected")
            return False
        if not wait:
            return True
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if result.error_code != result.SUCCESSFUL:
            self.get_logger().error(f"Arm trajectory failed: {result.error_code}")
            return False
        return True

    def set_gripper(
        self,
        position: float,
        max_effort: float = 10.0,
        *,
        wait_sec: float = 1.5,
    ) -> bool:
        import rclpy

        if not self.gripper_ready:
            self.get_logger().warn("Gripper server not ready; skipping")
            return False
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(max_effort)
        self.get_logger().info(f"Gripper → {position:.4f}")
        send_future = self._gripper_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Gripper goal rejected")
            return False
        result_future = goal_handle.get_result_async()
        # Gripper action result can hang on some stacks; bound wait.
        deadline = time.monotonic() + wait_sec
        while not result_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        return True
