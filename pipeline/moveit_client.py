"""MoveIt MoveGroup action client for bimanual OpenArm pick-and-place."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints,
    MotionPlanRequest,
    OrientationConstraint,
    PlanningOptions,
    PositionConstraint,
)
from rclpy.action import ActionClient
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory

ARM_GROUPS = {
    "left": {
        "group": "left_arm",
        "tcp": "openarm_left_hand_tcp",
        "joints": [
            "openarm_left_joint1",
            "openarm_left_joint2",
            "openarm_left_joint3",
            "openarm_left_joint4",
            "openarm_left_joint5",
            "openarm_left_joint6",
            "openarm_left_joint7",
        ],
        "gripper_action": "/left_gripper_controller/gripper_cmd",
        "gripper_joint": "openarm_left_finger_joint1",
    },
    "right": {
        "group": "right_arm",
        "tcp": "openarm_right_hand_tcp",
        "joints": [
            "openarm_right_joint1",
            "openarm_right_joint2",
            "openarm_right_joint3",
            "openarm_right_joint4",
            "openarm_right_joint5",
            "openarm_right_joint6",
            "openarm_right_joint7",
        ],
        "gripper_action": "/right_gripper_controller/gripper_cmd",
        "gripper_joint": "openarm_right_finger_joint1",
    },
}


def _duration(sec: float) -> Duration:
    sec = float(sec)
    s = int(sec)
    ns = int(round((sec - s) * 1e9))
    if ns >= 1_000_000_000:
        s += 1
        ns -= 1_000_000_000
    return Duration(sec=s, nanosec=ns)


def T_to_pose(T: np.ndarray) -> Pose:
    from scipy.spatial.transform import Rotation

    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    pose = Pose()
    pose.position.x = float(T[0, 3])
    pose.position.y = float(T[1, 3])
    pose.position.z = float(T[2, 3])
    qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
    pose.orientation.x = float(qx)
    pose.orientation.y = float(qy)
    pose.orientation.z = float(qz)
    pose.orientation.w = float(qw)
    return pose


def pose_from_xyz_rpy(xyz: Sequence[float], rpy: Sequence[float]) -> Pose:
    from scipy.spatial.transform import Rotation

    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = [float(v) for v in xyz]
    qx, qy, qz, qw = Rotation.from_euler("xyz", [float(v) for v in rpy]).as_quat()
    pose.orientation.x = float(qx)
    pose.orientation.y = float(qy)
    pose.orientation.z = float(qz)
    pose.orientation.w = float(qw)
    return pose


def trajectory_length(traj: JointTrajectory) -> float:
    """Rough path length: sum of L2 joint deltas across points."""
    if not traj.points:
        return float("inf")
    total = 0.0
    prev = None
    for pt in traj.points:
        q = np.asarray(pt.positions, dtype=np.float64)
        if prev is not None:
            total += float(np.linalg.norm(q - prev))
        prev = q
    return total


class MoveItPickClient(Node):
    """Plan and execute TCP poses via /move_action; gripper via GripperCommand."""

    def __init__(
        self,
        node_name: str = "openarm_moveit_pick",
        *,
        planning_frame: str = "openarm_body_link0",
        planning_time: float = 5.0,
        velocity_scale: float = 0.3,
        acceleration_scale: float = 0.3,
    ) -> None:
        super().__init__(node_name)
        self.planning_frame = planning_frame
        self.planning_time = float(planning_time)
        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)
        self._move_client = ActionClient(self, MoveGroup, "move_action")
        self._gripper_clients: Dict[str, ActionClient] = {
            side: ActionClient(self, GripperCommand, cfg["gripper_action"])
            for side, cfg in ARM_GROUPS.items()
        }

    def wait_for_servers(self, timeout_sec: float = 30.0) -> bool:
        self.get_logger().info("Waiting for move_action ...")
        if not self._move_client.wait_for_server(timeout_sec=timeout_sec):
            self.get_logger().error("MoveGroup action server not available")
            return False
        for side, client in self._gripper_clients.items():
            if not client.wait_for_server(timeout_sec=5.0):
                self.get_logger().warn(f"{side} gripper action not available")
        return True

    def _pose_constraints(
        self,
        *,
        group: str,
        tcp_link: str,
        pose: Pose,
        pos_tol: float = 0.01,
        ori_tol: float = 0.1,
    ) -> Constraints:
        ps = PoseStamped()
        ps.header.frame_id = self.planning_frame
        ps.pose = pose

        constraints = Constraints()
        pc = PositionConstraint()
        pc.header.frame_id = self.planning_frame
        pc.link_name = tcp_link
        pc.target_point_offset.x = 0.0
        pc.target_point_offset.y = 0.0
        pc.target_point_offset.z = 0.0
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [pos_tol * 2, pos_tol * 2, pos_tol * 2]
        pc.constraint_region.primitives.append(box)
        pc.constraint_region.primitive_poses.append(pose)
        pc.weight = 1.0
        constraints.position_constraints.append(pc)

        oc = OrientationConstraint()
        oc.header.frame_id = self.planning_frame
        oc.link_name = tcp_link
        oc.orientation = pose.orientation
        oc.absolute_x_axis_tolerance = ori_tol
        oc.absolute_y_axis_tolerance = ori_tol
        oc.absolute_z_axis_tolerance = ori_tol
        oc.weight = 1.0
        constraints.orientation_constraints.append(oc)
        return constraints

    def plan_pose(
        self,
        arm: str,
        pose: Pose,
        *,
        plan_only: bool = True,
        pos_tol: float = 0.01,
        ori_tol: float = 0.1,
    ) -> Tuple[bool, Optional[JointTrajectory], str]:
        """Plan (and optionally execute) a TCP pose for left|right arm."""
        import rclpy

        if arm not in ARM_GROUPS:
            raise ValueError(f"arm must be left|right, got {arm}")
        cfg = ARM_GROUPS[arm]
        goal = MoveGroup.Goal()
        req = MotionPlanRequest()
        req.group_name = cfg["group"]
        req.num_planning_attempts = 5
        req.allowed_planning_time = self.planning_time
        req.max_velocity_scaling_factor = self.velocity_scale
        req.max_acceleration_scaling_factor = self.acceleration_scale
        req.goal_constraints.append(
            self._pose_constraints(
                group=cfg["group"],
                tcp_link=cfg["tcp"],
                pose=pose,
                pos_tol=pos_tol,
                ori_tol=ori_tol,
            )
        )
        goal.request = req
        opts = PlanningOptions()
        opts.plan_only = bool(plan_only)
        opts.replan = False
        goal.planning_options = opts

        send_future = self._move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return False, None, "goal rejected"

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        error_code = int(result.error_code.val)
        # moveit_msgs/MoveItErrorCodes SUCCESS = 1
        if error_code != 1:
            return False, None, f"MoveIt error_code={error_code}"

        traj = result.planned_trajectory.joint_trajectory
        if not traj.points:
            return False, None, "empty trajectory"
        return True, traj, "ok"

    def set_gripper(
        self,
        arm: str,
        position: float,
        max_effort: float = 10.0,
        *,
        wait_sec: float = 1.5,
    ) -> bool:
        import rclpy

        client = self._gripper_clients[arm]
        if not client.server_is_ready():
            self.get_logger().warn(f"{arm} gripper not ready; skipping")
            return False
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(max_effort)
        send_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return False
        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + wait_sec
        while not result_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        return True


def plan_arm_sequence(
    client: MoveItPickClient,
    arm: str,
    named_poses: Dict[str, Pose],
    *,
    plan_only: bool = True,
) -> Dict[str, Any]:
    """Plan each named pose in order; return trajectories and total length."""
    trajectories: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    total_len = 0.0
    ok_all = True
    for name, pose in named_poses.items():
        ok, traj, msg = client.plan_pose(arm, pose, plan_only=plan_only)
        if not ok or traj is None:
            ok_all = False
            errors[name] = msg
            trajectories[name] = None
            continue
        trajectories[name] = {
            "joint_names": list(traj.joint_names),
            "points": [
                {
                    "positions": [float(x) for x in pt.positions],
                    "time_from_start": float(
                        pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
                    ),
                }
                for pt in traj.points
            ],
        }
        total_len += trajectory_length(traj)
        # Execute segment if not plan_only (MoveGroup already executed when plan_only=False)
    return {
        "arm": arm,
        "ok": ok_all,
        "length": total_len if ok_all else float("inf"),
        "trajectories": trajectories,
        "errors": errors,
    }


def choose_arm(
    client: MoveItPickClient,
    arm_choice: str,
    named_poses: Dict[str, Pose],
) -> Dict[str, Any]:
    """Plan left, right, or both (auto → shorter successful plan)."""
    arm_choice = arm_choice.lower()
    if arm_choice not in ("left", "right", "auto"):
        raise ValueError("arm must be left|right|auto")

    candidates = ["left", "right"] if arm_choice == "auto" else [arm_choice]
    results: Dict[str, Any] = {}
    best: Optional[Dict[str, Any]] = None
    for arm in candidates:
        res = plan_arm_sequence(client, arm, named_poses, plan_only=True)
        results[arm] = res
        if res["ok"] and (best is None or res["length"] < best["length"]):
            best = res

    return {
        "choice": arm_choice,
        "selected": None if best is None else best["arm"],
        "candidates": results,
        "best": best,
    }
