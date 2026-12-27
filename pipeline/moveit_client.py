"""MoveIt MoveGroup action client for bimanual OpenArm pick-and-place."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from builtin_interfaces.msg import Duration
from control_msgs.action import ParallelGripperCommand
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    OrientationConstraint,
    PlanningOptions,
    PositionConstraint,
)
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory

TOUCH_M = 0.001                          # friction alone holds the fingers back 0.4 mm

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


@dataclass(frozen=True)
class GripperResult:
    """Outcome of one gripper command.

    ``ok`` is True only when the controller said the fingers settled: either
    they reached the commanded position (``reached_goal``) or they stopped
    against something (``stalled``). A close on an object legitimately stalls,
    so ``ok`` does not mean "grasped" -- read ``stalled`` and ``position`` for
    that. Every other path (server missing, goal rejected, aborted without
    settling, no result before the deadline) sets ``ok=False`` and says why in
    ``detail``.

    Note: ``max_effort`` is advisory on this hardware. The effort command
    interface is written by the controller but the OpenArm v10 hardware plugin
    passes torque 0.0 to the finger motor (v10_simple_hardware.cpp:436-438), so
    no effort value limits grip force.
    """

    ok: bool
    arm: str
    command: float
    position: Optional[float]
    reached_goal: bool
    stalled: bool
    outcome: str
    detail: str

    def __bool__(self) -> bool:
        return self.ok


def T_to_pose(T: np.ndarray) -> Pose:
    from pipeline.rotations import R_to_quat_xyzw   # numpy only: no scipy in the ROS python

    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    pose = Pose()
    pose.position.x = float(T[0, 3])
    pose.position.y = float(T[1, 3])
    pose.position.z = float(T[2, 3])
    qx, qy, qz, qw = R_to_quat_xyzw(T[:3, :3])
    pose.orientation.x = float(qx)
    pose.orientation.y = float(qy)
    pose.orientation.z = float(qz)
    pose.orientation.w = float(qw)
    return pose


def pose_from_xyz_rpy(xyz: Sequence[float], rpy: Sequence[float]) -> Pose:
    from pipeline.rotations import R_to_quat_xyzw, rpy_to_R

    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = [float(v) for v in xyz]
    qx, qy, qz, qw = R_to_quat_xyzw(rpy_to_R(rpy))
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
    """Plan and execute TCP poses via /move_action; gripper via ParallelGripperCommand."""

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
            side: ActionClient(self, ParallelGripperCommand, cfg["gripper_action"])
            for side, cfg in ARM_GROUPS.items()
        }

    def wait_for_servers(self, timeout_sec: float = 30.0) -> bool:
        self.get_logger().info("Waiting for move_action ...")
        if not self._move_client.wait_for_server(timeout_sec=timeout_sec):
            self.get_logger().error("MoveGroup action server not available")
            return False
        for side, client in self._gripper_clients.items():
            if not client.wait_for_server(timeout_sec=5.0):
                self.get_logger().warning(f"{side} gripper action not available")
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
        start_state: Optional[Any] = None,
    ) -> Tuple[bool, Optional[JointTrajectory], str]:
        """Plan (and optionally execute) a TCP pose for left|right arm.

        A pose goal is free to land in the folded IK branch (J1 ~ -3.3, J2 ~ -2.5).
        To hold a configuration, solve it first and use :meth:`plan_joints`.

        ``start_state`` (``moveit_msgs/RobotState``) makes the plan start from a
        given joint configuration instead of the robot's current one. Without it
        every leg of a multi-stage transfer is planned from wherever the arm is
        *now*, so legs 2..n are planned from the wrong state - which is exactly
        how the lift/transit/place legs fail with 99999 while direct IK says the
        same targets are reachable.
        """
        if not plan_only:
            from pipeline.pickup_guard import require_pickup
            require_pickup(arm)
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
        if start_state is not None:
            req.start_state = start_state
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

    def _arm_state(self, arm: str, q: Sequence[float]) -> Any:
        from moveit_msgs.msg import RobotState

        rs = RobotState()
        rs.joint_state = JointState()
        rs.joint_state.name = list(ARM_GROUPS[arm]["joints"])
        rs.joint_state.position = [float(v) for v in np.asarray(q).reshape(7)]
        rs.is_diff = True           # everything else stays as move_group sees it
        return rs

    def _call(self, name: str, srv_type: Any, service: str, request: Any, timeout: float) -> Any:
        """Blocking service call on a client created once; None if it does not answer."""
        import rclpy

        clients = self.__dict__.setdefault("_service_clients", {})
        cli = clients.get(name)
        if cli is None:
            cli = clients[name] = self.create_client(srv_type, service)
        if not cli.wait_for_service(timeout_sec=timeout):
            return None
        fut = cli.call_async(request)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result() if fut.done() else None

    def compute_ik(self, arm: str, T: np.ndarray, seed: Sequence[float],
                   *, timeout: float = 0.05, avoid_collisions: bool = True) -> Optional[np.ndarray]:
        """MoveIt ``/compute_ik`` for one pose from one seed. No motion."""
        from moveit_msgs.srv import GetPositionIK

        cfg = ARM_GROUPS[arm]
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name = cfg["group"]
        ik.ik_link_name = cfg["tcp"]
        ik.avoid_collisions = bool(avoid_collisions)
        ik.robot_state = self._arm_state(arm, seed)
        ik.timeout.sec = int(timeout)
        ik.timeout.nanosec = int((timeout % 1.0) * 1e9)
        ps = PoseStamped()
        ps.header.frame_id = self.planning_frame
        ps.pose = T_to_pose(T)
        ik.pose_stamped = ps
        res = self._call("compute_ik", GetPositionIK, "/compute_ik", req, 5.0)
        if res is None or int(res.error_code.val) != 1:
            return None
        got = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        return np.asarray([got[j] for j in cfg["joints"]], dtype=np.float64)

    def state_valid(self, arm: str, q: Sequence[float]) -> bool:
        """MoveIt ``/check_state_validity``: collisions at ``q``, the other arm included."""
        from moveit_msgs.srv import GetStateValidity

        req = GetStateValidity.Request()
        req.group_name = ARM_GROUPS[arm]["group"]
        req.robot_state = self._arm_state(arm, q)
        res = self._call("state_valid", GetStateValidity, "/check_state_validity", req, 5.0)
        return bool(res is not None and res.valid)

    def plan_joints(
        self,
        arm: str,
        positions: Sequence[float],
        *,
        plan_only: bool = True,
        start_state: Optional[Any] = None,
        tol: float = 0.0005,
    ) -> Tuple[bool, Optional[JointTrajectory], str]:
        """Plan to an exact joint configuration.

        ``tol`` is how far from the asked value the planner may end, per joint. At
        2 mrad a grasp ended up to 0.4 mm either side of its target from one plan
        to the next (2026-11-05), against 0.4 mm of pad margin.

        A pose goal is satisfied anywhere inside its position/orientation
        tolerances, and MoveIt accepts the first sample the planner reaches: on
        the 2026-11-04 transfer that put the tool 0.16 rad off the requested
        orientation, which drags the TCP sideways at grasp depth. A joint goal
        has no such freedom - the endpoint is the configuration you asked for.
        """
        if not plan_only:
            from pipeline.pickup_guard import require_pickup
            require_pickup(arm)
        import rclpy

        if arm not in ARM_GROUPS:
            raise ValueError(f"arm must be left|right, got {arm}")
        cfg = ARM_GROUPS[arm]
        joints = list(cfg["joints"])
        if len(positions) != len(joints):
            raise ValueError(f"expected {len(joints)} joint values, got {len(positions)}")

        goal = MoveGroup.Goal()
        req = MotionPlanRequest()
        req.group_name = cfg["group"]
        req.num_planning_attempts = 5
        req.allowed_planning_time = self.planning_time
        req.max_velocity_scaling_factor = self.velocity_scale
        req.max_acceleration_scaling_factor = self.acceleration_scale
        cs = Constraints()
        for name, pos in zip(joints, positions):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = float(pos)
            jc.tolerance_above = float(tol)
            jc.tolerance_below = float(tol)
            jc.weight = 1.0
            cs.joint_constraints.append(jc)
        req.goal_constraints.append(cs)
        if start_state is not None:
            req.start_state = start_state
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
        max_effort: Optional[float] = None,
        *,
        timeout_sec: float = 5.0,
    ) -> GripperResult:
        """Command one gripper and wait for the controller's result.

        Uses ``control_msgs/action/ParallelGripperCommand``, which is what
        ``parallel_gripper_action_controller/GripperActionController`` serves on
        Lyrical -- a ``control_msgs/GripperCommand`` client never matches that
        server, so the goal is silently undeliverable.

        Returns a :class:`GripperResult`; it is falsy on every failure path. On
        timeout the outstanding goal is cancelled so the fingers are not left
        squeezing an object after the caller has given up.
        """
        import rclpy

        if arm not in ARM_GROUPS:
            raise ValueError(f"arm must be left|right, got {arm}")
        cfg = ARM_GROUPS[arm]
        client = self._gripper_clients[arm]
        command = float(position)

        def _fail(outcome: str, detail: str) -> GripperResult:
            self.get_logger().error(detail)
            return GripperResult(
                ok=False,
                arm=arm,
                command=command,
                position=None,
                reached_goal=False,
                stalled=False,
                outcome=outcome,
                detail=detail,
            )

        if not client.wait_for_server(timeout_sec=2.0):
            return _fail(
                "not_ready",
                f"{arm} gripper action {cfg['gripper_action']} not available",
            )

        goal = ParallelGripperCommand.Goal()
        goal.command = JointState()
        goal.command.name = [cfg["gripper_joint"]]
        goal.command.position = [command]
        if max_effort is not None:
            goal.command.effort = [float(max_effort)]

        send_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=timeout_sec)
        if not send_future.done():
            return _fail(
                "timeout",
                f"{arm} gripper {command:.4f} m: goal was not sent within {timeout_sec:.1f} s",
            )
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return _fail("rejected", f"{arm} gripper {command:.4f} m: goal rejected")

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + timeout_sec
        while not result_future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not result_future.done():
            cancel_future = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=1.0)
            return _fail(
                "timeout",
                f"{arm} gripper {command:.4f} m: no result after {timeout_sec:.1f} s "
                "(goal cancelled)",
            )

        wrapped = result_future.result()
        result = wrapped.result
        positions = list(result.state.position) if result is not None else []
        position_seen = float(positions[0]) if positions else None
        reached = bool(result is not None and result.reached_goal)
        stalled = bool(result is not None and result.stalled)
        settled = reached or stalled
        outcome = "reached" if reached else ("stalled" if stalled else "aborted")
        detail = (
            f"{arm} gripper -> {command:.4f} m: {outcome} "
            f"(q={position_seen if position_seen is None else round(position_seen, 4)}, "
            f"status={int(wrapped.status)})"
        )
        if settled:
            self.get_logger().info(detail)
        else:
            self.get_logger().error(detail)
        return GripperResult(
            ok=settled,
            arm=arm,
            command=command,
            position=position_seen,
            reached_goal=reached,
            stalled=stalled,
            outcome=outcome,
            detail=detail,
        )


    def squeeze_gripper(self, arm: str, read: Any, force_n: float, speed: float, *,
                        period: float = 0.1) -> GripperResult:
        """Close slowly until the fingers feel something, then hold it with about ``force_n`` per finger.

        ``read`` gives the finger position, m. ``stalled`` in the result: something is held; if not, the gripper
        closed completely. The controller has no speed or force setting: one goal makes the fingers jump, and
        the force is the motor's stiffness times how far the goal lies behind the fingers. So the goal moves
        in small steps, each replacing the one before. When the caller is killed the fingers stay at the last one.
        """
        import rclpy

        from .autonomy import FINGER_N_PER_M

        client = self._gripper_clients[arm]
        want = float(force_n) / FINGER_N_PER_M
        q = command = float(read())
        seen, felt, at_end = [q], False, 0
        if client.wait_for_server(timeout_sec=2.0):        # if not, set_gripper reports it
            next_at = time.monotonic()
            while at_end < 5:                              # closed: some more looks, so the fingers can catch up
                command = max(0.0, command - speed * period)
                at_end += command == 0.0
                goal = ParallelGripperCommand.Goal()
                goal.command = JointState()
                goal.command.name = [ARM_GROUPS[arm]["gripper_joint"]]
                goal.command.position = [command]
                sent = client.send_goal_async(goal)
                rclpy.spin_until_future_complete(self, sent, timeout_sec=1.0)
                handle = sent.result() if sent.done() else None
                if handle is None or not handle.accepted:  # never go on with a jump over the missing steps
                    detail = f"{arm} gripper {command:.4f} m: step not accepted, the fingers stay there"
                    self.get_logger().error(detail)
                    return GripperResult(ok=False, arm=arm, command=command, position=q, reached_goal=False,
                                         stalled=False, outcome="rejected", detail=detail)
                next_at = max(next_at + period, time.monotonic())   # late steps are not caught up
                while time.monotonic() < next_at:
                    rclpy.spin_once(self, timeout_sec=max(0.0, next_at - time.monotonic()))
                q = float(read())
                seen.append(q)
                still = len(seen) > 3 and abs(seen[-1] - seen[-4]) < 0.0003
                felt = still and q - command >= max(want, TOUCH_M)
                if felt:
                    command = max(0.0, q - want)
                    break
        done = self.set_gripper(arm, command)
        return replace(done, stalled=felt, position=float(read()))


def plan_arm_sequence(
    client: MoveItPickClient,
    arm: str,
    named_poses: Dict[str, Pose],
    *,
    plan_only: bool = True,
    chain: bool = True,
    start_state: Optional[Any] = None,
    pos_tol: float = 0.01,
    ori_tol: float = 0.1,
) -> Dict[str, Any]:
    """Plan the named poses in order, chaining each leg from the previous one.

    With ``chain`` (the default) leg *n+1* is planned with the *end state of leg
    n* as its ``start_state``. Without it every leg is planned from the robot's
    live state, which is only correct for the first leg: the rest are planned
    from a configuration the arm will not be in. That defect produced three
    consecutive 99999 plans on the 2026-11-04 transfer while direct IK returned
    success for the same targets.

    A failed leg stops the sequence instead of being skipped: the remaining legs
    would otherwise be chained from a state the arm never reaches.
    """
    from moveit_msgs.msg import RobotState
    from sensor_msgs.msg import JointState as _JointState

    trajectories: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    start_states: Dict[str, List[float]] = {}
    total_len = 0.0
    ok_all = True

    for name, pose in named_poses.items():
        start_states[name] = (
            None if start_state is None else [float(v) for v in start_state.joint_state.position]
        )
        ok, traj, msg = client.plan_pose(
            arm, pose, plan_only=plan_only, pos_tol=pos_tol, ori_tol=ori_tol,
            start_state=start_state if chain else None,
        )
        if not ok or traj is None:
            ok_all = False
            errors[name] = msg
            trajectories[name] = None
            break

        joint_names = list(traj.joint_names) or list(ARM_GROUPS[arm]["joints"])
        trajectories[name] = {
            "joint_names": joint_names,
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

        if chain and traj.points:
            rs = RobotState()
            rs.joint_state = _JointState()
            rs.joint_state.name = joint_names
            rs.joint_state.position = [float(v) for v in traj.points[-1].positions]
            start_state = rs

    return {
        "arm": arm,
        "ok": ok_all,
        "chain": bool(chain),
        "length": total_len if ok_all else float("inf"),
        "trajectories": trajectories,
        "start_states": start_states,
        "errors": errors,
        "failed_at": None if ok_all else list(errors)[-1],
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
