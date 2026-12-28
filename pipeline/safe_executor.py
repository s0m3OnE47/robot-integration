#!/usr/bin/env python3
"""Executor wrapper: table clearance, live-scene check and droop compensation.

Every motion the skills and the autonomy loop request goes through
:class:`SafeExecutor` before it reaches MoveIt:

1. **Target clearance** (:func:`pipeline.table_guard.check_target`): the
   fingertips and palm of the requested TCP pose must clear every static box.
   A target under the table is refused here, with the numbers, instead of
   being planned.
2. **Static scene present** (``scene_check``): the planning scene must contain
   the static table right now. It is checked on every move, not once, because
   move_group can restart under us and come back with an empty world.
3. **Droop compensation** (:meth:`pipeline.droop.GravityModel.compensate`): the
   arm settles ``tau_g/kp`` below its command, so the command is raised and
   re-tilted until the *settled* tool lands on the target. The result is a joint
   solution chosen by margin in the normal branch, and that is the goal MoveIt
   plans to: a pose goal would let it pick another IK branch with another sag.
4. The inner executor (``MoveItExecutor``) plans, then its ``validator``
   (:class:`pipeline.table_guard.TrajectoryGuard`) checks the whole settled
   path before execution.

Testable without ROS: everything here takes injected callables.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .autonomy import DescentRefused, ExecutionError, Executor
from .table_guard import StaticScene, check_target, resolve_scene
from .unfold import DEFAULT_HOME_XYZ

# Predicted droop near the table is 80-116 mm (docs/DROOP.md). A compensation
# shift beyond this means the IK/fixed point went somewhere unintended.
MAX_COMPENSATION_M = 0.15
# A move shorter than this is an approach, lift or place: keep the configuration
# close to where the arm is, so the elbow does not swing while the hand is low.
APPROACH_LEG_M = 0.15


class SafeExecutor(Executor):
    def __init__(
        self,
        inner: Executor,
        scene: StaticScene,
        *,
        arm: str = "left",
        droop_compensation: bool = True,
        allow_side_swing: bool = False,
        scene_check: Optional[Callable[[], bool]] = None,
        gravity: Any = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.inner = inner
        self.scene = scene
        self.arm = arm
        self.scene_check = scene_check
        self.log = log
        self.droop_compensation = bool(droop_compensation)
        self.allow_side_swing = bool(allow_side_swing)
        self._gm = gravity
        if self.droop_compensation and self._gm is None:
            from .droop import BIMANUAL_URDF, ChainModel, GravityModel

            self._gm = GravityModel(model=ChainModel(BIMANUAL_URDF, arm=arm))
        self._q_seed: Optional[np.ndarray] = None
        self._T_prev: Optional[np.ndarray] = None
        self._T_grasp: Optional[np.ndarray] = None
        self.history: List[Dict[str, Any]] = []

    # -- motion --------------------------------------------------------------

    def unfold_if_needed(self, home_xyz: Sequence[float] = DEFAULT_HOME_XYZ) -> Optional[Any]:
        """Get the arm from hanging to home before any work move.

        Runs only when the hand is at or under the table top; once the arm is up
        it is a no-op. The unfold is planned in joint space through the same
        guard the executor uses, so it cannot route the hand through the table,
        and it is refused - not relaxed - if no via clears.
        """
        from .unfold import arm_model, is_below_table, plan_unfold

        model = self._gm.model if self._gm is not None else arm_model(self.arm)
        getter = getattr(self.inner, "current_joints", None)
        if not callable(getter):
            return None
        q = getter()
        if q is None:
            # not knowing where the arm is must not read as "it is already up"
            raise ExecutionError("no joint state received: cannot tell whether the arm needs to unfold")
        scene = resolve_scene(self.scene)
        if not is_below_table(model, q, scene.table_top_z):
            return None
        held = getattr(self.inner, "held_joints", None)
        plan = plan_unfold(
            self.inner.client, getattr(self.inner, "validator", None),
            arm=self.arm, q_start=q, home_xyz=home_xyz,
            top_z=scene.table_top_z, model=model, allow_side_swing=self.allow_side_swing,
            q_held=held() if callable(held) else None,
        )
        self.history.append({"name": "unfold", "plan": plan.to_dict()})
        self.log(f"  unfold: {plan.reason}; worst clearance {plan.worst_clearance_mm} mm, "
                 f"outermost hand {plan.outermost_xyz}")
        if not plan.ok:
            raise ExecutionError(f"unfold not cleared: {plan.reason}")
        if plan.route != "back_two_via":
            self.log(f"  WARNING: the back route did not clear; unfolding by {plan.route}, "
                     f"hand out to {plan.outermost_xyz}")
        for leg in plan.legs:
            self.inner.move_joints(leg.name, leg.q_to)
        if plan.q_home is not None:
            self._q_seed = np.asarray(plan.q_home, dtype=np.float64)
        return plan

    def _solve(self, T: np.ndarray, *, near: bool = False) -> Any:
        """Compensated joint command for T, from every solver this executor has."""
        seed = self._q_seed
        if seed is None:
            from .joint_calib import reference_work_pose

            seed = reference_work_pose(self._gm.model)
        kw: Dict[str, Any] = {}
        client = getattr(self.inner, "client", None)
        if callable(getattr(client, "compute_ik", None)):
            kw["seeded_ik"] = {"moveit": lambda T_, s: client.compute_ik(self.arm, T_, s)}
            kw["accept"] = lambda q: client.state_valid(self.arm, q)
        return self._gm.compensate(T, q0=seed, orient=True, continuity=near, **kw)

    def pose_margin(self, name: str, T_base: np.ndarray) -> Optional[float]:
        """Joint margin (rad) of the command for this pose, None if it would be refused.

        Same checks as :meth:`move`, without moving or remembering anything.
        """
        T = np.asarray(T_base, dtype=np.float64).reshape(4, 4)
        if not check_target(resolve_scene(self.scene), T, name=name).ok:
            return None
        if not self.droop_compensation or self._gm is None:
            return float("inf")
        q_cmd, info = self._solve(T)
        return None if q_cmd is None else float(info["margin_rad"])

    def move(self, name: str, T_base: np.ndarray) -> None:
        T = np.asarray(T_base, dtype=np.float64).reshape(4, 4)
        rep = check_target(resolve_scene(self.scene), T, name=name)
        entry: Dict[str, Any] = {"name": name, "target_xyz": [round(float(v), 4) for v in T[:3, 3]],
                                 "target_clearance_mm": round(rep.min_clearance_m * 1000.0, 1)}
        if not rep.ok:
            entry["refused"] = rep.reason
            self.history.append(entry)
            raise ExecutionError(f"table guard refused {name}: {rep.reason}")
        if self.scene_check is not None and not self.scene_check():
            entry["refused"] = "static scene missing"
            self.history.append(entry)
            raise ExecutionError(
                f"{name}: static_table is not in the planning scene; refusing to plan "
                "(run scripts/publish_static_scene.py --watch)")
        T_cmd = T
        q_cmd = None
        if self.droop_compensation and self._gm is not None:
            near = (self._T_prev is not None and
                    float(np.linalg.norm(T[:3, 3] - self._T_prev[:3, 3])) < APPROACH_LEG_M)
            q_cmd, info = self._solve(T, near=near)
            if q_cmd is None:
                entry["refused"] = info.get("reason", "compensation failed")
                self.history.append(entry)
                raise ExecutionError(f"{name}: droop compensation failed: {entry['refused']}")
            T_cmd = np.array(self._gm.model.rigid.tcp_pose(q_cmd), dtype=np.float64)     # as MoveIt sees it
            shift = float(np.linalg.norm(T_cmd[:3, 3] - T[:3, 3]))
            if shift > MAX_COMPENSATION_M or (info.get("residual_mm") or 0.0) > 5.0:
                entry["refused"] = (f"compensation implausible: shift {shift * 1000:.0f} mm, "
                                    f"residual {info.get('residual_mm')} mm")
                self.history.append(entry)
                raise ExecutionError(f"{name}: {entry['refused']}")
            self._q_seed = q_cmd
            entry["droop_mm"] = info.get("predicted_droop_mm")
            entry["command_xyz"] = [round(float(v), 4) for v in T_cmd[:3, 3]]
            entry["q_cmd"] = [round(float(v), 4) for v in q_cmd]
            entry["margin_rad"] = info.get("margin_rad")
            entry["solver"] = info.get("solver")
            entry["sag_mm"] = info.get("sag_at_solution_mm")
            self.log(f"  {name}: droop-compensated command raised by "
                     f"{np.round((T_cmd[:3, 3] - T[:3, 3]) * 1000, 1).tolist()} mm, "
                     f"joint margin {info.get('margin_rad')} rad ({info.get('solver')})")
        self.history.append(entry)
        to_config = getattr(self.inner, "move_to_config", None)
        if callable(to_config) and q_cmd is not None:
            to_config(name, T_cmd, q_cmd)
        else:
            self.inner.move(name, T_cmd)
        self._T_prev = T
        if name == "grasp":
            self._T_grasp = T

    # -- measured sag --------------------------------------------------------------

    def sag_report(self, T_grasp: np.ndarray, *, object_top_z: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Measured against predicted sag at the current target, carried to ``T_grasp``.

        None when there is nothing to compare: droop compensation off, no move yet,
        or an executor with no joint measurement (fakes). Raises ExecutionError when
        the measurement should exist and does not.
        """
        measure = getattr(self.inner, "measured_joints", None)
        if not self.droop_compensation or self._gm is None or self._T_prev is None \
                or self._q_seed is None or not callable(measure):
            return None
        q_measured = measure()
        if q_measured is None:
            raise ExecutionError("no joint state received: cannot measure the sag")
        T = np.asarray(T_grasp, dtype=np.float64).reshape(4, 4)
        q_grasp, info = self._solve(T, near=True)
        if q_grasp is None:
            raise ExecutionError(f"grasp cannot be compensated: {info.get('reason')}")
        from .sag_check import measured_sag_report

        scene = resolve_scene(self.scene)
        return measured_sag_report(
            self._gm.model, self._gm, T_target=self._T_prev, q_cmd=self._q_seed, q_measured=q_measured,
            T_grasp=T, q_grasp_cmd=q_grasp, table_top_z=scene.table_top_z,
            fingertip_m=scene.clearance.fingertip_m, object_top_z=object_top_z,
            leg_trace=getattr(self.inner, "last_leg_joints", None))

    def descent_check(self, T_grasp: np.ndarray) -> Optional[Dict[str, Any]]:
        """Refuse the descent if the measured sag puts the pads under ``fingertip_m``."""
        rep = self.sag_report(T_grasp)
        if rep is None:
            return None
        self.history.append({"name": "descent_check", **rep})
        self.log(f"  descent check: pads {rep['pad_height_mm']} mm above the table using measured sag "
                 f"(model {rep['pad_height_model_mm']}, need {rep['required_pad_height_mm']})")
        if not rep["descent_ok"]:
            raise DescentRefused(
                f"pads would be {rep['pad_height_mm']} mm above the table using the measured sag, "
                f"need {rep['required_pad_height_mm']} mm (sag difference {rep['sag_error_mm']} mm)")
        return rep

    # -- delegation ------------------------------------------------------------

    def retreat(self) -> None:
        # through move(), so it is compensated and stays in the branch it started in
        if self._T_grasp is None or not self.droop_compensation:
            self.inner.retreat()
            return
        T = self._T_grasp.copy()
        T[:3, 3] = T[:3, 3] - T[:3, 2] * float(getattr(self.inner, "retreat_m", 0.05))
        self.move("retreat", T)

    def open_gripper(self) -> Any:
        return self.inner.open_gripper()

    def close_gripper(self, position_m: float) -> Any:
        return self.inner.close_gripper(position_m)

    def finger_position(self) -> float:
        return self.inner.finger_position()

    def abort(self) -> None:
        self.inner.abort()

    def now(self) -> float:
        return self.inner.now()

    def __getattr__(self, item: str) -> Any:   # shutdown(), client, ...
        return getattr(self.inner, item)


def live_scene_checker(node: Any, ids: Optional[List[str]] = None, timeout: float = 3.0) -> Callable[[], bool]:
    """Callable that asks move_group whether the static objects are present."""
    want = set(ids or ["static_table"])

    def check() -> bool:
        import rclpy
        from moveit_msgs.msg import PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene

        cli = node.create_client(GetPlanningScene, "/get_planning_scene")
        if not cli.wait_for_service(timeout_sec=timeout):
            return False
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
        if not fut.done() or fut.result() is None:
            return False
        have = {co.id for co in fut.result().scene.world.collision_objects}
        return want <= have

    return check


__all__ = ["SafeExecutor", "live_scene_checker"]
