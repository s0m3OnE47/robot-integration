#!/usr/bin/env python3
"""Measure gravity droop: command poses, wait, record commanded vs actual.

This is the characterisation tool behind ``pipeline/droop.py``. It needs the
robot, CAN and move_group, so it is run by a human with the arm in view, never
in CI and never by an agent:

    # plan only, no motion (safe to run any time move_group is up)
    python3 scripts/droop_sweep.py --plan-only

    # the real sweep: ~12 poses, 0.05 velocity scale, 3 s settle each
    python3 scripts/droop_sweep.py --execute --poses 12 --settle 3.0

What it does per pose
  1. asks MoveIt to plan to the pose (``plan_only``), and records the
     commanded joint vector = the last point of the planned trajectory;
  2. executes that trajectory through the same action the pick uses;
  3. waits ``--settle`` seconds with no command, so the arm reaches its
     gravity equilibrium;
  4. reads ``/joint_states`` and the body->TCP transform, and stores
     (q_cmd, q_actual, tcp_cmd, tcp_actual).

Output: JSON that ``pipeline.droop.DroopRecord`` reads directly, plus a fitted
``kp`` per joint and the model-vs-measurement residual.

Design notes
  * Every pose is planned from the *previous* pose, so the arm never swings far
    between samples and a failure cannot leave it mid-reach.
  * The sweep stops on the first failed plan or the first tracking error; a
    partial sweep is still informative and is written out either way.
  * ``--settle`` must be long enough to be at rest: with kd 0.6-2.75 and a
    4 kg distal mass, 2 s is marginal and 3 s is not.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.droop import (  # noqa: E402
    LEFT_JOINTS,
    TCP_LINK,
    DroopRecord,
    GravityModel,
    summarise,
)


def sweep_targets(n: int, seed: int = 0) -> List[np.ndarray]:
    """Poses spread over the pick workspace, straight down and tilted.

    Deliberately biased to where picking happens (z 0.18-0.35, x 0.20-0.34) and
    varied in orientation, because droop depends on configuration, not just on
    position: a sweep of one pose repeated would fit a model of nothing.
    """
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        x = float(rng.uniform(0.20, 0.34))
        y = float(rng.uniform(-0.10, 0.20))
        z = float(rng.uniform(0.18, 0.35))
        tilt = float(rng.uniform(0.0, 0.5))          # rad away from straight down
        yaw = float(rng.uniform(-np.pi, np.pi))
        T = np.eye(4)
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])          # tool +Z down
        Ry = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0],
                       [-np.sin(tilt), 0, np.cos(tilt)]])
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = [x, y, z]
        poses.append(T)
    return poses


class Sweep:
    def __init__(self, *, arm: str = "left", settle: float = 3.0,
                 velocity_scale: float = 0.05) -> None:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState

        from pipeline.moveit_client import MoveItPickClient, T_to_pose

        self.rclpy = rclpy
        self.T_to_pose = T_to_pose
        self.arm = arm
        self.settle = float(settle)
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("droop_sweep")
        self.client = MoveItPickClient(
            node_name="droop_sweep_moveit",
            velocity_scale=velocity_scale,
            acceleration_scale=velocity_scale,
        )
        self.joint_names = LEFT_JOINTS if arm == "left" else [
            n.replace("left", "right") for n in LEFT_JOINTS
        ]
        self.latest: Dict[str, float] = {}
        self.node.create_subscription(JointState, "/joint_states", self._on_js, 10)

    # -- ROS plumbing ---------------------------------------------------

    def _on_js(self, msg) -> None:
        self.latest.update(dict(zip(msg.name, msg.position)))

    def _spin_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def wait_joint_states(self, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if all(n in self.latest for n in self.joint_names):
                return True
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        return False

    def tcp_from_tf(self) -> Optional[np.ndarray]:
        """body -> TCP from TF, if the tree is up. Returns None when it is not."""
        from rclpy.time import Time
        from tf2_ros import Buffer, TransformListener

        if not hasattr(self, "_tf"):
            self._tf = Buffer()
            self._tf_listener = TransformListener(self._tf, self.node)
            self._spin_for(1.0)
        try:
            tr = self._tf.lookup_transform("openarm_body_link0", TCP_LINK, Time())
        except Exception:
            return None
        t = tr.transform.translation
        return np.array([t.x, t.y, t.z])

    # -- one pose -------------------------------------------------------

    def run_pose(self, T_des: np.ndarray) -> Optional[DroopRecord]:
        from moveit_msgs.action import ExecuteTrajectory
        from moveit_msgs.msg import RobotTrajectory
        from rclpy.action import ActionClient

        ok, traj, msg = self.client.plan_pose(self.arm, self.T_to_pose(T_des))
        if not ok or traj is None:
            print(f"    plan failed: {msg}")
            return None

        q_cmd = np.array([float(v) for v in traj.points[-1].positions])
        if not hasattr(self, "_exec"):
            self._exec = ActionClient(self.client, ExecuteTrajectory, "execute_trajectory")
            if not self._exec.wait_for_server(timeout_sec=10.0):
                print("    execute_trajectory not available")
                return None

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = RobotTrajectory()
        goal.trajectory.joint_trajectory = traj
        send = self._exec.send_goal_async(goal)
        self.rclpy.spin_until_future_complete(self.client, send, timeout_sec=10.0)
        handle = send.result() if send.done() else None
        if handle is None or not handle.accepted:
            print("    trajectory rejected")
            return None
        res_future = handle.get_result_async()
        end = time.monotonic() + 60.0
        while not res_future.done() and time.monotonic() < end:
            self.rclpy.spin_once(self.client, timeout_sec=0.05)
        if not res_future.done():
            handle.cancel_goal_async()
            print("    timed out")
            return None
        if int(res_future.result().result.error_code.val) != 1:
            print(f"    execute failed: {res_future.result().result.error_code.val}")
            return None

        # settle: no command, just let gravity reach equilibrium
        self._spin_for(self.settle)
        q_act = np.array([self.latest[n] for n in self.joint_names])
        return DroopRecord(
            q_cmd=q_cmd,
            q_actual=q_act,
            tcp_cmd=T_des[:3, 3].tolist(),
            tcp_actual=None if (t := self.tcp_from_tf()) is None else t.tolist(),
        )

    def close(self) -> None:
        self.client.destroy_node()
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["left", "right"], default="left")
    ap.add_argument("--poses", type=int, default=12)
    ap.add_argument("--settle", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=0.05,
                    help="velocity/acceleration scale (default 0.05)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "droop" / "sweep.json"))
    ap.add_argument("--plan-only", action="store_true", default=True,
                    help="plan and print, never move (default)")
    ap.add_argument("--execute", dest="plan_only", action="store_false",
                    help="actually move the arm - human present, arm in view")
    args = ap.parse_args(argv)

    if args.speed > 0.10:
        print("refusing: speed > 0.10 for a characterisation sweep", file=sys.stderr)
        return 2

    targets = sweep_targets(args.poses)
    model = GravityModel()

    if args.plan_only:
        print("plan-only: no motion. Targets and the model's prediction at the "
              "current zero pose:")
        for i, T in enumerate(targets):
            print(f"  {i:2d} target {np.round(T[:3, 3], 3).tolist()} "
                  f"(tilt {np.degrees(np.arccos(-T[2, 2])):.0f} deg)")
        print("\nmodel at a representative pose:")
        q = np.array([0.0, 0.6, 0.0, 1.2, 0.0, 0.0, 0.0])
        print("  " + summarise(model.predict(q)))
        print("\nrun with --execute (human present) to record the real sweep.")
        return 0

    from pipeline.hand_go import go, locked
    if locked():
        return 2
    if not sys.stdin.isatty():
        print("refusing --execute without a terminal: this moves the arm",
              file=sys.stderr)
        return 2
    print(f"About to move the {args.arm} arm through {args.poses} poses at "
          f"speed {args.speed}. Arm clear.")
    from pipeline.table_guard import StaticScene, unmeasured_desk
    print(unmeasured_desk(StaticScene.load()), flush=True)
    if not go(f"The {args.arm} arm will move through {args.poses} poses."):
        return 2

    sweep = Sweep(arm=args.arm, settle=args.settle, velocity_scale=args.speed)
    records: List[DroopRecord] = []
    try:
        if not sweep.wait_joint_states():
            print("no /joint_states; is ros2_control up?", file=sys.stderr)
            return 2
        for i, T in enumerate(targets):
            print(f"[{i + 1}/{len(targets)}] {np.round(T[:3, 3], 3).tolist()}")
            rec = sweep.run_pose(T)
            if rec is None:
                print("  stopping the sweep")
                break
            records.append(rec)
            print(f"  dq {np.round(np.degrees(rec.dq), 2).tolist()} deg"
                  + ("" if rec.tcp_error is None else
                     f"  tcp error {np.round(rec.tcp_error * 1000, 1).tolist()} mm"))
    finally:
        sweep.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "arm": args.arm,
        "settle_s": args.settle,
        "speed": args.speed,
        "records": [r.to_dict() for r in records],
    }
    if records:
        model = GravityModel()
        nominal = model.fit_report(records)
        payload["model_nominal_kp"] = nominal
        fitted = GravityModel(kp=model.kp)
        fitted.fit_kp(records)
        payload["kp_fitted"] = [round(float(v), 2) for v in fitted.kp]
        payload["model_fitted_kp"] = fitted.fit_report(records)
        out.with_suffix(".fitted.json").write_text(json.dumps(payload, indent=2))
        print(f"\nnominal kp model: rms residual {nominal['rms_residual_mm']} mm")
        print(f"fitted kp {payload['kp_fitted']}: "
              f"rms residual {payload['model_fitted_kp']['rms_residual_mm']} mm")
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
