#!/usr/bin/env python3
"""Execute ONLY the pregrasp segment of an existing pick_plan.json.

Splits the staged commissioning in two: this stops the arm hovering over the
target so a human can confirm the approach before anything closes or lifts.
The trajectory carries the timing MoveIt planned at, so it is already scaled.

    python3 scripts/approach_only.py --run-dir outputs/grasp_runs/<ts> --dry-run
    python3 scripts/approach_only.py --run-dir outputs/grasp_runs/<ts> --execute

Moves only after a typed GO, never with OPENARM_NO_MOTION set.
Requires ros2_control up and move_group to have produced pick_plan.json.
Ctrl-C stops the client; scripts/stop.sh cancels the accepted goal.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.hand_go import go
from pipeline.pickup_guard import require_trajectories

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import RobotTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class Approacher(Node):
    def __init__(self) -> None:
        super().__init__("openarm_approach_only")
        self.q: dict[str, float] = {}
        self.create_subscription(
            JointState, "/joint_states",
            lambda m: [self.q.__setitem__(k, v) for k, v in zip(m.name, m.position)], 10)
        self._exec = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")

    def refresh(self, n: int = 20) -> None:
        for _ in range(n):
            rclpy.spin_once(self, timeout_sec=0.02)

    def send(self, traj_data: dict, arm: str) -> bool:
        require_trajectories(arm, [traj_data])
        traj = JointTrajectory()
        traj.joint_names = list(traj_data["joint_names"])
        for pt in traj_data["points"]:
            jp = JointTrajectoryPoint()
            jp.positions = [float(x) for x in pt["positions"]]
            t = float(pt["time_from_start"])
            sec = int(t)
            jp.time_from_start = Duration(sec=sec, nanosec=int(round((t - sec) * 1e9)))
            traj.points.append(jp)
        goal = ExecuteTrajectory.Goal()
        rt = RobotTrajectory()
        rt.joint_trajectory = traj
        goal.trajectory = rt

        if not self._exec.wait_for_server(timeout_sec=10.0):
            print("execute_trajectory server unavailable", file=sys.stderr)
            return False
        send = self._exec.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            print("trajectory rejected", file=sys.stderr)
            return False
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        code = int(res_fut.result().result.error_code.val)
        if code != 1:
            print(f"execute failed error_code={code}", file=sys.stderr)
            return False
        self.refresh()
        return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.execute == args.dry_run:
        print("pass exactly one of --dry-run or --execute", file=sys.stderr)
        return 2

    plan_path = Path(args.run_dir) / "pick_plan.json"
    plan = json.loads(plan_path.read_text())
    best = (plan.get("moveit") or {}).get("best") or {}
    traj = (best.get("trajectories") or {}).get("pregrasp")
    if not traj:
        print(f"no pregrasp trajectory in {plan_path}", file=sys.stderr)
        return 1

    names = list(traj["joint_names"])
    pts = traj["points"]
    dur = float(pts[-1]["time_from_start"])
    print(f"arm       : {best.get('arm')}")
    print(f"joints    : {names}")
    print(f"waypoints : {len(pts)}   duration {dur:.1f} s")
    print(f"start     : {[round(v, 3) for v in pts[0]['positions']]}")
    print(f"end       : {[round(v, 3) for v in pts[-1]['positions']]}")

    if args.dry_run:
        print("\n--dry-run: nothing sent.")
        return 0

    try:
        require_trajectories(best.get("arm"), [traj])
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    if not go(f"The {best.get('arm')} arm will move to the pregrasp, {dur:.0f} s."):
        return 2
    rclpy.init()
    node = Approacher()
    try:
        for _ in range(60):
            if all(k in node.q for k in names):
                break
            rclpy.spin_once(node, timeout_sec=0.1)
        now = [round(node.q.get(k, float("nan")), 3) for k in names]
        print(f"current   : {now}")
        drift = max(abs(node.q[k] - pts[0]["positions"][i]) for i, k in enumerate(names))
        if drift > 0.15:
            print(f"REFUSING: current joints differ from the plan start by {drift:.2f} rad. "
                  "Re-plan; the robot has moved since.", file=sys.stderr)
            return 3
        print("\nsending pregrasp ...")
        t0 = time.time()
        if not node.send(traj, best.get("arm")):
            return 1
        print(f"approach complete in {time.time() - t0:.1f} s")
        node.refresh(30)
        print(f"final     : {[round(node.q[k], 3) for k in names]}")
        print("\nArm is hovering at pregrasp. Nothing has closed or lifted.")
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
