#!/usr/bin/env python3
"""Walk one arm's joints one at a time: out, hold, back. For model verification.

Each joint moves a small fixed angle from where it currently is, holds so the
operator can compare the real arm against RViz, then returns. Only ONE joint is
in motion at any time, so a wrong mapping is immediately attributable.

    python3 scripts/joint_probe.py --arm left --joints 2 3 4 5 6 7 --deg 10
    python3 scripts/joint_probe.py --arm left --joints 2 --deg 10 --dry-run

Requires the joint_trajectory_controller for that side. Aborts the walk on the
first failed trajectory. Moves only after a typed GO, never with OPENARM_NO_MOTION set. Ctrl-C stops the client; scripts/stop.sh cancels the
accepted goal.
"""

from __future__ import annotations

import argparse
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = {
    "left": [f"openarm_left_joint{i}" for i in range(1, 8)],
    "right": [f"openarm_right_joint{i}" for i in range(1, 8)],
}
ARM_ACTION = {
    "left": "/left_joint_trajectory_controller/follow_joint_trajectory",
    "right": "/right_joint_trajectory_controller/follow_joint_trajectory",
}


def _dur(sec: float) -> Duration:
    s = int(sec)
    ns = int(round((sec - s) * 1e9))
    if ns >= 1_000_000_000:
        s += 1
        ns -= 1_000_000_000
    return Duration(sec=s, nanosec=ns)


class Prober(Node):
    def __init__(self) -> None:
        super().__init__("openarm_joint_probe")
        self.q: dict[str, float] = {}
        self.create_subscription(
            JointState, "/joint_states",
            lambda m: [self.q.__setitem__(k, v) for k, v in zip(m.name, m.position)],
            10,
        )
        self._arm_clients = {
            side: ActionClient(self, FollowJointTrajectory, name)
            for side, name in ARM_ACTION.items()
        }

    def refresh(self, n: int = 10) -> None:
        for _ in range(n):
            rclpy.spin_once(self, timeout_sec=0.02)

    def goto(self, side: str, target: list[float], seconds: float) -> bool:
        names = ARM_JOINTS[side]
        start = [self.q[k] for k in names]
        traj = JointTrajectory()
        traj.joint_names = list(names)
        steps = 20
        for i in range(1, steps + 1):
            a = i / steps
            pt = JointTrajectoryPoint()
            pt.positions = [s + (t - s) * a for s, t in zip(start, target)]
            pt.velocities = [0.0] * len(names)
            pt.time_from_start = _dur(seconds * a)
            traj.points.append(pt)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        send = self._arm_clients[side].send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send)
        handle = send.result()
        if handle is None or not handle.accepted:
            print(f"  {side}: goal rejected", file=sys.stderr)
            return False
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        code = res_fut.result().result.error_code
        if code != 0:
            print(f"  {side}: trajectory failed error_code={code}", file=sys.stderr)
            return False
        self.refresh()
        return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["left", "right"], default="left")
    p.add_argument("--joints", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7])
    p.add_argument("--deg", type=float, default=10.0, help="probe angle [10]")
    p.add_argument("--move", type=float, default=8.0, help="seconds per leg [8]")
    p.add_argument("--hold", type=float, default=6.0, help="hold seconds [6]")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    bad = [j for j in args.joints if not 1 <= j <= 7]
    if bad:
        print(f"joints must be 1..7, got {bad}", file=sys.stderr)
        return 2

    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.hand_go import go
    from pipeline.table_guard import StaticScene, unmeasured_desk
    print(unmeasured_desk(StaticScene.load()), flush=True)
    if not args.dry_run and not go(f"The {args.arm} arm will move joint {', '.join(map(str, args.joints))}, one after the other, "
                                   f"{args.deg:+.0f} deg and back, {args.move:.0f} s each way."):
        return 2                                             # before the node exists; the joints are read after the GO

    rclpy.init()
    node = Prober()
    try:
        names = ARM_JOINTS[args.arm]
        for _ in range(100):
            if all(k in node.q for k in names):
                break
            rclpy.spin_once(node, timeout_sec=0.1)
        else:
            print("no /joint_states", file=sys.stderr)
            return 1

        if args.dry_run:
            for j in args.joints:
                start = node.q[names[j - 1]]
                print(f"{args.arm} J{j}: {start:+.3f} -> {start + args.deg * 3.14159265 / 180:+.3f} "
                      f"rad ({args.deg:+.0f} deg) then back")
            print(f"\n{len(args.joints)} joints x 2 legs x {args.move:.0f}s + {args.hold:.0f}s hold "
                  f"= {(2 * args.move + args.hold) * len(args.joints):.0f}s total")
            return 0

        base = [node.q[k] for k in names]
        print(f"start {[round(v, 3) for v in base]}\n")
        for j in args.joints:
            idx = j - 1
            start = node.q[names[idx]]
            target = list(base)
            target[idx] = start + args.deg * 3.14159265 / 180.0
            print(f"--- J{j}: {start:+.3f} -> {target[idx]:+.3f} rad ---", flush=True)
            if not node.goto(args.arm, target, args.move):
                return 1
            print(f"    holding (compare RViz vs arm)", flush=True)
            t0 = time.time()
            while time.time() - t0 < args.hold:
                rclpy.spin_once(node, timeout_sec=0.05)
            back = list(base)
            back[idx] = start
            if not node.goto(args.arm, back, args.move):
                return 1
            print(f"    back at {node.q[names[idx]]:+.3f}\n", flush=True)
            base[idx] = node.q[names[idx]]
        print("probe complete:", [round(node.q[k], 3) for k in names])
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted. Run scripts/stop.sh if a goal was still active.", file=sys.stderr)
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
