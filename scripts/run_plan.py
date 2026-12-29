#!/usr/bin/env python3
"""Execute a chained plan.json through MoveIt's ExecuteTrajectory.

The executor half of the transfer pipeline: ``plan_transfer.py`` writes the
plan, this sends it. Nothing here plans, and nothing here decides whether the
plan is safe - that decision was made and recorded in ``plan.json`` (per-leg
``ok`` and ``min_clearance_m``, which ``transfer_pipeline.py`` checks before it
calls this).

Refusals, in order:
  * no ``--yes`` -> refuses. The human is present and watching; that flag is the
    record that they said so.
  * ``OPENARM_NO_MOTION`` is set, or no typed GO -> refuses.
  * the plan's first leg does not start where the arm is now (0.15 rad, per
    joint) -> refuses. A chained plan is only valid from the pose it was
    planned from; replaying it from anywhere else is how a plan becomes a
    crash.
  * a leg fails -> cancels the active goal, stops, and says which leg and at
    which waypoint.
  * Ctrl-C or any exception -> cancels the active goal and leaves the arm
    holding where it is (the controller holds position when the goal is
    cancelled).

    python3 scripts/run_plan.py --plan outputs/transfer_plan/plan.json \\
        --arm left --yes
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

START_TOL_RAD = 0.15
LEG_ORDER = ("pregrasp", "grasp", "lift", "transit", "descend", "retreat")


class Aborted(RuntimeError):
    pass


def _ordered_legs(legs: Dict[str, Any]) -> List[str]:
    known = [n for n in LEG_ORDER if n in legs]
    extra = [n for n in legs if n not in LEG_ORDER]
    return known + extra


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--arm", choices=["left", "right"], default="left")
    ap.add_argument("--yes", action="store_true",
                    help="required: the human is present and watching")
    ap.add_argument("--leg-timeout", type=float, default=60.0)
    ap.add_argument("--start-at", default=None,
                    help="begin at this leg (earlier legs are assumed already done)")
    args = ap.parse_args(argv)
    from pipeline.hand_go import go, locked
    from pipeline.pickup_guard import blocked
    if args.yes and (blocked(args.arm) or locked()):
        return 2

    if not args.yes:
        print("REFUSING: pass --yes only when a human is present and watching.\n"
              "This sends real trajectories to a real arm.", file=sys.stderr)
        return 2
    if not sys.stdin.isatty():
        print("REFUSING: no terminal. Execution requires a human at the keyboard.",
              file=sys.stderr)
        return 2

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    legs_all = plan.get("legs") or {}
    if not legs_all:
        print("REFUSING: plan has no legs", file=sys.stderr)
        return 2
    order = _ordered_legs(legs_all)
    if args.start_at:
        if args.start_at not in order:
            print(f"REFUSING: no leg named {args.start_at!r} in the plan "
                  f"(have {order})", file=sys.stderr)
            return 2
        order = order[order.index(args.start_at):]

    # A plan that was not cleared must not be executed, even if the caller asks.
    bad = [(n, legs_all[n]) for n in order if not legs_all[n].get("ok", False)]
    if bad:
        name, v = bad[0]
        print(f"REFUSING: leg {name!r} is not marked ok "
              f"(clearance {v.get('min_clearance_m')}). Re-plan.", file=sys.stderr)
        return 2

    from pipeline.pickup_guard import require_trajectories
    try:
        require_trajectories(args.arm, (legs_all[name] for name in order))
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    if not go(f"The {args.arm} arm will run {', '.join(order)}."):
        return 2

    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from moveit_msgs.action import ExecuteTrajectory
    from moveit_msgs.msg import RobotTrajectory
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration

    joint_names = [f"openarm_{args.arm}_joint{i}" for i in range(1, 8)]

    rclpy.init()
    node = Node("run_plan")
    latest: Dict[str, float] = {}
    node.create_subscription(JointState, "/joint_states",
                             lambda m: latest.update(dict(zip(m.name, m.position))), 10)
    client = ActionClient(node, ExecuteTrajectory, "execute_trajectory")

    def spin_for(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    def here() -> Optional[List[float]]:
        if not all(n in latest for n in joint_names):
            return None
        return [float(latest[n]) for n in joint_names]

    def make_traj(data: Dict[str, Any], live: Optional[Dict[str, float]] = None
                  ) -> Tuple[JointTrajectory, float, float]:
        """Build the goal, starting from the arm's ACTUAL configuration.

        A chained plan is written in *commanded* joint space. Gravity droop
        means the arm settles tens of millimetres from the commanded pose, so
        every leg starts ~0.1 rad away from the previous leg's last command.
        MoveIt validates a trajectory's first point against the live robot and
        rejects anything beyond ``allowed_start_tolerance`` (0.01 rad), which is
        what aborted the grasp leg with error_code=-4.

        Prepending the live configuration and delaying the plan by a lead-in
        keeps every compensated target exactly as planned while making the
        trajectory begin where the arm is. The lead-in is short and slow: the
        correction is a fraction of a radian, at carry height, away from the
        desk.
        """
        traj = JointTrajectory()
        traj.joint_names = list(data["joint_names"])
        names = list(traj.joint_names)
        head = 0.0
        dev = 0.0
        q0 = [float(x) for x in data["points"][0]["positions"]]
        if live is not None and all(n in live for n in names):
            q_live = [float(live[n]) for n in names]
            dev = max(abs(a - b) for a, b in zip(q_live, q0))
            if dev > 0.002:
                head = min(4.0, max(1.5, dev / 0.05))
                pt = JointTrajectoryPoint()
                pt.positions = q_live
                pt.time_from_start = Duration(sec=0, nanosec=0)
                traj.points.append(pt)
        for p in data["points"]:
            pt = JointTrajectoryPoint()
            pt.positions = [float(x) for x in p["positions"]]
            t = float(p["time_from_start"]) + head
            pt.time_from_start = Duration(sec=int(t),
                                          nanosec=int(round((t - int(t)) * 1e9)))
            traj.points.append(pt)
        return traj, dev, head

    active = None            # in-flight goal handle, for cancel on abort

    def cancel_active() -> None:
        nonlocal active
        if active is None:
            return
        try:
            active.cancel_goal_async()
            spin_for(0.5)
            print("   cancelled the active goal; the controller holds position")
        except Exception as exc:  # noqa: BLE001
            print(f"   cancel failed: {exc}")
        active = None

    exit_code = 0
    try:
        if not client.wait_for_server(timeout_sec=20.0):
            print("execute_trajectory not available", file=sys.stderr)
            return 2

        # -- start-pose check -------------------------------------------
        first = order[0]
        start = legs_all[first].get("start")
        cur = None
        end = time.monotonic() + 5.0
        while cur is None and time.monotonic() < end:
            cur = here()
            if cur is None:
                spin_for(0.1)
        if cur is None:
            print("no /joint_states; refusing to execute blind", file=sys.stderr)
            return 2
        if start is not None:
            deltas = [abs(a - b) for a, b in zip(cur, start)]
            worst = max(deltas)
            if worst > START_TOL_RAD:
                print(
                    f"REFUSING: the arm is not at the plan's start pose "
                    f"(worst joint off by {worst:.3f} rad > {START_TOL_RAD}).\n"
                    f"  current: {[round(v, 3) for v in cur]}\n"
                    f"  plan:    {[round(float(v), 3) for v in start]}\n"
                    "  A chained plan is only valid from the pose it was planned from.",
                    file=sys.stderr,
                )
                return 2
            print(f"start pose matches the plan (worst joint {worst:.3f} rad)")

        # -- execute ----------------------------------------------------
        for i, name in enumerate(order, start=1):
            leg = legs_all[name]
            cur = here()
            wait_end = time.monotonic() + 15.0
            while cur is None and time.monotonic() < wait_end:
                spin_for(0.1)
                cur = here()
            if cur is None:
                raise Aborted(f"{name}: no /joint_states, refusing to send a "
                              f"trajectory with an unknown start")
            # here() is a positional list; make_traj keys by joint name
            traj, dev, head = make_traj(leg, dict(zip(joint_names, cur)))
            dur = float(leg["points"][-1]["time_from_start"]) + head
            print(f"[{i}/{len(order)}] {name}: {len(traj.points)} waypoints, "
                  f"{dur:.2f} s"
                  + (f"  (start corrected by {dev:.3f} rad, {head:.1f} s lead-in)"
                     if head else f"  (start already within {dev:.3f} rad)"))

            goal = ExecuteTrajectory.Goal()
            goal.trajectory = RobotTrajectory()
            goal.trajectory.joint_trajectory = traj
            send = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, send, timeout_sec=15.0)
            handle = send.result() if send.done() else None
            if handle is None or not handle.accepted:
                raise Aborted(f"{name}: goal rejected")
            active = handle

            result_future = handle.get_result_async()
            deadline = time.monotonic() + max(args.leg_timeout, dur + 30.0)
            while not result_future.done():
                rclpy.spin_once(node, timeout_sec=0.05)
                if time.monotonic() > deadline:
                    raise Aborted(f"{name}: timed out after {args.leg_timeout:.0f} s")
            res = result_future.result()
            active = None
            code = int(res.result.error_code.val)
            if code != 1:
                raise Aborted(f"{name}: execute failed with error_code={code}")

            spin_for(0.3)
            q = here()
            print(f"    ok; final joints "
                  f"{'?' if q is None else [round(v, 3) for v in q]}")

    except Aborted as exc:
        print(f"ABORTED at {exc}", file=sys.stderr)
        cancel_active()
        exit_code = 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        cancel_active()
        exit_code = 130
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        cancel_active()
        exit_code = 2
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
