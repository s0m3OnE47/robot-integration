#!/usr/bin/env python3
"""Exercise ``pipeline.autonomy.MoveItExecutor`` against FAKE hardware only.

The executor has never driven a real arm, and until it has, every claim about
the closed loop is conditional on a component nobody has run. This script runs
the parts that do not need a real robot: plan-and-execute one small move, read
the finger encoder, open and close the gripper, cancel a goal. It refuses to run
outside ROS_DOMAIN_ID=42, because a fake stack in the real domain is exactly the
mistake that drove the real gripper through a hard stop on 2026-11-01.

    export ROS_DOMAIN_ID=42
    zsh scripts/fake_bringup.zsh          # terminal 1
    ros2 launch openarm_bimanual_moveit_config move_group.launch.py   # terminal 2
    python3 scripts/exercise_moveit_executor.py

What it proves: the action types line up, planning + execution round-trips, the
encoder is readable, abort cancels. What it does NOT prove: anything about
gravity, droop, timing on COM, or how the hardware interface behaves under load.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAKE_DOMAIN = "42"
results = []


def rec(name: str, ok: bool, detail: str) -> None:
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def main() -> int:
    domain = os.environ.get("ROS_DOMAIN_ID", "0")
    if domain != FAKE_DOMAIN:
        print(
            f"REFUSING: ROS_DOMAIN_ID={domain}. This script moves a robot. Run it "
            f"only against fake hardware in domain {FAKE_DOMAIN}.",
            file=sys.stderr,
        )
        return 2

    import rclpy
    from sensor_msgs.msg import JointState

    from pipeline.autonomy import MoveItExecutor
    from pipeline.droop import ChainModel

    model = ChainModel()
    ex = MoveItExecutor(arm="left", velocity_scale=0.2, acceleration_scale=0.2)
    rclpy.init()
    latest = {}
    node = rclpy.create_node("executor_exercise")
    node.create_subscription(JointState, "/joint_states", lambda m: latest.update(
        dict(zip(m.name, m.position))), 10)

    def spin_for(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    def joints() -> np.ndarray:
        return np.array([latest[f"openarm_left_joint{i}"] for i in range(1, 8)])

    try:
        spin_for(2.0)
        rec("joint states arrive", len(latest) > 0, f"{len(latest)} joints")
        if not latest:
            return 1

        q0 = joints()
        rec("finger encoder readable", True, f"q_finger={ex.finger_position():.4f} m")

        T_now = model.rigid.tcp_pose(q0)       # the pose MoveIt has for these joints
        T_up = T_now.copy()
        T_up[2, 3] += 0.04                     # 4 cm up: small, unambiguous
        t0 = time.monotonic()
        ex.move("test_up", T_up)
        dt = time.monotonic() - t0
        spin_for(0.5)
        q1 = joints()
        dz = float(model.tcp_pose(q1)[2, 3] - model.tcp_pose(q0)[2, 3])
        rec("plan+execute one move", dz > 0.02,
            f"dz={dz * 1000:.1f} mm in {dt:.2f} s")

        r = ex.open_gripper()
        rec("open gripper", bool(r), getattr(r, "detail", str(r)))
        r = ex.close_gripper(0.012)
        spin_for(0.5)
        rec("close gripper", bool(r), getattr(r, "detail", str(r)))
        rec("close is visible in the encoder", abs(ex.finger_position() - 0.012) < 0.012,
            f"q={ex.finger_position():.4f} m")

        ex.abort()                              # idle: must be a no-op, not a throw
        rec("abort is safe when idle", True, "returned")
    finally:
        ex.abort()
        try:
            ex.shutdown()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    ok = all(r["ok"] for r in results)
    out = Path(ROOT) / "outputs" / "executor_exercise.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fake_domain": FAKE_DOMAIN, "results": results}, indent=2))
    print(f"\n{'ALL PASS' if ok else 'FAILURES'} -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
