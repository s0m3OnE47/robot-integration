#!/usr/bin/env python3
"""Cancel every active goal on the OpenArm action servers and wait for proof of standstill.

Usage:
    python3 scripts/estop.py                 # cancel everything it can find, wait for proof
    python3 scripts/estop.py --list          # show what is running, cancel nothing
    python3 scripts/estop.py --yes           # no confirmation prompt

Requires ROS 2 sourced:
    source /opt/ros/lyrical/setup.zsh
    source ~/Projects/Work/openarm_ros2/install/setup.zsh
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.stop_proof import ARM_ACTIONS, Stopper  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cancel all OpenArm motion goals and wait for standstill proof.")
    ap.add_argument("--list", action="store_true", help="only report active goals")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--seconds", type=float, default=7.0, help="how long to wait for proof")
    args = ap.parse_args(argv)

    try:
        import rclpy
    except ImportError:
        print("ROS 2 Python not importable. Source first:\n"
              "  source /opt/ros/lyrical/setup.zsh\n"
              "  source ~/Projects/Work/openarm_ros2/install/setup.zsh", file=sys.stderr)
        return 2

    rclpy.init()
    node = rclpy.create_node("openarm_estop")
    try:
        stopper = Stopper(node)
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
            stopper.poll()
        active = {a: list(m) for a, m in stopper.evidence.running.items() if m}
        if args.list:
            if not active:
                print("No active motion goals right now.")
            for a, goals in active.items():
                print(f"ACTIVE {a}: {len(goals)} goal(s)")
            return 0
        if not args.yes:
            print(f"Cancel all {len(active)} active action server(s)? The arm will HOLD where it is. [y/N] ",
                  end="", flush=True)
            if sys.stdin.readline().strip().lower() not in ("y", "yes"):
                print("Aborted; nothing cancelled.")
                return 1
        # Always send the cancel, even if no goal is visible: one may be accepted late.
        stopper.stop("cli")
        answer = None
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.03)
            for reply in stopper.poll():
                if reply.get("kind") == "stop":
                    answer = reply
            if answer is not None:
                break
        if answer is not None and answer.get("confirmed") is True:
            print("Stopped. The arm controllers confirm no move is left and both arms stood still.")
            return 0
        why = answer.get("why") if isinstance(answer, dict) else "no answer before the time limit"
        print(f"STOP NOT CONFIRMED: {why}. Use the hardware e-stop or cut power only if the arm is supported.",
              file=sys.stderr)
        return 3
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
