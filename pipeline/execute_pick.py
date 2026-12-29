#!/usr/bin/env python3
"""Plan (and optionally execute) an OpenArm bimanual pick-and-place via MoveIt.

Dry-run by default. Pass --execute only after filling camera_mount.yaml /
hand_eye.yaml (placeholder: false) and bringing up the arms + move_group
(scripts/openarm_pick.zsh). It moves only after a typed GO, never with OPENARM_NO_MOTION set.

Examples:
  # Plan from an existing run (Cartesian + MoveIt if available)
  python3 -m pipeline.execute_pick --run-dir outputs/grasp_runs/<ts>

  # Prefer left arm
  python3 -m pipeline.execute_pick --run-dir outputs/grasp_runs/<ts> --arm left

  # Plan + move
  python3 -m pipeline.execute_pick --run-dir outputs/grasp_runs/<ts> --execute
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.camera_mount import load_camera_mount  # noqa: E402
from pipeline.grasp_select import (  # noqa: E402
    build_pick_waypoints,
    load_grasps_json,
)
from pipeline.hand_eye import assert_executable, load_hand_eye  # noqa: E402
from pipeline.moveit_client import (  # noqa: E402
    T_to_pose,
    choose_arm,
)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def plan_pick(
    *,
    run_dir: Path,
    hand_eye_path: Optional[Path] = None,
    mount_path: Optional[Path] = None,
    standoff_m: float = 0.08,
    lift_m: float = 0.08,
    arm: str = "auto",
    use_moveit: bool = True,
    planning_time: float = 5.0,
    velocity_scale: float = 0.3,
    acceleration_scale: float = 0.3,
) -> Dict[str, Any]:
    """Build pick_plan.json (poses + optional MoveIt trajectories)."""
    run_dir = Path(run_dir)
    grasps_path = run_dir / "grasps.json"
    if not grasps_path.is_file():
        raise FileNotFoundError(f"missing {grasps_path}")

    he = load_hand_eye(hand_eye_path)
    mount = load_camera_mount(mount_path)
    grasps = load_grasps_json(grasps_path)
    waypoints = build_pick_waypoints(
        grasps,
        he["T_base_cam"],
        standoff_m=standoff_m,
        lift_m=lift_m,
        T_base_place=mount["T_base_place"],
    )

    named_T = {
        "pregrasp": waypoints.T_base_pregrasp,
        "grasp": waypoints.T_base_grasp,
        "lift": waypoints.T_base_lift,
        "place": waypoints.T_base_place,
    }

    plan: Dict[str, Any] = {
        "run_dir": str(run_dir.resolve()),
        "hand_eye": {
            "path": he["path"],
            "placeholder": he["placeholder"],
            "parent_frame": he["parent_frame"],
            "child_frame": he["child_frame"],
            "xyz": he["xyz"].tolist(),
            "rpy": he["rpy"].tolist(),
            "T_base_cam": he["T_base_cam"].tolist(),
            "gripper": he["gripper"],
        },
        "camera_mount": {
            "path": mount["path"],
            "placeholder": mount["placeholder"],
            "place_xyz": mount["place_xyz"].tolist(),
            "place_rpy": mount["place_rpy"].tolist(),
        },
        "waypoints": waypoints.to_dict(),
        "arm_choice": arm,
        "speed_scale": {
            "velocity": velocity_scale,
            "acceleration": acceleration_scale,
        },
        "selected_arm": None,
        "moveit": None,
        "sequence": [
            "open_gripper",
            "pregrasp",
            "grasp",
            "close_gripper",
            "lift",
            "place",
            "open_gripper",
        ],
    }

    if use_moveit:
        try:
            import rclpy

            from pipeline.moveit_client import MoveItPickClient

            if not rclpy.ok():
                rclpy.init()
            client = MoveItPickClient(
                planning_frame=he["parent_frame"],
                planning_time=planning_time,
                velocity_scale=velocity_scale,
                acceleration_scale=acceleration_scale,
            )
            try:
                if not client.wait_for_servers(timeout_sec=10.0):
                    plan["moveit"] = {"error": "move_action not available"}
                else:
                    named_poses = {
                        name: T_to_pose(T) for name, T in named_T.items() if T is not None
                    }
                    choice = choose_arm(client, arm, named_poses)
                    plan["moveit"] = {
                        "choice": choice["choice"],
                        "selected": choice["selected"],
                        "candidates": {
                            k: {
                                "ok": v["ok"],
                                "length": v["length"] if np.isfinite(v["length"]) else None,
                                "errors": v["errors"],
                                "trajectories": v["trajectories"],
                            }
                            for k, v in choice["candidates"].items()
                        },
                    }
                    plan["selected_arm"] = choice["selected"]
                    if choice["best"] is not None:
                        plan["moveit"]["best"] = {
                            "arm": choice["best"]["arm"],
                            "length": choice["best"]["length"],
                            "trajectories": choice["best"]["trajectories"],
                        }
            finally:
                client.destroy_node()
        except Exception as e:
            plan["moveit"] = {"error": str(e)}

    out = run_dir / "pick_plan.json"
    _write_json(out, plan)
    return plan


def measured_scene() -> Any:
    """The measured static scene: joint stops (config/static_scene.yaml) plus the table."""
    import yaml

    from pipeline import table_guard as tg

    return tg.StaticScene.from_dict(yaml.safe_load(tg.DEFAULT_SCENE.read_text()))


def execute_plan(plan: Dict[str, Any], *, execute: bool) -> None:
    """Optionally send the planned MoveIt sequence to OpenArm."""
    moveit = plan.get("moveit") or {}
    selected = plan.get("selected_arm") or moveit.get("selected")
    best = (moveit.get("best") or {}) if isinstance(moveit, dict) else {}

    if not execute:
        print("Dry-run only (pass --execute to move the arm).")
        print(f"  arm_choice={plan.get('arm_choice')} selected={selected}")
        if isinstance(moveit, dict) and moveit.get("error"):
            print(f"  MoveIt: {moveit['error']}")
            print("  (Cartesian waypoints still written; start move_group to plan)")
        elif selected and best:
            for name in ("pregrasp", "grasp", "lift", "place"):
                traj = (best.get("trajectories") or {}).get(name)
                if traj is None:
                    print(f"  {name}: plan failed")
                else:
                    n = len(traj.get("points") or [])
                    print(f"  {name}: {n} waypoints, arm={selected}")
        else:
            print("  No successful MoveIt plan for either arm.")
        return

    from pipeline.pickup_guard import require_trajectories
    require_trajectories(selected, (best.get("trajectories") or {}).values())
    assert_executable(plan["hand_eye"])
    if plan.get("camera_mount", {}).get("placeholder"):
        raise RuntimeError(
            "camera_mount still marked placeholder: true. "
            "Measure assembly/optical, set placeholder: false, "
            "run python3 -m pipeline.sync_camera_mount, then --execute."
        )
    if not selected or not best.get("trajectories"):
        raise RuntimeError("no MoveIt plan to execute; re-run with move_group up")
    from pipeline.hand_go import go
    if not go(f"The {selected} arm will run the whole pick: open, pregrasp, grasp, close, lift, place, open."):
        raise RuntimeError("no GO, nothing was sent")

    import rclpy
    from moveit_msgs.action import ExecuteTrajectory
    from moveit_msgs.msg import RobotTrajectory
    from rclpy.action import ActionClient
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration

    from pipeline.moveit_client import MoveItPickClient

    if not rclpy.ok():
        rclpy.init()
    client = MoveItPickClient(
        planning_frame=plan["hand_eye"]["parent_frame"],
        velocity_scale=(plan.get("speed_scale") or {}).get("velocity", 0.3),
        acceleration_scale=(plan.get("speed_scale") or {}).get("acceleration", 0.3),
    )
    exec_client = ActionClient(client, ExecuteTrajectory, "execute_trajectory")
    scene = measured_scene()
    try:
        if not client.wait_for_servers(timeout_sec=30.0):
            raise RuntimeError("MoveGroup action server not available")
        if not exec_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("execute_trajectory action not available")

        grip = plan["hand_eye"]["gripper"]
        arm = selected

        def _run_traj(name: str) -> None:
            data = best["trajectories"].get(name)
            if not data:
                raise RuntimeError(f"missing trajectory for {name}")
            traj = JointTrajectory()
            traj.joint_names = list(data["joint_names"])
            for pt in data["points"]:
                jp = JointTrajectoryPoint()
                jp.positions = [float(x) for x in pt["positions"]]
                t = float(pt["time_from_start"])
                jp.time_from_start = Duration(
                    sec=int(t), nanosec=int(round((t - int(t)) * 1e9))
                )
                traj.points.append(jp)
            # This launcher used to skip the measured joint-stop guard the cuRobo and
            # dry-run paths apply, so a plan holding the left shoulder at +80 deg went
            # out against a measured +70.3 deg stop. Refuse here, before anything is sent.
            from pipeline import table_guard as tg

            bad = tg.check_joint_limits(scene, arm, tg.joint_trajectory_positions(traj, arm))
            if bad:
                raise RuntimeError(f"{name}: refused, {bad}")
            goal = ExecuteTrajectory.Goal()
            rt = RobotTrajectory()
            rt.joint_trajectory = traj
            goal.trajectory = rt
            send = exec_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(client, send)
            handle = send.result()
            if handle is None or not handle.accepted:
                raise RuntimeError(f"{name} trajectory rejected")
            result_fut = handle.get_result_async()
            rclpy.spin_until_future_complete(client, result_fut)
            result = result_fut.result().result
            if int(result.error_code.val) != 1:
                raise RuntimeError(
                    f"{name} execute failed error_code={result.error_code.val}"
                )

        def _grip(label: str, position: float) -> None:
            result = client.set_gripper(arm, position, grip["max_effort"])
            q = "?" if result.position is None else f"{result.position:.4f}"
            print(f"  gripper {label}: cmd {position:.4f} m -> {result.outcome} (q={q} m)")
            if not result:
                raise RuntimeError(f"{label} gripper command failed: {result.detail}")

        _grip("open (pre)", grip["open"])
        _run_traj("pregrasp")
        _run_traj("grasp")
        _grip("close (grasp)", grip["closed"])
        _run_traj("lift")
        _run_traj("place")
        _grip("open (release)", grip["open"])
        print(f"Pick-and-place finished ({arm} arm).")
    finally:
        client.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=str, default=None, help="Existing grasp run directory")
    p.add_argument("--hand-eye", type=str, default=None, help="Path to hand_eye.yaml")
    p.add_argument("--mount", type=str, default=None, help="Path to camera_mount.yaml")
    p.add_argument("--standoff", type=float, default=0.08, help="Pregrasp retreat [m]")
    p.add_argument("--lift", type=float, default=0.08, help="Post-grasp lift along body +Z [m]")
    p.add_argument(
        "--arm",
        type=str,
        default="auto",
        choices=["left", "right", "auto"],
        help="Planning group: left, right, or auto (shorter successful plan)",
    )
    p.add_argument("--planning-time", type=float, default=5.0, help="MoveIt planning time [s]")
    p.add_argument(
        "--speed",
        type=float,
        default=0.3,
        help="Max velocity/acceleration scaling factor, 0..1 (default 0.3; use 0.05-0.1 while testing)",
    )
    p.add_argument(
        "--accel",
        type=float,
        default=None,
        help="Max acceleration scaling factor; defaults to --speed",
    )
    p.add_argument(
        "--no-moveit",
        action="store_true",
        help="Skip MoveIt planning (Cartesian waypoints only)",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Send trajectories to the robot (requires placeholder: false)",
    )
    p.add_argument("--prompt", type=str, default=None, help="If set, run compute_grasp first")
    p.add_argument("--jetson", type=str, default=None)
    p.add_argument("--cgn-python", type=str, default=None)
    p.add_argument("--forward-passes", type=int, default=3)
    p.add_argument("--out-root", type=str, default=None)
    return p.parse_args(argv)


def _maybe_compute_grasp(args: argparse.Namespace) -> Path:
    from pipeline.grasp_pipeline import GraspPipeline
    from pipeline.stereo_source import DEFAULT_JETSON_IP

    if not args.cgn_python:
        raise ValueError("--cgn-python required when using --prompt")
    pipe = GraspPipeline(
        jetson=args.jetson or DEFAULT_JETSON_IP,
        cgn_python=args.cgn_python,
        out_root=args.out_root,
        start_stream=True,
    )
    try:
        result = pipe.compute_grasp(
            args.prompt,
            run_cgn=True,
            forward_passes=args.forward_passes,
        )
        print(f"Grasp run: {result.run_dir}")
        return Path(result.run_dir)
    finally:
        pipe.stop()


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    from pipeline.pickup_guard import blocked
    from pipeline.hand_go import locked
    if args.execute and (blocked(args.arm) or locked()):
        return 2
    if not (0.0 < args.speed <= 1.0):
        print(f"--speed must be in (0, 1], got {args.speed}", file=sys.stderr)
        return 2
    if args.accel is not None and not (0.0 < args.accel <= 1.0):
        print(f"--accel must be in (0, 1], got {args.accel}", file=sys.stderr)
        return 2
    if args.prompt:
        run_dir = _maybe_compute_grasp(args)
    elif args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        print("Provide --run-dir or --prompt", file=sys.stderr)
        return 2

    plan = plan_pick(
        run_dir=run_dir,
        hand_eye_path=Path(args.hand_eye) if args.hand_eye else None,
        mount_path=Path(args.mount) if args.mount else None,
        standoff_m=args.standoff,
        lift_m=args.lift,
        arm=args.arm,
        use_moveit=not args.no_moveit,
        planning_time=args.planning_time,
        velocity_scale=args.speed,
        acceleration_scale=args.accel if args.accel is not None else args.speed,
    )
    print(f"Wrote {run_dir / 'pick_plan.json'}")
    print(
        f"best seg={plan['waypoints']['seg_id']} score={plan['waypoints']['score']:.3f} "
        f"placeholder={plan['hand_eye']['placeholder']} arm={plan.get('selected_arm')}"
    )
    try:
        execute_plan(plan, execute=args.execute)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
