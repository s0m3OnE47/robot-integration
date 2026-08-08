#!/usr/bin/env python3
"""Plan (and optionally execute) an OpenArm pick from Contact-GraspNet output.

Dry-run by default. Pass --execute only after filling pipeline/calib/hand_eye.yaml
(placeholder: false) and bringing up the arm (scripts/openarm_pick.zsh).

Examples:
  # Plan from an existing run
  python -m pipeline.execute_pick --run-dir outputs/grasp_runs/<ts>

  # Plan + move
  python -m pipeline.execute_pick --run-dir outputs/grasp_runs/<ts> --execute

  # Run grasp pipeline then plan
  Grounded-SAM-2/.venv/bin/python -m pipeline.execute_pick \\
    --prompt "mobile." --jetson 192.168.50.168 \\
    --cgn-python "$HOME/miniconda3/envs/cgn/bin/python"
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

from pipeline.grasp_select import (  # noqa: E402
    build_pick_waypoints,
    load_grasps_json,
)
from pipeline.hand_eye import assert_executable, load_hand_eye  # noqa: E402
from pipeline.openarm_ik import ARM_JOINTS, OpenArmIK  # noqa: E402


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def plan_pick(
    *,
    run_dir: Path,
    hand_eye_path: Optional[Path] = None,
    standoff_m: float = 0.08,
    lift_m: float = 0.08,
    seed: Optional[List[float]] = None,
    move_duration_sec: float = 4.0,
    max_joint_jump: float = 1.5,
) -> Dict[str, Any]:
    """Build pick_plan.json (poses + IK joints). Does not talk to ROS."""
    run_dir = Path(run_dir)
    grasps_path = run_dir / "grasps.json"
    if not grasps_path.is_file():
        raise FileNotFoundError(f"missing {grasps_path}")

    he = load_hand_eye(hand_eye_path)
    grasps = load_grasps_json(grasps_path)
    waypoints = build_pick_waypoints(
        grasps,
        he["T_base_cam"],
        standoff_m=standoff_m,
        lift_m=lift_m,
    )

    ik = OpenArmIK()
    from pipeline.openarm_ik import DEFAULT_SEED

    q_seed = (
        np.asarray(seed, dtype=np.float64).reshape(7)
        if seed is not None
        else DEFAULT_SEED.copy()
    )

    named = {
        "pregrasp": waypoints.T_base_pregrasp,
        "grasp": waypoints.T_base_grasp,
        "lift": waypoints.T_base_lift,
    }
    joints: Dict[str, Any] = {}
    ik_errors: Dict[str, str] = {}
    q_cur = q_seed.copy()
    for name, T in named.items():
        try:
            q = ik.ik(T, seed=q_cur, max_joint_jump=max_joint_jump)
            joints[name] = [float(x) for x in q]
            q_cur = q
        except Exception as e:
            joints[name] = None
            ik_errors[name] = str(e)

    plan = {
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
        "waypoints": waypoints.to_dict(),
        "joint_names": list(ARM_JOINTS),
        "joints": joints,
        "ik_errors": ik_errors,
        "move_duration_sec": float(move_duration_sec),
        "sequence": [
            "open_gripper",
            "pregrasp",
            "grasp",
            "close_gripper",
            "lift",
        ],
    }
    out = run_dir / "pick_plan.json"
    _write_json(out, plan)
    return plan


def execute_plan(plan: Dict[str, Any], *, execute: bool) -> None:
    """Optionally send the planned joint/gripper sequence to OpenArm."""
    missing = [k for k, v in plan["joints"].items() if v is None]
    if missing:
        errs = plan.get("ik_errors") or {}
        detail = "; ".join(f"{k}: {errs.get(k, 'failed')}" for k in missing)
        msg = f"IK incomplete for {missing} ({detail})"
        if not execute:
            print(f"WARNING: {msg}")
            if plan["hand_eye"].get("placeholder"):
                print("  (expected with placeholder hand_eye — fill xyz/rpy first)")

    if not execute:
        print("Dry-run only (pass --execute to move the arm).")
        for name in ("pregrasp", "grasp", "lift"):
            q = plan["joints"].get(name)
            if q is None:
                print(f"  {name}: IK failed")
            else:
                print(f"  {name} q: {np.round(q, 3).tolist()}")
        return

    assert_executable(plan["hand_eye"])
    if missing:
        errs = plan.get("ik_errors") or {}
        detail = "; ".join(f"{k}: {errs.get(k, 'failed')}" for k in missing)
        raise RuntimeError(f"IK incomplete for {missing} ({detail})")

    import rclpy

    from pipeline.openarm_client import OpenArmClient

    rclpy.init()
    client = OpenArmClient()
    try:
        if not client.wait_for_servers(timeout_sec=30.0):
            raise RuntimeError("OpenArm action servers not available")
        arm0, _ = client.read_joint_state(wait_sec=3.0)
        # Re-check jump from live state for first move
        pre = np.asarray(plan["joints"]["pregrasp"], dtype=np.float64)
        if float(np.max(np.abs(pre - np.asarray(arm0)))) > 1.5:
            raise RuntimeError(
                "pregrasp joint jump from live state exceeds 1.5 rad; aborting"
            )

        grip = plan["hand_eye"]["gripper"]
        dur = float(plan["move_duration_sec"])

        client.set_gripper(grip["open"], grip["max_effort"])
        if not client.move_arm(plan["joints"]["pregrasp"], dur):
            raise RuntimeError("pregrasp move failed")
        if not client.move_arm(plan["joints"]["grasp"], max(dur * 0.6, 2.0)):
            raise RuntimeError("grasp move failed")
        client.set_gripper(grip["closed"], grip["max_effort"])
        if not client.move_arm(plan["joints"]["lift"], dur):
            raise RuntimeError("lift move failed")
        print("Pick sequence finished.")
    finally:
        client.destroy_node()
        rclpy.shutdown()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=str, default=None, help="Existing grasp run directory")
    p.add_argument("--hand-eye", type=str, default=None, help="Path to hand_eye.yaml")
    p.add_argument("--standoff", type=float, default=0.08, help="Pregrasp retreat [m]")
    p.add_argument("--lift", type=float, default=0.08, help="Post-grasp lift along base +Z [m]")
    p.add_argument("--move-duration", type=float, default=4.0, help="Seconds per arm segment")
    p.add_argument(
        "--max-joint-jump",
        type=float,
        default=1.5,
        help="Abort IK/execute if any joint jumps more than this [rad]",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Send trajectories to the robot (requires placeholder: false)",
    )
    # Optional live grasp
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
        standoff_m=args.standoff,
        lift_m=args.lift,
        move_duration_sec=args.move_duration,
        max_joint_jump=args.max_joint_jump,
    )
    print(f"Wrote {run_dir / 'pick_plan.json'}")
    print(
        f"best seg={plan['waypoints']['seg_id']} score={plan['waypoints']['score']:.3f} "
        f"placeholder={plan['hand_eye']['placeholder']}"
    )
    try:
        execute_plan(plan, execute=args.execute)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
