#!/usr/bin/env python3
"""Batched collision-free IK over a list of poses, using cuRobo (GPU venv).

Called by ``pipeline.feasibility.filter_with_curobo`` via subprocess, because
cuRobo needs python 3.10 + torch + a CUDA device while the pipeline runs in its
own interpreter. It can also be run by hand:

    cd tools/curobo_spike
    env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH \\
        .venv/bin/python feasible_grasps.py --poses poses.json --out result.json

Input  {"poses": [[4x4...], ...], "robot": "<path to .yml>"}
Output {"results": [{"success": bool, "q": [...], "reason": "..."}], ...}

The world is empty by default. Pass ``--box cx cy cz dx dy dz`` to add an
obstacle: collision-free means the *arm spheres* stay out of it, which is the
whole point of asking.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ROBOT = HERE / "robot" / "openarm_left_arm.yml"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--robot", default=str(DEFAULT_ROBOT))
    ap.add_argument("--box", nargs=6, type=float, default=None,
                    metavar=("CX", "CY", "CZ", "DX", "DY", "DZ"))
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=32,
                    help="poses per IK batch (VRAM scales with this)")
    args = ap.parse_args(argv)

    import torch
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.scene import Cuboid, Scene
    from curobo.types import GoalToolPose, Pose

    payload = json.loads(args.poses.read_text(encoding="utf-8"))
    poses = np.asarray(payload["poses"], dtype=np.float64).reshape(-1, 4, 4)
    if len(poses) == 0:
        args.out.write_text(json.dumps({"results": []}), encoding="utf-8")
        return 0
    robot = str(Path(args.robot).resolve())

    batch_cap = max(1, min(len(poses), int(args.chunk)))
    cfg = InverseKinematicsCfg.create(
        robot=robot,
        num_seeds=args.seeds,
        max_batch_size=batch_cap,
        scene_model="collision_test.yml",
        collision_cache={"cuboid": 4},
        self_collision_check=True,
    )
    ik = InverseKinematics(cfg)
    link = ik.tool_frames[0]

    if args.box:
        cx, cy, cz, dx, dy, dz = args.box
        ik.update_world(
            Scene(cuboid=[Cuboid(name="obstacle", pose=[cx, cy, cz, 1, 0, 0, 0],
                                 dims=[dx, dy, dz])])
        )
    else:
        ik.update_world(Scene())

    from scipy.spatial.transform import Rotation  # noqa: F401  (curobo dependency)

    quat = np.zeros((len(poses), 4))
    for i, T in enumerate(poses):
        x, y, z, w = _mat_to_quat(T[:3, :3])
        quat[i] = [w, x, y, z]

    goal = GoalToolPose.from_poses(
        {
            link: Pose(
                position=torch.tensor(poses[:, :3, 3], dtype=torch.float32, device="cuda"),
                quaternion=torch.tensor(quat, dtype=torch.float32, device="cuda"),
            )
        },
        num_goalset=1,
    )
    ik.solve_pose(GoalToolPose.from_poses(
        {link: Pose(position=torch.tensor(poses[:1, :3, 3], dtype=torch.float32, device="cuda"),
                    quaternion=torch.tensor(quat[:1], dtype=torch.float32, device="cuda"))},
        num_goalset=1,
    ))  # warm-up (CUDA graph capture), not timed
    torch.cuda.synchronize()

    # chunked: 100+ poses x 32 seeds does not fit next to other GPU work
    success = np.zeros(len(poses), dtype=bool)
    q_all = np.zeros((len(poses), len(ik.joint_names)))
    for lo in range(0, len(poses), batch_cap):
        hi = min(lo + batch_cap, len(poses))
        g = GoalToolPose.from_poses(
            {
                link: Pose(
                    position=torch.tensor(poses[lo:hi, :3, 3], dtype=torch.float32, device="cuda"),
                    quaternion=torch.tensor(quat[lo:hi], dtype=torch.float32, device="cuda"),
                )
            },
            num_goalset=1,
        )
        res = ik.solve_pose(g)
        success[lo:hi] = res.success.reshape(-1).cpu().numpy().astype(bool)
        q_all[lo:hi] = res.js_solution.position.detach().cpu().numpy().reshape(-1, len(ik.joint_names))
        del g, res
        torch.cuda.empty_cache()

    out: List[Dict[str, Any]] = []
    for i, ok in enumerate(success):
        out.append(
            {
                "success": bool(ok),
                "q": [float(v) for v in q_all[i]] if ok else None,
                "reason": "" if ok else "no collision-free IK within tolerance",
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"results": out, "n": len(out),
                    "reachable": int(success.sum()),
                    "box": args.box}, indent=2),
        encoding="utf-8",
    )
    print(f"{int(success.sum())}/{len(out)} reachable")
    return 0


def _mat_to_quat(R: np.ndarray) -> List[float]:
    """Rotation matrix -> (x, y, z, w), numerically stable, numpy only."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return [float(x), float(y), float(z), float(w)]


if __name__ == "__main__":
    sys.exit(main())
