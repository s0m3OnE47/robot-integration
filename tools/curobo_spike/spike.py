#!/usr/bin/env python3
"""cuRobo spike: collision-aware IK and planning for the OpenArm v1 left arm.

Offline only. No ROS node, no controller, no hardware. It loads the robot model
built by ``render_urdf.py`` + ``curobo.examples.getting_started.build_robot_model``
and answers three questions:

1. Can cuRobo solve the poses the current KDL/MoveIt stack cannot?
2. Does a target inside the obstacle box that caused the cardboard collision
   come back infeasible instead of "solved"?
3. What does it cost in time (single, batched) and does a plan route around it?

Run (isolated env, no ROS needed):

    env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH \
        .venv/bin/python spike.py

Results are printed and written to ``results/spike.json``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_ROBOT = HERE / "robot" / "openarm_left_arm.yml"
DEFAULT_OUT = HERE / "results" / "spike.json"

# The box that MoveIt planned straight through (openarm_body_link0).
OBS_MIN = np.array([0.24, 0.116, 0.0])
OBS_MAX = np.array([0.373, 0.162, 0.208])
OBS_DIMS = OBS_MAX - OBS_MIN
OBS_CENTRE = (OBS_MIN + OBS_MAX) / 2.0

# Straight-down tool pose: 180 deg about X (same convention the pick pipeline
# uses for its place pose, camera_mount.yaml `place.rpy`).
QUAT_DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # w, x, y, z


def pose_tensor(xyz: np.ndarray) -> "Pose":
    from curobo.types import Pose

    n = len(xyz)
    quat = np.tile(QUAT_DOWN, (n, 1))
    return Pose(
        position=torch.tensor(np.asarray(xyz, dtype=np.float32), device="cuda"),
        quaternion=torch.tensor(quat, dtype=torch.float32, device="cuda"),
    )


def box_distance(points: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point to the obstacle AABB (0 inside)."""
    d = np.maximum(np.maximum(OBS_MIN - points, points - OBS_MAX), 0.0)
    return np.linalg.norm(d, axis=1)


def obstacle() -> Any:
    from curobo.scene import Cuboid

    return Cuboid(
        name="cardboard_box",
        pose=[
            float(OBS_CENTRE[0]),
            float(OBS_CENTRE[1]),
            float(OBS_CENTRE[2]),
            1.0, 0.0, 0.0, 0.0,
        ],
        dims=[float(OBS_DIMS[0]), float(OBS_DIMS[1]), float(OBS_DIMS[2])],
    )


# --- IK ---------------------------------------------------------------------


def run_ik_cases(robot: str) -> Dict[str, Any]:
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.scene import Scene
    from curobo.types import GoalToolPose

    cfg = InverseKinematicsCfg.create(
        robot=robot,
        num_seeds=32,
        max_batch_size=1,
        scene_model="collision_test.yml",
        collision_cache={"cuboid": 4},
        self_collision_check=True,
    )
    ik = InverseKinematics(cfg)
    link = ik.tool_frames[0]
    print(f"IK tool frame: {link}")
    print(f"joint names: {ik.joint_names}")

    def solve(xyz: List[float], *, with_box: bool) -> Dict[str, Any]:
        if with_box:
            ik.update_world(Scene(cuboid=[obstacle()]))
        else:
            ik.update_world(Scene())
        goal = GoalToolPose.from_poses({link: pose_tensor(np.array([xyz]))}, num_goalset=1)
        t0 = time.perf_counter()
        res = ik.solve_pose(goal)
        dt = (time.perf_counter() - t0) * 1000.0
        ok = bool(res.success.item())
        out: Dict[str, Any] = {
            "target": xyz,
            "with_obstacle": with_box,
            "success": ok,
            "solve_ms": round(dt, 2),
        }
        if ok:
            q = res.js_solution.position.detach().cpu().numpy().reshape(-1)[:7]
            out["position_error_mm"] = round(float(res.position_error.item()) * 1000.0, 3)
            out["q_deg"] = [round(float(v), 1) for v in np.degrees(q)]
            # distance from the commanded target to the box, as a sanity label
            out["target_to_box_mm"] = round(float(box_distance(np.array([xyz]))[0]) * 1000.0, 1)
        return out

    # Reference poses: two the KDL/MoveIt stack solves, two it does not, and one
    # that is inside the cardboard box.
    cases = [
        ("kdl_ok_0.30_0.20_0.20", [0.30, 0.20, 0.20]),
        ("kdl_fail_0.30_0.20_0.03", [0.30, 0.20, 0.03]),
        ("kdl_fail_0.33_0.00_0.20", [0.33, 0.00, 0.20]),
        ("inside_box_0.30_0.14_0.20", [0.30, 0.14, 0.20]),
        ("inside_box_0.3065_0.139_0.15", [0.3065, 0.139, 0.15]),
    ]

    rows = []
    for name, xyz in cases:
        row: Dict[str, Any] = {"case": name}
        for mode, box_on in (("no_obstacle", False), ("with_obstacle", True)):
            try:
                row[mode] = solve(xyz, with_box=box_on)
            except Exception as exc:  # noqa: BLE001
                row[mode] = {"error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        a, b = row["no_obstacle"], row["with_obstacle"]
        print(
            f"  {name:28s} free={a.get('success')!s:5s} "
            f"({a.get('solve_ms', '?')} ms)  boxed={b.get('success')!s:5s} "
            f"({b.get('solve_ms', '?')} ms)"
        )
        for mode in ("no_obstacle", "with_obstacle"):
            if "error" in row[mode]:
                print(f"      {mode} error: {row[mode]['error']}")
    return {"rows": rows}


# --- benchmark --------------------------------------------------------------


def sample_targets(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = np.array([0.20, -0.15, 0.12])
    high = np.array([0.34, 0.15, 0.28])
    return rng.uniform(low, high, size=(n, 3))


def fk_targets(ik: Any, n: int, seed: int = 1) -> List["Pose"]:
    """Targets generated by FK from random joint samples: all reachable by construction.

    This is the fair test of the *solver*: if IK cannot recover a pose the robot
    demonstrably reaches, that is a solver or model problem, not a workspace one.
    """
    from curobo.types import JointState, Pose

    lim = ik.kinematics.config.get_joint_limits().position.cpu().numpy()
    lo, hi = np.asarray(lim[0], dtype=float), np.asarray(lim[1], dtype=float)
    rng = np.random.default_rng(seed)
    q = rng.uniform(lo, hi, size=(n, len(lo)))
    js = JointState.from_position(
        torch.tensor(q, dtype=torch.float32, device="cuda"), joint_names=ik.joint_names
    )
    ks = ik.kinematics.compute_kinematics(js)
    tp = ks.tool_poses
    pos = tp.position.reshape(-1, 3)
    quat = tp.quaternion.reshape(-1, 4)
    return [Pose(position=pos[i : i + 1], quaternion=quat[i : i + 1]) for i in range(n)]


def run_benchmark(robot: str, n: int) -> Dict[str, Any]:
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from curobo.scene import Scene
    from curobo.types import GoalToolPose, Pose

    out: Dict[str, Any] = {"n_poses": n}

    def bench(label: str, poses: List["Pose"], with_box: bool,
              inside: Optional[np.ndarray] = None, self_collision: bool = True,
              seeds: int = 32):
        cfg = InverseKinematicsCfg.create(
            robot=robot,
            num_seeds=seeds,
            max_batch_size=len(poses),
            scene_model="collision_test.yml",
            collision_cache={"cuboid": 4},
            self_collision_check=self_collision,
        )
        ik = InverseKinematics(cfg)
        ik.update_world(Scene(cuboid=[obstacle()]) if with_box else Scene())
        link = ik.tool_frames[0]
        pos = torch.cat([p.position for p in poses], dim=0)
        quat = torch.cat([p.quaternion for p in poses], dim=0)
        goal = GoalToolPose.from_poses({link: Pose(position=pos, quaternion=quat)}, num_goalset=1)

        ik.solve_pose(GoalToolPose.from_poses({link: poses[0]}, num_goalset=1))  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = ik.solve_pose(goal)
        torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t0) * 1000.0
        success = res.success.squeeze().cpu().numpy().astype(bool)

        # latency measured on a solver sized for one goal, so CUDA graph
        # recapture does not pollute the number
        single = InverseKinematics(
            InverseKinematicsCfg.create(
                robot=robot,
                num_seeds=seeds,
                max_batch_size=1,
                scene_model="collision_test.yml",
                collision_cache={"cuboid": 4},
                self_collision_check=self_collision,
            )
        )
        single.update_world(Scene(cuboid=[obstacle()]) if with_box else Scene())
        single.solve_pose(GoalToolPose.from_poses({link: poses[0]}, num_goalset=1))
        torch.cuda.synchronize()
        lat = []
        for p in poses[:10]:
            g = GoalToolPose.from_poses({link: p}, num_goalset=1)
            t0 = time.perf_counter()
            single.solve_pose(g)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000.0)

        row = {
            "mode": label,
            "batch_ms": round(batch_ms, 1),
            "per_pose_ms_batched": round(batch_ms / len(poses), 3),
            "single_pose_ms_median": round(float(statistics.median(lat)), 1),
            "success_rate": round(float(success.mean()), 3),
            "n_success": int(success.sum()),
            "n": len(poses),
        }
        if inside is not None and (~inside).any():
            row["success_rate_outside_box"] = round(float(success[~inside].mean()), 3)
        if success.any():
            pe = res.position_error.squeeze().cpu().numpy()[success]
            row["mean_position_error_mm"] = round(float(np.mean(pe)) * 1000.0, 3)
            row["max_position_error_mm"] = round(float(np.max(pe)) * 1000.0, 3)
        print(
            f"  {label:26s} {row['n_success']:3d}/{row['n']:3d} "
            f"({row['success_rate']:.0%})  batch {row['batch_ms']:6.1f} ms "
            f"({row['per_pose_ms_batched']:.2f} ms/pose)  single {row['single_pose_ms_median']:.1f} ms"
        )
        return row

    # A. reachable-by-construction poses: measures the solver
    cfg = InverseKinematicsCfg.create(
        robot=str(Path(robot).resolve()),
        num_seeds=8,
        max_batch_size=1,
        scene_model="collision_test.yml",
        collision_cache={"cuboid": 4},
        self_collision_check=True,
    )
    ik_probe = InverseKinematics(cfg)
    fk_poses = fk_targets(ik_probe, n)
    print("  [A] targets from FK of random joint samples (reachable by construction)")
    out["fk_free"] = bench("FK targets, no obstacle", fk_poses, False)
    out["fk_boxed"] = bench("FK targets, with box", fk_poses, True)
    # control: same poses with self-collision disabled. If the success rate
    # jumps, the misses are self-colliding configurations, not solver failures.
    out["fk_noself"] = bench("FK targets, self-collision off", fk_poses, False,
                             self_collision=False)
    out["fk_128"] = bench("FK targets, 128 seeds", fk_poses, True, seeds=128)

    # B. the poses the task actually wants: straight down over the table
    print("  [B] straight-down grasp poses in the pick region")
    targets = sample_targets(n)
    down_poses = [pose_tensor(t[None, :]) for t in targets]
    inside = box_distance(targets) <= 1e-9
    out["n_targets_inside_box"] = int(inside.sum())
    out["down_free"] = bench("straight-down, no obstacle", down_poses, False, inside)
    out["down_boxed"] = bench("straight-down, with box", down_poses, True, inside)
    return out


# --- planning ---------------------------------------------------------------


def run_planning(robot: str) -> Dict[str, Any]:
    """Plan across the box: two reachable poses on opposite sides of it.

    The interesting question is not "can it plan somewhere", it is "does it
    refuse to sweep through the box". So: find two poses the arm can actually
    reach at a height *below* the box top (0.208 m, i.e. the height where the
    old stack drove through the cardboard), with the box between them, then
    plan from one to the other and describe where the TCP goes.
    """
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.scene import Scene
    from curobo.types import GoalToolPose, JointState, Pose

    # 1. which straight-down poses at table height can the arm reach at all?
    xs = [0.22, 0.25, 0.28, 0.31, 0.34]
    ys = [-0.10, -0.05, 0.0, 0.05, 0.20, 0.25, 0.30]
    zs = [0.17, 0.20]
    grid = np.array([[x, y, z] for x in xs for y in ys for z in zs])

    cfg = MotionPlannerCfg.create(
        robot=robot,
        scene_model="collision_test.yml",
        collision_cache={"cuboid": 4},
        # 20 Hz interpolation x 1000 samples = 50 s of path, enough to describe
        # the whole trajectory instead of the first 25 s of it
        interpolation_dt=0.05,
        interpolation_buffer_size=1000,
    )
    planner = MotionPlanner(cfg)
    planner.warmup(enable_graph=True, num_warmup_iterations=5)
    link = planner.tool_frames[0]

    planner.update_world(Scene())  # reachability only, no obstacle
    ok = np.zeros(len(grid), dtype=bool)
    for k, pt in enumerate(grid):
        r = planner.ik_solver.solve_pose(
            GoalToolPose.from_poses({link: pose_tensor(pt[None, :])}, num_goalset=1)
        )
        ok[k] = bool(r.success.item())
    print(f"  reachable straight-down poses at table height: {int(ok.sum())}/{len(grid)}")

    # 2. pick the pair straddling the box with the largest y separation
    best = None
    for i in np.nonzero(ok)[0]:
        for j in np.nonzero(ok)[0]:
            if j <= i:
                continue
            dy = grid[j, 1] - grid[i, 1]
            if dy < 0.12:
                continue
            if abs(grid[i, 0] - grid[j, 0]) > 0.06:
                continue
            if abs(grid[i, 2] - grid[j, 2]) > 0.04:
                continue
            mid_y = (grid[i, 1] + grid[j, 1]) / 2
            if not (OBS_MIN[1] < mid_y < OBS_MAX[1]):
                continue
            # prefer a pair whose x lies inside the box footprint: then the
            # straight-line transfer really does cross the obstacle
            inside_x = OBS_MIN[0] < grid[i, 0] < OBS_MAX[0]
            score = dy + (1.0 if inside_x else 0.0)
            if best is None or score > best[0]:
                best = (score, i, j)
    if best is None:
        print("  no reachable pair straddling the box at table height -- cannot stage the demo")
        return {"success": False, "reason": "no_reachable_pair_across_box"}

    _, i, j = best
    start_xyz, goal_xyz = grid[i], grid[j]
    print(f"  start {np.round(start_xyz,3).tolist()}  goal {np.round(goal_xyz,3).tolist()}")

    # 3. start state = IK solution for the start pose
    planner.update_world(Scene())
    r0 = planner.ik_solver.solve_pose(
        GoalToolPose.from_poses({link: pose_tensor(start_xyz[None, :])}, num_goalset=1)
    )
    if not bool(r0.success.item()):
        return {"success": False, "reason": "start_ik_failed"}
    q_start = JointState.from_position(
        r0.js_solution.position.detach().reshape(1, -1)[:, : len(planner.joint_names)],
        joint_names=planner.joint_names,
    )

    out: Dict[str, Any] = {
        "start": [round(float(v), 3) for v in start_xyz],
        "goal": [round(float(v), 3) for v in goal_xyz],
        "success": False,
    }
    goal_pose = GoalToolPose.from_poses({link: pose_tensor(goal_xyz[None, :])}, num_goalset=1)

    for label, scene in (("no_obstacle", Scene()), ("with_obstacle", Scene(cuboid=[obstacle()]))):
        planner.update_world(scene)
        t0 = time.perf_counter()
        result = planner.plan_pose(goal_pose, q_start)
        dt = (time.perf_counter() - t0) * 1000.0
        ok_plan = result is not None and bool(result.success.any())
        out[label] = {"plan_ms": round(dt, 1), "success": ok_plan}
        print(f"  {label:14s} plan={'OK' if ok_plan else 'FAIL'} in {dt:.0f} ms")
        if not ok_plan:
            continue
        # get_interpolated_plan() raises when the result carries several seeds,
        # so read the interpolated trajectory directly and take the first.
        traj = result.interpolated_trajectory
        pos_t = traj.position
        if pos_t.dim() == 4:
            pos_t = pos_t[0, 0]
        elif pos_t.dim() == 3:
            pos_t = pos_t[0]
        pos = pos_t.detach().cpu().numpy()
        interp_dt = float(planner.trajopt_solver.config.interpolation_dt)
        tcp = []
        for q in pos:
            st = JointState.from_position(
                torch.tensor(q[None, :], dtype=torch.float32, device="cuda"),
                joint_names=planner.joint_names,
            )
            tcp.append(planner.compute_kinematics(st).tool_poses.position.reshape(-1, 3)[0].cpu().numpy())
        tcp = np.asarray(tcp)
        dist = box_distance(tcp)
        out[label].update(
            {
                "waypoints": int(pos.shape[0]),
                "duration_s": round(pos.shape[0] * interp_dt, 2),
                "min_tcp_to_box_mm": round(float(dist.min()) * 1000.0, 1),
                "tcp_y_range_mm": [round(float(tcp[:, 1].min()) * 1000, 1),
                                   round(float(tcp[:, 1].max()) * 1000, 1)],
                "tcp_z_range_mm": [round(float(tcp[:, 2].min()) * 1000, 1),
                                   round(float(tcp[:, 2].max()) * 1000, 1)],
                "tcp_end": [round(float(v), 4) for v in tcp[-1]],
                "tcp_end_error_mm": round(
                    float(np.linalg.norm(tcp[-1] - goal_xyz)) * 1000.0, 1
                ),
            }
        )
        print(
            f"      {out[label]['waypoints']} waypoints, {out[label]['duration_s']} s, "
            f"TCP min distance to box {out[label]['min_tcp_to_box_mm']} mm"
        )
        if label == "with_obstacle":
            out["success"] = True
    return out


# --- main -------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default=str(DEFAULT_ROBOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--poses", type=int, default=100)
    ap.add_argument("--skip-planning", action="store_true")
    ap.add_argument("--skip-benchmark", action="store_true")
    args = ap.parse_args()

    robot = str(Path(args.robot).resolve())
    if not Path(robot).is_file():
        print(f"missing robot config {robot}\nrun render_urdf.py + build_robot_model first")
        return 2

    print(f"cuda: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
    print(f"robot: {robot}")
    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "robot": robot,
        "obstacle_box": {"min": OBS_MIN.tolist(), "max": OBS_MAX.tolist()},
        "cpu_backend": "not offered: cuRoboV2 kernels are CUDA/Warp only",
    }

    print("\n[1] IK cases")
    results["ik"] = run_ik_cases(robot)

    if not args.skip_benchmark:
        print(f"\n[2] benchmark, {args.poses} poses")
        results["benchmark"] = run_benchmark(robot, args.poses)

    if not args.skip_planning:
        print("\n[3] motion planning around the box")
        try:
            results["planning"] = run_planning(robot)
        except Exception as exc:  # noqa: BLE001
            results["planning"] = {"error": f"{type(exc).__name__}: {exc}"}
            print("  planning error:", exc)
            traceback.print_exc()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
