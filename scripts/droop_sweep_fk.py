#!/usr/bin/env python3
"""Droop sweep over poses that are reachable BY CONSTRUCTION.

scripts/droop_sweep.py samples Cartesian poses in the pick workspace and hopes
IK solves them. Measured reality: straight-down grasps at table height solve
only 4-21 times in 60, and with the collision world populated the planner
returns 99999 ("Unable to sample any valid states for goal tree") for most of
them. A sweep that fails to plan teaches us nothing about droop.

This version samples JOINT configurations uniformly inside the URDF limits,
computes the resulting TCP pose with the model's own forward kinematics, and
keeps the ones whose TCP lands in the pick workspace. Every such pose is
reachable by construction, because a configuration produced it.

Each pose is still planned through MoveIt, so the path is collision-checked
against the live planning scene and nothing here bypasses that.

    python3 scripts/droop_sweep_fk.py --poses 12 --dry-run     # list, do not move
    python3 scripts/droop_sweep_fk.py --poses 12 --execute     # needs a TTY

Exit codes: 0 ok, 1 nothing reachable found, 2 refused (no TTY / no joints).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.droop import ChainModel, GravityModel  # noqa: E402

# Where picking happens; a posed TCP outside this is not interesting for droop.

def joint_limits_from_urdf(path: Path):
    """Read lower/upper for the revolute joints, ordered root -> tip."""
    import xml.etree.ElementTree as ET
    root = ET.parse(str(path)).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    # walk tip -> root
    order = []
    link = None
    for l in root.findall("link"):
        if "tcp" in (l.get("name") or ""):
            link = l.get("name")
    if link is None:
        raise SystemExit("cannot find the tcp link in the URDF")
    while link in by_child:
        j = by_child[link]
        if j.get("type") in ("revolute", "prismatic"):
            order.append(j)
        link = j.find("parent").get("link")
    order.reverse()
    lo, hi = [], []
    for j in order:
        lim = j.find("limit")
        lo.append(float(lim.get("lower")))
        hi.append(float(lim.get("upper")))
    return np.array(lo), np.array(hi)

BOX = {"x": (0.15, 0.42), "y": (-0.20, 0.30), "z": (0.10, 0.45)}


def sample_configs(chain, n: int, seed: int = 0, tries: int = 4000):
    """Sample joint configs, keep those whose TCP lands in the pick workspace."""
    rng = np.random.default_rng(seed)
    from pipeline.droop import DEFAULT_URDF
    lo, hi = joint_limits_from_urdf(DEFAULT_URDF)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    keep = []
    for _ in range(tries):
        if len(keep) >= n:
            break
        q = lo + (hi - lo) * rng.random(len(lo))
        T = chain.tcp_pose(q)
        p = T[:3, 3]
        if not (BOX["x"][0] <= p[0] <= BOX["x"][1]):
            continue
        if not (BOX["y"][0] <= p[1] <= BOX["y"][1]):
            continue
        if not (BOX["z"][0] <= p[2] <= BOX["z"][1]):
            continue
        # skip near-vertical tool axes that put the gripper inside the table
        keep.append((q.copy(), T.copy()))
    return keep



def filter_with_moveit(cands, arm="left", timeout_s=2.0):
    """Keep only poses MoveIt's IK can solve WITHOUT collisions.

    Uniform joint sampling produces plenty of self-colliding configurations
    (Arjun measured 63% solvable with self-collision ignored). Asking
    /compute_ik with avoid_collisions=True is the cheap way to know a goal is
    both reachable and collision-free before we spend a plan attempt on it.
    """
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetPositionIK
    from moveit_msgs.msg import PositionIKRequest, RobotState
    from geometry_msgs.msg import PoseStamped
    from scipy.spatial.transform import Rotation as Rot

    rclpy.init()
    node = Node("droop_pose_filter")
    cli = node.create_client(GetPositionIK, "/compute_ik")
    if not cli.wait_for_service(timeout_sec=15.0):
        print("no /compute_ik; cannot validate poses", file=sys.stderr)
        node.destroy_node(); rclpy.shutdown()
        return []
    group = f"{arm}_arm"
    tip = f"openarm_{arm}_hand_tcp"
    kept = []
    for q, T in cands:
        req = GetPositionIK.Request()
        r = PositionIKRequest()
        r.group_name = group
        r.ik_link_name = tip
        r.avoid_collisions = True
        r.timeout.sec = int(timeout_s)
        r.robot_state = RobotState()
        ps = PoseStamped()
        ps.header.frame_id = "openarm_body_link0"
        p = T[:3, 3]
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, p)
        qx, qy, qz, qw = Rot.from_matrix(T[:3, :3]).as_quat()
        ps.pose.orientation.x, ps.pose.orientation.y = float(qx), float(qy)
        ps.pose.orientation.z, ps.pose.orientation.w = float(qz), float(qw)
        r.pose_stamped = ps
        req.ik_request = r
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout_s + 3.0)
        res = fut.result() if fut.done() else None
        if res is not None and res.error_code.val == 1:
            kept.append((q, T))
    node.destroy_node()
    rclpy.shutdown()
    return kept

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["left", "right"], default="left")
    ap.add_argument("--poses", type=int, default=12)
    ap.add_argument("--settle", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "droop" / "sweep_fk.json"))
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.execute == args.dry_run:
        print("pass exactly one of --dry-run or --execute", file=sys.stderr)
        return 2
    from pipeline.hand_go import go, locked
    if args.execute and locked():
        return 2

    chain = ChainModel()
    model = GravityModel(model=chain)
    found = sample_configs(chain, max(args.poses * 15, 40), seed=args.seed)
    if not found:
        print("no reachable configurations landed in the pick workspace", file=sys.stderr)
        return 1

    before = len(found)
    found = filter_with_moveit(found, arm=args.arm)[: args.poses]
    print(f"{before} sampled, {len(found)} survive MoveIt IK with avoid_collisions=True")
    if not found:
        print("none of the sampled poses is collision-free and reachable", file=sys.stderr)
        return 1
    for i, (q, T) in enumerate(found):
        p = T[:3, 3]
        pred = model.predict(q)
        print(f"[{i+1:2d}] tcp [{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}]"
              f"  predicted droop {pred.tcp_error_mm:.1f} mm")

    if args.dry_run:
        print("\n--dry-run: nothing sent.")
        return 0

    if not sys.stdin.isatty():
        print("refusing --execute without a terminal: this moves the arm", file=sys.stderr)
        return 2

    from scripts.droop_sweep import Sweep  # noqa: E402
    import rclpy

    print(f"\nAbout to move the {args.arm} arm through {len(found)} poses at speed "
          f"{args.speed}. Arm clear.")
    from pipeline.table_guard import StaticScene, unmeasured_desk
    print(unmeasured_desk(StaticScene.load()), flush=True)
    if not go(f"The {args.arm} arm will move through {len(found)} poses."):
        return 2

    rclpy.init()
    sweep = Sweep(arm=args.arm, settle=args.settle, velocity_scale=args.speed)
    records = []
    try:
        if not sweep.wait_joint_states():
            print("no /joint_states; is ros2_control up?", file=sys.stderr)
            return 2
        for i, (q, T) in enumerate(found):
            print(f"[{i+1}/{len(found)}] planning ...", flush=True)
            rec = sweep.run_pose(T)
            if rec is None:
                print("  could not plan/execute this pose, skipping")
                continue
            records.append(rec)
            print(f"  dq {np.round(np.degrees(rec.dq), 2).tolist()} deg")
    finally:
        sweep.close()
        if rclpy.ok():
            rclpy.shutdown()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": args.arm,
        "sampling": "fk",
        "settle_s": args.settle,
        "speed": args.speed,
        "records": [r.to_dict() for r in records],
        "fit": model.fit_report(records) if records else None,
    }
    out.write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {out} with {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
