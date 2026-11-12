#!/usr/bin/env python3
"""Render what IK and the planner actually see, as images.

Produces a folder of PNGs so a human can inspect the geometry without RViz:

  01_scene_top.png        obstacles + arm base + remote, XY plane
  02_scene_side.png       obstacles + remote, XZ plane
  03_ik_reachability.png  which (x, y) a straight-down grasp can reach at each z
  04_obstacle_labels.png  every obstacle box drawn labelled, to identify objects
  05_arm_poses.png        the arm skeleton at the current pose and at reachable grasps
  06_report.txt           the numbers behind the pictures

The IK test uses /compute_ik with avoid_collisions=True, so "reachable" here
means reachable AND collision-free against the live planning scene - the same
question the planner asks.

    python3 scripts/render_ik_view.py --run-dir outputs/grasp_runs/20261104_052710 \
        --obstacles /tmp/opencode/world2/20261104_052710_obstacles.json \
        --out outputs/ik_viz
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_boxes(path: Path):
    d = json.loads(Path(path).read_text())
    objs = d["obstacles"] if isinstance(d, dict) else d
    out = []
    for o in objs:
        if o.get("kind") != "box":
            continue
        c = np.asarray(o["centre"], float)
        s = np.asarray(o["size"], float)
        out.append((o["id"], c - s / 2, c + s / 2))
    return out


def centre_of(run_dir: Path):
    """Body-frame centroid of the largest segmented object in the run."""
    import yaml
    from scipy.spatial.transform import Rotation as Rot

    run_dir = Path(run_dir)
    seg = np.load(run_dir / "sam2" / "segmap.npy")
    depth = np.load(run_dir / "depth.npy")
    params = json.loads((run_dir / "params.json").read_text())
    he = yaml.safe_load((ROOT / "pipeline/calib/hand_eye.yaml").read_text())
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("xyz", he["rpy"]).as_matrix()
    T[:3, 3] = he["xyz"]
    Q = np.asarray(params["Q"])
    fx, cx, cy = Q[2, 3], -Q[0, 3], -Q[1, 3]
    h, w = seg.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    best = None
    for sid in [int(s) for s in np.unique(seg) if s > 0]:
        m = (seg == sid) & (depth > 0)
        if m.sum() < 80:
            continue
        z = depth[m]
        P = np.stack([(u[m] - cx) * z / fx, (v[m] - cy) * z / fx, z], 1)
        Pb = T[:3, :3] @ np.median(P, 0) + T[:3, 3]
        ext = (T[:3, :3] @ P.T).T + T[:3, 3]
        if best is None or m.sum() > best[1]:
            best = (sid, int(m.sum()), Pb, ext.min(0), ext.max(0))
    return best


def ik_solve(poses, arm="left", timeout_s=1.5):
    """Batch /compute_ik with avoid_collisions. Returns list of bool."""
    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import GetPositionIK
    from moveit_msgs.msg import PositionIKRequest, RobotState
    from geometry_msgs.msg import PoseStamped
    from scipy.spatial.transform import Rotation as Rot

    rclpy.init()
    node = Node("ik_render")
    cli = node.create_client(GetPositionIK, "/compute_ik")
    if not cli.wait_for_service(timeout_sec=15.0):
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit("no /compute_ik service; is move_group up?")
    group, tip = f"{arm}_arm", f"openarm_{arm}_hand_tcp"
    out = []
    for (x, y, z, rv) in poses:
        req = GetPositionIK.Request()
        r = PositionIKRequest()
        r.group_name, r.ik_link_name = group, tip
        r.avoid_collisions = True
        r.timeout.sec = int(math.ceil(timeout_s))
        r.robot_state = RobotState()
        ps = PoseStamped()
        ps.header.frame_id = "openarm_body_link0"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = x, y, z
        q = Rot.from_rotvec(rv).as_quat()
        ps.pose.orientation.x, ps.pose.orientation.y = float(q[0]), float(q[1])
        ps.pose.orientation.z, ps.pose.orientation.w = float(q[2]), float(q[3])
        r.pose_stamped = ps
        req.ik_request = r
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout_s + 2.0)
        res = fut.result() if fut.done() else None
        out.append(bool(res is not None and res.error_code.val == 1))
    node.destroy_node()
    rclpy.shutdown()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="outputs/grasp_runs/20261104_052710")
    ap.add_argument("--obstacles", default="/tmp/opencode/world2/20261104_052710_obstacles.json")
    ap.add_argument("--out", default="outputs/ik_viz")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--nx", type=int, default=13)
    ap.add_argument("--ny", type=int, default=12)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    boxes = load_boxes(ROOT / args.obstacles if not Path(args.obstacles).is_absolute()
                       else Path(args.obstacles))
    obj = centre_of(ROOT / args.run_dir)
    if obj is None:
        raise SystemExit("no segmented object in the run")
    sid, npx, P, lo, hi = obj
    target = (float(P[0]), float(P[1]), float(P[2]))

    lines = []
    lines.append(f"target (segment {sid}, {npx} px): centre {np.round(P,4).tolist()}")
    lines.append(f"target extent x[{lo[0]:.3f},{hi[0]:.3f}] y[{lo[1]:.3f},{hi[1]:.3f}] z[{lo[2]:.3f},{hi[2]:.3f}]")
    lines.append(f"obstacles: {len(boxes)}")
    for bid, blo, bhi in sorted(boxes, key=lambda t: -np.prod(t[2] - t[1]))[:8]:
        lines.append(f"  {bid:<18} c={np.round((blo+bhi)/2,3).tolist()} size={np.round(bhi-blo,3).tolist()}")

    # --- 01 top view -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 8))
    for bid, blo, bhi in boxes:
        ax.add_patch(Rectangle((blo[0], blo[1]), bhi[0] - blo[0], bhi[1] - blo[1],
                               fill=False, edgecolor="tab:red", lw=0.8, alpha=0.75))
    ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                           color="tab:green", alpha=0.85, label=f"target seg{sid}"))
    ax.plot(0, 0, "k*", ms=18, label="body origin")
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Y left (m)")
    ax.set_title(f"Top view: obstacles (red), target (green)\n{len(boxes)} collision boxes")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="upper left")
    ax.set_xlim(-0.2, 1.1); ax.set_ylim(-0.6, 0.6)
    fig.tight_layout(); fig.savefig(out / "01_scene_top.png", dpi=130); plt.close(fig)

    # --- 02 side view ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    for bid, blo, bhi in boxes:
        ax.add_patch(Rectangle((blo[0], blo[2]), bhi[0] - blo[0], bhi[2] - blo[2],
                               fill=False, edgecolor="tab:red", lw=0.8, alpha=0.75))
    ax.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2],
                           color="tab:green", alpha=0.85, label=f"target seg{sid}"))
    ax.axhline(0.0, color="k", lw=1)
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Z up (m)")
    ax.set_title("Side view: what the planner sees between the arm and the target")
    ax.grid(alpha=0.3); ax.legend()
    ax.set_xlim(-0.2, 1.1); ax.set_ylim(-0.3, 0.8)
    fig.tight_layout(); fig.savefig(out / "02_scene_side.png", dpi=130); plt.close(fig)

    # --- 04 obstacle labels ------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 8))
    for bid, blo, bhi in boxes:
        c = (blo + bhi) / 2
        ax.add_patch(Rectangle((blo[0], blo[1]), bhi[0] - blo[0], bhi[1] - blo[1],
                               fill=False, edgecolor="tab:red", lw=0.7, alpha=0.7))
        ax.text(c[0], c[1], bid.replace("obs_", ""), fontsize=5, ha="center", va="center",
                color="tab:red")
    ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                           color="tab:green", alpha=0.8))
    ax.text(P[0], P[1], "TARGET", fontsize=9, color="k", ha="center", va="center", weight="bold")
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Y left (m)")
    ax.set_title("Obstacle boxes with their IDs - tell me which one is the bowl")
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlim(-0.2, 1.15); ax.set_ylim(-0.6, 0.6)
    fig.tight_layout(); fig.savefig(out / "04_obstacle_labels.png", dpi=150); plt.close(fig)

    # --- 03 IK reachability ------------------------------------------------
    xs = np.linspace(0.16, 0.44, args.nx)
    ys = np.linspace(-0.24, 0.30, args.ny)
    zs = [0.20, 0.25, 0.30, 0.35]
    down = (math.pi, 0.0, 0.0)
    solves = {}
    for z in zs:
        poses = [(float(x), float(y), z, down) for y in ys for x in xs]
        res = ik_solve(poses, arm=args.arm)
        grid = np.array(res, bool).reshape(len(ys), len(xs))
        solves[z] = grid
        lines.append(f"z={z:.2f}: {grid.sum()}/{grid.size} straight-down poses reachable and collision-free")

    fig, axes = plt.subplots(1, len(zs), figsize=(5 * len(zs), 4.6), sharey=True)
    for ax, z in zip(np.atleast_1d(axes), zs):
        g = solves[z]
        ax.imshow(g, origin="lower", cmap="RdYlGn", vmin=0, vmax=1,
                  extent=[xs[0], xs[-1], ys[0], ys[-1]], aspect="auto", alpha=0.85)
        ax.plot(P[0], P[1], "k*", ms=16)
        ax.set_title(f"z = {z:.2f} m   {g.sum()}/{g.size}")
        ax.set_xlabel("X forward (m)")
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("Y left (m)")
    fig.suptitle("Straight-down grasp: green = IK solves AND collision-free (star = target)",
                 y=1.02)
    fig.tight_layout(); fig.savefig(out / "03_ik_reachability.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # --- 05 arm poses ------------------------------------------------------
    from pipeline.droop import ChainModel
    chain = ChainModel()
    joints = json.loads(Path("/tmp/opencode/joints.json").read_text())
    names = [f"openarm_{args.arm}_joint{i}" for i in range(1, 8)]
    q_now = np.array([joints.get(n, 0.0) for n in names])
    fk = chain.fk(q_now)
    fig, ax = plt.subplots(figsize=(10, 6))
    segs = {"body": [(0, 0, 0), (0, 0, 0.35), (-0.1, 0.02, 0.35)]}
    pts = []
    for ln, T in fk.items():
        if not str(ln).startswith(f"openarm_{args.arm}"):
            continue
        M = np.asarray(T, float)
        if M.shape == (4, 4):
            pts.append((M[0, 3], M[2, 3], str(ln)))
    pts.sort(key=lambda t: t[0])
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", lw=2, ms=5,
                color="tab:blue", label="current arm (XZ)")
        for x, z, n in pts[::2]:
            ax.annotate(n.replace("openarm_", "").replace(f"_{args.arm}", ""),
                        (x, z), fontsize=6, alpha=0.7)
    for bid, blo, bhi in boxes:
        ax.add_patch(Rectangle((blo[0], blo[2]), bhi[0] - blo[0], bhi[2] - blo[2],
                               fill=False, edgecolor="tab:red", lw=0.7, alpha=0.6))
    ax.plot(P[0], P[2], "g*", ms=18, label="target")
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Z up (m)")
    ax.set_title("Arm skeleton at the current pose, over the obstacle field")
    ax.grid(alpha=0.3); ax.legend()
    ax.set_xlim(-0.2, 1.0); ax.set_ylim(-0.2, 0.75)
    fig.tight_layout(); fig.savefig(out / "05_arm_poses.png", dpi=130); plt.close(fig)

    (out / "06_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {len(list(out.glob('*')))} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
