#!/usr/bin/env python3
"""Find a side-approach grasp for the remote, then PLAN (never execute) the
remote -> tape transfer and draw every path.

Why side: measured geometry, 2026-11-04. Desk at z=0.2123, remote 34 mm proud,
fingertips hang 30 mm below the TCP. A centred top-down grasp puts the tips
0.2 mm INTO the desk; only a 4 mm band near the object's top avoids it, against
+-3.5 mm perception error. Approaching horizontally removes the desk from
underneath the fingers entirely.

Outputs PNGs plus a text report into --out. Nothing is sent to the controller.

    python3 scripts/plan_side_grasp.py --run-dir outputs/grasp_runs/<ts> --out outputs/side_plan
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_positions(run_dir: Path):
    """Body-frame centres of the labelled segments in a run."""
    import yaml
    from scipy.spatial.transform import Rotation as Rot

    run_dir = Path(run_dir)
    seg = np.load(run_dir / "sam2" / "segmap.npy")
    depth = np.load(run_dir / "depth.npy")
    params = json.loads((run_dir / "params.json").read_text())
    meta = json.loads((run_dir / "meta.json").read_text())
    he = yaml.safe_load((ROOT / "pipeline/calib/hand_eye.yaml").read_text())
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("xyz", he["rpy"]).as_matrix()
    T[:3, 3] = he["xyz"]
    Q = np.asarray(params["Q"])
    fx, cx, cy = Q[2, 3], -Q[0, 3], -Q[1, 3]
    h, w = seg.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    out = {}
    labels = meta.get("labels", [])
    for i, sid in enumerate([int(s) for s in np.unique(seg) if s > 0]):
        m = (seg == sid) & (depth > 0)
        if m.sum() < 80:
            continue
        z = depth[m]
        P = np.stack([(u[m] - cx) * z / fx, (v[m] - cy) * z / fx, z], 1)
        Pb = T[:3, :3] @ np.median(P, 0) + T[:3, 3]
        lab = labels[i] if i < len(labels) else f"seg{sid}"
        out[lab] = {"centre": Pb, "npix": int(m.sum())}
    return out


def pose_looking(origin, direction):
    """4x4 pose at `origin` whose tool +Z points along `direction`."""
    from scipy.spatial.transform import Rotation as Rot

    z = np.asarray(direction, float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, z)) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    T[:3, 3] = origin
    return T


def _tilt(deg, yaw_deg=0.0):
    """Tool axis tilted `deg` away from straight down, rotated `yaw_deg` about Z."""
    a = math.radians(deg); y = math.radians(yaw_deg)
    v = np.array([math.sin(a) * math.cos(y), math.sin(a) * math.sin(y), -math.cos(a)])
    return tuple(v / np.linalg.norm(v))


APPROACHES = {
    "horizontal from -Y": (0.0, 1.0, 0.0),
    "horizontal from +Y": (0.0, -1.0, 0.0),
    "horizontal from front": (-1.0, 0.0, 0.0),
    "tilt 30 from vertical": _tilt(30),
    "tilt 45 from vertical": _tilt(45),
    "tilt 60 from vertical": _tilt(60),
    "tilt 45 towards robot": _tilt(45, 180),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="outputs/side_plan")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--standoff", type=float, default=0.09)
    ap.add_argument("--lift", type=float, default=0.10)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    pos = load_positions(ROOT / args.run_dir)
    print("detected:", {k: np.round(v["centre"], 3).tolist() for k, v in pos.items()})

    remote = next((v["centre"] for k, v in pos.items() if "remote" in k.lower()), None)
    tape = next((v["centre"] for k, v in pos.items() if "tape" in k.lower()), None)
    if remote is None or tape is None:
        print("need both a remote and a tape detection in this run")
        return 1

    # ---- moveit planning client -------------------------------------------
    import rclpy
    from pipeline.moveit_client import MoveItPickClient, T_to_pose

    rclpy.init()
    client = MoveItPickClient(planning_frame="openarm_body_link0",
                              velocity_scale=0.05, acceleration_scale=0.05)
    if not client.wait_for_servers(timeout_sec=20.0):
        print("move_group not reachable")
        return 2

    lines = []
    def say(s):
        print(s)
        lines.append(s)

    say(f"remote centre {np.round(remote,4).tolist()}")
    say(f"tape   centre {np.round(tape,4).tolist()}")

    # ---- orientation search at the grasp point ----------------------------
    say("\norientation search at the remote, avoid_collisions via planning:")
    chosen = None
    for name, d in APPROACHES.items():
        T = pose_looking(remote, d)
        ok, traj, msg = client.plan_pose(args.arm, T_to_pose(T))
        say(f"  {name:26s} {'PLAN OK' if ok else 'no plan'}"
            + ("" if ok else f"  ({msg[:50]})"))
        if ok and chosen is None:
            chosen = (name, d, T, traj)

    if chosen is None:
        say("\nno side approach could be planned - reporting only")
        client.destroy_node()
        rclpy.shutdown()
        (out / "report.txt").write_text("\n".join(lines) + "\n")
        return 3

    name, d, T_grasp, traj_grasp = chosen
    say(f"\nchosen approach: {name}")

    # ---- waypoints --------------------------------------------------------
    R = T_grasp[:3, :3]
    approach = R[:, 2]                     # tool +Z
    T_pre = T_grasp.copy(); T_pre[:3, 3] = T_grasp[:3, 3] - approach * args.standoff
    # Carry and place use a top-down tool: raising while keeping a 30 deg tilt is
    # what failed, and above the desk there is nothing for the fingers to hit.
    R_down = pose_looking(np.zeros(3), (0.0, 0.0, -1.0))[:3, :3]
    T_lift = np.eye(4); T_lift[:3, :3] = R_down
    T_lift[:3, 3] = T_grasp[:3, 3] + np.array([0, 0, args.lift])
    T_over = np.eye(4); T_over[:3, :3] = R_down
    T_over[:3, 3] = np.array([tape[0], tape[1], T_lift[2, 3]])
    T_place = np.eye(4); T_place[:3, :3] = R_down
    T_place[:3, 3] = np.array([tape[0], tape[1], tape[2] + 0.05])

    stages = [("pregrasp", T_pre), ("grasp", T_grasp), ("lift", T_lift),
              ("transit", T_over), ("place", T_place)]
    paths = {}
    say("\nplanning the transfer:")
    for label, T in stages:
        ok, traj, msg = client.plan_pose(args.arm, T_to_pose(T))
        xyz = np.round(T[:3, 3], 3).tolist()
        say(f"  {label:9s} {str(xyz):34s} {'OK' if ok else 'FAILED ' + str(msg)[:40]}")
        if ok and traj is not None:
            paths[label] = np.array([p.positions for p in traj.points])
    client.destroy_node()
    rclpy.shutdown()

    # ---- drawings ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 7))
    colours = {"pregrasp": "tab:blue", "grasp": "tab:cyan", "lift": "tab:green",
               "transit": "tab:orange", "place": "tab:purple"}
    # project joint-space paths through FK is not attempted here; the TCP targets
    # are what the planner was given, and those are what we draw.
    prev = None
    for label, T in stages:
        p = T[:3, 3]
        if prev is not None:
            ax.annotate("", xy=(p[0], p[1]), xytext=(prev[0], prev[1]),
                        arrowprops=dict(arrowstyle="->", lw=1.6,
                                        color=colours.get(label, "k")))
        ax.plot(p[0], p[1], "o", ms=8, color=colours.get(label, "k"),
                label=f"{label} {'OK' if label in paths else 'FAIL'}")
        prev = p
    ax.plot(remote[0], remote[1], "k*", ms=18, label="remote")
    ax.plot(tape[0], tape[1], "ks", ms=12, label="tape")
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Y left (m)")
    ax.set_title(f"Side-approach transfer plan ({name})\ncircle = plan succeeded")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(out / "01_transfer_top.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    prev = None
    for label, T in stages:
        p = T[:3, 3]
        if prev is not None:
            ax.annotate("", xy=(p[0], p[2]), xytext=(prev[0], prev[2]),
                        arrowprops=dict(arrowstyle="->", lw=1.6,
                                        color=colours.get(label, "k")))
        ax.plot(p[0], p[2], "o", ms=8, color=colours.get(label, "k"), label=label)
        prev = p
    ax.axhline(0.2123, color="brown", ls="--", lw=1.5, label="desk plane 0.212 m")
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Z up (m)")
    ax.set_title("Side view: approach height vs the desk")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "02_transfer_side.png", dpi=140); plt.close(fig)

    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {len(list(out.glob('*')))} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
