#!/usr/bin/env python3
"""Publish a pick plan's path and a box volume into RViz. Publishes markers ONLY.

Nothing here commands the robot. It draws, in openarm_body_link0:

  * the box, as a translucent red cube (edit BOX to the real measured extents)
  * the planned TCP path for pregrasp/grasp, as a line strip
  * the commanded final TCP, and the achieved TCP if given

    python3 scripts/show_plan.py --run-dir outputs/grasp_runs/remote_box \
        --box 0.24 0.373 0.116 0.162 0.0 0.208

Left in RViz as a latched marker set; delete with --clear.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, "/tmp/opencode")
from fk_urdf import chain, fk, load  # noqa: E402

TIP = "openarm_left_hand_tcp"
ROOT = "openarm_body_link0"


def tcp_path(urdf: str, points: list[dict]) -> np.ndarray:
    joints = load(urdf)
    ch = chain(joints, ROOT, TIP)
    idx = [i for i, j in enumerate(ch) if j["type"] in ("revolute", "continuous")]
    out = []
    for p in points:
        q = np.zeros(len(ch))
        for k, i in enumerate(idx):
            q[i] = p["positions"][k]
        out.append(fk(ch, q)[:3, 3])
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--urdf", default="/tmp/opencode/mv.urdf")
    ap.add_argument("--box", nargs=6, type=float,
                    metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    ap.add_argument("--achieved", nargs=3, type=float,
                    metavar=("X", "Y", "Z"), help="measured final TCP, optional")
    ap.add_argument("--clear", action="store_true")
    args = ap.parse_args()

    rclpy.init()
    n = Node("show_plan")
    pub = n.create_publisher(MarkerArray, "/visualization_marker_array", 1)
    frame = ROOT
    ma = MarkerArray()

    if args.clear:
        m = Marker()
        m.action = Marker.DELETEALL
        ma.markers.append(m)
        pub.publish(ma)
        time.sleep(0.4)
        print("cleared")
        return 0

    mid = 0

    def line(pts, color, width=0.006, ns="path"):
        nonlocal mid
        m = Marker()
        m.header.frame_id = frame
        m.ns = ns
        m.id = mid
        mid += 1
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = width
        m.color.r, m.color.g, m.color.b, m.color.a = color
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts]
        return m

    def sphere(p, color, r=0.02, ns="pt"):
        nonlocal mid
        m = Marker()
        m.header.frame_id = frame
        m.ns = ns
        m.id = mid
        mid += 1
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = [float(v) for v in p]
        m.scale.x = m.scale.y = m.scale.z = r
        m.color.r, m.color.g, m.color.b, m.color.a = color
        return m

    if args.box:
        x0, x1, y0, y1, z0, z1 = args.box
        m = Marker()
        m.header.frame_id = frame
        m.ns = "box"
        m.id = 900
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x = (x0 + x1) / 2
        m.pose.position.y = (y0 + y1) / 2
        m.pose.position.z = (z0 + z1) / 2
        m.scale.x = x1 - x0
        m.scale.y = y1 - y0
        m.scale.z = z1 - z0
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.15, 0.15, 0.35
        ma.markers.append(m)

    plan = json.loads((Path(args.run_dir) / "pick_plan.json").read_text())
    best = (plan.get("moveit") or {}).get("best") or {}
    colors = {"pregrasp": (0.1, 0.9, 0.1, 1.0), "grasp": (0.1, 0.5, 1.0, 1.0)}
    for seg in ("pregrasp", "grasp"):
        tr = (best.get("trajectories") or {}).get(seg)
        if not tr:
            continue
        P = tcp_path(args.urdf, tr["points"])
        ma.markers.append(line(P, colors[seg]))
        ma.markers.append(sphere(P[-1], colors[seg]))
        print(f"{seg}: {len(P)} wp, TCP {np.round(P[0],3)} -> {np.round(P[-1],3)}")

    if args.achieved:
        ma.markers.append(sphere(args.achieved, (1.0, 0.55, 0.0, 1.0), r=0.025, ns="achieved"))
        print(f"achieved TCP drawn at {np.round(args.achieved,3)}")

    for _ in range(5):
        pub.publish(ma)
        time.sleep(0.2)
    print(f"published {len(ma.markers)} markers on /visualization_marker_array (frame {frame})")
    n.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
