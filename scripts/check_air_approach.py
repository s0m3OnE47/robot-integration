#!/usr/bin/env python3
"""Offline replay only. No ROS graph, hardware access, motion commands or trajectory export."""
import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import air_path as air, air_visibility, scene_guard
from pipeline.air_collision import packages, paired
from pipeline.desk_verification import DESK_DRIFT_MM
from pipeline.table_guard import GuardError, StaticScene, check_trajectory

# Simultaneous controller samples on 28 December. Jaw widths were read 10 ms later.
START = air.Posture(
    left=np.array([.85545892, -.02155337, -.08144503, .06656748, .07114519, -.00362402, -.02918288]),
    held=np.array([.84207134, -.00808679, -.07394217, .05969211, .06338896, .00347921, -.01201445]),
    right=np.array([-.87872892, -.011635, -.09632258, .03490501, .22487984, -.06389715, -.04100862]),
    right_held=np.array([-.87872892, -.01316091, -.09594110, .03414206, .2317464, -.06351568, -.04062715]),
    jaw_mm=87.82, right_jaw_mm=7.36)


def moved_edge(scene, edge_mm):
    """The same desk with its near edge somewhere else. The far edge stays."""
    b = scene.table
    far = b.center[0] + b.size[0] / 2
    near = edge_mm / 1000
    return replace(scene, table=replace(b, center=((near + far) / 2, *b.center[1:]), size=(far - near, *b.size[1:])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checker", type=Path, required=True)
    ap.add_argument("--workspace", type=Path, default=ROOT.parent / "openarm_ros2")
    ap.add_argument("--near-edge", type=float, nargs="+", metavar="MM",
                    help="near desk edge in mm from the robot, to see what another tape reading would change; default: the config")
    args = ap.parse_args()
    check = partial(paired, checker=args.checker, workspace=args.workspace)
    config = StaticScene.load()
    # Offline only: replay the configured edge although nobody has confirmed it. The worker never does this.
    config = replace(config, measured=True)
    normal = air.from_capture(ROOT / "outputs/grasp_runs/20261228_022056", 247., config)
    camera, shape = scene_guard.load_expected_camera(), air_visibility.arm_shape(packages(args.workspace))
    configured = round(1000 * (config.table.center[0] - config.table.size[0] / 2), 1)
    for edge, mm in ((e, mm) for e in args.near_edge or [configured] for mm in (147., 142., 152.)):
        # No capture with the desk low and the remote on it exists: the remote is moved down with the desk.
        target = normal.copy()
        target[2, 3] += (mm - 247.) / 1000
        scene = air.table(moved_edge(config, edge), mm)
        path = air.plan(scene, START, target)
        world = air.table(scene, mm + DESK_DRIFT_MM)
        result = air.verify(world, START, path, check, air=True)
        low = dict(table_mm=dict(median=mm, radius=0.), local_mm=dict(median=mm, radius=0.), normal=[0., 0., 1.])
        view = air_visibility.check(camera, shape, low, START, path)
        still = {arm: round(1000 * check_trajectory(world, air.unfold.arm_model(arm), [q]).min_clearance_m, 2)
                 for arm, q in (("left", START.left), ("right", START.right))}
        print(json.dumps(dict(x_near_mm=edge, edge_confirmed=StaticScene.load().measured, desk_mm=mm,
                              hanging_room_mm=still, camera_view=view, **result), allow_nan=False), flush=True)
    try:
        air.desk_sweep(air.table(config, 247.), START, check)
        sweep = "passes"
    except GuardError as exc:
        sweep = f"refused: {exc}"
    print(json.dumps(dict(desk_travel_with_motors_on=sweep,
                          note="not part of the run; travel with the motors off is not checked by software")))


if __name__ == "__main__":
    main()
