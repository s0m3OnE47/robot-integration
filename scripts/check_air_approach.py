#!/usr/bin/env python3
"""Offline replay only. No ROS graph, hardware access, motion commands or trajectory export."""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import air_path as air
from pipeline.air_collision import paired
from pipeline.table_guard import StaticScene

# Simultaneous controller samples on 28 December. Jaw widths were read 10 ms later.
START = air.Posture(
    left=np.array([.85545892, -.02155337, -.08144503, .06656748, .07114519, -.00362402, -.02918288]),
    held=np.array([.84207134, -.00808679, -.07394217, .05969211, .06338896, .00347921, -.01201445]),
    right=np.array([-.87872892, -.011635, -.09632258, .03490501, .22487984, -.06389715, -.04100862]),
    right_held=np.array([-.87872892, -.01316091, -.09594110, .03414206, .2317464, -.06351568, -.04062715]),
    jaw_mm=87.82, right_jaw_mm=7.36)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checker", type=Path, required=True)
    ap.add_argument("--workspace", type=Path, default=ROOT.parent / "openarm_ros2")
    args = ap.parse_args()
    check = partial(paired, checker=args.checker, workspace=args.workspace)
    original = air.from_capture(ROOT / "outputs/grasp_runs/20261228_022056", 247.)
    for mm in (247., 196.6):
        scene = air.table(StaticScene.load(), mm)
        target = original.copy()
        target[2, 3] += (mm - 247.) / 1000
        path = air.plan(scene, START, target)
        air.desk_sweep(scene, START, check)
        for drop in (0, 100):
            result = air.verify(air.table(scene, mm - drop), START, path, check, air=bool(drop))
            print(json.dumps(dict(planned_mm=mm, drop_mm=drop, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
