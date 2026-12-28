#!/usr/bin/env python3
"""Does every part carry the left-hand correction? Or: write the numbers of a new fit into the source files.

    python3 scripts/left_hand_correction.py                      # one line per part, exit code 1 on a mix
    python3 scripts/left_hand_correction.py --write DESCRIPTION  # numbers from pipeline/calib/left_hand_correction.json

``--write`` changes files only: joint offsets and camera pose in the openarm_description checkout at DESCRIPTION,
camera pose and table height here. The model copies follow from a build of that checkout. The commands are in
docs/LEFT_HAND_CORRECTION.md. Nothing here moves or starts anything.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import hand_correction as hc  # noqa: E402
from pipeline import sync_camera_mount  # noqa: E402

V1 = Path("assets/robot/openarm_v1.0/config")
HEADER = """# Measured zero errors of the left arm of this robot, as turns of the joint origins (radians).
# Not a property of the V1 design: never copy it to the right arm or to another robot.
#
# From the marker fit of 2026-12-28 (series 20261228_024412), written by scripts/left_hand_correction.py in
# robot-integration from pipeline/calib/left_hand_correction.json. Do not edit by hand. The camera pose in
# config/camera/camera_mount.yaml comes from the same fit: change both or none.
# The part of the error that grows with the load is not here. It is in pipeline/droop.py of robot-integration.

"""


def arm_yaml() -> str:
    rows = [f"joint{j}: {{roll: {r:.16g}, pitch: {p:.16g}, yaw: {y:.16g}}}"
            for j, (r, p, y) in enumerate(hc.load().turns + 0.0, 1)]
    return HEADER + "\n".join(rows) + "\n"


def _set_line(path: Path, key: str, value: str) -> None:
    text, n = re.subn(rf"(?m)^(\s*{key}: )[^#\n]*?(?=\s*(#|$))", lambda m: m[1] + value, path.read_text(), count=1)
    if n != 1:
        raise SystemExit(f"{path}: no line {key}")
    path.write_text(text)


def write(description: Path) -> None:
    c, mount = hc.load(), description / V1 / "camera" / "camera_mount.yaml"
    m = sync_camera_mount.load_mount(mount)
    T = c.T_body_cam @ np.linalg.inv(sync_camera_mount.xyz_rpy_to_T(np.array(m["optical_xyz"], float),
                                                                     np.array(m["optical_rpy"], float)))
    xyz, rpy = sync_camera_mount._T_to_xyz_rpy(T)
    (description / V1 / "arm" / "left_hand_correction.yaml").write_text(arm_yaml())
    _set_line(mount, "assembly_xyz", "[" + ", ".join(f"{v:.6f}" for v in xyz) + "]")
    _set_line(mount, "assembly_rpy", "[" + ", ".join(f"{v:.7f}" for v in rpy) + "]")
    sync_camera_mount.main(["--mount", str(mount)])
    _set_line(ROOT / "config" / "static_scene.yaml", "top_z", f"{c.table_top_z:.4f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", type=Path, metavar="DESCRIPTION")
    args = ap.parse_args(argv)
    if args.write:
        write(args.write)
    from pipeline.curobo_reach import CUROBO_HOME

    states = hc.parts(curobo=CUROBO_HOME)
    for name, s in states.items():
        print(f"{s:14s} {name}")
    problem = hc.mix(states)
    if problem:
        print(problem, file=sys.stderr)
    return 1 if problem else 0


if __name__ == "__main__":
    raise SystemExit(main())
