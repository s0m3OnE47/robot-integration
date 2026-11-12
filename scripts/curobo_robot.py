#!/usr/bin/env python3
"""Build the cuRobo robot model for one OpenArm arm from pipeline/model/openarm_v10_bimanual.urdf.

The pruned URDF keeps ``openarm_body_link0`` -> ``openarm_<arm>_hand_tcp`` (7 revolute
joints) plus the two finger links welded at the open command (``hand_eye.yaml`` gripper.open,
0.042 m per finger), so collision checks see an open hand around the object, not a fingerless
wrist. The camera head is not part of the arm tree; pipeline/curobo_worker.py adds it to the
world as an obstacle at its URDF pose.

  python3 scripts/curobo_robot.py --arm left          # prune + fit spheres (~1 min on the 3080)

Outputs (outside the repo): <grasp-candidates>/curobo/robot/openarm_<arm>_v10.{urdf,yml}.
Runs the cuRobo builder in the cuRobo venv (OPENARM_CUROBO_PYTHON).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "pipeline" / "model" / "openarm_v10_bimanual.urdf"
CUROBO_HOME = Path(os.environ.get("OPENARM_CUROBO_HOME", Path.home() / "Projects/Work/grasp-candidates/curobo"))
CUROBO_PY = Path(os.environ.get("OPENARM_CUROBO_PYTHON", CUROBO_HOME / ".venv" / "bin" / "python"))
ASSETS = Path(os.environ.get("OPENARM_DESCRIPTION_SHARE",
                             Path.home() / "Projects/Work/openarm_ros2/install/openarm_description/share"))
BASE = "openarm_body_link0"
FINGER_OPEN_M = 0.042


# The pipeline only accepts IK solutions on the left arm's normal branch (droop.is_normal_branch:
# -1.0 < J1 < 1.20 measured stop, J2 > -1.6) and >= MIN_JOINT_MARGIN_RAD (0.03) from every stop.
# cuRobo returns its single best seed, so without these limits it often hands back a folded-branch
# or stop-riding solution that the droop compensation then rejects (7 of 12 old-solver successes
# lost in the 2026-11-12 agreement test). Writing them into the pruned URDF makes cuRobo search
# only the acceptable set.
BRANCH_LIMITS = {"left": {1: (-1.0, 1.20), 2: (-1.6, None)}}
MARGIN_RAD = 0.03


def prune(arm: str, finger_open_m: float = FINGER_OPEN_M, branch_limits: bool = True) -> str:
    root = ET.parse(URDF).getroot()
    tip, hand = f"openarm_{arm}_hand_tcp", f"openarm_{arm}_hand"
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    keep_j, cur = [], tip
    while cur != BASE:
        j = by_child[cur]
        keep_j.append(j.get("name"))
        cur = j.find("parent").get("link")
    fingers = [j for j in root.findall("joint") if j.find("parent").get("link") == hand and j.get("type") == "prismatic"]
    keep = set(keep_j) | {j.get("name") for j in fingers}
    links = {BASE}
    for j in root.findall("joint"):
        if j.get("name") in keep:
            links |= {j.find("child").get("link"), j.find("parent").get("link")}
    for j in list(root.findall("joint")):
        if j.get("name") not in keep:
            root.remove(j)
    for j in fingers:
        a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()]) + a * finger_open_m
        o.set("xyz", " ".join(f"{v:.6f}" for v in xyz))
        for tag in ("axis", "limit", "mimic", "dynamics"):
            el = j.find(tag)
            if el is not None:
                j.remove(el)
        j.set("type", "fixed")
    if branch_limits:
        bl = BRANCH_LIMITS.get(arm, {})
        for k in range(1, 8):
            j = root.find(f"joint[@name='openarm_{arm}_joint{k}']")
            lim = j.find("limit")
            lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            blo, bhi = bl.get(k, (None, None))
            lo = max(lo, blo) if blo is not None else lo
            hi = min(hi, bhi) if bhi is not None else hi
            lim.set("lower", f"{lo + MARGIN_RAD:.6f}")
            lim.set("upper", f"{hi - MARGIN_RAD:.6f}")
    for link in list(root.findall("link")):
        if link.get("name") not in links:
            root.remove(link)
    for el in list(root):
        if el.tag not in ("link", "joint", "material"):
            root.remove(el)
    print(f"{arm}: {len(links)} links, {len(keep)} joints, fingers welded at {finger_open_m * 1e3:.0f} mm each")
    return ET.tostring(root, encoding="unicode")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("left", "right"), default="left")
    ap.add_argument("--skip-fit", action="store_true", help="rewrite the URDF only (limits); keep the fitted spheres")
    ap.add_argument("--full-limits", action="store_true", help="URDF joint limits instead of normal-branch limits")
    a = ap.parse_args()
    out = CUROBO_HOME / "robot"
    out.mkdir(parents=True, exist_ok=True)
    urdf = out / f"openarm_{a.arm}_v10.urdf"
    urdf.write_text(prune(a.arm, branch_limits=not a.full_limits))
    if a.skip_fit:
        return 0
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")}
    env.setdefault("TMPDIR", str(CUROBO_HOME.parent / "tmp"))
    cmd = [str(CUROBO_PY), "-m", "curobo.examples.getting_started.build_robot_model", "--urdf", str(urdf),
           "--asset-path", str(ASSETS), "--output", str(out / f"openarm_{a.arm}_v10.yml"),
           "--tool-frames", f"openarm_{a.arm}_hand_tcp", "--seed", "42", "--compute-metrics"]
    print(" ".join(cmd))
    return subprocess.run(cmd, env=env, cwd=str(CUROBO_HOME)).returncode


if __name__ == "__main__":
    sys.exit(main())
