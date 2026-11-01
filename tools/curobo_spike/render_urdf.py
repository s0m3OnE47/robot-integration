#!/usr/bin/env python3
"""Render the OpenArm v1 bimanual URDF and prune it to the left arm chain.

Run with the ROS environment sourced (xacro needs the ament index; no ROS node
is started and nothing on the DDS graph is touched):

    export ROS_DOMAIN_ID=42
    source /opt/ros/lyrical/setup.zsh
    source ~/Projects/Work/openarm_ros2/install/setup.zsh
    python3 tools/curobo_spike/render_urdf.py

Outputs (both gitignored):
    robot/openarm_bimanual.urdf   full bimanual model
    robot/openarm_left_arm.urdf   7-DOF left chain, base openarm_body_link0,
                                  tip openarm_left_hand_tcp, finger branches cut

Why prune: cuRobo optimises every actuated joint. The bimanual model has 14 arm
joints + 4 fingers; a 7-DOF left-arm-only model is what the pick pipeline
actually drives, and keeps IK out of the right arm's null space.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "robot"
BASE = "openarm_body_link0"
TIP = "openarm_left_hand_tcp"


def render() -> str:
    import xacro
    from ament_index_python.packages import get_package_share_directory

    share = Path(get_package_share_directory("openarm_description"))
    urdf = share / "assets/robot/openarm_v1.0/urdf/openarm_v10.urdf.xacro"
    if not urdf.is_file():
        raise SystemExit(f"URDF not found: {urdf}")
    return xacro.process_file(
        str(urdf),
        mappings={
            "arm_type": "v10",
            "bimanual": "true",
            "use_fake_hardware": "true",
            "ros2_control": "false",
            "camera_head": "false",
            "can_fd": "false",
        },
    ).toxml()


def chain_joint_names(root: ET.Element) -> list[str]:
    """Joints from BASE down to TIP (the left arm)."""
    by_child = {}
    for j in root.findall("joint"):
        child = j.find("child")
        parent = j.find("parent")
        if child is not None and parent is not None:
            by_child[child.get("link")] = j
    names, cur = [], TIP
    while cur != BASE:
        j = by_child.get(cur)
        if j is None:
            raise SystemExit(f"chain broken at {cur!r}: no parent joint")
        names.append(j.get("name"))
        cur = j.find("parent").get("link")
    return list(reversed(names))


def prune(xml: str, finger_open_m: float = 0.02) -> str:
    """Keep the left arm chain plus the gripper fingers, welded open.

    The fingers are not ancestors of ``hand_tcp``, so a pure chain walk drops
    them -- and then the collision model is a gripper with no fingers, which
    will happily put its TCP inside a 46 mm-thick box because nothing is there
    to collide. They are kept as **fixed** joints at ``finger_open_m`` so the
    end effector that reaches the target has the right shape.
    """
    root = ET.fromstring(xml)
    keep_joints = set(chain_joint_names(root))

    hand = "openarm_left_hand"
    finger_joints = [
        j for j in root.findall("joint")
        if j.find("parent") is not None and j.find("parent").get("link") == hand
    ]
    keep_joints |= {j.get("name") for j in finger_joints}

    keep_links = {BASE, TIP, hand}
    for j in root.findall("joint"):
        if j.get("name") in keep_joints:
            keep_links.add(j.find("child").get("link"))
            keep_links.add(j.find("parent").get("link"))

    for j in list(root.findall("joint")):
        if j.get("name") not in keep_joints:
            root.remove(j)

    # weld the fingers at the requested opening
    for j in finger_joints:
        axis = j.find("axis")
        origin = j.find("origin")
        if axis is not None and origin is not None:
            a = np.asarray([float(v) for v in axis.get("xyz").split()], dtype=float)
            o = np.asarray([float(v) for v in (origin.get("xyz") or "0 0 0").split()], dtype=float)
            origin.set("xyz", " ".join(f"{v:.6f}" for v in (o + a * finger_open_m)))
        for tag in ("axis", "limit", "mimic"):
            el = j.find(tag)
            if el is not None:
                j.remove(el)
        j.set("type", "fixed")

    for link in list(root.findall("link")):
        if link.get("name") not in keep_links:
            root.remove(link)

    # ros2_control blocks reference joints that no longer exist
    for sc in list(root.findall("ros2_control")):
        root.remove(sc)

    print(f"  kept {len(keep_links)} links, {len(keep_joints)} joints "
          f"({len(finger_joints)} fingers welded at {finger_open_m*1000:.0f} mm)")
    return ET.tostring(root, encoding="unicode")


def main() -> int:
    print("rendering:", "openarm_v10.urdf.xacro (bimanual:=true)")
    full = render()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "openarm_bimanual.urdf").write_text(full, encoding="utf-8")
    print(f"  wrote {OUT / 'openarm_bimanual.urdf'} ({len(full)/1024:.0f} KiB)")

    pruned = prune(full)
    (OUT / "openarm_left_arm.urdf").write_text(pruned, encoding="utf-8")
    print(f"  wrote {OUT / 'openarm_left_arm.urdf'} ({len(pruned)/1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
