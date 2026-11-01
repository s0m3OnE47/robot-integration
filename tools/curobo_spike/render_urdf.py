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


def prune(xml: str) -> str:
    root = ET.fromstring(xml)
    keep_joints = set(chain_joint_names(root))

    keep_links = {BASE, TIP}
    for j in root.findall("joint"):
        if j.get("name") in keep_joints:
            keep_links.add(j.find("child").get("link"))
            keep_links.add(j.find("parent").get("link"))

    for j in list(root.findall("joint")):
        if j.get("name") not in keep_joints:
            root.remove(j)
    for link in list(root.findall("link")):
        if link.get("name") not in keep_links:
            root.remove(link)

    # ros2_control blocks reference joints that no longer exist
    for sc in list(root.findall("ros2_control")):
        root.remove(sc)

    print(f"  kept {len(keep_links)} links, {len(keep_joints)} joints: "
          f"{sorted(keep_joints)}")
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
