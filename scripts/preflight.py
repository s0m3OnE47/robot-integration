#!/usr/bin/env python3
"""Refuse to plan or move unless the stack is actually healthy.

Written after three failures that a check would have caught:

  * CAN interfaces went DOWN and the hardware interface happily reported
    all-zero joint states. MoveIt planned from a pose the robot was not in.
  * move_group had no robot model because the description include pointed at a
    deleted file. Every plan returned 99999 and nobody noticed the cause.
  * A plan was executed against a planning scene containing no obstacles.

It also refuses when the running bring-up was started from another arm model than the one the
planner and the table guard use, e.g. after a joint direction was corrected (2026-12-25), and when only
some parts carry the left-hand correction (docs/LEFT_HAND_CORRECTION.md).

Exit code 0 = safe to proceed. Anything else = do not move the arm.

    python3 scripts/preflight.py
    python3 scripts/preflight.py --for-plan     # also require move_group
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

FAIL: list[str] = []
WARN: list[str] = []


def ok(msg: str) -> None:
    print(f"  ok    {msg}")


def fail(msg: str) -> None:
    print(f"  FAIL  {msg}")
    FAIL.append(msg)


def warn(msg: str) -> None:
    print(f"  warn  {msg}")
    WARN.append(msg)


def check_can() -> None:
    print("CAN interfaces")
    try:
        out = subprocess.run(["ip", "-br", "link"], capture_output=True, text=True, timeout=5).stdout
    except Exception as e:  # noqa: BLE001
        fail(f"cannot read interfaces: {e}")
        return
    for name in ("can0", "can1"):
        line = next((l for l in out.splitlines() if l.split()[:1] == [name]), None)
        if line is None:
            fail(f"{name} missing")
        elif "UP" not in line:
            fail(f"{name} is DOWN (the hardware interface will report fake joint states)")
        else:
            ok(f"{name} UP")


def check_joint_states(timeout: float = 8.0) -> dict[str, float]:
    print("joint states")
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
    except ImportError:
        fail("rclpy not importable - source ROS first")
        return {}

    rclpy.init()
    node = Node("openarm_preflight")
    latest: dict = {}

    def cb(msg):
        latest["stamp"] = time.time()
        latest["name"] = list(msg.name)
        latest["position"] = list(msg.position)

    node.create_subscription(JointState, "/joint_states", cb, 10)
    t0 = time.time()
    while time.time() - t0 < timeout and not latest:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

    if not latest:
        fail("/joint_states is silent")
        return {}

    pos = dict(zip(latest["name"], latest["position"]))
    arm = {k: v for k, v in pos.items() if k.startswith("openarm_") and "finger" not in k}
    if not arm:
        fail("no arm joints in /joint_states")
        return pos

    if all(abs(v) < 1e-6 for v in arm.values()):
        fail("every arm joint reads exactly 0.00 - this is the CAN-down signature, "
             "not a real pose. The hardware interface is reporting nothing.")
    else:
        ok(f"{len(arm)} arm joints, non-zero")
    age = time.time() - latest.get("stamp", time.time())
    if age > 2.0:
        warn(f"last /joint_states is {age:.1f} s old")
    return pos


def check_ros_nodes(need_move_group: bool) -> None:
    print("ROS graph")
    # --no-daemon: the ros2 daemon caches discovery and keeps listing nodes of
    # processes that were killed (2026-11-05: "3 move_group nodes" right after a
    # clean teardown + one fresh bring-up). Ask the live graph instead.
    # A --no-daemon call starts with no discovery, so one short look can return a
    # partial graph (2026-11-05: move_group reported missing while it ran; the
    # default spin time missed nodes 7 times in 10). Look longer, and retry.
    required = ["/joint_state_broadcaster", "/controller_manager"] + (["/move_group"] if need_move_group else [])
    nodes: list[str] = []
    try:
        for _ in range(3):
            out = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", "3"],
                                 capture_output=True, text=True, timeout=20).stdout.split()
            if len(out) > len(nodes):
                nodes = out
            if all(n in nodes for n in required):
                break
    except Exception as e:  # noqa: BLE001
        fail(f"ros2 node list failed: {e}")
        return
    for need, label in (
        ("/joint_state_broadcaster", "joint_state_broadcaster"),
        ("/controller_manager", "controller_manager"),
    ):
        if need in nodes:
            ok(label)
        else:
            fail(f"{label} not running")
    if need_move_group:
        if "/move_group" in nodes:
            ok("move_group")
        else:
            fail("move_group not running - nothing can be planned")

    # more than one move_group means duplicate action servers. The process table
    # is the ground truth on this machine; the graph count can include ghosts.
    dup = nodes.count("/move_group")
    try:
        procs = int(subprocess.run(["pgrep", "-fc", r"^[^ ]*move_group( |$)"], capture_output=True,
                                   text=True, timeout=5).stdout.strip() or 0)
    except Exception:  # noqa: BLE001
        procs = None
    if procs is not None and procs > 1:
        fail(f"{procs} move_group processes running - duplicate /move_action servers, plans will be dropped "
             "(run: zsh scripts/teardown.sh, then start ONE bring-up)")
    elif dup > 1:
        if procs == 1:
            warn(f"the ROS graph lists {dup} move_group nodes but only 1 process runs: stale discovery "
                 "entries (harmless; `ros2 daemon stop` clears them)")
        else:
            fail(f"{dup} move_group nodes - duplicate /move_action servers, plans will be dropped")


CAMERA_JOINTS = ("openarm_body_to_camera_mount", "camera_mount_to_left_camera")


def model_differences(live_xml: str, ours_xml: str) -> list[str]:
    """Arm joints, and joints that place the camera, whose axis or origin differ between two URDFs."""
    import xml.etree.ElementTree as ET

    def joints(xml: str) -> dict[str, tuple]:
        def nums(el, key, default):
            text = (el.get(key) if el is not None else None) or default
            return tuple(round(float(v), 6) for v in text.split())

        return {j.get("name"): (nums(j.find("axis"), "xyz", "1 0 0"), nums(j.find("origin"), "xyz", "0 0 0"),
                                nums(j.find("origin"), "rpy", "0 0 0"))
                for j in ET.fromstring(xml).findall("joint")
                if (j.get("type") == "revolute" and j.get("name", "").startswith("openarm_"))
                or j.get("name") in CAMERA_JOINTS}

    live, ours = joints(live_xml), joints(ours_xml)
    return sorted(n for n in live.keys() | ours.keys() if live.get(n) != ours.get(n))


def joints_outside_limits(pos: dict[str, float], limits: dict, arm: str) -> list[str]:
    """One line per joint of ``arm`` outside its usable range (config/static_scene.yaml, same as MoveIt's).

    MoveIt plans nothing from such a pose (error_code 99999), so say it now and not after the captures."""
    out = []
    for name, lim in sorted((limits or {}).items()):
        if not name.startswith(f"openarm_{arm}_joint") or name not in pos:
            continue
        q, lo, hi = pos[name], lim.get("lower"), lim.get("upper")
        low = lo is not None and q < lo
        if not low and not (hi is not None and q > hi):
            continue
        bound = lo if low else hi
        out.append(f"{arm} joint {name.rsplit('joint', 1)[1]} is at {math.degrees(q):.1f} deg, outside its safe range "
                   f"(limit {math.degrees(bound):.1f} deg), so no move can be planned from here")
    return out


def check_joint_limits(pos: dict[str, float], arm: str) -> None:
    if not pos:
        return                                  # already a FAIL in check_joint_states
    print("joint limits")
    import yaml

    scene = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "static_scene.yaml").read_text())
    bad = joints_outside_limits(pos, scene.get("joint_limits"), arm)
    for line in bad:
        fail(line)
    if not bad:
        ok(f"{arm} arm joints are inside their safe range")


def check_robot_model(timeout: float = 8.0) -> None:
    """The bring-up reads its URDF once, at start: a later fix is not in it until a restart."""
    print("robot model")
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
    except ImportError:
        fail("rclpy not importable - source ROS first")
        return
    got: list[str] = []
    rclpy.init()
    node = Node("openarm_preflight_model")
    node.create_subscription(String, "/robot_description", lambda m: got.append(m.data),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    t0 = time.time()
    while time.time() - t0 < timeout and not got:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    if not got:
        fail("/robot_description is silent - cannot tell which arm model the bring-up uses")
        return
    ours = Path(__file__).resolve().parents[1] / "pipeline" / "model" / "openarm_v10_bimanual.urdf"
    try:
        bad = model_differences(got[-1], ours.read_text())
    except Exception as e:  # noqa: BLE001
        fail(f"cannot compare the arm models: {e}")
        return
    if bad:
        fail(f"the running bring-up uses another arm model than the planner ({', '.join(bad)}) - "
             "lower the arm, then restart the bring-up")
    else:
        ok("bring-up and planner use the same arm model")


def check_hand_correction() -> None:
    """Arm model, camera pose, table height and cuRobo's arm files must all carry the correction, or none of them."""
    print("left-hand correction")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pipeline import hand_correction as hc
        from pipeline.curobo_reach import CUROBO_HOME

        states = hc.parts(curobo=CUROBO_HOME)
    except Exception as e:  # noqa: BLE001
        fail(f"cannot check the left-hand correction: {e}")
        return
    problem = hc.mix(states)
    if problem:
        fail(problem)
    elif hc.CORRECTED in states.values():
        ok(f"in all {len(states)} parts")
    else:
        warn("not installed: the left hand is about 3 cm lower than the model says")


def check_hand_eye() -> None:
    print("calibration")
    root = Path(__file__).resolve().parents[1]
    p = root / "pipeline" / "calib" / "hand_eye.yaml"
    try:
        import yaml
        he = yaml.safe_load(p.read_text())
    except Exception as e:  # noqa: BLE001
        fail(f"cannot read {p}: {e}")
        return
    if bool(he.get("placeholder", True)):
        fail("hand_eye.yaml is placeholder: true - the transform is not trusted")
    else:
        ok("hand_eye not placeholder")

    # The stored pose is a fitted extrinsic (2026-11-01 ground-truth fit) and is
    # what targets use. R1 is reported because the file looks like the bare URDF
    # mount: composing it would tilt the desk 1.24 deg, so it stays off.
    try:
        import numpy as np

        sys.path.insert(0, str(root))
        from pipeline.hand_eye import load_rectification_R, rectification_angle_deg

        ang = rectification_angle_deg(load_rectification_R())
        if ang < 1e-6:
            ok("no stereo R1; stored pose is the only camera frame")
        else:
            import math

            lever = 2.0 * math.sin(math.radians(ang) / 2.0) * 0.7 * 1000.0
            ok(
                f"stored pose (fitted extrinsic); R1 {ang:.2f} deg not composed "
                f"({lever:.1f} mm at 0.7 m)"
            )
    except Exception as e:  # noqa: BLE001
        fail(f"cannot read the hand-eye composition: {e}")


def check_collision_world() -> None:
    print("planning scene")
    try:
        out = subprocess.run(
            ["ros2", "service", "call", "/get_planning_scene",
             "moveit_msgs/srv/GetPlanningScene", "{components: {components: 0}}"],
            capture_output=True, text=True, timeout=20).stdout
    except Exception as e:  # noqa: BLE001
        warn(f"could not query /get_planning_scene: {e}")
        return
    # A PlanningScene carries two lists: world.collision_objects holds the scene
    # obstacles, and the top-level collision_objects holds ATTACHED objects. A
    # naive substring test on "collision_objects=[]" matches the empty attached
    # list and reports a false failure while the world is fully populated.
    # Count real object entries instead.
    count = out.count("CollisionObject(")
    if count == 0:
        fail("planning scene has NO collision objects - MoveIt will plan straight "
             "through real obstacles. Run the obstacle layer first.")
    else:
        ok(f"{count} collision object(s) in the planning scene")
    # The table must be the STATIC one: perceived slabs expire after 2 s and only
    # cover what the camera sees, which excludes the near edge the hands hit.
    if "id='static_table'" in out:
        ok("static_table present")
    else:
        fail("static_table is not in the planning scene - run "
             "`python3 scripts/publish_static_scene.py` (measure config/static_scene.yaml first)")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pipeline.table_guard import StaticScene

        if not StaticScene.load().measured:
            warn("config/static_scene.yaml table extents are not measured (measured: false)")
    except Exception as e:  # noqa: BLE001
        warn(f"cannot read config/static_scene.yaml: {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--for-plan", action="store_true", help="also require move_group")
    ap.add_argument("--skip-scene", action="store_true", help="do not require collision objects")
    ap.add_argument("--arm", choices=["left", "right"], default="left", help="the arm that will move")
    args = ap.parse_args()

    print("=== OpenArm preflight ===")
    check_can()
    pos = check_joint_states()
    check_joint_limits(pos, args.arm)
    check_robot_model()
    check_hand_correction()
    check_ros_nodes(args.for_plan)
    check_hand_eye()
    if not args.skip_scene:
        check_collision_world()

    print()
    for w in WARN:
        print(f"WARN: {w}")
    if FAIL:
        print(f"REFUSING: {len(FAIL)} blocker(s)")
        for f in FAIL:
            print(f"  - {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
