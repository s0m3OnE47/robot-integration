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
    try:
        sys.path.insert(0, str(root))
        from pipeline import scene_guard
        expected = scene_guard.load_expected_camera(root)
        ok(f"camera calibration, mount, hand-eye and static table agree "
           f"(P1/P2/Q 640x400, baseline {expected.baseline_m * 1000:.3f} mm)")
    except Exception as e:  # noqa: BLE001
        fail(f"camera/table calibration is inconsistent: {e}")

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


def _balanced_blocks(text: str, marker: str):
    """Top-level ``marker(...)`` text blocks, using balanced parentheses."""
    blocks, pos = [], 0
    while True:
        start = text.find(marker, pos)
        if start < 0:
            return blocks
        opening = text.find("(", start)
        if opening < 0:
            return blocks
        depth, k = 0, opening
        while k < len(text):
            if text[k] == "(":
                depth += 1
            elif text[k] == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if k >= len(text):
            return blocks
        blocks.append(text[start:k + 1])
        pos = k + 1


# One pose is (position xyz, unit quaternion xyzw). Plain Python: preflight must not depend on more than ROS.
IDENTITY = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
SAME_TF = 1e-6             # the running model and live tf must give the same transform (m, and per quaternion part)


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def _rotate(q, v):
    return _qmul(_qmul(q, (*v, 0.0)), (-q[0], -q[1], -q[2], q[3]))[:3]


def compose(a, b):
    """Pose ``b``, given in the frame ``a`` places, in the frame ``a`` is given in."""
    return tuple(x + y for x, y in zip(a[0], _rotate(a[1], b[0]))), _qmul(a[1], b[1])


def inverse(a):
    q = (-a[1][0], -a[1][1], -a[1][2], a[1][3])
    return tuple(-x for x in _rotate(q, a[0])), q


def checked_pose(xyz, quat, label: str):
    """The pose as floats. ValueError unless it is finite with a unit quaternion."""
    xyz, quat = tuple(float(v) for v in xyz), tuple(float(v) for v in quat)
    if len(xyz) != 3 or len(quat) != 4 or not all(math.isfinite(v) for v in xyz + quat):
        raise ValueError(f"{label}: position or orientation is not finite")
    norm = math.sqrt(sum(v * v for v in quat))
    if abs(norm - 1.0) > 1e-4:
        raise ValueError(f"{label}: orientation is not a unit quaternion")
    return xyz, tuple(v / norm for v in quat)


def same_pose(a, b, tol: float = SAME_TF) -> bool:
    sign = 1.0 if sum(x * y for x, y in zip(a[1], b[1])) >= 0 else -1.0
    return (max(abs(x - y) for x, y in zip(a[0], b[0])) <= tol
            and max(abs(x - sign * y) for x, y in zip(a[1], b[1])) <= tol)


def fixed_joints(urdf: str) -> list[tuple]:
    """(parent, child, pose) of every FIXED joint. A chain over a joint that can move is never found."""
    import xml.etree.ElementTree as ET

    def nums(el, key):
        return [float(v) for v in ((el.get(key) if el is not None else None) or "0 0 0").split()]

    out = []
    for j in ET.fromstring(urdf).findall("joint"):
        if j.get("type") != "fixed":
            continue
        origin = j.find("origin")
        r, p, y = (v / 2 for v in nums(origin, "rpy"))
        q = _qmul(_qmul((0.0, 0.0, math.sin(y), math.cos(y)), (0.0, math.sin(p), 0.0, math.cos(p))),
                  (math.sin(r), 0.0, 0.0, math.cos(r)))
        out.append((j.find("parent").get("link"), j.find("child").get("link"),
                    checked_pose(nums(origin, "xyz"), q, f"joint {j.get('name')}")))
    return out


def fixed_transform(edges: list[tuple], frame: str, body: str, source: str):
    """(pose of ``body`` in ``frame``, links on the way), walking up from the body. ValueError if not proven."""
    pose, link, chain = IDENTITY, body, [body]
    while link != frame:
        up = [e for e in edges if e[1] == link]
        if not up:
            raise ValueError(f"no fixed transform from frame {frame!r} to {body!r} in {source}")
        if any(e[0] != up[0][0] or not same_pose(e[2], up[0][2]) for e in up):
            raise ValueError(f"{source} gives conflicting transforms for {link!r}")
        pose, link = compose(up[0][2], pose), up[0][0]
        if link in chain:
            raise ValueError(f"{source} has a loop at {link!r}")
        chain.append(link)
    return pose, chain


def verified_transform(frame: str, body: str, live: dict):
    """Pose of ``body`` in ``frame``, proven twice: fixed joints of the running model AND live static tf.

    A frame name alone proves nothing. ValueError when either source is missing, stale, or conflicting,
    when the two disagree, or when any link on the way is also published as moving.
    """
    models = sorted(set(live["models"]))
    if not models or not live["model_publishers"]:
        raise ValueError("the running model (/robot_description) is missing or its publisher is gone")
    if not live["static"] or not live["static_publishers"]:
        raise ValueError("live /tf_static is missing or its publisher is gone")
    model, chain = fixed_transform(fixed_joints(models[0]), frame, body, "the running model")
    for other in models[1:]:
        if not same_pose(model, fixed_transform(fixed_joints(other), frame, body, "the running model")[0]):
            raise ValueError("two running models give conflicting transforms")
    static = [(p, c, checked_pose(xyz, q, f"tf {p} to {c}")) for p, c, xyz, q in live["static"]]
    tf, tf_chain = fixed_transform(static, frame, body, "live /tf_static")
    moving = sorted(((set(chain) | set(tf_chain)) - {frame}) & set(live["moving"]))
    if moving:
        raise ValueError(f"{', '.join(moving)} is also published on /tf as moving")
    if not same_pose(model, tf):
        raise ValueError(f"the running model places {body!r} in {frame!r} at {model}, live tf at {tf}")
    return model


def read_live_frames(timeout: float = 8.0, settle: float = 6.0) -> dict:
    """What the running robot software says about its frames right now. Reads only.

    Both topics are latched and a latched message comes only from a publisher that is alive. After the first
    answers it listens ``settle`` seconds longer, so a second, conflicting publisher is seen too. /tf is not latched:
    a sender that repeats more slowly than ``settle`` can still be missed.
    """
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    models: list[str] = []
    static: list[tuple] = []
    moving: set[str] = set()

    def on_static(m):
        for t in m.transforms:
            p, q = t.transform.translation, t.transform.rotation
            static.append((t.header.frame_id, t.child_frame_id, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))

    ctx = Context()
    rclpy.init(context=ctx)
    try:
        node = Node("openarm_preflight_frames", context=ctx)
        ex = SingleThreadedExecutor(context=ctx)
        ex.add_node(node)
        latched = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, "/robot_description", lambda m: models.append(m.data), latched)
        node.create_subscription(TFMessage, "/tf_static", on_static, latched)
        node.create_subscription(TFMessage, "/tf",
                                 lambda m: moving.update(t.child_frame_id.lstrip("/") for t in m.transforms), 100)
        end, done = time.monotonic() + timeout, None
        while time.monotonic() < (end if done is None else done):
            ex.spin_once(timeout_sec=0.05)
            if done is None and models and static:
                done = time.monotonic() + settle
        out = dict(models=models, static=static, moving=moving,
                   model_publishers=node.count_publishers("/robot_description"),
                   static_publishers=node.count_publishers("/tf_static"))
        ex.shutdown()
        node.destroy_node()
        return out
    finally:
        rclpy.shutdown(context=ctx)


def parse_planning_scene_objects(text: str) -> list[dict]:
    """Parse world CollisionObject boxes from ``ros2 service call`` output.

    Deliberately strict: anything that does not prove frame, pose, orientation,
    box type and dimensions raises ValueError, so preflight fails closed instead
    of accepting a substring match for the right object name. ``position`` and
    ``orientation`` are those of the box itself (object pose, then primitive pose)
    in ``frame``, the frame the response names.
    """
    import re

    def number(s: str, label: str) -> float:
        try:
            v = float(s.strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bad {label} {s!r}") from exc
        if not math.isfinite(v):
            raise ValueError(f"non-finite {label}")
        return v

    def pose(block: str, label: str):
        mpos = re.search(r"position=[^()]*\(x=([^,()]+),\s*y=([^,()]+),\s*z=([^,()]+)\)", block)
        if not mpos:
            raise ValueError(f"{label}: no pose position")
        mquat = re.search(r"orientation=[^()]*\(x=([^,()]+),\s*y=([^,()]+),\s*z=([^,()]+),"
                          r"\s*w=([^,()]+)\)", block)
        if not mquat:
            raise ValueError(f"{label}: no pose orientation")
        return checked_pose([number(x, "position") for x in mpos.groups()],
                            [number(x, "orientation") for x in mquat.groups()], label)

    if "GetPlanningScene_Response" not in text and "PlanningScene(" not in text:
        raise ValueError("response is not a GetPlanningScene response")
    objects = []
    for block in _balanced_blocks(text, "CollisionObject("):
        mid = re.search(r"\bid=['\"]([^'\"]+)['\"]", block)
        if not mid:
            raise ValueError("collision object has no id")
        name = mid.group(1)
        mframe = re.search(r"\bframe_id=['\"]([^'\"]+)['\"]", block)
        if not mframe:
            raise ValueError(f"{name}: no frame_id")
        # ROS prints this byte field as b'\x00'
        mop = re.search(r"\boperation=(?:b['\"]\\x([0-9a-f]{2})['\"]|(\d+))", block)
        if not mop:
            raise ValueError(f"{name}: no readable operation")
        if int(mop.group(1) or "0", 16) or int(mop.group(2) or 0):
            continue                                    # not an ADD object
        mpose = re.search(r"\bpose=", block)
        own = _balanced_blocks(block[mpose.end():], "Pose(") if mpose else []
        if not own:
            raise ValueError(f"{name}: no pose position")
        prims = _balanced_blocks(block, "SolidPrimitive(")
        if len(prims) != 1:
            raise ValueError(f"{name}: expected one box primitive, found {len(prims)}")
        mpp = re.search(r"\bprimitive_poses=\[([^\]]*)\]", block)
        inner = _balanced_blocks(mpp.group(1), "Pose(") if mpp else []
        if len(inner) != 1:
            raise ValueError(f"{name}: expected one primitive pose, found {len(inner)}")
        position, orientation = compose(pose(own[0], name), pose(inner[0], f"{name} primitive"))
        mtype = re.search(r"\btype=(\d+)", prims[0])
        mdims = re.search(r"\bdimensions=\[([^\]]+)\]", prims[0])
        if not mtype or int(mtype.group(1)) != 1 or not mdims:
            raise ValueError(f"{name}: collision primitive is not a box")
        dims = [number(x, "dimension") for x in mdims.group(1).split(",") if x.strip()]
        if len(dims) != 3 or min(dims) <= 0:
            raise ValueError(f"{name}: box dimensions are not three positive sizes")
        objects.append(dict(id=name, frame=mframe.group(1), position=position,
                            orientation=orientation, size=tuple(dims)))
    return objects


def check_collision_world() -> None:
    print("planning scene")
    try:
        proc = subprocess.run(
            ["ros2", "service", "call", "/get_planning_scene",
             "moveit_msgs/srv/GetPlanningScene", "{components: {components: 0}}"],
            capture_output=True, text=True, timeout=20)
    except Exception as e:  # noqa: BLE001
        fail(f"could not verify /get_planning_scene: {e}")
        return
    if getattr(proc, "returncode", 1) != 0:
        fail(f"/get_planning_scene command failed (exit {getattr(proc, 'returncode', '?')})")
        return
    out = proc.stdout or ""
    try:
        objects = parse_planning_scene_objects(out)
    except ValueError as e:
        fail(f"cannot verify planning scene response: {e}")
        return
    if not objects:
        fail("planning scene has NO collision objects - MoveIt will plan straight "
             "through real obstacles. Run the obstacle layer first.")
        return
    ok(f"{len(objects)} collision object(s) in the planning scene")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pipeline.table_guard import StaticScene

        scene = StaticScene.load()
    except Exception as e:  # noqa: BLE001
        fail(f"cannot read config/static_scene.yaml: {e}")
        return
    if not scene.measured:
        fail("config/static_scene.yaml table extents are not marked measured")
    # MoveIt answers in its planning frame, the root link of the model, whatever frame an object was sent in.
    to_body = {scene.frame: IDENTITY}
    live = None
    for frame in sorted({obj["frame"] for obj in objects} - {scene.frame}):
        try:
            live = live or read_live_frames()
            to_body[frame] = inverse(verified_transform(frame, scene.frame, live))
        except Exception as e:  # noqa: BLE001
            fail(f"cannot verify frame {frame!r} against {scene.frame!r}: {e}")
            return
        ok(f"frame {frame!r}: transform to {scene.frame!r} proven by the running model and live tf")
    for obj in objects:
        obj["position"], obj["orientation"] = compose(to_body[obj["frame"]], (obj["position"], obj["orientation"]))
        qx, qy, qz, qw = obj["orientation"]
        if abs(qx) > 1e-4 or abs(qy) > 1e-4 or abs(qz) > 1e-4 or abs(abs(qw) - 1.0) > 1e-4:
            fail(f"{obj['id']}: box orientation is not identity in {scene.frame}")
            return
    by_id: dict[str, list[dict]] = {}
    for obj in objects:
        by_id.setdefault(obj["id"], []).append(obj)
    expected_boxes = scene.boxes
    scene_ok = True
    for box in expected_boxes:
        found = by_id.get(box.id, [])
        if len(found) != 1:
            fail(f"planning scene has {len(found)} entries for {box.id}, expected 1")
            scene_ok = False
            continue
        obj = found[0]
        if max(abs(a - b) for a, b in zip(obj["position"], box.center)) > 1e-4:
            fail(f"{box.id}: position {obj['position']} does not match configured {box.center}")
            scene_ok = False
            continue
        if max(abs(a - b) for a, b in zip(obj["size"], box.size)) > 1e-4:
            fail(f"{box.id}: dimensions {obj['size']} do not match configured {box.size}")
            scene_ok = False
            continue
    if scene_ok:
        ok(f"all {len(expected_boxes)} static box(es) match config/static_scene.yaml "
           f"(frame, position, orientation, box dimensions; table top {scene.table_top_z * 1000:.1f} mm)")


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
