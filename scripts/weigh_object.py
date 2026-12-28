#!/usr/bin/env python3
"""Supervised weighing. Default is simulation. See docs/WEIGHING.md before hardware use."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.held_weight import Sample
from pipeline.pickup_guard import require_pickup
from pipeline.table_guard import GuardError, TrajectoryGuard
from pipeline.weighing import LoadGuard, measure, require_sample
from pipeline.weight_feedback import passive

OUT = ROOT / "outputs/weight"
ARM = "left"


def permitted():
    return os.environ.get("OPENARM_WEIGHING_APPROVED") == "1" and not os.environ.get("OPENARM_NO_MOTION")


def _quat(R):
    """Rotation matrix (3x3) to (x, y, z, w)."""
    R = np.asarray(R, dtype=float)
    t = float(np.trace(R))
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = .25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, .25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, .25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, .25 * s
    return x, y, z, w


def collision_free(client, guard, q):
    """Ask MoveIt about the object in this request only. Do not edit the scene.

    ``q`` is the corrected joints of one fit (see LoadGuard.check), so the planner sees the
    real tool pose under the object's load. The attached shape is the measured box when known."""
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
    from moveit_msgs.srv import GetStateValidity
    from shape_msgs.msg import SolidPrimitive

    item = AttachedCollisionObject()
    item.link_name = item.object.header.frame_id = guard.model.tcp_link
    item.object.id, item.object.operation = "weighing_object", CollisionObject.ADD
    item.touch_links = [f"openarm_{ARM}_{suffix}" for suffix in
                        ("hand", "left_finger", "right_finger", "hand_tcp", "link7")]
    shape, pose = SolidPrimitive(), Pose()
    if guard.box is None:
        shape.type, shape.dimensions = SolidPrimitive.SPHERE, [guard.radius]
        pose.position.x, pose.position.y, pose.position.z = map(float, guard.centre)
        pose.orientation.w = 1.
    else:
        T, size = guard.box
        shape.type = SolidPrimitive.BOX
        shape.dimensions = [float(v) for v in size]
        pose.position.x, pose.position.y, pose.position.z = map(float, T[:3, 3])
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, _quat(T[:3, :3]))
    item.object.primitives.append(shape)
    item.object.primitive_poses.append(pose)
    req = GetStateValidity.Request()
    req.robot_state = client._arm_state(ARM, q)
    req.robot_state.attached_collision_objects.append(item)
    result = client._call("weigh_valid", GetStateValidity, "/check_state_validity", req, 5.)
    return bool(result and result.valid)


def ask(text):
    print(f"{text}. Type GO and press Enter.", flush=True)
    return input("> ").strip() == "GO"


def load_tare(path):
    raw = json.loads(path.read_text())
    def sample(row):
        return Sample(**{k: np.array(v) if isinstance(v, list) else v for k, v in row.items()})
    return {p: tuple(map(sample, rows)) for p, rows in raw.items()}


def live_checks():
    """Same start checks as the air observation: running model, correction, nodes, camera and scene."""
    from scripts import preflight
    preflight.check_can()
    pos = preflight.check_joint_states()
    for side in ("left", "right"):
        preflight.check_joint_limits(pos, side)
    preflight.check_robot_model()
    preflight.check_hand_correction()
    preflight.check_ros_nodes(True)
    preflight.check_hand_eye()
    preflight.check_collision_world()
    if preflight.FAIL:
        raise GuardError("Preflight refused. " + preflight.FAIL[0])


def fresh_table_top():
    """Five fresh camera frames of the desk. Returns the measured top in metres (247 mm +/- 5 mm).

    The saved live table file can be old or from another desk height. Measure again before every
    step's first GO; no cached table height is trusted."""
    import threading
    from pipeline import air_observation as obs, desk_verification
    from pipeline.obstacles import load_T_body_cam
    from scripts import verify_desk
    live_dir = Path(os.environ.get("OPENARM_STUDIO_LIVE", "/dev/shm/openarm_studio"))
    session, done = desk_verification.Session(), threading.Event()

    def want_depth():
        while not done.is_set():
            try:
                (live_dir / "want_depth").touch()
            except OSError:
                pass
            done.wait(.5)

    threading.Thread(target=want_depth, daemon=True).start()
    try:
        frames = [dict(row["B"], **{k: v for k, v in row.items() if k != "B"})
                  for row in verify_desk.capture(session, {"B": load_T_body_cam()}, (450, 0))]
        d = obs.desk(frames)
    finally:
        done.set()
    top = float(d["table_mm"]["median"]) / 1000.
    if abs(top - 0.247) > 0.005:
        raise GuardError("Desk height not verified within 5 mm of 247 mm")
    return top


def scene_at(top_m):
    """Static scene with the freshly measured table top, replacing any saved live height."""
    from dataclasses import replace
    from pipeline.table_guard import Box, StaticScene
    base = StaticScene.load()
    x, y, _ = base.table.center
    sx, sy, sz = base.table.size
    return replace(base, table=Box("static_table", (x, y, float(top_m) - sz / 2), (sx, sy, sz)), measured=True)


def release_stationary(first, second):
    """Two fresh samples at least 0.8 s apart must show the same commanded, resting and jaw positions."""
    if first.command is None or second.command is None or first.finger is None or second.finger is None:
        raise GuardError("No confirmed stationary hold. Keep the arm powered and supported")
    if (second.stamp - first.stamp < .8
            or np.max(abs(second.command - first.command)) > .004
            or np.max(abs(second.q - first.q)) > .006
            or abs(second.finger - first.finger) > .0005):
        raise GuardError("Arm is not stationary. Hold still and check the object is supported")


def hardware(mode, session):
    if not permitted():
        raise GuardError("Real weighing is disabled. No motion")
    if mode == "pickup":
        require_pickup(ARM)
    if not session or session.resolve().parent != (OUT / "sessions").resolve():
        raise GuardError("Start a weighing session in Studio")
    cfg = json.loads((session / "request.json").read_text())
    if mode != cfg.get("mode"):
        raise GuardError("This session is for a different weighing step")
    tare = session / "empty.json"
    refs = None if mode in ("empty", "release") else load_tare(tare)
    centre, radius, box, expected_finger = (0, 0, 0), .04, None, None
    if mode == "pickup":
        from pipeline.pick_target import valid_held
        geo = cfg.get("geometry")
        # The envelope must be the one measured from the confirmed, executed pickup.
        if not isinstance(geo, dict) or "token" not in geo or "T_tcp_obj" not in geo or "size_m" not in geo:
            raise GuardError("Missing measured object envelope from the confirmed pickup")
        try:
            T = np.asarray(geo["T_tcp_obj"], dtype=float).reshape(4, 4)
            size = np.asarray(geo["size_m"], dtype=float).reshape(3)
            ef = float(cfg.get("expected_finger_m", geo.get("finger_m")))
        except (TypeError, ValueError, KeyError):
            raise GuardError("Missing measured object envelope from the confirmed pickup")
        if (not np.isfinite(T).all() or not np.isfinite(size).all() or np.min(size) <= 0
                or not 0 < ef < .04 or not np.allclose(T[3], (0, 0, 0, 1), atol=1e-6)
                or abs(np.linalg.det(T[:3, :3]) - 1) > 1e-3
                or np.max(abs(T[:3, :3] @ T[:3, :3].T - np.eye(3))) > 1e-3):
            raise GuardError("Invalid measured object envelope from the confirmed pickup")
        box, centre, expected_finger = (T, size), T[:3, 3], ef
    live_checks()
    top = fresh_table_top()
    from pipeline.autonomy import MoveItExecutor
    from pipeline.safe_executor import SafeExecutor, live_scene_checker
    from scripts.fiducial_calib import SPEED

    scene = scene_at(top)
    guard = LoadGuard(TrajectoryGuard(scene, ARM, droop=True), centre=centre, radius=radius, box=box)
    inner = MoveItExecutor(arm=ARM, velocity_scale=SPEED, acceleration_scale=SPEED, validator=guard)
    try:
        scene_ok = live_scene_checker(inner.client)
        guard.check_body = lambda q: collision_free(inner.client, guard, q)
        ex = SafeExecutor(inner, scene, arm=ARM, scene_check=scene_ok)
        def read():
            time.sleep(.4)
            command = inner.held_joints()
            if command is None:
                raise GuardError("Missing controller position")
            return passive(ARM, np.asarray(command))
        if ex.current_joints() is None:
            raise GuardError("No joint states")
        if mode == "release":
            # Unloading needs no empty reading and no stored envelope. It needs the arm software
            # holding a stationary arm, and a separate operator confirmation of safe support.
            first = require_sample(read())
            time.sleep(1.0)
            second = require_sample(read())
            release_stationary(first, second)
            if not ask("Confirm the object is supported securely outside the jaws and clear of the arm's reach. "
                       "The gripper opens and the arm stays still"):
                raise GuardError("No GO")
            if not ex.open_gripper():
                raise GuardError("Gripper did not open")
            time.sleep(.4)
            after = require_sample(read())
            if after.finger is None or after.finger < .040:
                raise GuardError("Gripper opening not confirmed. Keep supporting the object")
            print("RELEASE_OK", flush=True)
            print("RESULT: Gripper opened. Remove the object and keep the arm powered.")
            return
        if mode != "pickup" and .003 < ex.finger_position() < .040:
            raise GuardError("The hand may already hold an object. Support and remove it first")
        result = measure(ex, guard, read, ask, mode=mode, empty=refs, fit=cfg["fit"], scene_ok=scene_ok,
                         expected_finger=expected_finger)
        if mode == "empty":
            raw = {k: [asdict(r) for r in rows] for k, rows in result.items()}
            tmp = tare.with_suffix(".tmp")
            tmp.write_text(json.dumps(raw, default=lambda a: a.tolist(), allow_nan=False))
            tmp.replace(tare)
            print("RESULT: Empty reading saved for both poses. Keep the arm powered.")
        else:
            print("WEIGH_RESULT " + json.dumps(result, allow_nan=False), flush=True)
            print("RESULT: " + result["reason"] + ". The arm stays raised and keeps its grip.")
    except BaseException:
        inner.abort()
        raise
    finally:
        inner.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["simulate", "empty", "hand", "pickup", "release"], nargs="?", default="simulate")
    parser.add_argument("--session", type=Path)
    parser.add_argument("--grams", type=float, default=250.)
    parser.add_argument("--arm", choices=["left", "right"], default=ARM)
    a = parser.parse_args(argv)
    if a.mode == "simulate":
        from pipeline.weight_sim import Arm
        if not 0 <= a.grams <= 3000:
            parser.error("simulate 0 to 3000 grams")
        print(json.dumps(Arm(a.arm).weigh("level" if a.grams <= 800 else "down", a.grams), indent=2))
        return 0
    if a.arm != ARM:
        parser.error("Supervised weighing is left-arm only")
    try:
        hardware(a.mode, a.session)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"STOP: {exc}. Check the grip. Keep a raised arm powered")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
