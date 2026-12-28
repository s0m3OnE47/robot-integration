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
from pipeline.table_guard import GuardError, LiveScene, TrajectoryGuard
from pipeline.weighing import LoadGuard, measure, require_sample
from pipeline.weight_feedback import passive

OUT = ROOT / "outputs/weight"
ARM = "left"


def permitted():
    return os.environ.get("OPENARM_WEIGHING_APPROVED") == "1" and not os.environ.get("OPENARM_NO_MOTION")


def collision_free(client, guard, q):
    """Ask MoveIt about the object in this request only. Do not edit the scene."""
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
    shape.type, shape.dimensions = SolidPrimitive.SPHERE, [guard.radius]
    pose.position.x, pose.position.y, pose.position.z = map(float, guard.centre)
    pose.orientation.w = 1.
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
    refs = None if mode == "empty" else load_tare(tare)
    centre, radius = (0, 0, 0), .04
    if mode == "pickup":
        geo = cfg["geometry"]
        centre = geo["centre_tcp_m"]
        radius = np.linalg.norm(geo["size_m"]) / 2
    from pipeline.autonomy import MoveItExecutor
    from pipeline.safe_executor import SafeExecutor, live_scene_checker
    from scripts.fiducial_calib import SPEED

    scene = LiveScene()
    guard = LoadGuard(TrajectoryGuard(scene, ARM, droop=True), centre=centre, radius=radius)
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
            require_sample(read())
            if not ask("Support the object securely outside the jaws. The gripper opens and the arm stays still"):
                raise GuardError("No GO")
            if not ex.open_gripper():
                raise GuardError("Gripper did not open")
            print("RESULT: Gripper opened. Remove the object and keep the arm powered.")
            return
        if mode != "pickup" and .003 < ex.finger_position() < .040:
            raise GuardError("The hand may already hold an object. Support and remove it first")
        result = measure(ex, guard, read, ask, mode=mode, empty=refs, fit=cfg["fit"], scene_ok=scene_ok)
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
