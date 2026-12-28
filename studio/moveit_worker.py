"""MoveIt 2 side of the Studio: JSON lines on stdin/stdout, planning and checking only.

Runs under the ROS python in an isolated domain (43, localhost only) against a ``move_group`` that
has no controllers. It publishes a synthetic ``/joint_states`` (both arms at the given pose) and
NEVER sends a trajectory anywhere: every plan request is ``plan_only=True``.
"""
from __future__ import annotations

import json
import os
import select
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = os.fdopen(os.dup(1), "w")          # ROS may print to stdout; keep the protocol on its own fd
os.dup2(2, 1)


def say(**kw) -> None:
    OUT.write(json.dumps(kw) + "\n")
    OUT.flush()


def main() -> None:
    if os.environ.get("ROS_DOMAIN_ID") != "43":
        sys.exit("refusing to run outside the Studio's isolated ROS domain (43)")
    import numpy as np
    import rclpy
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject, PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
    from sensor_msgs.msg import JointState
    from shape_msgs.msg import SolidPrimitive

    from pipeline.moveit_client import ARM_GROUPS, MoveItPickClient
    from pipeline.table_guard import desk_box

    rclpy.init()
    node = MoveItPickClient("openarm_studio_moveit", planning_time=2.0)
    js: dict = {}
    pub = node.create_publisher(JointState, "/joint_states", 10)

    def tick() -> None:
        if js:
            m = JointState()
            m.header.stamp = node.get_clock().now().to_msg()
            m.name, m.position = list(js), [float(v) for v in js.values()]
            pub.publish(m)

    node.create_timer(0.05, tick)

    def spin(sec: float) -> None:
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    def set_state(left, right, finger) -> None:
        for arm, q in (("left", left), ("right", right)):
            js.update(zip(ARM_GROUPS[arm]["joints"], q))
            js[f"openarm_{arm}_finger_joint1"] = finger
            js[f"openarm_{arm}_finger_joint2"] = finger

    def set_table(top_z: float) -> bool:
        co = CollisionObject()
        co.header.frame_id, co.id, co.operation = "openarm_body_link0", "table", CollisionObject.ADD
        desk = desk_box(top_z)
        box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in desk.size])
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in desk.center)
        p.orientation.w = 1.0
        co.primitives, co.primitive_poses = [box], [p]
        req = ApplyPlanningScene.Request()
        req.scene = PlanningScene(is_diff=True)
        req.scene.world.collision_objects = [co]
        r = node._call("apply_scene", ApplyPlanningScene, "/apply_planning_scene", req, 5.0)
        return bool(r and r.success)

    def validity(arm, q, finger):
        req = GetStateValidity.Request()
        req.group_name = ARM_GROUPS[arm]["group"]
        req.robot_state = node._arm_state(arm, q)
        if finger is not None:
            req.robot_state.joint_state.name += [f"openarm_{arm}_finger_joint1", f"openarm_{arm}_finger_joint2"]
            req.robot_state.joint_state.position = list(req.robot_state.joint_state.position) + [float(finger)] * 2
        r = node._call("state_valid", GetStateValidity, "/check_state_validity", req, 5.0)
        if r is None:
            raise RuntimeError("/check_state_validity did not answer")
        return bool(r.valid), sorted({f"{c.contact_body_1} / {c.contact_body_2}" for c in r.contacts})

    ready = node._move_client.wait_for_server(timeout_sec=60.0)
    say(event="ready", ok=bool(ready))
    while True:
        rclpy.spin_once(node, timeout_sec=0.02)
        if not select.select([sys.stdin], [], [], 0)[0]:
            continue
        line = sys.stdin.readline()
        if not line:
            break
        try:
            r = json.loads(line)
            t0 = time.perf_counter()
            if r["cmd"] == "check":
                set_state(r["home_left"], r["home_right"], r["finger_open"])
                spin(0.5)
                table = set_table(r["table_top_z"])
                legs = []
                for leg in r["legs"]:
                    t = time.perf_counter()
                    bad = []
                    for i, q in enumerate(leg["q"]):
                        ok, pairs = validity(r["arm"], q, leg.get("finger"))
                        if not ok:
                            bad.append({"i": i, "contacts": pairs[:4]})
                    legs.append({"name": leg["name"], "checked": len(leg["q"]), "invalid": len(bad), "bad": bad[:5],
                                 "ms": round((time.perf_counter() - t) * 1e3, 1)})
                say(ok=True, table=table, legs=legs, ms=round((time.perf_counter() - t0) * 1e3, 1))
            elif r["cmd"] == "plan":
                ok, traj, why = node.plan_joints(r["arm"], r["goal"], plan_only=True,
                                                 start_state=node._arm_state(r["arm"], r["start"]))
                q = [] if traj is None else [[float(v) for v in p.positions] for p in traj.points]
                if traj is not None:            # MoveIt may order joints its own way
                    ix = [list(traj.joint_names).index(j) for j in ARM_GROUPS[r["arm"]]["joints"]]
                    q = np.asarray(q)[:, ix].tolist()
                dur = 0.0 if traj is None else (traj.points[-1].time_from_start.sec
                                                + traj.points[-1].time_from_start.nanosec * 1e-9)
                say(ok=bool(ok), reason=why, q=q, duration_s=dur, ms=round((time.perf_counter() - t0) * 1e3, 1))
            else:
                say(ok=False, error=f"unknown cmd {r['cmd']}")
        except Exception as e:  # noqa: BLE001
            say(ok=False, error=f"{type(e).__name__}: {e}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
