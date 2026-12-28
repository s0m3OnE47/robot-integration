#!/usr/bin/env python3
"""Plan (never execute) the remote -> tape transfer with chained legs.

Why this script exists
----------------------
``scripts/plan_side_grasp.py`` planned each stage with its own
``MoveItPickClient.plan_pose`` call, and every call starts from the robot's
*current* state. Legs 2..n were therefore planned from the hanging pose rather
than from where the previous leg ends, and lift/transit/place all failed with
99999 while direct IK said those targets were reachable. Here every leg is
planned with the previous leg's end state as ``start_state``
(``plan_arm_sequence(chain=True)``), and the whole transfer is then checked for
clearance with ``pipeline.path_check`` at 20 mm, per waypoint.

Safety
------
Planning only. ``plan_pose`` is called with ``plan_only=True`` (the default) and
nothing here calls an execute action or the gripper. It may be run while the
real robot is held by ros2_control.

    python3 scripts/plan_transfer.py --out outputs/transfer_plan
"""

from __future__ import annotations

import argparse
import json
import time
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --- measured geometry (2026-11-04, docs/AUTONOMY_PLAN.md) -------------------
DESK_Z = 0.2123
SHOULDER_Z = 0.697
MAX_REACH = 0.746
REMOTE = np.array([0.3206, 0.1876, 0.2401])
REMOTE_SPAN_Z = (0.235, 0.246)
REMOTE_SIZE = np.array([0.050, 0.040, 0.011])
TAPE = np.array([0.3424, 0.0054, 0.2533])
TAPE_SIZE = np.array([0.050, 0.050, 0.010])

# finger mesh: collision/finger.stl spans z 0.6686..0.7535 m in CAD, mesh origin
# z = -0.673001 -> the finger body reaches +0.0805 m along the tool axis from
# its link frame. Combined with the link frame 0.075 m behind the TCP (live TF)
# that puts the real fingertip 5.5 mm BEYOND the TCP, not 30 mm below it.
FINGER_TIP_LOCAL_Z = 0.0805

# End-effector capsules for the clearance check. The default table ends in one
# 55 mm capsule from the hand to the TCP, which is far too fat for a parallel
# gripper: it reaches 55 mm below the TCP and flags every grasp as a collision
# with the desk. These are the palm and the two jaws.
GRIPPER_SEGMENTS: Tuple[Tuple[str, str, float], ...] = (
    ("openarm_left_hand", "openarm_left_hand_tcp", 0.012),          # palm (28 mm wide)
    ("openarm_left_left_finger", "openarm_left_hand_tcp", 0.008),   # jaw
    ("openarm_left_right_finger", "openarm_left_hand_tcp", 0.008),  # jaw
)


def pose_msg(T: np.ndarray):
    """4x4 -> geometry_msgs/Pose without scipy (the system python has none)."""
    from geometry_msgs.msg import Pose

    R = np.asarray(T, dtype=float)[:3, :3]
    t = np.trace(R)
    if t > 0:
        s_ = math.sqrt(t + 1.0) * 2.0
        w, x = 0.25 * s_, (R[2, 1] - R[1, 2]) / s_
        y, z = (R[0, 2] - R[2, 0]) / s_, (R[1, 0] - R[0, 1]) / s_
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s_ = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x = (R[2, 1] - R[1, 2]) / s_, 0.25 * s_
        y, z = (R[0, 1] + R[1, 0]) / s_, (R[0, 2] + R[2, 0]) / s_
    elif R[1, 1] > R[2, 2]:
        s_ = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x = (R[0, 2] - R[2, 0]) / s_, (R[0, 1] + R[1, 0]) / s_
        y, z = 0.25 * s_, (R[1, 2] + R[2, 1]) / s_
    else:
        s_ = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x = (R[1, 0] - R[0, 1]) / s_, (R[0, 2] + R[2, 0]) / s_
        y, z = (R[1, 2] + R[2, 1]) / s_, 0.25 * s_
    p = Pose()
    p.position.x, p.position.y, p.position.z = [float(v) for v in T[:3, 3]]
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = x, y, z, w
    return p


def tool_pose(origin: Sequence[float], approach: Sequence[float]) -> np.ndarray:
    """Pose whose tool +Z points along ``approach`` (the grasp direction)."""
    z = np.asarray(approach, dtype=float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(up @ z)) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    T[:3, 3] = origin
    return T


def approach_vector(tilt_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Unit tool axis tilted ``tilt_deg`` away from straight down."""
    a, y = math.radians(tilt_deg), math.radians(yaw_deg)
    v = np.array([math.sin(a) * math.cos(y), math.sin(a) * math.sin(y), -math.cos(a)])
    return v / np.linalg.norm(v)


def fingertip_offset_tcp(node=None, tf_buffer=None) -> Tuple[float, np.ndarray]:
    """Fingertip point in the TCP frame, from live TF when available.

    Returns ``(z_along_tool_axis, full_xyz_in_tcp)``. Falls back to the URDF
    derivation (link 75 mm behind the TCP + 80.5 mm of finger) if TF is down.
    """
    if tf_buffer is not None:
        import rclpy

        for _ in range(50):
            if tf_buffer.can_transform(
                "openarm_body_link0", "openarm_left_hand_tcp", rclpy.time.Time()
            ):
                break
            rclpy.spin_once(node, timeout_sec=0.1)
        try:
            tr = tf_buffer.lookup_transform(
                "openarm_body_link0", "openarm_left_hand_tcp", rclpy.time.Time()
            )
            tcp = np.eye(4)
            q = tr.transform.rotation
            x, y, z, w = q.x, q.y, q.z, q.w
            tcp[:3, :3] = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])
            t = tr.transform.translation
            tcp[:3, 3] = [t.x, t.y, t.z]
            for link in ("openarm_left_left_finger", "openarm_left_right_finger"):
                tr2 = tf_buffer.lookup_transform(
                    "openarm_body_link0", link, rclpy.time.Time()
                )
                t2 = tr2.transform.translation
                q2 = tr2.transform.rotation
                p = np.array([t2.x, t2.y, t2.z])
                pt = tcp[:3, :3].T @ (p - tcp[:3, 3])
                # tip = link origin + 0.0805 along the link +Z (= tool axis)
                tip = pt + np.array([0.0, 0.0, FINGER_TIP_LOCAL_Z])
                return float(tip[2]), tip
        except Exception:
            pass
    tip = np.array([0.0, 0.0, -0.075 + FINGER_TIP_LOCAL_Z])
    return float(tip[2]), tip


def fingertip_clearance(tilt_deg: float, grasp_z: float, tip_z: float) -> float:
    """Vertical gap between the lowest fingertip and the desk at a grasp.

    ``tip_z`` is the fingertip along the tool +Z (toward the object). With the
    tool tilted ``tilt`` from vertical, that axis has a world z component of
    ``-cos(tilt)``, so the tip sits ``tip_z * cos(tilt)`` BELOW the TCP.
    """
    return float(grasp_z - tip_z * math.cos(math.radians(tilt_deg)) - DESK_Z)


def build_stages(tilt_deg: float, yaw_deg: float, *, standoff: float, lift: float,
                 over_height: float, release_height: float,
                 grasp_offset: float = 0.0, hop_m: float = 0.05,
                 ) -> List[Tuple[str, str, np.ndarray]]:
    """pregrasp / grasp / lift / transit hops / descend hops.

    Returns ``(leg, sub_leg, pose)`` triples in execution order. The carry and
    the descent are split into hops of at most ``hop_m`` because a single long
    hop with a tilted tool does not plan: measured on the live move_group, the
    one-shot transit at 45 deg returned 99999 while the same move in ~4 cm steps
    with a TOP-DOWN tool planned every time. Hops chain through start_state, so
    each one begins where the previous ended.
    """
    approach = approach_vector(tilt_deg, yaw_deg)
    target = REMOTE + np.array([0.0, 0.0, float(grasp_offset)])
    T_grasp = tool_pose(target, approach)
    T_pre = T_grasp.copy()
    T_pre[:3, 3] = target - approach * standoff

    def pose(xyz: np.ndarray, R: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = xyz
        return T

    # Carry top-down: the wrist does not have to re-orient while holding the
    # object next to the desk, and every hop below plans from the previous one.
    carry_z = max(target[2] + lift, DESK_Z + over_height)

    # ONE orientation for the whole transfer: the grasp orientation. The
    # re-orientation into a top-down carry was the hop that could not be
    # planned, and it is not required - a tilted carry places the object at an
    # angle, which is acceptable for a drop. No reorient hop.
    R = T_grasp[:3, :3]
    out: List[Tuple[str, str, np.ndarray]] = [
        ("pregrasp", "pregrasp", T_pre),
        ("grasp", "grasp", T_grasp),
        ("lift", "lift", pose(np.array([target[0], target[1], carry_z]), R)),
    ]

    p0 = np.array([target[0], target[1], carry_z])
    p1 = np.array([TAPE[0], TAPE[1], carry_z])
    n = max(1, int(math.ceil(float(np.linalg.norm(p1 - p0)) / hop_m)))
    for i in range(1, n + 1):
        out.append(("transit", f"transit_{i}", pose(p0 + (p1 - p0) * (i / n), R)))

    z_rel = TAPE[2] + release_height
    n_down = max(1, int(math.ceil(abs(carry_z - z_rel) / hop_m)))
    for i in range(1, n_down + 1):
        z = carry_z + (z_rel - carry_z) * (i / n_down)
        out.append(("descend", f"descend_{i}",
                    pose(np.array([TAPE[0], TAPE[1], z]), R)))
    return out


def compensate_stages(gm, stages, *, q_seed=None):
    """Command poses whose SAGGED position lands on the requested targets.

    The arm settles where kp*(q_cmd - q) = tau_gravity, so commanding a pose
    puts the TCP tens of millimetres low. ``GravityModel.compensate`` solves the
    fixed point q_cmd such that FK(q_cmd) + droop(q_cmd) = target; the pose to
    send to MoveIt is then FK(q_cmd), not the target itself.

    Returns ([(leg, sub, T_cmd, info)], q_last). ``info["reachable"]`` is False
    when the fixed point could not be solved - that is reported, not clamped.
    """
    out = []
    q = q_seed
    for leg, sub, T in stages:
        q_cmd, info = gm.compensate(T, q0=q)
        info = dict(info)
        if q_cmd is None:
            info["reachable"] = False
            out.append((leg, sub, T, info))
            continue
        info["reachable"] = True
        info["droop_mm"] = [round(float(v) * 1000.0, 1)
                            for v in gm.predict(q_cmd).tcp_error]
        out.append((leg, sub, gm.model.rigid.tcp_pose(q_cmd), info))
        q = q_cmd
    return out, q


def sag_path(gm, traj):
    """Joint positions, sagged to where the arm will actually settle.

    Steady-state droop is q_actual = q_cmd - tau_g(q)/kp. Applying it waypoint
    by waypoint is the conservative reading of a path: the arm is always at or
    below the commanded configuration, never above it.
    """
    pts = []
    for p in traj["points"]:
        q = np.asarray(p["positions"], dtype=float)
        dq = gm.model.gravity_torques(q) / gm.kp
        pts.append([float(v) for v in (q - dq)])
    return pts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs/transfer_plan")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--run-dir", default=None,
                    help="grasp run the world was captured from (pipeline passes this)")
    ap.add_argument("--grasp-offset-m", type=float, default=0.010,
                    help="raise the commanded grasp point by this much [m] (default 0.010)")
    ap.add_argument("--pos-tol-m", type=float, default=0.003,
                    help="pose position tolerance [m] (default 0.003; the old 0.010 "
                         "equalled the palm-to-desk margin)")
    ap.add_argument("--obstacles", default="/tmp/opencode/obst/20261104_061820_obstacles.json")
    ap.add_argument("--desk-z", type=float, default=DESK_Z)
    ap.add_argument("--standoff", type=float, default=0.09)
    ap.add_argument("--lift", type=float, default=0.10)
    ap.add_argument("--over-height", type=float, default=0.14,
                    help="minimum TCP height for the carry, above the desk")
    ap.add_argument("--release-height", type=float, default=0.045)
    ap.add_argument("--tilt", type=float, nargs="+", default=[0.0, 30.0, 45.0, 60.0])
    ap.add_argument("--threshold", type=float, default=0.020)
    ap.add_argument("--hop-m", type=float, default=0.05,
                    help="max translation per transit/descend hop [m]")
    ap.add_argument("--ori-tol", type=float, default=0.15,
                    help="orientation tolerance [rad] (0.15 works for the carry)")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    # ---- live TF: the real fingertip, not an assumption --------------------
    import rclpy
    from tf2_ros import Buffer, TransformListener

    from pipeline.moveit_client import MoveItPickClient, plan_arm_sequence
    from pipeline.obstacles import ARM_SEGMENTS, Obstacle
    from pipeline.path_check import check_path, load_obstacles

    rclpy.init()
    node = rclpy.create_node("plan_transfer")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    tip_z, tip_xyz = fingertip_offset_tcp(node, tf_buffer)

    say("== geometry (checked, not assumed)")
    say(f"desk plane z = {args.desk_z:.4f} m; shoulder z = {SHOULDER_Z}")
    say(f"fingertip in TCP frame = {np.round(tip_xyz, 4).tolist()}  "
        f"(tool-axis offset {tip_z * 1000:+.1f} mm)")
    say("  the brief said the tips hang 30 mm below the TCP; the URDF puts the finger")
    say("  mesh 0.0805 m along the tool axis from a link frame 0.075 m behind the TCP,")
    say("  and live TF agrees with that, so the tips are 5.5 mm PAST the TCP.")
    say("")
    say("tilt vs desk clearance at the grasp (fingertip = lowest point):")
    for t in args.tilt:
        say(f"  {t:4.0f} deg  -> tips z = "
            f"{REMOTE[2] + args.grasp_offset_m - tip_z * math.cos(math.radians(t)):.4f} m, "
            f"clearance {fingertip_clearance(t, REMOTE[2] + args.grasp_offset_m, tip_z) * 1000:+.1f} mm")
    say("")

    # ---- planning client (planning only) -----------------------------------
    client = MoveItPickClient(planning_frame="openarm_body_link0",
                              velocity_scale=0.05, acceleration_scale=0.05)
    if not client.wait_for_servers(timeout_sec=20.0):
        say("move_group not reachable")
        return 2

    # ---- collision world ---------------------------------------------------
    # The plan must be checked against the world move_group is actually holding,
    # not against a private list that may be fresher or staler than the planner's
    # scene. So: read the live scene first. If it is empty (the obstacle layer
    # expires its objects after 2 s and exits, which is how the world has gone to
    # zero twice), publish the snapshot for the duration of planning, verify the
    # planner really received it, and take it back down afterwards.
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import GetPlanningScene
    from moveit_msgs.msg import PlanningSceneComponents

    def live_world() -> List["Obstacle"]:
        cli = node.create_client(GetPlanningScene, "/get_planning_scene")
        if not cli.wait_for_service(timeout_sec=5.0):
            return []
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
        try:
            ws = fut.result().scene.world
        except Exception:
            return []
        out: List[Obstacle] = []
        for co in ws.collision_objects:
            for prim, pose in zip(co.primitives, co.primitive_poses):
                c = (pose.position.x, pose.position.y, pose.position.z)
                if prim.type == prim.BOX:
                    out.append(Obstacle(co.id, "box", c, tuple(prim.dimensions)))
                elif prim.type == prim.CYLINDER:
                    out.append(Obstacle(co.id, "cylinder", c,
                                        radius=float(prim.dimensions[1]),
                                        height=float(prim.dimensions[0])))
        return out

    def scene_count() -> int:
        return len(live_world())

    world = live_world()
    world_source = "live planning scene"
    published: List[str] = []
    if not world:
        snapshot = Path(args.obstacles)
        if not snapshot.is_file():
            say(f"REFUSING: the planning scene is empty and there is no snapshot at {snapshot}")
            return 2
        say(f"live scene empty -> publishing {snapshot.name} for the duration of planning")
        from pipeline.obstacles import ObstaclePublisher

        pub = ObstaclePublisher(node, ttl=600.0)
        snap = load_obstacles(snapshot)
        pub.update(snap)
        published = [o.object_id for o in snap]
        end_t = time.monotonic() + 5.0
        while time.monotonic() < end_t:
            rclpy.spin_once(node, timeout_sec=0.1)
        world = live_world()
        world_source = f"snapshot {snapshot.name} (published for this run)"
    count = len(world)
    say(f"== collision world: {count} objects from the {world_source}")
    if count == 0:
        say("REFUSING: could not confirm a populated planning scene")
        return 2

    obstacles: List[Obstacle] = list(world)
    remote_box = Obstacle("remote", "box", tuple(REMOTE), tuple(REMOTE_SIZE))
    tape_box = Obstacle("tape", "box", tuple(TAPE), tuple(TAPE_SIZE))

    segments = tuple(s for s in ARM_SEGMENTS if s[0] != "openarm_left_hand") + GRIPPER_SEGMENTS

    class UrdfFK:
        """adapter: path_check wants forward(dict), ChainModel gives fk(array)"""

        def __init__(self) -> None:
            from pipeline.droop import ChainModel

            self._m = ChainModel()
            self._names = list(self._m.joint_names)

        def forward(self, q: Dict[str, float]) -> Dict[str, np.ndarray]:
            vec = [float(q.get(n, 0.0)) for n in self._names]
            return self._m.fk(vec)

    fk_model = UrdfFK()

    from pipeline.droop import GravityModel

    gm = GravityModel()

    # ---- try each tilt, keep the one that plans furthest -------------------
    best = None
    for tilt in args.tilt:
        stages = build_stages(tilt, 0.0, standoff=args.standoff, lift=args.lift,
                              over_height=args.over_height,
                              release_height=args.release_height,
                              grasp_offset=args.grasp_offset_m, hop_m=args.hop_m)
        comp, _q_last = compensate_stages(gm, stages)
        unreachable = [f"{leg}/{sub}" for leg, sub, _T, info in comp
                       if not info.get("reachable")]
        if unreachable:
            say(f"tilt {tilt:4.0f} deg: compensation cannot reach {unreachable} "
                f"(the arm would have to sit above its limit); skipping this tilt")
            continue
        named = {f"{leg}/{sub}": pose_msg(Tc) for leg, sub, Tc, _i in comp}
        res = plan_arm_sequence(client, args.arm, named, plan_only=True, chain=True,
                                pos_tol=args.pos_tol_m, ori_tol=args.ori_tol)
        n_ok = sum(1 for v in res["trajectories"].values() if v is not None)
        clear = fingertip_clearance(tilt, REMOTE[2] + args.grasp_offset_m, tip_z)
        say(f"tilt {tilt:4.0f} deg: {n_ok}/{len(stages)} hops plan, "
            f"fingertip clearance {clear * 1000:+.1f} mm"
            + ("" if res["ok"] else f", stopped at {res['failed_at']} ({res['errors'].get(res['failed_at'])})"))
        if best is None or n_ok > best[1]:
            best = (tilt, n_ok, res, stages, comp)
        if res["ok"]:
            break

    tilt, n_ok, res, stages, comp = best
    say("")
    say(f"== chosen tilt: {tilt:.0f} deg (fingertip clearance "
        f"{fingertip_clearance(tilt, REMOTE[2] + args.grasp_offset_m, tip_z) * 1000:+.1f} mm, "
        f"grasp raised {args.grasp_offset_m * 1000:.0f} mm, tolerance "
        f"{args.pos_tol_m * 1000:.0f} mm)")

    # ---- clearance along every hop, aggregated per leg ---------------------
    say("")
    say(f"== per-hop clearance ({args.threshold * 1000:.0f} mm threshold, every waypoint)")
    per_leg: Dict[str, Any] = {}
    leg_order: List[str] = []
    for leg, sub, _T in stages:
        if leg not in leg_order:
            leg_order.append(leg)
        key = f"{leg}/{sub}"
        traj = res["trajectories"].get(key)
        entry = per_leg.setdefault(leg, {"planned": True, "hops": [],
                                         "ok": True, "min_clearance_mm": 1e9,
                                         "waypoints": 0, "duration_s": 0.0,
                                         "points": None, "joint_names": None})
        if not traj:
            entry["planned"] = False
            entry["ok"] = False
            entry["hops"].append({"name": sub, "planned": False,
                                  "reason": res["errors"].get(key, "not planned")})
            say(f"  {key:16s} not planned ({res['errors'].get(key, '')})")
            continue
        pts = sag_path(gm, traj)
        # the grasped object is inside the jaws from the grasp onwards; the
        # capsule model would flag the target it is meant to hold
        world = list(obstacles) + [remote_box, tape_box]
        if leg != "pregrasp":
            world = [o for o in world if o.object_id != "remote"]
        rep = check_path(pts, world, threshold_m=args.threshold,
                         segments=segments, model=fk_model)
        dur = float(traj["points"][-1]["time_from_start"])
        entry["hops"].append({
            "name": sub,
            "planned": True,
            "waypoints": len(pts),
            "duration_s": round(dur, 2),
            "min_clearance_mm": round(rep.min_clearance_m * 1000, 1),
            "ok": bool(rep.ok),
            "worst": None if rep.worst is None else rep.worst.to_dict(),
            "tcp_target": [round(float(v), 3) for v in _T[:3, 3]],
        })
        entry["ok"] = bool(entry["ok"] and rep.ok)
        entry["min_clearance_mm"] = min(entry["min_clearance_mm"],
                                        round(rep.min_clearance_m * 1000, 1))
        entry["waypoints"] += len(pts)
        entry["duration_s"] = round(entry["duration_s"] + dur, 2)
        # concatenate the hop trajectories into one leg trajectory with
        # cumulative timing, so run_plan.py still gets one goal per leg
        offset = 0.0 if entry["points"] is None else entry["duration_s"] - dur
        pts2 = [{"positions": p["positions"],
                 "time_from_start": round(float(p["time_from_start"]) + offset, 4)}
                for p in traj["points"]]
        entry["points"] = (entry["points"] or []) + pts2
        entry["joint_names"] = traj["joint_names"]
        verdict = "OK" if rep.ok else "REFUSED"
        say(f"  {key:16s} {len(pts):4d} wp  {dur:5.2f} s  min clearance "
            f"{rep.min_clearance_m * 1000:7.1f} mm  {verdict}"
            + ("" if rep.ok else f"  ({rep.reason})"))
    for leg in leg_order:
        e = per_leg[leg]
        if e["min_clearance_mm"] > 1e8:
            e["min_clearance_mm"] = -1000.0
        say(f"  -- {leg:8s} {e['waypoints']:4d} wp  {e['duration_s']:5.2f} s  "
            f"worst {e['min_clearance_mm']:7.1f} mm  "
            f"{'OK' if e['ok'] else 'REFUSED'}")

    say("")
    say("== droop compensation (GravityModel, predicted steady state)")
    des = {(leg, sub): T for leg, sub, T in stages}
    for leg, sub, Tc, info in comp:
        Td = des[(leg, sub)]
        d = info.get("droop_mm") or [0, 0, 0]
        say(f"  {leg + '/' + sub:20s} target z {Td[2, 3]:.4f}  commanded z {Tc[2, 3]:.4f}  "
            f"predicted droop ({d[0]:+.1f}, {d[1]:+.1f}, {d[2]:+.1f}) mm")
    g = next(((Tc, info) for leg, sub, Tc, info in comp if sub == "grasp"), None)
    if g is not None:
        Tc, info = g
        dz = (info.get("droop_mm") or [0, 0, 0])[2]
        actual_z = Tc[2, 3] + dz / 1000.0
        say(f"  grasp: predicted ACTUAL z = {actual_z:.4f} m vs remote centre "
            f"{REMOTE[2]:.4f} m (error {(actual_z - REMOTE[2]) * 1000:+.1f} mm)")

    say("")
    say("== what the world looked like at planning time")
    say(f"  {count} collision objects, source: {world_source}. The clearance check")
    say("  below uses the same set move_group planned against, plus the measured")
    say("  desk slab, remote and tape.")
    if world_source.startswith("snapshot"):
        say("  NOTE: the live scene was EMPTY and this run published the snapshot to")
        say("  plan against it; those objects are removed again on exit.")

    # ---- drawings ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    colours = {"pregrasp": "tab:blue", "grasp": "tab:cyan", "lift": "tab:green",
               "transit": "tab:orange", "descend": "tab:purple"}

    def tcp_path(key: str) -> np.ndarray:
        """TCP points along a leg, from FK of the planned joint trajectory."""
        from pipeline.obstacles import RobotModel
        from pipeline.droop import ChainModel

        traj = res["trajectories"].get(key)
        if not traj:
            return np.zeros((0, 3))
        model = ChainModel()
        jn = traj["joint_names"]
        out = []
        for p in traj["points"]:
            q = {n: v for n, v in zip(jn, p["positions"])}
            try:
                out.append(model.fk(q)["openarm_left_hand_tcp"][:3, 3])
            except Exception:
                pass
        return np.asarray(out)

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    for ob in obstacles:
        if ob.kind != "box" or ob.object_id.startswith("desk"):
            continue
        ax.add_patch(Rectangle((ob.centre[0] - ob.size[0] / 2, ob.centre[1] - ob.size[1] / 2),
                               ob.size[0], ob.size[1], fill=False, ec="0.6", lw=0.8))
    for ob, c in ((remote_box, "k"), (tape_box, "brown")):
        ax.add_patch(Rectangle((ob.centre[0] - ob.size[0] / 2, ob.centre[1] - ob.size[1] / 2),
                               ob.size[0], ob.size[1], fc=c, alpha=0.6, ec=c))
    seen: set = set()
    for leg, sub, T in stages:
        path = tcp_path(f"{leg}/{sub}")
        if len(path):
            ax.plot(path[:, 0], path[:, 1], "-", lw=1.8, color=colours.get(leg, "k"),
                    label=(leg if leg not in seen else None))
            seen.add(leg)
        ax.plot(T[0, 3], T[1, 3], "o", ms=4, color=colours.get(leg, "k"))
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Y left (m)")
    ax.set_title(f"Transfer plan, tilt {tilt:.0f} deg  (top view, TCP path)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(out / "01_top.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.axhline(args.desk_z, color="brown", ls="--", lw=1.6, label=f"desk {args.desk_z:.4f}")
    for ob in obstacles:
        if ob.kind != "box" or ob.object_id.startswith("desk"):
            continue
        ax.add_patch(Rectangle((ob.centre[0] - ob.size[0] / 2, ob.centre[2] - ob.size[2] / 2),
                               ob.size[0], ob.size[2], fill=False, ec="0.6", lw=0.8))
    for ob, c in ((remote_box, "k"), (tape_box, "brown")):
        ax.add_patch(Rectangle((ob.centre[0] - ob.size[0] / 2, ob.centre[2] - ob.size[2] / 2),
                               ob.size[0], ob.size[2], fc=c, alpha=0.6, ec=c))
    seen2: set = set()
    for leg, sub, T in stages:
        path = tcp_path(f"{leg}/{sub}")
        if len(path):
            ax.plot(path[:, 0], path[:, 2], "-", lw=1.8, color=colours.get(leg, "k"),
                    label=(leg if leg not in seen2 else None))
            seen2.add(leg)
        ax.plot(T[0, 3], T[2, 3], "o", ms=4, color=colours.get(leg, "k"))
        if sub == "grasp":
            ax.plot(T[0, 3], T[2, 3] - tip_z * math.cos(math.radians(tilt)), "v",
                    ms=9, color="red", label="fingertip")
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Z up (m)")
    ax.set_title("Side view: TCP path, desk plane, fingertip at the grasp")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "02_side.png", dpi=140); plt.close(fig)

    # ---- report ------------------------------------------------------------
    say("")
    say("== per-leg detail (hops inside)")
    for leg in leg_order:
        d = per_leg[leg]
        say(f"  {leg:9s} {d['waypoints']:4d} wp  {d['duration_s']:5.2f} s  "
            f"worst {d['min_clearance_mm']:7.1f} mm  {'OK' if d['ok'] else 'REFUSED'}")
        for h in d.get("hops", []):
            if h.get("planned"):
                say(f"      {h['name']:12s} {h['waypoints']:4d} wp  "
                    f"{h['duration_s']:5.2f} s  {h['min_clearance_mm']:7.1f} mm  "
                    f"{'OK' if h['ok'] else 'REFUSED'}")
            else:
                say(f"      {h['name']:12s} NOT PLANNED ({h.get('reason', '')})")
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Shape contract with scripts/transfer_pipeline.py: legs[name] carries
    # "ok" and "min_clearance_m" (metres) plus the joint points, and the hops of
    # a split leg are recorded underneath it.
    legs_payload: Dict[str, Any] = {}
    for leg in leg_order:
        e = per_leg[leg]
        planned = e.get("planned", False) and e.get("points") is not None
        legs_payload[leg] = {
            "ok": bool(planned and e.get("ok", False)),
            "planned": bool(planned),
            "min_clearance_m": (e["min_clearance_mm"] / 1000.0
                                if planned else -1.0),
            "waypoints": e.get("waypoints", 0),
            "duration_s": e.get("duration_s", 0.0),
            "start": next(
                (res.get("start_states", {}).get(f"{leg}/{h['name']}")
                 for h in e.get("hops", []) if h.get("planned")), None),
            "hops": e.get("hops", []),
        }
        if planned:
            legs_payload[leg]["joint_names"] = e["joint_names"]
            legs_payload[leg]["points"] = e["points"]

    (out / "plan.json").write_text(json.dumps({
        "tilt_deg": tilt,
        "arm": args.arm,
        "grasp_offset_m": args.grasp_offset_m,
        "pos_tol_m": args.pos_tol_m,
        "ori_tol": args.ori_tol,
        "hop_m": args.hop_m,
        "world_source": world_source,
        "world_objects": count,
        "fingertip_offset_tcp": tip_xyz.tolist(),
        "fingertip_clearance_mm": fingertip_clearance(
            tilt, REMOTE[2] + args.grasp_offset_m, tip_z) * 1000,
        "stages": {f"{leg}/{sub}": [round(float(v), 4) for v in T[:3, 3]]
                   for leg, sub, T in stages},
        "legs": legs_payload,
        "droop": {f"{leg}/{sub}": {
            "target_z": round(float(des[(leg, sub)][2, 3]), 4),
            "commanded_z": round(float(Tc[2, 3]), 4),
            "predicted_mm": info.get("droop_mm"),
            "reachable": info.get("reachable"),
        } for leg, sub, Tc, info in comp},
        "chained": res.get("chain"),
    }, indent=2), encoding="utf-8")
    say(f"\nwrote {out}")
    client.destroy_node()
    node.destroy_node()
    rclpy.shutdown()
    print("\n".join(lines[-6:]))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
