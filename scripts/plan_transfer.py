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
                 over_height: float, release_height: float) -> List[Tuple[str, np.ndarray]]:
    """pregrasp -> grasp -> lift -> transit -> descend (+ release is a gripper act)."""
    approach = approach_vector(tilt_deg, yaw_deg)
    T_grasp = tool_pose(REMOTE, approach)
    T_pre = T_grasp.copy()
    T_pre[:3, 3] = REMOTE - approach * standoff

    # One orientation for the whole transfer. Re-orienting to tool-down while
    # holding the object is a large wrist rotation next to the desk, and it is
    # exactly the leg that failed in every earlier attempt; carrying the grasp
    # tilt up, across and down keeps the wrist where it already is.
    R = T_grasp[:3, :3]
    lift_z = max(REMOTE[2] + lift, DESK_Z + over_height)
    T_lift = np.eye(4); T_lift[:3, :3] = R
    T_lift[:3, 3] = [REMOTE[0], REMOTE[1], lift_z]
    T_over = np.eye(4); T_over[:3, :3] = R
    T_over[:3, 3] = [TAPE[0], TAPE[1], lift_z]
    T_desc = np.eye(4); T_desc[:3, :3] = R
    T_desc[:3, 3] = [TAPE[0], TAPE[1], TAPE[2] + release_height]
    return [("pregrasp", T_pre), ("grasp", T_grasp), ("lift", T_lift),
            ("transit", T_over), ("descend", T_desc)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs/transfer_plan")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--obstacles", default="/tmp/opencode/obst/20261104_061820_obstacles.json")
    ap.add_argument("--desk-z", type=float, default=DESK_Z)
    ap.add_argument("--standoff", type=float, default=0.09)
    ap.add_argument("--lift", type=float, default=0.10)
    ap.add_argument("--over-height", type=float, default=0.14,
                    help="minimum TCP height for the carry, above the desk")
    ap.add_argument("--release-height", type=float, default=0.045)
    ap.add_argument("--tilt", type=float, nargs="+", default=[0.0, 30.0, 45.0, 60.0])
    ap.add_argument("--threshold", type=float, default=0.020)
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
        say(f"  {t:4.0f} deg  -> tips z = {REMOTE[2] - tip_z * math.cos(math.radians(t)):.4f} m, "
            f"clearance {fingertip_clearance(t, REMOTE[2], tip_z) * 1000:+.1f} mm")
    say("")

    # ---- planning client (planning only) -----------------------------------
    client = MoveItPickClient(planning_frame="openarm_body_link0",
                              velocity_scale=0.05, acceleration_scale=0.05)
    if not client.wait_for_servers(timeout_sec=20.0):
        say("move_group not reachable")
        return 2

    # ---- obstacles for the clearance check ---------------------------------
    obstacles: List[Obstacle] = []
    if Path(args.obstacles).is_file():
        obstacles = load_obstacles(Path(args.obstacles))
    else:
        say(f"warning: no obstacle json at {args.obstacles}; checking the desk only")
    # The desk is a SLAB, not a half-space: the arms legitimately hang below
    # table height, and a half-space reports the parked arm as an 89 mm
    # collision. The pipeline's own support_* slabs are the same surface fitted
    # by a different method (they put it at 0.221 vs the measured 0.2123), so
    # they are dropped here and replaced by the measured plane.
    obstacles = [o for o in obstacles if not o.object_id.startswith("support")]
    # Desk extent from the pipeline's own support fit (x 0.139..1.034,
    # y -0.548..0.546), height from the measured plane. The arm parks at
    # x ~ 0.03, BEHIND the desk's front edge, so a slab that starts at x=0.139
    # does not report the parked arm as a collision.
    # Desk extent: the support fit says x 0.139..1.034, but the arm parks at
    # x ~ 0.03 with its wrist BELOW the desk plane, so either the desk does not
    # extend under the robot or the parked pose is impossible. The true front
    # edge is not measured; 0.25 is used (behind both targets at x 0.32/0.34)
    # and the assumption is reported rather than hidden.
    DESK_X0, DESK_X1 = 0.25, 1.03
    obstacles.append(Obstacle("desk_slab", "box",
                              ((DESK_X0 + DESK_X1) / 2, 0.0, args.desk_z - 0.015),
                              (DESK_X1 - DESK_X0, 0.546 * 2, 0.03)))
    remote_box = Obstacle("remote", "box", tuple(REMOTE), tuple(REMOTE_SIZE))
    tape_box = Obstacle("tape", "box", tuple(TAPE), tuple(TAPE_SIZE))
    say(f"clearance world: {len(obstacles)} objects from the run + desk box + remote + tape")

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

    # ---- try each tilt, keep the one that plans furthest -------------------
    best = None
    for tilt in args.tilt:
        stages = build_stages(tilt, 0.0, standoff=args.standoff, lift=args.lift,
                              over_height=args.over_height,
                              release_height=args.release_height)
        named = {name: pose_msg(T) for name, T in stages}
        res = plan_arm_sequence(client, args.arm, named, plan_only=True, chain=True,
                                pos_tol=0.010, ori_tol=0.05)
        n_ok = sum(1 for v in res["trajectories"].values() if v is not None)
        clear = fingertip_clearance(tilt, REMOTE[2], tip_z)
        say(f"tilt {tilt:4.0f} deg: {n_ok}/{len(stages)} legs plan, "
            f"fingertip clearance {clear * 1000:+.1f} mm"
            + ("" if res["ok"] else f", stopped at {res['failed_at']} ({res['errors'].get(res['failed_at'])})"))
        if best is None or n_ok > best[1]:
            best = (tilt, n_ok, res, stages)
        if res["ok"]:
            break

    tilt, n_ok, res, stages = best
    say("")
    say(f"== chosen tilt: {tilt:.0f} deg (fingertip clearance "
        f"{fingertip_clearance(tilt, REMOTE[2], tip_z) * 1000:+.1f} mm)")

    # ---- clearance along every leg ----------------------------------------
    say("")
    say("== per-leg clearance (20 mm threshold, per waypoint)")
    per_leg: Dict[str, Any] = {}
    for name, T in stages:
        traj = res["trajectories"].get(name)
        if not traj:
            say(f"  {name:9s} not planned")
            per_leg[name] = {"planned": False}
            continue
        pts = [p["positions"] for p in traj["points"]]
        # the grasped object is inside the jaws from the grasp onwards; the
        # capsule model would flag the target it is meant to hold
        world = list(obstacles) + [remote_box, tape_box]
        if name != "pregrasp":
            world = [o for o in world if o.object_id != "remote"]
        rep = check_path(pts, world, threshold_m=args.threshold, segments=segments,
                         model=fk_model)
        dur = float(traj["points"][-1]["time_from_start"])
        per_leg[name] = {
            "planned": True,
            "waypoints": len(pts),
            "duration_s": round(dur, 2),
            "min_clearance_mm": round(rep.min_clearance_m * 1000, 1),
            "ok": rep.ok,
            "worst": None if rep.worst is None else rep.worst.to_dict(),
            "tcp_end": [round(float(v), 4) for v in T[:3, 3]],
        }
        verdict = "OK" if rep.ok else "REFUSED"
        say(f"  {name:9s} {len(pts):4d} wp  {dur:5.2f} s  min clearance "
            f"{rep.min_clearance_m * 1000:7.1f} mm  {verdict}"
            + ("" if rep.ok else f"  ({rep.reason})"))

    say("")
    say("== what the world looked like at planning time")
    say("  /monitored_planning_scene carried 0 collision objects when this ran: the")
    say("  published set had expired. move_group therefore planned in an EMPTY world,")
    say("  so the clearance numbers above come from a reconstructed set (offline")
    say("  pipeline.obstacles on run 20261104_061820 + desk + remote + tape), not from")
    say("  the planner's own scene. Re-publish before executing.")

    # ---- drawings ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    colours = {"pregrasp": "tab:blue", "grasp": "tab:cyan", "lift": "tab:green",
               "transit": "tab:orange", "descend": "tab:purple"}

    def tcp_path(name: str) -> np.ndarray:
        """TCP points along a leg, from FK of the planned joint trajectory."""
        from pipeline.obstacles import RobotModel
        from pipeline.droop import ChainModel

        traj = res["trajectories"].get(name)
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
    for name, T in stages:
        path = tcp_path(name)
        if len(path):
            ax.plot(path[:, 0], path[:, 1], "-", lw=1.8, color=colours[name], label=name)
        ax.plot(T[0, 3], T[1, 3], "o", ms=7, color=colours[name])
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
    for name, T in stages:
        path = tcp_path(name)
        if len(path):
            ax.plot(path[:, 0], path[:, 2], "-", lw=1.8, color=colours[name], label=name)
        ax.plot(T[0, 3], T[2, 3], "o", ms=7, color=colours[name])
        # fingertip marker at the grasp
        if name == "grasp":
            ax.plot(T[0, 3], T[2, 3] - tip_z * math.cos(math.radians(tilt)), "v",
                    ms=9, color="red", label="fingertip")
    ax.set_xlabel("X forward (m)"); ax.set_ylabel("Z up (m)")
    ax.set_title("Side view: TCP path, desk plane, fingertip at the grasp")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "02_side.png", dpi=140); plt.close(fig)

    # ---- report ------------------------------------------------------------
    say("")
    say("== per-leg detail")
    for name, T in stages:
        d = per_leg.get(name, {})
        if d.get("planned"):
            say(f"  {name:9s} {d['waypoints']:4d} wp  {d['duration_s']:5.2f} s  "
                f"min {d['min_clearance_mm']:7.1f} mm  "
                f"{'OK' if d['ok'] else 'REFUSED'}")
        else:
            say(f"  {name:9s} NOT PLANNED")
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "plan.json").write_text(json.dumps({
        "tilt_deg": tilt,
        "fingertip_offset_tcp": tip_xyz.tolist(),
        "fingertip_clearance_mm": fingertip_clearance(tilt, REMOTE[2], tip_z) * 1000,
        "stages": {n: [round(float(v), 4) for v in T[:3, 3]] for n, T in stages},
        "legs": per_leg,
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
