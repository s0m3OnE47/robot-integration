"""Box push (dry run): plan the closed-hand push of a box's near wall away from an object.

The contact family is fixed by the 2026-11-27 dry-run analysis: the +X pad end, lean +40 deg, side
lean +40 deg, a 20 mm contact gap, contact 25.5 mm over the table. The legs are home -> high -> descend
-> push -> lift -> home, each a droop-compensated joint path, collision-checked with the closed fingers
and guarded. The hand/arm must stay >= 5 mm from the box's walls and flaps (the agreed push clearance;
the fingertips alone touch the wall, by design). Nothing moves.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .nudge import (CLOSED_FINGER_Q, CLOSED_SPREAD_Y, CONTACT_GAP_M, HOVER_M, PUSH_SPEED_MPS,
                    _cart_line, _dense, face_point, push_tool)
from .table_guard import arm_points, check_joint_limits, check_trajectory

PUSH_LEAN_DEG = 40.0
PUSH_SIDE_DEG = 40.0
PUSH_GAP_M = 0.030
PUSH_CLEAR_M = 0.005


@dataclass
class BoxPushPlan:
    ok: bool
    reason: str = ""
    code: str = ""
    contact_xyz: Optional[np.ndarray] = None
    tcp_start: Optional[np.ndarray] = None
    legs: Dict[str, Any] = field(default_factory=dict)
    checks: Dict[str, Any] = field(default_factory=dict)
    plan_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        r = lambda a: None if a is None else [round(float(v), 4) for v in np.asarray(a).reshape(-1)]  # noqa: E731
        return {"ok": self.ok, "code": self.code, "reason": self.reason,
                "contact_xyz": r(self.contact_xyz), "tcp_start": r(self.tcp_start),
                "legs": {k: {"points": int(len(v.q)), "dt": v.dt,
                             "guard": v.guard, "clearance_mm": v.guard.get("min_clearance_mm")}
                         for k, v in self.legs.items()},
                "checks": self.checks, "plan_ms": round(self.plan_ms, 1)}


def _settled(gm: Any, qs: np.ndarray) -> np.ndarray:
    return np.stack([q - gm.predict(q).dq for q in np.asarray(qs)])


def _resting(gm: Any, qs: np.ndarray) -> np.ndarray:
    """The settled arm as joint values for cuRobo, which knows only the URDF."""
    return np.stack([gm.resting_links(q) for q in np.asarray(qs)])


def plan_box_push(reach: Any, gm: Any, scene: Any, box: Any, pts: np.ndarray, box_cloud: np.ndarray,
                  q_home: np.ndarray, *, zone: Any, table_z: float, joint_names: Sequence[str],
                  push_m: float = 0.035, contact_x: float = 0.30, contact_z: float = 0.276,
                  contact_gap_m: float = PUSH_GAP_M, lean: float = PUSH_LEAN_DEG,
                  side: float = PUSH_SIDE_DEG, mode: str = "near", log: Any = print) -> BoxPushPlan:
    """Plan the push of the box's +y wall in -y. ``box`` is a place_box.BoxGeometry."""
    import time

    from .curobo_pick import Leg
    from .nudge import PUSH_TIP_CLEAR_M

    t0 = time.perf_counter()
    plan = BoxPushPlan(ok=False)
    # the wall face at the contact height, in the box frame (yaw only). "near": the +y outer face,
    # hand at +y. "inside": the far wall's inner face, hand inside the open box (the flaps are outside).
    yaw = float(box.yaw_rad)
    dirv = np.array([math.cos(yaw), math.sin(yaw)])
    normal = np.array([-math.sin(yaw), math.cos(yaw)])
    cxy = np.array([box.centre_xyz[0], box.centre_xyz[1]])
    if mode == "inside":
        base = cxy - normal * (box.inner_w_m / 2)
    else:
        base = cxy + normal * (box.inner_w_m / 2 + box.wall_m)
    contact = np.array([*(base + dirv * ((contact_x - base[0]) / dirv[0])), contact_z])
    n = np.array([0.0, -1.0])
    n3 = np.array([0.0, -1.0, 0.0])
    R0 = push_tool(n, lean, (0, 0, 0), "+X", side)[:3, :3]
    start_face = contact - n3 * contact_gap_m
    tcp = start_face - R0 @ face_point("+X")
    T_start = push_tool(n, lean, tcp, "+X", side)
    T_end = T_start.copy(); T_end[:3, 3] += n3 * (contact_gap_m + push_m)
    T_lift = T_end.copy(); T_lift[2, 3] += HOVER_M
    if mode == "inside":
        T_pre = T_start.copy(); T_pre[2, 3] += 0.120                      # straight above, inside the opening
        T_mid = T_pre.copy()
    else:
        T_pre = T_start.copy(); T_pre[1, 3] += 0.100; T_pre[2, 3] += 0.024   # out in +y, 24 mm up
        T_mid = T_start.copy(); T_mid[2, 3] += 0.024                      # above the start
    plan.contact_xyz, plan.tcp_start = contact, T_start[:3, 3]
    plan.checks.update(face="+X", lean=lean, side=side, gap_m=contact_gap_m, push_m=push_m, mode=mode,
                       contact_xyz=[round(float(v), 4) for v in contact],
                       tcp_start=[round(float(v), 4) for v in T_start[:3, 3]],
                       tcp_end=[round(float(v), 4) for v in T_end[:3, 3]])
    out = [f"{nm} {zone.reject_reason(T[:3, 3])}" for nm, T in
           (("pre", T_pre), ("mid", T_mid), ("start", T_start), ("end", T_end), ("lift", T_lift))
           if not zone.contains(T[:3, 3])]
    if out:
        plan.code, plan.reason = "outside_workspace", f"outside {getattr(zone, 'name', 'workspace')}: {out}"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan

    def comp(T: np.ndarray, q0: Optional[np.ndarray] = None):
        q, info = gm.compensate(T, q0=q0, orient=True, continuity=q0 is not None)
        if q is None and q0 is not None:
            q, info = gm.compensate(T, orient=True)
        return q, info

    q_start, i_s = comp(T_start)
    q_end = q_lift = q_pre = q_mid = None
    if q_start is not None:
        q_pre, _ = comp(T_pre, q_start)
        q_mid, _ = comp(T_mid, q_start)
        q_end, _ = comp(T_end, q_start)
    if q_end is not None:
        q_lift, _ = comp(T_lift, q_end)
    plan.checks["compensation"] = {
        "start": None if q_start is None else i_s.get("residual_mm"),
        "end": None if q_end is None else "ok", "lift": None if q_lift is None else "ok"}
    if any(q is None for q in (q_start, q_pre, q_mid, q_end, q_lift)):
        plan.code, plan.reason = "unreachable", "a waypoint has no droop-compensated IK"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan

    # worlds. approach/descend: the box is where it lies; the push/lift: the box moves with the hand, so
    # it is out of the world and only the remote + table remain (the hand-box relative pose is constant).
    box_ex = box_cloud
    from .near_points import within

    def set_world(with_box: bool, shifted: bool = False) -> None:
        P = pts
        if shifted:
            # the box's points at the pushed pose (only used when the box is in the world after the push)
            P = np.vstack([pts[~within(box_ex, pts, 0.005)], box_ex + np.array([0.0, -push_m, 0.0])])
        # the 2 cm flap voxels are noisy outside the box; the measured point cloud already has the
        # flap, so only the exact wall/floor solids are added here.
        cub = [c for c in (box.curobo_cuboids() if with_box else [])
               if not str(c.get("name", "")).startswith("box_flap")]
        if with_box and shifted:
            cub = [{**c, "pose": [c["pose"][0], c["pose"][1] - push_m, *c["pose"][2:]]} for c in cub]
        if not with_box:
            P = pts[~within(box_ex, pts, 0.004)]
        reach.set_world(table_top_z=table_z, points_body=P, extra_cuboids=cub, solvers=("checker", "place"),
                        voxel=0.01)

    def coll(qs: np.ndarray) -> tuple:
        sd, cd = reach.collide(_resting(gm, qs), finger_q=CLOSED_FINGER_Q)
        per = np.maximum(sd, cd)
        return bool(np.all(per <= 0.0)), float(np.max(per)), per, float(np.max(sd)), float(np.max(cd))

    def box_clear(qs: np.ndarray) -> float:
        """Min hand/arm clearance to the box's walls and flaps (the fingertips are excluded: they push)."""
        fits = [arm_points(gm.model, None, CLOSED_SPREAD_Y, frames)
                for frames in gm.model.fk_fits(_settled(gm, qs)[0]).values()]
        best = float("inf")
        for s in box.solids() + [__import__("pipeline.place_box", fromlist=["OrientedBox"]).OrientedBox(
                str(c.get("name")), tuple(c["pose"][:3]), tuple(c["dims"]),
                2 * math.atan2(c["pose"][6], c["pose"][3]))
                for c in (box.collision_cuboids or []) if str(c.get("name", "")).startswith("box_flap")]:
            for P, rad, cats, _lab in fits:                                # the worst fit of the correction counts
                keep = np.array([c != "tip" for c in cats])
                best = min(best, float(np.min(s.sdf(P[keep]) - rad[keep])))
        return best

    legs_q: Dict[str, np.ndarray] = {}
    # A straight vertical descent from 100 mm up threads the box's outward flap (the hand passes it at
    # z~0.34, y~0.09). Plan the free-space approach straight to the clear contact pose instead; the
    # push itself stays a straight, slow line.
    def free_leg(a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
        res = reach.plan_cspace(a, b) if hasattr(reach, "plan_cspace") else {"success": False}
        if res.get("success") and res.get("traj"):
            qp = np.asarray(res["traj"]["q"], dtype=np.float64)
            out = [qp[0]]
            for k in range(1, len(qp)):
                out += list(_dense(qp[k - 1], qp[k])[1:])
            return np.asarray(out)
        return None

    set_world(True, False)
    pre = free_leg(np.asarray(q_home), q_pre)
    if pre is None:
        plan.code, plan.reason = "unreachable", "no free-space move from home to the pre-contact pose"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    if mode == "inside":
        lin = np.asarray([q_pre])
        drop = _cart_line(gm, T_pre, T_start, q_pre, 0.005)
    else:
        lin = _cart_line(gm, T_pre, T_mid, q_pre, 0.02)
        drop = _cart_line(gm, T_mid, T_start, q_mid, 0.005)
    if lin is None or drop is None:
        plan.code, plan.reason = "unreachable", "the in/drop segments have no compensable IK"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    appr = pre
    push = _cart_line(gm, T_start, T_end, q_start, 0.005)
    lift = _cart_line(gm, T_end, T_lift, q_end, 0.02)
    if push is None or lift is None:
        plan.code, plan.reason = "unreachable", "the push or lift has no compensable IK along it"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    legs_q["boxpush_approach"] = appr
    legs_q["boxpush_in"] = lin
    legs_q["boxpush_descend"] = drop
    legs_q["boxpush_push"] = push
    legs_q["boxpush_lift"] = lift
    set_world(False, False)
    home_q = free_leg(lift[-1], np.asarray(q_home))
    if home_q is None:
        plan.code, plan.reason = "unreachable", "no free-space return home from the lift"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    legs_q["boxpush_home"] = home_q

    # checks per leg: closed-finger collision; the guard on the settled path; box clearance for the
    # approach/descend (hand/arm >= 5 mm; the tips are 20 mm short of the wall).
    world_of = {"boxpush_approach": (True, False), "boxpush_in": (True, False),
                "boxpush_descend": (True, False), "boxpush_push": (False, False),
                "boxpush_lift": (False, False), "boxpush_home": (False, False)}
    for name, qs in legs_q.items():
        with_box, shifted = world_of[name]
        set_world(with_box, shifted)
        ok, pen, per, sdmax, cdmax = coll(qs)
        j = int(np.argmax(per))
        plan.checks[name] = {"collision_free": ok, "penetration_mm": round(pen * 1e3, 2),
                             "scene_pen_mm": round(sdmax * 1e3, 2), "self_pen_mm": round(cdmax * 1e3, 2),
                             "worst_index": j, "points": int(len(qs)),
                             "worst_tcp": [round(float(v), 4) for v in gm.model.tcp_pose(_settled(gm, qs)[j])[:3, 3]]}
        if not ok:
            # which world is it: the box points, the rest (remote/table), or the exact wall cuboids
            qj = _resting(gm, qs[j:j + 1])
            diag = {}
            for label, P_, cub_ in (
                    ("table_points", pts[np.abs(pts[:, 2] - table_z) < 0.008], []),
                    ("remote_points", pts[(np.abs(pts[:, 0] - 0.352) < 0.06) & (np.abs(pts[:, 1] - 0.145) < 0.05)], []),
                    ("box_points", box_cloud, []),
                    ("rest_points", pts[~within(box_cloud, pts, 0.004)], []),
                    ("wall_cuboids", None, [c for c in box.curobo_cuboids()
                                            if not str(c.get("name", "")).startswith("box_flap")])):
                reach.set_world(table_top_z=table_z, points_body=P_, extra_cuboids=cub_,
                                solvers=("checker", "place"), voxel=0.01)
                sd_, cd_ = reach.collide(qj, finger_q=CLOSED_FINGER_Q)
                diag[label] = round(float(max(np.max(sd_), np.max(cd_))) * 1e3, 1)
            plan.checks[name]["diagnostic_pen_mm"] = diag
            plan.code, plan.reason = "collision", f"{name}: cuRobo penetration {pen * 1e3:+.1f} mm"
            plan.plan_ms = (time.perf_counter() - t0) * 1e3
            return plan
        rep = check_trajectory(scene, gm.model, qs, gravity=gm, name=name, finger_spread_y=CLOSED_SPREAD_Y)
        plan.checks[name].update(guard_ok=bool(rep.ok), guard_clearance_mm=round(float(rep.min_clearance_m) * 1e3, 1),
                                 guard_required_mm=round(float(rep.required_m) * 1e3, 1),
                                 worst=f"{rep.worst_point} vs {rep.worst_box}")
        if not rep.ok:
            plan.code, plan.reason = "guard", f"{name}: {rep.reason}"
            plan.plan_ms = (time.perf_counter() - t0) * 1e3
            return plan
        if name in ("boxpush_approach", "boxpush_in", "boxpush_descend"):
            clr = box_clear(qs)
            plan.checks[name]["box_clearance_mm"] = round(clr * 1e3, 1)
            if clr < PUSH_CLEAR_M:
                plan.code, plan.reason = "box_clearance", f"{name}: hand/arm {clr * 1e3:.1f} mm from the box"
                plan.plan_ms = (time.perf_counter() - t0) * 1e3
                return plan
        plan.legs[name] = Leg(name, list(joint_names), np.asarray(qs, dtype=np.float64), 0.05)
    # the push's straightness and speed
    P = _settled(gm, legs_q["boxpush_push"])
    line0, line1 = T_start[:3, 3], T_end[:3, 3]
    u = (line1 - line0) / max(1e-9, float(np.linalg.norm(line1 - line0)))
    dev = 0.0
    for q in P:
        p = gm.model.tcp_pose(q)[:3, 3]
        v = p - line0
        dev = max(dev, float(np.linalg.norm(v - (v @ u) * u)))
    plan.checks["push_line_dev_mm"] = round(dev * 1e3, 1)
    plan.checks["push_speed_mps"] = PUSH_SPEED_MPS
    if dev > 0.003:
        plan.code, plan.reason = "not_straight", f"push settled TCP {dev * 1e3:.1f} mm off the line"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    plan.ok = True
    plan.reason = f"push {push_m * 1e3:.0f} mm: {len(legs_q)} legs, collision-free and guarded"
    plan.plan_ms = (time.perf_counter() - t0) * 1e3
    return plan


__all__ = ["BoxPushPlan", "plan_box_push", "PUSH_CLEAR_M", "PUSH_GAP_M"]
