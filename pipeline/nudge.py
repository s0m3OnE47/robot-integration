"""Nudge: push a lying object a few centimetres with the closed gripper before grasping it.

Used when an object lies too close to something else to be grasped (2026-11-27: the remote 1.4-5 cm
from the box's near wall; every grasp put the hand into the wall). The fingertips of the CLOSED gripper
push the object's near long side, straight away from the obstacle, at about mid-height of the object,
the pad bottoms at the fingertip clearance over the table. Nothing else may touch the object or any
other thing. The motion is: approach high -> hover over the contact start -> descend -> push -> lift.

Geometry (this module): the push direction (the object's short axis, pointing away from the obstacle),
the TCP poses of the four waypoints, the contact point, and the predicted object pose after the push
(quasi-static: the object slides the push distance along the push direction without turning, because the
contact line is centred on its long side; friction and slip are NOT modelled, which is why the trial must
re-perceive the object after a real push before it grasps).

Tool frame (as ``place_box.top_down``): tool X along the push, tool Y along the object's length (the two
closed fingers side by side along the object), tool Z down. The tool is pitched about tool Y so the hand
leans back over the object and the fingertips reach down on the obstacle side; the fingertip's +X face
does the pushing.

Simulation (dry run): :func:`simulate_pushed_capture` writes a copy of a capture with the object's pixels
moved by the predicted displacement (its body-frame points re-projected, z-buffered; the uncovered pixels
get the table plane). Every record built on it is labelled ``nudge simulated``.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PUSH_DISTANCE_M = 0.050          # object travel; enough to free the 20 mm palm clearance here (see plan_push)
CONTACT_GAP_M = 0.010            # the push starts this far short of the object
HOVER_M = 0.060                  # hover/lift height above the contact start and end
PUSH_SPEED_MPS = 0.010           # TCP speed along the push (planned leg timing; the executor only slows it)
PUSH_TIP_CLEAR_M = 0.007        # pad bottom over the table along the push: the guard's 4 mm + 3 mm for droop and path sag


def _Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


@dataclass
class ObjectFootprint:
    centre: np.ndarray        # xy
    axis: np.ndarray          # unit xy, length direction
    length: float
    width: float
    top_z: float
    yaw: float

    @classmethod
    def from_points(cls, body: np.ndarray) -> "ObjectFootprint":
        P = np.asarray(body, dtype=np.float64).reshape(-1, 3)
        c = np.median(P[:, :2], axis=0)
        w, v = np.linalg.eigh(np.cov((P[:, :2] - c).T))
        ax = v[:, int(np.argmax(w))]
        u, s = (P[:, :2] - c) @ ax, (P[:, :2] - c) @ np.array([-ax[1], ax[0]])
        lo, hi = np.percentile(u, 2), np.percentile(u, 98)
        slo, shi = np.percentile(s, 2), np.percentile(s, 98)
        mid = c + ax * (lo + hi) / 2 + np.array([-ax[1], ax[0]]) * (slo + shi) / 2
        return cls(mid, ax, float(hi - lo), float(shi - slo), float(np.percentile(P[:, 2], 95)),
                   math.atan2(ax[1], ax[0]))


@dataclass
class PushGeometry:
    direction: np.ndarray            # unit xy
    distance_m: float
    contact_xy: np.ndarray           # where the fingertip meets the object (start of contact)
    contact_z: float
    T_hover: np.ndarray
    T_start: np.ndarray
    T_end: np.ndarray
    T_lift: np.ndarray
    pitch_deg: float
    predicted_centre: np.ndarray     # object centre xy after the push
    predicted_yaw: float
    obstacle_gap_before_m: float     # object edge to the obstacle's nearest point, before / after (xy)
    obstacle_gap_after_m: float
    notes: List[str] = field(default_factory=list)
    face: str = "+X"
    side_lean_deg: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        r = lambda a: [round(float(v), 4) for v in np.asarray(a).reshape(-1)]  # noqa: E731
        return {"direction_xy": r(self.direction), "distance_m": round(self.distance_m, 4),
                "contact_xy": r(self.contact_xy), "contact_z": round(self.contact_z, 4),
                "hover_tcp": r(self.T_hover[:3, 3]), "start_tcp": r(self.T_start[:3, 3]),
                "end_tcp": r(self.T_end[:3, 3]), "lift_tcp": r(self.T_lift[:3, 3]),
                "face": self.face, "lean_deg": round(self.pitch_deg, 1), "side_lean_deg": round(self.side_lean_deg, 1),
                "predicted_centre_xy": r(self.predicted_centre),
                "predicted_yaw_deg": round(math.degrees(self.predicted_yaw), 1),
                "obstacle_gap_before_mm": round(self.obstacle_gap_before_m * 1e3, 1),
                "obstacle_gap_after_mm": round(self.obstacle_gap_after_m * 1e3, 1), "notes": self.notes}


FACES = {"+X": np.array([1.0, 0.0, 0.0]), "-X": np.array([-1.0, 0.0, 0.0]),
         "+Y": np.array([0.0, 1.0, 0.0]), "-Y": np.array([0.0, -1.0, 0.0])}
# the closed fingertips' outer faces at the pad bottom (finger collision mesh, lowest 12 mm, 2026-11-27):
# pad ends at tool X +-12 mm, the two closed fingers' outer faces at tool Y +-7.8 mm
FACE_REACH = {"+X": 0.012, "-X": 0.012, "+Y": 0.0078, "-Y": 0.0078}
PAD_BOTTOM_Z = 0.0055            # finger mesh bottom along tool Z (table_guard.FINGERTIP_Z)


def push_tool(direction: np.ndarray, lean_deg: float, tcp_xyz: Sequence[float], face: str = "+X",
              side_lean_deg: float = 0.0) -> np.ndarray:
    """Tool Z down, the fingertip ``face`` pointing along ``direction``; leaned ``lean_deg`` about the
    horizontal tool axis across the push, and ``side_lean_deg`` about the one along it."""
    from .drop_place import tilted_tool

    a = math.atan2(float(direction[1]), float(direction[0]))
    yaw = {"+X": a, "-X": a + math.pi, "+Y": a + math.pi / 2, "-Y": a - math.pi / 2}[face]
    if face in ("+X", "-X"):
        return tilted_tool(tcp_xyz, yaw, math.radians(side_lean_deg), math.radians(lean_deg))
    return tilted_tool(tcp_xyz, yaw, math.radians(lean_deg), math.radians(side_lean_deg))


def face_point(face: str) -> np.ndarray:
    return FACES[face] * FACE_REACH[face] + np.array([0.0, 0.0, PAD_BOTTOM_Z])


def plan_push(obj: ObjectFootprint, obstacle_pts_xy: np.ndarray, table_z: float, *, lean_deg: float,
              face: str = "+X", distance_m: float = PUSH_DISTANCE_M, tip_clear_m: float = PUSH_TIP_CLEAR_M,
              object_height_m: Optional[float] = None, side_lean_deg: float = 0.0) -> PushGeometry:
    """Waypoints of a push of ``obj`` straight away from the nearest obstacle points.

    The direction is the object's short axis, signed away from the obstacle alongside it. The hand leans
    back over the object by ``lean_deg`` (the sign is chosen so); the TCP height puts the lowest pad point
    ``tip_clear_m`` + the pad radius over the table (the guard's fingertip clearance), so the pushing
    face meets the object low on its side."""
    ax = obj.axis / np.linalg.norm(obj.axis)
    short = np.array([-ax[1], ax[0]])
    O = np.asarray(obstacle_pts_xy, dtype=np.float64).reshape(-1, 2)
    d = O - obj.centre
    along = (np.abs(d @ ax) <= obj.length / 2 + 0.03) if len(O) else np.zeros(0, bool)
    side = float(np.sign(np.median(d[along] @ short))) if along.any() else 1.0
    n = -side * short                                   # away from the obstacle
    gap_before = float(np.min(np.abs(d[along] @ short)) - obj.width / 2) if along.any() else float("inf")
    n3 = np.array([n[0], n[1], 0.0])
    lean, side = float(lean_deg), float(side_lean_deg)
    T0 = push_tool(n, lean, (0.0, 0.0, 0.0), face, side)
    if abs(lean) > 1e-9 and float(T0[:3, 2] @ n3) > 0:    # tool Z (hand -> tips) must point back, -n
        lean = -lean
        T0 = push_tool(n, lean, (0.0, 0.0, 0.0), face, side)
    # lowest pad point: the four bottom corners of the closed pads (+-12 mm along X, +-7.8 mm along Y)
    corners = [T0[:3, :3] @ np.array([sx * 0.012, sy * 0.0078, PAD_BOTTOM_Z]) for sx in (-1, 1) for sy in (-1, 1)]
    pad_low = min(c[2] for c in corners) - 0.003      # pad radius (table_guard.TIP_RADIUS)
    tcp_z = table_z + tip_clear_m - pad_low
    front = T0[:3, :3] @ face_point(face)
    edge = obj.centre - n * (obj.width / 2)

    def tcp_for(corner_xy: np.ndarray) -> np.ndarray:
        return np.array([corner_xy[0] - front[0], corner_xy[1] - front[1], tcp_z])

    T_start = push_tool(n, lean, tcp_for(edge - n * CONTACT_GAP_M), face, side)
    T_end = push_tool(n, lean, tcp_for(edge + n * distance_m), face, side)
    T_hover, T_lift = T_start.copy(), T_end.copy()
    T_hover[2, 3] += HOVER_M
    T_lift[2, 3] += HOVER_M
    contact_z = float(tcp_z + front[2])
    h = obj.top_z - table_z if object_height_m is None else object_height_m
    notes = [f"face {face}, lean {lean:+.0f} deg, side lean {side:+.0f} deg; pushing face bottom {(contact_z - table_z) * 1e3:.1f} mm over the "
             f"table (object {h * 1e3:.1f} mm tall)"]
    return PushGeometry(n, float(distance_m), edge, contact_z, T_hover, T_start, T_end, T_lift, lean,
                        obj.centre + n * distance_m, obj.yaw, gap_before, gap_before + float(distance_m), notes,
                        face=face, side_lean_deg=side)


def swept_box(obj: ObjectFootprint, push: PushGeometry, table_z: float, height: float) -> Any:
    """The object's footprint swept along the push, as an oriented box (for the 'only the object' check)."""
    from .place_box import OrientedBox

    c0 = obj.centre
    c1 = push.predicted_centre
    cx, cy = (c0 + c1) / 2
    return OrientedBox("nudge_swept_object", (float(cx), float(cy), table_z + height / 2),
                       (obj.length, obj.width + push.distance_m, height), obj.yaw)


# --------------------------------------------------------------------------- dry-run simulation
def simulate_pushed_capture(run_dir: Path, seg_id: int, delta_xy: Sequence[float], table_z: float,
                            out_dir: Path, T_body_cam: Optional[np.ndarray] = None) -> Path:
    """A copy of ``run_dir`` with segment ``seg_id`` moved by ``delta_xy`` (body frame), for planning only.

    The object's points are shifted and re-projected (nearest wins); its old pixels become the table
    plane at ``table_z`` unless the shifted object covers them. ``meta.json`` says ``nudge_simulated``."""
    from . import calib as calib_mod
    from .grasp_sampler import mask_points
    from .obstacles import load_T_body_cam

    run_dir, out_dir = Path(run_dir), Path(out_dir)
    depth, params = calib_mod.load_capture_depth(run_dir)
    K = calib_mod.get_rectified_K(params)
    T = load_T_body_cam(None) if T_body_cam is None else np.asarray(T_body_cam)
    seg = np.load(run_dir / "sam2" / "segmap.npy")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(run_dir, out_dir, ignore=shutil.ignore_patterns("ffs", "sam31", "scene.npz"))
    m = seg == int(seg_id)
    body, _cam, uv = mask_points(depth, m, K, T, stride=1)
    H, W = depth.shape
    Tcb = np.linalg.inv(T)
    # uncovered pixels: ray / table-plane intersection
    ys, xs = np.nonzero(m)
    rays = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones(len(xs))], 1)
    o = T[:3, 3]
    dirs = rays @ T[:3, :3].T
    t = (table_z - o[2]) / dirs[:, 2]
    d2 = depth.copy()
    seg2 = seg.copy()
    d2[ys, xs] = t                                      # camera z = t for unit-z rays
    seg2[ys, xs] = 0
    moved = body + np.array([float(delta_xy[0]), float(delta_xy[1]), 0.0])
    pc = moved @ Tcb[:3, :3].T + Tcb[:3, 3]
    u = np.round(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (pc[:, 2] > 0)
    order = np.argsort(-pc[ok, 2])                      # far first, near overwrites
    uu, vv, zz = u[ok][order], v[ok][order], pc[ok, 2][order]
    for du in (0, 1):                                   # splat 2x2: shifted points leave no holes
        for dv in (0, 1):
            a, b = np.clip(vv + dv, 0, H - 1), np.clip(uu + du, 0, W - 1)
            closer = zz <= d2[a, b] + 1e-6
            d2[a[closer], b[closer]] = zz[closer]
            seg2[a[closer], b[closer]] = int(seg_id)
    np.save(out_dir / "depth.npy", d2.astype(np.float32))
    (out_dir / "sam2").mkdir(exist_ok=True)
    np.save(out_dir / "sam2" / "segmap.npy", seg2)
    meta_p = out_dir / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta.update(nudge_simulated=True, nudge_source=run_dir.name, nudge_delta_xy=[float(v) for v in delta_xy])
    meta_p.write_text(json.dumps(meta, indent=1))
    return out_dir


__all__ = ["ObjectFootprint", "PushGeometry", "plan_push", "push_tool", "face_point", "FACES", "swept_box",
           "simulate_pushed_capture", "PUSH_DISTANCE_M", "CONTACT_GAP_M", "HOVER_M", "PUSH_SPEED_MPS"]


# --------------------------------------------------------------------------- planning
CLOSED_FINGER_Q = 0.002          # finger joint when closed (autonomy.FINGER_ZERO_M): the pushing hand
SWEPT_CLEAR_M = 0.010            # hand/arm (not the fingertips) vs the object's swept volume
STRAIGHT_TOL_M = 0.003           # settled TCP deviation from the push line (lateral)
LEAN_DEG = (0, 10, 20, 30, 40)
# (up, out) m: high first, so the descent to the start is a straight drop the guard's ramp allows
HOVER_VARIANTS = ((0.10, 0.0), (0.10, 0.04), (0.10, 0.08), (0.15, 0.05), (0.15, 0.10), (0.06, 0.03), (0.06, 0.06),
                  (0.15, 0.0), (0.06, 0.0))
CLOSED_SPREAD_Y = 0.0078         # closed fingers' outer faces across the jaws (finger mesh, lowest 12 mm)
SIDE_LEAN_DEG = (-40, -30, -20, -10, 0, 10, 20, 30, 40)


@dataclass
class NudgePlan:
    ok: bool
    reason: str = ""
    code: str = ""
    push: Optional[PushGeometry] = None
    legs: Dict[str, Any] = field(default_factory=dict)          # name -> curobo_pick.Leg
    checks: Dict[str, Any] = field(default_factory=dict)
    tried: List[Dict[str, Any]] = field(default_factory=list)
    plan_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "code": self.code, "reason": self.reason,
                "push": None if self.push is None else self.push.to_dict(),
                "legs": {k: {"points": int(len(v.q)), "dt": v.dt, "guard": v.guard} for k, v in self.legs.items()},
                "checks": self.checks, "tried": self.tried, "n_tried": len(self.tried),
                "plan_ms": round(self.plan_ms, 1)}


def _face_band(pg: "PushGeometry", table_z: float) -> Tuple[float, float]:
    """Heights over the table of the pushing face's lowest point (pad radius included) and of its top
    (12 mm up the finger), at the push start."""
    T = pg.T_start
    f = FACES[pg.face]
    across = np.array([0.0, 1.0, 0.0]) if pg.face in ("+X", "-X") else np.array([1.0, 0.0, 0.0])
    reach_across = 0.0078 if pg.face in ("+X", "-X") else 0.012
    zs = []
    for a in (-1.0, 1.0):
        for up in (0.0, -0.012):
            p = f * FACE_REACH[pg.face] + across * a * reach_across + np.array([0.0, 0.0, PAD_BOTTOM_Z + up])
            zs.append(float((T[:3, :3] @ p + T[:3, 3])[2]))
    return min(zs) - 0.003 - table_z, max(zs) - table_z


EDGE_MARGIN_M = 0.010           # table left beyond the pushed object's far side
MIN_PUSH_M = 0.030              # a shorter push frees nothing here (the grasp scan after 21 mm: no valid grasp)


def table_edge_along(pts: np.ndarray, obj: ObjectFootprint, n: np.ndarray, table_z: float,
                     band_m: float = 0.005) -> Optional[float]:
    """Distance from the object's far side (along ``n``) to the table's edge, from table-plane points beside
    the object; None when the table is seen to the image border there (the edge itself not observed)."""
    P = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    P = P[np.isfinite(P).all(1) & (np.abs(P[:, 2] - table_z) < band_m)]
    ax = obj.axis / np.linalg.norm(obj.axis)
    d = P[:, :2] - obj.centre
    sel = (np.abs(d @ ax) <= obj.length / 2) & ((d @ n) > obj.width / 2)
    if int(sel.sum()) < 50:
        return 0.0
    far = float(np.percentile(d[sel] @ n, 99.5))
    # beyond the edge there must be no table-height points for 3 cm (else it is just where the view ends)
    beyond = (np.abs(d @ ax) <= obj.length / 2) & ((d @ n) > far + 0.005) & ((d @ n) < far + 0.035)
    Q = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    dq = Q[:, :2] - obj.centre
    seen_beyond = int(((np.abs(dq @ ax) <= obj.length / 2) & ((dq @ n) > far + 0.005) & ((dq @ n) < far + 0.035)
                       & np.isfinite(Q).all(1)).sum())
    if seen_beyond < 20:
        return None
    del beyond
    return far - obj.width / 2


NUDGE_VOXEL_M = 0.01           # scene voxels for the nudge's collision world
HIGH_ABOVE_TABLE_M = 0.20       # the approach and the way home change joints only this high over the table


def _cart_line(gm: Any, T_a: np.ndarray, T_b: np.ndarray, q_a: np.ndarray, step_m: float) -> Optional[np.ndarray]:
    """Joint path whose SETTLED TCP follows the straight line T_a -> T_b (same orientation): compensated
    every ``step_m``, each from the previous solution, then densified to 0.01 rad."""
    n = max(1, int(math.ceil(float(np.linalg.norm(T_b[:3, 3] - T_a[:3, 3])) / step_m)))
    qs = [np.asarray(q_a, dtype=np.float64)]
    for k in range(1, n + 1):
        T = T_a.copy()
        T[:3, 3] = T_a[:3, 3] + (T_b[:3, 3] - T_a[:3, 3]) * (k / n)
        q, _ = gm.compensate(T, q0=qs[-1], orient=True, continuity=True)
        if q is None or float(np.max(np.abs(q - qs[-1]))) > 0.35:      # no solution, or a branch jump
            return None
        qs.append(q)
    out = [qs[0]]
    for k in range(1, len(qs)):
        out += list(_dense(qs[k - 1], qs[k])[1:])
    return np.asarray(out)


def _dense(qa: np.ndarray, qb: np.ndarray, step: float = 0.01) -> np.ndarray:
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / step)) + 1)
    return np.linspace(qa, qb, n)


def plan_nudge(reach: Any, gm: Any, scene: Any, box_geo: Any, depth: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray,
               seg: np.ndarray, obj_seg: int, box_seg: int, q_home: np.ndarray, *, zone: Any, table_z: float,
               joint_names: Sequence[str], log: Any = print, prior: Optional[List[Tuple[str, float, float]]] = None,
               max_tries: int = 40, not_needed_gap_m: Optional[float] = None,
               object_height_m: Optional[float] = None,
               hover_prior: Optional[Dict[Tuple[str, float, float], Tuple[float, float]]] = None) -> NudgePlan:
    """Plan a push of segment ``obj_seg`` away from segment ``box_seg``: home -> hover -> start -> push -> lift -> home.

    Every leg is a joint-space line between droop-compensated commands (a push must be a straight,
    predictable motion, not an optimiser's curve), densified to 0.01 rad, and must pass:
      * cuRobo collision (closed-finger model, settled configurations) against table + camera head + the
        capture's voxels; the object is in that world for hover/descend, out of it for push/lift/home;
      * the trajectory guard (measured joint stops, table, the box's walls) on the settled path. The push
        is a contact leg: fingertips keep the 4 mm fingertip clearance and the palm and arm the 20 mm palm
        clearance along it (instead of ramping up to the 40 mm transit clearance away from its ends);
      * hand and arm (not the fingertips) >= 10 mm from the object's swept volume during the push;
      * the push target(s) inside ``zone``; the settled TCP within 3 mm of the push line.
    Nothing else is relaxed. Candidates (fingertip face x lean x side lean) are tried best joint margin
    first; ``prior`` puts earlier successes first (session ordering only)."""
    import time
    from dataclasses import replace as _replace

    from .curobo_pick import Leg
    from .grasp_sampler import mask_points
    from .place_box import OrientedBox
    from .table_guard import check_joint_limits, check_trajectory, resolve_scene

    t0 = time.perf_counter()
    plan = NudgePlan(ok=False)
    obj_pts = mask_points(depth, seg == int(obj_seg), K, T_body_cam)[0]
    box_pts = mask_points(depth, seg == int(box_seg), K, T_body_cam)[0]
    obj = ObjectFootprint.from_points(obj_pts)
    # a known (calipered) height beats the stereo top for a thin object: stereo reads the remote 11.7 mm, not 14.6
    height = float(object_height_m) if object_height_m else max(0.008, obj.top_z - table_z)
    sc = resolve_scene(scene)
    from .place_box import scene_with_box

    sc_box = scene_with_box(sc, box_geo) if box_geo is not None else sc
    c = sc_box.clearance
    sc_contact = _replace(sc_box, clearance=_replace(c, transit_m=c.fingertip_m))   # the contact-leg rule
    # worlds: with the object (approach) and without it (contact and after)
    import cv2

    pts = __import__("pipeline.obstacles", fromlist=["backproject_body"]).backproject_body(depth, K, T_body_cam)
    near_obj = mask_points(depth, cv2.dilate((seg == int(obj_seg)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0,
                           K, T_body_cam)[0]
    # The box: perception's exact wall solids; its flaps (and everything else) come from this capture's own
    # points at 1 cm voxels instead of the session's 2 cm flap cubes: the push works within a centimetre of
    # the flap, where a 2 cm cell overstates it by up to 2 cm. (Nothing measured is left out.)
    extra = [c for c in (box_geo.curobo_cuboids() if box_geo is not None else [])
             if not str(c.get("name", "")).startswith("box_flap")] if box_geo is not None else []
    cands: List[Tuple[str, float, float]] = []
    for f in FACES:
        for le in LEAN_DEG:
            for sl in SIDE_LEAN_DEG:
                cands.append((f, float(le), float(sl)))
    if prior:
        cands = [p for p in prior if p in cands] + [p for p in cands if p not in prior]
    plan.checks["object"] = {"centre_xy": [round(float(v), 4) for v in obj.centre], "length_m": round(obj.length, 4),
                             "width_m": round(obj.width, 4), "height_m": round(height, 4),
                             "yaw_deg": round(math.degrees(obj.yaw), 1)}
    pg0 = plan_push(obj, box_pts[:, :2], table_z, lean_deg=0.0)
    gap = pg0.obstacle_gap_before_m
    plan.checks["obstacle_gap_m"] = round(float(gap), 4)
    if not_needed_gap_m is not None and gap >= not_needed_gap_m:
        plan.code, plan.reason = "not_needed", f"{gap * 1e3:.0f} mm to the obstacle (>= {not_needed_gap_m * 1e3:.0f} mm)"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    # The table must still be under the object after the push: measure the table's edge along the push
    # (table-plane points beside the object) and keep EDGE_MARGIN_M between it and the object's far side.
    edge = table_edge_along(pts, obj, pg0.direction, table_z)
    plan.checks["table_edge_from_far_side_m"] = None if edge is None else round(float(edge), 4)
    if edge is None:
        plan.code, plan.reason = "no_push_plan", "the table's edge along the push is not seen: cannot keep the object on it"
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    distance = min(PUSH_DISTANCE_M, float(edge) - EDGE_MARGIN_M)
    plan.checks["push_distance_m"] = round(distance, 4)
    if distance < MIN_PUSH_M:
        plan.code = "no_push_plan"
        plan.reason = (f"table edge {edge * 1e3:.0f} mm beyond the object's far side: a push of at least "
                       f"{MIN_PUSH_M * 1e3:.0f} mm would leave less than {EDGE_MARGIN_M * 1e3:.0f} mm of table")
        plan.plan_ms = (time.perf_counter() - t0) * 1e3
        return plan
    world_state: Dict[str, Any] = {"with_object": None}

    # The object itself is an exact cuboid (its measured footprint x its height), not 2 cm voxels: the push
    # works within a centimetre of it. "before": where it lies; "after": where the push model puts it.
    def obj_cuboid(centre_xy: np.ndarray) -> Dict[str, Any]:
        from .place_box import OrientedBox

        return OrientedBox("nudge_object", (float(centre_xy[0]), float(centre_xy[1]), table_z + height / 2),
                           (obj.length, obj.width, height), obj.yaw).curobo()

    def set_world(which: str, after_xy: Optional[np.ndarray] = None) -> None:
        if world_state["with_object"] == which:
            return
        cub = list(extra)
        if which == "before":
            cub.append(obj_cuboid(obj.centre))
        elif which == "after" and after_xy is not None:
            cub.append(obj_cuboid(after_xy))
        reach.set_world(table_top_z=table_z, points_body=pts, exclude_points=near_obj, extra_cuboids=cub,
                        solvers=("checker", "place"), voxel=NUDGE_VOXEL_M)
        world_state["with_object"] = which

    def settled(qs: np.ndarray) -> np.ndarray:
        return np.stack([q - gm.predict(q).dq for q in qs])

    def collide_ok(qs: np.ndarray) -> Tuple[bool, float]:
        sd, cd = reach.collide(np.stack([gm.resting_links(q) for q in qs]), finger_q=CLOSED_FINGER_Q)
        return bool(np.all(sd <= 0.0) and np.all(cd <= 0.0)), float(max(np.max(sd), np.max(cd)))

    n_ik = 0
    for f, le, sl in cands:
        if len(plan.tried) >= max_tries:
            break
        pg = plan_push(obj, box_pts[:, :2], table_z, lean_deg=le, face=f, side_lean_deg=sl, object_height_m=height,
                       distance_m=distance)
        rec: Dict[str, Any] = {"face": f, "lean": pg.pitch_deg, "side_lean": sl}
        # the pushing face must meet the object's side low enough: its lowest point no higher than 3/4 of the
        # object's height, and at least 4 mm of face below the object's top (else it rides over it)
        low, top_face = _face_band(pg, table_z)
        rec["contact_band_mm"] = [round(low * 1e3, 1), round(min(top_face, height) * 1e3, 1)]
        if low > 0.75 * height or height - low < 0.004:
            rec["refused"] = (f"pushing face {low * 1e3:.1f} mm over the table: too high for a {height * 1e3:.1f} mm "
                              f"object (needs <= {0.75 * height * 1e3:.1f} and 4 mm of overlap)")
            plan.tried.append(rec)
            continue
        out = [nm for nm, T in (("hover", pg.T_hover), ("start", pg.T_start), ("end", pg.T_end), ("lift", pg.T_lift))
               if not zone.contains(T[:3, 3])]
        if out:
            rec["refused"] = f"outside {getattr(zone, 'name', 'workspace')}: {out}"
            plan.tried.append(rec)
            continue
        q_start, i_s = gm.compensate(pg.T_start, orient=True)
        q_end = q_hover = q_lift = None
        if q_start is not None:
            q_end, _ = gm.compensate(pg.T_end, q0=q_start, orient=True, continuity=True)
        if q_end is not None:
            q_lift, _ = gm.compensate(pg.T_lift, q0=q_end, orient=True, continuity=True)
        n_ik += 1
        if q_lift is None:
            continue                       # unreachable: not counted as a try
        # start (object where it lies), end (fingertips where it was) and lift (object where the push puts it)
        ok = True
        for nm, q, which in (("start", q_start, "before"), ("end", q_end, "none"), ("lift", q_lift, "after")):
            set_world(which, pg.predicted_centre)
            free, pen = collide_ok(q[None])
            if not free:
                rec["refused"] = f"{nm} pose: cuRobo collision (closed fingers), {pen * 1e3:+.1f} mm"
                ok = False
                break
        if not ok:
            plan.tried.append(rec)
            continue
        # hover: above the start, or further out over the object (the descent then comes in diagonally);
        # every collision-free variant is tried with its legs until one passes everything
        base_rec = dict(rec)
        hover_ok = False
        hv = list(HOVER_VARIANTS)
        if hover_prior and (f, abs(pg.pitch_deg), sl) in hover_prior:
            h0 = hover_prior[(f, abs(pg.pitch_deg), sl)]
            hv = [h0] + [h for h in hv if h != h0]
        for dz, dn in hv:
            rec = dict(base_rec)
            Th = pg.T_start.copy()
            Th[2, 3] += dz
            Th[:2, 3] += pg.direction * dn
            if not zone.contains(Th[:3, 3]):
                continue
            q_hover, _ = gm.compensate(Th, q0=q_start, orient=True, continuity=True)
            if q_hover is None:
                continue
            set_world("before", pg.predicted_centre)
            free, pen = collide_ok(q_hover[None])
            if not free:
                continue
            hover_ok = True
            pg.T_hover = Th
            rec["hover"] = {"up_mm": round(dz * 1e3), "out_mm": round(dn * 1e3)}
            ok = True
            # straight lines in space (droop-compensated every 1-2 cm), joint moves only between high poses
            T_high = pg.T_hover.copy()
            T_high[2, 3] = max(T_high[2, 3], table_z + HIGH_ABOVE_TABLE_M)
            T_high2 = pg.T_lift.copy()
            T_high2[2, 3] = max(T_high2[2, 3], table_z + HIGH_ABOVE_TABLE_M)
            desc = _cart_line(gm, pg.T_hover, pg.T_start, q_hover, 0.02)
            push_q = _cart_line(gm, pg.T_start, pg.T_end, q_start, 0.005)
            lift_q = _cart_line(gm, pg.T_end, pg.T_lift, push_q[-1] if push_q is not None else q_end, 0.02)
            up_in = _cart_line(gm, pg.T_hover, T_high, q_hover, 0.02)          # hover -> high, used reversed
            up_out = _cart_line(gm, pg.T_lift, T_high2, lift_q[-1] if lift_q is not None else q_lift, 0.02)
            if any(x is None for x in (desc, push_q, lift_q, up_in, up_out)):
                rec["refused"] = "a straight segment (descend/push/lift/rise) has no compensable IK along it"
                ok = False
                plan.tried.append(rec)
                continue
            q_high = up_in[-1]
            legs_q = {"nudge_approach": np.vstack([_dense(q_home, q_high), up_in[::-1][1:]]),
                      "nudge_descend": desc, "nudge_push": push_q, "nudge_lift": lift_q,
                      "nudge_home": np.vstack([up_out, _dense(up_out[-1], q_home)[1:]])}
            q_start, q_end, q_lift = desc[-1], push_q[-1], lift_q[-1]
            world_of = {"nudge_approach": "before", "nudge_descend": "before", "nudge_push": "none",
                        "nudge_lift": "after", "nudge_home": "after"}
            for name in list(legs_q):
                qs = legs_q[name]
                bad = check_joint_limits(sc_box, gm.model.arm, qs)
                if bad:
                    rec["refused"] = f"{name}: {bad}"
                    ok = False
                    break
                set_world(world_of[name], pg.predicted_centre)
                free, pen = collide_ok(qs if name != "nudge_lift" else qs[2:])   # lift: leaves the contact
                if not free and name in ("nudge_approach", "nudge_home"):
                    # the free-space part (home <-> high): let cuRobo find the way (fingers at the place planner's
                    # weld), then the same closed-finger collision check and guard decide on the whole leg
                    a, b = (q_home, q_high) if name == "nudge_approach" else (up_out[-1], q_home)
                    res = reach.plan_cspace(a, b)
                    rec[f"{name}_planner"] = f"curobo: {res.get('status')}"
                    if res.get("success") and res.get("traj"):
                        qp = np.asarray(res["traj"]["q"], dtype=np.float64)
                        dense = [qp[0]]
                        for k in range(1, len(qp)):
                            dense += list(_dense(qp[k - 1], qp[k])[1:])
                        qp = np.asarray(dense)
                        qs = np.vstack([qp, up_in[::-1][1:]]) if name == "nudge_approach" else np.vstack([up_out, qp[1:]])
                        legs_q[name] = qs
                        free, pen = collide_ok(qs)
                if not free:
                    rec["refused"] = f"{name}: cuRobo collision (closed fingers), {pen * 1e3:+.1f} mm"
                    ok = False
                    break
                scn = sc_contact if name == "nudge_push" else sc_box
                rep = check_trajectory(scn, gm.model, qs, gravity=gm, name=name, finger_spread_y=CLOSED_SPREAD_Y)
                if not rep.ok:
                    rec["refused"] = f"{name}: guard: {rep.reason}"
                    ok = False
                    break
                rec[name] = {"guard_min_clearance_mm": round(rep.min_clearance_m * 1e3, 1),
                             "guard_required_mm": round(rep.required_m * 1e3, 1), "worst": f"{rep.worst_point} vs {rep.worst_box}"}
            if ok:
                break
            if rec.get("refused") and (not plan.tried or plan.tried[-1] is not rec):
                plan.tried.append(rec)
        if not hover_ok:
            rec["refused"] = f"hover pose: every variant collides or is unreachable ({len(HOVER_VARIANTS)} tried)"
            plan.tried.append(rec)
            continue
        if not ok:
            continue
        if ok:
            # the push: straight, and nothing but the fingertips near the object
            from .table_guard import arm_points

            sw = swept_box(obj, pg, table_z, height)
            S = settled(legs_q["nudge_push"])
            line0, line1 = pg.T_start[:3, 3], pg.T_end[:3, 3]
            u = (line1 - line0) / max(1e-9, np.linalg.norm(line1 - line0))
            dev, swept_min = 0.0, np.inf
            for q in S:
                p = gm.model.tcp_pose(q)[:3, 3]
                v = p - line0
                dev = max(dev, float(np.linalg.norm(v - (v @ u) * u)))
                for frames in gm.model.fk_fits(q).values():                # the worst fit of the correction counts
                    P, rad, cats, _lab = arm_points(gm.model, q, CLOSED_SPREAD_Y, frames)
                    keep = np.array([cc != "tip" for cc in cats])
                    swept_min = min(swept_min, float(np.min(sw.sdf(P[keep]) - rad[keep])))
            rec["push_line_dev_mm"] = round(dev * 1e3, 1)
            rec["hand_to_swept_object_mm"] = round(swept_min * 1e3, 1)
            if dev > STRAIGHT_TOL_M:
                rec["refused"] = f"push not straight: settled TCP {dev * 1e3:.1f} mm off the line"
                ok = False
            elif swept_min < SWEPT_CLEAR_M:
                rec["refused"] = f"hand/arm {swept_min * 1e3:.1f} mm from the object's swept volume (need 10)"
                ok = False
        plan.tried.append(rec)
        if not ok:
            continue
        legs = {}
        for name, qs in legs_q.items():
            dt = 0.05
            if name == "nudge_push":        # planned at PUSH_SPEED_MPS along the push
                step = pg.distance_m + CONTACT_GAP_M
                dt = max(0.05, step / PUSH_SPEED_MPS / max(1, len(qs) - 1))
            leg = Leg(name, list(joint_names), qs, dt)
            leg.guard = {"ok": True, **{k: v for k, v in (rec.get(name) or {}).items()}}
            legs[name] = leg
        plan.ok, plan.push, plan.legs = True, pg, legs
        plan.reason = f"push {f} lean {pg.pitch_deg:+.0f} side {sl:+.0f}: all legs collision-free and guarded"
        plan.checks.update(winner=rec, ik_candidates=n_ik)
        break
    if not plan.ok:
        refused = [t for t in plan.tried if t.get("refused")]
        plan.code = "no_push_plan"
        plan.reason = (refused[-1]["refused"] if refused else f"no reachable push ({n_ik} candidates, none compensable)")
        plan.checks["ik_candidates"] = n_ik
    plan.plan_ms = (time.perf_counter() - t0) * 1e3
    log(f"  nudge plan: {'OK' if plan.ok else 'REFUSED'} ({plan.reason}) in {plan.plan_ms:.0f} ms, "
        f"{len(plan.tried)} tried")
    return plan


__all__ += ["NudgePlan", "plan_nudge", "CLOSED_FINGER_Q"]
