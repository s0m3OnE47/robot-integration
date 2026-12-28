#!/usr/bin/env python3
"""Static collision world + a droop-aware table guard for every motion.

Why the hand kept hitting the table
-----------------------------------
Five independent causes, each sufficient on its own (docs/TABLE_AND_CALIBRATION.md):

1. The table existed in MoveIt only as a *perceived* slab with a 2 s TTL; when
   the obstacle layer stopped, the table disappeared from the planning scene.
2. The slab was 12 mm thick. OMPL validates motions at
   ``longest_valid_segment_fraction`` (0.005) of the joint-space extent, ~0.043
   rad here, i.e. up to ~26 mm of hand travel between collision checks. A 12 mm
   slab can be stepped over.
3. The slab was clipped to what the camera sees. With the arms hanging, the
   hands are ~14 cm *below* the table top (TCP z ~0.07 m vs table 0.212 m), so
   the first forward swing sweeps them into the table's near edge, which the
   head camera cannot see.
4. Targets below the table were accepted: ``WorkspaceBox.zmin`` 0.15 m and
   default place regions at z = 0.20 m are under the measured top (0.2123 m).
5. Gravity droop (65 mm measured, ~80-116 mm predicted at table height) puts
   the real hand well below the planned path, and nothing accounted for it.

What this module does about it
------------------------------
* :class:`StaticScene` - a measured, *thick*, never-expiring table (plus any
  other static boxes) loaded from ``config/static_scene.yaml`` and published as
  MoveIt collision objects with id prefix ``static_``.
* :func:`check_target` - rejects any TCP target whose fingertips or palm would
  be closer to a static box than the configured clearance.
* :func:`check_trajectory` - densifies a planned joint trajectory, predicts the
  *settled* (drooped) joint state at every sample with the gravity model, and
  measures hand/forearm clearance to every static box. Transit must clear by
  ``transit_m``; only near the final target does the requirement relax to the
  fingertip clearance. A plan that MoveIt accepts can still be refused here,
  because MoveIt checks the commanded path and the arm follows a lower one.

Pure numpy; ROS message helpers import lazily.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ROOT / "config" / "static_scene.yaml"

# Fingertip geometry relative to the TCP frame (+Z = approach, Y = closing axis).
# collision/finger.stl reaches 5.5 mm beyond the TCP (scripts/plan_transfer.py).
FINGERTIP_Z = 0.0055
FINGER_SPREAD_Y = 0.040          # half-opening used for the check (open: ~0.049)
PALM_BACK_Z = 0.090              # hand link origin is 90 mm behind the TCP
TIP_RADIUS = 0.003               # fingertip pad half-thickness
# Pad ends along tool X: the finger collision mesh's lowest 12 mm spans x -12..+12 mm in the TCP frame
# (openarm_v1.0 finger STL, measured 2026-11-27). A tool tilted about its jaw axis (Y) puts one pad end
# 12 mm * sin(tilt) lower than the pad centre, so both ends are sampled.
PAD_HALF_X = 0.012


class GuardError(RuntimeError):
    """A target or a trajectory violates the static-scene clearance."""


@dataclass(frozen=True)
class Box:
    id: str
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]

    def sdf(self, p: np.ndarray) -> np.ndarray:
        """Signed distance (m) from points (N,3) to the box; negative inside."""
        p = np.atleast_2d(np.asarray(p, dtype=np.float64))
        q = np.abs(p - np.asarray(self.center)) - 0.5 * np.asarray(self.size)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    @property
    def top_z(self) -> float:
        return float(self.center[2] + 0.5 * self.size[2])


@dataclass
class Clearance:
    fingertip_m: float = 0.004
    palm_m: float = 0.020
    transit_m: float = 0.040
    approach_zone_m: float = 0.10
    max_step_rad: float = 0.01


@dataclass
class StaticScene:
    frame: str
    table: Box
    measured: bool
    clearance: Clearance = field(default_factory=Clearance)
    extra: List[Box] = field(default_factory=list)
    # measured hard stops tighter than the URDF: joint name -> (lower, upper) rad, None = URDF
    joint_limits: Dict[str, Tuple[Optional[float], Optional[float]]] = field(default_factory=dict)

    @property
    def table_top_z(self) -> float:
        return self.table.top_z

    @property
    def boxes(self) -> List[Box]:
        return [self.table] + list(self.extra)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "StaticScene":
        t = raw["table"]
        top, th = float(t["top_z"]), float(t.get("thickness", 0.15))
        x0, x1 = float(t["x_near"]), float(t["x_far"])
        y0, y1 = float(t["y_min"]), float(t["y_max"])
        if x1 <= x0 or y1 <= y0 or th <= 0:
            raise ValueError("table extents must be positive (x_far > x_near, y_max > y_min)")
        table = Box("static_table", ((x0 + x1) / 2, (y0 + y1) / 2, top - th / 2),
                    (x1 - x0, y1 - y0, th))
        c = raw.get("clearance") or {}
        clr = Clearance(**{k: float(v) for k, v in c.items() if k in Clearance.__dataclass_fields__})
        extra = []
        for b in raw.get("extra_boxes") or []:
            bid = str(b["id"])
            if not bid.startswith("static_"):
                bid = "static_" + bid
            extra.append(Box(bid, tuple(float(v) for v in b["center"]), tuple(float(v) for v in b["size"])))
        limits = {}
        for name, lim in (raw.get("joint_limits") or {}).items():
            lo, hi = lim.get("lower"), lim.get("upper")
            limits[str(name)] = (None if lo is None else float(lo), None if hi is None else float(hi))
        return cls(frame=str(raw.get("frame", "openarm_body_link0")), table=table,
                   measured=bool(t.get("measured", False)), clearance=clr, extra=extra,
                   joint_limits=limits)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "StaticScene":
        import yaml

        return cls.from_dict(yaml.safe_load(Path(path or DEFAULT_SCENE).read_text()))

    def min_sdf(self, pts: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Per point: smallest signed distance to any static box, and that box id."""
        pts = np.atleast_2d(pts)
        best = np.full(len(pts), np.inf)
        ids = [""] * len(pts)
        for b in self.boxes:
            d = b.sdf(pts)
            for i in np.nonzero(d < best)[0]:
                best[i] = d[i]
                ids[i] = b.id
        return best, ids

    # -- MoveIt -------------------------------------------------------------

    def collision_objects(self, operation: Optional[int] = None) -> List[Any]:
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import SolidPrimitive

        out = []
        for b in self.boxes:
            co = CollisionObject()
            co.header.frame_id = self.frame
            co.id = b.id
            co.operation = CollisionObject.ADD if operation is None else operation
            prim = SolidPrimitive()
            prim.type = SolidPrimitive.BOX
            prim.dimensions = [float(v) for v in b.size]
            pose = Pose()
            pose.orientation.w = 1.0
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in b.center)
            co.primitives = [prim]
            co.primitive_poses = [pose]
            out.append(co)
        return out


def desk_table(path: Optional[Path] = None) -> Dict[str, Any]:
    """The ``table`` block of ``config/static_scene.yaml``: the only place that says where the desk is."""
    import yaml

    return dict(yaml.safe_load(Path(path or DEFAULT_SCENE).read_text())["table"])


def desk_box(top_z: float) -> Box:
    """The configured desk with its top at ``top_z`` (a height the camera measured)."""
    return StaticScene.from_dict({"table": {**desk_table(), "top_z": float(top_z)}}).table


# ------------------------------------------------------------------ points


# (frame suffix, local offset, radius, category)
ARM_SAMPLE_POINTS: Tuple[Tuple[str, Tuple[float, float, float], float, str], ...] = (
    ("link4", (0.0, 0.0, 0.0), 0.045, "arm"),        # elbow
    ("link5", (0.0, 0.0, 0.0), 0.040, "arm"),        # forearm
    ("link6", (0.0, 0.0, 0.0), 0.035, "arm"),        # wrist
    ("link7", (0.0, 0.0, 0.0), 0.035, "arm"),
    ("hand", (0.0, 0.0, 0.0), 0.030, "palm"),
    ("hand", (0.0, 0.03, 0.03), 0.015, "palm"),
    ("hand", (0.0, -0.03, 0.03), 0.015, "palm"),
    # Between the jaws there is no body, only the pads' reach past the TCP: the same
    # lowest point as check_target's centre tip. It is a tip, so 4 mm at a target and
    # the 40 mm transit clearance elsewhere; the real palm has the samples above.
    ("hand_tcp", (0.0, 0.0, 0.0), FINGERTIP_Z + TIP_RADIUS, "tip"),
    ("hand_tcp", (0.0, FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
    ("hand_tcp", (0.0, -FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
    # pad ends (see PAD_HALF_X): equal to the pad centre for a vertical tool, lower when it is tilted
    ("hand_tcp", (PAD_HALF_X, FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
    ("hand_tcp", (-PAD_HALF_X, FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
    ("hand_tcp", (PAD_HALF_X, -FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
    ("hand_tcp", (-PAD_HALF_X, -FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
)


def arm_points(model: Any, q: Sequence[float], finger_spread_y: Optional[float] = None,
               frames: Optional[Dict[str, np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Body-frame sample points on the hand/forearm at joint state ``q``.

    ``finger_spread_y``: where the fingertip samples sit across the jaws (default ``FINGER_SPREAD_Y``, the
    open hand). A leg the gripper makes CLOSED (the nudge) passes the closed fingers' outer faces.
    ``frames``: the link poses when the caller already has them, for example of another fit of the correction.
    Returns (points (N,3), radii (N,), categories, labels).
    """
    frames = model.fk(q) if frames is None else frames
    pts, radii, cats, labels = [], [], [], []
    for suffix, off, r, cat in ARM_SAMPLE_POINTS:
        if finger_spread_y is not None and suffix == "hand_tcp" and abs(abs(off[1]) - FINGER_SPREAD_Y) < 1e-9:
            off = (off[0], math.copysign(float(finger_spread_y), off[1]), off[2])
        T = frames[f"openarm_{model.arm}_{suffix}"]
        pts.append(T[:3, :3] @ np.asarray(off) + T[:3, 3])
        radii.append(r)
        cats.append(cat)
        labels.append(f"{suffix}{'' if not any(off) else str(tuple(round(v, 3) for v in off))}")
    return np.asarray(pts), np.asarray(radii), cats, labels


def target_points(T_tcp: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Fingertip and palm points of a TCP pose (no joint state needed)."""
    T = np.asarray(T_tcp, dtype=np.float64).reshape(4, 4)
    local = [
        ((0.0, FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
        ((0.0, -FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
        ((0.0, 0.0, FINGERTIP_Z), TIP_RADIUS, "tip"),
        ((PAD_HALF_X, FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
        ((-PAD_HALF_X, FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
        ((PAD_HALF_X, -FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
        ((-PAD_HALF_X, -FINGER_SPREAD_Y, FINGERTIP_Z), TIP_RADIUS, "tip"),
        ((0.0, 0.03, -PALM_BACK_Z + 0.03), 0.015, "palm"),
        ((0.0, -0.03, -PALM_BACK_Z + 0.03), 0.015, "palm"),
        ((0.0, 0.0, -PALM_BACK_Z), 0.030, "palm"),
    ]
    pts = np.asarray([T[:3, :3] @ np.asarray(o) + T[:3, 3] for o, _r, _c in local])
    return pts, np.asarray([r for _o, r, _c in local]), [c for _o, _r, c in local]


# ------------------------------------------------------------------ checks


@dataclass
class GuardReport:
    ok: bool
    min_clearance_m: float
    required_m: float
    worst_point: str = ""
    worst_box: str = ""
    worst_index: int = -1
    samples: int = 0
    reason: str = ""
    # Only with the left-hand correction: the fit that decided, and the smallest room of the real hand per fit.
    fit: str = ""
    room_m: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        extra = {"fit": self.fit, "room_mm": {k: round(v * 1000.0, 1) for k, v in self.room_m.items()}} if self.fit else {}
        return {
            "ok": self.ok,
            "min_clearance_mm": round(self.min_clearance_m * 1000.0, 1),
            "required_mm": round(self.required_m * 1000.0, 1),
            "worst_point": self.worst_point,
            "worst_box": self.worst_box,
            "worst_index": self.worst_index,
            "samples": self.samples,
            "reason": self.reason,
            **extra,
        }


def check_target(scene: StaticScene, T_tcp: np.ndarray, *, name: str = "target") -> GuardReport:
    """Fingertips and palm of a TCP target vs every static box."""
    pts, radii, cats = target_points(T_tcp)
    d, ids = scene.min_sdf(pts)
    clr = d - radii
    req = np.array([scene.clearance.fingertip_m if c == "tip" else scene.clearance.palm_m for c in cats])
    margin = clr - req
    i = int(np.argmin(margin))
    ok = bool(margin[i] >= 0.0)
    rep = GuardReport(ok, float(clr[i]), float(req[i]), worst_point=cats[i], worst_box=ids[i],
                      worst_index=0, samples=1)
    if not ok:
        rep.reason = (f"{name}: {cats[i]} would be {clr[i] * 1000:+.1f} mm from {ids[i]} "
                      f"(need >= {req[i] * 1000:.0f} mm); TCP z = {np.asarray(T_tcp)[2, 3]:.4f} m, "
                      f"table top {scene.table_top_z:.4f} m")
    return rep


def densify(qs: np.ndarray, max_step: float) -> Tuple[np.ndarray, np.ndarray]:
    """Linear joint-space interpolation so no joint moves more than ``max_step``.

    Returns (dense states, index of the source waypoint each sample came from).
    """
    qs = np.asarray(qs, dtype=np.float64).reshape(-1, 7)
    if len(qs) == 1:
        return qs.copy(), np.zeros(1, dtype=int)
    out, src = [qs[0]], [0]
    for k in range(1, len(qs)):
        n = max(1, int(math.ceil(float(np.max(np.abs(qs[k] - qs[k - 1]))) / max_step)))
        for s in range(1, n + 1):
            out.append(qs[k - 1] + (qs[k] - qs[k - 1]) * (s / n))
            src.append(k)
    return np.asarray(out), np.asarray(src)


# A leg between two poses 50 mm over the table used to be allowed down to the 4 mm that only a grasp or a
# lift from one needs. On 2026-12-27 that let a 46 mm dip through and the hand touched the table.
MAX_SINK_M = 0.010


def check_trajectory(
    scene: StaticScene,
    model: Any,
    qs: Sequence[Sequence[float]],
    *,
    gravity: Any = None,
    name: str = "trajectory",
    limit_arm: Optional[str] = None,
    relax_at_start: bool = True,
    finger_spread_y: Optional[float] = None,
) -> GuardReport:
    """Clearance of the *settled* hand/forearm along a joint trajectory.

    ``gravity`` is a :class:`pipeline.droop.GravityModel` (or None to check the
    commanded path). Each dense sample is replaced by its predicted settled
    state ``q - tau_g(q)/kp`` before the clearance is measured. Near the final
    TCP the requirement ramps down to the fingertip clearance so a grasp can
    approach the table; with ``relax_at_start`` the same ramp applies near the
    start TCP, so leaving a grasp/place pose is allowed. Neither ramp lets the hand
    dip in between: it may go at most ``MAX_SINK_M`` below the clearance that the
    start, or the goal, has itself.

    With the left-hand correction the whole path is measured once per fit, with the outer points of the real
    hand (``pipeline.hand_room``) next to the samples, and the worst fit decides.
    """
    c = scene.clearance
    dense, src = densify(np.asarray(qs), c.max_step_rad)
    if gravity is not None:
        # droop varies slowly along a path: evaluate it every few samples and
        # interpolate (6 ms per evaluation on the bimanual model)
        # At a measured stop even a small interpolation error matters.
        stride = 1 if getattr(model, "correction", None) is not None else 5
        keys = sorted(set(list(range(0, len(dense), stride)) + [len(dense) - 1]))
        dq_keys = np.asarray([gravity.predict(dense[k]).dq for k in keys])
        dq = np.stack([np.interp(np.arange(len(dense)), keys, dq_keys[:, j]) for j in range(7)], 1)
        settled = dense - dq
    else:
        settled = dense
    if limit_arm is not None and gravity is not None:
        # Use the very same dense states as clearance, including both endpoints.
        bad = check_joint_limits(scene, limit_arm, settled)
        if bad:
            raise GuardError(f"{name}: predicted settled path: {bad}")
    correction = getattr(model, "correction", None)
    if correction is None:
        states = [{"": model.fk(q)} for q in settled]
        hand: Dict[str, np.ndarray] = {}
    else:
        from .hand_room import JAW_OPEN_M, distances, outer_points

        states = [model.fk_fits(q) for q in settled]
        hand = outer_points(JAW_OPEN_M if finger_spread_y is None else 0.0)
    worst = (np.inf, 0.0, "", "", -1, "")
    worst_margin = np.inf
    room = {fit: np.inf for fit in states[0]} if hand else {}

    def clearances(i: int, fit: str) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], List[str]]:
        pts, radii, cats, labels = arm_points(model, settled[i], finger_spread_y, states[i][fit])
        d, ids = scene.min_sdf(pts)
        clr, kinds = d - radii, ["tip" if cat == "tip" else "palm" for cat in cats]
        if hand:
            real = distances(scene, states[i][fit]["openarm_left_hand"], hand)
            room[fit] = min(room[fit], *(d for d, _box in real.values()))
            clr = np.append(clr, [d for d, _box in real.values()])
            ids = ids + [b for _d, b in real.values()]
            labels = labels + [f"real {part}" for part in real]
            kinds = kinds + ["tip" if part.endswith("finger") else "palm" for part in real]
        return pts, clr, ids, labels, kinds

    def lowest(i: int, fit: str) -> Dict[str, float]:
        _p, clr, _i, _l, kinds = clearances(i, fit)
        return {kd: min(float(v) for v, x in zip(clr, kinds) if x == kd) for kd in set(kinds)}

    def need_near(tcp: np.ndarray, ref: np.ndarray, own: Dict[str, float], kind: str) -> float:
        """Clearance needed at ``tcp`` for being on the way to or from ``ref``, which itself has ``own``."""
        near = c.fingertip_m if kind == "tip" else c.palm_m
        a = min(1.0, float(np.linalg.norm(tcp - ref)) / max(c.approach_zone_m, 1e-6))
        return max(near + a * max(0.0, c.transit_m - near), min(c.transit_m, own[kind] - MAX_SINK_M))

    tcp_name = f"openarm_{model.arm}_hand_tcp"
    for fit in states[0]:
        tcp_end, tcp_start = states[-1][fit][tcp_name][:3, 3], states[0][fit][tcp_name][:3, 3]
        own_start, own_end = lowest(0, fit), lowest(-1, fit)
        for i in range(len(settled)):
            pts, clr, ids, labels, kinds = clearances(i, fit)
            tcp = pts[labels.index("hand_tcp")]
            need = {}
            for kd in own_start:
                need[kd] = need_near(tcp, tcp_end, own_end, kd)
                if relax_at_start:
                    need[kd] = min(need[kd], need_near(tcp, tcp_start, own_start, kd))
            req = np.array([need[kd] for kd in kinds])
            margin = clr - req
            k = int(np.argmin(margin))
            if margin[k] < worst_margin:
                worst_margin = float(margin[k])
                worst = (float(clr[k]), float(req[k]), labels[k], ids[k], int(src[i]), fit)
    clr_k, req_k, label, box, idx, fit = worst
    rep = GuardReport(worst_margin >= 0.0, clr_k, req_k, worst_point=label, worst_box=box,
                      worst_index=idx, samples=len(dense), fit=fit, room_m=room)
    if not rep.ok:
        rep.reason = (f"{name}: {label} comes {clr_k * 1000:+.1f} mm from {box} near waypoint {idx} "
                      f"(need >= {req_k * 1000:.0f} mm{', droop included' if gravity is not None else ''}"
                      f"{f', fit {fit}' if fit else ''})")
    return rep


def joint_trajectory_positions(traj: Any, arm: str) -> np.ndarray:
    """trajectory_msgs/JointTrajectory -> (N,7) positions of one arm."""
    names = list(traj.joint_names)
    idx = []
    for i in range(1, 8):
        n = f"openarm_{arm}_joint{i}"
        if n not in names:
            raise GuardError(f"trajectory has no {n}; joints are {names}")
        idx.append(names.index(n))
    return np.asarray([[p.positions[k] for k in idx] for p in traj.points], dtype=np.float64)


def check_joint_limits(scene: StaticScene, arm: str, qs: np.ndarray, margin: float = 0.0) -> Optional[str]:
    """First violation of the measured joint limits along ``qs`` (N,7), or None."""
    qs = np.asarray(qs, dtype=np.float64).reshape(-1, 7)
    if not qs.size or not np.isfinite(qs).all():
        return "empty or non-finite joint path"
    for j in range(1, 8):
        lim = scene.joint_limits.get(f"openarm_{arm}_joint{j}")
        if lim is None:
            continue
        lo, hi = lim
        col = qs[:, j - 1]
        if hi is not None and float(col.max()) > hi - margin:
            return (f"openarm_{arm}_joint{j} reaches {math.degrees(float(col.max())):.1f} deg, beyond the "
                    f"measured hard stop limit {math.degrees(hi):.1f} deg (config/static_scene.yaml)")
        if lo is not None and float(col.min()) < lo + margin:
            return (f"openarm_{arm}_joint{j} reaches {math.degrees(float(col.min())):.1f} deg, beyond the "
                    f"measured hard stop limit {math.degrees(lo):.1f} deg (config/static_scene.yaml)")
    return None


class TrajectoryGuard:
    """Callable validator for :class:`pipeline.autonomy.MoveItExecutor`.

    ``guard(name, joint_trajectory)`` raises :class:`GuardError` when the
    settled path violates the static-scene clearance; returns the report.
    """

    def __init__(self, scene: StaticScene, arm: str, *, droop: bool = True,
                 log: Callable[[str], None] = print) -> None:
        from .droop import BIMANUAL_URDF, ChainModel, GravityModel
        from .hand_correction import require_whole

        require_whole()
        self.scene = scene
        self.arm = arm
        self.model = ChainModel(BIMANUAL_URDF, arm=arm)
        self.gravity = GravityModel(model=self.model) if droop else None
        self.log = log
        self.reports: List[Dict[str, Any]] = []

    def __call__(self, name: str, traj: Any) -> GuardReport:
        qs = joint_trajectory_positions(traj, self.arm)
        scene = resolve_scene(self.scene)
        bad = check_joint_limits(scene, self.arm, qs)
        if bad:
            self.reports.append({"name": name, "ok": False, "reason": bad})
            self.log(f"  joint-limit guard {name}: REFUSED: {bad}")
            raise GuardError(f"{name}: {bad}")
        try:
            rep = check_trajectory(scene, self.model, qs, gravity=self.gravity, name=name, limit_arm=self.arm)
        except GuardError as exc:
            self.reports.append({"name": name, "ok": False, "reason": str(exc)})
            self.log(f"  joint-limit guard REFUSED: {exc}")
            raise
        self.reports.append({"name": name, **rep.to_dict()})
        self.log(f"  table guard {name}: min clearance {rep.min_clearance_m * 1000:+.1f} mm "
                 f"(need {rep.required_m * 1000:.0f}) at {rep.worst_point} -> {'ok' if rep.ok else 'REFUSED'}")
        if rep.fit:
            self.log(f"    real room of the hand: {min(rep.room_m.values()) * 1000:.0f} mm ("
                     + ", ".join(f"{k} {v * 1000:.0f}" for k, v in rep.room_m.items()) + ")")
        if not rep.ok:
            raise GuardError(rep.reason)
        return rep


def unfold_report(scene: StaticScene, arm: str = "left", *, droop: bool = True) -> Dict[str, Any]:
    """Can the arm go from hanging to 'elbow at 90 deg' by bending the elbow only?

    That is the motion most likely to clip the near table edge, so it is the
    quickest test of whether ``x_near`` leaves room.
    """
    from .droop import BIMANUAL_URDF, ChainModel, GravityModel
    from .joint_calib import reference_work_pose, rest_pose

    model = ChainModel(BIMANUAL_URDF, arm=arm)
    q0, q1 = rest_pose(model), reference_work_pose(model)
    rep = check_trajectory(scene, model, [q0, q1],
                           gravity=GravityModel(model=model) if droop else None,
                           name=f"{arm} elbow-first unfold", relax_at_start=False)
    # where must the near edge be for this to pass? sweep it
    t = scene.table
    x_far = t.center[0] + t.size[0] / 2
    grav = GravityModel(model=model) if droop else None

    def passes(x: float) -> bool:
        moved = StaticScene(scene.frame,
                            Box(t.id, ((x + x_far) / 2, t.center[1], t.center[2]), (x_far - x, t.size[1], t.size[2])),
                            scene.measured, scene.clearance, [])
        return check_trajectory(moved, model, [q0, q1], gravity=grav, relax_at_start=False).ok

    need_x = None
    lo, hi = 0.0, min(0.9, x_far - 0.01)
    if passes(hi):           # bisection on the near-edge distance (monotone)
        if passes(lo):
            need_x = 0.0
        else:
            while hi - lo > 0.005:
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if passes(mid) else (mid, hi)
            need_x = round(float(hi), 3)
    return {"arm": arm, "report": rep.to_dict(), "min_near_edge_x_for_elbow_first_unfold_m": need_x}


def workspace_zmin(scene: StaticScene) -> float:
    """Lowest admissible TCP z for a straight-down grasp: table + tip clearance + tip offset."""
    return scene.table_top_z + scene.clearance.fingertip_m + FINGERTIP_Z + TIP_RADIUS


# ------------------------------------------------------------- dynamic table
#
# The table may move (re-positioned between sessions, nudged, a different
# table under the conveyor). Perception sees its TOP reliably -- the recorded
# run 20261101_075536 fits 0.2128 m against the taped 0.2123 m -- but not its
# NEAR edge (the head camera's view starts ~0.13 m in front of the shoulders)
# and it sees other horizontal surfaces too (floor at 0.01 m, a box lid at
# 0.267 m in that same run). So:
#
#   * top_z follows perception, but only planes within +/-band of the
#     CONFIGURED height are accepted (anchored to the config, not to the last
#     fit, so it cannot ratchet away one small step at a time onto a box lid),
#     and the published value is the median of the last few accepted fits;
#   * the far and side edges may GROW to what is seen, never shrink below the
#     configured extents;
#   * the near edge stays the configured (measured or conservative) value;
#   * a rejected or missing fit keeps the last good table. The table is never
#     removed by this code path.

LIVE_TABLE = ROOT / "outputs" / "table_live.json"


@dataclass
class TableFit:
    top_z: float
    n_points: int
    rms_mm: float
    tilt_deg: float
    xy_lo: Tuple[float, float]
    xy_hi: Tuple[float, float]
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"top_z": round(self.top_z, 4), "n_points": self.n_points, "rms_mm": self.rms_mm,
                "tilt_deg": round(self.tilt_deg, 2), "xy_lo": [round(v, 3) for v in self.xy_lo],
                "xy_hi": [round(v, 3) for v in self.xy_hi], "source": self.source}


def fit_table(points_body: np.ndarray, ref_top_z: float, *, band_m: float = 0.03,
              tol_m: float = 0.008, source: str = "") -> Optional[TableFit]:
    """Best horizontal plane within +/-band of ``ref_top_z`` in a body-frame cloud."""
    from .obstacles import find_support_planes

    pts = np.asarray(points_body, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 500:
        return None
    _rest, planes, _keep = find_support_planes(pts, max_planes=5)
    cands = [pl for pl in planes if abs(pl["height_m"] - ref_top_z) <= band_m]
    if not cands:
        return None
    pl = max(cands, key=lambda q: q["n_points"])
    z = pl["height_m"]
    inl = pts[np.abs(pts[:, 2] - z) < tol_m]
    # robust in-plane extent: percentiles, not min/max (stray voxels)
    lo = np.percentile(inl[:, :2], 2, axis=0) if len(inl) >= 50 else np.asarray(pl["extent_xy"][0])
    hi = np.percentile(inl[:, :2], 98, axis=0) if len(inl) >= 50 else np.asarray(pl["extent_xy"][1])
    n = np.asarray(pl["normal"], dtype=np.float64)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2]) / float(np.linalg.norm(n))))))
    return TableFit(float(z), int(pl["n_points"]), float(pl["rms_mm"]), tilt,
                    (float(lo[0]), float(lo[1])), (float(hi[0]), float(hi[1])), source)


def fit_table_from_run(run_dir: Path, ref_top_z: float, **kw: Any) -> Optional[TableFit]:
    """Table plane from one perception run directory (depth + params + hand-eye)."""
    from . import obstacles as ob

    run = ob.load_run(Path(run_dir))
    pts = ob.backproject_body(run.depth, run.K, run.T_body_cam)
    pts = pts[ob.workspace_mask(pts, ob.WORKSPACE)]
    centres, _ = ob.voxel_downsample(pts, ob.VOXEL_M)
    return fit_table(centres, ref_top_z, source=str(run_dir), **kw)


def estimate_near_edge(points_body: np.ndarray, top_z: float, *, y_band: Tuple[float, float] = (-0.10, 0.40),
                       bin_m: float = 0.02, tol_m: float = 0.012, table_frac: float = 0.6,
                       run_bins: int = 3, margin_m: float = 0.02) -> Dict[str, Any]:
    """Near table edge from depth, ONLY when the camera can prove it.

    Proof = floor-level points are seen in front of the table. The head camera
    looks down at 56 deg; a ray that reaches the floor at x passed above the
    table plane before it, so the table top cannot extend to x. The edge is the
    first x-bin from which ``run_bins`` consecutive bins are table-dominated,
    minus ``margin_m``. If the table already fills the first visible bin, the
    edge is hidden below the field of view and ``x_near`` is None.
    """
    pts = np.asarray(points_body, dtype=np.float64).reshape(-1, 3)
    band = (pts[:, 1] > y_band[0]) & (pts[:, 1] < y_band[1])
    pts = pts[band]
    out: Dict[str, Any] = {"x_near": None, "visible": False, "reason": ""}
    if len(pts) < 200:
        out["reason"] = "too few points in the arm's y band"
        return out
    x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
    edges = np.arange(x0, x1 + bin_m, bin_m)
    is_tab = np.abs(pts[:, 2] - top_z) < tol_m
    is_low = pts[:, 2] < top_z - 0.08
    frac, low = [], []
    for a in edges[:-1]:
        sel = (pts[:, 0] >= a) & (pts[:, 0] < a + bin_m)
        n = int(sel.sum())
        frac.append(float(is_tab[sel].mean()) if n >= 20 else 0.0)
        low.append(int(is_low[sel].sum()))
    frac = np.asarray(frac)
    for k in range(len(frac) - run_bins + 1):
        if np.all(frac[k:k + run_bins] >= table_frac):
            before_low = int(sum(low[:k]))
            out["first_table_x"] = round(float(edges[k]), 3)
            out["first_visible_x"] = round(x0, 3)
            out["floor_points_in_front"] = before_low
            if k == 0 or before_low < 50:
                out["reason"] = ("table fills the first visible bin: its near edge is below the "
                                 "camera's field of view, not measurable")
                return out
            out["x_near"] = round(float(edges[k]) - margin_m, 3)
            out["visible"] = True
            out["reason"] = f"{before_low} floor points seen in front of the table"
            return out
    out["reason"] = "no table-dominated region in the arm's y band"
    return out


def estimate_table_from_run(run_dir: Path, ref_top_z: float) -> Dict[str, Any]:
    """Top height (fit_table) + provable near edge (estimate_near_edge) from one run."""
    from . import obstacles as ob

    run = ob.load_run(Path(run_dir))
    pts = ob.backproject_body(run.depth, run.K, run.T_body_cam)
    pts = pts[ob.workspace_mask(pts, ob.WORKSPACE)]
    centres, _ = ob.voxel_downsample(pts, ob.VOXEL_M)
    fit = fit_table(centres, ref_top_z, source=str(run_dir))
    res: Dict[str, Any] = {"run": str(run_dir), "fit": None if fit is None else fit.to_dict()}
    if fit is not None:
        res["edge"] = estimate_near_edge(pts, fit.top_z)
    return res


class DynamicTable:
    """Keeps ``scene.table`` in step with perception, within hard bounds.

    Mutates the scene in place, so every holder of that StaticScene (the
    SafeExecutor, the TrajectoryGuard, the publisher) sees the same table.
    """

    def __init__(self, scene: StaticScene, *, band_m: float = 0.03, window: int = 5,
                 min_points: int = 200, max_rms_mm: float = 25.0, max_tilt_deg: float = 5.0,
                 grow_extents: bool = True) -> None:
        self.scene = scene
        t = scene.table
        self.cfg_top = t.top_z
        self.cfg_thick = t.size[2]
        self.cfg_lo = (t.center[0] - t.size[0] / 2, t.center[1] - t.size[1] / 2)
        self.cfg_hi = (t.center[0] + t.size[0] / 2, t.center[1] + t.size[1] / 2)
        self.band_m = float(band_m)
        self.window = int(window)
        self.min_points = int(min_points)
        self.max_rms_mm = float(max_rms_mm)
        self.max_tilt_deg = float(max_tilt_deg)
        self.grow_extents = bool(grow_extents)
        self.accepted: List[TableFit] = []
        self.x_far = self.cfg_hi[0]
        self.y_lo, self.y_hi = self.cfg_lo[1], self.cfg_hi[1]

    def reject_reason(self, fit: Optional[TableFit]) -> Optional[str]:
        if fit is None:
            return "no horizontal plane within the band of the configured table height"
        if abs(fit.top_z - self.cfg_top) > self.band_m:
            return f"plane at {fit.top_z:.3f} m is outside {self.cfg_top:.3f} +/- {self.band_m:.3f} m"
        if fit.n_points < self.min_points:
            return f"only {fit.n_points} plane points (< {self.min_points})"
        if fit.rms_mm > self.max_rms_mm:
            return f"plane rms {fit.rms_mm:.1f} mm > {self.max_rms_mm:.0f} mm"
        if fit.tilt_deg > self.max_tilt_deg:
            return f"plane tilted {fit.tilt_deg:.1f} deg > {self.max_tilt_deg:.0f} deg"
        return None

    @property
    def top_z(self) -> float:
        if not self.accepted:
            return self.cfg_top
        return float(np.median([f.top_z for f in self.accepted[-self.window:]]))

    def update(self, fit: Optional[TableFit]) -> Dict[str, Any]:
        reason = self.reject_reason(fit)
        status: Dict[str, Any] = {"accepted": reason is None, "reason": reason,
                                  "fit": None if fit is None else fit.to_dict()}
        if reason is None:
            self.accepted.append(fit)
            if self.grow_extents:
                self.x_far = max(self.x_far, fit.xy_hi[0])
                self.y_lo = min(self.y_lo, fit.xy_lo[1])
                self.y_hi = max(self.y_hi, fit.xy_hi[1])
        top = self.top_z
        x0 = self.cfg_lo[0]          # near edge: never from perception
        self.scene.table = Box("static_table",
                               ((x0 + self.x_far) / 2, (self.y_lo + self.y_hi) / 2, top - self.cfg_thick / 2),
                               (self.x_far - x0, self.y_hi - self.y_lo, self.cfg_thick))
        status["table"] = {"top_z": round(top, 4), "x_near": round(x0, 3), "x_far": round(self.x_far, 3),
                           "y_min": round(self.y_lo, 3), "y_max": round(self.y_hi, 3),
                           "n_accepted": len(self.accepted)}
        return status

    def save(self, path: Path = LIVE_TABLE, config: Path = DEFAULT_SCENE) -> None:
        import hashlib

        path.parent.mkdir(parents=True, exist_ok=True)
        t = self.scene.table
        path.write_text(json.dumps({
            "config_sha256": hashlib.sha256(Path(config).read_bytes()).hexdigest(),
            "stamp": time.time(),
            "center": list(t.center), "size": list(t.size),
            "fits": [f.to_dict() for f in self.accepted[-self.window:]],
        }, indent=1))


class LiveScene:
    """``get()`` -> StaticScene with the newest live table applied, if valid.

    The live file is ignored when it was written against a different
    ``config/static_scene.yaml`` (hash mismatch) or when its top is outside
    the configured band, so an edited config always wins.
    """

    def __init__(self, config: Path = DEFAULT_SCENE, live: Path = LIVE_TABLE, band_m: float = 0.03) -> None:
        self.config = Path(config)
        self.live = Path(live)
        self.band_m = band_m
        self._mt: Optional[float] = None
        self._scene = StaticScene.load(self.config)

    def get(self) -> StaticScene:
        import hashlib

        try:
            mt = self.live.stat().st_mtime
        except OSError:
            return self._scene
        if mt == self._mt:
            return self._scene
        self._mt = mt
        base = StaticScene.load(self.config)
        try:
            raw = json.loads(self.live.read_text())
            ok = raw.get("config_sha256") == hashlib.sha256(self.config.read_bytes()).hexdigest()
            top = float(raw["center"][2]) + float(raw["size"][2]) / 2
            if ok and abs(top - base.table_top_z) <= self.band_m:
                base.table = Box("static_table", tuple(raw["center"]), tuple(raw["size"]))
        except Exception:  # noqa: BLE001 - a bad live file falls back to the config
            pass
        self._scene = base
        return base


def unmeasured_desk(scene: Any) -> str:
    """What a tool that is started by hand must say before it asks for GO: it does not measure the desk."""
    top = 1000 * resolve_scene(scene).table_top_z
    normal = ", the normal height with the desk display at 946 mm" if abs(top - 247) < .5 else ""
    return (f"CAUTION: the desk is not measured here. The plan takes the desk top at {top:.0f} mm{normal}. If the desk stands "
            "higher than that, or you are not sure, do not go on: the arm could hit it.")


def resolve_scene(scene: Any) -> StaticScene:
    """Accept a StaticScene or anything with ``get()`` (LiveScene)."""
    return scene.get() if hasattr(scene, "get") else scene


__all__ = [
    "DEFAULT_SCENE", "GuardError", "Box", "Clearance", "StaticScene", "GuardReport",
    "arm_points", "target_points", "check_target", "densify", "check_trajectory",
    "joint_trajectory_positions", "TrajectoryGuard", "unfold_report", "workspace_zmin",
    "LIVE_TABLE", "TableFit", "fit_table", "fit_table_from_run", "DynamicTable", "LiveScene",
    "resolve_scene", "check_joint_limits", "estimate_near_edge", "estimate_table_from_run",
]
