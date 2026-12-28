#!/usr/bin/env python3
"""Place a held object inside a box: geometry, targets, guards (planning side of ``place_in``).

The pick ends with the object between the jaws, 80 mm above the table. ``place_in`` then runs
five phases, every one planned by cuRobo and checked by the same guards as the pick:

    carry       lift end  -> pre-place (object bottom ``PREPLACE_ABOVE_RIM_M`` over the rim)
    descend     pre-place -> release   (object bottom ``RELEASE_ABOVE_FLOOR_M`` over the floor)
    release     open the gripper (no motion)
    retreat     release   -> pre-place, hand empty
    home        pre-place -> home (joint goal)

While the object is held it is in the cuRobo robot as an attached cuboid (``curobo_worker``
``attach``) and the fingers are modelled closed on it, so cuRobo checks the object and the
hand against the box walls, the floor, the table and the head. The box walls and floor are in
the cuRobo world as exact cuboids; camera voxels inside the box's footprint are removed so the
2 cm voxelisation of the box itself cannot close the opening.

On top of cuRobo, every phase goes through ``table_guard.TrajectoryGuard`` with the box walls
added as static boxes (settled path, droop included, measured joint stops), and the held object's
corners go through the same clearance rule on the settled path (:func:`check_held_object`). A
refusal is reported, never relaxed: there is no argument anywhere that lowers a clearance.

Box geometry comes from perception (Tara) as the dict
``{centre_xyz, yaw_rad, inner_l_m, inner_w_m, wall_m, floor_z, rim_z}``; nothing here guesses it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Heights are for the held object's BOTTOM face.
PREPLACE_ABOVE_RIM_M = 0.08      # carry ends here (object bottom over the rim), then the descent
RELEASE_ABOVE_FLOOR_M = 0.015    # drop height when perception gives no release height
MIN_OPENING_MARGIN_M = 0.010     # object footprint must clear the inner walls by this, each side
OBJECT_CLEARANCE_M = 0.004       # held object vs any static box near a target (= fingertip_m)
RIM_RELEASE_ABOVE_M = 0.005      # above-rim release: object bottom this far over the rim

# When may the hand go down INSIDE the box? The trajectory guard checks the fingertips at the OPEN
# spread (+-40 mm, 3 mm pads), and its clearance ramps from 40 mm (transit) to 4 mm only over the last
# 100 mm. Inside the walls the fingertips are within that 100 mm, so a descent passes only if the opening
# across the jaws leaves the transit clearance: 2 x (40 + 3 + 40) mm. Narrower boxes are released with
# the fingertips above the rim ("above_rim"), the object dropping onto the floor, the same rule
# pickplace_perception.place_target applies for the open fingers (§13).
INSIDE_RELEASE_MIN_ACROSS_M = 2 * (0.040 + 0.003 + 0.040)

# Known object dimensions (length, width, height) in metres, by label word. The remote's
# footprint is the FoundationPose mesh (114 x 34 mm); its height is the calipered mean of the
# 12.5-16.7 mm taper (docs/GRASP_POSE_TEST_REPORT.md 12.6). The 34 mm width is NOT calipered.
KNOWN_OBJECT_DIMS_M: Dict[str, Tuple[float, float, float]] = {
    "remote": (0.114, 0.034, 0.0146),
}


def known_dims(label: str) -> Optional[Tuple[float, float, float]]:
    lab = str(label or "").lower()
    for word, dims in KNOWN_OBJECT_DIMS_M.items():
        if word in lab:
            return dims
    return None


def _Rz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def top_down(xyz: Sequence[float], yaw: float) -> np.ndarray:
    """Tool +Z straight down, tool +X at ``yaw`` in the body frame (``skills._T`` convention)."""
    T = np.eye(4)
    T[:3, :3] = _Rz(yaw) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [float(v) for v in xyz]
    return T


def _quat_wxyz_z(yaw: float) -> List[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


@dataclass(frozen=True)
class OrientedBox:
    """A box rotated about body Z. Same interface as ``table_guard.Box`` (id, sdf, top_z)."""

    id: str
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]
    yaw: float = 0.0

    def sdf(self, p: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(p, dtype=np.float64)) - np.asarray(self.center)
        local = p @ _Rz(self.yaw)                     # rotate points into the box frame
        q = np.abs(local) - 0.5 * np.asarray(self.size)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    @property
    def top_z(self) -> float:
        return float(self.center[2] + 0.5 * self.size[2])

    def curobo(self) -> Dict[str, Any]:
        return {"name": self.id, "dims": [float(v) for v in self.size],
                "pose": [float(v) for v in self.center] + _quat_wxyz_z(self.yaw)}


@dataclass
class BoxGeometry:
    """An open-top box on the table, body frame. ``inner_l_m`` runs along ``yaw``."""

    box_id: str
    centre_xyz: Tuple[float, float, float]
    yaw_rad: float
    inner_l_m: float
    inner_w_m: float
    wall_m: float
    floor_z: float          # top of the inside floor
    rim_z: float            # top of the walls
    source: str = "unknown"
    release_z: Optional[float] = None   # object-bottom height to release at, if perception gives one
    release_mode: str = ""
    # perception's own collision solids (walls + flap voxels, cuRobo dicts); else built from the geometry
    collision_cuboids: Optional[List[Dict[str, Any]]] = None

    @classmethod
    def from_dict(cls, box_id: str, d: Dict[str, Any]) -> "BoxGeometry":
        need = ("centre_xyz", "yaw_rad", "inner_l_m", "inner_w_m", "wall_m", "floor_z", "rim_z")
        missing = [k for k in need if d.get(k) is None]
        if missing:
            raise ValueError(f"box {box_id!r}: geometry is missing {missing}")
        g = cls(box_id=str(box_id), centre_xyz=tuple(float(v) for v in d["centre_xyz"]),
                yaw_rad=float(d["yaw_rad"]), inner_l_m=float(d["inner_l_m"]), inner_w_m=float(d["inner_w_m"]),
                wall_m=float(d["wall_m"]), floor_z=float(d["floor_z"]), rim_z=float(d["rim_z"]),
                source=str(d.get("source", "perception")),
                release_z=None if d.get("release_z") is None else float(d["release_z"]),
                release_mode=str(d.get("release_mode") or ""),
                collision_cuboids=d.get("collision_cuboids"))
        if min(g.inner_l_m, g.inner_w_m, g.wall_m) <= 0 or g.rim_z <= g.floor_z:
            raise ValueError(f"box {box_id!r}: implausible geometry {d}")
        return g

    @classmethod
    def from_spec(cls, spec: str, *, table_top_z: float, box_id: str = "box") -> "BoxGeometry":
        """``x,y,yaw_deg,inner_l,inner_w,height,wall`` in metres/degrees (CLI and tests)."""
        x, y, yaw, L, W, H, t = (float(v) for v in spec.split(","))
        return cls(box_id=box_id, centre_xyz=(x, y, table_top_z + H / 2.0), yaw_rad=math.radians(yaw),
                   inner_l_m=L, inner_w_m=W, wall_m=t, floor_z=table_top_z + t, rim_z=table_top_z + H,
                   source="spec")

    def to_dict(self) -> Dict[str, Any]:
        return {"box_id": self.box_id, "centre_xyz": [round(v, 4) for v in self.centre_xyz],
                "yaw_rad": round(self.yaw_rad, 4), "inner_l_m": self.inner_l_m, "inner_w_m": self.inner_w_m,
                "wall_m": self.wall_m, "floor_z": round(self.floor_z, 4), "rim_z": round(self.rim_z, 4),
                "release_z": self.release_z, "release_mode": self.release_mode, "source": self.source,
                "perception_cuboids": None if self.collision_cuboids is None else len(self.collision_cuboids)}

    # -- solids --------------------------------------------------------------------
    def solids(self) -> List[OrientedBox]:
        """Four walls and the floor slab, as oriented boxes."""
        cx, cy = self.centre_xyz[0], self.centre_xyz[1]
        R = _Rz(self.yaw_rad)
        L, W, t = self.inner_l_m, self.inner_w_m, self.wall_m
        h = self.rim_z - (self.floor_z - t)          # walls stand on the same base as the floor slab
        zc = (self.rim_z + self.floor_z - t) / 2.0
        out = []
        for name, (lx, ly, sx, sy) in {
            "wall_l+": (L / 2 + t / 2, 0.0, t, W + 2 * t), "wall_l-": (-(L / 2 + t / 2), 0.0, t, W + 2 * t),
            "wall_w+": (0.0, W / 2 + t / 2, L, t), "wall_w-": (0.0, -(W / 2 + t / 2), L, t),
        }.items():
            c = R @ np.array([lx, ly, 0.0])
            out.append(OrientedBox(f"static_{self.box_id}_{name}", (cx + c[0], cy + c[1], zc), (sx, sy, h), self.yaw_rad))
        out.append(OrientedBox(f"static_{self.box_id}_floor", (cx, cy, self.floor_z - t / 2.0), (L, W, t), self.yaw_rad))
        return out

    def curobo_cuboids(self) -> List[Dict[str, Any]]:
        """Perception's solids (with the flaps) plus the floor slab; or the walls and floor built here."""
        if self.collision_cuboids:
            floor = [s.curobo() for s in self.solids() if s.id.endswith("_floor")]
            return [dict(c) for c in self.collision_cuboids] + floor
        return [s.curobo() for s in self.solids()]

    def outer_contains_xy(self, pts: np.ndarray, pad: float = 0.0) -> np.ndarray:
        """Points (N,>=2) whose x,y fall inside the outer footprint + ``pad``."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))[:, :2] - np.asarray(self.centre_xyz[:2])
        local = p @ _Rz(self.yaw_rad)[:2, :2]
        hl = self.inner_l_m / 2 + self.wall_m + pad
        hw = self.inner_w_m / 2 + self.wall_m + pad
        return (np.abs(local[:, 0]) <= hl) & (np.abs(local[:, 1]) <= hw)

    def opening_margin(self, xy: Sequence[float], yaw: float, length: float, width: float) -> float:
        """Smallest distance from a ``length x width`` rectangle at (xy, yaw) to the inner walls.

        Negative: the rectangle reaches into or past a wall."""
        c = np.asarray(xy[:2], dtype=np.float64)
        Rr = _Rz(yaw)[:2, :2]
        corners = np.array([[sx * length / 2, sy * width / 2] for sx in (-1, 1) for sy in (-1, 1)]) @ Rr.T + c
        local = (corners - np.asarray(self.centre_xyz[:2])) @ _Rz(self.yaw_rad)[:2, :2]
        return float(min(np.min(self.inner_l_m / 2 - np.abs(local[:, 0])),
                         np.min(self.inner_w_m / 2 - np.abs(local[:, 1]))))


@dataclass
class HeldObject:
    """The object between the jaws: a cuboid fixed in the TCP frame.

    The jaws close along tool +Y across ``width``; ``length`` lies along tool +X; ``height``
    along tool +Z (down). ``T_obj_tcp`` is the object's centre pose in the TCP frame."""

    label: str
    length: float
    width: float
    height: float
    T_obj_tcp: np.ndarray
    dims_source: str = "known"

    @property
    def level_in_hand(self) -> bool:
        """The object's axes are the tool's (a straight-down grasp)."""
        return bool(np.allclose(self.T_obj_tcp[:3, :3], np.eye(3), atol=1e-6))

    @property
    def bottom_below_tcp(self) -> float:
        """Body-frame distance from the TCP down to the object's bottom face (tool +Z is down).

        Valid for a vertical tool with the object level in the hand (the top-down targets use it)."""
        return float(self.T_obj_tcp[2, 3] + self.height / 2.0)

    @classmethod
    def from_grasp(cls, label: str, T_grasp: np.ndarray, table_top_z: float,
                   dims: Optional[Tuple[float, float, float]] = None,
                   width_m: Optional[float] = None) -> "HeldObject":
        """The object as it was gripped: lying flat on the table under the grasp.

        The object's frame is level (its length along the tool X axis projected on the table, its
        height axis vertical), centred under the TCP at half its height above the table; its pose
        in the TCP frame follows. For a straight-down grasp that is the identity rotation and a
        pure offset along tool Z (as before); a grasp tilted about the jaw axis (up to 35 deg) holds
        the object at that tilt relative to the hand."""
        T = np.asarray(T_grasp, dtype=np.float64).reshape(4, 4)
        if float(T[2, 2]) > -math.cos(math.radians(35.0)):
            raise ValueError("place_in handles grasps within 35 deg of straight down")
        src = "known"
        if dims is None:
            dims = known_dims(label)
        if dims is None:
            if width_m is None:
                raise ValueError(f"{label!r}: no known dimensions and no measured width")
            dims, src = (width_m, width_m, max(0.01, float(T[2, 3]) - table_top_z)), "measured_width_only"
        L, W, H = (float(v) for v in dims)
        T_obj_w = level_object_pose(T, float(table_top_z) + H / 2.0)
        T_obj = np.linalg.inv(T) @ T_obj_w
        T_obj[np.abs(T_obj) < 1e-12] = 0.0
        return cls(label=label, length=L, width=W, height=H, T_obj_tcp=T_obj, dims_source=src)

    def reanchor(self, T_grasp: np.ndarray, middle_xy: Sequence[float], length_dir_xy: Sequence[float]) -> None:
        """Put the object's middle at ``middle_xy`` with its length along ``length_dir_xy`` (both from its
        segment at the grasp), level, at the height it had; its pose in the TCP frame follows."""
        T = np.asarray(T_grasp, dtype=np.float64).reshape(4, 4)
        z = float((T @ self.T_obj_tcp)[2, 3])
        yaw = math.atan2(float(length_dir_xy[1]), float(length_dir_xy[0]))
        Tw = np.eye(4)
        Tw[:3, :3] = _Rz(yaw) @ np.diag([1.0, -1.0, -1.0])
        Tw[:3, 3] = [float(middle_xy[0]), float(middle_xy[1]), z]
        T_obj = np.linalg.inv(T) @ Tw
        T_obj[np.abs(T_obj) < 1e-12] = 0.0
        self.T_obj_tcp = T_obj

    def shift_along_length(self, offset_m: float) -> None:
        """Move the object's middle ``offset_m`` along its own length axis (from where the grasp was)."""
        S = np.eye(4)
        S[0, 3] = float(offset_m)
        self.T_obj_tcp = self.T_obj_tcp @ S

    def corners_tcp(self) -> np.ndarray:
        L, W, H = self.length, self.width, self.height
        pts = np.array([[sx * L / 2, sy * W / 2, sz * H / 2, 1.0] for sx in (-1, 1) for sy in (-1, 1)
                        for sz in (-1, 1)])
        return (self.T_obj_tcp @ pts.T).T[:, :3]

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "dims_m": [self.length, self.width, self.height],
                "dims_source": self.dims_source, "centre_in_tcp_m": [round(float(v), 4) for v in self.T_obj_tcp[:3, 3]],
                "bottom_below_tcp_m": round(self.bottom_below_tcp, 4)}


@dataclass
class PlaceTarget:
    yaw: float
    T_pre: np.ndarray
    T_release: np.ndarray
    opening_margin_m: float
    release_bottom_z: float
    release_source: str
    kind: str = "top_down"                  # "top_down" over the centre, or "drop" (pipeline.drop_place)
    drop: Optional[Dict[str, Any]] = None   # drop: tilt, fall prediction (DropEval.to_dict())
    T_via: Optional[np.ndarray] = None      # drop: carry waypoint straight above the lift, at pre-place height

    def to_dict(self) -> Dict[str, Any]:
        d = {"kind": self.kind, "yaw_deg": round(math.degrees(self.yaw), 1),
             "pre_tcp": [round(float(v), 4) for v in self.T_pre[:3, 3]],
             "release_tcp": [round(float(v), 4) for v in self.T_release[:3, 3]],
             "release_object_bottom_z": round(self.release_bottom_z, 4),
             "release_source": self.release_source,
             "opening_margin_mm": round(self.opening_margin_m * 1e3, 1)}
        if self.drop is not None:
            d["drop"] = self.drop
        if self.T_via is not None:
            d["via_tcp"] = [round(float(v), 4) for v in self.T_via[:3, 3]]
        return d


def level_object_pose(T_tcp: np.ndarray, centre_z: float) -> np.ndarray:
    """A level object frame under a TCP: x = tool X projected on the table, z down (like a top-down tool)."""
    T = np.asarray(T_tcp, dtype=np.float64).reshape(4, 4)
    yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
    out = np.eye(4)
    out[:3, :3] = _Rz(yaw) @ np.diag([1.0, -1.0, -1.0])
    out[:3, 3] = [float(T[0, 3]), float(T[1, 3]), float(centre_z)]
    return out


def held_offset_along_tool(T_grasp: np.ndarray, body_pts: np.ndarray, length: float) -> Dict[str, Any]:
    """Where the held object's middle is, along tool X (projected on the table), from its segment points.

    The middle is the midpoint of the 5th..95th percentile extent along the segment's major axis
    (robust to stray depth), projected on the tool X axis and clipped to the object's half length
    minus 5 mm. Also reports the angle between tool X and the major axis: the place model assumes
    the object's length runs along tool X (jaws across its width)."""
    T = np.asarray(T_grasp, dtype=np.float64).reshape(4, 4)
    P = np.asarray(body_pts, dtype=np.float64).reshape(-1, 3)[:, :2]
    c = np.median(P, axis=0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    major = v[:, int(np.argmax(w))]
    t = (P - c) @ major
    lo, hi = np.percentile(t, 5), np.percentile(t, 95)
    mid = c + major * (lo + hi) / 2.0
    tx = T[:2, 0] / max(1e-9, float(np.linalg.norm(T[:2, 0])))
    off = float((mid - T[:2, 3]) @ tx)
    lim = max(0.0, float(length) / 2.0 - 0.005)
    ang = math.degrees(math.acos(min(1.0, abs(float(tx @ major)))))
    major_s = major if float(major @ tx) >= 0 else -major       # the major axis' sense closest to tool X
    return {"offset_m": float(np.clip(off, -lim, lim)), "raw_offset_m": off, "middle_xy": [float(v) for v in mid],
            "major_xy": [float(v) for v in major_s], "major_vs_tool_x_deg": ang, "extent_m": float(hi - lo),
            # how far inside the object's end the grasp point is, along its length
            "grasp_inside_end_m": float(min(abs((T[:2, 3] - c) @ major - lo), abs(hi - (T[:2, 3] - c) @ major)))}


class PlaceRefused(RuntimeError):
    def __init__(self, code: str, detail: str, evidence: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.evidence = dict(evidence or {})


def place_targets(box: BoxGeometry, held: HeldObject, *, preplace_above_rim_m: float = PREPLACE_ABOVE_RIM_M,
                  release_above_floor_m: float = RELEASE_ABOVE_FLOOR_M,
                  min_margin_m: float = MIN_OPENING_MARGIN_M) -> List[PlaceTarget]:
    """Release poses over the box centre, the object's long axis along the box's, both ways round.

    Raises :class:`PlaceRefused` ``opening_too_small`` when the object's footprint cannot clear the
    inner walls by ``min_margin_m`` in any orientation tried (along, and across the box)."""
    if not held.level_in_hand:
        raise PlaceRefused("unreachable", f"{held.label} is held tilted in the hand: no top-down release "
                                          f"(drop targets handle a tilted hold)")
    cx, cy = box.centre_xyz[0], box.centre_xyz[1]
    above_rim = None
    if box.release_z is None:
        # fingertips (and object) above the rim when the open jaws cannot go down inside under the guard
        across = min(box.inner_w_m, box.inner_l_m)
        if across < INSIDE_RELEASE_MIN_ACROSS_M:
            above_rim = (box.rim_z + RIM_RELEASE_ABOVE_M,
                         f"above_rim (opening {across * 1e3:.0f} mm across the jaws < "
                         f"{INSIDE_RELEASE_MIN_ACROSS_M * 1e3:.0f} mm for an inside descent)")
    if above_rim is not None:
        bottom, src = above_rim
    elif box.release_z is not None:
        bottom, src = float(box.release_z), f"perception{(' (' + box.release_mode + ')') if box.release_mode else ''}"
    else:
        bottom, src = box.floor_z + float(release_above_floor_m), "default_above_floor"
    if bottom < box.floor_z + 0.002:
        raise PlaceRefused("unreachable", f"release height {bottom:.4f} is at or below the box floor {box.floor_z:.4f}")
    pre_bottom = box.rim_z + float(preplace_above_rim_m)
    out: List[PlaceTarget] = []
    margins = {}
    for k, base in enumerate((box.yaw_rad, box.yaw_rad + math.pi / 2.0)):
        m = box.opening_margin((cx, cy), base, held.length, held.width)
        margins["along" if k == 0 else "across"] = round(m * 1e3, 1)
        if m < min_margin_m:
            continue
        for yaw in (base, base + math.pi):        # jaws symmetric, wrist not: both ways round
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            T_rel = top_down((cx, cy, bottom + held.bottom_below_tcp), yaw)
            T_pre = top_down((cx, cy, pre_bottom + held.bottom_below_tcp), yaw)
            out.append(PlaceTarget(yaw, T_pre, T_rel, m, bottom, src))
    if not out:
        raise PlaceRefused("opening_too_small",
                           f"{held.label} footprint {held.length * 1e3:.0f} x {held.width * 1e3:.0f} mm does not clear "
                           f"the {box.inner_l_m * 1e3:.0f} x {box.inner_w_m * 1e3:.0f} mm opening by "
                           f"{min_margin_m * 1e3:.0f} mm (margins {margins} mm)",
                           {"margins_mm": margins})
    return out


def scene_with_box(scene: Any, box: BoxGeometry) -> Any:
    """A copy of the static scene with the box walls and floor added (the config is not touched)."""
    from .table_guard import resolve_scene

    sc = resolve_scene(scene)
    return replace(sc, extra=list(sc.extra) + box.solids())


def check_held_object(scene: Any, model: Any, gravity: Any, held: HeldObject, qs: np.ndarray, *,
                      name: str = "leg", relax_at_start: bool = True) -> Dict[str, Any]:
    """Clearance of the held object's corners and edge midpoints along the settled path.

    Same rule as ``table_guard.check_trajectory`` for the fingertips: near either end of the leg
    (``approach_zone_m``) the requirement ramps down to ``fingertip_m``, elsewhere ``transit_m``.
    With the left-hand correction the worst of its fits decides."""
    from .table_guard import densify, resolve_scene

    sc = resolve_scene(scene)
    c = sc.clearance
    dense, src = densify(np.asarray(qs, dtype=np.float64), c.max_step_rad)
    if gravity is not None:
        stride = 5
        keys = sorted(set(list(range(0, len(dense), stride)) + [len(dense) - 1]))
        dq_keys = np.asarray([gravity.predict(dense[k]).dq for k in keys])
        dq = np.stack([np.interp(np.arange(len(dense)), keys, dq_keys[:, j]) for j in range(7)], 1)
        settled = dense - dq
    else:
        settled = dense
    L, W, H = held.length, held.width, held.height
    local = np.array([[sx * L / 2, sy * W / 2, sz * H / 2, 1.0] for sx in (-1, 0, 1) for sy in (-1, 0, 1)
                      for sz in (-1, 1) if (sx, sy) != (0, 0)])
    pts_tcp = (held.T_obj_tcp @ local.T).T[:, :3]
    states = [model.fk_fits(q) for q in settled]
    worst = (np.inf, 0.0, "", -1)
    worst_margin = np.inf
    for fit in states[0]:
        tcps = [s[fit][f"openarm_{model.arm}_hand_tcp"] for s in states]
        end, start = tcps[-1][:3, 3], tcps[0][:3, 3]
        for i, T in enumerate(tcps):
            P = (T[:3, :3] @ pts_tcp.T).T + T[:3, 3]
            d, ids = sc.min_sdf(P)
            dist = float(np.linalg.norm(T[:3, 3] - end))
            if relax_at_start:
                dist = min(dist, float(np.linalg.norm(T[:3, 3] - start)))
            a = min(1.0, dist / max(c.approach_zone_m, 1e-6))
            req = OBJECT_CLEARANCE_M + a * (c.transit_m - OBJECT_CLEARANCE_M)
            k = int(np.argmin(d))
            if d[k] - req < worst_margin:
                worst_margin = float(d[k] - req)
                worst = (float(d[k]), float(req), ids[k], int(src[i]))
    clr, req, box_id, idx = worst
    ok = bool(worst_margin >= 0.0)
    return {"ok": ok, "min_clearance_mm": round(clr * 1e3, 1), "required_mm": round(req * 1e3, 1),
            "worst_box": box_id, "worst_index": idx,
            "reason": "" if ok else (f"{name}: held {held.label} comes {clr * 1e3:+.1f} mm from {box_id} near "
                                     f"waypoint {idx} (need >= {req * 1e3:.0f} mm, droop included)")}


@dataclass
class PlacePlan:
    ok: bool
    reason: str = ""
    code: str = ""
    target: Optional[PlaceTarget] = None
    legs: Dict[str, Any] = field(default_factory=dict)          # name -> curobo_pick.Leg
    tried: List[Dict[str, Any]] = field(default_factory=list)
    plan_ms: float = 0.0
    attach: Dict[str, Any] = field(default_factory=dict)
    merged_hold: bool = False       # one leg home->release instead of carry_via/carry/descend
    merged_return: bool = False     # one leg release->home instead of retreat/exit/home

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "code": self.code, "reason": self.reason,
                "target": None if self.target is None else self.target.to_dict(),
                "legs": {k: {"points": int(len(v.q)), "dt": v.dt, "guard": v.guard} for k, v in self.legs.items()},
                "tried": self.tried, "plan_ms": round(self.plan_ms, 1), "attach": self.attach,
                "merged_hold": self.merged_hold, "merged_return": self.merged_return}


EXIT_BEYOND_OUTER_M = 0.06       # exit point: this far past the box's outer edge, toward home


def exit_poses(box: "BoxGeometry", T_pre: np.ndarray, home_xyz: Sequence[float],
               beyond_m: Sequence[float] = (EXIT_BEYOND_OUTER_M, EXIT_BEYOND_OUTER_M / 2)) -> List[np.ndarray]:
    """Candidate exits: pre-place height and tool, moved horizontally out of the box's footprint.

    Straight toward home first, then along the box's own axes, the ones pointing most toward home
    first; each at ``beyond_m`` past the outer edge (farther first)."""
    c = np.asarray(box.centre_xyz[:2], dtype=np.float64)
    d0 = np.asarray(home_xyz[:2], dtype=np.float64) - c
    n = float(np.linalg.norm(d0))
    d0 = np.array([1.0, 0.0]) if n < 1e-6 else d0 / n
    R = _Rz(box.yaw_rad)[:2, :2]
    axes = [R @ np.array(v) for v in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))]
    dirs = [d0] + sorted(axes, key=lambda a: -float(a @ d0))
    hl, hw = box.inner_l_m / 2 + box.wall_m, box.inner_w_m / 2 + box.wall_m
    out = []
    for d in dirs:
        local = d @ R
        reach = min(hl / max(abs(local[0]), 1e-9), hw / max(abs(local[1]), 1e-9))   # centre to the outer edge
        for b in beyond_m:
            T = np.asarray(T_pre, dtype=np.float64).copy()
            T[:2, 3] = c + d * (reach + float(b))
            out.append(T)
    return out


PLACE_PHASES = ("carry_via", "carry", "descend", "retreat", "exit", "home_back")


__all__ = ["BoxGeometry", "HeldObject", "OrientedBox", "PlaceTarget", "PlacePlan", "PlaceRefused",
           "place_targets", "scene_with_box", "check_held_object", "known_dims", "top_down", "exit_poses",
           "PREPLACE_ABOVE_RIM_M", "RELEASE_ABOVE_FLOOR_M", "MIN_OPENING_MARGIN_M", "PLACE_PHASES"]
