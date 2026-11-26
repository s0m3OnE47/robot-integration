"""Open box on the table: opening, rim, floor, walls, collision geometry and a place target.

    from pipeline.box_perception import perceive_box, place_target, box_collision_cuboids

    box = perceive_box(depth, mask, K, T_body_cam, table_top_z)      # mask = SAM 3.1 "box"
    world_cuboids = box_collision_cuboids(box)                       # cuRobo: walls + flaps, interior free
    tgt = place_target(box, held_offset_m=..., object_dims_m=(0.114, 0.034, 0.0146))

Geometry from one FFS depth image (body frame, metres), table height given (pipeline.table_monitor):

* **walls**: the mask's points binned on a 10 mm x-y grid; a *wall cell* holds points both near the
  table (< 30 mm) and well above it (> 60 mm), i.e. a vertical surface standing on the table. Flaps
  hinge at the rim and never reach the table, so they are not wall cells.
* **rim height**: median over wall cells of each cell's 95th-percentile height.
* **outer rectangle**: yaw from the minimum-area rectangle (cv2.minAreaRect) of the wall-cell points in
  the lower half of the wall height (10 mm .. rim/2), where no flap reaches; centre and L x W from the
  0.5/99.5 percentiles of all wall-cell points up to the rim in that frame (the head camera sees only the
  upper part of the far long wall; flaps above the rim are excluded).
* **wall thickness**: corrugated cardboard is not resolved by this stereo (pixel footprint ~2 mm at
  0.65 m, depth noise ~1.5 mm). The apparent thickness (spread of wall-cell points across each side)
  is reported, and the opening uses ``wall_thickness_m`` (default 5 mm) unless told otherwise.
* **opening (inner rim)**: the outer rectangle shrunk by the wall thickness on every side.
* **floor**: points inside the opening within 25 mm of the table: median height (the near wall hides
  part of the floor from the head camera; the floor is assumed flat).
* **flaps**: mask points outside the opening and above 30 mm that are not wall cells, kept as 20 mm
  voxels for collision.

Place target: tool straight down over the opening centre, jaws (TCP +Y) across the box's short axis so
a remote held across its width lies along the box's long axis. The jaws open by ``release_gap_m`` beyond
the object's width to let go; the fingers then span that gap + 2 x 28.3 mm across the box. Release
height: the object's bottom ``drop_m`` above the floor, but never so low that the palm (70 mm above the
TCP, 168 mm wide along the jaw axis) drops below rim + ``palm_clear_m``; the resulting drop is reported. ``fits`` and
``reachable`` say whether the object (with jaw clearance) fits the opening and whether the target is in
the WorkspaceBox.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CELL_M = 0.010
WALL_LOW_M = 0.030
WALL_HIGH_M = 0.060
FLOOR_BAND_M = 0.025
DEFAULT_WALL_M = 0.005
# OpenArm v10 hand, from the collision meshes (hand.stl, finger.stl) at their URDF origins:
PALM_ABOVE_TCP_M = 0.070     # palm's lowest point above the TCP (hand z -0.0056 .. 0.0204, TCP at hand z 0.090)
PALM_HALF_Y_M = 0.0841       # palm half-width along the jaw (TCP +Y) axis
FINGER_OUT_M = 0.0283        # finger body outside each pad face, along the jaw axis
FINGER_HALF_X_M = 0.0305     # finger half-width across the jaw axis
REMOTE_DIMS_M = (0.114, 0.034, 0.0146)


@dataclass
class BoxGeometry:
    ok: bool
    reason: str
    center_xy: Tuple[float, float] = (float("nan"), float("nan"))
    yaw_rad: float = float("nan")              # long-axis direction in the table plane
    outer_lw_m: Tuple[float, float] = (float("nan"), float("nan"))
    opening_lw_m: Tuple[float, float] = (float("nan"), float("nan"))
    opening_corners_xy: List[List[float]] = field(default_factory=list)
    rim_z: float = float("nan")
    floor_z: float = float("nan")
    table_z: float = float("nan")
    wall_thickness_m: float = DEFAULT_WALL_M
    wall_apparent_mm: float = float("nan")
    floor_visible_share: float = float("nan")
    n_wall_cells: int = 0
    flap_points: Optional[np.ndarray] = None

    @property
    def height_m(self) -> float:
        return self.rim_z - self.table_z

    @property
    def depth_inside_m(self) -> float:
        return self.rim_z - self.floor_z

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("flap_points", None)
        d["height_mm"] = round(self.height_m * 1e3, 1)
        d["inside_depth_mm"] = round(self.depth_inside_m * 1e3, 1)
        d["yaw_deg"] = round(math.degrees(self.yaw_rad), 1)
        d["n_flap_points"] = 0 if self.flap_points is None else int(len(self.flap_points))
        return d


def _axes(yaw: float) -> Tuple[np.ndarray, np.ndarray]:
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])


def _local(xy: np.ndarray, c: Sequence[float], yaw: float) -> np.ndarray:
    a, b = _axes(yaw)
    d = np.asarray(xy, float) - np.asarray(c, float)
    return np.c_[d @ a, d @ b]


def perceive_box(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray, table_z: float, *,
                 wall_thickness_m: float = DEFAULT_WALL_M) -> BoxGeometry:
    import cv2

    from .grasp_sampler import mask_points

    P, _, _ = mask_points(np.asarray(depth, float), np.asarray(mask, bool), K, T_body_cam)
    if len(P) < 300:
        return BoxGeometry(False, f"too few box points ({len(P)})")
    h = P[:, 2] - table_z
    key = np.floor(P[:, :2] / CELL_M).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    lo = np.full(len(uniq), np.inf)
    hi = np.full(len(uniq), -np.inf)
    np.minimum.at(lo, inv, h)
    np.maximum.at(hi, inv, h)
    wall = (lo < WALL_LOW_M) & (hi > WALL_HIGH_M)
    if wall.sum() < 8:
        return BoxGeometry(False, f"no box walls found ({int(wall.sum())} wall cells): is it an open box standing on "
                                  "the table, and is the table height right?")
    # rim: per wall cell, 95th percentile of its heights
    tops = [np.percentile(h[inv == k], 95) for k in np.nonzero(wall)[0]]
    rim_h = float(np.median(tops))
    # outer rectangle from the LOWER half of the walls only: flaps hinge at the rim and never reach it
    low = wall[inv] & (h > 0.010) & (h < 0.5 * rim_h)
    if low.sum() < 50:
        low = wall[inv]
    (cx, cy), (w0, w1), ang = cv2.minAreaRect(P[low, :2].astype(np.float32))
    yaw = math.radians(ang)
    if float(w1) > float(w0):
        yaw += math.pi / 2
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    # extents: every wall-cell point up to the rim (+5 mm), in that frame. The head camera cannot see the lower
    # part of the far long wall (the near wall hides it), but it sees its upper part; flaps above the rim are cut.
    up = wall[inv] & (h <= rim_h + 0.005) & (h > 0.010)
    lw = _local(P[up, :2], (cx, cy), yaw)
    lo_e, hi_e = np.percentile(lw, 0.5, axis=0), np.percentile(lw, 99.5, axis=0)
    mid = 0.5 * (lo_e + hi_e)
    a0, b0 = _axes(yaw)
    cx, cy = (np.array([cx, cy]) + mid[0] * a0 + mid[1] * b0).tolist()
    L, W = float(hi_e[0] - lo_e[0]), float(hi_e[1] - lo_e[1])
    if W > L:
        L, W, yaw = W, L, (yaw + math.pi) % math.pi - math.pi / 2
    # apparent wall thickness: points of wall cells near each long side, spread across the side
    pw = P[wall[inv]]
    loc = _local(pw[:, :2], (cx, cy), yaw)
    app = []
    for axis, half in ((1, W / 2), (0, L / 2)):
        for s in (-1, 1):
            sel = np.abs(loc[:, axis] - s * half) < 0.02
            if sel.sum() > 30:
                app.append(float(np.percentile(loc[sel, axis], 90) - np.percentile(loc[sel, axis], 10)))
    t = float(wall_thickness_m)
    Li, Wi = L - 2 * t, W - 2 * t
    a, b = _axes(yaw)
    corners = [list(np.round(np.array([cx, cy]) + sx * Li / 2 * a + sy * Wi / 2 * b, 4))
               for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    la = _local(P[:, :2], (cx, cy), yaw)
    inside = (np.abs(la[:, 0]) < Li / 2 - 0.005) & (np.abs(la[:, 1]) < Wi / 2 - 0.005)
    fl = inside & (h < FLOOR_BAND_M)
    floor_h = float(np.median(h[fl])) if fl.sum() >= 30 else 0.0
    # floor visibility: share of the opening's 10 mm cells that hold floor points
    n_open = max(1, int((Li // CELL_M) * (Wi // CELL_M)))
    vis = len(np.unique(np.floor(P[fl, :2] / CELL_M).astype(np.int64), axis=0)) if fl.sum() else 0
    flaps = P[(~inside) & (h > WALL_LOW_M) & (~wall[inv])]
    reason = (f"open box {L * 1e3:.0f} x {W * 1e3:.0f} mm outer, rim {rim_h * 1e3:.0f} mm above the table, "
              f"yaw {math.degrees(yaw):.1f} deg")
    if fl.sum() < 30:
        reason += "; floor not seen: assumed at the table"
    return BoxGeometry(True, reason, (float(cx), float(cy)), float(yaw), (L, W), (Li, Wi), corners,
                       float(table_z + rim_h), float(table_z + floor_h), float(table_z), t,
                       float(np.median(app) * 1e3) if app else float("nan"), min(1.0, vis / n_open),
                       int(wall.sum()), flaps)


def box_collision_cuboids(box: BoxGeometry, *, flap_voxel_m: float = 0.02, name: str = "box") -> List[Dict[str, Any]]:
    """cuRobo cuboids (``{"name", "dims", "pose": [x, y, z, qw, qx, qy, qz]}``): four walls from the table to the
    rim, the flaps as voxels; the interior is free."""
    if not box.ok:
        return []
    L, W = box.outer_lw_m
    t = box.wall_thickness_m
    H = box.rim_z - box.table_z
    zc = box.table_z + H / 2
    qw, qz = math.cos(box.yaw_rad / 2), math.sin(box.yaw_rad / 2)
    a, b = _axes(box.yaw_rad)
    c = np.array(box.center_xy)
    out = []
    for nm, off, dims in (("long+", b * (W / 2 - t / 2), (L, t, H)), ("long-", -b * (W / 2 - t / 2), (L, t, H)),
                          ("short+", a * (L / 2 - t / 2), (t, W, H)), ("short-", -a * (L / 2 - t / 2), (t, W, H))):
        p = c + off
        out.append({"name": f"{name}_wall_{nm}", "dims": [float(v) for v in dims],
                    "pose": [float(p[0]), float(p[1]), float(zc), qw, 0.0, 0.0, qz]})
    if box.flap_points is not None and len(box.flap_points):
        k = np.unique(np.floor(box.flap_points / flap_voxel_m).astype(np.int64), axis=0)
        for i, kk in enumerate(k):
            cc = (kk + 0.5) * flap_voxel_m
            out.append({"name": f"{name}_flap_{i}", "dims": [flap_voxel_m] * 3,
                        "pose": [float(cc[0]), float(cc[1]), float(cc[2]), 1.0, 0.0, 0.0, 0.0]})
    return out


@dataclass
class PlaceTarget:
    ok: bool
    reason: str
    T_tcp: Optional[List[List[float]]] = None      # body frame, top-down, TCP +Y across the box
    T_pre: Optional[List[List[float]]] = None      # straight above, palm clear of the flaps
    release_z: float = float("nan")
    drop_mm: float = float("nan")
    fits: bool = False
    reachable: bool = False
    clearance_mm: Dict[str, float] = field(default_factory=dict)
    mode: str = ""                                 # "inside" | "above_rim"


def place_target(box: BoxGeometry, *, held_offset_m: float, object_dims_m: Sequence[float] = REMOTE_DIMS_M,
                 release_gap_m: float = 0.006, drop_m: float = 0.010, palm_clear_m: float = 0.020,
                 side_clear_m: float = 0.008, tip_clear_m: float = 0.010, pre_above_m: float = 0.08,
                 workspace: Any = None) -> PlaceTarget:
    """Where to release an object held top-down across its width (see module doc).

    ``held_offset_m``: TCP height above the object's bottom while held (grasp TCP z - support z at grasp).
    Modes: ``inside`` when the open fingers fit the opening across with ``side_clear_m`` a side (release low,
    the palm kept above the rim); ``above_rim`` when only the object fits: the fingertips stay
    ``tip_clear_m`` above the rim and the object drops in (the drop is reported).
    """
    if not box.ok:
        return PlaceTarget(False, f"no box: {box.reason}")
    L_obj, W_obj, _ = (float(v) for v in object_dims_m)
    Li, Wi = box.opening_lw_m
    across = W_obj + release_gap_m + 2 * FINGER_OUT_M     # fingers' span across the box at release
    along = max(L_obj, 2 * FINGER_HALF_X_M)
    cl = {"object_along_mm": (Li - L_obj) / 2 * 1e3, "object_across_mm": (Wi - W_obj) / 2 * 1e3,
          "fingers_along_mm": (Li - along) / 2 * 1e3, "fingers_across_mm": (Wi - across) / 2 * 1e3}
    c_mm = side_clear_m * 1e3
    obj_fits = cl["object_along_mm"] >= c_mm and cl["object_across_mm"] >= c_mm
    fingers_fit = cl["fingers_along_mm"] >= c_mm and cl["fingers_across_mm"] >= c_mm
    from .table_guard import FINGERTIP_Z, TIP_RADIUS

    if fingers_fit:
        mode = "inside"
        z_drop = box.floor_z + drop_m + held_offset_m
        z_palm = box.rim_z + palm_clear_m - PALM_ABOVE_TCP_M
        if 2 * PALM_HALF_Y_M + 2 * side_clear_m < Wi:
            z_palm = -np.inf                              # the palm fits inside too: no palm limit
        z = float(max(z_drop, z_palm))
    else:
        mode = "above_rim"
        z = float(box.rim_z + tip_clear_m + FINGERTIP_Z + TIP_RADIUS)
    drop = (z - held_offset_m - box.floor_z) * 1e3
    a, b = _axes(box.yaw_rad)
    T = np.eye(4)
    T[:3, 1] = [b[0], b[1], 0.0]                          # jaws close across the box short axis
    T[:3, 2] = [0.0, 0.0, -1.0]                           # approach down
    T[:3, 0] = np.cross(T[:3, 1], T[:3, 2])
    T[:3, 3] = [box.center_xy[0], box.center_xy[1], z]
    Tp = T.copy()
    Tp[2, 3] = max(z, box.rim_z + palm_clear_m) + pre_above_m
    reach, why = True, []
    if workspace is not None:
        for nm, M in (("release", T), ("pre-place", Tp)):
            r = workspace.reject_reason(M[:3, 3])
            if r:
                reach = False
                why.append(f"{nm} {r}")
    msg = []
    if not obj_fits:
        msg.append(f"does not fit: opening {Li * 1e3:.0f} x {Wi * 1e3:.0f} mm, object {L_obj * 1e3:.0f} x "
                   f"{W_obj * 1e3:.0f} mm + {c_mm:.0f} mm each side")
    if not reach:
        msg.append("out of reach: " + "; ".join(why))
    ok = obj_fits and reach
    if obj_fits:
        msg.append(f"{mode}: release at ({T[0, 3]:.3f}, {T[1, 3]:.3f}, {z:.3f}) m, object {drop:.0f} mm above the floor"
                   + ("" if fingers_fit else f" (open fingers need {across * 1e3:.0f} mm across, opening "
                                             f"{Wi * 1e3:.0f} mm: released with the fingertips above the rim)"))
    return PlaceTarget(ok, "; ".join(msg), T.tolist(), Tp.tolist(), z, drop, obj_fits, reach,
                       {k: round(v, 1) for k, v in cl.items()}, mode)


# ------------------------------------------------------------------ planner contract (Mira, D13)
def box_contract(box: BoxGeometry) -> Dict[str, Any]:
    """``RealBackend.box_geometry(container_id)`` dict (docs/DECISIONS.md D13)."""
    if not box.ok:
        raise ValueError(f"no box geometry: {box.reason}")
    return {"centre_xyz": [box.center_xy[0], box.center_xy[1], box.rim_z], "yaw_rad": box.yaw_rad,
            "inner_l_m": box.opening_lw_m[0], "inner_w_m": box.opening_lw_m[1], "wall_m": box.wall_thickness_m,
            "floor_z": box.floor_z, "rim_z": box.rim_z}


def placed_check(box: BoxGeometry, obj_points_body: Optional[np.ndarray], *, margin_m: float = 0.0,
                 min_points: int = 30) -> Dict[str, Any]:
    """``RealBackend.placed_check`` verdict from a capture taken after the release.

    ``inside``: True when the object's points (body frame) lie inside the opening (>= 80 %) and below the rim;
    False when it is seen and not inside; None when it is not seen (the near wall hides about half of the
    floor from the head camera, so an object deep in the box can be invisible: not observed, not a failure).
    """
    if not box.ok:
        return {"inside": None, "reason": f"no box geometry: {box.reason}"}
    if obj_points_body is None or len(obj_points_body) < min_points:
        return {"inside": None, "reason": "object not seen after the release (hidden by the box wall or gone)"}
    P = np.asarray(obj_points_body, float)
    loc = _local(P[:, :2], box.center_xy, box.yaw_rad)
    Li, Wi = box.opening_lw_m
    inxy = (np.abs(loc[:, 0]) <= Li / 2 + margin_m) & (np.abs(loc[:, 1]) <= Wi / 2 + margin_m)
    share = float(inxy.mean())
    top = float(np.percentile(P[:, 2], 90))
    inside = share >= 0.8 and top <= box.rim_z + 0.005
    return {"inside": bool(inside), "share_in_opening": round(share, 3), "object_top_z": round(top, 4),
            "rim_z": round(box.rim_z, 4),
            "reason": (f"{share * 100:.0f} % of the object inside the opening, top {(top - box.floor_z) * 1e3:.0f} mm "
                       f"above the box floor")}
