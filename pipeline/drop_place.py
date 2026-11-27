"""Drop placement: release a held object from above a box opening and predict where it lands.

Used when the hand cannot reach a top-down release over the box centre (the user's rule for the
2026-11-27 scene: "drop object from above if it doesn't reach the coordinates"). The release may
be anywhere over the opening, higher above the rim, at any gripper yaw, and with the tool tilted.

Fall model (planning assumption, not measured on this robot):

* the fingers open symmetrically and the object starts at rest, so it falls straight down with
  the orientation it had at release (no throw, no spin);
* it first touches the floor at its LOWEST bottom corner A and rotates about A until its bottom
  face is flat, without sliding (``settled_footprint``). With no tilt this is the vertical
  projection; with a tilt the settled footprint reaches past the projection on the high side by
  up to ``L (1 - cos pitch)`` along the object and ``W (1 - cos roll)`` across it;
* bounce and slide after impact are NOT modelled: the required wall margin
  (``place_box.MIN_OPENING_MARGIN_M``, 10 mm) is what covers them;
* roll is limited to ``MAX_ROLL_DEG`` so the object lands on its bottom face, not its side
  (it tips back flat while its CoM is over the bottom face: roll < atan(W / H), 67 deg for the remote).

A drop target is accepted only if (1) the whole object at release, all eight corners, is over the
opening with the margin, (2) its lowest point is ``RIM_CLEAR_M`` above the rim, so nothing touches a
wall on the way down, and (3) the settled footprint clears every inner wall by the margin. Reach,
droop, the guards and the motion plan are checked downstream exactly as for any place target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

RIM_CLEAR_M = 0.005          # lowest point of the object over the rim at release (= place_box.RIM_RELEASE_ABOVE_M)
MAX_ROLL_DEG = 45.0          # about the object's long axis (tool X)
MAX_PITCH_DEG = 30.0         # about the jaw axis (tool Y)


def _Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def tilted_tool(xyz: Sequence[float], yaw: float, roll: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    """Top-down tool (``place_box.top_down``) at ``yaw``, then rolled about tool X, pitched about tool Y."""
    T = np.eye(4)
    T[:3, :3] = _Rz(yaw) @ np.diag([1.0, -1.0, -1.0]) @ _Rx(roll) @ _Ry(pitch)
    T[:3, 3] = [float(v) for v in xyz]
    return T


def object_corners(T_obj: np.ndarray, dims: Sequence[float]) -> np.ndarray:
    L, W, H = (float(v) for v in dims)
    loc = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return loc @ T_obj[:3, :3].T + T_obj[:3, 3]


def object_bottom_axis(T_obj: np.ndarray) -> int:
    """Index (0..2, sign) of the object axis that points most nearly down: its 'bottom' face normal."""
    R = T_obj[:3, :3]
    return int(np.argmax(np.abs(R[2, :])))


def settled_footprint(T_obj: np.ndarray, dims: Sequence[float]) -> Dict[str, Any]:
    """Where the object comes to rest after a free fall from ``T_obj`` (see the module doc).

    The face that ends on the floor is the one whose normal is closest to straight down at release.
    Returns the four settled corners (xy), the contact corner and the settled centre and yaw."""
    T = np.asarray(T_obj, dtype=np.float64)
    R = T[:3, :3]
    dims = np.asarray(dims, dtype=np.float64)
    k = object_bottom_axis(T)                       # the face normal along object axis k ends down
    s_down = -1.0 if R[2, k] > 0 else 1.0           # +axis k points up -> the bottom face is at -k
    a, b = [i for i in range(3) if i != k]          # in-face axes
    corners = []
    for sa in (-1, 1):
        for sb in (-1, 1):
            loc = np.zeros(3)
            loc[k] = s_down * dims[k] / 2
            loc[a], loc[b] = sa * dims[a] / 2, sb * dims[b] / 2
            corners.append((R @ loc + T[:3, 3], sa, sb))
    A, sa, sb = min(corners, key=lambda c: c[0][2])     # first contact
    # rotated flat about A: the in-face axes become horizontal, keeping their horizontal directions
    def hdir(i: int, sign: float) -> np.ndarray:
        v = R[:, i] * sign
        h = np.array([v[0], v[1]])
        n = float(np.linalg.norm(h))
        return h / n if n > 1e-9 else np.zeros(2)
    ua = hdir(a, -sa)                                   # from A toward the far side along axis a
    ub = hdir(b, -sb)
    if not ua.any() or not ub.any():                    # degenerate (an in-face axis vertical): no settled model
        return {"ok": False, "reason": "object stands on end; no settled model"}
    # keep the settled rectangle orthogonal: ub perpendicular to ua, on ub's side
    ub2 = np.array([-ua[1], ua[0]])
    ub2 = ub2 if float(ub2 @ ub) >= 0 else -ub2
    A2 = A[:2]
    pa, pb = dims[a], dims[b]
    sc = [A2, A2 + pa * ua, A2 + pa * ua + pb * ub2, A2 + pb * ub2]
    centre = A2 + 0.5 * pa * ua + 0.5 * pb * ub2
    long_dir = ua if pa >= pb else ub2
    return {"ok": True, "corners_xy": np.asarray(sc), "contact": A, "centre_xy": centre,
            "yaw": math.atan2(long_dir[1], long_dir[0]), "face_axis": k,
            "flat_extent_m": (float(pa), float(pb))}


def opening_margin_points(box: Any, pts_xy: np.ndarray) -> float:
    """Smallest distance from any point to the inner walls (negative: outside the opening)."""
    p = np.atleast_2d(np.asarray(pts_xy, dtype=np.float64))[:, :2] - np.asarray(box.centre_xyz[:2])
    local = p @ _Rz(box.yaw_rad)[:2, :2]
    return float(min(np.min(box.inner_l_m / 2 - np.abs(local[:, 0])), np.min(box.inner_w_m / 2 - np.abs(local[:, 1]))))


@dataclass
class DropEval:
    ok: bool
    margin_m: float                 # min(release projection, settled footprint) clearance to the inner walls
    release_margin_m: float
    settled_margin_m: float
    lowest_above_rim_m: float
    settled_centre_xy: Tuple[float, float]
    settled_yaw: float
    drop_m: float                   # lowest point at release down to the floor
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "margin_mm": round(self.margin_m * 1e3, 1),
                "release_margin_mm": round(self.release_margin_m * 1e3, 1),
                "settled_margin_mm": round(self.settled_margin_m * 1e3, 1),
                "lowest_above_rim_mm": round(self.lowest_above_rim_m * 1e3, 1),
                "settled_centre_xy": [round(float(v), 4) for v in self.settled_centre_xy],
                "settled_yaw_deg": round(math.degrees(self.settled_yaw), 1),
                "drop_mm": round(self.drop_m * 1e3, 1), "reason": self.reason}


def evaluate_drop(box: Any, T_obj: np.ndarray, dims: Sequence[float], *, min_margin_m: float = 0.010,
                  rim_clear_m: float = RIM_CLEAR_M) -> DropEval:
    """Release-time and settled-footprint clearance of a drop from object pose ``T_obj``."""
    C = object_corners(T_obj, dims)
    rel = opening_margin_points(box, C[:, :2])
    low = float(C[:, 2].min())
    st = settled_footprint(T_obj, dims)
    if not st.get("ok"):
        return DropEval(False, -1.0, rel, -1.0, low - box.rim_z, (float("nan"),) * 2, 0.0, low - box.floor_z, st["reason"])
    sm = opening_margin_points(box, st["corners_xy"])
    m = min(rel, sm)
    why = []
    if low - box.rim_z < rim_clear_m - 1e-9:
        why.append(f"lowest point {(low - box.rim_z) * 1e3:+.1f} mm over the rim (need {rim_clear_m * 1e3:.0f})")
    if rel < min_margin_m:
        why.append(f"object over the opening by {rel * 1e3:+.1f} mm at release (need {min_margin_m * 1e3:.0f})")
    if sm < min_margin_m:
        why.append(f"settled footprint {sm * 1e3:+.1f} mm from a wall (need {min_margin_m * 1e3:.0f})")
    return DropEval(not why, m, rel, sm, low - box.rim_z, tuple(float(v) for v in st["centre_xy"]), st["yaw"],
                    low - box.floor_z, "; ".join(why))


@dataclass
class DropTarget:
    T_release: np.ndarray           # TCP
    T_pre: np.ndarray               # TCP, straight above the release
    yaw: float
    roll: float
    pitch: float
    T_obj: np.ndarray
    drop: DropEval

    def to_dict(self) -> Dict[str, Any]:
        return {"release_tcp": [round(float(v), 4) for v in self.T_release[:3, 3]],
                "pre_tcp": [round(float(v), 4) for v in self.T_pre[:3, 3]],
                "yaw_deg": round(math.degrees(self.yaw), 1), "roll_deg": round(math.degrees(self.roll), 1),
                "pitch_deg": round(math.degrees(self.pitch), 1),
                "object_centre": [round(float(v), 4) for v in self.T_obj[:3, 3]], "drop": self.drop.to_dict()}


def candidate_drops(box: Any, held: Any, *, yaws_deg: Iterable[float] = (-20, -10, 0, 10, 20),
                    rolls_deg: Iterable[float] = (0, 15, -15, 30, -30, 45, -45),
                    pitches_deg: Iterable[float] = (0, 10, -10, 20, -20),
                    lifts_m: Iterable[float] = (0.0, 0.02, 0.04, 0.07, 0.10),
                    step_m: float = 0.02, min_margin_m: float = 0.010, pre_above_m: float = 0.08,
                    keep_misses: bool = False) -> List[DropTarget]:
    """Every drop over the opening the geometry allows, best clearance first.

    Object centre on a ``step_m`` grid over the opening; object yaw = box yaw + ``yaws_deg`` (and the
    180 deg twins); the tool rolled/pitched as given; the object's lowest point ``RIM_CLEAR_M`` +
    ``lifts_m`` over the rim. The TCP follows from the held object's pose in the hand. With
    ``keep_misses`` the ones that fail the geometry are returned too (for the nearest-miss report)."""
    out: List[DropTarget] = []
    dims = (held.length, held.width, held.height)
    T_obj_tcp = np.asarray(held.T_obj_tcp, dtype=np.float64)
    T_tcp_obj = np.linalg.inv(T_obj_tcp)
    Rb = _Rz(box.yaw_rad)
    hx = box.inner_l_m / 2 - min_margin_m
    hy = box.inner_w_m / 2 - min_margin_m
    xs = np.arange(-hx, hx + 1e-9, step_m)
    ys = np.arange(-hy, hy + 1e-9, step_m / 2)
    for yd in yaws_deg:
        for twin in (0.0, math.pi):
            yaw = box.yaw_rad + math.radians(yd) + twin
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            for rd in rolls_deg:
                for pd in pitches_deg:
                    # tool at the origin with this orientation -> object pose relative to it
                    Tt = tilted_tool((0.0, 0.0, 0.0), yaw, math.radians(rd), math.radians(pd))
                    To0 = Tt @ T_obj_tcp
                    low0 = float(object_corners(To0, dims)[:, 2].min())
                    for lx in xs:
                        for ly in ys:
                            c = Rb[:2, :2] @ np.array([lx, ly]) + np.asarray(box.centre_xyz[:2])
                            for lift in lifts_m:
                                z_low = box.rim_z + RIM_CLEAR_M + float(lift)
                                To = To0.copy()
                                To[:3, 3] = [c[0], c[1], To0[2, 3] + (z_low - low0)]
                                ev = evaluate_drop(box, To, dims, min_margin_m=min_margin_m)
                                if not ev.ok and not keep_misses:
                                    continue
                                T_rel = To @ T_tcp_obj
                                T_pre = T_rel.copy()
                                T_pre[2, 3] += pre_above_m
                                out.append(DropTarget(T_rel, T_pre, yaw, math.radians(rd), math.radians(pd), To, ev))
    out.sort(key=lambda d: (-d.drop.margin_m, d.drop.drop_m, abs(d.roll) + abs(d.pitch)))
    return out


__all__ = ["tilted_tool", "object_corners", "settled_footprint", "evaluate_drop", "candidate_drops", "DropEval",
           "DropTarget", "opening_margin_points", "RIM_CLEAR_M", "MAX_ROLL_DEG", "MAX_PITCH_DEG"]


# --------------------------------------------------------------------------- reach map + targets
REACH_MAP = __import__("pathlib").Path(__file__).resolve().parents[1] / "docs" / "drop_search" / "left_reach_map_1127.json"


# A keyed map is used only for the box pose it was built for: the same tolerances as the scene cache
# (``scene_cache``: 3 mm position, 2 deg yaw, 3 mm top), which cover the session box's frame-to-frame scatter.
BOX_KEY_TOL = {"xy_m": 0.003, "yaw_deg": 2.0, "rim_m": 0.003}


def box_key(box: Any) -> Dict[str, float]:
    c = np.asarray(box.centre_xyz, dtype=np.float64)
    return {"x": round(float(c[0]), 4), "y": round(float(c[1]), 4), "yaw_deg": round(math.degrees(float(box.yaw_rad)), 2),
            "rim_z": round(float(box.rim_z), 4), "inner_l": round(float(box.inner_l_m), 4),
            "inner_w": round(float(box.inner_w_m), 4)}


def box_key_matches(a: Optional[Dict[str, float]], b: Optional[Dict[str, float]]) -> bool:
    if not a or not b:
        return False
    dyaw = (a["yaw_deg"] - b["yaw_deg"] + 90.0) % 180.0 - 90.0          # a box is symmetric under 180 deg
    return (math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= BOX_KEY_TOL["xy_m"]
            and abs(dyaw) <= BOX_KEY_TOL["yaw_deg"] and abs(a["rim_z"] - b["rim_z"]) <= BOX_KEY_TOL["rim_m"])


def load_reach_map(path: Any = None, box: Any = None, info: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Release TCP orientations/positions the offline search found reachable (droop-compensated IK,
    release guard, held-object clearance, pre-release). A prior only: every entry is re-checked online.

    Maps that carry a ``box_key`` are used only when ``box`` matches it, and then alone; legacy maps (no key)
    only when no keyed map matches. ``info`` gets {"keyed_map": file name or None}."""
    import json
    from pathlib import Path

    if path is not None:
        p = Path(path)
        return list(json.loads(p.read_text()).get("entries", [])) if p.exists() else []
    files = sorted(REACH_MAP.parent.glob("left_reach_map_*.json"))    # every offline map (one per box position)
    key = tuple((str(p), p.stat().st_mtime) for p in files)
    if _MAP_CACHE.get("key") != key:
        maps = [(p.name, json.loads(p.read_text())) for p in files]
        _MAP_CACHE.update(key=key, maps=maps)
    out: List[Dict[str, Any]] = []
    bk = None if box is None else box_key(box)
    hit = None
    legacy: List[Dict[str, Any]] = []
    for name, m in _MAP_CACHE["maps"]:
        if m.get("box_key") is None:
            legacy += list(m.get("entries", []))
        elif bk is not None and box_key_matches(bk, m["box_key"]) and hit is None:
            out += list(m.get("entries", []))
            hit = name
    if hit is None:
        # no map for THIS box pose: the legacy (unkeyed) maps are a prior from other box poses. Their drops can fit
        # this opening yet descend along its walls (17:55: -3.2 mm into the near wall), so they are used only
        # when no keyed map matches.
        out = legacy
    if info is not None:
        info["keyed_map"] = hit
    return out


_MAP_CACHE: Dict[str, Any] = {}


def target_key(T_release: np.ndarray) -> Tuple[float, ...]:
    """A release TCP pose rounded to 5 mm / ~3 deg: the identity of a reach-map entry across trials."""
    T = np.asarray(T_release, dtype=np.float64)
    return tuple(np.round(T[:3, 3] / 0.005).astype(int).tolist()) + tuple(np.round(T[:3, :3].ravel() * 20).astype(int).tolist())


def drop_targets(box: Any, held: Any, *, reach_map: Optional[List[Dict[str, Any]]] = None,
                 min_margin_m: float = 0.010, pre_above_m: float = 0.08, limit: int = 12,
                 prior: Optional[Dict[Any, Dict[str, int]]] = None, zone: Any = None) -> List[Any]:
    """Drop ``place_box.PlaceTarget`` s for THIS box and THIS held object, best first.

    Candidates are the reach map's release TCP poses (orientation + position). For each, the held
    object's pose follows from this grasp (``held.T_obj_tcp``) and the drop is evaluated against this
    box (``evaluate_drop``); the geometry-valid ones are ranked by wall margin (5 mm bins), then the
    shortest drop, then the least tilt. If the map is empty or none fits this box, candidates come
    from the full geometric search (``candidate_drops``), ranked the same way: reach is then decided
    by the planner's own checks."""
    from .place_box import PlaceTarget

    dims = (held.length, held.width, held.height)
    T_obj_tcp = np.asarray(held.T_obj_tcp, dtype=np.float64)

    def in_zone(T: np.ndarray) -> bool:
        """``zone``: keep only drops whose release AND pre-release TCP are inside it, BEFORE the top-``limit``
        cut (else out-of-zone drops with larger margins fill the list and in-zone ones are never tried).
        The planner still checks every target against the zone; this only orders the search."""
        if zone is None:
            return True
        p = np.asarray(T, dtype=np.float64)[:3, 3]
        return bool(zone.contains(p) and zone.contains(p + np.array([0.0, 0.0, pre_above_m])))

    rows = []
    info: Dict[str, Any] = {}
    for e in (load_reach_map(box=box, info=info) if reach_map is None else reach_map):
        T = np.asarray(e["T_release"], dtype=np.float64).reshape(4, 4)
        To = T @ T_obj_tcp
        ev = evaluate_drop(box, To, dims, min_margin_m=min_margin_m)
        if ev.ok and in_zone(T):
            rows.append((T, To, ev, float(e.get("yaw", 0.0)), float(e.get("roll", 0.0)), float(e.get("pitch", 0.0)), "reach_map"))
    if not rows:
        cands = [d for d in candidate_drops(box, held, min_margin_m=min_margin_m, pre_above_m=pre_above_m)
                 if in_zone(d.T_release)]
        for d in cands[: 50 * limit]:
            rows.append((d.T_release, d.T_obj, d.drop, d.yaw, d.roll, d.pitch, "geometric_search"))
    drop_targets.last_info = {"keyed_map": info.get("keyed_map"), "source": rows[0][6] if rows else None}
    # ``prior``: what full planning made of each release pose earlier in this session (same scene, every
    # trial still plans and checks everything). Poses that planned before go first, poses that only ever
    # failed go last; the geometry decides within each group.
    def plan_rank(T: np.ndarray) -> float:
        """0 (always planned) .. 1 (never tried) .. 2 (only ever failed): by the share that failed."""
        st = (prior or {}).get(target_key(T))
        if not st:
            return 1.0
        ok, bad = st.get("ok", 0), st.get("fail", 0)
        return 2.0 if ok == 0 else round(bad / float(ok + bad), 1)
    rows.sort(key=lambda r: (plan_rank(r[0]), -round(r[2].margin_m / 0.005), r[2].drop_m, abs(r[4]) + abs(r[5])))
    out = []
    for T, To, ev, yaw, roll, pitch, src in rows[:limit]:
        Tp = T.copy()
        Tp[2, 3] += pre_above_m
        low = float(object_corners(To, dims)[:, 2].min())
        out.append(PlaceTarget(yaw, Tp, T, ev.margin_m, low,
                               f"drop ({src}): roll {math.degrees(roll):.0f}, pitch {math.degrees(pitch):.0f} deg, "
                               f"{ev.drop_m * 1e3:.0f} mm fall", kind="drop",
                               drop={**ev.to_dict(), "roll_deg": round(math.degrees(roll), 1),
                                     "pitch_deg": round(math.degrees(pitch), 1), "source": src}))
    return out


__all__ += ["load_reach_map", "drop_targets", "target_key", "REACH_MAP"]
