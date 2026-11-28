"""Layout preflight: one plain verdict before any trial of a session (planning only; nothing moves).

Run at the start of every session on its fresh init captures:

1. **Seen?** Image brightness, and the remote and the box segmented.
2. **Table?** The session table init (``pickplace_perception.table_init``, 3 mm spread; not loosened).
3. **Where?** Remote footprint, session box, remote -> box gap, desk edge beyond the remote.
4. **Fits?** One planning-only trial through the existing planners (grasp + drop, every guard). Every planned
   pose (grasp TCP, carry via, pre-release, release) must be inside the stock zone, or inside the approved
   extension, with at least ``MIN_LIMIT_MARGIN_M`` to every limit.

The verdict is ``OK`` or ``NOT OK`` with the smallest move that would fix it, in user terms. Every move is an
**estimate** from the measured geometry (``checked: False``) unless it was re-run on a rendered scene.
No limit is defined here: the zones, guards and clearances are the planners' own.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

MIN_LIMIT_MARGIN_M = 0.005      # every pose this far inside every zone limit (Bunty, 2026-11-27)
MIN_MEAN_BRIGHTNESS = 60.0      # below this the detector found nothing at 18:13 (mean ~20 of 255)
NUDGE_GAP_M = 0.060             # skills.NUDGE_NOT_NEEDED_GAP_M: closer than this the plan would push the remote
PHANTOM_PTS_MAX = 500           # false depth points 8-20 mm over the desk within 3 cm of the remote: grasp-blocking
                                # frames had 915-960, passing frames 0-282 (one passed at 615) (log 18:00)
BOX_SIZE_TOL_MM = 20.0          # session frames disagreeing this much about the box = misread
RELEASE_INSET_M = 0.022         # held remote: 10 mm wall margin + pads >= 12 mm from its end (log 17:10)
PRE_ABOVE_RIM_M = 0.08 + 0.005 + 0.013   # pre-release over the rim: 80 mm + rim clearance + object bottom below TCP


def _cm(m: float) -> str:
    return f"~{max(1, math.ceil(abs(m) * 100))} cm"


def zone_margins(poses: Dict[str, Sequence[float]], zone: Any) -> Dict[str, Any]:
    """Per pose and axis: distance to the nearer limit (m; negative = outside)."""
    out: Dict[str, Any] = {}
    for name, p in poses.items():
        if p is None:
            continue
        x, y, z = (float(v) for v in p)
        out[name] = {"x": min(x - zone.xmin, zone.xmax - x), "y": min(y - zone.ymin, zone.ymax - y),
                     "z": min(z - zone.zmin, zone.zmax - z)}
    mins = {a: min((m[a] for m in out.values()), default=None) for a in "xyz"}
    return {"per_pose": out, "min": mins}


def trial_poses(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The planned TCP targets of a trial record (``scripts/pick_place_trials.py``)."""
    g = (rec.get("grasp") or {}).get("tcp_xyz")
    p = rec.get("place") or {}
    t = p.get("target") or {}
    via = None
    for e in p.get("tried") or []:
        if e.get("release_tcp") == t.get("release_tcp") and e.get("via_tcp"):
            via = e["via_tcp"]
    return {"grasp": g, "carry_via": via, "pre_release": t.get("pre_tcp"), "release": t.get("release_tcp")}


def drop_zone_shift(box: Any, zone: Any) -> Dict[str, Any]:
    """Smallest box translation (x, y) that puts a release point >= RELEASE_INSET_M inside the opening AND
    >= MIN_LIMIT_MARGIN_M inside the zone in x/y; plus the z verdict from the rim. Geometry only (an estimate:
    reach is decided by the planners)."""
    c = np.asarray(box.centre_xyz[:2], dtype=np.float64)
    yaw = float(box.yaw_rad)
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    ay = np.array([-ax[1], ax[0]])
    hl = box.inner_l_m / 2 - RELEASE_INSET_M
    hw = box.inner_w_m / 2 - RELEASE_INSET_M
    m = MIN_LIMIT_MARGIN_M
    zx = (zone.xmin + m, zone.xmax - m)
    zy = (zone.ymin + m, zone.ymax - m)
    best = None
    if hl > 0 and hw > 0:
        # release region: the inset opening; sample it and find the smallest shift into the zone rectangle
        us = np.linspace(-hl, hl, 25)
        vs = np.linspace(-hw, hw, 9)
        pts = np.array([c + u * ax + v * ay for u in us for v in vs])
        dx = np.where(pts[:, 0] < zx[0], zx[0] - pts[:, 0], np.where(pts[:, 0] > zx[1], zx[1] - pts[:, 0], 0.0))
        dy = np.where(pts[:, 1] < zy[0], zy[0] - pts[:, 1], np.where(pts[:, 1] > zy[1], zy[1] - pts[:, 1], 0.0))
        k = int(np.argmin(np.hypot(dx, dy)))
        best = (float(dx[k]), float(dy[k]))
    pre_z = float(box.rim_z) + PRE_ABOVE_RIM_M
    return {"shift_xy_m": best, "pre_release_z_min_m": round(pre_z, 4),
            "z_over_m": round(max(0.0, pre_z - (zone.zmax - m)), 4)}


def reach_shift(box: Any, zone: Any, min_points: int = 20, step_m: float = 0.01,
                max_m: float = 0.12) -> Optional[Dict[str, Any]]:
    """Smallest box translation after which at least ``min_points`` release positions the left arm has REACHED
    in the stored drop maps (droop-compensated IK + release guard, at this rim height +-30 mm) fall inside the
    box's inset opening and inside the zone with the 5 mm margin. An estimate: the maps are of other box poses."""
    from . import drop_place as DP

    DP.load_reach_map()                        # fills the file cache
    pts = []
    for _name, m in DP._MAP_CACHE.get("maps", []):
        for e in m.get("entries", []):
            T = np.asarray(e["T_release"], dtype=np.float64).reshape(4, 4)
            pts.append(T[:3, 3])
    if not pts:
        return None
    P = np.asarray(pts)
    rim = float(box.rim_z)
    P = P[(P[:, 2] > rim) & (P[:, 2] < rim + 0.06)]
    m = MIN_LIMIT_MARGIN_M
    P = P[(P[:, 0] >= zone.xmin + m) & (P[:, 0] <= zone.xmax - m) & (P[:, 1] >= zone.ymin + m) & (P[:, 1] <= zone.ymax - m)
          & (P[:, 2] + 0.08 <= zone.zmax - m)]
    if len(P) == 0:
        return None
    yaw = float(box.yaw_rad)
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    ay = np.array([-ax[1], ax[0]])
    hl, hw = box.inner_l_m / 2 - RELEASE_INSET_M, box.inner_w_m / 2 - RELEASE_INSET_M
    c0 = np.asarray(box.centre_xyz[:2], dtype=np.float64)
    best = None
    ks = np.arange(-max_m, max_m + 1e-9, step_m)
    for dx in ks:
        for dy in ks:
            d = P[:, :2] - (c0 + [dx, dy])
            n = int(((np.abs(d @ ax) <= hl) & (np.abs(d @ ay) <= hw)).sum())
            if n >= min_points and (best is None or math.hypot(dx, dy) < math.hypot(*best["shift_xy_m"]) - 1e-9):
                best = {"shift_xy_m": (float(dx), float(dy)), "reached_points": n}
    return best


OK_LAYOUTS = Path(__file__).resolve().parents[1] / "docs" / "layout_ok.json"


def record_ok(meas: Dict[str, Any], session: str, path: Path = OK_LAYOUTS) -> None:
    """Remember a layout that passed the preflight (box and remote poses), for later suggestions."""
    hist = json.loads(path.read_text()) if path.exists() else []
    hist.append({"session": session, "box": meas.get("box"), "remote": meas.get("remote")})
    path.write_text(json.dumps(hist, indent=1))


def known_box_size(path: Path = OK_LAYOUTS) -> Optional[Sequence[float]]:
    """Inner length x width (mm) of the box in the latest layout that passed, if any."""
    if not path.exists():
        return None
    for h in reversed(json.loads(path.read_text())):
        if (h.get("box") or {}).get("inner_lw_mm"):
            return h["box"]["inner_lw_mm"]
    return None


def nearest_ok_box_shift(box: Any, path: Path = OK_LAYOUTS) -> Optional[Dict[str, Any]]:
    """Translation from this box to the nearest box pose that passed a preflight (same box size +-15 mm)."""
    if not path.exists():
        return None
    c = np.asarray(box.centre_xyz[:2], dtype=np.float64)
    best = None
    for h in json.loads(path.read_text()):
        b = h.get("box") or {}
        if not b or abs(b["inner_lw_mm"][0] - box.inner_l_m * 1e3) > 15 or abs(b["rim_z"] - box.rim_z) > 0.015:
            continue
        d = np.asarray(b["centre_xy"]) - c
        if best is None or np.linalg.norm(d) < np.linalg.norm(best["shift_xy_m"]):
            best = {"shift_xy_m": (float(d[0]), float(d[1])), "session": h.get("session")}
    return best


def describe_shift(what: str, dx: float, dy: float) -> List[str]:
    """Body frame: +x is away from the robot, +y is the robot's left."""
    out = []
    if abs(dx) >= 0.005:
        out.append(f"move the {what} {_cm(dx)} {'away from the robot' if dx > 0 else 'toward the robot'}")
    if abs(dy) >= 0.005:
        out.append(f"move the {what} {_cm(dy)} {'to the robot’s left' if dy > 0 else 'to the robot’s right'}")
    return out


def verdict(meas: Dict[str, Any], rec: Optional[Dict[str, Any]], zones: Dict[str, Any], box: Any = None,
            ) -> Dict[str, Any]:
    """meas: from :func:`measure`; rec: the planning-only trial; zones: {"stock": WorkspaceBox, "extension": ...}."""
    reasons: List[str] = []
    moves: List[str] = []
    if meas.get("dark"):
        return {"ok": False, "verdict": "NOT OK", "reasons": [meas["dark"]],
                "moves": ["switch the room lights on"], "estimate": False}
    fx = meas.get("fixed_table_check") or {}
    if fx.get("ok") is False:
        return {"ok": False, "verdict": "NOT OK", "reasons": [f"table check against the touched plane: {fx.get('reason')}"],
                "moves": ["nothing to move: the camera's table disagrees with the touched table plane; check the camera "
                          "(exposure, mount) or re-do the touch-off"], "estimate": False}
    if not meas.get("table_ok", True):
        return {"ok": False, "verdict": "NOT OK", "reasons": [f"table check refused: {meas.get('table_reason')}"],
                "moves": ["keep the desk clear and still; if it repeats, a matte textured mat under the work area "
                          "(the white desk gives the depth camera no texture)"], "estimate": True}
    for k in ("remote", "box"):
        if not meas.get(k):
            return {"ok": False, "verdict": "NOT OK", "reasons": [f"no {k} seen"],
                    "moves": [f"put the {k} back in view"], "estimate": False}
    gap = meas.get("gap_remote_box_m")
    if gap is not None and gap < NUDGE_GAP_M:
        reasons.append(f"remote {gap * 1e3:.0f} mm from the box (needs {NUDGE_GAP_M * 1e3:.0f} mm; the plan would push it)")
        moves.append(f"move the remote {_cm(NUDGE_GAP_M - gap + 0.005)} further from the box")
    zone_res: Dict[str, Any] = {}
    ok_zone = None
    if rec is not None:
        poses = trial_poses(rec)
        for zn, z in zones.items():
            zm = zone_margins(poses, z)
            inside = rec.get("ok") and all(v is not None and v >= MIN_LIMIT_MARGIN_M for v in zm["min"].values())
            zone_res[zn] = {**zm, "fits_with_margin": bool(inside), "zone": z.name}
            if inside and ok_zone is None:
                ok_zone = zn
        if not rec.get("ok"):
            reasons.append(f"planning trial failed at {rec.get('stage')}: {str(rec.get('reason'))[:160]}")
        elif ok_zone is None:
            for zn, r in zone_res.items():
                bad = {a: round(v * 1e3, 1) for a, v in r["min"].items() if v is not None and v < MIN_LIMIT_MARGIN_M}
                reasons.append(f"{zn}: closest poses to the limits (mm, need >= 5): {bad}")
    ph = meas.get("phantom_points_near_remote")
    if rec is not None and rec.get("stage") in ("plan", "grasp") and ph is not None and ph > PHANTOM_PTS_MAX:
        reasons.append(f"depth around the remote is noisy: {ph} false points 8-20 mm above the desk within 3 cm of it "
                       f"(good frames: under {PHANTOM_PTS_MAX})")
        return {"ok": False, "verdict": "NOT OK", "zone_used": None, "reasons": reasons, "estimate": True,
                "moves": ["fix the lighting before moving anything: no direct lamp light on the desk, or a matte "
                          "textured mat under the work area; then re-run the preflight"], "zones": zone_res}
    if rec is not None and not rec.get("ok") and "table watch" in str(rec.get("reason")):
        reasons.append("the table reading moved between frames (table watch, limit unchanged)")
        return {"ok": False, "verdict": "NOT OK", "zone_used": None, "reasons": reasons, "estimate": True,
                "moves": ["nothing to move on the desk: the depth camera's table reading is unstable (exposure or "
                          "light); fix the camera setting, then re-run the preflight"], "zones": zone_res}
    sp = (meas.get("box") or {}).get("spread") or {}
    if sp and rec is not None and not (rec.get("ok") and ok_zone):
        # misread = the session's own frames disagree about the box (not a comparison with an older session: the
        # box measured 345 x 101 under auto exposure and 319 x 87 under manual; the size itself is not calipered)
        bad = {k: sp.get(k) for k in ("inner_l_mm", "inner_w_mm", "centre_x_mm", "centre_y_mm")
               if sp.get(k) is not None and sp[k] > BOX_SIZE_TOL_MM}
        if bad:
            reasons.append(f"the box is misread: its frames disagree by {bad} mm (more than {BOX_SIZE_TOL_MM:.0f})")
            return {"ok": False, "verdict": "NOT OK", "zone_used": None, "reasons": reasons, "estimate": True,
                    "moves": ["check the lighting and that nothing hides the box, then re-run the preflight"],
                    "zones": zone_res}
    if rec is None or not rec.get("ok") or ok_zone is None:
        # which side breaks decides the suggestion (estimates from the measured geometry)
        ext = zones.get("extension") or list(zones.values())[-1]
        stage = (rec or {}).get("stage")
        per = (zone_res.get("extension") or {}).get("per_pose") or {}
        grasp_bad = stage in ("plan", "grasp") or any(v < MIN_LIMIT_MARGIN_M for v in (per.get("grasp") or {}).values())
        place_bad = stage in ("place_in", "verify_placed") or any(
            v < MIN_LIMIT_MARGIN_M for k in ("carry_via", "pre_release", "release") for v in (per.get(k) or {}).values())
        rem = meas["remote"]
        if grasp_bad:
            far = float(rem["x_extent"][1])
            lim = ext.xmax - MIN_LIMIT_MARGIN_M
            if far > lim:
                moves.append(f"move the remote {_cm(far - lim)} toward the robot")
            elif stage in ("plan", "grasp"):
                moves.append("the remote has no reachable grasp where it lies: turn it to lie along the desk edge, "
                             "or move it ~2 cm toward the robot")
        if place_bad and box is not None:
            sh = drop_zone_shift(box, ext)
            if sh["shift_xy_m"] is not None:
                moves += describe_shift("box", *sh["shift_xy_m"])
            if sh["z_over_m"] > 0:
                moves.append(f"use a lower box: its rim is {sh['z_over_m'] * 1e3:.0f} mm too high for the zone")
            if sh["shift_xy_m"] is not None and not describe_shift("box", *sh["shift_xy_m"]) and sh["z_over_m"] <= 0:
                ko = nearest_ok_box_shift(box)
                rs = None if ko else reach_shift(box, ext)
                txt = describe_shift("box", *ko["shift_xy_m"]) if ko else (
                    describe_shift("box", *rs["shift_xy_m"]) if rs else [])
                if txt:
                    moves += [t + (f" (back to where it passed in session {ko['session']})" if ko
                                   else " (where the arm has reached drops before)") for t in txt]
                else:
                    moves.append("the box is inside the zone but no reachable drop is known near it: move it toward "
                                 "the robot, then re-run the preflight")
        if not moves:
            moves.append("no single move found from the geometry; see the reasons")
    ok = rec is not None and bool(rec.get("ok")) and ok_zone is not None and not reasons
    return {"ok": ok, "verdict": "OK" if ok else "NOT OK", "zone_used": ok_zone, "reasons": reasons,
            "moves": [] if ok else moves, "estimate": True, "zones": zone_res}


def measure(run_dirs: Sequence[Path], table: Dict[str, Any], box_geo: Optional[Dict[str, Any]],
            remote_label: str = "remote control", box_label: str = "box") -> Dict[str, Any]:
    """Brightness, remote footprint, gaps and desk edge from the session's captures (the last one)."""
    import cv2

    from . import calib as calib_mod
    from .grasp_sampler import mask_points
    from .nudge import ObjectFootprint, table_edge_along
    from .obstacles import backproject_body, load_T_body_cam

    r = Path(run_dirs[-1])
    img = cv2.imread(str(r / "left.png"), 0)
    out: Dict[str, Any] = {"capture": r.name, "brightness": None if img is None else round(float(img.mean()), 1),
                           "table_ok": bool(table.get("ok")), "table_reason": table.get("reason")}
    if table.get("top_z") is not None:
        from .touchoff import session_check

        out["fixed_table_check"] = session_check({"top_z": float(table["top_z"]), "plane": table.get("plane")})
    if img is not None and float(img.mean()) < MIN_MEAN_BRIGHTNESS:
        out["dark"] = f"the camera image is too dark (mean {float(img.mean()):.0f} of 255; needs {MIN_MEAN_BRIGHTNESS:.0f})"
        return out
    meta = json.loads((r / "meta.json").read_text()) if (r / "meta.json").exists() else {}
    labels = list(meta.get("labels") or [])
    if remote_label not in labels:
        return out
    depth = np.load(r / "depth.npy").astype(np.float64)
    K = calib_mod.get_rectified_K(json.loads((r / "params.json").read_text()))
    T = load_T_body_cam(None)
    seg = np.load(r / "sam2" / "segmap.npy")
    P = mask_points(depth, seg == labels.index(remote_label) + 1, K, T)[0]
    if len(P) < 50:
        return out
    fp = ObjectFootprint.from_points(P)
    a = fp.axis / np.linalg.norm(fp.axis)
    n = np.array([-a[1], a[0]])
    F = np.array([fp.centre + u * a + v * n for u in np.linspace(-fp.length / 2, fp.length / 2, 40)
                  for v in np.linspace(-fp.width / 2, fp.width / 2, 9)])
    out["remote"] = {"centre_xy": [round(float(v), 4) for v in fp.centre], "yaw_deg": round(math.degrees(fp.yaw), 1),
                     "length_width_mm": [round(fp.length * 1e3, 1), round(fp.width * 1e3, 1)],
                     "x_extent": [round(float(F[:, 0].min()), 4), round(float(F[:, 0].max()), 4)],
                     "y_extent": [round(float(F[:, 1].min()), 4), round(float(F[:, 1].max()), 4)]}
    if box_geo:
        out["box"] = {"centre_xy": [round(float(v), 4) for v in box_geo["centre_xyz"][:2]],
                      "yaw_deg": round(math.degrees(float(box_geo["yaw_rad"])), 1),
                      "inner_lw_mm": [round(float(box_geo["inner_l_m"]) * 1e3, 1), round(float(box_geo["inner_w_m"]) * 1e3, 1)],
                      "rim_z": round(float(box_geo["rim_z"]), 4), "spread": box_geo.get("spread")}
        if box_label in labels:
            from scipy.spatial import cKDTree

            B = mask_points(depth, seg == labels.index(box_label) + 1, K, T)[0]
            B = B[B[:, 2] > float(table.get("top_z") or 0.0) + 0.005]
            if len(B):
                out["gap_remote_box_m"] = round(float(cKDTree(B[:, :2]).query(F)[0].min()), 4)
    pts = backproject_body(depth, K, T)
    top = float(table.get("top_z") or 0.2385)
    md = cv2.dilate((seg == labels.index(remote_label) + 1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dd = depth.copy()
    dd[md | (seg > 0)] = 0
    Q = backproject_body(dd, K, T)
    lo, hi = P.min(0) - 0.03, P.max(0) + 0.03
    near = ((Q[:, 0] > lo[0]) & (Q[:, 0] < hi[0]) & (Q[:, 1] > lo[1]) & (Q[:, 1] < hi[1])
            & (Q[:, 2] > top + 0.008) & (Q[:, 2] < top + 0.020))
    out["phantom_points_near_remote"] = int(near.sum())
    e = table_edge_along(pts, fp, n if n[1] > 0 else -n, float(table.get("top_z") or 0.2385))
    out["desk_edge_beyond_remote_m"] = None if e is None else round(float(e), 4)
    return out


def summary_line(v: Dict[str, Any]) -> str:
    if v["ok"]:
        return f"Layout preflight: OK (inside the {v['zone_used']} zone with >= 5 mm to every limit)"
    tag = " (estimate)" if v.get("estimate") else ""
    return "Layout preflight: NOT OK — " + "; ".join(v["reasons"]) + (
        " → " + "; ".join(v["moves"]) + tag if v["moves"] else "")


__all__ = ["measure", "verdict", "zone_margins", "trial_poses", "drop_zone_shift", "describe_shift",
           "summary_line", "MIN_LIMIT_MARGIN_M"]
