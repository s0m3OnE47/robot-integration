"""Reach-aware grasp sampler for long, thin objects (paint brush, remote, pens, tools).

Every other source aims at the object's middle. For a long object the middle can be out of the arm's
reach while one end is in it: on the 2026-11-12 brush, every generator grasped the head (y <= -0.05),
the left arm reaches only y -0.057 ... +0.043, and nothing was executable (report §12.6). This
sampler asks the arm first:

1. the object's long axis (PCA of its mask points in the table plane); objects less elongated than
   ``min_elongation`` (length / median width) are left to the other sources;
2. stations every ``step_m`` along the axis; at each, the local centre and width of the object from
   the points in a ``slab_m`` slice (so a handle is measured as a handle, not as the head);
3. grasp poses across the local width at each station (jaw offsets ``jaw_offsets_deg``, straight down
   and tilted ``tilts_deg``), TCP at the table-clearance floor for thin objects (as
   ``perceive.raise_thin_grasps`` would place it) or at mid-height for taller ones;
4. cuRobo reach for all of them at once (``CuroboReach`` / ``BranchFirstReach``, both jaw signs,
   droop-compensated, settled pose collision-free);
5. the feasible ones as ``grasp_sampler.Candidate`` (same frame convention as the analytic sampler),
   best first: normal branch before folded, then straight before tilted, small jaw offset, narrow
   local width (more jaw clearance), and away from the ends of the reachable stretch.

Widths wider than ``max_width_m`` (the jaw check, 80 mm) are never proposed.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def tcp_pose(xyz: Sequence[float], jaw_dir_xy: Sequence[float], tilt_deg: float = 0.0) -> np.ndarray:
    """OpenArm TCP pose: jaws (TCP +Y) along ``jaw_dir_xy``, approach (+Z) down, tilted ``tilt_deg`` about the
    jaw axis so the wrist leans back towards the robot (approach gains +x)."""
    y = np.array([jaw_dir_xy[0], jaw_dir_xy[1], 0.0], dtype=np.float64)
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    R0 = np.stack([x, y, z], axis=1)
    a = math.radians(tilt_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    R = R0 @ Ry
    if R[0, 2] < 0 and tilt_deg > 0:
        R = R0 @ Ry.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def stations(body: np.ndarray, *, step_m: float = 0.010, slab_m: float = 0.006,
             min_points: int = 15) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Long-axis frame of an object's body-frame points and one station per ``step_m`` along it."""
    c = body.mean(0)
    xy = body[:, :2] - c[:2]
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    ax, sh = evec[:, 1], evec[:, 0]
    u, v = xy @ ax, xy @ sh
    u0, u1 = np.percentile(u, 1), np.percentile(u, 99)
    out = []
    for uu in np.arange(u0 + step_m / 2, u1, step_m):
        sel = np.abs(u - uu) <= slab_m
        if sel.sum() < min_points:
            continue
        lo, hi = np.percentile(v[sel], 3), np.percentile(v[sel], 97)
        vc = 0.5 * (lo + hi)
        p = c[:2] + uu * ax + vc * sh
        out.append({"u": float(uu), "xy": p, "width": float(hi - lo), "top_z": float(np.percentile(body[sel, 2], 95))})
    widths = [s["width"] for s in out]
    frame = {"c": c, "ax": ax, "short": sh, "length": float(u1 - u0),
             "median_width": float(np.median(widths)) if widths else float("nan")}
    return frame, out


def sample_reachable_long(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray, reach: Any,
                          gm: Any, *, table_top_z: float, floor_z: float, min_elongation: float = 2.5,
                          step_m: float = 0.010, jaw_offsets_deg: Sequence[float] = (0.0, -15.0, 15.0),
                          tilts_deg: Sequence[float] = (0.0, 15.0), max_width_m: Optional[float] = None,
                          thin_object_m: float = 0.030, top_k: int = 20,
                          end_margin_m: float = 0.0,
                          prefer_variants: Sequence[Tuple[float, float]] = ()) -> Tuple[List[Any], Dict[str, Any]]:
    """Reachable grasps across a long object, best first, plus a report of what was tried.

    ``end_margin_m``: no station closer than this to either end of the object (e.g. the pad half
    length, so the whole pad is on the object). ``prefer_variants``: (tilt_deg, jaw_offset_deg) pairs tried
    first as a stage of their own (e.g. what worked earlier in a session); the usual stages follow if
    none of them is reachable."""
    from .grasp_guards import max_opening
    from .grasp_sampler import FINGER_MIN_GAP_M, Candidate, mask_points
    from .grasp_select import R_CGN_TO_TCP

    max_w = max_opening() if max_width_m is None else float(max_width_m)
    body, _, _ = mask_points(depth, mask, K, T_body_cam)
    info: Dict[str, Any] = {"points": int(len(body))}
    if len(body) < 50:
        info["skipped"] = "too few points"
        return [], info
    frame, st = stations(body, step_m=step_m)
    elong = frame["length"] / max(frame["median_width"], 1e-3)
    info.update({"length_mm": round(frame["length"] * 1e3, 1), "median_width_mm": round(frame["median_width"] * 1e3, 1),
                 "elongation": round(elong, 2), "stations": len(st)})
    if not (elong >= min_elongation):
        info["skipped"] = f"not elongated (length/width {elong:.1f} < {min_elongation})"
        return [], info
    poses, meta = [], []
    if end_margin_m > 0 and st:
        u_lo, u_hi = min(x["u"] for x in st) - step_m / 2, max(x["u"] for x in st) + step_m / 2
        n0 = len(st)
        st = [x for x in st if u_lo + end_margin_m <= x["u"] <= u_hi - end_margin_m]
        info["end_margin"] = {"m": end_margin_m, "stations_dropped": n0 - len(st)}
    for s in st:
        if not (FINGER_MIN_GAP_M <= s["width"] <= max_w):
            continue
        h = s["top_z"] - table_top_z
        z = floor_z if h < thin_object_m else max(floor_z, table_top_z + 0.5 * h)
        base = math.atan2(frame["short"][1], frame["short"][0])
        for dj in jaw_offsets_deg:
            a = base + math.radians(dj)
            for tl in tilts_deg:
                # a tool tilted about the jaw axis dips the pad ends by PAD_HALF_X sin(tilt): start it that much
                # higher, so the reach checked here is the pose the table rule (raise_thin_grasps) will keep
                from .table_guard import FINGERTIP_Z, PAD_HALF_X

                t = math.radians(tl)
                dz = FINGERTIP_Z * (math.cos(t) - 1.0) + PAD_HALF_X * math.sin(t) if tl > 0 else 0.0
                poses.append(tcp_pose([s["xy"][0], s["xy"][1], z + dz], (math.cos(a), math.sin(a)), tl))
                meta.append({"u": s["u"], "width": s["width"], "jaw_offset_deg": dj, "tilt_deg": tl})
    info["poses"] = len(poses)
    if not poses:
        info["skipped"] = "no station narrower than the jaws"
        return [], info
    # staged, cheapest first: (1) straight down, jaw square to the axis, normal-branch solver only;
    # (2) every variant on the normal branch; (3) the folded-branch fallback (BranchFirstReach) only
    # if neither found anything
    normal_solver = getattr(reach, "normal", None)
    stages = []
    pref = {(float(a), float(b)) for a, b in prefer_variants}
    if pref:
        stages.append(("preferred", [i for i, m in enumerate(meta) if (m["tilt_deg"], m["jaw_offset_deg"]) in pref]))
    stages.append(("straight", [i for i, m in enumerate(meta) if m["tilt_deg"] == 0 and m["jaw_offset_deg"] == 0]))
    stages.append(("all_variants", list(range(len(poses)))))
    rr, idx, used = None, [], ""
    info["stages"] = []
    for name, sel in stages:
        if not sel:
            continue
        solver = normal_solver if normal_solver is not None else reach
        kw = {"normal_branch": True} if normal_solver is not None else {}
        r = solver.reach(np.stack([poses[i] for i in sel]), gm, symmetric=True, **kw)
        n_ok = int(r.feasible.sum())
        info["stages"].append({"stage": name, "poses": len(sel), "feasible": n_ok, "ms": r.timing_ms.get("total_ms")})
        if n_ok:
            rr, idx, used = r, sel, name
            break
    if rr is None and normal_solver is not None:
        r = reach.reach(np.stack(poses), gm, symmetric=True)
        info["stages"].append({"stage": "folded_fallback", "poses": len(poses), "feasible": int(r.feasible.sum()),
                               "ms": r.timing_ms.get("total_ms")})
        rr, idx, used = r, list(range(len(poses))), "folded_fallback"
    if rr is not None and normal_solver is not None and used != "folded_fallback":
        rr.branch = ["normal" if f else "" for f in rr.feasible]
        rr.solver = ["branch" if f else "" for f in rr.feasible]
    poses = [poses[i] for i in idx]
    meta = [meta[i] for i in idx]
    feas = [i for i in range(len(poses)) if rr is not None and rr.feasible[i]]
    info.update({"feasible": len(feas), "stage_used": used, "timing_ms": None if rr is None else rr.timing_ms})
    if not feas:
        return [], info
    us = sorted({meta[i]["u"] for i in feas})
    lo_u, hi_u = us[0], us[-1]
    span = max(hi_u - lo_u, 1e-6)
    Rz = np.diag([-1.0, -1.0, 1.0, 1.0])
    T_cb = np.linalg.inv(np.asarray(T_body_cam, dtype=np.float64))
    cands, extra = [], []
    for i in feas:
        m = meta[i]
        br = (rr.branch[i] if getattr(rr, "branch", None) else "normal") or "normal"
        Tt = poses[i] @ Rz if (rr.flipped is not None and rr.flipped[i]) else poses[i]
        # away from the ends of the reachable stretch (the ends sit on the edge of reach)
        centrality = 1.0 - abs((m["u"] - lo_u) / span - 0.5) * 2.0 if span > 1e-5 else 1.0
        score = (0.40 * (br == "normal") + 0.20 * (1.0 - m["tilt_deg"] / 15.0)
                 + 0.15 * (1.0 - abs(m["jaw_offset_deg"]) / 15.0) + 0.15 * (1.0 - m["width"] / max_w)
                 + 0.10 * centrality)
        Tg = Tt.copy()
        Tg[:3, :3] = Tt[:3, :3] @ R_CGN_TO_TCP.T  # TCP frame -> sampler frame (+X closing), see grasp_select
        Tc = T_cb @ Tg
        half = 0.5 * m["width"]
        c0, c1 = Tc[:3, 3] + Tc[:3, 0] * half, Tc[:3, 3] - Tc[:3, 0] * half
        cands.append(Candidate(T_cam=Tc, T_base=Tg, width_m=float(m["width"]), score=float(score),
                               approach=tuple(np.round(Tg[:3, 2], 4)), closing_axis=tuple(np.round(Tg[:3, 0], 4)),
                               contacts_cam=(c0, c1), reason=f"reach_aware:{br}:{(rr.solver or ['branch'] * len(poses))[i] or 'branch'}"))
        extra.append({"q_cmd": rr.q_cmd[i], "branch": br, **m})
    order = np.argsort([-c.score for c in cands])[:top_k]
    info["best"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in extra[j].items() if k != "q_cmd"}
                    for j in order[:3]]
    info["meta"] = [{k: v for k, v in extra[j].items() if k in ("tilt_deg", "jaw_offset_deg", "u", "width")} for j in order]
    return [cands[j] for j in order], info
