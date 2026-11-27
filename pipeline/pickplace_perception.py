"""Perception API for the pick-and-place harness (Arjun) and the planner hooks (Mira, D13). No motion.

    from pipeline.pickplace_perception import table_init, table_watch, box_geometry, placed_check

    rt = table_init([run_a, run_b, run_c])          # >= 3 fresh captures at run start
    if not rt["ok"]: refuse the run (rt["reason"])
    table_watch(run_dir, "pre-grasp", rt)           # before each descent, on the capture just taken
    g = box_geometry(run_dir, "box_1", table_z=rt["top_z"], held_offset_m=0.0125)
    # warm session: box once from the init frames, then reused while the watch passes and the box stays put
    sb = box_geometry_session([run_a, run_b, run_c], "box", table_z=rt["top_z"], held_offset_m=0.0125)
    g = box_geometry_cached(run_dir, sb, watch)
    placed_check(run_dir_after, "remote control", "box_1", table_z=rt["top_z"])

All poses and heights are in openarm_body_link0, metres. ``run_dir`` is a capture directory written by
``pipeline.compute_grasp`` (depth.npy, params.json, meta.json, sam2/segmap.npy).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from . import table_monitor as TM

PathLike = Union[str, Path]


def _load(run_dir: PathLike):
    from . import calib as calib_mod
    from .obstacles import load_T_body_cam

    d = Path(run_dir)
    depth = np.load(d / "depth.npy").astype(np.float64)
    K = calib_mod.get_rectified_K(json.loads((d / "params.json").read_text()))
    seg = np.load(d / "sam2" / "segmap.npy")
    labels = json.loads((d / "meta.json").read_text()).get("labels", [])
    return depth, K, load_T_body_cam(None), seg, labels


def _seg_for(labels: Sequence[str], seg: np.ndarray, name: str) -> Optional[int]:
    """Segment id for ``box_1`` (label + seg id), ``remote control``/``remote_control_2`` or a bare label."""
    m = re.match(r"^(.*?)_(\d+)$", name or "")
    if m and int(m.group(2)) - 1 < len(labels):
        return int(m.group(2))
    want = (name or "").replace("_", " ").strip().lower()
    for i, lb in enumerate(labels):
        if want and (want in lb.lower() or lb.lower() in want):
            return i + 1
    return None


def table_height_at(run_table: Dict[str, Any], x: float, y: float) -> float:
    """Table height under body (x, y) from a ``table_init`` result (tilted plane)."""
    a, b, c = run_table.get("plane") or (0.0, 0.0, run_table["top_z"])
    return float(a * x + b * y + c)


def table_init(run_dirs: Union[PathLike, Sequence[PathLike]], **kw: Any) -> Dict[str, Any]:
    """Per-run table from >= 3 fresh captures. Keys: ok, reason, top_z (at REF_XY 0.30, 0.00), plane [a, b, c]
    (z = a x + b y + c; use ``table_height_at``), tilt_deg, spread_mm (frame-to-frame top_z max - min), delta_mm,
    config_top_z, n_points (min over captures), fits[]. Refuses (ok False) on spread > 3 mm or |delta| > 15 mm."""
    dirs = [run_dirs] if isinstance(run_dirs, (str, Path)) else list(run_dirs)
    rt = TM.init_run(dirs, **kw)
    d = rt.to_dict()
    d["n_points"] = min((f.n_points for f in rt.fits), default=0)
    return d


def table_watch(run_dir: PathLike, phase: str, run_table: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
    """Before a descent: re-measure on the capture just taken. Keys: ok, reason, top_z, dz_mm, dtilt_deg, stage."""
    rt = TM.RunTable(**{k: v for k, v in run_table.items() if k in TM.RunTable.__dataclass_fields__ and k != "fits"})
    v = TM.TableWatch(rt, **kw).check_run(Path(run_dir), stage=phase)
    return asdict(v)


def _box_view(b: Any, K: np.ndarray, T: np.ndarray, shape: Sequence[int]) -> Dict[str, Any]:
    """How much of the box the camera sees: outer corners at the rim and at the table, inner corners at the
    floor, projected into the rectified left image, plus the share of the opening's floor seen."""
    import math

    Tc = np.linalg.inv(T)
    H, W = int(shape[0]), int(shape[1])

    def px(xy: Sequence[float], z: float) -> list:
        q = Tc @ np.array([xy[0], xy[1], z, 1.0])
        u = K @ q[:3]
        return [round(float(u[0] / u[2]), 1), round(float(u[1] / u[2]), 1)]

    L, Wd = b.outer_lw_m
    a_ = np.array([math.cos(b.yaw_rad), math.sin(b.yaw_rad)])
    n_ = np.array([-a_[1], a_[0]])
    c = np.asarray(b.center_xy)
    outer = [(c + sx * L / 2 * a_ + sy * Wd / 2 * n_).tolist() for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    pts = {"outer_rim": [px(q, b.rim_z) for q in outer], "outer_table": [px(q, b.table_z) for q in outer],
           "inner_floor": [px(q, b.floor_z) for q in b.opening_corners_xy]}
    inside = all(0 <= u < W and 0 <= v < H for k in pts for u, v in pts[k])
    return {"all_corners_in_image": bool(inside), "corners_px": pts, "image_wh": [W, H],
            "floor_visible_share": round(float(b.floor_visible_share), 3),
            "outer_corners_xy": [[round(float(v), 4) for v in q] for q in outer]}


def _box_dict(b: Any, table_z: float, held_offset_m: Optional[float], object_dims_m: Optional[Sequence[float]],
              view: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from .box_perception import REMOTE_DIMS_M, box_collision_cuboids, box_contract, place_target

    out = {"ok": True, "reason": b.reason, **box_contract(b), "outer_lw_m": list(b.outer_lw_m),
           "opening_corners_xy": [[float(v) for v in q] for q in b.opening_corners_xy],
           "height_mm": round(b.height_m * 1e3, 1), "table_z": float(table_z),
           "collision_cuboids": box_collision_cuboids(b)}
    if view is not None:
        out["view"] = view
    if held_offset_m is not None:
        p = place_target(b, held_offset_m=float(held_offset_m), object_dims_m=object_dims_m or REMOTE_DIMS_M)
        out.update(release_z=p.release_z - float(held_offset_m), release_tcp_z=p.release_z, release_mode=p.mode,
                   release_fits=p.fits, clearance_mm=p.clearance_mm, place_reason=p.reason)
    return out


def _perceive_box_run(run_dir: PathLike, container_id: str, table_z: Optional[float]):
    from .box_perception import perceive_box

    depth, K, T, seg, labels = _load(run_dir)
    sid = _seg_for(labels, seg, container_id)
    if sid is None:
        return None, f"no {container_id!r} among the detections {labels}", None, None
    if table_z is None:
        f = TM.measure_run(Path(run_dir))
        if f is None:
            return None, "no table plane in this capture", None, None
        table_z = f.top_z
    b = perceive_box(depth, seg == sid, K, T, float(table_z))
    return b, b.reason, float(table_z), (K, T, depth.shape, seg == sid)


def box_geometry(run_dir: PathLike, container_id: str = "box", *, table_z: Optional[float] = None,
                 held_offset_m: Optional[float] = None, object_dims_m: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Mira's D13 dict (centre_xyz, yaw_rad, inner_l_m, inner_w_m, wall_m, floor_z, rim_z) plus outer_lw_m,
    opening_corners_xy, height_mm, collision_cuboids, view (corners in the image, floor seen), ok/reason, and,
    with ``held_offset_m``, release_z (object-bottom height), release_mode, release_tcp_z and the clearances.
    ``table_z`` defaults to this capture's own table fit."""
    b, why, tz, aux = _perceive_box_run(run_dir, container_id, table_z)
    if b is None or not b.ok:
        return {"ok": False, "reason": why}
    K, T, shape, _ = aux
    return _box_dict(b, tz, held_offset_m, object_dims_m, _box_view(b, K, T, shape))


def box_geometry_session(run_dirs: Sequence[PathLike], container_id: str = "box", *, table_z: float,
                         held_offset_m: Optional[float] = None,
                         object_dims_m: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Box from several captures of a static scene (the table-init frames): the per-frame median of centre, yaw,
    opening, outer size, rim and floor (single frames scatter by about 2-4 mm in the box's cross direction and
    1-2 deg in yaw). ``spread`` gives each quantity's max - min over the frames. Cache it for the session with
    :func:`box_geometry_cached`."""
    import math
    from dataclasses import replace

    from .box_perception import _axes

    got, masks = [], []
    for d in run_dirs:
        b, why, tz, aux = _perceive_box_run(d, container_id, table_z)
        if b is not None and b.ok:
            got.append((b, aux))
    if not got:
        return {"ok": False, "reason": f"no box in any of {len(list(run_dirs))} captures"}
    B = [g[0] for g in got]
    yaws = np.array([x.yaw_rad for x in B])
    ref = yaws[0]
    yaws = ref + (yaws - ref + math.pi / 2) % math.pi - math.pi / 2          # unwrap the 180 deg ambiguity
    med = lambda v: float(np.median(np.asarray(v, float)))  # noqa: E731
    cx, cy = med([x.center_xy[0] for x in B]), med([x.center_xy[1] for x in B])
    yaw = med(yaws)
    L, W = med([x.outer_lw_m[0] for x in B]), med([x.outer_lw_m[1] for x in B])
    Li, Wi = med([x.opening_lw_m[0] for x in B]), med([x.opening_lw_m[1] for x in B])
    rim, floor = med([x.rim_z for x in B]), med([x.floor_z for x in B])
    k = int(np.argmin([math.hypot(x.center_xy[0] - cx, x.center_xy[1] - cy) for x in B]))   # flaps from it
    a, n = _axes(yaw)
    corners = [list(np.round(np.array([cx, cy]) + sx * Li / 2 * a + sy * Wi / 2 * n, 4))
               for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    bm = replace(B[k], center_xy=(cx, cy), yaw_rad=yaw, outer_lw_m=(L, W), opening_lw_m=(Li, Wi),
                 opening_corners_xy=corners, rim_z=rim, floor_z=floor,
                 floor_visible_share=med([x.floor_visible_share for x in B]),
                 reason=(f"open box {L * 1e3:.0f} x {W * 1e3:.0f} mm outer, rim {(rim - table_z) * 1e3:.0f} mm above "
                         f"the table, yaw {math.degrees(yaw):.1f} deg (median of {len(B)} captures)"))
    K, T, shape, _ = got[k][1]
    out = _box_dict(bm, table_z, held_offset_m, object_dims_m, _box_view(bm, K, T, shape))
    rng = lambda v, s=1e3: round(float((np.max(v) - np.min(v)) * s), 2)  # noqa: E731
    out["spread"] = {"centre_x_mm": rng([x.center_xy[0] for x in B]), "centre_y_mm": rng([x.center_xy[1] for x in B]),
                     "yaw_deg": rng(np.degrees(yaws), 1), "inner_l_mm": rng([x.opening_lw_m[0] for x in B]),
                     "inner_w_mm": rng([x.opening_lw_m[1] for x in B]), "rim_mm": rng([x.rim_z for x in B]),
                     "floor_mm": rng([x.floor_z for x in B])}
    out["n_captures"] = len(B)
    out["captures"] = [Path(d).name for d in run_dirs]
    token = f"{container_id}:{out['captures'][k]}"
    _SESSION_MASKS[token] = got[k][1][3]         # kept in memory, so the dict stays JSON-serialisable
    out["mask_token"] = token
    return out


_SESSION_MASKS: Dict[str, np.ndarray] = {}


def box_geometry_cached(run_dir: PathLike, session_box: Dict[str, Any], watch: Dict[str, Any],
                        container_id: str = "box", *, min_iou: float = 0.85,
                        held_offset_m: Optional[float] = None) -> Dict[str, Any]:
    """Session box for this trial's capture, without re-measuring, when (1) this trial's table watch passed and
    (2) the box's mask in this capture overlaps the session's (IoU >= ``min_iou``: the box has not moved).
    Otherwise the box is re-measured on this capture (``cached`` False, ``cache_miss`` says why)."""
    if session_box.get("ok") and watch.get("ok"):
        _, _, _, seg, labels = _load(run_dir)
        sid = _seg_for(labels, seg, container_id)
        ref = _SESSION_MASKS.get(str(session_box.get("mask_token")))
        if sid is not None and ref is not None and ref.shape == seg.shape:
            m = seg == sid
            iou = float((m & ref).sum() / max(1, (m | ref).sum()))
            if iou >= min_iou:
                out = dict(session_box)
                out.update(cached=True, mask_iou=round(iou, 3))
                return out
            why = f"box mask moved (IoU {iou:.2f} < {min_iou})"
        else:
            why = f"no {container_id!r} in this capture" if sid is None else "no session mask"
    else:
        why = "table watch failed" if not watch.get("ok") else "no session box"
    g = box_geometry(run_dir, container_id, table_z=session_box.get("table_z"), held_offset_m=held_offset_m)
    g.update(cached=False, cache_miss=why)
    return g


def placed_check(run_dir_after: PathLike, object: str = "remote control", container: str = "box",  # noqa: A002
                 *, table_z: Optional[float] = None) -> Dict[str, Any]:
    """After the release, from a fresh capture: inside True/False/None (None = object not seen; the near wall
    hides about half the box floor), margin_mm = smallest distance from the object's points to an inner wall
    (negative = outside), plus the box_perception reason."""
    from .box_perception import _local, perceive_box
    from .box_perception import placed_check as _pc
    from .grasp_sampler import mask_points

    depth, K, T, seg, labels = _load(run_dir_after)
    bid = _seg_for(labels, seg, container)
    if bid is None:
        return {"inside": None, "margin_mm": None, "reason": f"no {container!r} in the capture"}
    if table_z is None:
        f = TM.measure_run(Path(run_dir_after))
        table_z = None if f is None else f.top_z
    if table_z is None:
        return {"inside": None, "margin_mm": None, "reason": "no table plane in the capture"}
    b = perceive_box(depth, seg == bid, K, T, float(table_z))
    oid = _seg_for(labels, seg, object)
    P = mask_points(depth, seg == oid, K, T)[0] if oid is not None else None
    r = _pc(b, P)
    margin = None
    if b.ok and P is not None and len(P):
        loc = _local(P[:, :2], b.center_xy, b.yaw_rad)
        Li, Wi = b.opening_lw_m
        margin = float(min(Li / 2 - np.abs(loc[:, 0]).max(), Wi / 2 - np.abs(loc[:, 1]).max()) * 1e3)
    r["margin_mm"] = None if margin is None else round(margin, 1)
    return r
