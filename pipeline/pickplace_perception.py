"""Perception API for the pick-and-place harness (Arjun) and the planner hooks (Mira, D13). No motion.

    from pipeline.pickplace_perception import table_init, table_watch, box_geometry, placed_check

    rt = table_init([run_a, run_b, run_c])          # >= 3 fresh captures at run start
    if not rt["ok"]: refuse the run (rt["reason"])
    table_watch(run_dir, "pre-grasp", rt)           # before each descent, on the capture just taken
    g = box_geometry(run_dir, "box_1", table_z=rt["top_z"], held_offset_m=0.0125)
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


def box_geometry(run_dir: PathLike, container_id: str = "box", *, table_z: Optional[float] = None,
                 held_offset_m: Optional[float] = None, object_dims_m: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Mira's D13 dict (centre_xyz, yaw_rad, inner_l_m, inner_w_m, wall_m, floor_z, rim_z) plus outer_lw_m,
    height_mm, collision_cuboids, ok/reason, and, with ``held_offset_m``, release_z (object-bottom height),
    release_mode, release_tcp_z and the clearances. ``table_z`` defaults to this capture's own table fit."""
    from .box_perception import REMOTE_DIMS_M, box_collision_cuboids, box_contract, perceive_box, place_target

    depth, K, T, seg, labels = _load(run_dir)
    sid = _seg_for(labels, seg, container_id)
    if sid is None:
        return {"ok": False, "reason": f"no {container_id!r} among the detections {labels}"}
    if table_z is None:
        f = TM.measure_run(Path(run_dir))
        if f is None:
            return {"ok": False, "reason": "no table plane in this capture"}
        table_z = f.top_z
    b = perceive_box(depth, seg == sid, K, T, float(table_z))
    if not b.ok:
        return {"ok": False, "reason": b.reason}
    out = {"ok": True, "reason": b.reason, **box_contract(b), "outer_lw_m": list(b.outer_lw_m),
           "height_mm": round(b.height_m * 1e3, 1), "table_z": float(table_z),
           "collision_cuboids": box_collision_cuboids(b)}
    if held_offset_m is not None:
        p = place_target(b, held_offset_m=float(held_offset_m), object_dims_m=object_dims_m or REMOTE_DIMS_M)
        out.update(release_z=p.release_z - float(held_offset_m), release_tcp_z=p.release_z, release_mode=p.mode,
                   release_fits=p.fits, clearance_mm=p.clearance_mm, place_reason=p.reason)
    return out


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
