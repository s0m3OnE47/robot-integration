"""Object height above its support from a mask + stereo depth, for the thin-object rule.

``perceive.segment_geometry`` reports ``top_z`` as the median body z of all mask points. On a
narrow or thin object the stereo surface is smoothed into the table at the mask edge, so the
median sits near the table: a paint brush handle (12-19 mm wide) read 1-2 mm tall (report §11)
and ``raise_thin_grasps`` refused it as "too thin". This module measures the height the way the
rule means it, without relaxing the rule's 8 mm minimum:

* **heights above the measured table plane** (``table_top_z``, the same plane the guard keeps
  the fingertips above), so the number is exactly what the rule tests: how much object the
  pads can overlap above the table. A local ring fit was tried first; on the black remote its
  plane came out 5 mm noisy and up to 4.7 deg tilted (stereo bleed at the dark edge), so the ring
  is used only for the noise floor;
* **the object's core, not its rim**: the mask is eroded before measuring, which drops the
  mixed-depth pixels at the boundary that pull the estimate towards the table;
* **an upper percentile of the core** (90th): seen from above, the top surface is the object.
  It is compared with the table's noise in a ring around the mask: a height below
  ``max(3 sigma_ring, 2 mm)`` is "not
  distinguishable from the support" and is reported as 0 (so a sticker, printed pattern or a
  false mask cannot pass as an object).

``top_z`` returned is ``table_top_z`` + the measured height (body frame): exactly what
``raise_thin_grasps`` compares with ``table_top_z``.
The grasp is still raised to the table-clearance floor (``workspace_zmin``) by the guard chain
and checked by ``table_guard.check_target``; nothing here moves a TCP lower.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


# Measured object heights (metres) for the known-height floor, by detector label. Used only to lift a
# RESOLVED object (one the stereo sees above the table noise) that reads lower than it is.
#   remote control: calipered by the operator 2026-11-12, 12.5 mm at the thin end to 16.7 mm at the
#                   thick end (it tapers); the floor uses the thinnest, 12.5 mm.
KNOWN_OBJECT_HEIGHTS_M = {"remote control": 0.0125, "remote": 0.0125}


def object_height(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray, table_top_z: float, *,
                  other_masks: Optional[np.ndarray] = None, erode_px: int = 2, ring_in_px: int = 6,
                  ring_out_px: int = 20, percentile: float = 90.0, min_core_px: int = 30,
                  table_sigma_m: Optional[float] = None, known_height_m: Optional[float] = None) -> Dict[str, Any]:
    """Height of the object's top above the table plane (body z), from its eroded mask core.

    ``table_sigma_m``: stereo noise of the table plane fit (rms; geometry step ~1.45 mm on FFS).
    When given, the noise floor is ``max(3 sigma, 2 mm)`` from it; otherwise from the ring around
    the mask (which a dark object's edge bleed can inflate to 3+ mm).
    ``known_height_m``: the object's physical height when it is known (a measured model). It is a
    floor applied only to an object that is resolved above the noise; an unresolved mask (sticker,
    print, false detection) still reads 0 and stays rejected by the thin-object rule.
    """
    import cv2

    from .mask_depth import camera_points

    m = np.asarray(mask, bool)
    C = camera_points(depth, K)
    valid = np.isfinite(C).all(-1) & (C[..., 2] > 0)
    k = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)  # noqa: E731
    mu8 = m.astype(np.uint8)
    ring = (cv2.dilate(mu8, k(ring_out_px)) > 0) & ~(cv2.dilate(mu8, k(ring_in_px)) > 0) & valid
    if other_masks is not None:
        ring &= ~(cv2.dilate(np.asarray(other_masks, np.uint8), k(ring_in_px)) > 0)
    core = (cv2.erode(mu8, k(erode_px)) > 0) & valid
    used_core = int(core.sum()) >= min_core_px
    if not used_core:
        core = m & valid
    T = np.asarray(T_body_cam, dtype=np.float64)
    out: Dict[str, Any] = {"core_px": int(core.sum()), "eroded": used_core, "ring_px": int(ring.sum()),
                           "table_top_z": float(table_top_z)}
    if core.sum() < 10:
        out.update({"ok": False, "reason": "too few valid object points"})
        return out
    zc = C[core] @ T[2, :3] + T[2, 3]
    height = float(np.percentile(zc, percentile) - table_top_z)
    # noise of the table around the object: ring points that are on the table (+-15 mm), robust sigma
    sigma = float("nan")
    if ring.sum() >= 50:
        zr = C[ring] @ T[2, :3] + T[2, 3]
        zr = zr[np.abs(zr - table_top_z) < 0.015]
        if len(zr) >= 50:
            sigma = 1.4826 * float(np.median(np.abs(zr - np.median(zr))))
            out["ring_table_offset_m"] = float(np.median(zr) - table_top_z)
    s_used = table_sigma_m if table_sigma_m is not None else sigma
    noise_floor = max(3.0 * s_used, 0.002) if s_used == s_used else 0.004
    resolved = height > noise_floor
    h_eff = height if resolved else 0.0
    floored = bool(resolved and known_height_m is not None and known_height_m > h_eff)
    if floored:
        h_eff = float(known_height_m)
    out.update({"ok": True, "height_m": h_eff, "height_raw_m": height, "ring_sigma_m": sigma,
                "noise_floor_m": noise_floor, "resolved": bool(resolved), "known_height_floor": floored,
                "top_z": float(table_top_z + h_eff)})
    return out


def seg_info_heights(seg_info: Dict[str, Dict[str, Any]], depth: np.ndarray, seg: np.ndarray, K: np.ndarray,
                     T_body_cam: np.ndarray, table_top_z: float, *, table_sigma_m: Optional[float] = None,
                     known_heights_m: Optional[Dict[str, float]] = None) -> Dict[str, Dict[str, Any]]:
    """``segment_geometry`` output with ``top_z`` replaced by :func:`object_height` (kept when it fails).

    ``known_heights_m``: label -> measured height floor; ``None`` uses :data:`KNOWN_OBJECT_HEIGHTS_M`,
    ``{}`` disables the floor."""
    out = {k: dict(v) for k, v in seg_info.items()}
    for sid, v in out.items():
        m = seg == int(sid)
        others = (seg > 0) & ~m
        table = KNOWN_OBJECT_HEIGHTS_M if known_heights_m is None else known_heights_m
        kh = table.get(str(v.get("label", "")).strip().lower())
        r = object_height(depth, m, K, T_body_cam, table_top_z, other_masks=others, table_sigma_m=table_sigma_m,
                          known_height_m=kh)
        v["height_estimate"] = r
        if r.get("ok"):
            v["top_z_median"] = v.get("top_z")
            v["top_z"] = round(r["top_z"], 4)
    return out
