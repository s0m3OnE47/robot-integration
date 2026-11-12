"""Extra grasp guards that run after the pipeline's own chain (rank_candidates / raise_thin_grasps
/ table_guard.check_target), without editing those.

``jaw_width_guard``: the guard chain never compares the opening a grasp needs with what the
OpenArm jaws can open. Contact-GraspNet's brush grasps (report §12.4) passed every guard while
closing along the brush, 194-205 mm, on an 84 mm jaw. A grasp is kept only if its required
opening, the object's extent along the jaw axis at the grasp (``width_m``; estimated from the
mask and depth when the source gave none), is at most ``JAW_MAX_OPEN_M - margin_m``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

JAW_MAX_OPEN_M = 0.084        # OpenArm v10: 2 x 0.044 finger travel, pads 5 mm in (URDF; graspgen_worker)
JAW_WIDTH_MARGIN_M = 0.004    # clearance so the pads do not land on the object while opening -> 80 mm,
                              # the analytic sampler's FINGER_MAX_GAP_M


def max_opening(margin_m: float = JAW_WIDTH_MARGIN_M) -> float:
    return JAW_MAX_OPEN_M - float(margin_m)


def jaw_width_guard(candidates: Sequence[Any], *, margin_m: float = JAW_WIDTH_MARGIN_M,
                    depth: Optional[np.ndarray] = None, masks: Optional[Dict[str, np.ndarray]] = None,
                    K: Optional[np.ndarray] = None, T_body_cam: Optional[np.ndarray] = None
                    ) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Split ``autonomy.GraspCandidate``-like objects (``width_m``, ``seg_id``, ``T_cam``) into kept / rejected.

    A candidate without a width is measured with ``grasp_sampler.estimate_width_for_pose`` when
    ``depth``, ``masks`` (seg_id -> bool mask), ``K`` and ``T_body_cam`` are given; one that still
    has no width is rejected: an unknown opening is not a safe opening.
    """
    limit = max_opening(margin_m)
    kept, rejected = [], []
    for c in candidates:
        w = getattr(c, "width_m", None)
        if w is None and depth is not None and masks is not None and str(c.seg_id) in masks:
            from .grasp_sampler import estimate_width_for_pose

            w = estimate_width_for_pose(depth, masks[str(c.seg_id)], K, T_body_cam, c.T_cam)
            if w is not None:
                try:
                    c.width_m = float(w)
                except Exception:  # noqa: BLE001  (frozen dataclass: keep the value only for the check)
                    pass
        entry = {"seg_id": getattr(c, "seg_id", None), "index": getattr(c, "index", None),
                 "score": getattr(c, "score", None)}
        if w is None:
            rejected.append({**entry, "reason": "jaw width: required opening unknown"})
        elif float(w) > limit:
            rejected.append({**entry, "reason": f"jaw width: needs {float(w) * 1e3:.0f} mm, jaws open "
                                                f"{JAW_MAX_OPEN_M * 1e3:.0f} mm - {margin_m * 1e3:.0f} mm margin"})
        else:
            kept.append(c)
    return kept, rejected
