"""Scene key for the dry-run cache: the remote/box poses a capture reports, with thresholds.

The key holds every object's label and pose. A hit needs the same labels and each pose within
``POS_M`` (x, y, z), ``YAW_RAD``, and ``TOP_M`` (top z, when both give one). The thresholds cover the
measured frame-to-frame scatter (remote < 1 mm / 0.7 deg; box 1.4 mm / 0.74 deg over five init frames)
with room for a few frames more; they are *not* a safety tolerance. A cache hit reuses the grasp plan,
the drop targets and one world upload, but every collision and trajectory guard is re-run on the
current capture, so a cached grasp that no longer passes is refused and recomputed.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

POS_M = 0.003
YAW_RAD = math.radians(2.0)
TOP_M = 0.003

Pose = Tuple[str, float, float, float, float, Optional[float]]
SceneKey = Tuple[Pose, ...]


def _xyz(v: Any) -> Sequence[float]:
    x = v.get("xyz") if isinstance(v, dict) else getattr(v, "xyz", None)
    return [0.0, 0.0, 0.0] if x is None else [float(a) for a in x]


def _yaw(v: Any) -> float:
    y = v.get("yaw_rad") if isinstance(v, dict) else getattr(v, "yaw_rad", None)
    return 0.0 if y is None else float(y)


def _top(v: Any) -> Optional[float]:
    t = v.get("top_z") if isinstance(v, dict) else getattr(v, "top_z", None)
    return None if t is None else float(t)


def scene_key(objects: Dict[str, Any]) -> SceneKey:
    out = []
    for k in sorted(objects):
        v = objects[k]
        x, y, z = _xyz(v)
        out.append((str(k), x, y, z, _yaw(v), _top(v)))
    return tuple(out)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def matches(a: Optional[SceneKey], b: Optional[SceneKey]) -> bool:
    if a is None or b is None or len(a) != len(b):
        return False
    for pa, pb in zip(a, b):
        if pa[0] != pb[0]:
            return False
        if (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2 > POS_M ** 2:
            return False
        if abs(pa[3] - pb[3]) > POS_M:
            return False
        if abs(_wrap(pa[4] - pb[4])) > YAW_RAD:
            return False
        if pa[5] is not None and pb[5] is not None and abs(pa[5] - pb[5]) > TOP_M:
            return False
    return True


__all__ = ["Pos", "SceneKey", "scene_key", "matches", "POS_M", "YAW_RAD", "TOP_M"] if False else [
    "SceneKey", "scene_key", "matches", "POS_M", "YAW_RAD", "TOP_M"]
