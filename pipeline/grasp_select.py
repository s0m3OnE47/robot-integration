"""Select best Contact-GraspNet grasp and build base-frame pick waypoints."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# CGN gripper frame -> OpenArm hand_tcp. Both approach along +Z, but CGN and
# grasp_sampler close along +X and the OpenArm jaws travel along +Y (URDF
# finger_joint axes are 0 +-1 0; table_guard.FINGER_SPREAD_Y agrees). So TCP +Y =
# grasp +X: a 90 deg roll about the approach. Identity here closed the jaws along
# the object's other axis, along the length of a 114 mm remote they cannot span.
R_CGN_TO_TCP = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _as_T(mat: Any) -> np.ndarray:
    T = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    return T


def load_grasps_json(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def select_best_grasp(
    grasps: Dict[str, Any],
) -> Tuple[str, np.ndarray, float, Optional[np.ndarray]]:
    """Return (seg_id, T_cam_4x4, score, contact_xyz_or_None) for highest score."""
    segments = grasps.get("segments", grasps)
    best: Optional[Tuple[str, np.ndarray, float, Optional[np.ndarray]]] = None
    for seg_id, payload in segments.items():
        Ts = payload.get("grasps") or []
        scores = payload.get("scores") or []
        cps = payload.get("contact_pts")
        for i, T in enumerate(Ts):
            s = float(scores[i]) if i < len(scores) else 0.0
            c = None
            if cps is not None and i < len(cps):
                c = np.asarray(cps[i], dtype=np.float64).reshape(3)
            cand = (str(seg_id), _as_T(T), s, c)
            if best is None or s > best[2]:
                best = cand
    if best is None:
        raise ValueError("no grasps in grasps.json")
    return best


def apply_gripper_frame(T_cam_cgn: np.ndarray) -> np.ndarray:
    """Map CGN grasp frame into OpenArm hand_tcp convention (still in camera)."""
    T = _as_T(T_cam_cgn).copy()
    R = T[:3, :3] @ R_CGN_TO_TCP
    T[:3, :3] = R
    return T


def cam_grasp_to_base(T_cam_grasp: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    return _as_T(T_base_cam) @ apply_gripper_frame(T_cam_grasp)


def translate_in_frame(T: np.ndarray, xyz_local: np.ndarray) -> np.ndarray:
    """Apply local translation: T_out = T @ Trans(xyz_local)."""
    Trans = np.eye(4, dtype=np.float64)
    Trans[:3, 3] = np.asarray(xyz_local, dtype=np.float64).reshape(3)
    return _as_T(T) @ Trans


def translate_in_world(T: np.ndarray, xyz_world: np.ndarray) -> np.ndarray:
    out = _as_T(T).copy()
    out[:3, 3] = out[:3, 3] + np.asarray(xyz_world, dtype=np.float64).reshape(3)
    return out


@dataclass
class PickWaypoints:
    seg_id: str
    score: float
    T_cam_grasp: np.ndarray
    contact_cam: Optional[np.ndarray]
    T_base_grasp: np.ndarray
    T_base_pregrasp: np.ndarray
    T_base_lift: np.ndarray
    T_base_place: Optional[np.ndarray]
    standoff_m: float
    lift_m: float

    def to_dict(self) -> Dict[str, Any]:
        def flat(T: np.ndarray) -> List[List[float]]:
            return _as_T(T).tolist()

        return {
            "seg_id": self.seg_id,
            "score": self.score,
            "standoff_m": self.standoff_m,
            "lift_m": self.lift_m,
            "T_cam_grasp": flat(self.T_cam_grasp),
            "contact_cam": None if self.contact_cam is None else self.contact_cam.tolist(),
            "T_base_pregrasp": flat(self.T_base_pregrasp),
            "T_base_grasp": flat(self.T_base_grasp),
            "T_base_lift": flat(self.T_base_lift),
            "T_base_place": None if self.T_base_place is None else flat(self.T_base_place),
        }


def build_pick_waypoints(
    grasps: Dict[str, Any],
    T_base_cam: np.ndarray,
    *,
    standoff_m: float = 0.08,
    lift_m: float = 0.08,
    T_base_place: Optional[np.ndarray] = None,
) -> PickWaypoints:
    """Best grasp → base-frame pregrasp / grasp / lift [/ place] poses.

    Pregrasp retreats along gripper -Z (away from object along approach).
    Lift raises the grasp pose along base +Z after closing.
    Place is an optional fixed table-drop pose in the body frame.
    """
    seg_id, T_cam, score, contact = select_best_grasp(grasps)
    T_base_grasp = cam_grasp_to_base(T_cam, T_base_cam)
    T_base_pre = translate_in_frame(T_base_grasp, [0.0, 0.0, -float(standoff_m)])
    T_base_lift = translate_in_world(T_base_grasp, [0.0, 0.0, float(lift_m)])
    place = None if T_base_place is None else _as_T(T_base_place)
    return PickWaypoints(
        seg_id=seg_id,
        score=score,
        T_cam_grasp=T_cam,
        contact_cam=contact,
        T_base_grasp=T_base_grasp,
        T_base_pregrasp=T_base_pre,
        T_base_lift=T_base_lift,
        T_base_place=place,
        standoff_m=float(standoff_m),
        lift_m=float(lift_m),
    )
