"""Load camera→OpenArm base (hand-eye) extrinsics from YAML.

``hand_eye.yaml`` is generated from the head mount in ``openarm_description``
(``camera_mount.yaml``), but its pitch is not pure CAD: it was fitted on
2026-11-01 against physical ground-truth points seen through this same camera
pipeline, after the head was re-fitted. That matters here.

On paper the two frames differ: the file looks like the raw URDF optical pose,
while every depth map is built from ``Q`` and back-projected with ``P1``, i.e.
in the rectified left image, which is the raw frame rotated by ``R1``
(1.24 deg, ``calib/stereo_params.yaml``). Composing ``R1`` looks like the
obvious fix and is available as ``rectified=True``, but it is NOT the default:

* the desk plane in the recorded runs is 1.0 deg from level with the stored
  pose and 2.1 deg with ``R1`` composed, i.e. composing makes the physical
  scene worse, not better;
* the 2026-11-01 fit landed known points within 2-3.5 mm using the stored pose,
  and a 1.24 deg error at 0.4-0.6 m would have shown up as 9-13 mm.

So the stored pose already absorbs the rectification: it is a fitted extrinsic,
not a bare CAD pose. Do not enable ``rectified=True`` on the live arm. If the
mount is ever re-measured from CAD, the two conventions have to be made
consistent in one step (new pose + ``rectified`` flag) and validated against
fiducials. Details and the numbers: ``docs/CAMERA_FRAME_RECTIFICATION.md``.
"""

from __future__ import annotations

import functools
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAND_EYE = Path(__file__).resolve().parent / "calib" / "hand_eye.yaml"
DEFAULT_STEREO_PARAMS = Path(__file__).resolve().parent / "calib" / "stereo_params.yaml"


def rpy_to_rotation(rpy: np.ndarray) -> np.ndarray:
    """Fixed-axis R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = [float(x) for x in np.asarray(rpy, dtype=np.float64).reshape(3)]
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def xyz_rpy_to_T(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_rotation(rpy)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return T


@functools.lru_cache(maxsize=8)
def _read_R1(stereo_path: str) -> Optional[np.ndarray]:
    with Path(stereo_path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    R1 = raw.get("R1")
    if R1 is None:
        return None
    return np.asarray(R1, dtype=np.float64).reshape(3, 3)


def load_rectification_R(
    stereo_path: Optional[Union[str, Path]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """R1 (raw left camera -> rectified left camera) from the stereo calibration.

    ``params`` wins when given (a run's ``params.json`` carries the R1 that
    produced that depth map). Rotation is resolution independent, so a scaled
    copy of the calibration gives the same R1.
    """
    R: Optional[np.ndarray]
    if params is not None:
        R1 = params.get("R1")
        R = None if R1 is None else np.asarray(R1, dtype=np.float64).reshape(3, 3)
    else:
        R = _read_R1(str(Path(stereo_path or DEFAULT_STEREO_PARAMS).resolve()))

    if R is None:
        warnings.warn(
            "stereo calibration has no R1; hand-eye uses the raw (unrectified) "
            "camera frame. Depth points will carry the rectification bias.",
            stacklevel=2,
        )
        return np.eye(3, dtype=np.float64)
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or float(np.linalg.det(R)) <= 0:
        raise ValueError(f"R1 is not a proper rotation matrix (det={np.linalg.det(R):.6f})")
    return R


def compose_rectified(T_body_raw: np.ndarray, R_rect: np.ndarray) -> np.ndarray:
    """T_body_rect = T_body_raw @ R1.T, because x_raw = R1.T @ x_rect."""
    T = np.asarray(T_body_raw, dtype=np.float64).reshape(4, 4).copy()
    T[:3, :3] = T[:3, :3] @ np.asarray(R_rect, dtype=np.float64).reshape(3, 3).T
    return T


def rectification_angle_deg(R_rect: np.ndarray) -> float:
    """Rotation magnitude of R1 in degrees (1.24 on this rig)."""
    R = np.asarray(R_rect, dtype=np.float64).reshape(3, 3)
    c = (float(np.trace(R)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))


def load_hand_eye(
    path: Optional[Union[str, Path]] = None,
    *,
    rectified: bool = False,
    stereo_path: Optional[Union[str, Path]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load hand-eye YAML.

    Returns a dict with:

    * ``T_base_cam`` - body to camera that the pipeline uses. Default is the
      stored pose (``rectified=False``), which is what was fitted against
      physical ground truth in 2026-11 and what every current target uses.
      ``rectified=True`` composes ``R1`` for experiments only: it assumes the
      stored pose is the bare URDF mount. Read
      ``docs/CAMERA_FRAME_RECTIFICATION.md`` before turning it on.
    * ``T_base_cam_raw`` - the URDF ``left_camera`` pose, always.
    * ``rectification_R`` - ``R1`` that was applied (identity when ``rectified=False``).
    * ``frame`` - ``"rectified_left"`` or ``"left_camera_raw"``.
    """
    path = Path(path or DEFAULT_HAND_EYE)
    if not path.is_file():
        raise FileNotFoundError(f"hand-eye YAML not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    xyz = np.asarray(raw.get("xyz", [0, 0, 0]), dtype=np.float64).reshape(3)
    rpy = np.asarray(raw.get("rpy", [0, 0, 0]), dtype=np.float64).reshape(3)
    T_raw = xyz_rpy_to_T(xyz, rpy)

    R1 = load_rectification_R(stereo_path, params) if rectified else np.eye(3)
    T = compose_rectified(T_raw, R1) if rectified else T_raw.copy()

    grip = raw.get("gripper") or {}
    return {
        "path": str(path.resolve()),
        "placeholder": bool(raw.get("placeholder", False)),
        "parent_frame": str(raw.get("parent_frame", "openarm_link0")),
        "child_frame": str(raw.get("child_frame", "left_camera")),
        "frame": "rectified_left" if rectified else "left_camera_raw",
        "rectified": bool(rectified),
        "xyz": xyz,
        "rpy": rpy,
        "T_base_cam": T,
        "T_base_cam_raw": T_raw.copy(),
        "rectification_R": np.asarray(R1, dtype=np.float64).copy(),
        "gripper": {
            "open": float(grip.get("open", 0.042)),
            "closed": float(grip.get("closed", 0.004)),
            "max_effort": float(grip.get("max_effort", 10.0)),
        },
    }


def assert_executable(hand_eye: Dict[str, Any]) -> None:
    """Raise if hand-eye is still a placeholder (unsafe for --execute)."""
    if hand_eye.get("placeholder", False):
        raise RuntimeError(
            f"hand-eye still marked placeholder: true in {hand_eye.get('path')}. "
            "Fill xyz/rpy with a real camera→base transform, set placeholder: false, "
            "then re-run with --execute."
        )
