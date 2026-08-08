"""Load camera→OpenArm base (hand-eye) extrinsics from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HAND_EYE = Path(__file__).resolve().parent / "calib" / "hand_eye.yaml"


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


def load_hand_eye(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load hand-eye YAML. Returns dict with T_base_cam, frames, gripper, placeholder."""
    path = Path(path or DEFAULT_HAND_EYE)
    if not path.is_file():
        raise FileNotFoundError(f"hand-eye YAML not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    xyz = np.asarray(raw.get("xyz", [0, 0, 0]), dtype=np.float64).reshape(3)
    rpy = np.asarray(raw.get("rpy", [0, 0, 0]), dtype=np.float64).reshape(3)
    T = xyz_rpy_to_T(xyz, rpy)
    grip = raw.get("gripper") or {}
    return {
        "path": str(path.resolve()),
        "placeholder": bool(raw.get("placeholder", False)),
        "parent_frame": str(raw.get("parent_frame", "openarm_link0")),
        "child_frame": str(raw.get("child_frame", "left_camera")),
        "xyz": xyz,
        "rpy": rpy,
        "T_base_cam": T,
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
