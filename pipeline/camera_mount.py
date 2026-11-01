"""Load camera_mount.yaml (assembly, optical, place pose)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import yaml

from pipeline.hand_eye import xyz_rpy_to_T

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOUNT = Path(__file__).resolve().parent / "calib" / "camera_mount.yaml"
DESC_MOUNT = (
    Path.home()
    / "Projects/Work/openarm_ros2/openarm_description/assets/robot/openarm_v1.0/config/camera/camera_mount.yaml"
)


def load_camera_mount(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load mount YAML. Prefers explicit path, else pipeline/calib, else description."""
    if path is not None:
        path = Path(path)
    elif DEFAULT_MOUNT.is_file():
        path = DEFAULT_MOUNT
    elif DESC_MOUNT.is_file():
        path = DESC_MOUNT
    else:
        raise FileNotFoundError(
            f"camera_mount.yaml not found at {DEFAULT_MOUNT} or {DESC_MOUNT}"
        )
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    place = raw.get("place") or {}
    place_xyz = np.asarray(place.get("xyz", [0.35, 0.0, 0.20]), dtype=np.float64)
    place_rpy = np.asarray(place.get("rpy", [3.14159, 0.0, 0.0]), dtype=np.float64)
    return {
        "path": str(path.resolve()),
        "placeholder": bool(raw.get("placeholder", True)),
        "parent_frame": str(raw.get("parent_frame", "openarm_body_link0")),
        "child_frame": str(raw.get("child_frame", "left_camera")),
        "assembly_xyz": np.asarray(raw.get("assembly_xyz", [0, 0, 0.698]), dtype=np.float64),
        "assembly_rpy": np.asarray(raw.get("assembly_rpy", [0, 0, 0]), dtype=np.float64),
        "optical_xyz": np.asarray(raw.get("optical_xyz", [0, 0, 0]), dtype=np.float64),
        "optical_rpy": np.asarray(raw.get("optical_rpy", [0, 0, 0]), dtype=np.float64),
        "place_xyz": place_xyz.reshape(3),
        "place_rpy": place_rpy.reshape(3),
        "T_base_place": xyz_rpy_to_T(place_xyz, place_rpy),
    }
