"""Load and scale stereo calibration (TCP JSON, local YAML, or SSH from Jetson)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

DEFAULT_SSH_HOST = "aniket@kaioken-jetson.local"
DEFAULT_REMOTE_YAML = (
    "/opt/camera-calibration/data/calibration/stereo_params.yaml"
)
DEFAULT_LOCAL_CACHE = Path(__file__).resolve().parent / "calib" / "stereo_params.yaml"

def _as_np(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    out = _as_np(K).copy()
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    return out


def _scale_P(P: np.ndarray, sx: float, sy: float) -> np.ndarray:
    out = _as_np(P).copy()
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[0, 3] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    out[1, 3] *= sy
    return out


def _scale_Q(Q: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Match /opt/sentience/camera-calibration stereo_calib.scale_params."""
    out = _as_np(Q).copy()
    out[0, 3] *= sx
    out[1, 3] *= sy
    out[2, 3] *= sx
    out[3, 3] *= sx
    return out


def scale_stereo_params(
    params: Dict[str, Any],
    eye_w: int,
    eye_h: int,
    *,
    src_w: Optional[int] = None,
    src_h: Optional[int] = None,
) -> Dict[str, Any]:
    """Scale intrinsics / projection from calib resolution to stream eye size.

    Native calib is typically 1920x1200; rectified stream eyes are 640x400.
    Scaling matches Jetson ``stereo_calib.scale_params``.
    """
    src_w = int(src_w or params.get("calib_image_width") or params.get("image_width") or eye_w)
    src_h = int(src_h or params.get("calib_image_height") or params.get("image_height") or eye_h)
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"invalid calib size {src_w}x{src_h}")
    sx = float(eye_w) / float(src_w)
    sy = float(eye_h) / float(src_h)

    out: Dict[str, Any] = dict(params)
    out["image_width"] = int(eye_w)
    out["image_height"] = int(eye_h)
    out["eye_width"] = int(eye_w)
    out["eye_height"] = int(eye_h)
    out["calib_image_width"] = int(src_w)
    out["calib_image_height"] = int(src_h)
    out["scale_sx"] = sx
    out["scale_sy"] = sy

    for key in ("K1", "K2"):
        if key in params and params[key] is not None:
            m = _scale_K(params[key], sx, sy)
            out[key] = m.tolist() if isinstance(params[key], list) else m
    for key in ("P1", "P2"):
        if key in params and params[key] is not None:
            m = _scale_P(params[key], sx, sy)
            out[key] = m.tolist() if isinstance(params[key], list) else m
    if params.get("Q") is not None:
        m = _scale_Q(params["Q"], sx, sy)
        out["Q"] = m.tolist() if isinstance(params["Q"], list) else m
    return out


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML required to load stereo_params.yaml") from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data


def load_json(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fetch_via_ssh(
    host: str = DEFAULT_SSH_HOST,
    remote_path: str = DEFAULT_REMOTE_YAML,
    local_path: Optional[Union[str, Path]] = None,
) -> Path:
    """scp stereo_params.yaml from Jetson to a local cache path."""
    local_path = Path(local_path or DEFAULT_LOCAL_CACHE)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    src = f"{host}:{remote_path}"
    cmd = ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", src, str(local_path)]
    subprocess.run(cmd, check=True)
    return local_path


def load_calib(
    *,
    yaml_path: Optional[Union[str, Path]] = None,
    json_path: Optional[Union[str, Path]] = None,
    ssh: bool = False,
    ssh_host: str = DEFAULT_SSH_HOST,
    eye_w: Optional[int] = None,
    eye_h: Optional[int] = None,
    scale: bool = True,
) -> Dict[str, Any]:
    """Load calibration from local YAML/JSON and optionally scale to eye size."""
    path: Optional[Path] = None
    if ssh:
        path = fetch_via_ssh(host=ssh_host)
    elif yaml_path:
        path = Path(yaml_path)
    elif json_path:
        path = Path(json_path)
    elif DEFAULT_LOCAL_CACHE.is_file():
        path = DEFAULT_LOCAL_CACHE
    else:
        raise FileNotFoundError(
            "No calibration source: pass yaml_path/json_path, set ssh=True, "
            f"or place a file at {DEFAULT_LOCAL_CACHE}"
        )

    if path.suffix.lower() in (".yaml", ".yml"):
        params = load_yaml(path)
    else:
        params = load_json(path)

    if scale and eye_w and eye_h:
        src_w = int(params.get("image_width") or params.get("calib_image_width") or eye_w)
        src_h = int(params.get("image_height") or params.get("calib_image_height") or eye_h)
        if src_w != eye_w or src_h != eye_h:
            params = scale_stereo_params(params, eye_w, eye_h, src_w=src_w, src_h=src_h)
    return params


def get_K1(params: Dict[str, Any]) -> np.ndarray:
    """Raw (undistorted-but-unrectified) left intrinsics — NOT what the stream carries."""
    return _as_np(params["K1"]).reshape(3, 3)


def get_P1(params: Dict[str, Any]) -> np.ndarray:
    """Rectified left projection matrix (3x4). Depth and CGN live in this frame."""
    return _as_np(params["P1"]).reshape(3, 4)


def get_rectified_K(params: Dict[str, Any]) -> np.ndarray:
    """3x3 intrinsics of the RECTIFIED left image.

    The Jetson sends frames that are already rectified (scripts/stream_to_pc.py,
    ``StereoRectifier.rectify_sbs``), and Q — and therefore every depth value —
    is built for that rectified image. Back-projecting with ``K1`` instead puts
    a lateral scale error of ``P1.fx / K1.fx - 1`` on every 3D point, which is
    ~4.9 % on this rig.

    Order: P1 -> derive from Q -> K1 (last resort, warns: unrectified).
    """
    if params.get("P1") is not None:
        return get_P1(params)[:3, :3].copy()
    if params.get("Q") is not None:
        Q = get_Q(params)
        # cv2.stereoRectify Q: [1,0,0,-cx; 0,1,0,-cy; 0,0,0,f; 0,0,-1/Tx,(cx-cx')/Tx]
        K = np.eye(3, dtype=np.float64)
        K[0, 0] = K[1, 1] = float(Q[2, 3])
        K[0, 2] = -float(Q[0, 3])
        K[1, 2] = -float(Q[1, 3])
        return K
    if params.get("K1") is not None:
        import warnings

        warnings.warn(
            "stereo params have neither P1 nor Q; falling back to the UNRECTIFIED "
            "K1. 3D points will be laterally scaled by P1.fx/K1.fx.",
            RuntimeWarning,
            stacklevel=2,
        )
        return get_K1(params)
    raise KeyError("stereo params have no P1, Q or K1 (no usable left intrinsics)")


def get_Q(params: Dict[str, Any]) -> np.ndarray:
    return _as_np(params["Q"]).reshape(4, 4)


def get_baseline_m(params: Dict[str, Any]) -> float:
    if "baseline_measured_m" in params:
        return float(params["baseline_measured_m"])
    T = _as_np(params["T"]).reshape(-1)
    return float(np.linalg.norm(T))


def ensure_local_calib_cache(
    host: str = DEFAULT_SSH_HOST,
    force: bool = False,
) -> Path:
    """Fetch calib YAML if missing (or force)."""
    dest = DEFAULT_LOCAL_CACHE
    if dest.is_file() and not force:
        return dest
    if shutil.which("scp") is None:
        raise RuntimeError("scp not found; cannot fetch calibration from Jetson")
    return fetch_via_ssh(host=host, local_path=dest)
