"""Live camera frame identity, freshness and calibration consistency.

``scene.npz`` is published by ``studio.camera_worker`` for the live 3D view and for
the supervised desk/air checks. File modification time alone is not evidence that a
new, valid frame from the expected camera arrived: a touched old file, a fresh
one-byte file, zero depth or a camera with a shifted calibration all looked fresh.

This module is the single validator for that file.  It checks, on every new
publication:

* the file was written recently and after the caller's starting time;
* the source frame sequence number and source arrival time strictly advance and
  the frame time is recent;
* the stream resolution, left/right rectified projections ``P1``/``P2``, depth
  conversion ``Q`` and stereo baseline match the local calibration file scaled to
  the 640 x 400 live stream;
* ``hand_eye.yaml``, ``camera_mount.yaml``, the fitted correction and the static
  table height agree (``hand_correction.require_whole``);
* depth is finite over a useful part of the image, in a plausible range and not
  constant; the left image is non-empty; and neither depth nor image repeats an
  earlier frame in the session.

Offline tests can pass a synthetic ``ExpectedCamera``; live code uses the default
constructor, which reads the repository calibration.  No ROS, camera or service
is touched here.  ``SceneWatch.check()`` is safe to call from the Studio worker and
from Stop/loss monitoring; it keeps its own last accepted sequence and time.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import calib as calib_mod
from . import hand_correction
from .hand_eye import load_hand_eye
from .sync_camera_mount import body_to_camera_T, load_mount
from .table_guard import GuardError

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_WIDTH, EXPECTED_HEIGHT = 640, 400
EXPECTED_SHAPE = (EXPECTED_HEIGHT, EXPECTED_WIDTH)       # numpy (rows, cols)
MAX_FILE_AGE_S = 1.5
MAX_FRAME_AGE_S = 2.0
P1_TOL = 1e-4
Q_TOL = 1e-4
BASELINE_TOL_M = 1e-5
MODEL_TOL = 1e-5
SOURCE_ID = "studio.camera_worker"


class CameraError(GuardError, ValueError):
    """The live scene or its calibration cannot be trusted."""


@dataclass(frozen=True)
class ExpectedCamera:
    shape: Tuple[int, int]                 # (height, width)
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    baseline_m: float
    calib_sha256: str
    T_body_cam: np.ndarray
    model_sha256: str
    model_state: str

    def matrices(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "P1": self.P1.tolist(),
            "P2": self.P2.tolist(),
            "Q": self.Q.tolist(),
            "baseline_m": self.baseline_m,
            "calib_sha256": self.calib_sha256,
        }


def calibration_digest(P1: np.ndarray, P2: np.ndarray, Q: np.ndarray, shape: Tuple[int, int],
                       baseline_m: float) -> str:
    """Stable identity of the projection and depth-conversion inputs."""
    payload = {
        "shape": [int(shape[0]), int(shape[1])],
        "P1": np.asarray(P1, dtype=np.float64).reshape(3, 4).tolist(),
        "P2": np.asarray(P2, dtype=np.float64).reshape(3, 4).tolist(),
        "Q": np.asarray(Q, dtype=np.float64).reshape(4, 4).tolist(),
        "baseline_m": float(baseline_m),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _matrices(P1: Any, P2: Any, Q: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        p1 = np.asarray(P1, dtype=np.float64).reshape(3, 4)
        p2 = np.asarray(P2, dtype=np.float64).reshape(3, 4)
        q = np.asarray(Q, dtype=np.float64).reshape(4, 4)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CameraError("invalid camera projection or depth matrix") from exc
    if not (np.isfinite(p1).all() and np.isfinite(p2).all() and np.isfinite(q).all()):
        raise CameraError("non-finite camera projection or depth matrix")
    if min(p1[0, 0], p1[1, 1], p2[0, 0], p2[1, 1]) <= 0 or q[2, 3] <= 0 or q[3, 2] == 0:
        raise CameraError("invalid camera focal length or depth conversion")
    if not np.allclose(p1[:3, :3], p2[:3, :3], atol=1e-6, rtol=0):
        raise CameraError("P1 and P2 intrinsics disagree")
    if abs(float(p2[0, 3])) <= 0:
        raise CameraError("stereo projection has no baseline term")
    return p1, p2, q


def _baseline(P1: np.ndarray, P2: np.ndarray) -> float:
    value = abs(float(P2[0, 3])) / float(P2[0, 0])
    if not math.isfinite(value) or value <= 0:
        raise CameraError("invalid stereo baseline")
    return value


def identity_from_params(params: Dict[str, Any], *, shape: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """Validate a calibration dict (as held by the camera source) and return its identity."""
    if not isinstance(params, dict):
        raise CameraError("camera calibration must be a mapping")
    for key in ("P1", "P2", "Q"):
        if params.get(key) is None:
            raise CameraError(f"camera calibration lacks {key}")
    p1, p2, q = _matrices(params["P1"], params["P2"], params["Q"])
    try:
        eye = calib_mod.stereo_eye_size(params)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CameraError(f"invalid camera calibration resolution: {exc}") from exc
    if shape is not None:
        shape = (int(shape[0]), int(shape[1]))
        if eye is not None and eye != (shape[1], shape[0]):
            raise CameraError("camera calibration resolution does not match the frame")
        if shape != EXPECTED_SHAPE:
            raise CameraError(f"camera frame must be {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}")
        hw = shape
    elif eye is not None:
        hw = (eye[1], eye[0])
    else:
        raise CameraError("camera calibration has no usable resolution")
    if hw != EXPECTED_SHAPE:
        raise CameraError(f"camera calibration must be scaled to {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}")
    baseline = _baseline(p1, p2)
    measured = params.get("baseline_measured_m")
    if measured is not None:
        try:
            measured = float(measured)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CameraError("invalid measured stereo baseline") from exc
        if not math.isfinite(measured) or measured <= 0 or abs(measured - baseline) > 1e-4:
            raise CameraError("stereo projection baseline disagrees with calibration")
    # Use a scaled copy only for the public validation helper, so malformed
    # matrices are rejected before they reach depth projection.
    try:
        calib_mod.validate_live_calibration({**params, "P1": p1, "P2": p2, "Q": q}, require_resolution=True)
    except ValueError as exc:
        raise CameraError(f"invalid camera calibration: {exc}") from exc
    return {
        "shape": hw,
        "P1": p1,
        "P2": p2,
        "Q": q,
        "baseline_m": baseline,
        "calib_sha256": calibration_digest(p1, p2, q, hw, baseline),
    }


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def load_expected_camera(root: Optional[Path] = None) -> ExpectedCamera:
    """Expected live camera and its agreed model, or refuse.

    The local ``stereo_params.yaml`` is scaled to the live 640 x 400 eye stream.
    The stored hand-eye pose, the body/camera mount chain and the fitted correction
    must agree, and the repository parts (including the static table height) must be
    all corrected or all plain: a mixed installation is refused.
    """
    root = Path(root or ROOT)
    state = hand_correction.require_whole(root)
    if state not in (hand_correction.CORRECTED, hand_correction.PLAIN):
        raise CameraError(f"camera/arm model state is not usable: {state}")
    stereo_path = root / "pipeline" / "calib" / "stereo_params.yaml"
    try:
        raw = calib_mod.load_yaml(stereo_path)
        eye = calib_mod.stereo_eye_size(raw)
        if eye is None:
            raise CameraError("stereo_params.yaml has no resolution")
        if eye != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
            raw = calib_mod.scale_stereo_params(raw, EXPECTED_WIDTH, EXPECTED_HEIGHT)
        ident = identity_from_params(raw, shape=EXPECTED_SHAPE)
    except CameraError:
        raise
    except Exception as exc:  # noqa: BLE001 - malformed calibration is a refusal
        raise CameraError(f"cannot read local stereo calibration: {exc}") from exc

    try:
        he = load_hand_eye(root / "pipeline" / "calib" / "hand_eye.yaml")
        mount = body_to_camera_T(load_mount(root / "pipeline" / "calib" / "camera_mount.yaml"))
        fitted = hand_correction.load().T_body_cam
    except Exception as exc:  # noqa: BLE001
        raise CameraError(f"cannot read camera model: {exc}") from exc
    if he.get("placeholder", True):
        raise CameraError("hand_eye.yaml is still placeholder")
    T = np.asarray(he["T_base_cam"], dtype=np.float64)
    for label, other in (("camera_mount.yaml", mount), ("left_hand_correction.json", fitted)):
        if _max_abs(T, other) > MODEL_TOL:
            raise CameraError(f"hand_eye.yaml disagrees with {label}")
    model_payload = {
        "calib_sha256": ident["calib_sha256"],
        "T_body_cam": T.tolist(),
        "state": state,
    }
    model_sha = hashlib.sha256(json.dumps(model_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return ExpectedCamera(
        shape=EXPECTED_SHAPE,
        P1=ident["P1"],
        P2=ident["P2"],
        Q=ident["Q"],
        baseline_m=ident["baseline_m"],
        calib_sha256=ident["calib_sha256"],
        T_body_cam=T,
        model_sha256=model_sha,
        model_state=state,
    )


def verify_capture_params(params: Dict[str, Any], expected: ExpectedCamera, *,
                          T_body_cam: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Check one saved perception capture against the expected live camera."""
    ident = identity_from_params(params, shape=expected.shape)
    if _max_abs(ident["P1"], expected.P1) > P1_TOL:
        raise CameraError("capture P1 does not match the expected calibration")
    if _max_abs(ident["P2"], expected.P2) > P1_TOL:
        raise CameraError("capture P2 does not match the expected calibration")
    if _max_abs(ident["Q"], expected.Q) > Q_TOL:
        raise CameraError("capture Q does not match the expected calibration")
    if abs(ident["baseline_m"] - expected.baseline_m) > BASELINE_TOL_M:
        raise CameraError("capture stereo baseline does not match the expected calibration")
    if T_body_cam is not None and _max_abs(T_body_cam, expected.T_body_cam) > MODEL_TOL:
        raise CameraError("capture transform does not match the expected camera model")
    return {
        **ident,
        "P1": ident["P1"].tolist(),
        "P2": ident["P2"].tolist(),
        "Q": ident["Q"].tolist(),
    }


def scene_metadata(frame: Any, params: Dict[str, Any], shape: Tuple[int, int]) -> Dict[str, Any]:
    """Extra npz fields written with each live scene publication."""
    ident = identity_from_params(params, shape=shape)
    seq = getattr(frame, "sequence", None)
    ts = getattr(frame, "timestamp", None)
    if isinstance(seq, bool) or not isinstance(seq, (int, np.integer)) or int(seq) < 0:
        raise CameraError("stereo frame has no usable sequence number")
    if isinstance(ts, bool) or not isinstance(ts, (int, float, np.integer, np.floating)) or not math.isfinite(float(ts)):
        raise CameraError("stereo frame has no usable timestamp")
    return {
        "frame_seq": int(seq),
        "frame_ts": float(ts),
        "source": SOURCE_ID,
        "calib_sha256": ident["calib_sha256"],
        "baseline_m": float(ident["baseline_m"]),
        "P2": ident["P2"],
        "Q": ident["Q"],
    }


def _scalar_str(z: Any, key: str) -> str:
    try:
        arr = np.asarray(z[key])
    except KeyError as exc:
        raise CameraError(f"scene.npz lacks {key}; restart the Studio camera worker") from exc
    if arr.ndim != 0:
        raise CameraError(f"scene.npz field {key} is not a scalar")
    value = arr.item()
    if not isinstance(value, str):
        raise CameraError(f"scene.npz field {key} is not text")
    return value


def _scalar_number(z: Any, key: str) -> float:
    try:
        arr = np.asarray(z[key])
    except KeyError as exc:
        raise CameraError(f"scene.npz lacks {key}; restart the Studio camera worker") from exc
    if arr.ndim != 0 or arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise CameraError(f"scene.npz field {key} is not a number")
    value = float(arr.item())
    if not math.isfinite(value):
        raise CameraError(f"scene.npz field {key} is not finite")
    return value


def _array(z: Any, key: str) -> np.ndarray:
    try:
        return np.asarray(z[key])
    except KeyError as exc:
        raise CameraError(f"scene.npz lacks {key}") from exc


def _digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


class SceneWatch:
    """Validate a sequence of ``scene.npz`` publications from one camera session.

    ``read()`` is used by capture loops: it returns ``(depth, P1, meta)`` for a new
    valid publication, ``None`` when no newer fresh file exists (or a duplicate
    publication), and raises :class:`CameraError` for anything unsafe. ``check()``
    is used by continuous monitoring: the current file must stay fresh and every
    newer publication must be valid and advance sequence and source time.
    """

    def __init__(self, expected: Optional[ExpectedCamera] = None, *,
                 max_file_age_s: float = MAX_FILE_AGE_S, max_frame_age_s: float = MAX_FRAME_AGE_S):
        self.expected = expected if expected is not None else load_expected_camera()
        self.max_file_age_s = float(max_file_age_s)
        self.max_frame_age_s = float(max_frame_age_s)
        if not (math.isfinite(self.max_file_age_s) and self.max_file_age_s > 0
                and math.isfinite(self.max_frame_age_s) and self.max_frame_age_s > 0):
            raise ValueError("freshness limits must be positive")
        self.last_mtime_ns = 0
        self.last_seq: Optional[int] = None
        self.last_frame_ts: Optional[float] = None
        self.last_path: Optional[Path] = None
        self.last_meta: Optional[Dict[str, Any]] = None
        self.last_stat: Optional[Tuple[int, int]] = None
        self.used: set[str] = set()
        self.last_p1: Optional[np.ndarray] = None
        self.last_depth: Optional[np.ndarray] = None

    def _validate(self, data: Any, stamp: int, now_ns: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        try:
            files = set(data.files)
        except Exception as exc:  # noqa: BLE001
            raise CameraError("scene.npz is unreadable") from exc
        required = {"depth", "bgr", "P1", "P2", "Q", "frame_seq", "frame_ts", "source", "calib_sha256"}
        missing = required - files
        if missing:
            raise CameraError("scene.npz lacks frame identity or calibration fields: "
                              + ", ".join(sorted(missing)))
        source = _scalar_str(data, "source")
        if source != SOURCE_ID:
            raise CameraError("scene.npz has an unknown source")
        seq_raw = _scalar_number(data, "frame_seq")
        if not seq_raw.is_integer() or seq_raw < 0 or seq_raw > 2**63 - 1:
            raise CameraError("scene.npz has an invalid frame sequence number")
        seq = int(seq_raw)
        ts = _scalar_number(data, "frame_ts")
        if self.last_seq is not None and seq <= self.last_seq:
            raise CameraError("camera frame sequence did not advance")
        if self.last_frame_ts is not None and ts <= self.last_frame_ts:
            raise CameraError("camera frame time did not advance")
        now_s = now_ns / 1e9
        age_s = now_s - ts
        if age_s < -0.05 or age_s > self.max_frame_age_s:
            raise CameraError("camera source frame is stale")

        depth = _array(data, "depth")
        bgr = _array(data, "bgr")
        if depth.ndim != 2 or bgr.shape != depth.shape + (3,):
            raise CameraError("inconsistent stereo dimensions")
        if tuple(depth.shape) != tuple(self.expected.shape):
            raise CameraError(
                f"camera frame is {depth.shape[1]}x{depth.shape[0]}, expected "
                f"{self.expected.shape[1]}x{self.expected.shape[0]}")
        if depth.dtype == bool or not np.issubdtype(depth.dtype, np.number):
            raise CameraError("scene.npz depth is not numeric")
        if bgr.dtype != np.uint8:
            raise CameraError("scene.npz left image is not 8-bit colour")
        if int(bgr.max()) == int(bgr.min()):
            raise CameraError("scene.npz left image is blank")

        p1 = _array(data, "P1")
        p2 = _array(data, "P2")
        q = _array(data, "Q")
        try:
            p1 = np.asarray(p1, dtype=np.float64).reshape(3, 4)
            p2 = np.asarray(p2, dtype=np.float64).reshape(3, 4)
            q = np.asarray(q, dtype=np.float64).reshape(4, 4)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CameraError("invalid camera matrices in scene.npz") from exc
        p1, p2, q = _matrices(p1, p2, q)
        baseline = _baseline(p1, p2)
        stored_digest = _scalar_str(data, "calib_sha256")
        own_digest = calibration_digest(p1, p2, q, depth.shape, baseline)
        if stored_digest != own_digest:
            raise CameraError("scene.npz calibration identity does not match its matrices")
        expected = self.expected
        if _max_abs(p1, expected.P1) > P1_TOL:
            raise CameraError("camera P1 does not match the expected calibration")
        if _max_abs(p2, expected.P2) > P1_TOL:
            raise CameraError("camera P2 does not match the expected calibration")
        if _max_abs(q, expected.Q) > Q_TOL:
            raise CameraError("camera Q does not match the expected calibration")
        if abs(baseline - expected.baseline_m) > BASELINE_TOL_M:
            raise CameraError("camera baseline does not match the expected calibration")
        if "baseline_m" in files:
            stored_base = _scalar_number(data, "baseline_m")
            if abs(stored_base - baseline) > BASELINE_TOL_M:
                raise CameraError("scene.npz baseline field disagrees with its matrices")

        depth_f = np.asarray(depth, dtype=np.float64)
        finite = np.isfinite(depth_f)
        plausible = finite & (depth_f >= 0.05) & (depth_f <= 5.0)
        if float(plausible.mean()) < 0.5:
            raise CameraError("scene.npz depth has too few valid measurements")
        vals = depth_f[plausible]
        if not np.isfinite(vals).all() or float(np.ptp(vals)) <= 0.005:
            raise CameraError("scene.npz depth is empty or constant")

        d_hash, i_hash = _digest(depth), _digest(bgr)
        if d_hash in self.used or i_hash in self.used:
            return None, None, {}
        meta = {
            "written_ns": int(stamp),
            "frame_seq": seq,
            "frame_ts": ts,
            "depth_sha256": d_hash,
            "image_sha256": i_hash,
            "calibration_sha256": own_digest,
            "baseline_m": baseline,
            "shape": [int(depth.shape[0]), int(depth.shape[1])],
            "source": source,
            "depth_valid_fraction": float(plausible.mean()),
        }
        return depth, p1, meta

    def read(self, path: Path, after_ns: int = 0, *, now_ns: Optional[int] = None
             ) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
        """Read a newer fresh publication, or return None while waiting for one."""
        path = Path(path)
        now_ns = time.time_ns() if now_ns is None else int(now_ns)
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise CameraError(f"cannot read scene.npz: {exc}") from exc
        with stream:
            try:
                st = os.fstat(stream.fileno())
            except OSError as exc:
                raise CameraError(f"cannot stat scene.npz: {exc}") from exc
            stamp = int(st.st_mtime_ns)
            if stamp <= max(int(after_ns), self.last_mtime_ns):
                return None
            age_ns = now_ns - stamp
            if age_ns < 0 or age_ns > int(self.max_file_age_s * 1e9):
                return None
            try:
                with np.load(stream, allow_pickle=False) as data:
                    depth, p1, meta = self._validate(data, stamp, now_ns)
            except CameraError:
                raise
            except Exception as exc:  # noqa: BLE001 - corrupt npz / archive
                raise CameraError(f"scene.npz is corrupt or incomplete: {type(exc).__name__}") from exc
        if meta == {}:
            return None
        self.last_mtime_ns = stamp
        self.last_seq = meta["frame_seq"]
        self.last_frame_ts = meta["frame_ts"]
        self.last_path = path
        self.last_meta = meta
        self.last_stat = (int(st.st_ino), int(st.st_size))
        self.used.update((meta["depth_sha256"], meta["image_sha256"]))
        self.last_p1 = p1
        self.last_depth = depth
        return depth, p1, meta

    def check(self, path: Path, *, now_ns: Optional[int] = None) -> Dict[str, Any]:
        """Continuous freshness check for monitoring: raise on any loss or change."""
        path = Path(path)
        now_ns = time.time_ns() if now_ns is None else int(now_ns)
        if self.last_path is not None and self.last_path != path:
            raise CameraError("scene.npz path changed during monitoring")
        try:
            st = path.stat()
        except FileNotFoundError as exc:
            raise CameraError("Lost Studio or camera updates: scene.npz missing") from exc
        except OSError as exc:
            raise CameraError(f"Lost Studio or camera updates: {exc}") from exc
        stamp = int(st.st_mtime_ns)
        current_stat = (int(st.st_ino), int(st.st_size))
        if self.last_meta is None:
            got = self.read(path, after_ns=0, now_ns=now_ns)
            if got is None:
                raise CameraError("Lost Studio or camera updates: no fresh frame")
        elif stamp > self.last_mtime_ns or current_stat != self.last_stat:
            got = self.read(path, after_ns=self.last_mtime_ns, now_ns=now_ns)
            if got is None:
                if stamp > self.last_mtime_ns:
                    raise CameraError("Camera update repeated or did not advance")
                raise CameraError("Lost Studio or camera updates: stale file")
        elif stamp < self.last_mtime_ns:
            raise CameraError("scene.npz publication time went backwards")
        age_ns = now_ns - self.last_mtime_ns
        if age_ns < 0 or age_ns > int(self.max_file_age_s * 1e9):
            raise CameraError("Lost Studio or camera updates")
        frame_age = now_ns / 1e9 - float(self.last_frame_ts)
        if frame_age < -0.05 or frame_age > self.max_frame_age_s:
            raise CameraError("Lost Studio or camera updates: frame too old")
        return dict(self.last_meta)

    def reset(self) -> None:
        """Forget the previous session; callers must do this only when starting one."""
        self.last_mtime_ns = 0
        self.last_seq = self.last_frame_ts = None
        self.last_path = self.last_meta = self.last_stat = self.last_p1 = self.last_depth = None
        self.used.clear()
