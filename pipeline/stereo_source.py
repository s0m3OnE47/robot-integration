"""SBS stereo receiver + camera matrix loading.

Uses an external system-Python GStreamer worker when the current OpenCV build
cannot open RTP pipelines (common with pip OpenCV wheels).
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from . import calib as calib_mod

DEFAULT_JETSON_IP = "192.168.50.168"
WORKER_SCRIPT = Path(__file__).resolve().parent / "gst_worker.py"
SYSTEM_PYTHON = Path(os.environ.get("STEREO_SYSTEM_PYTHON", "/usr/bin/python3"))


def _recvexact(sock: socket.socket, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        part = sock.recv(n - len(chunks))
        if not part:
            raise ConnectionError("socket closed while reading matrix payload")
        chunks.extend(part)
    return bytes(chunks)


def read_length_prefixed_json(sock: socket.socket, timeout: float = 10.0) -> Dict[str, Any]:
    sock.settimeout(timeout)
    header = _recvexact(sock, 4)
    (nbytes,) = struct.unpack(">I", header)
    if nbytes <= 0 or nbytes > 16 * 1024 * 1024:
        raise ValueError(f"invalid matrix payload length {nbytes}")
    raw = _recvexact(sock, nbytes)
    return json.loads(raw.decode("utf-8"))


def fetch_matrices_tcp(jetson: str, matrix_port: int = 5001, timeout: float = 10.0) -> Dict[str, Any]:
    sock = socket.create_connection((jetson, matrix_port), timeout=timeout)
    try:
        return read_length_prefixed_json(sock, timeout=timeout)
    finally:
        sock.close()


def build_receive_pipeline(port: int) -> str:
    return (
        f'udpsrc port={int(port)} caps="application/x-rtp,media=video,'
        f'encoding-name=H264,payload=96" ! '
        f"rtpjitterbuffer latency=50 ! rtph264depay ! h264parse ! "
        f"avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! "
        f"appsink drop=true sync=false max-buffers=2"
    )


def split_sbs(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mid = frame_bgr.shape[1] // 2
    return frame_bgr[:, :mid].copy(), frame_bgr[:, mid:].copy()


@dataclass
class StereoFrame:
    left_bgr: np.ndarray
    right_bgr: np.ndarray
    sbs_bgr: np.ndarray
    timestamp: float
    sequence: int = 0


class StereoSource:
    """Receive rectified SBS H.264 and expose the latest left/right pair."""

    def __init__(
        self,
        jetson: str = DEFAULT_JETSON_IP,
        port: int = 5000,
        matrix_port: int = 5001,
        *,
        params: Optional[Dict[str, Any]] = None,
        skip_tcp_matrices: bool = False,
        ssh_calib: bool = False,
        calib_yaml: Optional[str] = None,
        system_python: Optional[str] = None,
    ):
        self.jetson = jetson
        self.port = port
        self.matrix_port = matrix_port
        self.params: Dict[str, Any] = dict(params or {})
        self._skip_tcp = skip_tcp_matrices
        self._ssh_calib = ssh_calib
        self._calib_yaml = calib_yaml
        self._system_python = Path(system_python or SYSTEM_PYTHON)

        self._cap: Optional[cv2.VideoCapture] = None
        self._worker: Optional[subprocess.Popen] = None
        self._shm_dir: Optional[Path] = None
        self._mode: Optional[str] = None  # "opencv" | "worker"
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._latest: Optional[StereoFrame] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_seq = -1
        self._frame_sequence = 0

    def _make_frame(self, left: np.ndarray, right: np.ndarray, frame: np.ndarray) -> StereoFrame:
        """One delivered frame with a monotonically increasing sequence number."""
        self._frame_sequence += 1
        return StereoFrame(left, right, frame, time.time(), self._frame_sequence)

    def load_params(self) -> Dict[str, Any]:
        if not self._skip_tcp:
            try:
                params = fetch_matrices_tcp(self.jetson, self.matrix_port)
                calib_mod.validate_live_calibration(params, require_resolution=True)
                self.params = params
                print(
                    f"TCP matrices: eye "
                    f"{self.params.get('eye_width')}x{self.params.get('eye_height')}, "
                    f"baseline={self.params.get('baseline_measured_m')} m"
                )
                return self.params
            except (OSError, ValueError) as exc:
                print(f"Warning: TCP matrices unavailable ({exc})")

        eye_w, eye_h = calib_mod.stereo_eye_size(self.params) or (None, None)

        try:
            if self._calib_yaml:
                params = calib_mod.load_calib(
                    yaml_path=self._calib_yaml,
                    eye_w=eye_w,
                    eye_h=eye_h,
                    scale=bool(eye_w and eye_h),
                )
            elif self._ssh_calib:
                params = calib_mod.load_calib(
                    ssh=True,
                    ssh_host=calib_mod.DEFAULT_SSH_HOST,
                    eye_w=eye_w,
                    eye_h=eye_h,
                    scale=bool(eye_w and eye_h),
                )
            elif calib_mod.DEFAULT_LOCAL_CACHE.is_file():
                params = calib_mod.load_calib(
                    yaml_path=calib_mod.DEFAULT_LOCAL_CACHE,
                    eye_w=eye_w,
                    eye_h=eye_h,
                    scale=bool(eye_w and eye_h),
                )
            else:
                params = calib_mod.load_calib(
                    ssh=True,
                    ssh_host=calib_mod.DEFAULT_SSH_HOST,
                    eye_w=eye_w,
                    eye_h=eye_h,
                    scale=bool(eye_w and eye_h),
                )
            calib_mod.validate_live_calibration(params)
            self.params = params
            print(
                f"Loaded calib YAML (eye "
                f"{self.params.get('eye_width') or self.params.get('image_width')}x"
                f"{self.params.get('eye_height') or self.params.get('image_height')})"
            )
        except Exception as exc:
            try:
                calib_mod.validate_live_calibration(self.params)
            except ValueError:
                raise RuntimeError(
                    "No camera matrices. Start Jetson matrix TCP, or use "
                    "--ssh-calib / --calib-yaml."
                ) from exc
            print(f"Warning: calib YAML failed ({exc}); keeping existing params")
        return self.params

    def _try_opencv(self) -> bool:
        desc = build_receive_pipeline(self.port)
        cap = cv2.VideoCapture(desc, cv2.CAP_GSTREAMER)
        self._cap = cap
        if not cap.isOpened():
            cap.release()
            self._cap = None
            return False
        # Confirm a frame can be read (some builds open then fail).
        deadline = time.time() + 2.0
        while time.time() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                self._mode = "opencv"
                left, right = split_sbs(frame)
                self._maybe_rescale_params(left)
                with self._lock:
                    self._latest = self._make_frame(left, right, frame)
                return True
            time.sleep(0.05)
        cap.release()
        self._cap = None
        return False

    def _start_worker(self) -> None:
        self._shm_dir = Path(tempfile.mkdtemp(prefix="stereo_sbs_"))
        cmd = [
            str(self._system_python),
            str(WORKER_SCRIPT),
            "--port",
            str(self.port),
            "--out-dir",
            str(self._shm_dir),
            "--backend",
            "auto",
        ]
        # Do not inherit conda LD_LIBRARY_PATH — it breaks system OpenCV/GStreamer.
        worker_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME")
        }
        # Quiet worker logs; failures still surface if the process exits early.
        worker_env["GST_WORKER_QUIET"] = "1"
        self._worker = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=worker_env,
        )
        self._mode = "worker"
        # Wait until first frame appears.
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if self._worker.poll() is not None:
                out = self._worker.stdout.read() if self._worker.stdout else ""
                raise RuntimeError(f"gst_worker exited early:\n{out}")
            frame = self._read_worker_frame()
            if frame is not None:
                left, right = split_sbs(frame)
                self._maybe_rescale_params(left)
                with self._lock:
                    self._latest = self._make_frame(left, right, frame)
                return
            time.sleep(0.05)
        raise TimeoutError("gst_worker produced no frames within 10s")

    def _read_worker_frame(self) -> Optional[np.ndarray]:
        shm_dir = self._shm_dir
        if shm_dir is None:
            return None
        meta_path = shm_dir / "meta.json"
        frame_path = shm_dir / "frame.npy"
        if not meta_path.is_file() or not frame_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            seq = int(meta["seq"])
            if seq == self._last_seq:
                return None
            frame = np.load(str(frame_path))
            self._last_seq = seq
            return frame
        except Exception:
            return None

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                if self._thread is not None and self._thread.is_alive():
                    return
                self.stop()
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("previous stereo receiver is still stopping")
            self._last_seq = -1
            try:
                if not self.params:
                    self.load_params()
                else:
                    calib_mod.validate_live_calibration(self.params)
                if not self._try_opencv():
                    self._start_worker()
                self._running = True
                self._thread = threading.Thread(target=self._grab_loop, name="stereo-grab", daemon=True)
                self._thread.start()
            except Exception:
                self.stop()
                raise

    def _maybe_rescale_params(self, left: np.ndarray) -> None:
        h, w = left.shape[:2]
        if not self.params:
            return
        if self.params.get("eye_width") == w and self.params.get("eye_height") == h:
            return
        if calib_mod.stereo_eye_size(self.params) not in (None, (w, h)):
            self.params = calib_mod.scale_stereo_params(self.params, w, h)
        else:
            self.params["eye_width"], self.params["eye_height"] = w, h

    def _grab_loop(self) -> None:
        cap = self._cap
        try:
            while self._running:
                frame = None
                if self._mode == "opencv" and cap is not None:
                    ok, frame = cap.read()
                    if not ok:
                        frame = None
                elif self._mode == "worker":
                    frame = self._read_worker_frame()
                if frame is None:
                    time.sleep(0.005)
                    continue
                left, right = split_sbs(frame)
                with self._lock:
                    if not self._running:
                        return
                    self._maybe_rescale_params(left)
                    self._latest = self._make_frame(left, right, frame)
        finally:
            # Only the reader releases a capture that could still be inside read().
            if cap is not None:
                cap.release()
                self._cap = None

    def get_latest(self, timeout: float = 5.0) -> StereoFrame:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._latest is not None:
                    return self._latest
            time.sleep(0.02)
        raise TimeoutError(f"no stereo frame received within {timeout}s (UDP port {self.port})")

    def wait_for_fresh(self, older_than: float, timeout: float = 5.0) -> StereoFrame:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._latest is not None and self._latest.timestamp > older_than:
                    return self._latest
            time.sleep(0.02)
        return self.get_latest(timeout=0.1)

    def stop(self) -> None:
        with self._lifecycle_lock:
            with self._lock:
                self._running = False
                self._latest = None
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None
            if self._thread is None and self._cap is not None:
                self._cap.release()
                self._cap = None
            if self._worker is not None:
                if self._worker.poll() is None:
                    self._worker.terminate()
                try:
                    self._worker.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._worker.kill()
                    self._worker.wait()
                self._worker = None
            if self._shm_dir is not None:
                for p in self._shm_dir.glob("*"):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                try:
                    self._shm_dir.rmdir()
                except OSError:
                    pass
                self._shm_dir = None
            self._mode = None
            self._last_seq = -1

    def __enter__(self) -> "StereoSource":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
