#!/usr/bin/env python3
"""Jetson sender for rectified stereo SBS → PC receive_stream.py.

Protocol (matches receive_stream.py / pipeline.stereo_source):
  Video:   H.264 RTP/UDP  →  <PC_IP>:5000
  Matrices: length-prefixed JSON over TCP on Jetson:5001

Rectification uses /opt/camera-calibration (stereo_params.yaml).

Examples:
  python3 scripts/stream_to_pc.py --host 192.168.50.100
  python3 /opt/robot-integration/scripts/stream_to_pc.py --host 192.168.50.100 --preview
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

CALIB_ROOT = Path("/opt/camera-calibration")
if str(CALIB_ROOT) not in sys.path:
    sys.path.insert(0, str(CALIB_ROOT))

from stereo_calib import (  # noqa: E402
    DEFAULT_CALIB_YAML,
    DEFAULT_EYE_HEIGHT,
    DEFAULT_EYE_WIDTH,
    StereoRectifier,
    params_for_json,
)


def parse_size(text: str):
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except Exception as exc:
        raise argparse.ArgumentTypeError("expected WxH, e.g. 640x400") from exc


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--host",
        required=True,
        help="PC IP running receive_stream.py (RTP destination)",
    )
    p.add_argument("--port", type=int, default=5000, help="PC UDP RTP port")
    p.add_argument(
        "--matrix-port",
        type=int,
        default=5001,
        help="Local TCP port that serves scaled camera matrices",
    )
    p.add_argument("--device", default="/dev/video0")
    p.add_argument("--width", type=int, default=3840, help="SBS capture width")
    p.add_argument("--height", type=int, default=1200, help="SBS capture height")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--eye",
        type=parse_size,
        default=f"{DEFAULT_EYE_WIDTH}x{DEFAULT_EYE_HEIGHT}",
        help="Rectified eye size WxH (default 640x400)",
    )
    p.add_argument("--calib", type=Path, default=DEFAULT_CALIB_YAML)
    p.add_argument("--bitrate", type=int, default=4000, help="x264 bitrate kbps")
    p.add_argument("--preview", action="store_true", help="Show local rectified preview")
    p.add_argument(
        "--no-matrices",
        action="store_true",
        help="Do not start the TCP matrix server",
    )
    return p.parse_args()


def open_camera(device: str, width: int, height: int, fps: int):
    gst = (
        f"v4l2src device={device} ! "
        f"video/x-raw,format=UYVY,width={width},height={height},framerate={fps}/1 ! "
        f"videoconvert ! video/x-raw,format=BGR ! "
        f"appsink drop=true sync=false max-buffers=1"
    )
    cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        return cap, "gstreamer"

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera {device}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps > 0:
        cap.set(cv2.CAP_PROP_FPS, fps)
    return cap, "v4l2"


def build_send_pipeline(
    host: str, port: int, width: int, height: int, fps: int, bitrate_kbps: int
) -> str:
    return (
        f"appsrc is-live=true do-timestamp=true format=time "
        f"caps=video/x-raw,format=BGR,width={width},height={height},"
        f"framerate={fps}/1 ! "
        f"videoconvert ! video/x-raw,format=I420 ! "
        f"x264enc tune=zerolatency speed-preset=ultrafast "
        f"bitrate={int(bitrate_kbps)} key-int-max={int(fps)} "
        f"byte-stream=true threads=2 ! "
        f"h264parse ! rtph264pay config-interval=1 pt=96 ! "
        f"udpsink host={host} port={int(port)} sync=false async=false"
    )


class MatrixServer(threading.Thread):
    """Serve length-prefixed JSON stereo params to each TCP client."""

    def __init__(self, port: int, payload: bytes):
        super().__init__(daemon=True, name="matrix-tcp")
        self.port = port
        self.payload = payload
        self._stop = threading.Event()
        self._sock: Optional[socket.socket] = None

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock = sock
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", self.port))
        sock.listen(8)
        sock.settimeout(1.0)
        print(f"Matrix TCP listening on 0.0.0.0:{self.port}")
        while not self._stop.is_set():
            try:
                conn, addr = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                with conn:
                    conn.sendall(self.payload)
                print(f"  sent matrices → {addr[0]}:{addr[1]}")
            except OSError as exc:
                print(f"  matrix send failed ({exc})")
        try:
            sock.close()
        except OSError:
            pass


def make_matrix_payload(params: Dict[str, Any]) -> bytes:
    raw = json.dumps(params_for_json(params), separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(raw)) + raw


def main():
    args = parse_args()
    eye_w, eye_h = args.eye
    stream_w, stream_h = eye_w * 2, eye_h

    if not args.calib.is_file():
        print(f"Missing calibration file: {args.calib}", file=sys.stderr)
        print(
            "Place stereo_params.yaml under "
            "/opt/camera-calibration/data/calibration/",
            file=sys.stderr,
        )
        sys.exit(1)

    rectifier = StereoRectifier(
        calib_path=args.calib, eye_width=eye_w, eye_height=eye_h
    )
    params = dict(rectifier.scaled)
    params["stream_width"] = stream_w
    params["stream_height"] = stream_h
    params["eye_width"] = eye_w
    params["eye_height"] = eye_h

    print(
        f"Rectify {rectifier.calib_w}x{rectifier.calib_h} → "
        f"eye {eye_w}x{eye_h} (SBS {stream_w}x{stream_h})"
    )
    print(f"Calib: {args.calib}")
    print(
        f"Baseline: {params.get('baseline_measured_m')} m → "
        f"RTP {args.host}:{args.port}"
    )

    matrix_thread: Optional[MatrixServer] = None
    if not args.no_matrices:
        matrix_thread = MatrixServer(args.matrix_port, make_matrix_payload(params))
        matrix_thread.start()

    cap, backend = open_camera(args.device, args.width, args.height, args.fps)
    print(f"Camera {args.device} via {backend} @ {args.width}x{args.height}")

    pipeline = build_send_pipeline(
        args.host, args.port, stream_w, stream_h, args.fps, args.bitrate
    )
    print(f"GStreamer send:\n  {pipeline}")
    writer = cv2.VideoWriter(
        pipeline, cv2.CAP_GSTREAMER, 0, float(args.fps), (stream_w, stream_h), True
    )
    if not writer.isOpened():
        cap.release()
        if matrix_thread:
            matrix_thread.stop()
        raise RuntimeError(
            "failed to open GStreamer send pipeline "
            "(need gstreamer1.0-plugins-ugly for x264enc)"
        )

    if args.preview:
        cv2.namedWindow("send-rectified", cv2.WINDOW_NORMAL)

    frames = 0
    t0 = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Frame grab failed; retrying…", file=sys.stderr)
                time.sleep(0.05)
                continue

            rect = rectifier.rectify_sbs(frame)
            if rect.dtype != np.uint8 or rect.ndim != 3:
                raise RuntimeError(f"unexpected frame shape/dtype: {rect.shape} {rect.dtype}")

            writer.write(rect)
            frames += 1

            if args.preview:
                cv2.imshow("send-rectified", rect)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break

            if frames % 90 == 0:
                dt = time.monotonic() - t0
                print(f"  sent {frames} frames (~{frames / dt:.1f} FPS)")
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        writer.release()
        cap.release()
        if matrix_thread is not None:
            matrix_thread.stop()
            matrix_thread.join(timeout=2.0)
        if args.preview:
            cv2.destroyAllWindows()

    print(f"Done: sent {frames} frames")


if __name__ == "__main__":
    main()
