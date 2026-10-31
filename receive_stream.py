#!/usr/bin/env python3
"""Standalone PC receiver for Jetson rectified stereo SBS stream.

Copy this single file to the PC. No sentience / stereo_calib package required.

  Video:  H.264 RTP/UDP on local port 5000 (sender pushes to your PC IP)
  Matrices: TCP from Jetson:5001 (length-prefixed JSON)

Deps on the PC:
  sudo apt-get install -y python3-opencv python3-gi gir1.2-gst-1.0 \\
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav

Usage:
  python3 receive_stream.py                  # Jetson default 192.168.50.168
  python3 receive_stream.py --jetson 192.168.50.168 --split
  python3 receive_stream.py --save-params stereo_scaled.json

On the Jetson, run:
  python3 /opt/robot-integration/scripts/stream_to_pc.py --host <THIS_PC_IP>
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

Gst.init(None)

# This Jetson (kaioken) on the LAN used for development
DEFAULT_JETSON_IP = "192.168.50.168"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--jetson",
        type=str,
        default=DEFAULT_JETSON_IP,
        help=f"Jetson IP for TCP matrices (default {DEFAULT_JETSON_IP})",
    )
    p.add_argument("--port", type=int, default=5000, help="Local UDP listen port for RTP")
    p.add_argument("--matrix-port", type=int, default=5001, help="Jetson TCP matrix port")
    p.add_argument(
        "--save-params",
        type=Path,
        default=None,
        help="Write received scaled params JSON to this path",
    )
    p.add_argument(
        "--split",
        action="store_true",
        help="Show left and right in separate windows instead of SBS",
    )
    p.add_argument("--no-display", action="store_true", help="Decode only; no imshow")
    p.add_argument(
        "--skip-matrices",
        action="store_true",
        help="Do not connect for camera matrices (video only)",
    )
    return p.parse_args()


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


def fetch_matrices(jetson: str, matrix_port: int) -> Dict[str, Any]:
    sock = socket.create_connection((jetson, matrix_port), timeout=10.0)
    try:
        return read_length_prefixed_json(sock, timeout=10.0)
    finally:
        sock.close()


def build_receive_pipeline(port: int) -> str:
    return (
        f'udpsrc port={int(port)} caps="application/x-rtp,media=video,'
        f'encoding-name=H264,payload=96" ! '
        f"rtpjitterbuffer latency=50 ! rtph264depay ! h264parse ! "
        f"avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! "
        f"appsink name=sink emit-signals=true sync=false max-buffers=2 drop=true"
    )


def pull_bgr_frame(appsink) -> Optional[np.ndarray]:
    sample = appsink.emit("try-pull-sample", Gst.SECOND // 10)
    if sample is None:
        return None
    buf = sample.get_buffer()
    caps = sample.get_caps()
    structure = caps.get_structure(0)
    width = structure.get_value("width")
    height = structure.get_value("height")
    ok, mapinfo = buf.map(Gst.MapFlags.READ)
    if not ok:
        return None
    try:
        return np.frombuffer(mapinfo.data, dtype=np.uint8).reshape((height, width, 3)).copy()
    finally:
        buf.unmap(mapinfo)


def main():
    args = parse_args()
    params: Dict[str, Any] = {}

    if not args.skip_matrices:
        print(f"Fetching camera matrices from {args.jetson}:{args.matrix_port} ...")
        try:
            params = fetch_matrices(args.jetson, args.matrix_port)
        except OSError as exc:
            print(f"Warning: could not fetch matrices ({exc}); continuing with video only")
        else:
            print(
                f"Received matrices: SBS {params.get('stream_width')}x{params.get('stream_height')} "
                f"(eye {params.get('eye_width')}x{params.get('eye_height')}), "
                f"baseline={params.get('baseline_measured_m')} m"
            )
            if args.save_params:
                args.save_params = Path(args.save_params)
                args.save_params.parent.mkdir(parents=True, exist_ok=True)
                with args.save_params.open("w", encoding="utf-8") as f:
                    json.dump(params, f, indent=2)
                print(f"Wrote {args.save_params}")

    desc = build_receive_pipeline(args.port)
    print(f"GStreamer receive:\n  {desc}")
    pipeline = Gst.parse_launch(desc)
    appsink = pipeline.get_by_name("sink")
    if appsink is None:
        raise RuntimeError("appsink not found")
    pipeline.set_state(Gst.State.PLAYING)

    show = not args.no_display
    if show:
        if args.split:
            cv2.namedWindow("left", cv2.WINDOW_NORMAL)
            cv2.namedWindow("right", cv2.WINDOW_NORMAL)
        else:
            cv2.namedWindow("sbs", cv2.WINDOW_NORMAL)

    print(f"Listening UDP RTP on port {args.port}. q/Esc to quit.")
    frames = 0
    try:
        while True:
            frame = pull_bgr_frame(appsink)
            if frame is None:
                if show and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
                continue
            frames += 1
            if show:
                if args.split and frame.shape[1] >= 2:
                    mid = frame.shape[1] // 2
                    cv2.imshow("left", frame[:, :mid])
                    cv2.imshow("right", frame[:, mid:])
                else:
                    cv2.imshow("sbs", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
            elif frames % 60 == 0:
                print(f"  decoded {frames} frames")
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        pipeline.set_state(Gst.State.NULL)
        if show:
            cv2.destroyAllWindows()

    print(f"Done: decoded {frames} frames")


if __name__ == "__main__":
    main()
