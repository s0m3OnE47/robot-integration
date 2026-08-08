#!/usr/bin/env python3
"""System-Python stereo frame worker (OpenCV+GStreamer or PyGObject).

Writes the latest SBS BGR frame atomically under a directory so the
Grounded-SAM-2 venv (whose OpenCV wheel lacks a working GStreamer backend)
can poll frames without importing gi.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def build_pipeline(port: int) -> str:
    return (
        f'udpsrc port={int(port)} caps="application/x-rtp,media=video,'
        f'encoding-name=H264,payload=96" ! '
        f"rtpjitterbuffer latency=50 ! rtph264depay ! h264parse ! "
        f"avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! "
        f"appsink drop=true sync=false max-buffers=2"
    )


def write_frame(out_dir: Path, frame: np.ndarray, seq: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "frame.tmp.npy"
    final = out_dir / "frame.npy"
    meta_tmp = out_dir / "meta.tmp.json"
    meta = out_dir / "meta.json"
    np.save(str(tmp), frame)
    os.replace(tmp, final)
    meta_tmp.write_text(
        json.dumps(
            {
                "seq": seq,
                "shape": list(frame.shape),
                "dtype": str(frame.dtype),
                "timestamp": time.time(),
            }
        ),
        encoding="utf-8",
    )
    os.replace(meta_tmp, meta)


def _quiet() -> bool:
    return os.environ.get("GST_WORKER_QUIET", "") == "1"


def grab_opencv(port: int, out_dir: Path) -> None:
    desc = build_pipeline(port)
    if not _quiet():
        print(f"gst_worker OpenCV: {desc}", flush=True)
    cap = cv2.VideoCapture(desc, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open GStreamer pipeline")
    seq = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            write_frame(out_dir, frame, seq)
            seq += 1
    finally:
        cap.release()


def grab_gi(port: int, out_dir: Path) -> None:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    desc = (
        f'udpsrc port={int(port)} caps="application/x-rtp,media=video,'
        f'encoding-name=H264,payload=96" ! '
        f"rtpjitterbuffer latency=50 ! rtph264depay ! h264parse ! "
        f"avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! "
        f"appsink name=sink emit-signals=true sync=false max-buffers=2 drop=true"
    )
    if not _quiet():
        print(f"gst_worker GI: {desc}", flush=True)
    pipeline = Gst.parse_launch(desc)
    appsink = pipeline.get_by_name("sink")
    pipeline.set_state(Gst.State.PLAYING)
    seq = 0
    try:
        while True:
            sample = appsink.emit("try-pull-sample", Gst.SECOND // 10)
            if sample is None:
                continue
            buf = sample.get_buffer()
            caps = sample.get_caps().get_structure(0)
            w = caps.get_value("width")
            h = caps.get_value("height")
            ok, mapinfo = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                frame = np.frombuffer(mapinfo.data, dtype=np.uint8).reshape((h, w, 3)).copy()
            finally:
                buf.unmap(mapinfo)
            write_frame(out_dir, frame, seq)
            seq += 1
    finally:
        pipeline.set_state(Gst.State.NULL)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--backend", choices=("auto", "opencv", "gi"), default="auto")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ready = args.out_dir / "ready"
    ready.write_text("1", encoding="utf-8")

    backend = args.backend
    if backend == "auto":
        try:
            grab_opencv(args.port, args.out_dir)
            return
        except Exception as exc:
            if not _quiet():
                print(f"OpenCV backend failed ({exc}); trying gi", flush=True)
            backend = "gi"
    if backend == "opencv":
        grab_opencv(args.port, args.out_dir)
    else:
        grab_gi(args.port, args.out_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
