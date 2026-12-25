"""Perception server plus a live-preview writer for the Studio.

The stereo stream (UDP 5000) has room for one receiver, so the Studio cannot open it next to the
perception server. This runs the SAME server (``pipeline.perception_server``: SAM 3.1 + Fast-
FoundationStereo) and adds one thread that drops the newest rectified pair as JPEGs into tmpfs.
Run with the Grounded-SAM-2 venv from the repo root: ``python -m studio.camera_worker``.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2

from pipeline import perception_server as PS

LIVE = Path(os.environ.get("OPENARM_STUDIO_LIVE", "/dev/shm/openarm_studio"))


def _put(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def preview_loop(source, stop: threading.Event, hz: float = 10.0) -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    last = None
    n, t0, fps = 0, time.time(), 0.0
    while not stop.wait(1.0 / hz):
        try:
            f = source.get_latest()
        except Exception:  # noqa: BLE001 - no frame yet, or the stream is reconnecting
            continue
        if f is None or f.timestamp == last:
            continue
        last = f.timestamp
        for name, img in (("left", f.left_bgr), ("right", f.right_bgr)):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                _put(LIVE / f"{name}.jpg", buf.tobytes())
        n += 1
        if time.time() - t0 >= 2.0:
            fps, n, t0 = n / (time.time() - t0), 0, time.time()
        _put(LIVE / "info.json", json.dumps({
            "written": time.time(), "preview_fps": round(fps, 1),
            "size": [int(f.left_bgr.shape[1]), int(f.left_bgr.shape[0])]}).encode())


class StudioServer(PS.Server):
    def __init__(self, args) -> None:
        super().__init__(args)
        self._stop = threading.Event()
        threading.Thread(target=preview_loop, args=(self.pipe.source, self._stop), daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        super().close()


if __name__ == "__main__":
    PS.Server = StudioServer
    PS.main()
