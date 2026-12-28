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
import numpy as np

from pipeline import perception_server as PS
from pipeline.scene_guard import scene_metadata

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


def wanted(now: float) -> bool:
    """Somebody looked at the live scene in the last 5 s (the Studio touches this file)."""
    try:
        return now - (LIVE / "want_depth").stat().st_mtime < 5.0
    except OSError:
        return False


def scene_loop(srv, stop: threading.Event, hz: float = 3.0) -> None:
    """Live depth for the 3D view: only while it is watched, and never while a capture runs."""
    import io

    last = None
    while not stop.wait(1.0 / hz):
        if not wanted(time.time()) or not srv.lock.acquire(blocking=False):
            continue
        try:
            f = srv.pipe.source.get_latest()
            if f is None or f.timestamp == last:
                continue
            last = f.timestamp
            params = srv.pipe.source.params
            depth, _ = srv.pipe.depth_model.depth(f.left_bgr, f.right_bgr, params)
            depth, left, P1 = np.asarray(depth, np.float32), f.left_bgr.copy(), get_rectified_P1(params)
            meta = scene_metadata(f, params, depth.shape)
        except Exception as e:  # noqa: BLE001 - the preview must never stop the server
            print(f"live scene: {type(e).__name__}: {e}", flush=True)
            stop.wait(2.0)
            continue
        finally:
            srv.lock.release()
        b = io.BytesIO()
        np.savez(b, depth=depth, bgr=left, P1=P1, **meta)
        _put(LIVE / "scene.npz", b.getvalue())
        ok = np.isfinite(depth) & (depth > 0.05)
        near = np.where(ok, np.clip((1.5 - np.where(ok, depth, 1.5)) / 1.2, 0, 1) * 255, 0).astype(np.uint8)
        good, jpg = cv2.imencode(".jpg", cv2.applyColorMap(near, cv2.COLORMAP_INFERNO))
        if good:
            _put(LIVE / "depth.jpg", jpg.tobytes())


def get_rectified_P1(params) -> np.ndarray:
    return np.asarray(params["P1"], float).reshape(3, 4)


class StudioServer(PS.Server):
    def __init__(self, args) -> None:
        super().__init__(args)
        self._stop = threading.Event()
        threading.Thread(target=preview_loop, args=(self.pipe.source, self._stop), daemon=True).start()
        self._scene = threading.Thread(target=scene_loop, args=(self, self._stop), daemon=True)
        self._scene.start()

    def close(self) -> None:
        self._stop.set()
        self._scene.join(timeout=3)                         # not in the middle of a GPU pass
        super().close()


if __name__ == "__main__":
    PS.Server = StudioServer
    PS.main()
