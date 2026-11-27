"""Client for ``pipeline.perception_server`` (stdlib only: works from the ROS interpreter and the tests).

    from pipeline.perception_client import warm_capture, server_status, stop_server
    run_dirs = warm_capture("box. remote control. tray.", n=1)       # -> [Path]
    r = warm_capture_detail("box. remote control. tray.", n=3, seg_once=True)   # + per-capture timing

``warm_capture`` raises ``ServerUnavailable`` when no server listens (start it as in the server's
docstring), ``LookupError`` on no detections and ``RuntimeError`` on any other capture failure.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOCK = ROOT / "outputs" / ".perception_server.sock"


class ServerUnavailable(ConnectionError):
    pass


def _sock_path() -> Path:
    return Path(os.environ.get("OPENARM_PERCEPTION_SOCK", str(DEFAULT_SOCK)))


def request(req: Dict[str, Any], *, timeout_s: float = 120.0) -> Dict[str, Any]:
    p = _sock_path()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(str(p))
    except OSError as e:
        s.close()
        raise ServerUnavailable(f"no perception server on {p}: {e}") from e
    with s:
        f = s.makefile("rwb")
        f.write((json.dumps(req) + "\n").encode())
        f.flush()
        line = f.readline()
    if not line:
        raise RuntimeError("perception server closed the connection")
    return json.loads(line)


def server_status() -> Dict[str, Any]:
    return request({"cmd": "ping"}, timeout_s=10.0)


def server_available() -> bool:
    try:
        return bool(server_status().get("ok"))
    except (ServerUnavailable, OSError, ValueError):
        return False


def stop_server() -> Dict[str, Any]:
    return request({"cmd": "quit"}, timeout_s=30.0)


def warm_capture_detail(prompt: str, *, n: int = 1, seg_once: bool = False, interval_s: float = 0.0,
                        grasp_source: str = "none",
                        parallel: bool = True, lean: bool = True, timeout_s: float = 120.0) -> Dict[str, Any]:
    r = request({"cmd": "capture", "prompt": prompt, "n": int(n), "seg_once": bool(seg_once),
                 "interval_s": float(interval_s), "grasp_source": grasp_source, "parallel": bool(parallel), "lean": bool(lean)}, timeout_s=timeout_s)
    if not r.get("ok"):
        err = str(r.get("error", "capture failed"))
        if "No detections" in err:
            raise LookupError(f"no detections for {prompt!r}")
        raise RuntimeError(f"warm capture failed for {prompt!r}: {err}")
    return r


def warm_capture(prompt: str, *, n: int = 1, **kw: Any) -> List[Path]:
    """n fresh frames of the stream -> n run dirs (same layout as ``pipeline.compute_grasp``)."""
    return [Path(d) for d in warm_capture_detail(prompt, n=n, **kw)["run_dirs"]]


__all__ = ["DEFAULT_SOCK", "ServerUnavailable", "request", "server_status", "server_available", "stop_server",
           "warm_capture", "warm_capture_detail"]
