#!/usr/bin/env python3
"""Warm perception session: the camera stream, SAM 3.1 and FFS load once; captures take well under a second.

``pipeline.perceive.capture`` starts ``pipeline.compute_grasp`` per capture: a new interpreter, the stream,
both TensorRT engines and the GraspGen sampler every time (about 48 s, almost all of it start-up). This
server keeps one :class:`pipeline.grasp_pipeline.GraspPipeline` alive and serves captures over a Unix
socket. Each capture writes the same run-dir layout (depth.npy, disp.npy, params.json, meta.json,
left/right.png, sam2/segmap.npy, sam2/masks.npy; the preview images follow in a background thread).

Run it in the perception venv, in the background, as the only camera/GPU-perception process::

    setsid nohup Grounded-SAM-2/.venv/bin/python -m pipeline.perception_server >outputs/perception_server.log 2>&1 &

Client (any interpreter, numpy-free)::

    from pipeline.perception_client import warm_capture, server_status, stop_server
    runs = warm_capture("box. remote control. tray.", n=3)   # 3 fresh frames -> 3 run dirs

Requests are one JSON line; the reply is one JSON line.
  {"cmd": "ping"}
  {"cmd": "capture", "prompt": "...", "n": 1, "grasp_source": "none", "seg_once": false,
   "interval_s": 0.0, "parallel": true, "lean": true}
  {"cmd": "quit"}

``grasp_source`` defaults to "none": the pick path (``perceive.perception_from_run``) samples its own
candidates from the masks, so the GraspGen pass in ``compute_grasp`` (14 s cold, 0.3-1 s warm) is not read.
``seg_once`` with n > 1 segments the first frame only and reuses its masks on the later frames: for a
table-init burst of a static scene.
``interval_s`` spaces the frames of a burst: FFS table-plane noise is correlated over about a second
(tilt std 0.08 deg within 1.3 s, 0.15-0.17 deg across seconds), so a table reference needs spaced frames. The server exits after ``--idle-min`` minutes without a request,
so a forgotten session does not hold the camera.

Dry run: passive capture only. Nothing here commands the arm.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.perception_client import DEFAULT_SOCK  # noqa: E402


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float):
        return round(x, 2)
    return x


class Server:
    def __init__(self, args: argparse.Namespace) -> None:
        from pipeline.grasp_pipeline import GraspPipeline

        t = time.perf_counter()
        self.pipe = GraspPipeline(jetson=args.jetson, start_stream=True, grasp_source="none",
                                  depth_backend=args.depth_backend, seg_backend=args.seg_backend,
                                  out_root=args.out_root)
        self.load_ms = (time.perf_counter() - t) * 1e3
        self.t0 = time.time()
        self.n_captures = 0
        self.lock = threading.Lock()
        self.last_request = time.time()
        self.warm_ms: Dict[str, Any] = {}
        self._last_ts = 0.0
        if args.warmup:
            # one throw-away pass so the first real capture is warm (TensorRT contexts, CUDA graphs, allocator)
            t = time.perf_counter()
            try:
                r = self.pipe.compute_grasp(args.warmup, run_cgn=False, lean=True, parallel=True,
                                            grasp_source="none", fresh_after=time.time())
                self.warm_ms = {"warmup_capture": (time.perf_counter() - t) * 1e3, "run": r.run_dir.name}
                self._discard(r.run_dir)
            except Exception as e:  # noqa: BLE001  (no detections is fine for a warm-up)
                self.warm_ms = {"warmup_capture": (time.perf_counter() - t) * 1e3, "error": str(e)[:200]}

    @staticmethod
    def _discard(run_dir: Path) -> None:
        import shutil

        time.sleep(0.5)                      # let the preview writer finish before removing the dir
        shutil.rmtree(run_dir, ignore_errors=True)

    def status(self) -> Dict[str, Any]:
        p = self.pipe
        return {"ok": True, "pid": os.getpid(), "uptime_s": time.time() - self.t0, "load_ms": self.load_ms,
                "warm": self.warm_ms, "captures": self.n_captures, "seg_backend": p.seg_backend,
                "depth_backend": p.depth_backend, "seg_runtime": getattr(p.segmenter, "runtime", "?"),
                "depth_runtime": getattr(p.depth_model, "runtime", "?"), "out_root": str(p.out_root)}

    def capture(self, req: Dict[str, Any]) -> Dict[str, Any]:
        prompt = req.get("prompt") or "box. remote control. tray."
        n = max(1, min(int(req.get("n", 1)), 20))
        seg_once = bool(req.get("seg_once", False))
        interval_s = max(0.0, min(float(req.get("interval_s", 0.0)), 5.0))
        out, timing = [], []
        t_req = time.time()
        seg = None
        for i in range(n):
            if i and interval_s:
                time.sleep(max(0.0, interval_s - (time.time() - self._last_ts)))
            t = time.perf_counter()
            r = self.pipe.compute_grasp(prompt, run_cgn=False, lean=bool(req.get("lean", True)),
                                        parallel=bool(req.get("parallel", True)),
                                        grasp_source=str(req.get("grasp_source", "none")),
                                        fresh_after=t_req if i == 0 else self._last_ts,
                                        seg_from=seg if (seg_once and i > 0) else None)
            self._last_ts = float(r.meta["timestamp"])
            if seg_once and seg is None:
                seg = self.pipe.last_seg
            tm = dict(r.meta["timing_ms"])
            tm["wall"] = (time.perf_counter() - t) * 1e3
            out.append(str(r.run_dir))
            timing.append(tm)
            self.n_captures += 1
        return {"ok": True, "run_dirs": out, "timing_ms": timing, "labels": r.labels,
                "frame_ts": self._last_ts}

    def handle(self, line: str) -> Dict[str, Any]:
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            return {"ok": False, "error": f"bad request: {e}"}
        cmd = req.get("cmd")
        self.last_request = time.time()
        with self.lock:                      # one capture at a time: one camera, one GPU queue
            try:
                if cmd == "ping":
                    return self.status()
                if cmd == "capture":
                    return self.capture(req)
                if cmd == "quit":
                    return {"ok": True, "quit": True}
                return {"ok": False, "error": f"unknown cmd {cmd!r}"}
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}

    def close(self) -> None:
        for th in getattr(self.pipe, "pending_writes", []):
            th.join(timeout=5)
        self.pipe.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sock", default=os.environ.get("OPENARM_PERCEPTION_SOCK", str(DEFAULT_SOCK)))
    ap.add_argument("--jetson", default="192.168.50.168")
    ap.add_argument("--depth-backend", default=None)
    ap.add_argument("--seg-backend", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--idle-min", type=float, default=30.0, help="exit after this long without a request")
    ap.add_argument("--warmup", default="box. remote control. tray.", help="prompt for a throw-away pass ('' = none)")
    args = ap.parse_args()

    sock_path = Path(args.sock)
    if sock_path.exists():
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(sock_path))
            s.close()
            sys.exit(f"a perception server already listens on {sock_path}")
        except OSError:
            sock_path.unlink()
    srv = Server(args)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ls.bind(str(sock_path))
    ls.listen(4)
    ls.settimeout(5.0)
    print(json.dumps({"listening": str(sock_path), **_jsonable(srv.status())}), flush=True)
    try:
        while True:
            if time.time() - srv.last_request > args.idle_min * 60:
                print(f"idle {args.idle_min} min: exiting", flush=True)
                break
            try:
                conn, _ = ls.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(120.0)
                f = conn.makefile("rwb")
                line = f.readline().decode()
                rep = srv.handle(line)
                f.write((json.dumps(_jsonable(rep)) + "\n").encode())
                f.flush()
                print(json.dumps({"req": line.strip()[:200], "ok": rep.get("ok"),
                                  "runs": [Path(r).name for r in rep.get("run_dirs", [])],
                                  "error": rep.get("error")}), flush=True)
                if rep.get("quit"):
                    break
    finally:
        ls.close()
        sock_path.unlink(missing_ok=True)
        srv.close()


if __name__ == "__main__":
    main()
