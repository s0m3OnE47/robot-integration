"""Grasp sources behind one interface: GraspGen-X (default), analytic sampler, Contact-GraspNet.

``generate_segment_grasps(source, depth, mask, K, T_body_cam, ...)`` returns the per-segment
payload the pipeline already reads (``grasps`` 4x4 in the LEFT CAMERA frame in the
Contact-GraspNet / analytic-sampler convention: origin at the TCP between the jaws,
+Z approach, +X closing; plus ``scores``, ``widths``, ``source``), so
``autonomy.rank_candidates``, ``perceive.raise_thin_grasps``, the workspace box and the
table guard consume it unchanged (``grasp_select.R_CGN_TO_TCP`` maps +X closing onto the
OpenArm jaws' +Y).

Select with ``OPENARM_GRASP_SOURCE=graspgenx|analytic|cgn`` (default graspgenx).
GraspGen-X runs in its own venv through pipeline/graspgen_worker.py; ``OPENARM_GRASPGEN_RUNTIME``
picks its TensorRT denoiser (default) or PyTorch.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASPGENX_ROOT = Path(os.environ.get("OPENARM_GRASPGENX_ROOT", Path.home() / "Projects/Work/grasp-candidates/GraspGenX"))
GRASPGENX_PY = Path(os.environ.get("OPENARM_GRASPGENX_PYTHON", GRASPGENX_ROOT / ".venv" / "bin" / "python"))
WORKER = Path(__file__).resolve().parent / "graspgen_worker.py"
SOURCES = ("graspgenx", "analytic", "cgn")
DEFAULT_SOURCE = "graspgenx"
TCP_DEPTH = 0.090  # graspgen_worker.OPENARM_TCP_DEPTH


def resolve_source(source: Optional[str] = None) -> str:
    s = (source or os.environ.get("OPENARM_GRASP_SOURCE") or DEFAULT_SOURCE).strip().lower()
    if s in ("graspgenx", "graspgen-x", "graspgen"):
        return "graspgenx"
    if s in ("analytic", "antipodal", "sampler"):
        return "analytic"
    if s in ("cgn", "contact-graspnet", "contact_graspnet"):
        return "cgn"
    raise ValueError(f"unknown grasp source {s!r}; choose one of {SOURCES}")


class GraspGenX:
    """Client for pipeline/graspgen_worker.py (persistent process in the GraspGenX venv)."""

    def __init__(self, *, runtime: Optional[str] = None, precision: Optional[str] = None,
                 startup_timeout_s: float = 900.0):
        self.requested_runtime = (runtime or os.environ.get("OPENARM_GRASPGEN_RUNTIME") or "trt").lower()
        self.precision = precision or os.environ.get("OPENARM_GRASPGEN_PRECISION", "fp16")
        if not GRASPGENX_PY.exists():
            raise FileNotFoundError(f"GraspGenX venv not found at {GRASPGENX_PY}; see docs/GRASP_POSE_TEST_REPORT.md")
        env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        self._proc = subprocess.Popen([str(GRASPGENX_PY), "-I", str(WORKER), "--runtime", self.requested_runtime,
                                       "--precision", self.precision], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=sys.stderr, cwd=str(GRASPGENX_ROOT), env=env)
        self._lock = threading.Lock()
        box: Dict[str, Any] = {}

        def _w() -> None:
            try:
                box["h"] = self._recv_header()
            except Exception as e:  # noqa: BLE001
                box["e"] = e

        t = threading.Thread(target=_w, daemon=True)
        t.start()
        t.join(startup_timeout_s)
        h = box.get("h") or {}
        if t.is_alive() or "e" in box or not h.get("ok"):
            self.close()
            raise RuntimeError(f"GraspGenX worker failed to start: {box.get('e') or h.get('error') or 'timeout'}")
        self.runtime = h.get("runtime", "pytorch")
        self.info = h
        self.last_ms: Dict[str, float] = {}
        self.peak_mib = float("nan")

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            c = self._proc.stdout.read(n - len(buf))
            if not c:
                raise EOFError(f"GraspGenX worker closed (exit {self._proc.poll()})")
            buf.extend(c)
        return bytes(buf)

    def _recv_header(self) -> Dict[str, Any]:
        (n,) = struct.unpack("<I", self._recv_exact(4))
        return json.loads(self._recv_exact(n).decode("utf-8"))

    def _send(self, header: Dict[str, Any], payload: bytes = b"") -> None:
        hb = json.dumps(header).encode("utf-8")
        self._proc.stdin.write(struct.pack("<I", len(hb)) + hb + payload)
        self._proc.stdin.flush()

    def close(self) -> None:
        p, self._proc = getattr(self, "_proc", None), None
        if p is None:
            return
        try:
            if p.poll() is None:
                hb = json.dumps({"cmd": "quit"}).encode("utf-8")
                p.stdin.write(struct.pack("<I", len(hb)) + hb)
                p.stdin.flush()
            p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            p.kill()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def grasps(self, pc_body: np.ndarray, *, num_grasps: int = 200, topk: int = 60, planner: str = "graspmoe"):
        """Object points (gravity-aligned body frame) -> (K x 4 x 4 GraspGenX base poses, conf, tags)."""
        pc = np.ascontiguousarray(pc_body, dtype=np.float32).reshape(-1, 3)
        with self._lock:
            self._send({"cmd": "grasps", "n": int(len(pc)), "num_grasps": num_grasps, "topk": topk,
                        "planner": planner}, pc.tobytes())
            h = self._recv_header()
            if not h.get("ok"):
                raise RuntimeError(f"GraspGenX worker error: {h.get('error')}")
            k = int(h["k"])
            G = np.frombuffer(self._recv_exact(k * 64), np.float32).reshape(k, 4, 4).astype(np.float64)
        self.last_ms = h.get("ms", {})
        self.peak_mib = float(h.get("peak_mib", float("nan")))
        return G, np.asarray(h["conf"], np.float64), list(h.get("tags", []))


_client: Optional[GraspGenX] = None


def get_client() -> GraspGenX:
    global _client
    if _client is None:
        _client = GraspGenX()
    return _client


def graspgenx_segment(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, T_body_cam: np.ndarray, *,
                      client: Optional[GraspGenX] = None, max_points: int = 2048, topk: int = 60,
                      num_grasps: int = 200, label: str = "") -> Optional[Dict[str, Any]]:
    """GraspGen-X grasps for one mask, as a segment payload (camera frame, TCP origin)."""
    from .grasp_sampler import estimate_width_for_pose, mask_points

    body, _, _ = mask_points(depth, mask, K, T_body_cam)
    if len(body) < 40:
        return None
    if len(body) > max_points:
        body = body[np.random.default_rng(0).choice(len(body), max_points, replace=False)]
    c = client or get_client()
    t = time.perf_counter()
    G, conf, tags = c.grasps(body, num_grasps=num_grasps, topk=topk)
    ms = (time.perf_counter() - t) * 1e3
    if len(G) == 0:
        return None
    T_tcp = G @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, TCP_DEPTH], [0, 0, 0, 1]], dtype=np.float64)
    T_cam_body = np.linalg.inv(np.asarray(T_body_cam, dtype=np.float64))
    T_cam = T_cam_body[None] @ T_tcp
    widths = []
    for Tc in T_cam:
        w = estimate_width_for_pose(depth, mask, K, T_body_cam, Tc)
        widths.append(None if w is None else round(float(w), 4))
    order = np.argsort(-conf)
    return {"grasps": [np.round(T_cam[i], 6).tolist() for i in order],
            "scores": [round(float(conf[i]), 4) for i in order],
            "widths": [widths[i] for i in order],
            "branches": [tags[i] if i < len(tags) else "" for i in order],
            "source": f"graspgenx[{c.runtime}]", "label": label,
            "timing_ms": {"client": ms, **{k: float(v) for k, v in c.last_ms.items()}}}


def generate_segment_grasps(source: str, depth: np.ndarray, mask: np.ndarray, K: np.ndarray,
                            T_body_cam: np.ndarray, *, label: str = "", cfg: Any = None,
                            stride: int = 1) -> Optional[Dict[str, Any]]:
    """One mask -> segment payload, from the selected source (``cgn`` is run-level, see export_cgn)."""
    source = resolve_source(source)
    if source == "graspgenx":
        return graspgenx_segment(depth, mask, K, T_body_cam, label=label)
    if source == "analytic":
        from .grasp_sampler import sample_mask, to_cgn_json

        cands = sample_mask(depth, mask, K, T_body_cam, cfg=cfg, stride=stride)
        return to_cgn_json(cands, seg_id="x", label=label)["segments"]["x"] if cands else None
    raise ValueError("Contact-GraspNet runs on a whole scene.npz (pipeline.export_cgn.run_contact_graspnet), "
                     "not per mask; use compute_grasp --cgn-python or pipeline.grasp_sources_bench")
