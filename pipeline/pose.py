#!/usr/bin/env python3
"""6D object pose and tracking with FoundationPose, from a SAM 3.1 mask + FFS depth.

API
    fp = FoundationPoseTracker(mesh="remote")              # or a path to a mesh in metres
    T_cam_obj = fp.register(left_bgr, depth_m, mask, K)    # first frame
    T_cam_obj = fp.track(left_bgr, depth_m, K)             # every following frame
    fp.last_ms, fp.runtime

CLI (live, Jetson UDP stream; perception only, nothing moves)
    Grounded-SAM-2/.venv/bin/python -m pipeline.pose --object remote --prompt "remote control." \
        --duration 30 --log outputs/pose/remote_live.csv
  registers on the first frame (SAM 3.1 mask + FFS depth), then tracks with FFS depth each
  frame and logs pose (camera and body frame) and FPS.

Meshes. FoundationPose's model-based mode needs a mesh per object. ``OBJECT_MESHES`` holds
primitive meshes built from dimensions we actually know:
  * ``remote`` - 114 x 34 x 14.6 mm box (user-supplied footprint; calipered 12.5-16.7 mm taper, mean slab);
  * ``box:<L>x<W>x<H>`` - any box/package from tape-measured dimensions in mm.
Tape, scissors and the lotus cups have no measured geometry, so they are not supported
in model-based mode (model-free mode needs reference views and BundleSDF, not built).
"""

from __future__ import annotations

import argparse
import csv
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FP_ROOT = Path(os.environ.get("OPENARM_FP_ROOT", Path.home() / "Projects/Work/grasp-candidates/FoundationPose"))
FP_PY = Path(os.environ.get("OPENARM_FP_PYTHON", Path.home() / "miniconda3/envs/foundationpose/bin/python"))
WORKER = Path(__file__).resolve().parent / "pose_worker.py"
MESH_DIR = ROOT / "outputs" / "pose" / "meshes"
# remote: 114 x 34 mm footprint (user-supplied); thickness calipered 2026-11-12 at 12.5 mm (thin end)
# to 16.7 mm (thick end). Which end is thick is not known (the stereo does not resolve the taper), so
# the mesh is a slab of the mean, 14.6 mm.
OBJECT_DIMS_MM = {"remote": (114.0, 34.0, 14.6)}


def box_mesh_path(name: str) -> Path:
    """OBJ for a known object or ``box:LxWxH`` (mm), written under outputs/pose/meshes/."""
    if name.startswith("box:"):
        dims = tuple(float(v) for v in name[4:].lower().split("x"))
        tag = "box_" + "x".join(f"{d:g}" for d in dims)
    elif name in OBJECT_DIMS_MM:
        dims = OBJECT_DIMS_MM[name]
        tag = f"{name}_" + "x".join(f"{d:g}" for d in dims)  # dims in the name: a changed size is a new file
    else:
        raise ValueError(f"no geometry for {name!r}: known {sorted(OBJECT_DIMS_MM)} or box:LxWxH (mm)")
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    p = MESH_DIR / f"{tag}.obj"
    if not p.exists():
        L, W, H = (d / 1000.0 for d in dims)
        # subdivided box (FoundationPose samples model points from vertices)
        n = 8
        verts, faces = [], []
        for axis in range(3):
            for sign in (-1, 1):
                base = len(verts)
                u_ax, v_ax = [a for a in range(3) if a != axis]
                ext = np.array([L, W, H]) / 2
                for i in range(n + 1):
                    for j in range(n + 1):
                        x = np.zeros(3)
                        x[axis] = sign * ext[axis]
                        x[u_ax] = -ext[u_ax] + 2 * ext[u_ax] * i / n
                        x[v_ax] = -ext[v_ax] + 2 * ext[v_ax] * j / n
                        verts.append(x)
                for i in range(n):
                    for j in range(n):
                        a, b = base + i * (n + 1) + j, base + (i + 1) * (n + 1) + j
                        tri = [(a, b, b + 1), (a, b + 1, a + 1)]
                        for t in tri:
                            faces.append(t if (sign > 0) == (axis != 1) else t[::-1])
        with p.open("w") as f:
            for v in verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for t in faces:
                f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    return p


class PoseEstimationError(RuntimeError):
    """The worker responded but could not estimate a usable pose for this frame."""


class FoundationPoseTracker:
    """Client for pipeline/pose_worker.py (persistent process in the foundationpose env)."""

    def __init__(self, mesh: str = "remote", *, runtime: Optional[str] = None, startup_timeout_s: float = 600.0):
        # "pytorch" (default) or "trt" (opt-in: FP16 engines, parity not met in all cases; see report)
        self.requested_runtime = (runtime or os.environ.get("OPENARM_POSE_RUNTIME") or "pytorch").lower()
        if not FP_PY.exists():
            raise FileNotFoundError(f"foundationpose env not found at {FP_PY}")
        E = FP_PY.parents[1]
        env = dict(os.environ, LD_LIBRARY_PATH=f"{E}/targets/x86_64-linux/lib:{E}/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
                   PYTHONPATH=f"{FP_ROOT}:{FP_ROOT}/mycpp/build")
        self._proc = subprocess.Popen([str(FP_PY), str(WORKER), "--runtime", self.requested_runtime],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                                      cwd=str(FP_ROOT), env=env)
        self._lock = threading.Lock()
        h = self._wait_header(startup_timeout_s)
        if not h.get("ok"):
            self.close()
            raise RuntimeError(f"FoundationPose worker failed: {h.get('error')}")
        self.runtime = h.get("runtime", "pytorch")
        # absolute: the worker runs with cwd = the FoundationPose checkout, not the caller's cwd
        path = Path(mesh).expanduser().resolve() if Path(mesh).suffix else box_mesh_path(mesh)
        try:
            self._send({"cmd": "set_mesh", "path": str(path)})
            h = self._recv_header()
        except Exception:
            self.close()  # do not leave a worker holding ~2 GB of VRAM behind a failed constructor
            raise
        if not h.get("ok"):
            self.close()
            raise RuntimeError(f"set_mesh failed: {h.get('error')}")
        self.mesh_path, self.mesh_extents = str(path), h["extents"]
        self.last_ms = float("nan")
        self.peak_mib = float("nan")
        self.pose: Optional[np.ndarray] = None

    def _wait_header(self, timeout: float) -> Dict[str, Any]:
        box: Dict[str, Any] = {}

        def _w():
            try:
                box["h"] = self._recv_header()
            except Exception as e:  # noqa: BLE001
                box["h"] = {"ok": False, "error": str(e)}

        t = threading.Thread(target=_w, daemon=True)
        t.start()
        t.join(timeout)
        return box.get("h", {"ok": False, "error": "timeout"})

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            c = self._proc.stdout.read(n - len(buf))
            if not c:
                raise EOFError(f"FoundationPose worker closed (exit {self._proc.poll()})")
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

    def _call(self, cmd: str, bgr, depth, K, mask=None, iters: int = 2) -> np.ndarray:
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        d = np.ascontiguousarray(np.nan_to_num(depth, nan=0.0), dtype=np.float32)
        h, w = d.shape
        payload = rgb.tobytes() + d.tobytes() + (b"" if mask is None else np.asarray(mask, np.uint8).tobytes())
        with self._lock:
            self._send({"cmd": cmd, "h": h, "w": w, "K": np.asarray(K, float).reshape(3, 3).tolist(),
                        "iters": iters}, payload)
            hdr = self._recv_header()
            if not hdr.get("ok"):
                self.pose = None
                raise PoseEstimationError(f"FoundationPose {cmd} failed: {hdr.get('error')}")
            T = np.frombuffer(self._recv_exact(64), np.float32).reshape(4, 4).astype(np.float64)
            R = T[:3, :3]
            if (not np.isfinite(T).all() or T[2, 3] <= 0 or not np.allclose(T[3], (0, 0, 0, 1), atol=1e-3)
                    or not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) <= 0):
                self.pose = None
                raise PoseEstimationError(f"FoundationPose {cmd} returned an invalid transform")
            self.last_ms, self.peak_mib = float(hdr["ms"]), float(hdr.get("peak_mib", float("nan")))
            self.pose = T
        return T

    def register(self, bgr, depth, mask, K, iters: int = 5) -> np.ndarray:
        return self._call("register", bgr, depth, K, mask=mask, iters=iters)

    def track(self, bgr, depth, K, iters: int = 2) -> np.ndarray:
        return self._call("track", bgr, depth, K, iters=iters)


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def run_live(a: argparse.Namespace) -> int:
    from pipeline import calib as calib_mod
    from pipeline.grasp_sampler import load_T_body_cam
    from pipeline.segment import make_segmenter
    from pipeline.stereo_depth import make_depth_model
    from pipeline.stereo_source import StereoSource

    src = StereoSource(jetson=a.jetson)
    src.start()
    ffs = make_depth_model()
    T_body_cam = load_T_body_cam()
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    f = open(a.log, "w", newline="")
    w = csv.writer(f)
    w.writerow(["i", "t_s", "phase", "pose_ms", "depth_ms", "loop_ms",
                "cam_x_mm", "cam_y_mm", "cam_z_mm", "body_x_mm", "body_y_mm", "body_z_mm", "rot_from_first_deg",
                "T_cam_obj"])
    try:
        fr = src.get_latest(timeout=10)
        K = calib_mod.get_rectified_K(src.params)
        # The mask is needed once (registration). SAM 3.1 (~3 GB) is closed before
        # FoundationPose starts: SAM 3.1 + FFS + FoundationPose-TensorRT do not fit in 10 GB.
        seg = make_segmenter()
        segmap, labels, _, masks, scores = seg.run(fr.left_bgr, a.prompt)
        seg.close()
        if len(labels) == 0:
            print(f"no {a.prompt!r} in view", file=sys.stderr)
            return 2
        fp = FoundationPoseTracker(a.object)
        depth, _ = ffs.depth(fr.left_bgr, fr.right_bgr, src.params)
        T = fp.register(fr.left_bgr, depth, segmap == 1, K)
        R0 = T[:3, :3].copy()
        t0 = time.time()
        rows = [(0, "register", fp.last_ms, ffs.last_ms, float("nan"), T)]
        last_ts, i, tprev = fr.timestamp, 1, time.perf_counter()
        loop = []
        while time.time() - t0 < a.duration:
            fr = src.get_latest(timeout=5)
            if fr.timestamp == last_ts:
                time.sleep(0.002)
                continue
            last_ts = fr.timestamp
            depth, _ = ffs.depth(fr.left_bgr, fr.right_bgr, src.params)
            T = fp.track(fr.left_bgr, depth, K)
            now = time.perf_counter()
            lm = (now - tprev) * 1e3
            tprev = now
            if i > a.warmup:
                loop.append(lm)
            rows.append((i, "track", fp.last_ms, ffs.last_ms, lm, T))
            if i % 15 == 0:
                print(f"[{i}] {1000 / np.mean(loop[-15:]) if loop else float('nan'):.1f} FPS  pose {fp.last_ms:.1f} ms  "
                      f"cam z {T[2, 3] * 1e3:.1f} mm", flush=True)
            i += 1
        for (k, ph, pm, dm, lm, T) in rows:
            Tb = T_body_cam @ T
            w.writerow([k, "", ph, round(pm, 2), round(dm, 2), round(lm, 2) if lm == lm else "",
                        *(round(v * 1e3, 2) for v in T[:3, 3]), *(round(v * 1e3, 2) for v in Tb[:3, 3]),
                        round(rot_deg(R0, T[:3, :3]), 3), json.dumps(np.round(T, 6).tolist())])
        if loop:
            L = np.asarray(loop)
            print(f"tracking: N={len(L)} (first {a.warmup} excluded), mean {L.mean():.1f} ms ({1000 / L.mean():.1f} FPS), "
                  f"median {np.median(L):.1f}, std {L.std():.1f}, min {L.min():.1f}, max {L.max():.1f}")
    finally:
        f.close()
        src.stop()
        for name in ("fp", "ffs"):
            m = locals().get(name)
            if m is not None:
                getattr(m, "close", lambda: None)()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="remote", help="remote | box:LxWxH (mm) | path to a mesh (metres)")
    ap.add_argument("--prompt", default="remote control.")
    ap.add_argument("--jetson", default="192.168.50.168")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--log", default=str(ROOT / "outputs" / "pose" / "live.csv"))
    return run_live(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
