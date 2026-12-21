#!/usr/bin/env python3
"""FoundationPose (NVlabs, CVPR 2024) 6D pose + tracking worker.

Runs in the ``foundationpose`` conda env (Python 3.11, torch 2.6+cu124, nvdiffrast and
pytorch3d built from source against a conda-local CUDA 12.4 toolkit), with the official
NVlabs/FoundationPose checkout outside this repo (default
~/Projects/Work/grasp-candidates/FoundationPose, weights under its ``weights/``:
refiner 2023-10-28-18-33-37, scorer 2024-01-11-20-02-45). Same framing as ffs_worker.

  {"cmd": "set_mesh", "path": ".../x.obj"}                          -> {"ok", "extents"}
  {"cmd": "register", "h", "w", "K": 3x3, "iters": 5} + rgb u8 HxWx3 + depth f32 HxW + mask u8 HxW
                                                                    -> {"ok", "ms"} + f32 4x4
  {"cmd": "track", "h", "w", "K", "iters": 2} + rgb + depth          -> {"ok", "ms"} + f32 4x4
  {"cmd": "quit"}

Poses are object-in-camera (left rectified camera, metres). Model-based mode only: each
object needs a mesh in metres. Model-free mode (reference views + BundleSDF + kaolin) is
not built here.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffs_worker import _read_exact, read_msg, write_msg  # noqa: E402

FP_ROOT = Path(os.environ.get("OPENARM_FP_ROOT", Path.home() / "Projects/Work/grasp-candidates/FoundationPose"))


class PoseRunner:
    def __init__(self, runtime: str = "pytorch"):
        os.chdir(FP_ROOT)
        sys.path.insert(0, str(FP_ROOT))
        import logging

        logging.disable(logging.INFO)
        import nvdiffrast.torch as dr
        import torch
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

        self.torch = torch
        self.dr = dr
        self.FoundationPose = FoundationPose
        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.runtime = "pytorch"
        if runtime == "trt":
            try:
                from fp_trt import attach_trt  # written by scripts/build_trt_engines.py (FoundationPose step)

                attach_trt(self.refiner, self.scorer)
                self.runtime = "trt"
            except Exception as e:  # noqa: BLE001
                print(f"[pose_worker] TensorRT unavailable ({type(e).__name__}: {e}); FALLING BACK to PyTorch",
                      file=sys.stderr, flush=True)
        self.glctx = dr.RasterizeCudaContext()
        self.est = None

    def set_mesh(self, path: str):
        import trimesh

        mesh = trimesh.load(path, force="mesh")
        self.est = self.FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                       scorer=self.scorer, refiner=self.refiner, glctx=self.glctx,
                                       debug=0, debug_dir=str(FP_ROOT / "debug"))
        return mesh.extents.tolist()

    def _timed(self, f):
        torch = self.torch
        torch.cuda.synchronize()
        t = time.perf_counter()
        pose = f()
        torch.cuda.synchronize()
        return np.asarray(pose, dtype=np.float32).reshape(4, 4), (time.perf_counter() - t) * 1e3

    def register(self, K, rgb, depth, mask, iters=5):
        self.est.pose_last = None
        result = self._timed(lambda: self.est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask.astype(bool),
                                                      iteration=iters))
        if self.est.pose_last is None:
            raise RuntimeError("registration found too little valid target depth")
        return result

    def track(self, K, rgb, depth, iters=2):
        return self._timed(lambda: self.est.track_one(rgb=rgb, depth=depth, K=K, iteration=iters))


def serve(runtime: str) -> int:
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_in = sys.stdin.buffer
    try:
        r = PoseRunner(runtime)
    except Exception as e:  # noqa: BLE001
        write_msg(proto_out, {"ok": False, "error": f"load failed: {type(e).__name__}: {e}"})
        return 1
    write_msg(proto_out, {"ok": True, "ready": True, "runtime": r.runtime, "requested_runtime": runtime})
    while True:
        try:
            hdr, _ = read_msg(proto_in)
        except EOFError:
            return 0
        cmd = hdr.get("cmd")
        try:
            if cmd == "quit":
                return 0
            if cmd == "set_mesh":
                write_msg(proto_out, {"ok": True, "extents": r.set_mesh(hdr["path"])})
                continue
            if cmd in ("register", "track"):
                h, w = int(hdr["h"]), int(hdr["w"])
                K = np.asarray(hdr["K"], dtype=np.float64).reshape(3, 3)
                rgb = np.frombuffer(_read_exact(proto_in, h * w * 3), np.uint8).reshape(h, w, 3).copy()
                depth = np.frombuffer(_read_exact(proto_in, h * w * 4), np.float32).reshape(h, w).copy()
                if cmd == "register":
                    mask = np.frombuffer(_read_exact(proto_in, h * w), np.uint8).reshape(h, w).copy()
                    pose, ms = r.register(K, rgb, depth, mask, int(hdr.get("iters", 5)))
                else:
                    pose, ms = r.track(K, rgb, depth, int(hdr.get("iters", 2)))
                write_msg(proto_out, {"ok": True, "ms": ms,
                                      "peak_mib": float(r.torch.cuda.max_memory_allocated()) / 2 ** 20}, pose.tobytes())
                continue
            write_msg(proto_out, {"ok": False, "error": f"unknown cmd {cmd!r}"})
        except Exception as e:  # noqa: BLE001
            write_msg(proto_out, {"ok": False, "error": f"{type(e).__name__}: {e}"})


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtime", choices=("trt", "pytorch"), default=os.environ.get("OPENARM_POSE_RUNTIME", "pytorch"))
    return serve(ap.parse_args().runtime)


if __name__ == "__main__":
    sys.exit(main())
