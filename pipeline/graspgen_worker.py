#!/usr/bin/env python3
"""GraspGen-X (NVlabs/GraspGenX, CVPR 2026) grasp worker for the OpenArm v10 parallel jaw.

Runs inside the GraspGenX venv (Python 3.12, torch 2.6+cu124, Torch-TensorRT 2.6 /
TensorRT 10.7), which lives with the GraspGenX checkout outside this repo
(default ~/Projects/Work/grasp-candidates/GraspGenX). ``pipeline.graspgen.GraspGenX``
starts it once and streams object point clouds over stdin/stdout (same framing as
pipeline/ffs_worker.py).

  request  {"cmd": "grasps", "n": N, "num_grasps": 200, "topk": 60, "planner": "graspmoe"}
           + float32 N x 3 points, gravity-aligned frame (openarm_body_link0, +Z up)
  response {"ok": true, "k": K, "conf": [...], "tags": [...], "ms": {...}}
           + float32 K x 4 x 4 grasp poses (same frame as the points)
  request  {"cmd": "quit"}

Gripper. GraspGenX conditions on the gripper's swept volume, so a new gripper needs no
retraining (``make_sweep_volume_gripper_info``). Its frame convention: origin at the
gripper base, +Z approach, +X closing. The OpenArm v10 hand (openarm_v10.urdf.xacro,
``openarm_left_hand``) approaches along +Z and closes along +Y, so the GraspGenX frame
is the hand frame rolled 90 deg about Z - exactly the ``R_CGN_TO_TCP`` relation the
rest of the pipeline already applies to Contact-GraspNet and the analytic sampler.
Geometry measured from the collision meshes and the URDF:
  * fingers 85 mm long, from z = 15.6 mm to 100.5 mm in the hand frame; 61 mm wide
    (across the closing axis);
  * TCP (openarm_left_hand_tcp) at z = 90 mm; maximum gap 84 mm.
The open sweep volume is the box between the finger pads near the tips: 84 mm along the
closing axis, 40 mm wide, 30 mm deep, centred on the TCP. The half-open box is the same
with half the opening. fingertip_depth = 90 mm (the TCP), so ``grasp @ Trans(0,0,0.09)``
is the TCP pose.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffs_worker import _read_exact, read_msg, write_msg  # noqa: E402  (standalone framing)

GRASPGENX_ROOT = Path(os.environ.get("OPENARM_GRASPGENX_ROOT",
                                     Path.home() / "Projects/Work/grasp-candidates/GraspGenX"))

# OpenArm v10 parallel jaw, GraspGenX frame (+Z approach, +X closing), metres
OPENARM_TCP_DEPTH = 0.090
OPENARM_MAX_GAP = 0.084
OPENARM_SWEEP_OPEN = ((OPENARM_MAX_GAP, 0.040, 0.030), (0.0, 0.0, OPENARM_TCP_DEPTH))
OPENARM_SWEEP_HALF = ((OPENARM_MAX_GAP / 2, 0.040, 0.030), (0.0, 0.0, OPENARM_TCP_DEPTH))


def openarm_gripper_info():
    from graspgenx.x_grippers import make_sweep_volume_gripper_info

    return make_sweep_volume_gripper_info(
        OPENARM_SWEEP_OPEN[0], OPENARM_SWEEP_OPEN[1], OPENARM_SWEEP_HALF[0], OPENARM_SWEEP_HALF[1],
        gripper_type=0,  # parallel_2f
        fingertip_depth=OPENARM_TCP_DEPTH, name="openarm_v10_parallel")


class GraspGenXRunner:
    def __init__(self, *, runtime: str = "trt", precision: str = "fp16"):
        import torch

        if str(GRASPGENX_ROOT) not in sys.path:
            sys.path.insert(0, str(GRASPGENX_ROOT))
        from graspgenx import get_checkpoints_version_dir
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.utils.checkpoint_io import load_model_cfg

        self.torch = torch
        ck = Path(get_checkpoints_version_dir())
        cfg = load_model_cfg(str(ck / "gen"), str(ck / "dis"), None, None)
        self.requested_runtime = runtime
        self.precision = precision
        self.sampler = GraspGenXSampler(cfg, gripper_info=openarm_gripper_info(),
                                        use_tensorrt=(runtime == "trt"), tensorrt_precision=precision)
        head = self.sampler.model.grasp_generator.diffusion_head
        acc = bool(getattr(head, "is_accelerated", False))
        if runtime == "trt" and not acc:
            print("[graspgen_worker] TensorRT not applied; FALLING BACK to PyTorch", file=sys.stderr, flush=True)
        self.runtime = "trt" if acc else "pytorch"
        self.checkpoint = str(ck)

    def grasps(self, pc: np.ndarray, *, num_grasps: int = 200, topk: int = 60, planner: str = "graspmoe",
               threshold: float = -1.0, seed: Optional[int] = 0) -> Tuple[np.ndarray, np.ndarray, list, dict]:
        from graspgenx.samplers import run_planner_on_object

        torch = self.torch
        if seed is not None:
            # the diffusion sampler, the OBB jitter and the gripper-point subsample all draw from
            # the global torch / numpy generators: seed them so one input gives one answer
            np.random.seed(int(seed) & 0xFFFFFFFF)
            torch.manual_seed(int(seed))
        center = pc.mean(axis=0)
        pcc = (pc - center).astype(np.float32)
        torch.cuda.synchronize()
        t = time.perf_counter()
        G, conf, tags, _ = run_planner_on_object(pcc, self.sampler, planner=planner, grasp_threshold=threshold,
                                                 num_grasps=num_grasps, topk_num_grasps=topk)
        torch.cuda.synchronize()
        ms = {"planner": (time.perf_counter() - t) * 1e3}
        G = np.asarray(G, dtype=np.float32).reshape(-1, 4, 4).copy()
        G[:, :3, 3] += center
        return G, np.asarray(conf, dtype=np.float32).reshape(-1), list(tags or []), ms

    def peak_mib(self) -> float:
        return float(self.torch.cuda.max_memory_allocated()) / 2 ** 20


def serve(runtime: str, precision: str) -> int:
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_in = sys.stdin.buffer
    try:
        r = GraspGenXRunner(runtime=runtime, precision=precision)
        rng = np.random.default_rng(0)  # warm-up (and TensorRT compile on first use)
        r.grasps(rng.normal(0, 0.03, (2048, 3)).astype(np.float32), num_grasps=64, topk=16)
    except Exception as e:  # noqa: BLE001
        write_msg(proto_out, {"ok": False, "error": f"load failed: {type(e).__name__}: {e}"})
        return 1
    write_msg(proto_out, {"ok": True, "ready": True, "runtime": r.runtime, "requested_runtime": runtime,
                          "precision": precision, "checkpoint": r.checkpoint, "gripper": "openarm_v10_parallel"})
    while True:
        try:
            hdr, _ = read_msg(proto_in)
        except EOFError:
            return 0
        if hdr.get("cmd") == "quit":
            return 0
        if hdr.get("cmd") != "grasps":
            write_msg(proto_out, {"ok": False, "error": f"unknown cmd {hdr.get('cmd')!r}"})
            continue
        n = int(hdr["n"])
        pc = np.frombuffer(_read_exact(proto_in, n * 12), np.float32).reshape(n, 3).copy()
        try:
            G, conf, tags, ms = r.grasps(pc, num_grasps=int(hdr.get("num_grasps", 200)),
                                         topk=int(hdr.get("topk", 60)), planner=hdr.get("planner", "graspmoe"),
                                         threshold=float(hdr.get("threshold", -1.0)),
                                         seed=hdr.get("seed", 0))
        except Exception as e:  # noqa: BLE001
            write_msg(proto_out, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            continue
        write_msg(proto_out, {"ok": True, "k": int(len(G)), "conf": conf.tolist(), "tags": tags, "ms": ms,
                              "peak_mib": r.peak_mib()}, G.astype(np.float32).tobytes())


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtime", choices=("trt", "pytorch"), default=os.environ.get("OPENARM_GRASPGEN_RUNTIME", "trt"))
    ap.add_argument("--precision", choices=("fp16", "fp32"), default=os.environ.get("OPENARM_GRASPGEN_PRECISION", "fp16"))
    a = ap.parse_args()
    return serve(a.runtime, a.precision)


if __name__ == "__main__":
    sys.exit(main())
