#!/usr/bin/env python3
"""Fast-FoundationStereo disparity worker.

Runs inside the Fast-FoundationStereo venv (Python 3.12, torch 2.6+cu124),
which is kept apart from Grounded-SAM-2/.venv. ``pipeline.stereo_depth.FFSDepth``
starts it once and streams rectified pairs to it over stdin/stdout.

This file must import nothing from ``pipeline`` (that package needs the
perception venv). Standalone dependencies: numpy, torch, the FFS checkout.

Wire format (both directions): 4-byte little-endian header length, a JSON
header, then raw payload bytes.
  request  {"cmd": "disp", "h": H, "w": W}  + left RGB uint8 HxWx3 + right RGB uint8 HxWx3
  response {"ok": true, "h": H, "w": W, "ms": float, "peak_mib": float} + float32 HxW disparity
  request  {"cmd": "quit"}
Errors come back as {"ok": false, "error": "..."} with no payload.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import BinaryIO, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FFS_ROOT = Path(os.environ.get("OPENARM_FFS_ROOT", ROOT / "Fast-FoundationStereo"))
DEFAULT_CKPT = "23-36-37"


def default_model_path() -> Path:
    name = os.environ.get("OPENARM_FFS_MODEL", DEFAULT_CKPT)
    p = Path(name)
    if p.suffix == ".pth":
        return p
    return FFS_ROOT / "weights" / name / "model_best_bp2_serialize.pth"


class FFSRunner:
    """Loads one FFS checkpoint and turns a rectified RGB pair into left disparity (px)."""

    def __init__(self, model_path: Optional[Path] = None, *, valid_iters: int = 8,
                 max_disp: int = 192, device: str = "cuda"):
        import torch

        if str(FFS_ROOT) not in sys.path:
            sys.path.insert(0, str(FFS_ROOT))
        from core.utils.utils import InputPadder  # noqa: F401  (FFS checkout)
        from Utils import AMP_DTYPE

        self.torch = torch
        self.amp_dtype = AMP_DTYPE
        self.device = device
        self.valid_iters = int(valid_iters)
        self.model_path = Path(model_path or default_model_path())
        torch.autograd.set_grad_enabled(False)
        # The checkpoint is a pickled nn.Module (official release format).
        model = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
        model.args.valid_iters = self.valid_iters
        model.args.max_disp = int(max_disp)
        self.model = model.to(device).eval()

    def disparity(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> Tuple[np.ndarray, float]:
        torch = self.torch
        from core.utils.utils import InputPadder

        h, w = left_rgb.shape[:2]
        t0 = torch.as_tensor(np.ascontiguousarray(left_rgb), device=self.device).float()[None].permute(0, 3, 1, 2)
        t1 = torch.as_tensor(np.ascontiguousarray(right_rgb), device=self.device).float()[None].permute(0, 3, 1, 2)
        padder = InputPadder(t0.shape, divis_by=32, force_square=False)
        t0, t1 = padder.pad(t0, t1)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        s = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=self.device.startswith("cuda"), dtype=self.amp_dtype):
            disp = self.model.forward(t0, t1, iters=self.valid_iters, test_mode=True,
                                      optimize_build_volume="pytorch1")
        disp = padder.unpad(disp.float())
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        ms = (time.perf_counter() - s) * 1e3
        out = disp.reshape(h, w).clamp(min=0).cpu().numpy().astype(np.float32)
        return out, ms

    def peak_mib(self) -> float:
        if not self.device.startswith("cuda"):
            return 0.0
        return float(self.torch.cuda.max_memory_allocated()) / 2 ** 20


# --- wire protocol -------------------------------------------------------------------

def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("stream closed")
        buf.extend(chunk)
    return bytes(buf)


def read_msg(f: BinaryIO) -> Tuple[dict, BinaryIO]:
    (n,) = struct.unpack("<I", _read_exact(f, 4))
    return json.loads(_read_exact(f, n).decode("utf-8")), f


def write_msg(f: BinaryIO, header: dict, payload: bytes = b"") -> None:
    hb = json.dumps(header).encode("utf-8")
    f.write(struct.pack("<I", len(hb)) + hb + payload)
    f.flush()


def serve(model_path: Optional[Path], valid_iters: int, max_disp: int,
          warmup_hw: Optional[Tuple[int, int]] = (400, 640)) -> int:
    # Keep the protocol channel clean: anything the model prints goes to stderr.
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_in = sys.stdin.buffer

    try:
        runner = FFSRunner(model_path, valid_iters=valid_iters, max_disp=max_disp)
        if warmup_hw:
            # First forward compiles Triton kernels (~3.5 s); pay it before "ready".
            rng = np.random.default_rng(0)
            img = rng.integers(0, 255, (*warmup_hw, 3), dtype=np.uint8)
            runner.disparity(img, np.roll(img, -20, axis=1))
    except Exception as e:  # noqa: BLE001
        write_msg(proto_out, {"ok": False, "error": f"load failed: {type(e).__name__}: {e}"})
        return 1
    write_msg(proto_out, {"ok": True, "ready": True, "model": str(runner.model_path),
                          "valid_iters": valid_iters, "max_disp": max_disp})
    while True:
        try:
            hdr, _ = read_msg(proto_in)
        except EOFError:
            return 0
        cmd = hdr.get("cmd")
        if cmd == "quit":
            return 0
        if cmd != "disp":
            write_msg(proto_out, {"ok": False, "error": f"unknown cmd {cmd!r}"})
            continue
        h, w = int(hdr["h"]), int(hdr["w"])
        n = h * w * 3
        left = np.frombuffer(_read_exact(proto_in, n), np.uint8).reshape(h, w, 3).copy()
        right = np.frombuffer(_read_exact(proto_in, n), np.uint8).reshape(h, w, 3).copy()
        try:
            disp, ms = runner.disparity(left, right)
        except Exception as e:  # noqa: BLE001
            write_msg(proto_out, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            continue
        write_msg(proto_out, {"ok": True, "h": h, "w": w, "ms": ms, "peak_mib": runner.peak_mib()},
                  disp.tobytes())


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=str, default=None, help="checkpoint .pth (default weights/23-36-37)")
    ap.add_argument("--valid-iters", type=int, default=int(os.environ.get("OPENARM_FFS_ITERS", 8)))
    ap.add_argument("--max-disp", type=int, default=192)
    ap.add_argument("--warmup", type=str, default="400x640", help="HxW warm-up pass, or 'none'")
    a = ap.parse_args()
    hw = None if a.warmup == "none" else tuple(int(v) for v in a.warmup.lower().split("x"))
    return serve(Path(a.model) if a.model else None, a.valid_iters, a.max_disp, hw)


if __name__ == "__main__":
    sys.exit(main())
