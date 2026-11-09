#!/usr/bin/env python3
"""SAM 3.1 open-vocabulary segmentation worker.

Runs inside sam3/.venv (Python 3.12, torch 2.10+cu128, Meta's ``sam3`` package),
kept apart from Grounded-SAM-2/.venv (the GDINO+SAM2 fallback).
``pipeline.segment.Sam31Segmenter`` starts it once and sends frames over
stdin/stdout, using the same length-prefixed JSON + raw bytes framing as
pipeline/ffs_worker.py.

  request  {"cmd": "segment", "h": H, "w": W, "prompts": ["remote control", "tape"],
            "threshold": 0.5}  + RGB uint8 HxWx3
  response {"ok": true, "n": N, "labels": [...], "scores": [...], "boxes": [[x0,y0,x1,y1],...],
            "ms": {"image": .., "prompts": .., "total": ..}, "peak_mib": ..}
            + np.packbits(masks bool N*H*W)
  request  {"cmd": "quit"}

The checkpoint is facebook/sam3.1 ``sam3.1_multiplex.pt`` (gated; downloaded once to the
standard HF cache with the user's stored token). Only its ``detector.*`` weights are used:
that is the SAM 3 image model (detector + text encoder). The four neck weights the
multiplex checkpoint does not carry (``convs.3``, the 0.5x level) feed a level the image
path discards (``scalp=1``), so they are unused.

This file imports nothing from ``pipeline`` except the standalone ffs_worker framing.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffs_worker import _read_exact, read_msg, write_msg  # noqa: E402  (standalone module)

SAM3_ROOT = Path(os.environ.get("OPENARM_SAM3_ROOT", Path(__file__).resolve().parents[1] / "sam3"))
# ViT trunk exported through the transformers implementation (scripts/export_sam31_hf_vit.py,
# route from khatami-mehrdad/sam3-tensorrt-optimization): FP16 with softmax FP32, correct
# (feature cosine 0.997) and 1.8x faster than PyTorch. The earlier Meta-code export
# (sam31_vit_trunk_1008.engine) was only correct with FP32 attention and then slower.
SAM31_ENGINE = Path(__file__).resolve().parents[1] / "weights" / "trt" / "sam31_hf_vit_1008.engine"
SAM31_REPO = "facebook/sam3.1"
SAM31_CKPT = "sam3.1_multiplex.pt"


def sam31_checkpoint() -> str:
    """Path of the SAM 3.1 checkpoint (HF cache; downloads on first use if access is granted)."""
    p = os.environ.get("OPENARM_SAM31_CKPT")
    if p:
        return p
    from huggingface_hub import hf_hub_download

    return hf_hub_download(SAM31_REPO, SAM31_CKPT)


def _make_trt_trunk_class():
    import torch

    class TrtTrunk(torch.nn.Module):
        """Drop-in for ``backbone.vision_backbone.trunk``: image (1,3,1008,1008) -> [features]."""

        def __init__(self, engine_path: Path, _torch=None):
            super().__init__()
            from trt_runner import TrtEngine

            self.eng = TrtEngine(engine_path)
            self.in_name, self.out_name = self.eng.inputs[0], self.eng.outputs[0]
            self.channel_list = [1024]
            self.is_trt = True

        def forward(self, x):
            if hasattr(x, "tensors"):
                x = x.tensors
            return [self.eng({self.in_name: x.float()})[self.out_name]]

    return TrtTrunk


class _LazyTrtTrunk:
    cls = None


def _TrtTrunk(engine_path: Path, torch_mod=None):  # noqa: N802  (factory with a class-like name)
    if _LazyTrtTrunk.cls is None:
        _LazyTrtTrunk.cls = _make_trt_trunk_class()
    return _LazyTrtTrunk.cls(engine_path)


class Sam31Runner:
    """SAM 3.1 image model with text prompts. One image encode, one decode per prompt."""

    def __init__(self, checkpoint: Optional[str] = None, *, dtype: str = "bf16", device: str = "cuda",
                 runtime: str = "trt", engine: Optional[str] = None):
        import contextlib
        import io

        import torch

        # The clone at robot-integration/sam3 would otherwise shadow the package inside it
        # as an empty namespace package when Python runs from the repo root.
        if str(SAM3_ROOT) not in sys.path:
            sys.path.insert(0, str(SAM3_ROOT))
        for name in [m for m in sys.modules if m == "sam3" or m.startswith("sam3.")]:
            if getattr(sys.modules[name], "__file__", None) is None:
                del sys.modules[name]
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        self.device = device
        ck = checkpoint or sam31_checkpoint()
        with contextlib.redirect_stdout(io.StringIO()) as buf:  # the builder prints the 4 unused keys
            model = build_sam3_image_model(checkpoint_path=ck, load_from_HF=False, device=device)
        self.load_note = buf.getvalue().strip()
        self.dtype = dtype
        self.requested_runtime = runtime
        self.runtime = "pytorch"
        self.engine_path = None
        if runtime == "trt":
            # The ViT image trunk as a TensorRT engine (neck, text encoder, decoder and mask
            # head stay in PyTorch). See SAM31_ENGINE for which export is used and why.
            try:
                eng_path = Path(engine or os.environ.get("OPENARM_SAM31_ENGINE", SAM31_ENGINE))
                trunk = _TrtTrunk(eng_path, torch)
                model.backbone.vision_backbone.trunk = trunk
                torch.cuda.empty_cache()
                self.runtime, self.engine_path = "trt", str(eng_path)
            except Exception as e:  # noqa: BLE001
                print(f"[seg_worker] TensorRT trunk unavailable ({type(e).__name__}: {e}); FALLING BACK to PyTorch",
                      file=sys.stderr, flush=True)
        if dtype == "bf16":
            # Only the PARAMETERS of the two large encoders (ViT trunk, text encoder) go to bf16;
            # buffers stay as built (the rotary tables are complex and a blanket .to(bf16)
            # destroys them), and the decoder/heads stay fp32 (they run fp32 regions).
            n = 0
            for sub in (model.backbone.vision_backbone.trunk, model.backbone.language_backbone):
                if getattr(sub, "is_trt", False):
                    continue
                for prm in sub.parameters():
                    prm.data = prm.data.to(torch.bfloat16)
                    n += prm.numel()
            self.bf16_params = n
            torch.cuda.empty_cache()
        self.model = model
        self.proc = Sam3Processor(model)
        self.checkpoint = ck

    def segment(self, rgb: np.ndarray, prompts: List[str], threshold: float = 0.5):
        from PIL import Image

        torch = self.torch
        self.proc.confidence_threshold = float(threshold)
        img = Image.fromarray(rgb)
        labels: List[str] = []
        scores: List[float] = []
        boxes: List[List[float]] = []
        masks: List[np.ndarray] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            state = self.proc.set_image(img)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for p in prompts:
                out = self.proc.set_text_prompt(state=state, prompt=p)
                n = len(out["scores"])
                for k in range(n):
                    labels.append(p)
                    scores.append(float(out["scores"][k]))
                    boxes.append([float(v) for v in out["boxes"][k]])
                    masks.append(out["masks"][k].reshape(rgb.shape[0], rgb.shape[1]).cpu().numpy().astype(bool))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        ms = {"image": (t1 - t0) * 1e3, "prompts": (t2 - t1) * 1e3, "total": (t2 - t0) * 1e3}
        m = np.stack(masks) if masks else np.zeros((0, rgb.shape[0], rgb.shape[1]), bool)
        return labels, scores, boxes, m, ms

    def peak_mib(self) -> float:
        return float(self.torch.cuda.max_memory_allocated()) / 2 ** 20


def serve(dtype: str, warmup_hw: Optional[Tuple[int, int]], runtime: str = "trt") -> int:
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_in = sys.stdin.buffer
    try:
        runner = Sam31Runner(dtype=dtype, runtime=runtime)
        if warmup_hw:
            rng = np.random.default_rng(0)
            runner.segment(rng.integers(0, 255, (*warmup_hw, 3), dtype=np.uint8), ["box"])
    except Exception as e:  # noqa: BLE001
        write_msg(proto_out, {"ok": False, "error": f"load failed: {type(e).__name__}: {e}"})
        return 1
    write_msg(proto_out, {"ok": True, "ready": True, "model": "SAM 3.1 (" + runner.checkpoint + ")",
                          "dtype": dtype, "runtime": runner.runtime,
                          "requested_runtime": runtime, "engine": runner.engine_path})
    while True:
        try:
            hdr, _ = read_msg(proto_in)
        except EOFError:
            return 0
        cmd = hdr.get("cmd")
        if cmd == "quit":
            return 0
        if cmd != "segment":
            write_msg(proto_out, {"ok": False, "error": f"unknown cmd {cmd!r}"})
            continue
        h, w = int(hdr["h"]), int(hdr["w"])
        rgb = np.frombuffer(_read_exact(proto_in, h * w * 3), np.uint8).reshape(h, w, 3).copy()
        try:
            labels, scores, boxes, masks, ms = runner.segment(rgb, list(hdr.get("prompts") or []),
                                                              float(hdr.get("threshold", 0.5)))
        except Exception as e:  # noqa: BLE001
            write_msg(proto_out, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            continue
        payload = np.packbits(masks.reshape(-1)).tobytes() if len(masks) else b""
        write_msg(proto_out, {"ok": True, "n": len(labels), "labels": labels, "scores": scores, "boxes": boxes,
                              "ms": ms, "peak_mib": runner.peak_mib(), "nbytes": len(payload)}, payload)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default=os.environ.get("OPENARM_SAM31_DTYPE", "bf16"))
    ap.add_argument("--runtime", choices=("trt", "pytorch"), default=os.environ.get("OPENARM_SAM31_RUNTIME", "trt"),
                    help="ViT image trunk on TensorRT (default; falls back to PyTorch if the engine is missing) "
                         "or PyTorch. Parity and timing: docs/TENSORRT_TEST_REPORT.md section 9")
    ap.add_argument("--warmup", type=str, default="400x640", help="HxW warm-up pass, or 'none'")
    a = ap.parse_args()
    hw = None if a.warmup == "none" else tuple(int(v) for v in a.warmup.lower().split("x"))
    return serve(a.dtype, hw, a.runtime)


if __name__ == "__main__":
    sys.exit(main())
