#!/usr/bin/env python3
"""Export the SAM 3.1 ViT image trunk via the Hugging Face ``transformers`` implementation.

Route adapted from khatami-mehrdad/sam3-tensorrt-optimization (benchmark/scripts/
export_split_onnx.py, SAM License): export the vision encoder as its own module with
eager attention, legacy exporter, opset 20; their finding is that split modules compile
correctly in TensorRT FP16 (softmax pinned FP32) where a monolithic graph does not.

Differences from their script (theirs is SAM 3 via ``facebook/sam3`` HF weights):
  * weights: SAM 3.1. The official ``facebook/sam3.1`` checkpoint (``sam3.1_multiplex.pt``)
    has no transformers weights, so its ``detector.*`` tensors are converted with the
    official transformers converter (``models/sam3/convert_sam3_to_hf.py``, main branch;
    one import renamed for transformers 5.3.0) into a local ``Sam3Model`` directory.
  * module: the ViT trunk only (patch embed + tiled abs pos + ln_pre + 32 layers), output
    1x1024x72x72 like Meta's ``backbone.vision_backbone.trunk``, so it drops into our
    existing TensorRT trunk slot; the neck, text encoder and decoder stay in Meta's PyTorch.

Runs in the transformers venv (trt-candidates/.venv-hf, outside this repo):
  .venv-hf/bin/python scripts/export_sam31_hf_vit.py --hf-model <dir> --out weights/trt/sam31_hf_vit_1008.onnx
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

IMAGE, PATCH = 1008, 14


class HFVitTrunk(nn.Module):
    """transformers Sam3 ViT backbone -> (B, 1024, 72, 72), the Meta trunk's output layout."""

    def __init__(self, sam3_model):
        super().__init__()
        bb = sam3_model.vision_encoder.backbone
        self.patch = bb.embeddings.patch_embeddings
        self.layer_norm = bb.layer_norm
        self.layers = bb.layers
        self.hp = self.wp = IMAGE // PATCH
        hid = bb.config.hidden_size
        pe = bb.embeddings.position_embeddings.data  # (1, 576, 1024): 24x24 pretrain grid, no cls
        n = int(pe.shape[1] ** 0.5)
        pe = pe.reshape(1, n, n, hid).permute(0, 3, 1, 2)
        rep = self.hp // n + 1
        pe = pe.tile([1, 1, rep, rep])[:, :, :self.hp, :self.wp].permute(0, 2, 3, 1).reshape(1, self.hp * self.wp, hid)
        self.register_buffer("pos", pe)

    def forward(self, images):
        b = images.shape[0]
        x = self.patch(images) + self.pos
        x = self.layer_norm(x.view(b, self.hp, self.wp, -1))
        for layer in self.layers:
            x = layer(x)
        return x.permute(0, 3, 1, 2).contiguous()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-model", required=True, help="converted SAM 3.1 transformers directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=20)
    a = ap.parse_args()
    from transformers import Sam3Model

    model = Sam3Model.from_pretrained(a.hf_model, attn_implementation="eager").eval()
    trunk = HFVitTrunk(model).eval()
    x = torch.randn(1, 3, IMAGE, IMAGE)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(trunk, (x,), str(out), input_names=["image"], output_names=["features"],
                          opset_version=a.opset, dynamo=False, do_constant_folding=True)
    print(f"exported {out} in {time.time() - t:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
