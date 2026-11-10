#!/usr/bin/env python3
"""Build the TensorRT engines for Fast-FoundationStereo and the SAM 3.1 image trunk.

Engines are tied to this GPU (RTX 3080, sm_86) and to the TensorRT version that built
them; rebuild after a driver/TensorRT/GPU change. Outputs go to weights/trt/ (git-ignored):

  weights/trt/ffs_23-36-37_416x640_it8_md192.onnx     (+ .engine, .json build record)
  weights/trt/sam31_vit_trunk_1008.onnx (+ .onnx.data) (+ .engine, .json build record)

Steps (each runs in the venv that owns the model; ``--all`` runs them in order):
  ffs-onnx      Fast-FoundationStereo/.venv  the authors' single-ONNX exporter
                (scripts/make_single_onnx.py: ONNX-friendly cost volumes, ImageNet
                normalisation stripped), our size 416x640, checkpoint 23-36-37,
                valid_iters 8, max_disp 192
  ffs-engine    Fast-FoundationStereo/.venv  TensorRT Python builder, FP16
  sam31-onnx    sam3/.venv  the ViT trunk only (backbone.vision_backbone.trunk), built
                with Meta's real-valued RoPE (use_rope_real=True); the fused bf16
                addmm+GELU MLP op is replaced by fc2(GELU(fc1(x))) for export only
  sam31-engine  sam3/.venv  TensorRT Python builder, FP16
  fp-onnx       foundationpose env  FoundationPose refiner/scorer -> ONNX (pipeline/fp_trt.py)
  fp-engine     foundationpose env  FP16 engines, dynamic batch 1..128
  graspgen-engine  GraspGen-X Torch-TensorRT denoiser (compiled + cached by the official code)
  (Contact-GraspNet ops for TF 2.15: scripts/build_cgn_tf215_ops.sh, not TensorRT)

Usage:
  python3 scripts/build_trt_engines.py --all
  python3 scripts/build_trt_engines.py --step ffs-engine
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRT_DIR = ROOT / "weights" / "trt"
FFS_ROOT = ROOT / "Fast-FoundationStereo"
FFS_PY = FFS_ROOT / ".venv" / "bin" / "python"
SAM3_PY = ROOT / "sam3" / ".venv" / "bin" / "python"

FFS_CKPT = os.environ.get("OPENARM_FFS_MODEL", "23-36-37")
FFS_H, FFS_W, FFS_ITERS, FFS_MAXDISP = 416, 640, 8, 192
FFS_ONNX = TRT_DIR / f"ffs_{FFS_CKPT}_{FFS_H}x{FFS_W}_it{FFS_ITERS}_md{FFS_MAXDISP}.onnx"
FFS_ENGINE = FFS_ONNX.with_suffix(".engine")
SAM_ONNX = TRT_DIR / "sam31_vit_trunk_1008.onnx"
SAM_ENGINE = SAM_ONNX.with_suffix(".engine")


def _record(engine: Path, info: dict) -> None:
    engine.with_suffix(".json").write_text(json.dumps(info, indent=2))


# --- FFS ----------------------------------------------------------------------------------

def ffs_onnx() -> None:
    TRT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = TRT_DIR / "_ffs_export"
    t = time.time()
    subprocess.run([str(FFS_PY), "scripts/make_single_onnx.py",
                    "--model_dir", f"weights/{FFS_CKPT}/model_best_bp2_serialize.pth",
                    "--save_path", str(out_dir), "--height", str(FFS_H), "--width", str(FFS_W),
                    "--valid_iters", str(FFS_ITERS), "--max_disp", str(FFS_MAXDISP)],
                   cwd=str(FFS_ROOT), check=True)
    src = sorted(out_dir.glob("*.onnx"))[0]
    src.replace(FFS_ONNX)
    for extra in out_dir.glob("*.onnx.data"):
        extra.replace(TRT_DIR / extra.name)
    print(f"FFS ONNX: {FFS_ONNX} ({FFS_ONNX.stat().st_size / 2**20:.0f} MiB) in {time.time() - t:.0f} s")


def import_trt():
    """``tensorrt`` (meta package) or the bindings wheel it wraps (what we install)."""
    try:
        import tensorrt as trt  # noqa: F401
    except ImportError:
        import tensorrt_bindings as trt  # noqa: F401
    return trt


def build_engine(onnx_path: Path, engine_path: Path, *, precision_mode: str = "fp16", workspace_gib: float = 4.0,
                 extra: dict | None = None) -> dict:
    """precision_mode: fp32 | fp16 | bf16 | fp16-safe (FP16, with normalisation, softmax and
    reduction layers pinned to FP32 under OBEY_PRECISION_CONSTRAINTS)."""
    trt = import_trt()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    t0 = time.time()
    ok = parser.parse_from_file(str(onnx_path))
    if not ok:
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errs))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * 2**30))
    opt = os.environ.get("OPENARM_TRT_OPT_LEVEL")
    if opt is not None:
        config.builder_optimization_level = int(opt)
    precision = "fp32"
    if precision_mode != "fp32" and not hasattr(trt.BuilderFlag, "FP16"):
        raise RuntimeError("this TensorRT has no weak-typing precision flags (TensorRT >= 11); use TensorRT 10.x")
    if precision_mode in ("fp16", "fp16-safe"):
        config.set_flag(trt.BuilderFlag.FP16)
        precision = "fp16 (weakly typed, BuilderFlag.FP16)"
    if precision_mode == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)
        precision = "bf16 (weakly typed, BuilderFlag.BF16)"
    if precision_mode == "fp16-attn32":
        # everything FP16 except: attention (activation x activation) matmuls take FP16 inputs
        # but write FP32 outputs, and softmax runs in FP32. This ViT's attention logits are
        # large; storing them in FP16/BF16 before the softmax destroys the attention.
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        producers = {}
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            for j in range(ly.num_outputs):
                producers[ly.get_output(j).name] = ly

        def _weights(t, depth=0):
            ly = producers.get(t.name)
            if ly is None or depth > 4:
                return False
            if ly.type == trt.LayerType.CONSTANT:
                return True
            return ly.type in (trt.LayerType.SHUFFLE, trt.LayerType.CAST, trt.LayerType.IDENTITY) and \
                ly.num_inputs > 0 and _weights(ly.get_input(0), depth + 1)
        n_attn = n_sm = 0
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            if ly.type == trt.LayerType.MATRIX_MULTIPLY and not any(_weights(ly.get_input(k)) for k in range(2)):
                ly.precision = trt.DataType.HALF
                ly.set_output_type(0, trt.DataType.FLOAT)
                n_attn += 1
            elif ly.type == trt.LayerType.SOFTMAX:
                ly.precision = trt.DataType.FLOAT
                ly.set_output_type(0, trt.DataType.FLOAT)
                n_sm += 1
        precision = f"fp16; {n_attn} attention matmuls fp16-in/fp32-out, {n_sm} softmax fp32"
    if precision_mode in ("fp16-linear", "bf16-linear"):
        # reduced precision only for weight x activation layers (linear projections, MLP, patch
        # conv); activation x activation matmuls (attention QK^T and AV) and all else FP32
        config.set_flag(trt.BuilderFlag.FP16 if precision_mode == "fp16-linear" else trt.BuilderFlag.BF16)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        low = trt.DataType.HALF if precision_mode == "fp16-linear" else trt.DataType.BF16
        flt = (trt.DataType.FLOAT, trt.DataType.HALF, trt.DataType.BF16)
        producers = {}
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            for j in range(ly.num_outputs):
                producers[ly.get_output(j).name] = ly
        def _from_weights(t, depth=0):
            ly = producers.get(t.name)
            if ly is None or depth > 4:
                return False
            if ly.type == trt.LayerType.CONSTANT:
                return True
            return ly.num_inputs > 0 and ly.get_input(0) is not None and _from_weights(ly.get_input(0), depth + 1) \
                and ly.type in (trt.LayerType.SHUFFLE, trt.LayerType.CAST, trt.LayerType.IDENTITY)
        n_low = n_attn = n_fp32 = 0
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            if ly.num_outputs == 0 or ly.get_output(0).dtype not in flt:
                continue
            if ly.type == trt.LayerType.CONVOLUTION or (
                    ly.type == trt.LayerType.MATRIX_MULTIPLY and any(_from_weights(ly.get_input(k)) for k in range(2))):
                ly.precision = low
                n_low += 1
            elif ly.type not in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
                ly.precision = trt.DataType.FLOAT
                n_attn += int(ly.type == trt.LayerType.MATRIX_MULTIPLY)
                n_fp32 += 1
        precision = (f"{precision_mode}: {n_low} weight matmul/conv layers reduced, {n_attn} attention matmuls "
                     f"and {n_fp32 - n_attn} other layers pinned fp32")
    if precision_mode in ("fp16-gemm", "bf16-gemm"):
        # reduced precision ONLY for matrix multiplies and convolutions; every other layer FP32
        config.set_flag(trt.BuilderFlag.FP16 if precision_mode == "fp16-gemm" else trt.BuilderFlag.BF16)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        gemm = (trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.CONVOLUTION)
        low = trt.DataType.HALF if precision_mode == "fp16-gemm" else trt.DataType.BF16
        n_low = n_fp32 = 0
        flt = (trt.DataType.FLOAT, trt.DataType.HALF, trt.DataType.BF16)
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            if ly.num_outputs == 0 or ly.get_output(0).dtype not in flt:
                continue  # shape/index arithmetic: leave alone
            if ly.type in gemm:
                ly.precision = low
                n_low += 1
            elif ly.type not in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
                ly.precision = trt.DataType.FLOAT
                n_fp32 += 1
        precision = f"{precision_mode}: {n_low} matmul/conv layers in reduced precision, {n_fp32} others pinned fp32"
    if precision_mode == "fp16-softmax32":
        # khatami-mehrdad/sam3-tensorrt-optimization build_split_engines.py default: FP16 with
        # every Softmax layer pinned to FP32 (keeps the fused MHA kernel's softmax out of FP16)
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        n_sm = 0
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            if ly.type == trt.LayerType.SOFTMAX:
                ly.precision = trt.DataType.FLOAT
                n_sm += 1
        precision = f"fp16 with {n_sm} softmax layers pinned fp32"
    if precision_mode == "fp16-safe":
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        keep = (trt.LayerType.NORMALIZATION, trt.LayerType.SOFTMAX, trt.LayerType.REDUCE)
        pinned = 0
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            if ly.type in keep:
                ly.precision = trt.DataType.FLOAT
                for j in range(ly.num_outputs):
                    ly.set_output_type(j, trt.DataType.FLOAT)
                pinned += 1
        precision = f"fp16 with {pinned} normalisation/softmax/reduce layers pinned to fp32"
    t1 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed (see log above)")
    engine_path.write_bytes(bytes(blob))
    info = {"onnx": str(onnx_path), "engine": str(engine_path), "precision": precision,
            "tensorrt": trt.__version__, "parse_s": t1 - t0, "build_s": time.time() - t1,
            "engine_mib": engine_path.stat().st_size / 2**20, "workspace_gib": workspace_gib,
            "inputs": [(network.get_input(i).name, list(network.get_input(i).shape)) for i in range(network.num_inputs)],
            "outputs": [(network.get_output(i).name, list(network.get_output(i).shape)) for i in range(network.num_outputs)],
            "built": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    _record(engine_path, info)
    print(json.dumps(info, indent=1))
    return info


def ffs_engine() -> None:
    build_engine(FFS_ONNX, FFS_ENGINE, precision_mode="fp16",
                 extra={"model": f"Fast-FoundationStereo {FFS_CKPT}", "valid_iters": FFS_ITERS,
                        "max_disp": FFS_MAXDISP, "input_hw": [FFS_H, FFS_W],
                        "input_note": "ImageNet-normalised RGB float32, 1x3x416x640 each eye"})


# --- SAM 3.1 trunk ---------------------------------------------------------------------------

def _sam31_trunk_for_export():
    import torch

    sys.path.insert(0, str(ROOT / "sam3"))
    import sam3.model_builder as mb
    from sam3.model import vitdet

    ck = os.environ.get("OPENARM_SAM31_CKPT") or glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--facebook--sam3.1/snapshots/*/sam3.1_multiplex.pt"))[0]
    orig = mb._create_vit_backbone
    mb._create_vit_backbone = functools.partial(orig, use_rope_real=True)
    try:
        model = mb.build_sam3_image_model(checkpoint_path=ck, load_from_HF=False)
    finally:
        mb._create_vit_backbone = orig
    # export-only replacement of the fused bf16 addmm+GELU op (not ONNX-exportable)
    vitdet.Mlp.forward = lambda self, x: self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))

    class Trunk(torch.nn.Module):
        def __init__(self, t):
            super().__init__()
            self.t = t

        def forward(self, x):
            return self.t(x)[-1]

    return Trunk(model.backbone.vision_backbone.trunk).eval(), ck


def sam31_onnx() -> None:
    import torch

    TRT_DIR.mkdir(parents=True, exist_ok=True)
    trunk, ck = _sam31_trunk_for_export()
    x = torch.randn(1, 3, 1008, 1008, device="cuda")
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(trunk, (x,), str(SAM_ONNX), input_names=["image"], output_names=["features"],
                          opset_version=18, dynamo=False, external_data=True)
    print(f"SAM 3.1 trunk ONNX: {SAM_ONNX} in {time.time() - t:.0f} s (checkpoint {ck})")


def sam31_engine() -> None:
    mode = os.environ.get("OPENARM_SAM31_TRT_PRECISION", "fp16-linear")
    build_engine(SAM_ONNX, SAM_ENGINE, precision_mode=mode, workspace_gib=4.0,
                 extra={"model": "SAM 3.1 ViT trunk (backbone.vision_backbone.trunk), real-valued RoPE",
                        "input_note": "1x3x1008x1008 float32, the Sam3Processor-normalised image",
                        "output_note": "1x1024x72x72 float32 features (last global block)"})


SAM_HF_ONNX = TRT_DIR / "sam31_hf_vit_1008.onnx"
SAM_HF_ENGINE = SAM_HF_ONNX.with_suffix(".engine")
HF_VENV_PY = Path(os.environ.get("OPENARM_HF_VENV_PY", Path.home() / "Projects/Work/trt-candidates/.venv-hf/bin/python"))
HF_MODEL_DIR = Path(os.environ.get("OPENARM_SAM31_HF_DIR", Path.home() / "Projects/Work/trt-candidates/sam31_hf/model"))


def sam31_hf_onnx() -> None:
    """SAM 3.1 ViT trunk via the transformers implementation (see export_sam31_hf_vit.py)."""
    env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run([str(HF_VENV_PY), "-I", str(ROOT / "scripts" / "export_sam31_hf_vit.py"),
                    "--hf-model", str(HF_MODEL_DIR), "--out", str(SAM_HF_ONNX)], env=env, check=True)


def sam31_hf_engine() -> None:
    mode = os.environ.get("OPENARM_SAM31_TRT_PRECISION", "fp16-softmax32")
    build_engine(SAM_HF_ONNX, SAM_HF_ENGINE, precision_mode=mode, workspace_gib=4.0,
                 extra={"model": "SAM 3.1 ViT trunk, transformers implementation (eager attention), "
                                 "weights converted from facebook/sam3.1 sam3.1_multiplex.pt",
                        "input_note": "1x3x1008x1008 float32, the Sam3Processor-normalised image",
                        "output_note": "1x1024x72x72 float32 features"})


FP_PY = Path(os.environ.get("OPENARM_FP_PYTHON", Path.home() / "miniconda3/envs/foundationpose/bin/python"))
FP_ROOT = Path(os.environ.get("OPENARM_FP_ROOT", Path.home() / "Projects/Work/grasp-candidates/FoundationPose"))


def _fp_env() -> dict:
    E = FP_PY.parents[1]
    return dict(os.environ, LD_LIBRARY_PATH=f"{E}/targets/x86_64-linux/lib:{E}/lib",
                PYTHONPATH=f"{FP_ROOT}:{FP_ROOT}/mycpp/build", TMPDIR=os.environ.get("TMPDIR", str(ROOT / "weights" / "trt")))


def fp_onnx() -> None:
    """FoundationPose refiner + scorer -> ONNX (pipeline/fp_trt.py export), foundationpose env."""
    subprocess.run([str(FP_PY), str(ROOT / "pipeline" / "fp_trt.py"), "export"], env=_fp_env(), check=True)


def fp_engine() -> None:
    """FoundationPose FP16 engines, batch 1..128 (pipeline/fp_trt.py build fp16)."""
    subprocess.run([str(FP_PY), str(ROOT / "pipeline" / "fp_trt.py"), "build",
                    os.environ.get("OPENARM_FP_TRT_PRECISION", "fp16")], env=_fp_env(), check=True)


def graspgen_engine() -> None:
    """GraspGen-X: the official Torch-TensorRT path compiles the diffusion denoiser on the
    worker's first start and caches it in <GraspGenX>/ext/trt_engines (keyed by GPU + TRT);
    starting the worker once with runtime=trt (re)builds it."""
    sys.path.insert(0, str(ROOT))
    from pipeline.graspgen import GraspGenX

    c = GraspGenX(runtime="trt")
    print("GraspGen-X runtime:", c.runtime)
    c.close()


STEPS = {"ffs-onnx": (FFS_PY, ffs_onnx), "ffs-engine": (FFS_PY, ffs_engine),
         "fp-onnx": (sys.executable, fp_onnx), "fp-engine": (sys.executable, fp_engine),
         "graspgen-engine": (ROOT / "Grounded-SAM-2" / ".venv" / "bin" / "python", graspgen_engine),
         "sam31-hf-onnx": (SAM3_PY, sam31_hf_onnx), "sam31-hf-engine": (SAM3_PY, sam31_hf_engine),
         "sam31-onnx": (SAM3_PY, sam31_onnx), "sam31-engine": (SAM3_PY, sam31_engine)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=list(STEPS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--inproc", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.step and a.inproc:
        STEPS[a.step][1]()
        return 0
    steps = list(STEPS) if a.all else [a.step] if a.step else []
    if not steps:
        ap.print_help()
        return 2
    for s in steps:
        py = STEPS[s][0]
        print(f"== {s} ({py})", flush=True)
        subprocess.run([str(py), str(Path(__file__).resolve()), "--step", s, "--inproc"], cwd=str(ROOT), check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
