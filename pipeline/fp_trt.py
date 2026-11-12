"""TensorRT for FoundationPose's two networks (refiner RefineNet, scorer ScoreNetMultiPair).

NVIDIA's own TensorRT deployment of FoundationPose is Isaac ROS (isaac_ros_pose_estimation),
which ships TensorRT engines for the same refine and score networks inside its ROS 2 /
Docker stack. Neither is usable here as is, so this module does the equivalent export:

  * ``export``: each network -> ONNX (opset 17, legacy exporter), dynamic batch;
    inputs A, B = (N, 6, 160, 160) float32 crop pairs (RGB + XYZ map), as built by the
    official ``make_crop_data_batch``; outputs refiner ``trans``, ``rot`` (N, 3) and scorer
    ``score_logit`` (1, N).
  * ``build``: TensorRT 10.x FP16 engines with an optimisation profile over N.
  * ``attach_trt(refiner, scorer)``: swaps each predictor's ``model`` for a callable with the
    same signature that runs the engine; crop rendering (nvdiffrast), hypothesis
    generation, clustering (mycpp) and the pose update stay in the official code.

Runs in the ``foundationpose`` conda env (TensorRT 10.16 pip wheels added there).
Engines live in ``weights/trt/`` (git-ignored); rebuild with
``python3 scripts/build_trt_engines.py --step fp-onnx`` then ``--step fp-engine``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRT_DIR = ROOT / "weights" / "trt"
REFINE_ONNX = TRT_DIR / "fp_refiner_160.onnx"
SCORE_ONNX = TRT_DIR / "fp_scorer_160.onnx"
PRECISION = os.environ.get("OPENARM_FP_TRT_PRECISION", "fp16")


def engine_paths(precision: str = PRECISION):
    return (TRT_DIR / f"fp_refiner_160.{precision}.engine", TRT_DIR / f"fp_scorer_160.{precision}.engine")
MAX_N = int(os.environ.get("OPENARM_FP_TRT_MAX_N", 128))  # 256 reserved ~1 GB per context: OOM next to SAM 3.1 + FFS


def _mha(mha, x):
    """nn.MultiheadAttention(x, x, x)[0] with reshapes that keep batch and length symbolic."""
    import torch
    import torch.nn.functional as F

    if not getattr(mha, "batch_first", False):
        x = x.transpose(0, 1)
    E, h = mha.embed_dim, mha.num_heads
    d = E // h
    qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    B = x.shape[0]
    q = q.reshape(B, -1, h, d).transpose(1, 2)
    k = k.reshape(B, -1, h, d).transpose(1, 2)
    v = v.reshape(B, -1, h, d).transpose(1, 2)
    att = torch.softmax(q @ k.transpose(-2, -1) / (d ** 0.5), dim=-1)
    o = (att @ v).transpose(1, 2).reshape(B, -1, E)
    o = F.linear(o, mha.out_proj.weight, mha.out_proj.bias)
    if not getattr(mha, "batch_first", False):
        o = o.transpose(0, 1)
    return o


def _wrappers():
    import torch

    class RefineW(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, A, B):
            # RefineNet.forward, written without len(A) so the batch stays symbolic in ONNX:
            # encodeA is run on A and B separately instead of cat-then-slice (same weights)
            m = self.m
            a, b = m.encodeA(A), m.encodeA(B)
            ab = m.encodeAB(torch.cat((a, b), 1).contiguous())
            ab = m.pos_embed(ab.flatten(2).permute(0, 2, 1))
            return m.trans_head(ab).mean(dim=1), m.rot_head(ab).mean(dim=1)

    class ScoreW(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, A, B):
            # ScoreNetMultiPair.forward for one image (bs = 1, L = N pairs), batch kept symbolic
            m = self.m
            a, b = m.encoderA(A), m.encoderA(B)  # extract_feat without the cat-then-slice
            ab = m.encoderAB(torch.cat((a, b), dim=1))
            ab = m.pos_embed(ab.flatten(2).permute(0, 2, 1))
            feats = _mha(m.att, ab).mean(dim=1)
            x = feats.unsqueeze(0)  # (1, N, C)
            x = _mha(m.att_cross, x)
            return m.linear(x).squeeze(-1)  # (1, N)

    return RefineW, ScoreW


def export() -> None:
    """Export both networks from the official checkpoints (run with cwd = FoundationPose root)."""
    import torch
    from estimater import PoseRefinePredictor, ScorePredictor

    TRT_DIR.mkdir(parents=True, exist_ok=True)
    # nn.TransformerEncoderLayer's fused eval fast path (aten::_transformer_encoder_layer_fwd)
    # has no ONNX export; the unfused path computes the same thing
    torch.backends.mha.set_fastpath_enabled(False)
    RefineW, ScoreW = _wrappers()
    ref, sco = PoseRefinePredictor(), ScorePredictor()
    A = torch.randn(4, 6, 160, 160, device="cuda")
    B = torch.randn(4, 6, 160, 160, device="cuda")
    dyn = {"A": {0: "N"}, "B": {0: "N"}}
    with torch.no_grad():
        torch.onnx.export(RefineW(ref.model.eval()), (A, B), str(REFINE_ONNX), input_names=["A", "B"],
                          output_names=["trans", "rot"], dynamic_axes={**dyn, "trans": {0: "N"}, "rot": {0: "N"}},
                          opset_version=17, dynamo=False)
        torch.onnx.export(ScoreW(sco.model.eval()), (A, B), str(SCORE_ONNX), input_names=["A", "B"],
                          output_names=["score_logit"], dynamic_axes={**dyn, "score_logit": {1: "N"}},
                          opset_version=17, dynamo=False)
    print("exported", REFINE_ONNX, SCORE_ONNX)


def build(precision: str = "fp16") -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_trt_engines as B

    trt = B.import_trt()
    info = {}
    ref_e, sco_e = engine_paths(precision)
    for onnx, eng in ((REFINE_ONNX, ref_e), (SCORE_ONNX, sco_e)):
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        net = builder.create_network(0)
        parser = trt.OnnxParser(net, logger)
        if not parser.parse_from_file(str(onnx)):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, (3 if precision == "fp16" else 6) << 30)
        if precision == "fp16":
            cfg.set_flag(trt.BuilderFlag.FP16)
        prof = builder.create_optimization_profile()
        for name in ("A", "B"):
            prof.set_shape(name, (1, 6, 160, 160), (MAX_N, 6, 160, 160), (MAX_N, 6, 160, 160))
        cfg.add_optimization_profile(prof)
        import time

        t = time.time()
        blob = builder.build_serialized_network(net, cfg)
        if blob is None:
            raise RuntimeError(f"engine build failed for {onnx.name}")
        eng.write_bytes(bytes(blob))
        info[eng.name] = {"build_s": time.time() - t, "engine_mib": eng.stat().st_size / 2**20,
                          "precision": precision, "tensorrt": trt.__version__, "max_n": MAX_N}
        print(eng.name, info[eng.name])
    return info


class _TrtNet:
    """Engine with dynamic N; called like the torch module it replaces."""

    def __init__(self, path: Path, kind: str, fallback=None):
        import torch

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from trt_runner import import_trt

        trt = import_trt()
        self.trt, self.torch, self.kind = trt, torch, kind
        self.fallback = fallback  # the PyTorch module this engine replaces
        self.fallback_calls = 0
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"cannot load {path}; rebuild for this GPU/TensorRT")
        self.ctx = self.engine.create_execution_context()
        self.outs = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                     if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]

    def _run(self, A, B):
        torch = self.torch
        n = A.shape[0]
        if n > MAX_N:  # split oversize batches
            parts = [self._run(A[i:i + MAX_N], B[i:i + MAX_N]) for i in range(0, n, MAX_N)]
            return [torch.cat([p[k] for p in parts], dim=1 if self.kind == "score" else 0) for k in range(len(parts[0]))]
        A, B = A.float().contiguous(), B.float().contiguous()
        for name, x in (("A", A), ("B", B)):
            self.ctx.set_input_shape(name, tuple(x.shape))
            self.ctx.set_tensor_address(name, int(x.data_ptr()))
        outs = []
        for name in self.outs:
            shp = tuple(self.ctx.get_tensor_shape(name))
            o = torch.empty(shp, dtype=torch.float32, device="cuda")
            self.ctx.set_tensor_address(name, int(o.data_ptr()))
            outs.append(o)
        s = torch.cuda.current_stream()
        if not self.ctx.execute_async_v3(s.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return outs

    def __call__(self, A, B, L=None):
        n = A.shape[0]
        if self.kind == "score":
            # ScoreNetMultiPair cross-attends over ALL N hypotheses of one image (bs = 1, L = N),
            # so a batch must not be split: two 128-chunks of 252 hypotheses are scored against
            # different sets and the ranking changes. Oversize batches and multi-image calls go to
            # the PyTorch scorer instead.
            if (L is not None and int(L) != n) or n > MAX_N:
                if self.fallback is None:
                    raise RuntimeError(f"scorer batch N={n} (L={L}) exceeds the engine profile (max {MAX_N}) "
                                       "and no PyTorch fallback is attached")
                self.fallback_calls += 1
                with self.torch.no_grad():
                    return self.fallback(A, B, L=L)
        o = self._run(A, B)
        if self.kind == "refine":
            return {n: t for n, t in zip(self.outs, o)}
        return {"score_logit": o[0]}

    def eval(self):
        return self


def attach_trt(refiner, scorer, precision: str = PRECISION) -> None:
    ref_e, sco_e = engine_paths(precision)
    refiner.model = _TrtNet(ref_e, "refine")
    scorer.model = _TrtNet(sco_e, "score", fallback=scorer.model)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        os.chdir(os.environ.get("OPENARM_FP_ROOT", Path.home() / "Projects/Work/grasp-candidates/FoundationPose"))
        sys.path.insert(0, os.getcwd())
        export()
    elif cmd == "build":
        build(sys.argv[2] if len(sys.argv) > 2 else "fp16")
    else:
        print("usage: fp_trt.py export|build [fp16|fp32]")
