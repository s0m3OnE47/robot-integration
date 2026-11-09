"""Minimal TensorRT engine runner on torch CUDA tensors (no host copies).

Standalone (imports nothing from ``pipeline``) so the FFS and SAM 3.1 workers can load it
in their own venvs. Engines are built by scripts/build_trt_engines.py and are tied to this
GPU and TensorRT version.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict


def import_trt():
    """``tensorrt`` (meta package) or ``tensorrt_bindings`` (the wheel we install)."""
    try:
        import tensorrt as trt  # noqa: F401
    except ImportError:
        import tensorrt_bindings as trt  # noqa: F401
    return trt


class TrtEngine:
    """One engine, named I/O, fixed shapes. ``__call__({name: tensor}) -> {name: tensor}``."""

    def __init__(self, engine_path: Path):
        import torch

        trt = import_trt()
        self.trt, self.torch = trt, torch
        self.path = Path(engine_path)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize {self.path}: built for another GPU or TensorRT version? "
                               "Rebuild with scripts/build_trt_engines.py")
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            (self.inputs if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT else self.outputs).append(n)
        self.stream = torch.cuda.Stream()
        self._out: Dict[str, "torch.Tensor"] = {}
        for n in self.outputs:
            self._out[n] = torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=self._dtype(n), device="cuda")
            self.context.set_tensor_address(n, int(self._out[n].data_ptr()))

    def _dtype(self, name: str):
        t, trt = self.torch, self.trt
        return {trt.DataType.FLOAT: t.float32, trt.DataType.HALF: t.float16, trt.DataType.BF16: t.bfloat16,
                trt.DataType.INT32: t.int32, trt.DataType.INT64: t.int64,
                trt.DataType.BOOL: t.bool}[self.engine.get_tensor_dtype(name)]

    def input_shape(self, name: str):
        return tuple(self.engine.get_tensor_shape(name))

    def device_memory_mib(self) -> float:
        size = getattr(self.engine, "device_memory_size_v2", None) or self.engine.device_memory_size
        return float(size) / 2 ** 20

    def __call__(self, inputs: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        torch = self.torch
        keep = []
        for n in self.inputs:
            x = inputs[n].to(dtype=self._dtype(n)).contiguous()
            keep.append(x)
            self.context.set_tensor_address(n, int(x.data_ptr()))
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError(f"TensorRT execution failed for {self.path.name}")
        cur.wait_stream(self.stream)
        return {n: self._out[n].clone() for n in self.outputs}
