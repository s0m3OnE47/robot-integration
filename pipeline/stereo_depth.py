"""Stereo disparity and depth from rectified stereo + calib.

Two backends with one interface (``disparity``, ``depth``):
  * ``FFSDepth``       Fast-FoundationStereo (NVlabs), the default on this branch. Runs in
                       its own venv (Fast-FoundationStereo/.venv) via pipeline/ffs_worker.py,
                       on a TensorRT FP16 engine by default (``runtime="pytorch"`` or env
                       ``OPENARM_FFS_RUNTIME=pytorch`` for the checkpoint).
  * ``CREStereoDepth`` CREStereo-Pytorch, in-process.
Pick with ``make_depth_model(backend)`` or env ``OPENARM_DEPTH_BACKEND=ffs|crestereo``.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import calib as calib_mod

ROOT = Path(__file__).resolve().parents[1]
CRE_ROOT = ROOT / "CREStereo-Pytorch"
DEFAULT_WEIGHTS = CRE_ROOT / "models" / "crestereo_eth3d.pth"


def _ensure_cre_path() -> None:
    p = str(CRE_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


def _pad_to_multiple(img: np.ndarray, multiple: int = 8) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = img.shape[:2]
    nh = (h + multiple - 1) // multiple * multiple
    nw = (w + multiple - 1) // multiple * multiple
    if nh == h and nw == w:
        return img, (0, 0)
    out = cv2.copyMakeBorder(img, 0, nh - h, 0, nw - w, cv2.BORDER_REPLICATE)
    return out, (nh - h, nw - w)


def disparity_to_depth(
    disp: np.ndarray,
    params: Dict[str, Any],
    *,
    min_disp: float = 0.5,
) -> np.ndarray:
    """Depth in meters from left-eye disparity. Invalid → 0."""
    disp = np.asarray(disp, dtype=np.float32)
    depth = np.zeros_like(disp, dtype=np.float32)
    valid = disp > min_disp

    if "Q" in params and params["Q"] is not None:
        Q = calib_mod.get_Q(params).astype(np.float32)
        pts = cv2.reprojectImageTo3D(disp, Q)
        z = pts[:, :, 2]
        depth[valid] = z[valid]
        depth[~np.isfinite(depth)] = 0.0
        depth[depth < 0] = 0.0
        return depth

    # disparity is measured on the RECTIFIED pair, so f must be the rectified
    # focal (P1), not the raw K1.
    K = calib_mod.get_rectified_K(params)
    fx = float(K[0, 0])
    baseline = calib_mod.get_baseline_m(params)
    depth[valid] = (fx * baseline) / disp[valid]
    depth[~np.isfinite(depth)] = 0.0
    return depth


class CREStereoDepth:
    def __init__(
        self,
        weights: Optional[str] = None,
        device: Optional[str] = None,
        n_iter: int = 20,
        max_disp: int = 256,
    ):
        _ensure_cre_path()
        from nets import Model

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_iter = n_iter
        path = Path(weights or DEFAULT_WEIGHTS)
        self.model = Model(max_disp=max_disp, mixed_precision=False, test_mode=True)
        state = torch.load(str(path), map_location=self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def disparity(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        in_h, in_w = left_bgr.shape[:2]
        left_p, (pad_h, pad_w) = _pad_to_multiple(left_bgr)
        right_p, _ = _pad_to_multiple(right_bgr)

        imgL = left_p.transpose(2, 0, 1)
        imgR = right_p.transpose(2, 0, 1)
        imgL = np.ascontiguousarray(imgL[None, :, :, :]).astype(np.float32)
        imgR = np.ascontiguousarray(imgR[None, :, :, :]).astype(np.float32)
        imgL = torch.tensor(imgL, device=self.device)
        imgR = torch.tensor(imgR, device=self.device)

        imgL_dw2 = F.interpolate(
            imgL,
            size=(imgL.shape[2] // 2, imgL.shape[3] // 2),
            mode="bilinear",
            align_corners=True,
        )
        imgR_dw2 = F.interpolate(
            imgR,
            size=(imgR.shape[2] // 2, imgR.shape[3] // 2),
            mode="bilinear",
            align_corners=True,
        )
        pred_flow_dw2 = self.model(imgL_dw2, imgR_dw2, iters=self.n_iter, flow_init=None)
        pred_flow = self.model(imgL, imgR, iters=self.n_iter, flow_init=pred_flow_dw2)
        pred_disp = torch.squeeze(pred_flow[:, 0, :, :]).detach().cpu().numpy()

        if pad_h or pad_w:
            pred_disp = pred_disp[:in_h, :in_w]
        return pred_disp.astype(np.float32)

    def depth(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        params: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        disp = self.disparity(left_bgr, right_bgr)
        depth = disparity_to_depth(disp, params)
        return depth, disp


# --- Fast-FoundationStereo ----------------------------------------------------------

FFS_ROOT = ROOT / "Fast-FoundationStereo"
FFS_PYTHON = Path(os.environ.get("OPENARM_FFS_PYTHON", FFS_ROOT / ".venv" / "bin" / "python"))
FFS_WORKER = Path(__file__).resolve().parent / "ffs_worker.py"
BACKENDS = ("ffs", "crestereo")
DEFAULT_BACKEND = "ffs"


def invisible_mask(disp: np.ndarray) -> np.ndarray:
    """Left pixels whose match would fall left of the right image (x - d < 0)."""
    xx = np.arange(disp.shape[1], dtype=np.float32)[None, :]
    return (xx - disp) < 0


class FFSDepth:
    """Fast-FoundationStereo with the ``CREStereoDepth`` interface.

    FFS needs torch 2.6 + xformers + triton, which are not in Grounded-SAM-2/.venv,
    so by default the network runs in a persistent worker process in the FFS venv
    (``pipeline/ffs_worker.py``); images go over a pipe, about 1 MB per pair.
    ``inprocess=True`` loads it here instead (only works from the FFS venv itself).

    Inputs are BGR (the stream/OpenCV convention); FFS was trained on RGB, so the
    channels are swapped before inference. Pixels whose match falls outside the
    right image are set to disparity 0 (invalid) when ``remove_invisible``.
    """

    def __init__(
        self,
        weights: Optional[str] = None,
        device: Optional[str] = None,
        valid_iters: Optional[int] = None,
        max_disp: int = 192,
        *,
        remove_invisible: bool = True,
        inprocess: Optional[bool] = None,
        python: Optional[str] = None,
        startup_timeout_s: float = 180.0,
        runtime: Optional[str] = None,
    ):
        self.valid_iters = int(valid_iters or os.environ.get("OPENARM_FFS_ITERS", 8))
        self.max_disp = int(max_disp)
        self.remove_invisible = remove_invisible
        self.weights = weights
        # "trt" (TensorRT engine, default) or "pytorch"; env OPENARM_FFS_RUNTIME
        self.requested_runtime = (runtime or os.environ.get("OPENARM_FFS_RUNTIME") or "trt").lower()
        self.runtime = self.requested_runtime
        self.last_ms: float = float("nan")
        self.peak_mib: float = float("nan")
        self._proc: Optional[subprocess.Popen] = None
        self._runner = None
        self._lock = threading.Lock()
        if inprocess is None:
            inprocess = Path(sys.prefix).resolve() == (FFS_ROOT / ".venv").resolve()
        if inprocess:
            if str(FFS_WORKER.parent.parent) not in sys.path:
                sys.path.insert(0, str(FFS_WORKER.parent.parent))
            from .ffs_worker import make_runner

            self._runner, self.runtime = make_runner(self.requested_runtime, Path(weights) if weights else None,
                                                     self.valid_iters, self.max_disp)
            self.model_path = str(self._runner.model_path)
        else:
            self._start_worker(Path(python) if python else FFS_PYTHON, startup_timeout_s)

    # -- worker management --
    def _start_worker(self, python: Path, timeout_s: float) -> None:
        if not python.exists():
            raise FileNotFoundError(
                f"FFS venv python not found at {python}. Set it up (docs/FFS_DEPTH.md) "
                "or use OPENARM_DEPTH_BACKEND=crestereo.")
        cmd = [str(python), "-I", str(FFS_WORKER), "--valid-iters", str(self.valid_iters),
               "--max-disp", str(self.max_disp), "--runtime", self.requested_runtime]
        if self.weights:
            cmd += ["--model", str(self.weights)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=sys.stderr, cwd=str(FFS_ROOT))
        result: Dict[str, Any] = {}

        def _wait() -> None:
            try:
                result["hdr"] = self._recv_header()
            except Exception as e:  # noqa: BLE001
                result["err"] = e

        t = threading.Thread(target=_wait, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            self.close()
            raise TimeoutError(f"FFS worker did not start within {timeout_s:.0f} s")
        if "err" in result:
            self.close()
            raise RuntimeError(f"FFS worker died during start-up: {result['err']}")
        hdr = result["hdr"]
        if not hdr.get("ok"):
            self.close()
            raise RuntimeError(f"FFS worker failed: {hdr.get('error')}")
        self.model_path = hdr.get("model", "")
        self.runtime = hdr.get("runtime", "pytorch")

    def _recv_exact(self, n: int) -> bytes:
        assert self._proc is not None and self._proc.stdout is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError(f"FFS worker closed its output (exit code {self._proc.poll()})")
            buf.extend(chunk)
        return bytes(buf)

    def _recv_header(self) -> Dict[str, Any]:
        (n,) = struct.unpack("<I", self._recv_exact(4))
        return json.loads(self._recv_exact(n).decode("utf-8"))

    def _send(self, header: Dict[str, Any], payload: bytes = b"") -> None:
        assert self._proc is not None and self._proc.stdin is not None
        hb = json.dumps(header).encode("utf-8")
        self._proc.stdin.write(struct.pack("<I", len(hb)) + hb + payload)
        self._proc.stdin.flush()

    def close(self) -> None:
        p, self._proc = self._proc, None
        if p is None:
            return
        try:
            if p.poll() is None and p.stdin is not None:
                hb = json.dumps({"cmd": "quit"}).encode("utf-8")
                p.stdin.write(struct.pack("<I", len(hb)) + hb)
                p.stdin.flush()
            p.wait(timeout=10)
        except Exception:  # noqa: BLE001
            p.kill()

    def __del__(self) -> None:  # best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # -- CREStereoDepth interface --
    def disparity(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        left_rgb = np.ascontiguousarray(left_bgr[:, :, 2::-1])
        right_rgb = np.ascontiguousarray(right_bgr[:, :, 2::-1])
        h, w = left_rgb.shape[:2]
        if self._runner is not None:
            disp, self.last_ms = self._runner.disparity(left_rgb, right_rgb)
            self.peak_mib = self._runner.peak_mib()
        else:
            with self._lock:
                self._send({"cmd": "disp", "h": h, "w": w}, left_rgb.tobytes() + right_rgb.tobytes())
                hdr = self._recv_header()
                if not hdr.get("ok"):
                    raise RuntimeError(f"FFS worker error: {hdr.get('error')}")
                disp = np.frombuffer(self._recv_exact(h * w * 4), np.float32).reshape(h, w).copy()
            self.last_ms = float(hdr.get("ms", float("nan")))
            self.peak_mib = float(hdr.get("peak_mib", float("nan")))
        if self.remove_invisible:
            disp[invisible_mask(disp)] = 0.0
        return disp

    def depth(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        params: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        disp = self.disparity(left_bgr, right_bgr)
        depth = disparity_to_depth(disp, params)
        return depth, disp


def resolve_backend(backend: Optional[str] = None) -> str:
    b = (backend or os.environ.get("OPENARM_DEPTH_BACKEND") or DEFAULT_BACKEND).strip().lower()
    if b in ("cre", "crestereo"):
        return "crestereo"
    if b in ("ffs", "fast-foundationstereo", "foundationstereo"):
        return "ffs"
    raise ValueError(f"unknown depth backend {b!r}; choose one of {BACKENDS}")


def make_depth_model(backend: Optional[str] = None, device: Optional[str] = None):
    """Depth backend by name (``ffs`` | ``crestereo``); default from OPENARM_DEPTH_BACKEND, else ffs."""
    b = resolve_backend(backend)
    if b == "crestereo":
        return CREStereoDepth(device=device)
    return FFSDepth(device=device)
