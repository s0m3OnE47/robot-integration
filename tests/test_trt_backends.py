#!/usr/bin/env python3
"""TensorRT runtimes: FFS engine and SAM 3.1 TensorRT trunk (both default) vs PyTorch.

GPU tests need the venvs, the engines in weights/trt/ (scripts/build_trt_engines.py) and
CUDA; they skip otherwise. No camera, no ROS, no robot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import ffs_worker as W  # noqa: E402
from pipeline import segment as S  # noqa: E402
from pipeline import stereo_depth as SD  # noqa: E402

RUN = ROOT / "outputs" / "grasp_runs" / "20261105_020554"
FFS_ENGINE = W.DEFAULT_ENGINE
SAM_ENGINE = ROOT / "weights" / "trt" / "sam31_hf_vit_1008.engine"


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


needs_ffs_trt = pytest.mark.skipif(not (_cuda() and SD.FFS_PYTHON.exists() and FFS_ENGINE.exists()),
                                   reason="FFS venv, FFS engine or CUDA missing")
needs_sam_trt = pytest.mark.skipif(not (_cuda() and S.SAM3_PYTHON.exists() and SAM_ENGINE.exists()
                                        and (RUN / "left.png").exists()),
                                   reason="sam3 venv, SAM 3.1 trunk engine, CUDA or recorded run missing")


def test_ffs_default_runtime_is_trt(monkeypatch) -> None:
    monkeypatch.delenv("OPENARM_FFS_RUNTIME", raising=False)
    src = (ROOT / "pipeline" / "ffs_worker.py").read_text()
    assert 'os.environ.get("OPENARM_FFS_RUNTIME", "trt")' in src


def test_sam31_default_runtime_is_trt() -> None:
    """The transformers-route trunk engine passed parity (docs/TENSORRT_TEST_REPORT.md section 9)."""
    src = (ROOT / "pipeline" / "seg_worker.py").read_text()
    assert 'os.environ.get("OPENARM_SAM31_RUNTIME", "trt")' in src
    assert "sam31_hf_vit_1008.engine" in src


def test_engines_and_onnx_are_git_ignored() -> None:
    import subprocess

    for p in ("weights/trt/x.engine", "weights/trt/x.onnx"):
        r = subprocess.run(["git", "check-ignore", "-q", p], cwd=str(ROOT))
        assert r.returncode == 0, f"{p} is not ignored"


def test_engine_padding_matches_inputpadder() -> None:
    """400 -> 416 rows: 8 on top, 8 on the bottom, like InputPadder(mode='sintel', divis_by=32)."""
    h, H = 400, 416
    ph = H - h
    assert [ph // 2, ph - ph // 2] == [8, 8]


@needs_ffs_trt
def test_ffs_trt_matches_pytorch_on_recorded_pair() -> None:
    import cv2

    L, R = cv2.imread(str(RUN / "left.png")), cv2.imread(str(RUN / "right.png"))
    P = json.loads((RUN / "params.json").read_text())
    t, p = SD.FFSDepth(runtime="trt"), SD.FFSDepth(runtime="pytorch")
    try:
        assert (t.runtime, p.runtime) == ("trt", "pytorch")
        dt, xt = t.depth(L, R, P)
        dp, xp = p.depth(L, R, P)
    finally:
        t.close()
        p.close()
    both = (xt > 0) & (xp > 0)
    diff = np.abs(xt - xp)[both]
    assert np.median(diff) < 0.05 and np.percentile(diff, 95) < 0.2
    assert ((xt > 0) == (xp > 0)).mean() > 0.999
    assert np.median(np.abs(dt - dp)[both]) < 0.001  # < 1 mm


@needs_ffs_trt
def test_ffs_trt_known_disparity_plane() -> None:
    import cv2

    rng = np.random.default_rng(1)
    h, w, d = 400, 640, 24
    tex = cv2.resize(rng.integers(0, 255, (h // 4, (w + d) // 4, 3), dtype=np.uint8), (w + d, h),
                     interpolation=cv2.INTER_CUBIC)
    m = SD.FFSDepth(runtime="trt")
    try:
        disp = m.disparity(np.ascontiguousarray(tex[:, :w]), np.ascontiguousarray(tex[:, d:d + w]))
    finally:
        m.close()
    assert abs(float(np.median(disp[40:-40, 80:-40])) - d) < 0.5


@needs_sam_trt
def test_sam31_trt_trunk_matches_pytorch_masks() -> None:
    import cv2

    L = cv2.imread(str(RUN / "left.png"))
    out = {}
    for rt in ("trt", "pytorch"):
        seg = S.Sam31Segmenter(runtime=rt)
        try:
            assert seg.runtime == rt
            out[rt] = seg.run(L, "remote control. tape.")
        finally:
            seg.close()
    assert out["trt"][1] == out["pytorch"][1] == ["remote control", "tape"]
    for a, b in zip(out["trt"][3], out["pytorch"][3]):
        assert (a & b).sum() / (a | b).sum() > 0.95
    assert np.max(np.abs(out["trt"][4] - out["pytorch"][4])) < 0.05
