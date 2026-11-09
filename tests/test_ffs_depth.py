#!/usr/bin/env python3
"""Fast-FoundationStereo backend: switch, worker protocol, and a known-disparity check.

The GPU tests need Fast-FoundationStereo/.venv, the 23-36-37 weights and CUDA; they
skip cleanly otherwise. No camera, no ROS.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import ffs_worker as W  # noqa: E402
from pipeline import stereo_depth as SD  # noqa: E402

RUN = ROOT / "outputs" / "grasp_runs" / "20261105_020554"
WEIGHTS = SD.FFS_ROOT / "weights" / W.DEFAULT_CKPT / "model_best_bp2_serialize.pth"


def _gpu_ready() -> bool:
    try:
        import torch
        return SD.FFS_PYTHON.exists() and WEIGHTS.exists() and torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


needs_ffs = pytest.mark.skipif(not _gpu_ready(), reason="FFS venv, weights or CUDA missing")


# --- pure ----------------------------------------------------------------------------

class TestBackendSwitch:
    def test_default_is_ffs(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENARM_DEPTH_BACKEND", raising=False)
        assert SD.resolve_backend() == "ffs"

    def test_env_selects_crestereo(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENARM_DEPTH_BACKEND", "crestereo")
        assert SD.resolve_backend() == "crestereo"

    def test_explicit_beats_env(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENARM_DEPTH_BACKEND", "crestereo")
        assert SD.resolve_backend("ffs") == "ffs"

    def test_unknown_rejected(self) -> None:
        with pytest.raises(ValueError):
            SD.resolve_backend("sgbm")


def test_invisible_mask_marks_matches_left_of_the_right_image() -> None:
    disp = np.full((4, 10), 3.0, np.float32)
    m = SD.invisible_mask(disp)
    assert m[:, :3].all() and not m[:, 3:].any()


def test_wire_protocol_roundtrip() -> None:
    buf = io.BytesIO()
    payload = np.arange(6, dtype=np.float32).tobytes()
    W.write_msg(buf, {"ok": True, "h": 2, "w": 3}, payload)
    buf.seek(0)
    hdr, f = W.read_msg(buf)
    assert hdr == {"ok": True, "h": 2, "w": 3}
    got = np.frombuffer(W._read_exact(f, 24), np.float32)
    assert np.array_equal(got, np.arange(6, dtype=np.float32))
    with pytest.raises(EOFError):
        W._read_exact(f, 1)


def test_worker_imports_nothing_from_pipeline() -> None:
    """The worker runs in the FFS venv, which cannot import the perception stack."""
    src = (ROOT / "pipeline" / "ffs_worker.py").read_text()
    assert "from pipeline" not in src and "from ." not in src and "import pipeline" not in src


# --- GPU -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ffs():
    m = SD.FFSDepth()
    yield m
    m.close()


@needs_ffs
def test_known_disparity_plane(ffs) -> None:
    """A textured fronto-parallel plane shifted by exactly 24 px must come back at 24 px."""
    rng = np.random.default_rng(1)
    h, w, d = 400, 640, 24
    base = rng.integers(0, 255, (h // 4, (w + d) // 4, 3), dtype=np.uint8)
    import cv2
    tex = cv2.resize(base, (w + d, h), interpolation=cv2.INTER_CUBIC)
    # texture column c is seen at x_L = c in the left eye and x_R = c - d in the right
    left = np.ascontiguousarray(tex[:, :w])
    right = np.ascontiguousarray(tex[:, d:d + w])
    disp = ffs.disparity(left, right)
    core = disp[40:-40, 80:-40]
    assert abs(float(np.median(core)) - d) < 0.5
    assert (disp[:, :d - 2] == 0).all(), "columns with no match in the right image must be invalid"
    params = {"P1": [[300.0, 0, 320, 0], [0, 300.0, 200, 0], [0, 0, 1, 0]],
              "T": [[-0.08], [0.0], [0.0]]}
    params.pop("Q", None)
    depth = SD.disparity_to_depth(np.full((2, 2), float(d), np.float32), params)
    assert depth[0, 0] == pytest.approx(300.0 * 0.08 / d, rel=1e-3)


@needs_ffs
@pytest.mark.skipif(not (RUN / "left.png").exists(), reason="recorded run missing")
def test_recorded_run_agrees_with_crestereo(ffs) -> None:
    """Same rectified pair: FFS depth within 10 mm (median) of the stored CREStereo depth."""
    import cv2
    left = cv2.imread(str(RUN / "left.png"))
    right = cv2.imread(str(RUN / "right.png"))
    params = json.loads((RUN / "params.json").read_text())
    depth, disp = ffs.depth(left, right, params)
    cre = np.load(RUN / "depth.npy")
    both = (depth > 0) & (cre > 0)
    assert both.mean() > 0.95
    assert float(np.median(np.abs(depth[both] - cre[both]))) < 0.010
    assert ffs.last_ms < 200.0
