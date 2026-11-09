#!/usr/bin/env python3
"""SAM 3.1 / GDINO+SAM2 switch, SAM 3.1 run ordering, per-mask depth, worker framing.

GPU test needs sam3/.venv, access to facebook/sam3.1 (cached) and CUDA; skips otherwise.
No camera, no ROS, no robot.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import segment as S  # noqa: E402
from pipeline.mask_depth import camera_points, local_plane, mask_depth  # noqa: E402

RUN = ROOT / "outputs" / "grasp_runs" / "20261105_020554"


class TestSegBackendSwitch:
    def test_default_is_sam31(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENARM_SEG_BACKEND", raising=False)
        assert S.resolve_seg_backend() == "sam3.1"

    def test_env_selects_gdino(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENARM_SEG_BACKEND", "gdino-sam2")
        assert S.resolve_seg_backend() == "gdino-sam2"

    def test_explicit_beats_env(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENARM_SEG_BACKEND", "gdino-sam2")
        assert S.resolve_seg_backend("sam3.1") == "sam3.1"

    def test_unknown_rejected(self) -> None:
        with pytest.raises(ValueError):
            S.resolve_seg_backend("yolo")


def test_split_prompt_matches_gdino_style() -> None:
    assert S.split_prompt("remote control. tape.") == ["remote control", "tape"]
    assert S.split_prompt("box") == ["box"]


def test_sam31_run_orders_by_phrase_then_score_and_builds_segmap() -> None:
    """segmap id i must equal labels[i-1] (what perceive.segment_labels assumes)."""
    seg = object.__new__(S.Sam31Segmenter)
    h, w = 20, 30
    m = np.zeros((3, h, w), bool)
    m[0, 0:5, 0:5] = True    # tape, low score
    m[1, 10:15, 0:5] = True  # remote
    m[2, 0:5, 10:15] = True  # tape, high score
    seg.segment = lambda left, prompts: (["tape", "remote control", "tape"], np.array([0.6, 0.9, 0.8], np.float32),
                                         np.zeros((3, 4), np.float32), m)
    segmap, labels, boxes, masks, scores = seg.run(np.zeros((h, w, 3), np.uint8), "remote control. tape.")
    assert labels == ["remote control", "tape", "tape"]
    assert list(np.round(scores, 2)) == [0.9, 0.8, 0.6]
    assert segmap[12, 2] == 1 and segmap[2, 12] == 2 and segmap[2, 2] == 3


def test_worker_mask_packing_roundtrip() -> None:
    from pipeline import ffs_worker as W

    rng = np.random.default_rng(0)
    masks = rng.random((2, 7, 9)) > 0.5
    buf = io.BytesIO()
    payload = np.packbits(masks.reshape(-1)).tobytes()
    W.write_msg(buf, {"ok": True, "n": 2, "nbytes": len(payload)}, payload)
    buf.seek(0)
    hdr, f = W.read_msg(buf)
    got = np.unpackbits(np.frombuffer(W._read_exact(f, hdr["nbytes"]), np.uint8))[: 2 * 7 * 9].reshape(2, 7, 9)
    assert np.array_equal(got.astype(bool), masks)


def test_seg_worker_imports_nothing_from_pipeline_package() -> None:
    src = (ROOT / "pipeline" / "seg_worker.py").read_text()
    assert "from pipeline" not in src and "import pipeline" not in src and "from ." not in src


# --- per-mask depth ----------------------------------------------------------------------

def _scene(box_h: float = 0.030):
    """Fronto-parallel table at 0.600 m with a 40x30 px block standing box_h towards the camera."""
    h, w = 120, 160
    K = np.array([[300.0, 0, 80], [0, 300.0, 60], [0, 0, 1]])
    depth = np.full((h, w), 0.600, np.float32)
    mask = np.zeros((h, w), bool)
    mask[45:75, 60:100] = True
    depth[mask] = 0.600 - box_h
    return depth, mask, K


def test_local_plane_recovers_a_plane() -> None:
    rng = np.random.default_rng(3)
    P = np.c_[rng.uniform(-0.2, 0.2, 3000), rng.uniform(-0.2, 0.2, 3000), np.full(3000, 0.5)]
    P[:, 2] += rng.normal(0, 0.001, 3000)
    P[:300, 2] -= 0.05  # 10 % outliers
    lp = local_plane(P)
    assert abs(abs(lp["n"][2]) - 1) < 1e-3
    assert lp["d"] == pytest.approx(0.5, abs=0.002)
    assert lp["rms_mm"] < 1.5 and lp["inlier_frac"] > 0.85


def test_mask_depth_known_block() -> None:
    depth, mask, K = _scene(0.030)
    r = mask_depth(depth, mask, K, np.eye(4), all_masks=mask)
    assert r["depth_eroded_median_mm"] == pytest.approx(570.0, abs=0.1)
    assert r["valid_frac_full"] == 1.0
    assert r["height_median_mm"] == pytest.approx(30.0, abs=0.5)
    assert r["height_valid"] is True
    assert r["centroid_cam_z_mm"] == pytest.approx(570.0, abs=0.1)
    # centroid x: block columns 60..99 -> u 79.5 -> x = (79.5 - 80) / 300 * 0.57 m
    assert r["centroid_cam_x_mm"] == pytest.approx((79.5 - 80) / 300 * 570.0, abs=1.0)
    assert r["centroid_body_z_mm"] == pytest.approx(570.0, abs=0.1)


def test_mask_depth_excludes_invalid_pixels() -> None:
    depth, mask, K = _scene()
    depth[50:55, 60:100] = 0.0  # a hole in the object
    r = mask_depth(depth, mask, K)
    assert r["valid_frac_full"] == pytest.approx(1 - 5 / 30, abs=1e-6)
    assert r["depth_full_min_mm"] > 0


def test_camera_points_marks_invalid_nan() -> None:
    depth, _, K = _scene()
    depth[0, 0] = 0
    C = camera_points(depth, K)
    assert np.isnan(C[0, 0]).all() and np.isfinite(C[1, 1]).all()


# --- GPU: SAM 3.1 on the recorded frame -----------------------------------------------------

def _sam31_ready() -> bool:
    import glob
    import os

    hf = os.path.expanduser("~/.cache/huggingface/hub/models--facebook--sam3.1/snapshots/*/sam3.1_multiplex.pt")
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        cuda = False
    return S.SAM3_PYTHON.exists() and bool(glob.glob(hf)) and cuda and (RUN / "left.png").exists()


@pytest.mark.skipif(not _sam31_ready(), reason="sam3 venv, SAM 3.1 checkpoint, CUDA or recorded run missing")
def test_sam31_finds_remote_and_tape_like_sam2() -> None:
    import cv2

    seg = S.Sam31Segmenter()
    try:
        segmap, labels, boxes, masks, scores = seg.run(cv2.imread(str(RUN / "left.png")), "remote control. tape.")
    finally:
        seg.close()
    assert labels == ["remote control", "tape"]
    assert (scores > 0.5).all()
    ref = np.load(RUN / "sam2" / "segmap.npy")  # GDINO+SAM2, recorded 2026-11-05: 1 remote, 2 tape
    for i, rid in enumerate((1, 2)):
        a, b = masks[i], ref == rid
        assert (a & b).sum() / (a | b).sum() > 0.9
