#!/usr/bin/env python3
"""Grasp-source switch, GraspGen-X output convention, FoundationPose meshes.

GPU tests need the GraspGenX venv / foundationpose env, their weights and CUDA; they skip
otherwise. No camera, no ROS, no robot.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import graspgen as GG  # noqa: E402
from pipeline import grasp_sampler as gs  # noqa: E402
from pipeline import pose as PO  # noqa: E402

RUN = ROOT / "outputs" / "grasp_runs" / "20261105_020554"


class TestGraspSourceSwitch:
    def test_default_is_graspgenx(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENARM_GRASP_SOURCE", raising=False)
        assert GG.resolve_source() == "graspgenx"

    def test_env_and_explicit(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENARM_GRASP_SOURCE", "analytic")
        assert GG.resolve_source() == "analytic"
        assert GG.resolve_source("cgn") == "cgn"

    def test_unknown_rejected(self) -> None:
        with pytest.raises(ValueError):
            GG.resolve_source("dexnet")


def _box_scene():
    h, w = 120, 160
    K = np.array([[300.0, 0, 80], [0, 300.0, 60], [0, 0, 1]])
    depth = np.full((h, w), 0.60)
    mask = np.zeros((h, w), bool)
    mask[45:75, 60:100] = True
    depth[mask] = 0.57
    return depth, mask, K


def test_missing_graspgenx_falls_back_to_analytic(monkeypatch) -> None:
    """A missing GraspGen-X venv must not break perception: sample_mask falls back, loudly."""
    monkeypatch.setattr(GG, "GRASPGENX_PY", Path("/nonexistent/python"))
    monkeypatch.setattr(GG, "_client", None)
    depth, mask, K = _box_scene()
    a = gs.sample_mask(depth, mask, K, np.eye(4), source="graspgenx")
    b = gs.sample_mask_analytic(depth, mask, K, np.eye(4))
    assert len(a) == len(b)


def test_openarm_gripper_constants_match_urdf() -> None:
    """TCP 90 mm from the hand frame, jaw opening 84 mm (openarm_v10 URDF, finger limits)."""
    from pipeline import graspgen_worker as W

    assert W.OPENARM_TCP_DEPTH == pytest.approx(0.090)
    assert W.OPENARM_MAX_GAP == pytest.approx(0.084)
    assert W.OPENARM_SWEEP_OPEN[1][2] == pytest.approx(W.OPENARM_TCP_DEPTH)
    assert GG.TCP_DEPTH == pytest.approx(W.OPENARM_TCP_DEPTH)


def test_worker_imports_nothing_from_pipeline_package() -> None:
    for f in ("graspgen_worker.py", "pose_worker.py"):
        src = (ROOT / "pipeline" / f).read_text()
        assert "from pipeline" not in src and "import pipeline" not in src, f


def test_remote_box_mesh_dimensions(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(PO, "MESH_DIR", tmp_path)
    p = PO.box_mesh_path("remote")
    v = np.array([[float(x) for x in ln.split()[1:4]] for ln in p.read_text().splitlines() if ln.startswith("v ")])
    ext = v.max(0) - v.min(0)
    assert np.allclose(ext, [0.114, 0.034, 0.0146], atol=1e-6)  # calipered 12.5-16.7 mm taper, mean slab
    q = PO.box_mesh_path("box:200x100x50")
    v = np.array([[float(x) for x in ln.split()[1:4]] for ln in q.read_text().splitlines() if ln.startswith("v ")])
    assert np.allclose(v.max(0) - v.min(0), [0.2, 0.1, 0.05], atol=1e-6)
    with pytest.raises(ValueError):
        PO.box_mesh_path("scissors")


def test_rot_deg() -> None:
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert PO.rot_deg(np.eye(3), R) == pytest.approx(30.0, abs=1e-6)


def _graspgenx_ready() -> bool:
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        cuda = False
    return cuda and GG.GRASPGENX_PY.exists() and (GG.GRASPGENX_ROOT / "ext" / "graspgenx_checkpoints").exists() \
        and (RUN / "left.png").exists()


@pytest.mark.skipif(not _graspgenx_ready(), reason="GraspGenX venv/checkpoints, CUDA or recorded run missing")
def test_graspgenx_remote_grasps_are_valid_frames() -> None:
    from pipeline import calib as calib_mod

    depth = np.load(RUN / "depth.npy").astype(np.float64)
    K = calib_mod.get_rectified_K(json.loads((RUN / "params.json").read_text()))
    m = np.load(RUN / "sam2" / "segmap.npy") == 1
    T = gs.load_T_body_cam()
    c = GG.GraspGenX(runtime="pytorch")
    try:
        cands = gs.sample_mask_graspgenx(depth, m, K, T, client=c)
    finally:
        c.close()
    assert len(cands) >= 10
    for k in cands:
        R = k.T_cam[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-4)
        assert gs.FINGER_MIN_GAP_M <= k.width_m <= gs.FINGER_MAX_GAP_M
        assert -k.T_base[2, 2] >= np.cos(np.radians(GG.MAX_TILT_DEG)) - 1e-6  # approach points down
    # TCP origins lie on the remote: within 60 mm of the mask centroid (body frame)
    body, _, _ = gs.mask_points(depth, m, K, T)
    d = [np.linalg.norm(k.T_base[:3, 3] - body.mean(0)) for k in cands]
    assert np.median(d) < 0.06


# --- review fixes (2026-11-12) ------------------------------------------------------------


def _pose(approach, closing, z=0.0):
    a = np.asarray(approach, float) / np.linalg.norm(approach)
    x = np.asarray(closing, float) / np.linalg.norm(closing)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[2, 3] = x, np.cross(a, x), a, z
    return T


def test_filter_and_rank_drops_upward_sideways_and_too_wide_grasps() -> None:
    """GraspGen-X sees no table: horizontal / upward approaches and widths beyond the jaws go."""
    down, side, up = (0, 0, -1), (1, 0, 0), (0, 0, 1)
    T = np.stack([_pose(down, (1, 0, 0)), _pose(side, (0, 0, 1)), _pose(up, (1, 0, 0)),
                  _pose(down, (0, 1, 0)), _pose(down, (1, 0, 0))])
    conf = np.array([0.90, 0.95, 0.95, 0.95, 0.80])
    widths = [0.042, 0.011, 0.040, 0.090, None]
    order, rank = GG.filter_and_rank(T, conf, widths)
    assert order == [0]


def test_filter_and_rank_prefers_the_short_side_at_equal_confidence() -> None:
    """Remote: 42 mm across vs 67 mm diagonal, scored alike by the model -> the 42 mm one first."""
    T = np.stack([_pose((0, 0, -1), (1, 0, 0)), _pose((0, 0, -1), (0, 1, 0))])
    order, _ = GG.filter_and_rank(T, np.array([0.905, 0.895]), [0.067, 0.042])
    assert order == [1, 0]


def test_jaw_limits_are_consistent() -> None:
    """GraspGen-X sweep volume = mechanical gap (84 mm); grasps are accepted up to the sampler's 80 mm."""
    from pipeline import graspgen_worker as W

    assert gs.FINGER_MAX_GAP_M <= W.OPENARM_MAX_GAP


def test_fp_trt_scorer_never_splits_a_hypothesis_batch() -> None:
    """ScoreNetMultiPair cross-attends over all N hypotheses: N > engine max must not be chunked."""
    from pipeline import fp_trt

    calls = []

    class Net(fp_trt._TrtNet):
        def __init__(self):  # no engine: only the dispatch is under test
            self.kind, self.fallback, self.fallback_calls = "score", (lambda A, B, L=None: calls.append(len(A)) or "torch"), 0
            import types
            self.torch = types.SimpleNamespace(no_grad=lambda: __import__("contextlib").nullcontext())

        def _run(self, A, B):
            raise AssertionError("TensorRT path must not run for an oversize scorer batch")

    A = np.zeros((fp_trt.MAX_N + 124, 1))
    assert Net()(A, A, L=len(A)) == "torch" and calls == [len(A)]


def test_cgn_runner_moves_poses_to_the_tcp() -> None:
    src = (ROOT / "pipeline" / "cgn_runner.py").read_text()
    assert "CGN_TCP_DEPTH = 0.1034" in src and "g[:, :3, 3] += CGN_TCP_DEPTH * g[:, :3, 2]" in src


def test_conveyor_tracks_the_requested_class() -> None:
    from pipeline.conveyor_loop import ConveyorDetection, ConveyorPerception

    cp = ConveyorPerception.__new__(ConveyorPerception)
    dets = [ConveyorDetection("cup", 0.9, [0, 0, 1, 1], np.zeros((2, 2), bool)),
            ConveyorDetection("remote", 0.5, [0, 0, 1, 1], np.zeros((2, 2), bool)),
            ConveyorDetection("remote", 0.7, [0, 0, 1, 1], np.zeros((2, 2), bool))]
    cp.track_class = "remote"
    assert cp.track_target(dets) is dets[2]
    cp.track_class = None
    assert cp.track_target(dets) is dets[0]
    cp.track_class = "brush"
    assert cp.track_target(dets) is None
