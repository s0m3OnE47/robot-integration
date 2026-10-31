#!/usr/bin/env python3
"""The rectified left intrinsics must be P1, not K1.

The Jetson sends frames that are already rectified (``scripts/stream_to_pc.py``
→ ``StereoRectifier.rectify_sbs``) and ``Q`` is built for that rectified image,
so every back-projection (Contact-GraspNet's cloud, grasp-map rendering, mask
refinement) has to use the rectified focal. Using ``K1`` scales X and Y about
the principal point by ``P1.fx / K1.fx`` — 4.885 % on this rig — which moves a
grasp point by tens of millimetres at the frame edges.

Run either way::

    python3 tests/test_rectified_intrinsics.py
    python3 -m pytest tests/test_rectified_intrinsics.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import calib as calib_mod  # noqa: E402

RECORDED_RUN = ROOT / "outputs" / "grasp_runs" / "20260807_163017"
TOL_PX = 0.01          # reprojection agreement, pixels
EDGE_PIXELS = [(0, 0), (639, 0), (0, 399), (639, 399), (320, 399)]

# Transcribed verbatim from outputs/grasp_runs/20260807_163017/params.json
# (2026-08-07 stereo calibration, scaled to 640x400 eyes). Inlined so this
# test runs on a fresh clone, where outputs/ is gitignored.
RECORDED = {
    "image_width": 640,
    "image_height": 400,
    "K1": [[286.95160973380695, 0.0, 308.788627383604],
           [0.0, 287.2727915887312, 203.2907847694081],
           [0.0, 0.0, 1.0]],
    "P1": [[300.9790101170846, 0.0, 308.0448633829752, 0.0],
           [0.0, 300.9790101170846, 196.83025868733722, 0.0],
           [0.0, 0.0, 1.0, 0.0]],
    "P2": [[300.9790101170846, 0.0, 308.0448633829752, -23.825693669325894],
           [0.0, 300.9790101170846, 196.83025868733722, 0.0],
           [0.0, 0.0, 1.0, 0.0]],
    "Q": [[1.0, 0.0, 0.0, -308.0448633829752],
          [0.0, 1.0, 0.0, -196.83025868733722],
          [0.0, 0.0, 0.0, 300.9790101170846],
          [0.0, 0.0, 12.632539236604742, -0.0]],
    "baseline_measured_m": 0.079160648644759,
}


def _recorded_params() -> dict:
    return {k: (v if not isinstance(v, list) else [row[:] for row in v])
            for k, v in RECORDED.items()}


def test_fixture_matches_the_recorded_run():
    """The inlined params are the ones actually on disk, when it is present."""
    path = RECORDED_RUN / "params.json"
    if not path.is_file():
        return  # outputs/ is gitignored; nothing to compare against
    disk = json.loads(path.read_text())
    for key, want in RECORDED.items():
        assert np.allclose(np.asarray(disk[key], dtype=float),
                           np.asarray(want, dtype=float)), key


def _backproject(u, v, Z, K):
    """Pixel + depth -> camera-frame points (the same maths export_cgn uses)."""
    K = np.asarray(K, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    Z = np.broadcast_to(np.asarray(Z, dtype=np.float64), u.shape)
    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]
    return np.stack([X, Y, Z], axis=-1)


# ------------------------------------------------------------------ the fix
def test_rectified_K_prefers_P1():
    params = _recorded_params()
    K = calib_mod.get_rectified_K(params)
    P1 = np.asarray(params["P1"], dtype=np.float64).reshape(3, 4)
    assert np.allclose(K, P1[:3, :3]), "get_rectified_K must return P1, not K1"
    assert not np.allclose(K, calib_mod.get_K1(params))
    assert abs(K[0, 0] - 300.979) < 1e-2, K[0, 0]


def test_rectified_K_derived_from_Q():
    """Without P1 the rectified intrinsics are recoverable from Q alone."""
    params = {k: v for k, v in _recorded_params().items() if k != "P1"}
    K = calib_mod.get_rectified_K(params)
    Q = np.asarray(params["Q"], dtype=np.float64).reshape(4, 4)
    assert abs(K[0, 0] - Q[2, 3]) < 1e-9
    assert abs(K[0, 2] + Q[0, 3]) < 1e-9
    assert abs(K[1, 2] + Q[1, 3]) < 1e-9
    assert np.allclose(K, calib_mod.get_rectified_K(_recorded_params()))


# ---------------------------------------------- independent geometric proof
def test_left_right_reprojection_agrees_only_with_rectified_K():
    """A cloud point must re-project into the right eye at u - disparity.

    Uses the stereo pair geometry (P2, baseline) rather than the matrix that
    built the cloud, so it is not a tautology: a K1-built cloud lands up to
    ~5 px away from its own conjugate point.
    """
    params = _recorded_params()
    P1 = np.asarray(params["P1"], dtype=np.float64).reshape(3, 4)
    P2 = np.asarray(params["P2"], dtype=np.float64).reshape(3, 4)
    K_rect = calib_mod.get_rectified_K(params)
    K_raw = calib_mod.get_K1(params)
    Z = 0.75
    B = abs(float(P2[0, 3]) / P2[0, 0])          # baseline from P2's Tx
    disp = P1[0, 0] * B / Z

    u = np.array([p[0] for p in EDGE_PIXELS], dtype=np.float64)
    v = np.array([p[1] for p in EDGE_PIXELS], dtype=np.float64)

    def right_px(K):
        P = _backproject(u, v, Z, K)
        hom = (P2 @ np.hstack([P, np.ones((len(P), 1))]).T).T
        return hom[:, 0] / hom[:, 2]

    want = u - disp
    err_rect = np.abs(right_px(K_rect) - want)
    err_raw = np.abs(right_px(K_raw) - want)
    assert err_rect.max() < TOL_PX, f"rectified K1 disagree: {err_rect.max():.3f} px"
    assert err_raw.max() > 1.0, "test would not catch the K1 bug"
    print(f"    right-eye reprojection error  rectified {err_rect.max():.3f} px"
          f"   raw K1 {err_raw.max():.3f} px")


def test_frame_edge_depth_error_in_mm():
    """Worst-case lateral error the fix removes, at the recorded run's depth."""
    params = _recorded_params()
    K_rect = calib_mod.get_rectified_K(params)
    K_raw = calib_mod.get_K1(params)
    scale = K_rect[0, 0] / K_raw[0, 0]
    assert abs(scale - 1.04885) < 1e-4, scale

    u = np.array([p[0] for p in EDGE_PIXELS], dtype=np.float64)
    v = np.array([p[1] for p in EDGE_PIXELS], dtype=np.float64)
    for Z in (0.60, 0.75, 0.90):
        before = _backproject(u, v, Z, K_raw)
        after = _backproject(u, v, Z, K_rect)
        err_mm = np.linalg.norm(before - after, axis=1) * 1000.0
        print(f"    Z={Z:.2f} m  per-edge error "
              f"{np.round(err_mm, 1).tolist()} mm  (max {err_mm.max():.1f})")
        # the error grows with distance from the principal point
        assert err_mm[0] > 30.0, err_mm  # top-left corner
        assert abs(after[4, 0] - before[4, 0]) < 1.0  # bottom centre: <1 mm in X


def test_recorded_grasp_shifts_by_known_mm():
    """The grasp already on disk was built with K1; show how far it moves."""
    params = _recorded_params()
    K_rect = calib_mod.get_rectified_K(params)
    K_raw = calib_mod.get_K1(params)
    path = RECORDED_RUN / "grasps.json"
    if not path.is_file():
        return  # outputs/ is gitignored
    grasps = json.loads(path.read_text())
    seg = grasps["segments"] if "segments" in grasps else grasps
    best, best_s = None, -1.0
    for seg_id, payload in seg.items():
        for T, s in zip(payload.get("grasps") or [], payload.get("scores") or []):
            if float(s) > best_s:
                best_s, best = float(s), np.asarray(T, dtype=np.float64).reshape(4, 4)
    assert best is not None
    X, Y, Z = best[:3, 3]
    # invert the K1 back-projection to recover the pixel, then redo it properly
    u = X * K_raw[0, 0] / Z + K_raw[0, 2]
    v = Y * K_raw[1, 1] / Z + K_raw[1, 2]
    fixed = _backproject(np.array([u]), np.array([v]), Z, K_rect)[0]
    shift = np.linalg.norm(best[:3, 3] - fixed) * 1000.0
    print(f"    best grasp px=({u:.1f},{v:.1f}) Z={Z:.3f} m -> moves {shift:.1f} mm")
    assert 1.0 < shift < 100.0, shift


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            print(f"{t.__name__}")
            t()
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
