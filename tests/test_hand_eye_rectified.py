#!/usr/bin/env python3
"""The stored hand-eye pose vs the rectified depth frame: keep them consistent.

``pipeline/calib/hand_eye.yaml`` is generated from the head mount, and on paper
it looks like the bare URDF optical pose, while every depth map is built from
``Q`` and back-projected with ``P1`` (the rectified left image, ``R1`` = 1.24 deg
from ``stereo_params.yaml``). Composing ``R1`` therefore looks like a free
correction of about 11 mm at 0.7 m - but the stored pose was fitted against
physical ground truth in 2026-11 through this same pipeline, so it already
carries that rotation.

These tests pin the behaviour that is actually correct on this robot:

* the default transform is the stored fitted pose;
* ``rectified=True`` composes ``R1`` and shifts points by the documented
  amounts, for a deliberate calibration experiment only;
* on the recorded capture, composing makes the desk plane less level, which is
  the physical reason it is not the default.

Run either way::

    python3 tests/test_hand_eye_rectified.py
    python3 -m pytest tests/test_hand_eye_rectified.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import hand_eye as he_mod  # noqa: E402

HAND_EYE = ROOT / "pipeline" / "calib" / "hand_eye.yaml"
RECORDED_RUN = ROOT / "outputs" / "grasp_runs" / "20261127_190646"

RAW = yaml.safe_load(HAND_EYE.read_text())
TOL_MM = 0.2


def _raw_T() -> np.ndarray:
    return he_mod.xyz_rpy_to_T(np.asarray(RAW["xyz"]), np.asarray(RAW["rpy"]))


def test_r1_is_a_proper_rotation() -> None:
    R1 = he_mod.load_rectification_R()
    assert np.allclose(R1 @ R1.T, np.eye(3), atol=1e-9)
    assert abs(float(np.linalg.det(R1)) - 1.0) < 1e-9
    angle = he_mod.rectification_angle_deg(R1)
    print(f"    R1 = {angle:.4f} deg")
    assert 1.0 < angle < 1.5, angle


def test_default_is_the_stored_fitted_pose() -> None:
    he = he_mod.load_hand_eye()
    assert he["rectified"] is False
    assert he["frame"] == "left_camera_raw"
    assert np.allclose(he["T_base_cam"], _raw_T())
    assert np.allclose(he["rectification_R"], np.eye(3))

    from pipeline.obstacles import load_T_body_cam

    assert np.allclose(load_T_body_cam(None), _raw_T())


def test_opt_in_composes_rectification() -> None:
    he = he_mod.load_hand_eye(rectified=True)
    T_raw = _raw_T()
    R1 = he_mod.load_rectification_R()

    assert he["frame"] == "rectified_left"
    assert np.allclose(he["T_base_cam_raw"], T_raw)
    assert np.allclose(he["T_base_cam"][:3, :3], T_raw[:3, :3] @ R1.T)
    # R1 rotates about the camera origin: the mount point itself cannot move.
    assert np.allclose(he["T_base_cam"][:3, 3], T_raw[:3, 3], atol=1e-12)
    R = he["T_base_cam"][:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_run_params_drive_the_composition() -> None:
    """A run's params.json carries the R1 that produced its depth map."""
    identity = {"R1": np.eye(3).tolist()}
    assert np.allclose(he_mod.load_hand_eye(params=identity, rectified=True)["T_base_cam"],
                       _raw_T())

    params = json.loads((RECORDED_RUN / "params.json").read_text())
    run = he_mod.load_hand_eye(params=params, rectified=True)["T_base_cam"]
    file = he_mod.load_hand_eye(rectified=True)["T_base_cam"]
    assert np.allclose(run, file, atol=1e-12)


def test_bad_r1_is_rejected() -> None:
    bad = {"R1": (2.0 * np.eye(3)).tolist()}
    try:
        he_mod.load_hand_eye(params=bad, rectified=True)
    except ValueError:
        return
    raise AssertionError("a non-rotation R1 must raise, not silently skew targets")


def _run_geometry():
    params = json.loads((RECORDED_RUN / "params.json").read_text())
    from pipeline import calib as calib_mod

    K = calib_mod.get_rectified_K(params)
    depth = np.load(RECORDED_RUN / "depth.npy").astype(np.float64)
    seg = np.load(RECORDED_RUN / "sam2" / "segmap.npy")
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    return params, K, depth, seg, u, v


def test_recorded_points_shift_by_the_lever_arm() -> None:
    """Composing R1 moves the recorded 20261127_190646 points by ~1 cm sideways."""
    if not (RECORDED_RUN / "depth.npy").is_file():
        print("    (no recorded run in this clone; skipping)")
        return

    params, K, depth, seg, u, v = _run_geometry()
    T_raw = he_mod.load_hand_eye(params=params)["T_base_cam"]
    T_rec = he_mod.load_hand_eye(params=params, rectified=True)["T_base_cam"]

    def centroid(T: np.ndarray, mask: np.ndarray) -> np.ndarray:
        z = depth[mask]
        P = np.stack([(u[mask] - K[0, 2]) / K[0, 0] * z,
                      (v[mask] - K[1, 2]) / K[1, 1] * z, z], axis=1)
        return (P @ T[:3, :3].T + T[:3, 3]).mean(axis=0)

    expected = {
        1: np.array([-0.91, 11.15, 2.13]),   # remote
        2: np.array([-0.60, 9.73, -1.67]),   # box
    }
    for lab, want in expected.items():
        mask = (seg == lab) & (depth > 0)
        assert mask.sum() > 500, f"segment {lab} missing from the recorded run"
        delta = (centroid(T_rec, mask) - centroid(T_raw, mask)) * 1000.0
        print(f"    seg {lab}: shift {np.round(delta, 2)} mm")
        assert np.allclose(delta, want, atol=TOL_MM), (delta, want)


def test_composing_r1_makes_the_desk_less_level() -> None:
    """The physical reason the stored pose is the default.

    A large plane fit over the capture is the desk. With the stored pose it is
    1.0 deg from body-level; with R1 composed it is 2.1 deg. A fitted extrinsic
    that lands known points within 3.5 mm cannot also be 1.24 deg out, so the
    stored pose already absorbs the rectification.
    """
    if not (RECORDED_RUN / "depth.npy").is_file():
        print("    (no recorded run in this clone; skipping)")
        return

    params, K, depth, seg, u, v = _run_geometry()
    valid = depth > 0
    P = np.stack([(u[valid] - K[0, 2]) / K[0, 0] * depth[valid],
                  (v[valid] - K[1, 2]) / K[1, 1] * depth[valid], depth[valid]], axis=1)

    rng = np.random.default_rng(3)

    def desk_tilt(T: np.ndarray) -> tuple[np.ndarray, float]:
        X = P @ T[:3, :3].T + T[:3, 3]
        best, best_n = None, -1
        for _ in range(300):
            p = X[rng.choice(len(X), 3, replace=False)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            nn = float(np.linalg.norm(n))
            if nn < 1e-9:
                continue
            n /= nn
            d0 = -float(n @ p[0])
            count = int((np.abs(X @ n + d0) < 0.004).sum())
            if count > best_n:
                best, best_n = (n, d0), count
        n, d0 = best
        inl = np.abs(X @ n + d0) < 0.004
        A = np.c_[X[inl][:, 0], X[inl][:, 1], np.ones(int(inl.sum()))]
        coef, *_ = np.linalg.lstsq(A, X[inl][:, 2], rcond=None)
        tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
        return X[inl], tilt

    raw_pts, raw_tilt = desk_tilt(he_mod.load_hand_eye(params=params)["T_base_cam"])
    rec_pts, rec_tilt = desk_tilt(
        he_mod.load_hand_eye(params=params, rectified=True)["T_base_cam"])
    print(f"    desk tilt: stored {raw_tilt:.2f} deg, R1 composed {rec_tilt:.2f} deg")
    # both fits must find the same physical desk, not an object
    assert len(raw_pts) > 20000 and len(rec_pts) > 20000
    assert abs(raw_tilt - rec_tilt) > 0.5
    assert raw_tilt < rec_tilt, (raw_tilt, rec_tilt)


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
