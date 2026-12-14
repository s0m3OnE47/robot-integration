#!/usr/bin/env python3
"""Camera-frame report for one recorded run: stored hand-eye vs R1 composed.

Read-only. Answers the question "is this capture consistent with the stored
hand-eye pose or with the bare URDF mount plus rectification?" using the desk
plane and the labelled segments.

    python3 scripts/camera_frame_report.py --run-dir outputs/grasp_runs/20261127_190646

The desk is the largest plane in the capture and should be level in
openarm_body_link0. Composing ``R1`` tilts it further (1.0 -> 2.1 deg on the
reference capture), which is why the stored pose stays the default. See
docs/CAMERA_FRAME_RECTIFICATION.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import calib as calib_mod  # noqa: E402
from pipeline.hand_eye import (  # noqa: E402
    load_hand_eye,
    load_rectification_R,
    rectification_angle_deg,
)


def backproject(depth: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    P = np.stack([(u - K[0, 2]) / K[0, 0] * z,
                  (v - K[1, 2]) / K[1, 1] * z, z], axis=1)
    return P @ T[:3, :3].T + T[:3, 3], (v, u)


def desk_fit(X: np.ndarray, seed: int = 3) -> dict:
    """Largest plane (the desk), fitted as z = ax + by + c, inlier residual."""
    rng = np.random.default_rng(seed)
    best, best_count = None, -1
    for _ in range(300):
        p = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = float(np.linalg.norm(n))
        if norm < 1e-9:
            continue
        n /= norm
        d0 = -float(n @ p[0])
        count = int((np.abs(X @ n + d0) < 0.004).sum())
        if count > best_count:
            best, best_count = (n, d0), count
    n, d0 = best
    inl = np.abs(X @ n + d0) < 0.004
    A = np.c_[X[inl][:, 0], X[inl][:, 1], np.ones(int(inl.sum()))]
    coef, *_ = np.linalg.lstsq(A, X[inl][:, 2], rcond=None)
    res = X[inl][:, 2] - A @ coef
    return {
        "points": int(inl.sum()),
        "tilt_deg": float(np.degrees(np.arctan(np.hypot(coef[0], coef[1])))),
        "z_at_origin_mm": float(coef[2] * 1000.0),
        "residual_std_mm": float(res.std() * 1000.0),
        "extent_m": (float(np.ptp(X[inl][:, 0])), float(np.ptp(X[inl][:, 1]))),
    }


def segment_centroids(depth, seg, K, T) -> dict:
    out = {}
    for lab in sorted(int(x) for x in np.unique(seg) if x > 0):
        m = (seg == lab) & (depth > 0)
        if m.sum() < 80:
            continue
        v, u = np.nonzero(m)
        z = depth[v, u]
        P = np.stack([(u - K[0, 2]) / K[0, 0] * z,
                      (v - K[1, 2]) / K[1, 1] * z, z], axis=1)
        out[lab] = (P @ T[:3, :3].T + T[:3, 3]).mean(axis=0)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args(argv)

    run = args.run_dir
    params = json.loads((run / "params.json").read_text())
    K = calib_mod.get_rectified_K(params)
    depth = np.load(run / "depth.npy").astype(np.float64)
    seg = np.load(run / "sam2" / "segmap.npy")
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").is_file() else {}
    labels = meta.get("labels", [])

    stored = load_hand_eye(params=params)
    composed = load_hand_eye(params=params, rectified=True)
    angle = rectification_angle_deg(load_rectification_R(params=params))
    lever = 2.0 * np.sin(np.radians(angle) / 2.0) * 0.7 * 1000.0

    print(f"run: {run}")
    print(f"R1 angle: {angle:.4f} deg  ({lever:.1f} mm lever arm at 0.7 m)")
    print(f"stored xyz (m):   {np.round(stored['T_base_cam'][:3, 3], 5)}")
    print(f"composed xyz (m): {np.round(composed['T_base_cam'][:3, 3], 5)}  (unchanged: R1 rotates about the lens)")

    X_stored, _ = backproject(depth, K, stored["T_base_cam"])
    X_comp, _ = backproject(depth, K, composed["T_base_cam"])

    print("\ndesk plane (largest plane in the capture; level = 0 deg tilt)")
    for name, X in (("stored", X_stored), ("R1 composed", X_comp)):
        d = desk_fit(X)
        print(f"  {name:12s} tilt {d['tilt_deg']:5.2f} deg  z@origin {d['z_at_origin_mm']:7.1f} mm  "
              f"resid {d['residual_std_mm']:4.2f} mm  inliers {d['points']:6d}  "
              f"extent {d['extent_m'][0]:.2f} x {d['extent_m'][1]:.2f} m")

    c_stored = segment_centroids(depth, seg, K, stored["T_base_cam"])
    c_comp = segment_centroids(depth, seg, K, composed["T_base_cam"])
    if c_stored:
        print("\nlabelled segments: stored centroid, and the move from composing R1")
        for i, lab in enumerate(c_stored):
            name = labels[i] if i < len(labels) else f"seg{lab}"
            delta = (c_comp[lab] - c_stored[lab]) * 1000.0
            print(f"  {name:18s} {np.round(c_stored[lab] * 1000, 1)} mm   "
                  f"move {np.round(delta, 2)} mm")

    print("\nverdict: the closer the desk tilt is to 0, the better that convention fits "
          "the physical scene. Confirm with fiducials at known body-frame coordinates "
          "before changing anything live.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
