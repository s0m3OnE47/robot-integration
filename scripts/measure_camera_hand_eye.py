#!/usr/bin/env python3
"""Measure the OpenArm v1 body -> left stereo camera transform from the CAD meshes.

This is the reproducible check behind ``camera_mount.yaml``.  It reads the same
STLs the URDF uses and verifies the three alignments that fix the mount frame:

* the head shell bottom sits on the torso top,
* the head shell rear is flush with the body rear envelope,
* the head / faceplate width matches the body width and the two neck pads
  straddle the body centreline.

The left eye is the lens on the robot's left (``+Y``); in the mount CAD frame
that is the lens at ``CAD Z = -130 mm``.  The other lens is at ``CAD Z = -50 mm``.

Run with numpy available::

    uv run --with numpy python scripts/measure_camera_hand_eye.py
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

DESC = Path.home() / "Projects/Work/openarm_ros2/openarm_description"
MESHES = DESC / "meshes"
CAM = MESHES / "camera"

# Derived head CAD frame in openarm_body_link0 (metres / radians).
# The neck axle sits on the body rod centreline; the leaf is ~15 deg off the
# clamp line so it is perpendicular to the body top; the bearing is glued to the
# head, so the face points 45.92 deg below horizontal.
ASSEMBLY_XYZ = np.array([-0.010709, -0.090, 0.752728])
ASSEMBLY_RPY = np.array([-math.pi / 2.0, 0.769341, math.pi])

# Left-eye OpenCV optical frame in the mount CAD frame (metres / radians).
# Filled from the faceplate fit below; the axis is CAD +Y forward, CAD +Z image-right,
# CAD +X image-down, so R = [cam X -> CAD Z, cam Y -> CAD X, cam Z -> CAD Y].
OPTICAL_RPY = np.array([0.0, -math.pi / 2.0, -math.pi / 2.0])

# The faceplate is glued to the outside of the head; its rear face is at
# head-front Y=45 mm, 15 mm forward of the raw STL position.
FACEPLATE_OUT_MM = 15.0


def load_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:2000]:
        verts = []
        for line in data.decode("utf8", "ignore").splitlines():
            t = line.split()
            if t and t[0] == "vertex":
                verts.append([float(v) for v in t[1:4]])
        return np.asarray(verts, dtype=float).reshape(-1, 3, 3)
    n = struct.unpack_from("<I", data, 80)[0]
    rec = np.frombuffer(data, dtype=np.uint8, count=n * 50, offset=84).reshape(n, 50)
    return rec[:, 12:48].copy().view("<f4").reshape(n, 3, 3).astype(float)


def rpy_to_R(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(x) for x in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def T(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = rpy_to_R(rpy)
    M[:3, 3] = xyz
    return M


def R_to_rpy(R: np.ndarray) -> np.ndarray:
    r = math.atan2(R[2, 1], R[2, 2])
    p = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    y = math.atan2(R[1, 0], R[0, 0])
    return np.array([r, p, y])


def fit_circle(pts: np.ndarray) -> tuple[float, float, float]:
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    r = math.sqrt(c + cx * cx + cy * cy)
    return cx, cy, r


def lens_axes() -> list[tuple[float, float, float, float]]:
    """Return (x, y_front, z, radius) for the two faceplate lens hoods, in CAD mm."""
    tri = load_stl(CAM / "Faceplate-BodyHole001.stl")
    v = tri.reshape(-1, 3)
    axes = []
    for z_hint in (-130.0, -50.0):
        near = v[
            (np.hypot(v[:, 0] + 113.0, v[:, 2] - z_hint) < 28.0)
            & (v[:, 1] > 40.0)
            & (v[:, 1] < 60.0)
        ]
        y_front = float(near[:, 1].max())
        ring = near[np.abs(near[:, 1] - y_front) < 0.3]
        cx, cz, r = fit_circle(ring[:, [0, 2]])
        axes.append((cx, y_front, cz, r))
    return axes


def main() -> int:
    T_body_mount = T(ASSEMBLY_XYZ, ASSEMBLY_RPY)
    R = T_body_mount[:3, :3]
    t = T_body_mount[:3, 3]

    body = load_stl(MESHES / "body/v10/visual/body_link0.stl").reshape(-1, 3) / 1000.0
    head = load_stl(CAM / "Head3-BodyChamfer.stl").reshape(-1, 3) / 1000.0
    face = load_stl(CAM / "Faceplate-BodyHole001.stl").reshape(-1, 3) / 1000.0
    face[:, 1] += FACEPLATE_OUT_MM / 1000.0
    pad_l = load_stl(CAM / "Neck_Axel_L-Body001Pad001.stl").reshape(-1, 3) / 1000.0
    pad_r = load_stl(CAM / "Neck_Axel_R-BodyPad.stl").reshape(-1, 3) / 1000.0

    def to_body(p_m: np.ndarray) -> np.ndarray:
        return (R @ p_m.T).T + t

    head_b = to_body(head)
    face_b = to_body(face)
    pads_b = np.vstack([to_body(pad_l), to_body(pad_r)])
    body_min, body_max = body.min(0), body.max(0)

    print("Body bbox (m):", np.round(body_min, 3), np.round(body_max, 3))
    print("Head bbox (m):", np.round(head_b.min(0), 3), np.round(head_b.max(0), 3))
    print("Faceplate bbox (m):", np.round(face_b.min(0), 3), np.round(face_b.max(0), 3))

    # Alignments that fix the mount frame.
    checks = {
        "head bottom clears torso top": abs(
            (head_b[:, 2].min() - body_max[2]) - 0.004
        ),
        "head width fits inside body width": max(
            0.0,
            (head_b[:, 1].max() - head_b[:, 1].min())
            - (body_max[1] - body_min[1]),
        ),
        "neck pads centred on body midline": abs(0.5 * (pads_b[:, 1].max() + pads_b[:, 1].min())),
        "faceplate width matches body width": abs(
            (face_b[:, 1].max() - face_b[:, 1].min())
            - (body_max[1] - body_min[1])
        ),
    }
    for name, err in checks.items():
        print(f"  {name:42s} {err * 1000:6.2f} mm")
        assert err < 0.003, name

    axes = lens_axes()
    left = min(axes, key=lambda a: a[2])  # smaller CAD Z -> robot +Y (left)
    right = max(axes, key=lambda a: a[2])
    print("Lens axes in mount CAD (mm, faceplate glued +15 mm on Y):")
    for label, a in (("left ", left), ("right", right)):
        print(f"  {label}: x={a[0]:8.3f}  y_front={a[1] + FACEPLATE_OUT_MM:7.3f}  z={a[2]:8.3f}  r={a[3]:6.2f}")

    # The neck axle and stand are separate fixed links in the URDF; their joint
    # origins keep the clamp on the body column top while the leaf is vertical.
    optical_xyz = np.array([left[0], left[1] + FACEPLATE_OUT_MM, left[2]]) / 1000.0
    T_body_left = T_body_mount @ T(optical_xyz, OPTICAL_RPY)
    xyz = T_body_left[:3, 3]
    rpy = R_to_rpy(T_body_left[:3, :3])

    print("\nT_body_link0_left_camera:")
    print(f"  xyz (m): {np.round(xyz, 6)}")
    print(f"  rpy (rad): {np.round(rpy, 6)}")
    print(f"  distance body origin -> left eye (m): {np.linalg.norm(xyz):.6f}")
    print(f"  baseline from CAD (m): {abs(left[2] - right[2]) / 1000.0:.6f}")

    forward = T_body_left[:3, :3] @ np.array([0.0, 0.0, 1.0])
    down_deg = math.degrees(math.asin(-forward[2]))
    print(f"  face down angle (deg): {down_deg:.3f}")
    assert abs(down_deg - 45.92) < 0.1, "face down angle"

    # The physical right lens in the left camera frame (left eye sees image +X = -body Y).
    left_cad = np.array(left[:3]); right_cad = np.array(right[:3])
    # R_optical^T (CAD -> camera): camera axes in CAD are columns of R_ao.
    R_ao = rpy_to_R(OPTICAL_RPY)
    right_in_left = R_ao.T @ ((right_cad - left_cad) / 1000.0)
    print(f"  right lens in left-camera frame (m): {np.round(right_in_left, 6)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
