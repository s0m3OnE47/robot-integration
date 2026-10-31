#!/usr/bin/env python3
"""Build a complete OpenArm v1 body with the stereo camera head + compliant neck.

Geometry is merged in ``openarm_body_link0`` coordinates (millimetres) and written
as coloured GLB / 3MF / STL so it can be opened in the CAD Viewer or a slicer.

The head is level and centred on the body top.  The compliant neck is rotated to
vertical about the neck-axle clamp; the head is counter-rotated at the top bearing
so the faceplate still looks along body +X.

Sources
-------
* ``openarm_description/meshes/body/v10/visual/body_link0.stl``
* four camera-head STLs from ``Camera-enclosure`` (shipped in ``meshes/camera``)
* five neck/stand meshes converted from ``Camera-enclosure/wip head model.FCStd``

Run with trimesh available, e.g.::

    uv run --with trimesh --with numpy --with scipy --with lxml \
      python scripts/build_openarm_body_complete.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DESC = Path.home() / "Projects/Work/openarm_ros2/openarm_description"
CAM = DESC / "meshes/camera"
BODY = DESC / "meshes/body/v10/visual/body_link0.stl"
OUT = ROOT / "outputs"

# Old head/stand CAD frame on the body (the pose before straightening the neck).
# Kept only to transform the stand and axles; the head/faceplate use HEAD_XYZ.
OLD_XYZ_MM = np.array([0.0, -90.0, 722.0])
ASSEMBLY_RPY = (math.pi / 2.0, math.pi / 2.0, 0.0)

# Neck straightening: rotate the stand about the neck-axle clamp until the
# clamp-to-top bearing line is vertical, then centre it on the body top.
NECK_PIVOT_MM = np.array([25.0, 0.0, 758.1])  # neck-axle centre
NECK_ROT = math.atan2(73.8, 56.7)
NECK_EXTRA_TILT = math.radians(14.67)
NECK_TOTAL_ROT = NECK_ROT + NECK_EXTRA_TILT
NECK_SHIFT_X_MM = -25.0
HEAD_TILT = math.radians(45.92)
# Bearing flat (head-side) face centre in its CAD frame, mm.
BEARING_FLAT_FACE_MM = np.array([-80.924, -51.568, -98.297])

# Left/right lens centres in the head CAD frame (faceplate already +15 mm out).
LEFT_LENS_MM = np.array([-113.0, 69.0, -130.0])
RIGHT_LENS_MM = np.array([-113.0, 71.0, -50.0])
MOUNT_ORIGIN_MM = np.array([0.0, 0.0, 0.0])


def rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def body_from_mount(xyz_mm: np.ndarray, rpy: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = xyz_mm
    return T


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rgba(colour: str) -> np.ndarray:
    return np.array(
        [int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16), 255],
        dtype=np.uint8,
    )


def load(path: Path, colour: str, name: str) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    mesh.visual.face_colors = np.tile(_rgba(colour), (len(mesh.faces), 1))
    mesh.metadata["name"] = name
    return mesh


def transformed(mesh: trimesh.Trimesh, T: np.ndarray) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.apply_transform(T)
    return mesh


def marker(
    centre_mm: np.ndarray,
    colour: str,
    name: str,
    radius: float = 4.0,
    length: float = 16.0,
) -> trimesh.Trimesh:
    # Local +Z, then rotate so the marker points along the mount +Y (camera forward).
    m = trimesh.creation.cylinder(radius=radius, height=length, sections=32)
    m.apply_translation([0, 0, length / 2.0])
    rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0])
    m.apply_transform(rot)
    m.apply_translation(centre_mm)
    m.visual.face_colors = np.tile(_rgba(colour), (len(m.faces), 1))
    m.metadata["name"] = name
    return m


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    T_old = body_from_mount(OLD_XYZ_MM, ASSEMBLY_RPY)

    def about_y(angle_mm: float, point_mm: np.ndarray) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = rotation_y(angle_mm)
        M[:3, 3] = point_mm - M[:3, :3] @ point_mm
        return M

    # Neck: rotate about the axle clamp until the neck leaf is perpendicular to
    # the body top; the extra ~15 deg is the leaf correction.
    T_stand_rot = about_y(NECK_TOTAL_ROT, NECK_PIVOT_MM)

    T_shift = np.eye(4)
    T_shift[:3, 3] = [NECK_SHIFT_X_MM, 0.0, 0.0]
    T_stand = T_shift @ T_stand_rot @ T_old
    T_axle = T_shift @ T_old

    # Neck assembly (round plate, outside, inside, spring, bearing) stays in its
    # original fitted, vertical pose.  The head is glued to the bearing's flat
    # face; solve its translation from that face, keeping HEAD_TILT.
    R_head = rotation_y(HEAD_TILT) @ T_old[:3, :3]
    bearing_face = (T_stand @ np.r_[BEARING_FLAT_FACE_MM, 1.0])[:3]
    T_head = np.eye(4)
    T_head[:3, :3] = R_head
    T_head[:3, 3] = bearing_face - R_head @ BEARING_FLAT_FACE_MM

    # Faceplate glued to the outside of the head (+15 mm on CAD Y).
    faceplate_T = T_head.copy()
    faceplate_T[:3, 3] += T_head[:3, :3] @ np.array([0.0, 15.0, 0.0])

    body = load(BODY, "#d9dde2", "openarm_body_link0")

    head_files = [
        ("Head3-BodyChamfer.stl", "#3a3f45", "camera_head", T_head),
        ("Faceplate-BodyHole001.stl", "#1c1f24", "camera_faceplate", faceplate_T),
    ]
    axle_files = [
        ("Neck_Axel_L-Body001Pad001.stl", "#e07a2f", "neck_axel_l", T_axle),
        ("Neck_Axel_R-BodyPad.stl", "#e07a2f", "neck_axel_r", T_axle),
    ]
    stand_files = [
        ("Neck_Round_plate.stl", "#4f8ef7", "neck_round_plate", T_stand),
        ("Neck_Outside_1x_1xM.stl", "#2fa8a0", "neck_outside", T_stand),
        ("Neck_Inside_1x1xM_stronger_spring.stl", "#7bc043", "neck_spring", T_stand),
        ("Neck_Inside_1x_1xM.stl", "#5aa02c", "neck_inside", T_stand),
        ("Neck_Bearing_1x_1xM.stl", "#b07cc6", "neck_bearing", T_stand),
    ]

    parts = [body]
    for filename, colour, name, part_T in head_files + axle_files + stand_files:
        path = CAM / filename
        if not path.is_file():
            raise SystemExit(f"missing mesh: {path}")
        parts.append(transformed(load(path, colour, name), part_T))

    def scene_of(items: list[trimesh.Trimesh]) -> trimesh.Scene:
        s = trimesh.Scene()
        for item in items:
            s.add_geometry(
                item,
                geom_name=item.metadata.get("name", "part"),
                node_name=item.metadata.get("name", "part"),
            )
        return s

    # Clean body: torso + head + vertical stand.
    scene = scene_of(parts)
    glb = OUT / "openarm_body_complete.glb"
    stl = OUT / "openarm_body_complete.stl"
    three_mf = OUT / "openarm_body_complete.3mf"
    scene.export(glb)
    trimesh.util.concatenate(parts).export(stl)
    try:
        scene.export(three_mf)
    except Exception as exc:  # 3MF needs an optional writer
        print(f"3MF skipped: {exc}", file=sys.stderr)

    # Eye + origin markers for the hand-eye review copy.
    left = transformed(marker(LEFT_LENS_MM, "#ff3b30", "left_camera_lens"), T_head)
    right = transformed(marker(RIGHT_LENS_MM, "#34c759", "right_camera_lens"), T_head)
    origin = transformed(
        marker(MOUNT_ORIGIN_MM, "#ffcc00", "camera_mount_origin", radius=6.0, length=20.0),
        T_head,
    )
    eyes = scene_of(parts + [left, right, origin])
    eyes_glb = OUT / "openarm_body_complete_with_eyes.glb"
    eyes.export(eyes_glb)

    print(f"wrote {glb}")
    print(f"wrote {stl}")
    if three_mf.is_file():
        print(f"wrote {three_mf}")
    print(f"wrote {eyes_glb}")

    left_body = T_head @ np.r_[LEFT_LENS_MM, 1.0]
    right_body = T_head @ np.r_[RIGHT_LENS_MM, 1.0]
    origin_body = T_head @ np.r_[MOUNT_ORIGIN_MM, 1.0]
    head_center = T_head @ np.r_[-117.5, -55.4, -90.0, 1.0]
    forward = T_head[:3, :3] @ np.array([0.0, 1.0, 0.0])
    print(f"camera_mount origin in body (m): {np.round(origin_body[:3] / 1000, 6)}")
    print(f"head shell centre in body (m): {np.round(head_center[:3] / 1000, 6)}")
    print(f"face forward (body): {np.round(forward, 4)}  down angle {math.degrees(math.asin(-forward[2])):.2f} deg")
    print(f"left lens  in body (m): {np.round(left_body[:3] / 1000, 6)}")
    print(f"right lens in body (m): {np.round(right_body[:3] / 1000, 6)}")
    print(f"baseline (m): {np.linalg.norm((right_body - left_body)[:3]) / 1000:.6f}")
    print(f"body origin -> left lens (m): {np.linalg.norm(left_body[:3]) / 1000:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
