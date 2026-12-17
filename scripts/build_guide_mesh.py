"""Rebuild the small offline teaching mesh from V1 collision surfaces.

Run after gen_kinematics_chain.py. Needs python3-vtk9 only for rebuilding.
Meshes derived from Enactic OpenArm (Apache-2.0) and the local head assembly.
Never use these decimated surfaces to check collisions or plan motion.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkFiltersCore import vtkQuadricDecimation
from vtkmodules.vtkIOGeometry import vtkSTLReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.droop import BIMANUAL_URDF, _origin  # noqa: E402


def simplify(path, budget):
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    if mesh.GetNumberOfCells() > budget:
        decimator = vtkQuadricDecimation()
        decimator.SetInputData(mesh)
        decimator.SetTargetReduction(1 - budget / mesh.GetNumberOfCells())
        decimator.VolumePreservationOn()
        decimator.Update()
        mesh = decimator.GetOutput()
    indices = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return vtk_to_numpy(mesh.GetPoints().GetData())[indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--description", type=Path, default=BIMANUAL_URDF.parents[3] /
                        "openarm_ros2/openarm_description")
    args = parser.parse_args()
    meshes = {}
    for link in ET.parse(BIMANUAL_URDF).findall("link"):
        name = link.get("name")
        solids = link.findall("collision")
        if name == "camera_head":
            solids = solids[:1]  # shell, hide the electronics inside
        elif name.startswith("openarm_") or name == "camera_faceplate":
            solids = solids[-1:]  # most detailed arm surface
        elif name != "camera_mount_stand":
            continue
        triangles = []
        for collision in solids:
            mesh = collision.find("geometry/mesh")
            part = mesh.get("filename").split("package://openarm_description/")[1]
            n = 80 if name.startswith("camera_mount") else 360 if "camera" in name else 196
            raw = simplify(args.description / part, n)
            scaled = raw * np.fromstring(mesh.get("scale"), sep=" ")
            T = _origin(collision.find("origin"))
            triangles.append(scaled @ T[:3, :3].T + T[:3, 3])
        if triangles:
            meshes[name] = np.vstack(triangles).astype(np.float32)
    np.savez_compressed(BIMANUAL_URDF.with_name("zero_guide.npz"), **meshes,
                        digest=hashlib.sha256(BIMANUAL_URDF.read_bytes()).hexdigest())
    print(len(meshes), "links,", sum(map(len, meshes.values())), "teaching triangles")


if __name__ == "__main__":
    main()
