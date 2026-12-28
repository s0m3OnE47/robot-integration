"""Rebuild the offline high-detail guide mesh from the V1 visual surfaces.

Run after gen_kinematics_chain.py. Needs python3-vtk9 only for rebuilding.
The guide keeps a moderately decimated visual mesh so shading is smooth and
the head, neck, lenses, Jetson and finger details remain recognisable.
Never use these display surfaces to check collisions or plan motion.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals, vtkQuadricDecimation
from vtkmodules.vtkIOGeometry import vtkSTLReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.droop import _origin  # noqa: E402
from pipeline.hand_correction import NOMINAL_URDF  # noqa: E402

# Triangles kept per link after decimation. The arm links are sampled densely
# enough that the curved shells read as CAD surfaces, not faceted blocks.
BUDGETS = {
    **{f"openarm_{side}_link{i}": 4000 for side in ("left", "right") for i in range(8)},
    **{f"openarm_{side}_{part}": n for side in ("left", "right")
       for part, n in (("hand", 2400), ("left_finger", 1800), ("right_finger", 1800))},
    "openarm_body_link0": 3500,
    "camera_head": 5000,
    "camera_faceplate": 7500,
    "camera_mount_stand": 2200,
}
DEFAULT_BUDGET = 4000


def _collada_ns(root):
    if root.tag.startswith("{"):
        return root.tag.split("}")[0].strip("{")
    return None


def _q(ns, tag, default="http://www.collada.org/2005/11/COLLADASchema"):
    return f"{{{ns or default}}}{tag}"


def _node_matrix(node, q):
    """COLLADA node transform, matrix is row-major as exported by Blender."""
    T = np.eye(4)
    for child in node:
        if child.tag == q("matrix"):
            vals = np.fromstring(child.text or "", sep=" ", dtype=float)
            if vals.size == 16:
                T = T @ vals.reshape(4, 4)
        elif child.tag == q("translate"):
            vals = np.fromstring(child.text or "", sep=" ", dtype=float)
            if vals.size == 3:
                A = np.eye(4)
                A[:3, 3] = vals
                T = T @ A
        elif child.tag == q("scale"):
            vals = np.fromstring(child.text or "", sep=" ", dtype=float)
            if vals.size == 3:
                T = T @ np.diag([*vals, 1.0])
        elif child.tag == q("rotate"):
            vals = np.fromstring(child.text or "", sep=" ", dtype=float)
            if vals.size == 4:
                axis = vals[:3]
                norm = np.linalg.norm(axis)
                if norm > 1e-12:
                    x, y, z = axis / norm
                    c, s = np.cos(np.radians(vals[3])), np.sin(np.radians(vals[3]))
                    C = 1 - c
                    R = np.array([[c+x*x*C, x*y*C-z*s, x*z*C+y*s],
                                  [y*x*C+z*s, c+y*y*C, y*z*C-x*s],
                                  [z*x*C-y*s, z*y*C+x*s, c+z*z*C]])
                    A = np.eye(4)
                    A[:3, :3] = R
                    T = T @ A
    return T


def _parse_dae(path):
    """Return (triangles_mm, rgb_u8) pieces, preserving per-material colours."""
    cache = _parse_dae.cache
    if path in cache:
        return cache[path]
    root = ET.parse(path).getroot()
    ns = _collada_ns(root)
    q = lambda tag: _q(ns, tag)

    effect_colour = {}
    for effect in root.findall(f".//{q('library_effects')}/{q('effect')}"):
        colour = None
        for tag in ("diffuse", "emission", "ambient"):
            node = effect.find(f".//{q(tag)}")
            if node is not None:
                text = node.find(q("color"))
                if text is not None and text.text:
                    vals = [float(x) for x in text.text.split()[:3]]
                    colour = np.clip(vals, 0, 1)
                    break
        # Glass and other translucent parts still get a readable solid colour.
        effect_colour[effect.get("id")] = (colour if colour is not None
                                           else np.array([0.55, 0.62, 0.68]))
    materials = {}
    for mat in root.findall(f".//{q('library_materials')}/{q('material')}"):
        inst = mat.find(q("instance_effect"))
        target = inst.get("url").lstrip("#") if inst is not None else None
        rgb = effect_colour.get(target, np.array([0.55, 0.62, 0.68]))
        materials[mat.get("id")] = rgb

    geometries = {}
    for geom in root.findall(f".//{q('library_geometries')}/{q('geometry')}"):
        mesh = geom.find(q("mesh"))
        if mesh is None:
            continue
        sources = {}
        for src in mesh.findall(q("source")):
            arr = src.find(q("float_array"))
            if arr is None or not arr.text:
                continue
            data = np.fromstring(arr.text, sep=" ", dtype=np.float64)
            stride = 3
            acc = src.find(f"{q('technique_common')}/{q('accessor')}")
            if acc is not None and acc.get("stride"):
                stride = int(acc.get("stride"))
            if stride < 1 or data.size % stride:
                continue
            data = data.reshape(-1, stride)
            sources[src.get("id")] = data[:, :3] if stride >= 3 else data
        vertices = {}
        for vert in mesh.findall(q("vertices")):
            for inp in vert.findall(q("input")):
                if inp.get("semantic") == "POSITION":
                    vertices[vert.get("id")] = sources.get(inp.get("source").lstrip("#"))
        triangles = []
        for tri in mesh.findall(q("triangles")):
            p_node = tri.find(q("p"))
            if p_node is None or not p_node.text:
                continue
            inputs = [(i.get("semantic"), i.get("source", "").lstrip("#"),
                       int(i.get("offset", "0")), int(i.get("set", "0")))
                      for i in tri.findall(q("input"))]
            if not inputs:
                continue
            stride = max(item[2] for item in inputs) + 1
            raw = np.fromstring(p_node.text, sep=" ", dtype=np.int64)
            if stride < 1 or raw.size % (3*stride):
                continue
            p = raw.reshape(-1, 3, stride)
            pos = next((item for item in inputs if item[0] == "VERTEX"), None)
            if pos is None:
                pos = next((item for item in inputs if item[0] == "POSITION"), None)
            if pos is None:
                continue
            source = vertices.get(pos[1]) if pos[0] == "VERTEX" else sources.get(pos[1])
            if source is None:
                continue
            idx = p[:, :, pos[2]]
            if idx.min() < 0 or idx.max() >= len(source):
                continue
            triangles.append((source[idx], tri.get("material")))
        geometries[geom.get("id")] = triangles

    # Group triangle lists by resolved material so each material piece can be
    # decimated and coloured independently.
    groups = defaultdict(list)

    def material_colour(symbol, bindings):
        target = bindings.get(symbol)
        if target:
            target = target.lstrip("#")
            if target in materials:
                return materials[target]
        if symbol in materials:
            return materials[symbol]
        for key in (symbol, f"{symbol}-material"):
            if key in materials:
                return materials[key]
        return np.array([0.55, 0.62, 0.68])

    def walk(node, parent, bindings):
        local = _node_matrix(node, q)
        world = parent @ local
        node_bind = dict(bindings)
        for inst in node.findall(f"{q('bind_material')}//{q('instance_material')}"):
            symbol, target = inst.get("symbol"), inst.get("target")
            if symbol and target:
                node_bind[symbol] = target
        for inst in node.findall(q("instance_geometry")):
            gid = inst.get("url", "").lstrip("#")
            inst_bind = dict(node_bind)
            for mat in inst.findall(f"{q('bind_material')}//{q('instance_material')}"):
                symbol, target = mat.get("symbol"), mat.get("target")
                if symbol and target:
                    inst_bind[symbol] = target
            for raw_tris, symbol in geometries.get(gid, ()):
                # DAE coordinates are millimetres; URDF applies the 0.001 scale.
                pts = raw_tris.reshape(-1, 3)
                if not np.allclose(world, np.eye(4)):
                    pts = pts @ world[:3, :3].T + world[:3, 3]
                groups[(symbol, gid)].append((pts.reshape(-1, 3, 3),
                                              material_colour(symbol, inst_bind)))
        for child in node.findall(q("node")):
            walk(child, world, node_bind)

    scene = root.find(f".//{q('library_visual_scenes')}/{q('visual_scene')}")
    if scene is not None:
        for node in scene.findall(q("node")):
            walk(node, np.eye(4), {})
    pieces = []
    for entries in groups.values():
        # Merge triangle chunks sharing a material/geometry into one solid.
        tris = np.vstack([e[0] for e in entries])
        colour = entries[0][1]
        pieces.append((tris, colour))
    _parse_dae.cache[path] = pieces
    return pieces

_parse_dae.cache = {}


def _stl_pieces(path):
    reader = vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    points = vtk_to_numpy(mesh.GetPoints().GetData())
    ids = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return [(points[ids].copy(), None)]


def _decimate(triangles, budget):
    """Decimate one material piece and return clean shared-vertex geometry."""
    pd = vtkPolyData()
    # Compact shared vertices first so quadric decimation welds edges.
    flat = triangles.reshape(-1, 3)
    unique, inverse = np.unique(np.round(flat, 6), axis=0, return_inverse=True)
    polys = inverse.reshape(-1, 3).astype(np.int64)
    pts_np = np.ascontiguousarray(unique, dtype=np.float32)
    vtk_pts = vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(pts_np, deep=True))
    pd.SetPoints(vtk_pts)
    cells = vtkCellArray()
    offsets = np.arange(0, 3 * len(polys) + 1, 3, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(polys.ravel(), dtype=np.int64),
                                          deep=True))
    pd.SetPolys(cells)
    if vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).size != polys.size:
        raise ValueError("Could not build display triangles.")

    if budget and pd.GetNumberOfCells() > budget:
        decimator = vtkQuadricDecimation()
        decimator.SetInputData(pd)
        decimator.SetTargetReduction(max(0., 1.0 - budget / pd.GetNumberOfCells()))
        decimator.VolumePreservationOn()
        decimator.Update()
        if decimator.GetOutput().GetNumberOfCells():
            pd = decimator.GetOutput()

    normals = vtkPolyDataNormals()
    normals.SetInputData(pd)
    normals.SetFeatureAngle(38.0)
    normals.SplittingOn()
    normals.ConsistencyOff()
    normals.AutoOrientNormalsOff()
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.Update()
    out = normals.GetOutput()
    return out


def _merge_pieces(pieces, budget):
    """Decimate pieces to their share of budget, combine and smooth normals."""
    total = sum(len(piece[0]) for piece in pieces)
    if not total:
        return None
    merged_parts = []
    for piece in pieces:
        triangles, colour = piece[0], piece[1]
        share = max(80, int(round(budget * len(triangles) / total))) if len(pieces) > 1 else budget
        share = min(share, len(triangles))
        out = _decimate(triangles, share)
        pts = vtk_to_numpy(out.GetPoints().GetData()).astype(np.float32)
        conn = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        nrm = vtk_to_numpy(out.GetPointData().GetNormals()).astype(np.float32)
        rgb = np.asarray(colour if colour is not None else [0.68, 0.73, 0.78])
        rgb_u8 = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
        merged_parts.append((pts, conn, nrm, rgb_u8))
    all_pts, all_conn, all_nrm, all_col = [], [], [], []
    offset = 0
    for pts, conn, nrm, rgb in merged_parts:
        all_pts.append(pts)
        all_conn.append(conn + offset)
        all_nrm.append(nrm)
        all_col.append(np.tile(rgb, (len(conn), 1)))
        offset += len(pts)
    pts = np.vstack(all_pts)
    conn = np.vstack(all_conn).astype(np.int32)
    nrm = np.vstack(all_nrm)
    col = np.vstack(all_col).astype(np.uint8)
    return pts, conn, nrm, col


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--description", type=Path, default=NOMINAL_URDF.parents[3] /
                        "openarm_ros2/openarm_description")
    args = parser.parse_args()
    meshes = {}
    summary = []
    for link in ET.parse(NOMINAL_URDF).findall("link"):
        name = link.get("name")
        pieces = []
        for visual_index, visual in enumerate(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            filename = mesh.get("filename", "")
            marker = "package://openarm_description/"
            if marker not in filename:
                continue
            part = filename.split(marker, 1)[1]
            path = args.description / part
            if not path.is_file():
                print(f"warning: missing visual mesh {path}", file=sys.stderr)
                continue
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            if scale.size != 3:
                scale = np.ones(3)
            T = _origin(visual.find("origin"))
            colour = None
            mat = visual.find("material")
            if mat is not None:
                c = mat.find("color")
                if c is not None:
                    text = c.get("rgba") or c.text or ""
                    vals = np.fromstring(text, sep=" ")
                    if vals.size >= 3:
                        colour = np.clip(vals[:3], 0, 1)
            if path.suffix.lower() == ".dae":
                raw_pieces = _parse_dae(path)
            elif path.suffix.lower() == ".stl":
                raw_pieces = _stl_pieces(path)
            else:
                raw_pieces = []
            for raw_tris, piece_colour in raw_pieces:
                pts = raw_tris * scale
                pts = pts @ T[:3, :3].T + T[:3, 3]
                pieces.append((pts, piece_colour if piece_colour is not None else colour,
                               (visual_index, path.name)))
        if not pieces:
            continue
        budget = BUDGETS.get(name, DEFAULT_BUDGET)
        if name in ("camera_head", "camera_faceplate"):
            # These links layer several distinct CAD solids: keep a separate
            # budget for the shell, electronics or each lens so fine parts do
            # not vanish into the larger shell mesh.
            caps = {
                "camera_head": {"Head3-BodyChamfer.stl": 5500,
                                "Jetson_Orin_Nano_Super.dae": 2800},
                "camera_faceplate": {"Faceplate.dae": 3800,
                                     "stereo_lens.dae": 2600},
            }[name]
            groups = defaultdict(list)
            for piece in pieces:
                visual_index, filename = piece[2]
                key = (filename, visual_index if filename == "stereo_lens.dae" else -1)
                groups[key].append(piece)
            combined = []
            for (filename, _), group in groups.items():
                merged = _merge_pieces(group, caps.get(filename, budget))
                if merged:
                    combined.append(merged)
            if combined:
                offset = 0
                pts, conn, nrm, col = [], [], [], []
                for p, c, n, rgb in combined:
                    pts.append(p); conn.append(c + offset); nrm.append(n); col.append(rgb)
                    offset += len(p)
                merged = np.vstack(pts), np.vstack(conn), np.vstack(nrm), np.vstack(col)
            else:
                merged = None
        else:
            merged = _merge_pieces(pieces, budget)
        if merged is None:
            continue
        pts, conn, nrm, col = merged
        meshes[name] = (pts.astype(np.float32), conn.astype(np.int32),
                        nrm.astype(np.float32), col.astype(np.uint8))
        summary.append((name, len(conn)))

    payload = {"digest": hashlib.sha256(NOMINAL_URDF.read_bytes()).hexdigest()}
    for name, (pts, conn, nrm, col) in meshes.items():
        payload[f"{name}__points"] = pts
        payload[f"{name}__polys"] = conn
        payload[f"{name}__normals"] = nrm
        payload[f"{name}__colors"] = col
    target = NOMINAL_URDF.with_name("zero_guide.npz")
    np.savez_compressed(target, **payload)
    total = sum(n for _, n in summary)
    print(f"{len(meshes)} links, {total} display triangles, {target.stat().st_size / 1e6:.1f} MB")
    for name, n in summary:
        print(f"  {name:28s} {n:6d}")


if __name__ == "__main__":
    main()
