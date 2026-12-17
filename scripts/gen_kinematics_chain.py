#!/usr/bin/env python3
"""Generate the collision self-filter chain from the URDF itself.

`pipeline/obstacles.py` used to carry a transcribed joint table. That table had
crept 9-11 mm away from the URDF at the TCP, which is enough to mask the wrong
volume: points on the real arm survived as phantom obstacles and points next to
it were discarded. Numbers copied by hand drift; this script removes the copying.

It renders the xacro, parses every joint of the body and both arms, measures each
link's visual mesh so the capsule radii come from geometry rather than guesses,
and writes:

    pipeline/calib/openarm_v10_chain.json    the chain the runtime loads
    tests/data/openarm_v10_bimanual.urdf     the rendered fixture (offline tests)

Run it after any change to openarm_description, on a machine with ROS 2 sourced:

    source /opt/ros/lyrical/setup.zsh
    source ~/Projects/Work/openarm_ros2/install/setup.zsh
    python3 scripts/gen_kinematics_chain.py

`tests/test_obstacles.py` fails if the committed JSON no longer matches a freshly
rendered URDF, so the drift cannot come back silently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XACRO = (
    Path.home()
    / "Projects/Work/openarm_ros2/openarm_description/assets/robot/openarm_v1.0/urdf/openarm_v10.urdf.xacro"
)
OUT_CHAIN = ROOT / "pipeline" / "calib" / "openarm_v10_chain.json"
OUT_FIXTURE = ROOT / "tests" / "data" / "openarm_v10_bimanual.urdf"
# Runtime copy used by pipeline.droop.BIMANUAL_URDF (right-arm model, guards, audits).
OUT_MODEL = ROOT / "pipeline" / "model" / "openarm_v10_bimanual.urdf"

# Which links are part of the swept volume the self-filter must reject. Both
# arms and the hands; the camera head and stand are handled as static boxes.
ARM_LINK_PAIRS = [
    ("openarm_left_link0", "openarm_left_link1"),
    ("openarm_left_link1", "openarm_left_link2"),
    ("openarm_left_link2", "openarm_left_link3"),
    ("openarm_left_link3", "openarm_left_link4"),
    ("openarm_left_link4", "openarm_left_link5"),
    ("openarm_left_link5", "openarm_left_link6"),
    ("openarm_left_link6", "openarm_left_link7"),
    ("openarm_left_link7", "openarm_left_hand"),
    ("openarm_left_hand", "openarm_left_hand_tcp"),
    ("openarm_right_link0", "openarm_right_link1"),
    ("openarm_right_link1", "openarm_right_link2"),
    ("openarm_right_link2", "openarm_right_link3"),
    ("openarm_right_link3", "openarm_right_link4"),
    ("openarm_right_link4", "openarm_right_link5"),
    ("openarm_right_link5", "openarm_right_link6"),
    ("openarm_right_link6", "openarm_right_link7"),
    ("openarm_right_link7", "openarm_right_hand"),
    ("openarm_right_hand", "openarm_right_hand_tcp"),
]

FIXED_EXTRA = 0.005     # on top of the mesh half-width


def render_xacro(path: Path, mappings: dict) -> str:
    import xacro

    return xacro.process_file(str(path), mappings=mappings).toxml()


def load_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:2000]:
        verts = []
        for line in data.decode("utf8", "ignore").splitlines():
            t = line.split()
            if t and t[0] == "vertex":
                verts.append([float(v) for v in t[1:4]])
        return np.asarray(verts, dtype=float).reshape(-1, 3)
    n = struct.unpack_from("<I", data, 80)[0]
    rec = np.frombuffer(data, dtype=np.uint8, count=n * 50, offset=84).reshape(n, 50)
    return rec[:, 12:48].copy().view("<f4").reshape(-1, 3).astype(float)


def load_dae(path: Path) -> np.ndarray:
    """Largest <float_array> in a COLLADA file, as xyz triples (positions)."""
    import re

    text = path.read_text(encoding="utf8", errors="ignore")
    best = []
    for m in re.finditer(r"<float_array[^>]*>(.*?)</float_array>", text, re.S):
        try:
            vals = np.fromstring(m.group(1), sep=" ")
        except Exception:       # noqa: BLE001
            continue
        if vals.size < 9 or vals.size % 3 != 0:
            continue
        # COLLADA alternates position and normal arrays; normals live in
        # [-1, 1] and the biggest array in these files is a normal array
        if float(np.abs(vals).max()) <= 1.05:
            continue
        if vals.size > len(best):
            best = vals
    return np.asarray(best, dtype=float).reshape(-1, 3) if len(best) else np.zeros((0, 3))


def load_mesh(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".dae":
        return load_dae(path)
    return load_stl(path)


def mesh_half_extent(mesh_uri: str, desc_root: Path) -> tuple:
    """Half-extents (m) of a link's visual mesh, in the link frame."""
    if not mesh_uri.startswith("package://"):
        return (0.0, 0.0, 0.0)
    rel = mesh_uri[len("package://"):]
    parts = rel.split("/", 1)
    path = desc_root / parts[1] if len(parts) > 1 else desc_root / rel
    if not path.is_file():
        return (0.0, 0.0, 0.0)
    try:
        v = load_mesh(path)
    except Exception:            # noqa: BLE001 - a mesh we cannot read is not fatal
        return (0.0, 0.0, 0.0)
    if v.size == 0:
        return (0.0, 0.0, 0.0)
    lo, hi = v.min(0), v.max(0)
    scale = 1e-3 if float(np.abs(v).max()) > 10.0 else 1.0    # mm meshes
    ext = tuple(float(x) * scale / 2.0 for x in (hi - lo))
    if not (0.005 <= max(ext) <= 0.20):
        return (0.0, 0.0, 0.0)   # implausible: treat as unreadable
    return ext


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xacro", type=Path, default=DEFAULT_XACRO)
    ap.add_argument("--urdf", type=Path, default=None, help="use an already-rendered URDF")
    ap.add_argument("--out", type=Path, default=OUT_CHAIN)
    ap.add_argument("--fixture", type=Path, default=OUT_FIXTURE)
    args = ap.parse_args(argv)

    if args.urdf:
        xml = Path(args.urdf).read_text()
        source = str(args.urdf)
    else:
        if not args.xacro.is_file():
            print(f"xacro not found: {args.xacro}", file=sys.stderr)
            return 2
        xml = render_xacro(args.xacro, {"bimanual": "true", "ros2_control": "false"})
        source = str(args.xacro)

    root = ET.fromstring(xml)
    joints = []
    links = {}
    for e in root:
        if e.tag.endswith("link"):
            vis = e.find("visual")
            mesh = ""
            if vis is not None:
                g = vis.find("geometry")
                m = g.find("mesh") if g is not None else None
                mesh = m.get("filename") if m is not None else ""
            links[e.get("name")] = mesh
        elif e.tag.endswith("joint"):
            o = e.find("origin")
            ax = e.find("axis")
            lim = e.find("limit")
            joints.append({
                "name": e.get("name"),
                "parent": e.find("parent").get("link"),
                "child": e.find("child").get("link"),
                "type": e.get("type"),
                "xyz": [float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()],
                "rpy": [float(v) for v in (o.get("rpy") if o is not None else "0 0 0").split()],
                "axis": [float(v) for v in (ax.get("xyz") if ax is not None else "0 0 1").split()],
                "lower": float(lim.get("lower", "nan")) if lim is not None else None,
                "upper": float(lim.get("upper", "nan")) if lim is not None else None,
            })

    desc_root = Path(
        str(args.xacro).split("/assets/")[0]
    ) if "/assets/" in str(source) else Path.home() / "Projects/Work/openarm_ros2/openarm_description"

    capsules = []
    for a, b in ARM_LINK_PAIRS:
        ha = mesh_half_extent(links.get(a, ""), desc_root)
        hb = mesh_half_extent(links.get(b, ""), desc_root)
        # The capsule spans from link a's origin to link b's origin, so it
        # represents link a's body: the radius comes from a's mesh only. Using
        # both ends made the wrist capsule inherit the gripper's 84 mm width and
        # balloon to 109 mm, which hid real clutter next to the hand.
        radius = max(ha[0], ha[1]) + FIXED_EXTRA
        if radius <= FIXED_EXTRA:
            radius = 0.05
        capsules.append({"a": a, "b": b, "radius": round(float(radius), 4),
                         "mesh_half_extents_a": [round(v, 4) for v in ha],
                         "mesh_half_extents_b": [round(v, 4) for v in hb]})

    # Plate-like links: a capsule around the hand would be a 168 mm sphere,
    # which over-filters the clutter the gripper is about to touch and
    # over-reports clearance. Model those as oriented boxes instead.
    # the fingers are separate links, so the hand mesh stops at the palm; the
    # box has to reach the TCP or the fingertips are unmodelled
    tcp_offset = {}
    for j in joints:
        if j["type"] == "fixed" and j["child"].endswith("_hand_tcp"):
            tcp_offset[j["parent"]] = float(j["xyz"][2])
    boxes = []
    for link in ("openarm_left_hand", "openarm_right_hand"):
        h = mesh_half_extent(links.get(link, ""), desc_root)
        if max(h) <= 0:
            continue
        perp = sorted([h[0], h[1]], reverse=True)
        if perp[0] / max(perp[1], 1e-6) < 1.5:
            continue                      # round enough for a capsule
        reach = abs(tcp_offset.get(link, 0.0))
        half_z = max(h[2], reach / 2.0) + FIXED_EXTRA
        boxes.append({"link": link,
                      "half_extents": [round(float(h[0] + FIXED_EXTRA), 4),
                                       round(float(h[1] + FIXED_EXTRA), 4),
                                       round(float(half_z), 4)],
                      "offset": [0.0, 0.0, round(reach / 2.0, 4)]})

    payload = {
        "source": source,
        "expanded_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "source_sha256": hashlib.sha256(
            Path(source).read_bytes() if Path(source).is_file() else xml.encode()
        ).hexdigest(),
        "generated_by": "scripts/gen_kinematics_chain.py",
        "mappings": {"bimanual": "true", "ros2_control": "false"},
        "frame": "openarm_body_link0",
        "joints": joints,
        "arm_link_pairs": ARM_LINK_PAIRS,
        "capsules": capsules,
        "self_filter_boxes": boxes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    args.fixture.parent.mkdir(parents=True, exist_ok=True)
    args.fixture.write_text(xml)
    OUT_MODEL.write_text(xml)
    print(f"wrote {args.out} ({len(joints)} joints, {len(capsules)} capsules, "
          f"{len(boxes)} boxes)")
    print(f"wrote {args.fixture} ({len(xml)} bytes)")
    for c in capsules[:4]:
        print(f"  {c['a']:>20s} -> {c['b']:<20s} r={c['radius']*1000:5.1f} mm  "
              f"mesh half-extents {c['mesh_half_extents_a']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
