"""Local MoveIt mesh checks. No node, action, controller or ROS graph."""
from __future__ import annotations

import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from .droop import BIMANUAL_URDF
from .table_guard import GuardError


def paired(scene, rows, *, workspace: Path, checker: Path, installed=False):
    model = ET.parse(BIMANUAL_URDF)
    def package(name):
        if installed:
            from ament_index_python.packages import get_package_share_directory
            return Path(get_package_share_directory(name))
        return workspace / name
    srdf = package("openarm_bimanual_moveit_config") / "config/openarm_v1.0/openarm_bimanual.srdf"
    for mesh in model.iter("mesh"):
        name, relative = mesh.get("filename").removeprefix("package://").split("/", 1)
        path = package(name) / relative
        if not path.is_file():
            raise GuardError(f"Missing mesh {path.name}")
        mesh.set("filename", path.resolve().as_uri())
    items = [f'{len(model.findall("link[collision]"))} {len(model.findall("link/collision"))} '
             f'{len(scene.boxes)} {len(rows)}']
    items.extend(" ".join(map(str, [*b.center, *b.size])) for b in scene.boxes)
    items.extend(" ".join(map(str, [name, aj, *a, bj, *b])) for name, aj, a, bj, b in rows)
    with tempfile.TemporaryDirectory(prefix="air-check-") as tmp:
        urdf = Path(tmp) / "model.urdf"
        model.write(urdf, encoding="utf-8")
        result = subprocess.run([checker, urdf, srdf, "--paired"], text=True, capture_output=True,
                                input="\n".join(items)+"\n", timeout=90)
    if result.returncode or f"{len(rows)} model poses checked, 0 failures." not in result.stdout.splitlines():
        raise GuardError("MoveIt refused the paired path. " + result.stderr[-500:])
    return len(rows)
