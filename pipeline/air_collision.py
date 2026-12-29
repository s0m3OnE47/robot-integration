"""Local MoveIt mesh checks. No node, action, controller or ROS graph."""
from __future__ import annotations

import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .air_visibility import mesh_path
from .droop import BIMANUAL_URDF
from .table_guard import GuardError


def packages(workspace=None, installed=False):
    """Where a robot description package lives: the installed one the robot runs from, or a source workspace."""
    def find(name):
        if installed:
            from ament_index_python.packages import get_package_share_directory
            return Path(get_package_share_directory(name))
        return workspace / name
    return find


def run_checker(command, text, stopped, timeout_s=90.):
    """Run the checker and end it on Stop. It also ends by itself when this program is killed, as Studio's Stop does."""
    # The input goes through a file, not a pipe: Python 3.10 drops the rest of a large input when communicate() is asked
    # again after a timeout, and no version takes the text a second time.
    with tempfile.TemporaryFile("w+") as source:
        source.write(text)
        source.seek(0)
        process = subprocess.Popen(["setpriv", "--pdeathsig", "KILL", *map(str, command)], text=True, stdin=source,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            if stopped():
                raise GuardError("Stopped")
            if time.monotonic() > deadline:
                raise GuardError("The two-arm collision check took too long")
            try:
                out, err = process.communicate(timeout=.1)
                return process.returncode, out, err
            except subprocess.TimeoutExpired:
                pass
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def paired(scene, rows, *, workspace: Path, checker: Path, installed=False, stopped=lambda: False):
    model = ET.parse(BIMANUAL_URDF)
    package = packages(workspace, installed)
    srdf = package("openarm_bimanual_moveit_config") / "config/openarm_v1.0/openarm_bimanual.srdf"
    for mesh in model.iter("mesh"):
        mesh.set("filename", mesh_path(mesh.get("filename"), package).resolve().as_uri())
    items = [f'{len(model.findall("link[collision]"))} {len(model.findall("link/collision"))} '
             f'{len(scene.boxes)} {len(rows)}']
    items.extend(" ".join(map(str, [*b.center, *b.size])) for b in scene.boxes)
    items.extend(" ".join(map(str, [name, aj, *a, bj, *b])) for name, aj, a, bj, b in rows)
    with tempfile.TemporaryDirectory(prefix="air-check-") as tmp:
        urdf = Path(tmp) / "model.urdf"
        model.write(urdf, encoding="utf-8")
        code, out, err = run_checker([checker, urdf, srdf, "--paired"], "\n".join(items)+"\n", stopped)
    if code or f"{len(rows)} model poses checked, 0 failures." not in out.splitlines():
        raise GuardError("MoveIt refused the paired path. " + err[-500:])
    return len(rows)
