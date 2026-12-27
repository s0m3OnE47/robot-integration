#!/usr/bin/env python3
"""Check visual guide examples against both arms and the static scene, offline.

Use a sourced ROS workspace with the matching V1 description, SRDF and MoveIt.
No hardware, camera or running ROS node is needed. Fixture-only endpoints
have no mounted path. This check covers every in-place example, not a fixture.
"""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipeline import zero_guide as guide  # noqa: E402
from pipeline.table_guard import StaticScene  # noqa: E402


def samples():
    for arm in ("left", "right"):
        rows = guide.steps(guide.load_model(arm))
        start = None
        for row in rows:
            if row.fixture:
                start = None
                continue
            origin = row.target if start is None else start
            # Some examples begin elsewhere. Check the way there too.
            points = [origin, *([] if row.start is None else [row.start]), row.target]
            poses = np.vstack([np.linspace(a, b, 1 + int(np.ceil(max(abs(b-a)) / guide.D)))
                               for a, b in zip(points, points[1:])])
            # The checker takes finger displacement in metres, while J8 guide
            # references use motor radians. Sweep the complete URDF jaw range.
            travels = np.linspace(0., .044, 45) if row.joint == 8 else (0., .022, .044)
            for q in poses:
                for travel in travels:
                    yield (arm, row.key, travel, *q)
            start = row.target


def main():
    from ament_index_python.packages import get_package_share_directory as share
    config = Path(share("openarm_bimanual_moveit_config")) / "config/openarm_v1.0"
    srdf = config / "openarm_bimanual.srdf"
    if not srdf.is_file():
        raise FileNotFoundError(srdf)
    root = ET.parse(guide.BIMANUAL_URDF)
    scene = StaticScene.load()
    if scene.frame != "openarm_body_link0":
        raise ValueError("Static boxes must be expressed in the robot body frame.")
    for mesh in root.iter("mesh"):
        package, rel = mesh.get("filename").removeprefix("package://").split("/", 1)
        path = Path(share(package)) / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        mesh.set("filename", path.as_uri())
    with TemporaryDirectory(prefix="zero-check-") as tmp:
        directory = Path(tmp)
        urdf = directory / "model.urdf"
        root.write(urdf, encoding="utf-8")
        cases = list(samples())
        stream = directory / "samples.txt"
        with stream.open("w") as out:
            print(len(root.findall("link[collision]")), len(root.findall("link/collision")),
                  len(scene.boxes), len(cases), file=out)
            for box in scene.boxes:
                print(*box.center, *box.size, file=out)
            for row in cases:
                print(*row, file=out)
        subprocess.run(["cmake", "-S", HERE/"zero_clearance", "-B", directory], check=True)
        subprocess.run(["cmake", "--build", directory], check=True)
        with stream.open() as f:
            return subprocess.run([directory/"guide_check", urdf, srdf], stdin=f).returncode


if __name__ == "__main__":
    sys.exit(main())
