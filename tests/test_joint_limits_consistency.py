#!/usr/bin/env python3
"""One measured joint-limit set must reach every consumer.

The left arm's stops were measured on 2026-11-04 (outputs/joint_audit/
20261104_230619). Before this test existed the numbers disagreed:

* MoveIt had no position limits, so it used the URDF's 80 deg on the left
  shoulder against a measured +70.3 deg stop;
* the SRDF ``home`` pose held the left elbow at 0 rad, 0.56 deg past its
  measured near stop (+0.0097 rad);
* the launcher's ``execute_pick`` path sent trajectories without the guard the
  cuRobo path applies.

Now ``config/static_scene.yaml`` holds the table, ``scripts/sync_joint_limits.py``
copies it to MoveIt, and ``execute_pick`` checks every trajectory. This test
fails if any copy drifts or if a home pose sits outside the table.

    python3 tests/test_joint_limits_consistency.py
    python3 -m pytest tests/test_joint_limits_consistency.py -q
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import table_guard as tg  # noqa: E402
from scripts import sync_joint_limits as sync  # noqa: E402

SCENE = ROOT / "config" / "static_scene.yaml"
MOV = (Path.home() / "Projects/Work/openarm_ros2" / "openarm_bimanual_moveit_config"
       / "config" / "openarm_v1.0")
SRDF = MOV / "openarm_bimanual.srdf"
MOVEIT_LIMITS = MOV / "joint_limits.yaml"
AUDIT = ROOT / "outputs" / "joint_audit" / "20261104_230619" / "report_left.json"
MARGIN_RAD = 0.027         # least margin any bound keeps (1.55 deg; J1 is 1.57 by design)


def _scene() -> dict:
    return sync.scene_limits(SCENE)


def _moveit() -> dict:
    raw = yaml.safe_load(MOVEIT_LIMITS.read_text())["joint_limits"]
    return {k: (v.get("min_position"), v.get("max_position")) for k, v in raw.items()}


def _guard() -> tg.StaticScene:
    return tg.StaticScene.from_dict(yaml.safe_load(SCENE.read_text()))


def test_moveit_file_matches_the_table() -> None:
    assert sync.main(["--check"]) == 0, "run scripts/sync_joint_limits.py"


def test_every_consumer_reads_the_same_table() -> None:
    table = _scene()
    moveit = _moveit()
    guard = _guard().joint_limits
    assert set(table) == set(guard)
    for name, (lo, hi) in table.items():
        assert guard[name] == (lo, hi), name
        mlo, mhi = moveit.get(name, (None, None))
        if lo is not None and name in sync.MOVEIT_SKIP_LOWER:
            # documented exception: the start state would be outside a strict lower bound
            assert mlo is None, (name, mlo)
        else:
            for a, b in ((lo, mlo), (hi, mhi)):
                if a is None:
                    assert b is None, name
                else:
                    assert b is not None and abs(a - b) < 1e-9, (name, a, b)


def test_bounds_stay_inside_the_measured_stops() -> None:
    if not AUDIT.is_file():
        print("    (no audit json in this clone; skipping the stop comparison)")
        return
    audit = json.loads(AUDIT.read_text())
    table = _scene()
    checked = 0
    joints = audit["joints"]
    entries = joints.values() if isinstance(joints, dict) else joints
    for entry in entries:
        j = int(entry["joint"])
        name = f"openarm_left_joint{j}"
        if name not in table:
            continue
        measured = entry.get("measured") or {}
        for side, key in (("lower", "min_rad"), ("upper", "max_rad")):
            stop = measured.get(key)
            if stop is None:
                continue      # gravity-method joint: no stop was found
            bound = table[name][0 if side == "lower" else 1]
            if bound is None:
                continue
            inside = (bound - stop >= MARGIN_RAD - 1e-6) if side == "lower" else (stop - bound >= MARGIN_RAD - 1e-6)
            print(f"    J{j} {side}: bound {bound:.4f} vs stop {stop:.4f} rad")
            assert inside, f"J{j} {side} bound {bound} is inside the measured stop {stop}"
            checked += 1
    assert checked >= 4, f"only {checked} measured stops were compared"


def test_moveit_skips_only_the_documented_lower_bound() -> None:
    """Every joint MoveIt may not bound strictly must be named here, with a reason."""
    assert sync.MOVEIT_SKIP_LOWER == {"openarm_left_joint4"}, (
        "a new joint without a strict MoveIt lower bound needs its own justification")
    scene = _guard().joint_limits["openarm_left_joint4"]
    assert scene[0] == 0.04      # the runtime guard still refuses below it


def test_right_arm_is_left_unmeasured_on_purpose() -> None:
    moveit = _moveit()
    right = {k: v for k, v in moveit.items() if k.startswith("openarm_right_joint")}
    assert right, "right-arm joints missing from joint_limits.yaml"
    for name, (lo, hi) in right.items():
        assert lo is None and hi is None, (
            f"{name} has position limits {lo}/{hi} but the right arm has never been "
            "stop-audited: do not invent them, audit the arm first"
        )


def test_srdf_home_poses_are_inside_the_bounds() -> None:
    root = ET.parse(SRDF).getroot()
    table = _scene()
    for state in root.findall("group_state"):
        if state.get("name") != "home":
            continue
        for joint in state.findall("joint"):
            name, value = joint.get("name"), float(joint.get("value"))
            if name not in table:
                continue
            lo, hi = table[name]
            assert lo is None or value >= lo, f"{name}={value} below {lo} in SRDF home"
            assert hi is None or value <= hi, f"{name}={value} above {hi} in SRDF home"
    # the elbow near stop specifically: home must not sit on it
    left4 = float([j for s in root.findall("group_state") if s.get("name") == "home"
                   and s.get("group") == "left_arm" for j in s.findall("joint")
                   if j.get("name") == "openarm_left_joint4"][0].get("value"))
    assert left4 >= 0.04, left4


def test_launcher_path_checks_the_limits() -> None:
    """execute_pick sends MoveIt trajectories outside ROS, so check the wiring."""
    src = (ROOT / "pipeline" / "execute_pick.py").read_text()
    assert "check_joint_limits" in src, "the launcher path lost its joint-stop guard"
    assert "joint_trajectory_positions" in src
    # and the guard really refuses the two cases the audit found
    scene = _guard()
    bad_j1 = np.array([[1.396, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0]])   # 80 deg shoulder
    bad_elbow = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])   # home at the stop
    assert tg.check_joint_limits(scene, "left", bad_j1)
    assert tg.check_joint_limits(scene, "left", bad_elbow)
    good = np.array([[0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0]])
    assert tg.check_joint_limits(scene, "left", good) is None


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            print(t.__name__)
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
