"""Offline contracts between OpenArm V1, the planning scene and saved models."""

import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from pipeline import curobo_reach
from pipeline.droop import BIMANUAL_URDF, DEFAULT_URDF
from pipeline.hand_correction import CORRECTED, urdf_state
from pipeline.table_guard import StaticScene

ROOT = Path(__file__).resolve().parents[1]
MOVEIT = Path(os.environ.get("OPENARM_ROS2", ROOT.parent / "openarm_ros2")) / (
    "openarm_bimanual_moveit_config/config/openarm_v1.0"
)


def test_shoulder_cap_matches_independent_guard_and_saved_chain():
    joint = "openarm_left_joint1"
    upper = StaticScene.load().joint_limits[joint][1]
    assert upper == pytest.approx(1.20)
    for path in (BIMANUAL_URDF, DEFAULT_URDF, ROOT / "tests/data/openarm_v10_bimanual.urdf"):
        limit = ET.parse(path).find(f"joint[@name='{joint}']/limit")
        assert float(limit.get("upper")) == pytest.approx(upper)
    saved = json.loads((ROOT / "pipeline/calib/openarm_v10_chain.json").read_text())
    assert next(j for j in saved["joints"] if j["name"] == joint)["upper"] == pytest.approx(upper)


def test_forearm_collision_surfaces_supplement_originals_on_both_sides():
    root = ET.parse(BIMANUAL_URDF)
    for side in ("left", "right"):
        for link in ("link2", "link3", "link4", "link5"):
            node = root.find(f"link[@name='openarm_{side}_{link}']")
            parts = node.findall("collision")
            names = [p.find("geometry/mesh").get("filename").split("/")[-1] for p in parts]
            assert names == [f"{link}_symp.stl", f"{link}_surface.stl"]
            visual = node.find("visual")
            for part in parts:
                assert part.find("origin").attrib == visual.find("origin").attrib
                assert part.find("geometry/mesh").get("scale") == visual.find("geometry/mesh").get("scale")


def test_stand_meshes_have_collision_geometry():
    link = ET.parse(BIMANUAL_URDF).find("link[@name='camera_mount_stand']")
    visual = [m.attrib for m in link.findall("visual/geometry/mesh")]
    expected = {"neck_round_plate_visual"}
    expected.update(f"neck_{part}_{side}_visual" for part in ("sleeve", "slider", "bearing")
                    for side in ("left", "right"))
    assert {v.get("name") for v in link.findall("visual")} == expected
    assert len(visual) == len(expected)
    assert visual == [m.attrib for m in link.findall("collision/geometry/mesh")]
    for v, c in zip(link.findall("visual"), link.findall("collision")):
        assert v.find("origin").attrib == c.find("origin").attrib


@pytest.mark.skipif(not MOVEIT.is_dir(), reason="MoveIt configuration unavailable")
def test_planning_limits_groups_and_stand_contacts():
    robot = ET.parse(BIMANUAL_URDF)
    limits = yaml.safe_load((MOVEIT / "joint_limits.yaml").read_text())["joint_limits"]
    active = {j.get("name") for j in robot.findall("joint")
              if j.get("type") != "fixed" and j.find("mimic") is None}
    assert active == set(limits)
    for name, cfg in limits.items():
        bound = robot.find(f"joint[@name='{name}']/limit")
        assert cfg["has_velocity_limits"]
        assert 0 < cfg["max_velocity"] <= float(bound.get("velocity"))
        assert cfg.get("max_position", float(bound.get("upper"))) <= float(bound.get("upper"))
    srdf = ET.parse(MOVEIT / "openarm_bimanual.srdf")
    for side in ("left", "right"):
        ee = srdf.find(f"end_effector[@name='{side}_ee']")
        group = srdf.find(f"group[@name='{side}_arm']")
        assert ee.get("parent_group") == group.get("name")
        assert ee.get("parent_link") == f"openarm_{side}_hand"
        links = {link.get("name") for link in group.findall("link")}
        assert {ee.get("parent_link"), f"openarm_{side}_hand_tcp"} <= links
    stand = "camera_mount_stand"
    neighbors = {x for d in srdf.findall("disable_collisions")
                 if stand in (d.get("link1"), d.get("link2"))
                 for x in (d.get("link1"), d.get("link2")) if x != stand}
    assert neighbors == {"openarm_body_link0", "camera_head", "neck_axel_l", "neck_axel_r"}


@pytest.mark.skipif(not (curobo_reach.ASSETS / "openarm_description").is_dir(),
                    reason="OpenArm meshes unavailable")
def test_stand_box_guards_exposed_neck_without_hitting_fixed_base():
    boxes = {c["name"]: c for c in curobo_reach.head_cuboids()}
    box = boxes["camera_mount_stand"]
    centre = np.array(box["pose"][:3])
    half = np.array(box["dims"]) / 2
    # Point on the outer stand mesh in the body frame, metres.
    assert np.all(np.abs(centre - [0.00523, 0.0125, 0.82415]) < half)
    for arm in ("left", "right"):
        for variant in ("free", "branch"):
            yml = curobo_reach.robot_yml(arm, variant)
            if yml.is_file():
                kin = yaml.safe_load(yml.read_text())["kinematics"]
                base = kin["collision_spheres"]["openarm_body_link0"]
                top = max(s["center"][2] + s["radius"] for s in base)
                assert top + 0.0025 < centre[2] - half[2]


@pytest.mark.skipif(not (curobo_reach.ASSETS / "openarm_description").is_dir(),
                    reason="OpenArm meshes unavailable")
def test_jetson_and_head_have_separate_obstacles():
    obstacles = curobo_reach.head_cuboids()
    names = [item["name"] for item in obstacles]
    assert len(names) == len(set(names))
    assert {"camera_head", "camera_faceplate", "camera_mount_stand", "jetson_orin_nano_super"} <= set(names)
    kit = next(item for item in obstacles if item["name"] == "jetson_orin_nano_super")
    assert np.allclose(kit["dims"], [.03477, .0905, .103], atol=1e-7)


def _preflight():
    import importlib.util

    spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts" / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_left_wrist_direction_is_the_same_in_every_copy_of_the_model():
    """The real left wrist turned the other way than the URDF until 2026-12-25."""
    import json
    import xml.etree.ElementTree as ET

    for path in ("pipeline/model/openarm_v10_bimanual.urdf", "pipeline/model/openarm_left_arm.urdf",
                 "tests/data/openarm_v10_bimanual.urdf"):
        joint = ET.parse(ROOT / path).find("joint[@name='openarm_left_joint7']")
        assert joint.find("axis").get("xyz") == "0 1 0", path
    chain = json.loads((ROOT / "pipeline/calib/openarm_v10_chain.json").read_text())
    axis, = [j["axis"] for j in chain["joints"] if j["name"] == "openarm_left_joint7"]
    assert axis == [0.0, 1.0, 0.0]


def test_preflight_refuses_a_joint_outside_its_safe_range():
    """2026-12-25: left joint 5 hung on its stop, and the run said so only after 80 s of captures."""
    import yaml

    mod = _preflight()
    limits = yaml.safe_load((ROOT / "config/static_scene.yaml").read_text())["joint_limits"]
    pos = dict(zip([f"openarm_left_joint{i}" for i in range(1, 8)], [.900, -.050, .059, .145, -1.5696, .079, -.041]))
    bad, = mod.joints_outside_limits(pos, limits, "left")
    assert "left joint 5 is at -89.9 deg, outside its safe range (limit -88.1 deg)" in bad
    assert mod.joints_outside_limits(pos, limits, "right") == []
    pos["openarm_left_joint5"] = 0.0
    assert mod.joints_outside_limits(pos, limits, "left") == []


def test_preflight_sees_a_bringup_started_from_another_model():
    mod = _preflight()
    ours = (ROOT / "pipeline/model/openarm_v10_bimanual.urdf").read_text()
    assert mod.model_differences(ours, ours) == []
    head, tail = ours.split('name="openarm_left_joint7"', 1)
    old = head + 'name="openarm_left_joint7"' + tail.replace('<axis xyz="0 1 0"/>', '<axis xyz="0 -1 0"/>', 1)
    assert mod.model_differences(old, ours) == ["openarm_left_joint7"]
    before = (ROOT / "pipeline/model/openarm_v10_nominal.urdf").read_text()
    changed = [f"openarm_left_joint{i}" for i in range(1, 8)] + ["openarm_body_to_camera_mount"]
    assert mod.model_differences(before, ours) == (sorted(changed) if urdf_state(ours) == CORRECTED else [])
