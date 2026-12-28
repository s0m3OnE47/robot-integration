"""The left-hand correction: one set of numbers, used by every part of the software, refused when only some parts have it.

Offline: no ROS, no robot. The room and ruler numbers were worked out by another person with other code, and are typed in here.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import hand_correction as hc
from pipeline import table_guard as tg
from pipeline.droop import BIMANUAL_URDF, MIN_JOINT_MARGIN_RAD, ChainModel, GravityModel
from pipeline.hand_room import front_ends, rooms

ROOT = Path(__file__).resolve().parents[1]
INSTALLED = hc.urdf_state(BIMANUAL_URDF.read_text()) == hc.CORRECTED
needs_correction = pytest.mark.skipif(not INSTALLED, reason="the left-hand correction is not installed here")
LEFT = [f"openarm_left_joint{i}" for i in range(1, 8)]

# Plan 20261228_022323, first and last command of each leg.
PLAN = {"approach": ([-0.1105, -0.8630, 1.3510, 0.9015, -1.4451, 0.0632, -1.0166],
                     [-0.2532, -0.7652, 1.5000, 1.3333, 1.4770, -0.7265, 0.9790]),
        "grasp": ([-0.2532, -0.7652, 1.5000, 1.3333, 1.4770, -0.7265, 0.9790],
                  [-0.0833, -0.5600, 1.4951, 0.9676, 1.4731, -0.5425, 0.8117]),
        "lift": ([-0.0833, -0.5600, 1.4951, 0.9676, 1.4731, -0.5425, 0.8117],
                 [-0.2578, -0.7242, 1.4786, 1.2842, 1.5050, -0.7210, 1.0112])}
# Room of the open hand above the desk at those poses, mm. "" is the arm as it was, over the camera's table (249.8 mm).
ROOMS = {("approach", 0): {"": 44.7, "B": 20.8, "AB": 16.4, "A": 14.8}, ("approach", 1): {"": 76.2, "B": 52.6, "AB": 52.6, "A": 52.4},
         ("grasp", 0): {"": 76.2, "B": 52.6, "AB": 52.6, "A": 52.4}, ("grasp", 1): {"": 0.9, "B": -21.5, "AB": -22.6, "A": -23.3},
         ("lift", 0): {"": 0.9, "B": -21.5, "AB": -22.6, "A": -23.3}, ("lift", 1): {"": 76.7, "B": 52.4, "AB": 52.3, "A": 52.4}}


@pytest.fixture(scope="module")
def before():
    return ChainModel(hc.NOMINAL_URDF, arm="left")


@pytest.fixture(scope="module")
def now():
    return ChainModel(BIMANUAL_URDF, arm="left")


def desk(top_z):
    s = tg.StaticScene.load()
    return replace(s, table=replace(s.table, center=(*s.table.center[:2], top_z - s.table.size[2] / 2)))


def rest(model, q):
    q = np.asarray(q, float)
    return q - GravityModel(model=model).predict(q).dq


# ------------------------------------------------------------------ the numbers


@needs_correction
def test_every_fit_is_the_formula_on_the_old_arm(before, now):
    rng = np.random.default_rng(0)
    lo, hi = now.joint_limits()
    for q in lo + (hi - lo) * rng.random((20, 7)):
        tau = before.gravity_torques(q)
        assert np.allclose(now.gravity_torques(q), tau, atol=1e-9)
        frames = now.fk_fits(q)
        for f in now.correction.fits:
            expect = before.fk(q - f.delta - f.bend * tau)
            for link in ("openarm_left_link4", "openarm_left_hand", "openarm_left_hand_tcp"):
                assert np.allclose(frames[f.name][link], expect[link], atol=1e-9)
        assert np.allclose(now.tcp_pose(q), frames["B"]["openarm_left_hand_tcp"], atol=1e-12)      # B is the one to aim with


@needs_correction
def test_same_room_as_the_independent_reference(before, now):
    for (leg, end), expect in ROOMS.items():
        q = rest(now, PLAN[leg][end])
        got = {**rooms(desk(0.2498), before, q, 0.0439), **rooms(desk(0.2470), now, q, 0.0439)}
        assert {k: 1000 * v for k, v in got.items()} == pytest.approx(expect, abs=0.5), (leg, end)


@needs_correction
def test_ruler_of_27_december(before, now):
    """Closed fingers over the desk: the ruler said 22 mm, the joints alone 54 to 56."""
    q = [0.122, -0.798, 1.043, 0.891, -1.207, 0.041, -1.112]
    assert 1000 * rooms(desk(0.2470), before, q, 0.0)[""] == pytest.approx(56.3, abs=0.5)
    assert {k: 1000 * v for k, v in rooms(desk(0.2470), now, q, 0.0).items()} == \
        pytest.approx({"A": 22.4, "B": 27.2, "AB": 23.7}, abs=0.5)


@needs_correction
def test_ruler_points_sit_at_the_end_of_each_finger(now):
    """The two front ends are as far apart as the jaw is open, and as low as the lowest finger when the hand hangs down."""
    q = rest(now, PLAN["approach"][1])
    for fit, ends in front_ends(now, q, 0.040).items():
        assert np.linalg.norm(ends["left_finger"] - ends["right_finger"]) == pytest.approx(0.080 + 2 * 0.0023, abs=1e-6)
        low = rooms(desk(0.0), now, q, 0.040)[fit]
        assert 0.0 <= min(e[2] for e in ends.values()) - low < 0.004, fit


@needs_correction
def test_right_arm_is_untouched():
    a, b = (ChainModel(u, arm="right") for u in (hc.NOMINAL_URDF, BIMANUAL_URDF))
    assert a.correction is None and b.correction is None
    for q in np.random.default_rng(1).uniform(-0.5, 0.5, (5, 7)):
        assert np.array_equal(a.tcp_pose(q), b.tcp_pose(q))
        assert np.array_equal(a.gravity_torques(q), b.gravity_torques(q))


@needs_correction
def test_resting_arm_counts_for_the_joint_margin(now):
    """The command 1.500 rad of the recorded plan looks fine. The arm rests at 1.549."""
    g, q = GravityModel(model=now), PLAN["approach"][1]
    assert g.joint_margin(q) == pytest.approx(1.5708 - 1.549, abs=0.001) and g.joint_margin(q) < MIN_JOINT_MARGIN_RAD
    assert GravityModel(model=now.rigid).joint_margin(q) > MIN_JOINT_MARGIN_RAD


# ------------------------------------------------------------------ what happened must be refused


@needs_correction
@pytest.mark.parametrize("leg", PLAN)
def test_the_plan_of_28_december_is_refused(leg):
    g = tg.TrajectoryGuard(desk(0.2470), "left", log=lambda _t: None)
    rep = tg.check_trajectory(g.scene, g.model, PLAN[leg], gravity=g.gravity, name=leg)
    assert not rep.ok and rep.fit == "A"
    with pytest.raises(tg.GuardError):
        g(leg, NS(joint_names=LEFT, points=[NS(positions=q) for q in PLAN[leg]]))


@needs_correction
def test_the_move_that_touched_the_desk_is_refused(before, now):
    """Session 20261227_212918, last move to home. It started from the pose the arm had sagged to, so it sagged once more."""
    home = np.array(PLAN["approach"][0])
    leg = [rest(now, home), home]
    then = tg.check_trajectory(desk(0.2418), before, leg, gravity=GravityModel(model=before), name="home")
    assert then.ok and then.worst_index == 0 and 1000 * then.min_clearance_m == pytest.approx(13, abs=3)     # the log says 15.3
    for top in (0.2470, 0.2418):
        rep = tg.check_trajectory(desk(top), now, leg, gravity=GravityModel(model=now), name="home")
        assert not rep.ok and rep.worst_index == 0
        assert max(rep.room_m.values()) < 0             # in all three fits the hand is in the desk
        assert max(rooms(desk(top), now, rest(now, leg[0])).values()) < 0


@needs_correction
def test_the_lowest_fit_decides(now):
    q = rest(now, PLAN["approach"][0])
    rep = tg.check_trajectory(desk(0.2470), now, [q, q + 0.01], name="x")
    assert set(rep.room_m) == {"A", "B", "AB"} and rep.fit == min(rep.room_m, key=rep.room_m.get) == "A"
    assert rep.to_dict()["room_mm"]["A"] == pytest.approx(1000 * rep.room_m["A"], abs=0.06)


# ------------------------------------------------------------------ lifting a grasp for the lowest fit


def _picker(model):
    return NS(gm=GravityModel(model=model), _scene=lambda: desk(0.2470))


def _grasp(model, z):
    """Straight down over the remote control of 28 December, turned like the recorded grasp."""
    c, s = np.cos(0.182), np.sin(0.182)
    T = np.eye(4)
    T[:3, :3] = [[-c, -s, 0], [-s, c, 0], [0, 0, -1]]
    T[:3, 3] = [0.29, 0.18, z]
    q, info = GravityModel(model=model).compensate(T, q0=PLAN["grasp"][1], orient=True)
    assert q is not None, info.get("reason")
    return T[None], NS(feasible=np.array([True]), q_cmd=np.asarray(q)[None])


@needs_correction
def test_a_grasp_is_lifted_by_what_the_lowest_fit_lacks(now):
    from pipeline.curobo_pick import CuroboPickExecutor as C

    p = _picker(now)
    T, seen = _grasp(now, 0.2590)
    missing = tg.check_trajectory(p._scene(), now, seen.q_cmd, gravity=p.gm)
    assert not missing.ok
    up = C._raise_for_lowest_fit(p, T, seen, 0.275) - T
    assert up[0, 2, 3] == pytest.approx(missing.required_m - missing.min_clearance_m + 0.0005, abs=1e-6)
    assert np.count_nonzero(up) == 1                                                        # height only
    assert np.array_equal(C._raise_for_lowest_fit(p, T, seen, 0.255), T)                    # too little finger would be left
    assert np.array_equal(C._raise_for_lowest_fit(p, T, NS(feasible=np.array([False]), q_cmd=seen.q_cmd), 0.275), T)
    high, seen = _grasp(now, 0.2900)
    assert np.array_equal(C._raise_for_lowest_fit(p, high, seen, 0.320), high)


def test_no_lift_without_the_correction(before):
    from pipeline.curobo_pick import CuroboPickExecutor as C

    T, seen = _grasp(before, 0.2560)
    assert np.array_equal(C._raise_for_lowest_fit(_picker(before), T, seen, 0.275), T)


# ------------------------------------------------------------------ all parts or none


@pytest.fixture
def tree(tmp_path):
    """The files that carry the correction, in a folder of their own."""
    for name in hc.parts():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    return tmp_path


def _undo(path):
    """Put one file back to its state before the correction."""
    c = hc.load()
    if path.suffix == ".urdf":
        path.write_text(hc.NOMINAL_URDF.read_text())
    elif path.name == "static_scene.yaml":
        path.write_text(re.sub(r"top_z: [\d.]+", f"top_z: {c.table_top_z_before}", path.read_text(), count=1))
    elif path.suffix == ".json":
        d = json.loads(path.read_text())
        rpy = {f"openarm_left_joint{i}": r for i, r in enumerate(json.loads(hc.DATA.read_text())["nominal_origin_rpy"], 1)}
        for j in d["joints"]:
            j["rpy"] = rpy.get(j["name"], j["rpy"])
        path.write_text(json.dumps(d))
    else:
        key = {"hand_eye.yaml": "xyz", "camera_mount.yaml": "assembly_xyz"}[path.name]
        path.write_text(re.sub(rf"({key}:\s*(\[|- )) *[-\d.]+", r"\g<1>0.1", path.read_text(), count=1))


def test_this_checkout_is_whole():
    assert hc.require_whole() == (hc.CORRECTED if INSTALLED else hc.PLAIN)


@needs_correction
def test_a_mix_is_refused_whatever_part_is_missing(tree):
    names = list(hc.parts(tree))
    assert len(names) == 6 and hc.require_whole(tree) == hc.CORRECTED
    for name in names:
        good = (tree / name).read_text()
        _undo(tree / name)
        assert (tree / name).read_text() != good
        with pytest.raises(hc.MixedModelError, match=name):
            hc.require_whole(tree)
        (tree / name).write_text(good)
    for name in names:
        _undo(tree / name)
    assert hc.require_whole(tree) == hc.PLAIN


@needs_correction
def test_a_damaged_or_half_edited_part_is_refused(tree):
    urdf = tree / "pipeline/model/openarm_v10_bimanual.urdf"
    good = urdf.read_text()
    half = re.sub(r'(<joint name="openarm_left_joint1"[^>]*><origin rpy=")[^"]*', r"\g<1>0 0 -0.85", good, count=1)
    for bad in ("", "<robot/>", half):
        assert bad != good
        urdf.write_text(bad)
        with pytest.raises(hc.MixedModelError):
            hc.require_whole(tree)
    urdf.unlink()
    with pytest.raises(hc.MixedModelError):
        hc.require_whole(tree)


@needs_correction
def test_another_desk_height_is_refused(tree):
    """A static table at an unrelated height silently disagrees with camera, arm and table fit."""
    path = tree / "config/static_scene.yaml"
    path.write_text(re.sub(r"top_z: [\d.]+", "top_z: 0.1966", path.read_text(), count=1))
    state = hc.parts(tree)["config/static_scene.yaml"]
    assert state.startswith(hc.UNKNOWN) and "0.1966" in state
    with pytest.raises(hc.MixedModelError, match="static_scene.yaml"):
        hc.require_whole(tree)


@needs_correction
def test_curobo_arm_files_count_too(tree):
    (tree / "robot").mkdir()
    shutil.copy(hc.NOMINAL_URDF, tree / "robot/openarm_left_v10.urdf")
    with pytest.raises(hc.MixedModelError, match="openarm_left_v10.urdf"):
        hc.require_whole(tree, curobo=tree)


def test_guard_curobo_and_preflight_stop_on_a_mix(monkeypatch, tmp_path):
    from pipeline import curobo_reach
    from scripts import preflight

    monkeypatch.setattr(hc, "parts", lambda *a, **k: {"arm": hc.CORRECTED, "camera": hc.PLAIN})
    with pytest.raises(hc.MixedModelError, match="Only a part"):
        tg.TrajectoryGuard(tg.StaticScene.load(), "left")
    for name in ("CUROBO_HOME", "CUROBO_PY"):
        monkeypatch.setattr(curobo_reach, name, tmp_path)
    monkeypatch.setattr(curobo_reach, "robot_yml", lambda *_a: tmp_path)
    monkeypatch.setattr(curobo_reach.subprocess, "Popen", lambda *_a, **_k: pytest.fail("cuRobo started"))
    with pytest.raises(hc.MixedModelError, match="Only a part"):
        curobo_reach.CuroboReach("left")
    monkeypatch.setattr(preflight, "FAIL", [])
    preflight.check_hand_correction()
    assert len(preflight.FAIL) == 1 and "Only a part" in preflight.FAIL[0]
