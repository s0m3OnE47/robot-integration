"""Drop placement geometry (pipeline/drop_place.py) and the analytic droop terms (pipeline/droop.py)."""

import math

import numpy as np
import pytest

from pipeline import drop_place as DP
from pipeline.droop import BIMANUAL_URDF, ChainModel, _fd_jacobian6
from pipeline.place_box import BoxGeometry, HeldObject, top_down

DIMS = (0.114, 0.034, 0.0146)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_analytic_gravity_and_jacobian_match_central_differences(arm):
    m = ChainModel(BIMANUAL_URDF, arm=arm)
    lo, hi = m.joint_limits()
    rng = np.random.default_rng(1)
    for _ in range(40):
        q = rng.uniform(lo, hi)
        assert np.allclose(m.gravity_torques(q), m.gravity_torques_fd(q), atol=1e-6)
        for view in (m, m.rigid):             # the real hand, and the arm the planners see
            T, J = view.tcp_jacobian6(q)
            assert np.allclose(J, _fd_jacobian6(view, q), atol=1e-8)
            assert np.allclose(T, view.tcp_pose(q))


def _T(R=np.eye(3), z=0.1):
    T = np.eye(4)
    T[:3, :3] = R
    T[2, 3] = z
    return T


def test_flat_drop_settles_on_its_projection():
    st = DP.settled_footprint(_T(), DIMS)
    assert st["ok"]
    assert np.allclose(st["centre_xy"], [0, 0], atol=1e-9)
    assert np.ptp(st["corners_xy"][:, 0]) == pytest.approx(0.114)
    assert np.ptp(st["corners_xy"][:, 1]) == pytest.approx(0.034)


def test_pitched_drop_pivots_about_the_low_end():
    # pitch +20 deg about Y: the +x end goes down, so the object falls flat toward -x of that end
    a = math.radians(20)
    st = DP.settled_footprint(_T(DP._Ry(a)), DIMS)
    low_end_x = max(st["corners_xy"][:, 0])
    proj_half = 0.057 * math.cos(a) - 0.0073 * math.sin(a)   # bottom corner of the low end
    assert low_end_x == pytest.approx(proj_half, abs=1e-3)
    assert np.ptp(st["corners_xy"][:, 0]) == pytest.approx(0.114)     # lies flat: full length
    assert abs(st["centre_xy"][0]) < 0.010


def test_rolled_drop_lands_on_the_bottom_face():
    st = DP.settled_footprint(_T(DP._Rx(math.radians(40))), DIMS)
    assert st["face_axis"] == 2
    assert np.ptp(st["corners_xy"][:, 1]) == pytest.approx(0.034)


def _box(w=0.103):
    return BoxGeometry(box_id="box", centre_xyz=(0.39, -0.13, 0.35), yaw_rad=math.radians(5), inner_l_m=0.307,
                       inner_w_m=w, wall_m=0.005, floor_z=0.241, rim_z=0.351)


def test_evaluate_drop_rules():
    box = _box()
    T = np.eye(4)
    T[:3, :3] = DP._Rz(box.yaw_rad)
    T[:3, 3] = [0.39, -0.13, box.rim_z + 0.0073 + 0.006]
    ev = DP.evaluate_drop(box, T, DIMS)
    assert ev.ok and ev.margin_m == pytest.approx((0.103 - 0.034) / 2, abs=1e-6)
    T2 = T.copy()
    T2[2, 3] = box.rim_z + 0.0073 + 0.001                    # 1 mm over the rim: refused
    assert not DP.evaluate_drop(box, T2, DIMS).ok
    T3 = T.copy()
    T3[1, 3] += 0.030                                          # 4.5 mm from the wall: refused
    e3 = DP.evaluate_drop(box, T3, DIMS)
    assert not e3.ok and "settled" in e3.reason


def test_candidate_drops_respect_margin_and_offset():
    box = _box()
    held = HeldObject.from_grasp("remote", top_down((0, 0, 0.236 + 0.0103), 0.0), 0.236)
    held.T_obj_tcp[0, 3] = 0.055
    c = DP.candidate_drops(box, held, yaws_deg=(0,), rolls_deg=(0, 30), pitches_deg=(0,), lifts_m=(0.0,), step_m=0.04)
    assert c and all(d.drop.ok and d.drop.margin_m >= 0.010 for d in c)
    d = c[0]
    # the TCP is 55 mm behind the object centre along the tool X axis
    assert np.linalg.norm(d.T_release[:2, 3] - d.T_obj[:2, 3]) == pytest.approx(0.055, abs=2e-3)
    assert c[0].drop.margin_m >= c[-1].drop.margin_m


def test_drop_targets_filter_by_zone_before_the_top_n_cut():
    """A zone keeps only drops whose release and pre-release are inside it; the cut to ``limit`` comes after,
    so in-zone drops are not crowded out by out-of-zone ones with larger margins."""
    from pipeline.autonomy import WorkspaceBox

    box = _box()
    held = HeldObject.from_grasp("remote", top_down((0, 0, 0.236 + 0.0103), 0.0), 0.236)
    held.T_obj_tcp[0, 3] = 0.055
    free = DP.drop_targets(box, held, reach_map=[], limit=12)
    assert free
    xs = sorted(t.T_release[0, 3] for t in DP.drop_targets(box, held, reach_map=[], limit=400))
    cut = float(np.median(xs))
    zone = WorkspaceBox(xmin=0.0, xmax=cut, ymin=-1.0, ymax=1.0, zmin=0.0, zmax=1.0, name="test")
    inz = DP.drop_targets(box, held, reach_map=[], limit=12, zone=zone)
    assert inz and len(inz) == 12
    for t in inz:
        assert zone.contains(t.T_release[:3, 3]) and zone.contains(t.T_pre[:3, 3])
    none = WorkspaceBox(xmin=0.0, xmax=0.01, ymin=-1.0, ymax=1.0, zmin=0.0, zmax=1.0, name="none")
    assert DP.drop_targets(box, held, reach_map=[], limit=12, zone=none) == []


def test_keyed_drop_map_is_used_only_for_its_box_pose(tmp_path, monkeypatch):
    """A map with a box_key is used only when the box matches (3 mm, 2 deg, 3 mm rim); legacy maps always."""
    import json

    box = _box()
    key = DP.box_key(box)
    entry = {"T_release": np.eye(4).ravel().tolist(), "yaw": 0.0, "roll": 0.0, "pitch": 0.0}
    (tmp_path / "left_reach_map_keyed.json").write_text(json.dumps({"box_key": key, "entries": [entry, entry]}))
    (tmp_path / "left_reach_map_legacy.json").write_text(json.dumps({"entries": [entry]}))
    monkeypatch.setattr(DP, "REACH_MAP", tmp_path / "left_reach_map_x.json")
    DP._MAP_CACHE.clear()
    info = {}
    assert len(DP.load_reach_map(box=box, info=info)) == 2 and info["keyed_map"] == "left_reach_map_keyed.json"
    moved = BoxGeometry(box_id="box", centre_xyz=(0.39 + 0.004, -0.13, 0.35), yaw_rad=box.yaw_rad,
                        inner_l_m=box.inner_l_m, inner_w_m=box.inner_w_m, wall_m=0.005, floor_z=0.241, rim_z=0.351)
    info = {}
    assert len(DP.load_reach_map(box=moved, info=info)) == 1 and info["keyed_map"] is None
    turned = BoxGeometry(box_id="box", centre_xyz=box.centre_xyz, yaw_rad=box.yaw_rad + math.radians(180.5),
                         inner_l_m=box.inner_l_m, inner_w_m=box.inner_w_m, wall_m=0.005, floor_z=0.241, rim_z=0.351)
    assert DP.box_key_matches(DP.box_key(turned), key)          # a box is symmetric under 180 deg
    lower = BoxGeometry(box_id="box", centre_xyz=box.centre_xyz, yaw_rad=box.yaw_rad, inner_l_m=box.inner_l_m,
                        inner_w_m=box.inner_w_m, wall_m=0.005, floor_z=0.241, rim_z=0.351 - 0.004)
    assert not DP.box_key_matches(DP.box_key(lower), key)
    DP._MAP_CACHE.clear()
