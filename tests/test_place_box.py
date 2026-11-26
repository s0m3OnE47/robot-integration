"""place_in geometry, guards and the dry-run harness pieces (no cuRobo, no ROS)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import place_box as pb  # noqa: E402
from pipeline.gripper_check import close_command, gap_from_q, hold_verdict, q_from_gap  # noqa: E402

TOP = 0.2385


def _box(**kw):
    d = dict(centre_xyz=(0.214, 0.06, TOP + 0.025), yaw_rad=math.pi / 2, inner_l_m=0.14, inner_w_m=0.096,
             wall_m=0.005, floor_z=TOP + 0.005, rim_z=TOP + 0.05)
    d.update(kw)
    return pb.BoxGeometry.from_dict("box_1", d)


def _held():
    return pb.HeldObject.from_grasp("remote control", pb.top_down((0.2845, 0.1235, 0.2504), -math.pi / 2), TOP)


def test_box_dict_contract_and_refusal():
    with pytest.raises(ValueError, match="missing"):
        pb.BoxGeometry.from_dict("b", {"centre_xyz": [0, 0, 0]})
    b = _box()
    assert len(b.solids()) == 5 and len(b.curobo_cuboids()) == 5


def test_oriented_box_sdf():
    ob = pb.OrientedBox("w", (0.0, 0.0, 0.0), (0.2, 0.02, 0.1), yaw=math.pi / 2)
    assert ob.sdf(np.array([[0.0, 0.05, 0.0]]))[0] < 0          # inside: long axis now along y
    assert abs(ob.sdf(np.array([[0.05, 0.0, 0.0]]))[0] - 0.04) < 1e-9


def test_opening_margin_and_too_small():
    b = _box()
    assert abs(b.opening_margin(b.centre_xyz, math.pi / 2, 0.114, 0.034) - 0.013) < 1e-9
    with pytest.raises(pb.PlaceRefused) as e:
        pb.place_targets(_box(inner_l_m=0.12), _held())
    assert e.value.code == "opening_too_small"


def test_held_object_hangs_below_the_tcp():
    h = _held()
    assert h.dims_source == "known" and (h.length, h.width) == (0.114, 0.034)
    # grasp TCP 11.9 mm above the table: object bottom on the table
    assert abs(h.bottom_below_tcp - (0.2504 - TOP)) < 1e-9


def test_narrow_box_releases_above_the_rim():
    tg = pb.place_targets(_box(), _held())
    assert tg and all("above_rim" in t.release_source for t in tg)
    assert all(abs(t.release_bottom_z - (TOP + 0.05 + pb.RIM_RELEASE_ABOVE_M)) < 1e-9 for t in tg)
    assert all(t.opening_margin_m >= pb.MIN_OPENING_MARGIN_M for t in tg)


def test_wide_box_releases_inside_and_perception_height_wins():
    wide = _box(inner_l_m=0.25, inner_w_m=0.18)
    tg = pb.place_targets(wide, _held())
    assert all(t.release_source == "default_above_floor" for t in tg)
    given = pb.place_targets(_box(release_z=TOP + 0.06, release_mode="above_rim"), _held())
    assert all("perception" in t.release_source for t in given)


def test_scene_with_box_does_not_touch_the_config():
    from pipeline.table_guard import StaticScene

    sc = StaticScene.load()
    n = len(sc.extra)
    s2 = pb.scene_with_box(sc, _box())
    assert len(s2.extra) == n + 5 and len(sc.extra) == n


def test_held_object_guard_refuses_a_path_through_a_wall():
    from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
    from pipeline.table_guard import StaticScene

    m = ChainModel(BIMANUAL_URDF, arm="left")
    gm = GravityModel(model=m)
    b = _box()
    sc = pb.scene_with_box(StaticScene.load(), b)
    h = _held()
    # commanded so the SETTLED object sits inside the near wall's slab at rim height
    T = pb.top_down((0.214 - 0.053, 0.06, b.rim_z - 0.01 + h.bottom_below_tcp), -math.pi / 2)
    q, _ = gm.compensate(T, orient=True)
    assert q is not None
    rep = pb.check_held_object(sc, m, gm, h, np.vstack([q, q]))
    assert not rep["ok"] and "static_box_1" in rep["worst_box"]


def test_exit_poses_leave_the_footprint():
    b = _box()
    T_pre = pb.top_down((0.214, 0.06, 0.38), -math.pi / 2)
    for T in pb.exit_poses(b, T_pre, (0.34, 0.32, 0.35)):
        assert not b.outer_contains_xy(T[:3, 3][None])[0]
        assert abs(T[2, 3] - 0.38) < 1e-12


def test_close_to_width_squeezes_the_real_width():
    c = close_command(known_width_m=0.034, measured_width_m=0.0396)
    assert c["object_width_m"] == 0.034 and abs(c["gap_cmd_m"] - 0.028) < 1e-9
    assert c["predicted_torque_nm"] > 1.0
    with pytest.raises(ValueError):
        close_command(known_width_m=None, measured_width_m=None)


def test_hold_verdicts():
    c = close_command(known_width_m=0.034, measured_width_m=0.0396)
    held = hold_verdict([q_from_gap(0.034)] * 15, q_cmd=c["q_cmd"], object_width_m=0.034,
                        torque_nm=[2.0] * 10, predicted_torque_nm=c["predicted_torque_nm"])
    assert held["held"] is True and held["source"] == "finger_encoder+motor_torque"
    empty = hold_verdict([c["q_cmd"]] * 15, q_cmd=c["q_cmd"], object_width_m=0.034)
    assert empty["held"] is False and empty["empty_certain"] is True
    no_force = hold_verdict([q_from_gap(0.034)] * 15, q_cmd=c["q_cmd"], object_width_m=0.034,
                            torque_nm=[0.05] * 10, predicted_torque_nm=c["predicted_torque_nm"])
    assert no_force["held"] is None
    moving = hold_verdict(list(np.linspace(0.02, 0.016, 15)), q_cmd=c["q_cmd"], object_width_m=0.034)
    assert moving["held"] is None
    partial = hold_verdict([q_from_gap(0.030)] * 15, q_cmd=c["q_cmd"], object_width_m=0.034)
    assert partial["held"] is None and "partial" in partial["reason"]
    assert abs(gap_from_q(q_from_gap(0.034)) - 0.034) < 1e-12


def test_retime_stays_inside_the_scaled_limits():
    from pipeline.curobo_pick import MOVEIT_ACC_LIMITS, MOVEIT_VEL_LIMITS, Leg, time_scale

    q = np.linspace(np.zeros(7), np.full(7, 2.0), 40)   # 1 rad/s at the planner's own timing
    k = time_scale(q, 0.05, 0.05, 0.05)
    v = np.abs(np.diff(q, axis=0)) / (0.05 * k)
    assert np.all(v <= np.asarray(MOVEIT_VEL_LIMITS) * 0.05 + 1e-9)
    a = np.abs(np.diff(q, n=2, axis=0)) / (0.05 * k) ** 2
    assert np.all(a <= np.asarray(MOVEIT_ACC_LIMITS) * 0.05 + 1e-9)
    leg = Leg("x", [f"j{i}" for i in range(7)], q, 0.05)
    assert leg.duration_s(0.25, 0.25) < leg.duration_s(0.05, 0.05)


def test_executor_refuses_speed_over_the_ceiling():
    from pipeline.curobo_pick import CuroboPickExecutor

    with pytest.raises(Exception):
        CuroboPickExecutor(None, None, velocity_scale=0.5, acceleration_scale=0.5)
