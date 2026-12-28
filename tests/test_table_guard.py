"""Static table, target/trajectory guard, SafeExecutor, and the perception slab fixes."""

import math
from pathlib import Path

import numpy as np
import pytest

from pipeline import joint_calib as jc
from pipeline.autonomy import ExecutionError, Executor
from pipeline.droop import BIMANUAL_URDF, ChainModel, GravityModel
from pipeline.safe_executor import SafeExecutor
from pipeline.table_guard import (
    Box, StaticScene, check_target, check_trajectory, densify, workspace_zmin,
)

TOP = 0.2123            # synthetic table height for the guard maths below (not the repo config)
CONFIG_TOP = StaticScene.load().table_top_z   # whatever config/static_scene.yaml currently measures


def scene(x_near=0.40):
    return StaticScene.from_dict({"table": {"top_z": TOP, "x_near": x_near, "x_far": 1.0,
                                            "y_min": -0.7, "y_max": 0.7, "thickness": 0.15,
                                            "measured": True}})


def tool_down(x, y, z):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [x, y, z]
    return T


@pytest.fixture(scope="module")
def left():
    return ChainModel(BIMANUAL_URDF, arm="left")


def test_repo_scene_loads_and_is_thick():
    s = StaticScene.load()
    assert s.table.id == "static_table"
    assert 0.10 <= s.table_top_z <= 0.35    # the value itself lives in the config and the test report
    assert s.table.size[2] >= 0.10          # never a 12 mm slab again


def test_box_sdf():
    b = Box("b", (0, 0, 0), (2, 2, 2))
    assert b.sdf(np.array([[0, 0, 0]]))[0] == pytest.approx(-1.0)
    assert b.sdf(np.array([[0, 0, 3]]))[0] == pytest.approx(2.0)


@pytest.mark.parametrize("z,ok", [(0.20, False), (0.215, False), (TOP + 0.010, False),
                                  (TOP + 0.016, True), (0.27, True)])
def test_target_clearance(z, ok):
    assert check_target(scene(), tool_down(0.5, 0.1, z)).ok is ok


def test_old_defaults_were_under_the_table():
    """WorkspaceBox.zmin 0.15 and place regions at z 0.20 put fingertips in the table."""
    s = scene()
    assert not check_target(s, tool_down(0.5, 0.16, 0.20)).ok
    assert not check_target(s, tool_down(0.5, 0.0, 0.15)).ok
    assert workspace_zmin(s) > TOP + 0.01


def test_densify_bounds_step():
    qs = np.array([np.zeros(7), np.full(7, 0.5)])
    d, src = densify(qs, 0.01)
    assert np.max(np.abs(np.diff(d, axis=0))) <= 0.01 + 1e-12
    assert src[-1] == 1


def test_trajectory_through_table_is_refused(left):
    """Swing from hanging straight to 'forward' with a near edge at 0.10 m."""
    q0 = jc.rest_pose(left)
    q1 = q0.copy()
    q1[0] -= math.radians(60)     # pitch forward 60 deg with the elbow straight: hand sweeps low
    rep = check_trajectory(scene(0.10), left, [q0, q1], relax_at_start=False)
    assert not rep.ok and rep.worst_box == "static_table"


def test_table_far_away_passes(left):
    q0 = jc.rest_pose(left)
    q1 = jc.reference_work_pose(left)
    assert check_trajectory(scene(0.6), left, [q0, q1], relax_at_start=False).ok


def test_droop_can_turn_a_pass_into_a_refusal(left):
    """A transit 45 mm above the table passes on the commanded path, fails settled."""
    from pipeline.table_guard import arm_points

    gm = GravityModel(model=left)
    q = jc.reference_work_pose(left)
    q[0] -= math.radians(35)          # reach forward: large shoulder gravity torque
    pts, radii, _c, _l = arm_points(left, q)
    lowest = float(np.min(pts[:, 2] - radii))
    s = StaticScene.from_dict({"table": {"top_z": lowest - 0.045, "x_near": -0.5, "x_far": 1.0,
                                         "y_min": -0.7, "y_max": 0.7, "thickness": 0.1, "measured": True},
                               "clearance": {"fingertip_m": 0.04, "palm_m": 0.04, "transit_m": 0.04}})
    commanded = check_trajectory(s, left, [q, q], relax_at_start=False)
    settled = check_trajectory(s, left, [q, q], gravity=gm, relax_at_start=False)
    assert gm.predict(q).tcp_error[2] < -0.02
    assert commanded.ok
    assert not settled.ok
    assert settled.min_clearance_m < commanded.min_clearance_m - 0.01


def test_unfold_needs_room_in_front():
    from pipeline.table_guard import unfold_report

    r = unfold_report(scene(0.10), "left")
    assert not r["report"]["ok"]
    assert 0.25 < r["min_near_edge_x_for_elbow_first_unfold_m"] < 0.5


# --- SafeExecutor --------------------------------------------------------------


class Inner(Executor):
    def __init__(self):
        self.moves = []

    def move(self, name, T):
        self.moves.append((name, np.asarray(T).copy()))

    def open_gripper(self):
        return True

    def close_gripper(self, p):
        return True

    def retreat(self):
        pass

    def finger_position(self):
        return 0.02

    def abort(self):
        self.aborted = True


def test_safe_executor_refuses_under_table():
    inner = Inner()
    ex = SafeExecutor(inner, scene(), droop_compensation=False)
    with pytest.raises(ExecutionError, match="table guard"):
        ex.move("place", tool_down(0.5, 0.1, 0.20))
    assert inner.moves == []


def test_safe_executor_refuses_without_static_scene():
    inner = Inner()
    ex = SafeExecutor(inner, scene(), droop_compensation=False, scene_check=lambda: False)
    with pytest.raises(ExecutionError, match="static_table"):
        ex.move("pregrasp", tool_down(0.3, 0.15, 0.30))
    assert inner.moves == []


def test_safe_executor_raises_command_for_droop():
    inner = Inner()
    ex = SafeExecutor(inner, scene(), arm="left", droop_compensation=True, scene_check=lambda: True)
    T = tool_down(0.30, 0.15, 0.27)
    ex.move("place", T)
    name, T_cmd = inner.moves[-1]
    assert name == "place"
    assert T_cmd[2, 3] > T[2, 3] + 0.01                 # aims higher: the arm sags into the target
    assert ex.history[-1]["droop_mm"][2] < 0
    # the command leans so that the settled tool, not the command, is on target
    gm = ex._gm
    q_cmd = np.asarray(ex.history[-1]["q_cmd"])
    T_settled = gm.model.tcp_pose(q_cmd - gm.predict(q_cmd).dq)
    assert np.linalg.norm(T_settled[:3, 3] - T[:3, 3]) < 0.002
    assert np.allclose(T_settled[:3, :3], T[:3, :3], atol=0.02)


def test_safe_executor_delegates():
    inner = Inner()
    ex = SafeExecutor(inner, scene(), droop_compensation=False)
    assert ex.open_gripper() and ex.finger_position() == 0.02
    ex.abort()
    assert inner.aborted


# --- perception layer interplay ---------------------------------------------------


class _FakePub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


def test_obstacle_layer_never_touches_static_ids(monkeypatch):
    from pipeline import obstacles as ob

    pub = ob.ObstaclePublisher.__new__(ob.ObstaclePublisher)
    pub._add, pub._remove, pub.ttl = 0, 1, 2.0
    pub._pub = _FakePub()
    pub.seen = {"static_table": 0.0, "abc": 0.0}
    monkeypatch.setattr(ob, "to_collision_object", lambda o, operation=0: (o.object_id, operation))
    pub.update([ob.Obstacle("static_table", "box", (0, 0, 0), (1, 1, 1)),
                ob.Obstacle("xyz", "box", (0, 0, 0), (1, 1, 1))], now=10.0)
    sent = pub._pub.msgs
    assert ("static_table", 0) not in sent and ("static_table", 1) not in sent
    assert ("xyz", 0) in sent and ("abc", 1) in sent


def test_support_slab_is_thick_enough():
    from pipeline import obstacles as ob

    assert ob.SUPPORT_SLAB_M >= 0.04


def test_safe_executor_rejects_implausible_compensation():
    class BadGM:
        def __init__(self):
            self.model = ChainModel(BIMANUAL_URDF, arm="left")

        def compensate(self, T, q0=None, **_kw):
            q = np.zeros(7)            # FK(0) is ~0.5 m away from any sane target
            return q, {"residual_mm": 0.1, "predicted_droop_mm": [0, 0, -80]}

    inner = Inner()
    ex = SafeExecutor(inner, scene(), droop_compensation=True, gravity=BadGM())
    with pytest.raises(ExecutionError, match="implausible"):
        ex.move("place", tool_down(0.30, 0.15, 0.27))
    assert inner.moves == []


# --- dynamic table -----------------------------------------------------------------

from pipeline.table_guard import DynamicTable, LiveScene, TableFit, fit_table, fit_table_from_run  # noqa: E402


def _fit(z, n=900, rms=12.0, tilt=0.3, lo=(0.3, -0.4), hi=(0.95, 0.45)):
    return TableFit(z, n, rms, tilt, lo, hi)


def test_dynamic_table_tracks_height_within_band():
    s = scene(0.30)
    dt = DynamicTable(s)
    for z in (0.215, 0.216, 0.214):
        assert dt.update(_fit(z))["accepted"]
    assert s.table_top_z == pytest.approx(0.215, abs=1e-6)     # median, applied in place


@pytest.mark.parametrize("bad", [_fit(0.267), _fit(0.010), _fit(0.215, n=50), _fit(0.215, rms=40.0),
                                 _fit(0.215, tilt=9.0), None])
def test_dynamic_table_rejects_lids_floor_and_junk_and_keeps_last(bad):
    s = scene(0.30)
    dt = DynamicTable(s)
    dt.update(_fit(0.218))
    st = dt.update(bad)
    assert not st["accepted"]
    assert s.table_top_z == pytest.approx(0.218)                # last good table kept, never removed
    assert s.table.id == "static_table"


def test_dynamic_table_cannot_ratchet_away():
    """Each fit is judged against the CONFIG height, so creeping fits stop at the band."""
    s = scene(0.30)
    dt = DynamicTable(s)
    for z in np.arange(TOP, TOP + 0.10, 0.008):
        dt.update(_fit(float(z)))
    assert s.table_top_z <= TOP + 0.03 + 1e-9


def test_dynamic_extents_grow_only_and_near_edge_is_fixed():
    s = scene(0.30)
    lo0 = s.table.center[0] - s.table.size[0] / 2
    dt = DynamicTable(s)
    dt.update(_fit(0.213, lo=(0.13, -0.9), hi=(1.2, 0.9)))     # bigger than config
    t = s.table
    assert t.center[0] - t.size[0] / 2 == pytest.approx(lo0)    # near edge unchanged
    assert t.center[0] + t.size[0] / 2 == pytest.approx(1.2)
    assert t.center[1] + t.size[1] / 2 == pytest.approx(0.9)
    dt.update(_fit(0.213, lo=(0.5, -0.1), hi=(0.6, 0.1)))      # smaller view: no shrink
    assert s.table.center[0] + s.table.size[0] / 2 == pytest.approx(1.2)


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "outputs/grasp_runs/20261101_075536/depth.npy").is_file(),
                    reason="recorded run not present")
def test_fit_on_recorded_run_picks_the_table_not_the_floor_or_lid(monkeypatch):
    from pipeline import hand_eye, obstacles

    # the picture is of 2026-11-01, so it goes with the camera pose of that day
    then = hand_eye.xyz_rpy_to_T([0.12157373, 0.04, 0.75832075], [-2.55114763, 0.0, -1.57079631])
    monkeypatch.setattr(obstacles, "load_T_body_cam", lambda *_a, **_kw: then)
    root = Path(__file__).resolve().parents[1]
    f = fit_table_from_run(root / "outputs/grasp_runs/20261101_075536", TOP)
    assert f is not None and abs(f.top_z - TOP) < 0.005


def test_live_scene_ignores_stale_or_foreign_live_file(tmp_path):
    import shutil

    cfg = tmp_path / "scene.yaml"
    shutil.copy(Path(__file__).resolve().parents[1] / "config" / "static_scene.yaml", cfg)
    live = tmp_path / "live.json"
    s = StaticScene.load(cfg)
    dt = DynamicTable(s)
    dt.update(_fit(CONFIG_TOP - 0.010))     # inside the 30 mm live band, so it is accepted
    dt.save(live, cfg)
    assert LiveScene(cfg, live).get().table_top_z == pytest.approx(CONFIG_TOP - 0.010)
    cfg.write_text(cfg.read_text() + "\n# edited\n")            # config changed after the fit
    assert LiveScene(cfg, live).get().table_top_z == pytest.approx(CONFIG_TOP, abs=1e-4)


def test_safe_executor_reads_live_scene():
    class Provider:
        def __init__(self):
            self.s = scene()

        def get(self):
            return self.s

    prov = Provider()
    inner = Inner()
    ex = SafeExecutor(inner, prov, droop_compensation=False)
    T = tool_down(0.5, 0.1, 0.235)
    ex.move("place", T)                                          # fine at the measured height
    prov.s = StaticScene.from_dict({"table": {"top_z": 0.235, "x_near": 0.4, "x_far": 1.0,
                                              "y_min": -0.7, "y_max": 0.7}})
    with pytest.raises(ExecutionError):                          # table "moved up": now refused
        ex.move("place", T)


def test_measured_joint_limit_is_enforced():
    from pipeline.table_guard import check_joint_limits

    s = StaticScene.load()
    assert s.joint_limits["openarm_left_joint1"] == (None, 1.20)
    q = np.zeros((3, 7))
    q[:, 3] = 0.05                       # the measured elbow near stop is +0.0097 rad
    q[:, 0] = [0.87, 1.0, 1.25]          # last waypoint past the measured back-stop
    assert "joint1" in check_joint_limits(s, "left", q)
    q[2, 0] = 1.1
    assert check_joint_limits(s, "left", q) is None
    assert check_joint_limits(s, "right", np.full((2, 7), 1.3)) is None   # right arm not configured
    # the near stop itself: 0 rad is 0.56 deg past where the elbow physically stops
    elbow = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (1, 1))
    assert "joint4" in check_joint_limits(s, "left", elbow)
    elbow[0, 3] = 0.05
    assert check_joint_limits(s, "left", elbow) is None
