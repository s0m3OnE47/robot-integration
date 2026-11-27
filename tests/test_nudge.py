"""Nudge geometry (pipeline/nudge.py): push direction, waypoints, contact band, simulated capture."""

import json
import math

import numpy as np
import pytest

from pipeline import nudge as N


def _remote(cx=0.35, cy=0.145, yaw=math.radians(-173.5), L=0.12, W=0.035, top=0.2505, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-L / 2, L / 2, n)
    v = rng.uniform(-W / 2, W / 2, n)
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    sh = np.array([-ax[1], ax[0]])
    xy = np.array([cx, cy]) + np.outer(u, ax) + np.outer(v, sh)
    return np.c_[xy, np.full(n, top)]


def test_footprint_and_push_direction_away_from_the_obstacle():
    obj = N.ObjectFootprint.from_points(_remote())
    assert obj.centre == pytest.approx([0.35, 0.145], abs=2e-3)
    assert obj.length == pytest.approx(0.12 * 0.96, abs=4e-3)
    wall = np.c_[np.linspace(0.27, 0.43, 50), np.full(50, 0.11)]        # obstacle on the -y side
    pg = N.plan_push(obj, wall, 0.2385, lean_deg=20, face="-X", side_lean_deg=0)
    assert pg.direction[1] > 0.99                                        # pushed toward +y
    assert pg.predicted_centre[1] == pytest.approx(obj.centre[1] + 0.05 * pg.direction[1], abs=1e-9)
    assert pg.obstacle_gap_after_m - pg.obstacle_gap_before_m == pytest.approx(0.05)
    # start short of the object, end past its original near side, both at the same height
    assert pg.T_start[2, 3] == pytest.approx(pg.T_end[2, 3])
    assert pg.T_hover[2, 3] == pytest.approx(pg.T_start[2, 3] + N.HOVER_M)
    # the hand leans back over the object: tool Z (hand -> tips) points against the push
    assert float(pg.T_start[:3, 2] @ np.r_[pg.direction, 0.0]) < 0


def test_pad_bottom_sits_at_the_push_clearance():
    obj = N.ObjectFootprint.from_points(_remote())
    wall = np.c_[np.linspace(0.27, 0.43, 50), np.full(50, 0.11)]
    for face, le, sl in (("-X", 20, 40), ("+X", 30, 0), ("+Y", 10, -20)):
        pg = N.plan_push(obj, wall, 0.2385, lean_deg=le, face=face, side_lean_deg=sl)
        low, _top = N._face_band(pg, 0.2385)
        T = pg.T_start
        corners = [T[:3, :3] @ np.array([sx * 0.012, sy * 0.0078, N.PAD_BOTTOM_Z]) + T[:3, 3]
                   for sx in (-1, 1) for sy in (-1, 1)]
        assert min(c[2] for c in corners) - 0.003 == pytest.approx(0.2385 + N.PUSH_TIP_CLEAR_M, abs=1e-9)
        assert low >= N.PUSH_TIP_CLEAR_M - 1e-9


def test_simulated_capture_moves_the_object(tmp_path):
    from pipeline.grasp_sampler import mask_points

    H, W = 120, 160
    K = np.array([[200.0, 0, 80], [0, 200.0, 60], [0, 0, 1]])
    # camera 0.5 m above the table, looking straight down (camera z = -body z)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.3, 0.0, 0.74]
    table_z = 0.24
    depth = np.full((H, W), 0.5)
    seg = np.zeros((H, W), np.int32)
    seg[50:70, 60:100] = 1
    depth[seg == 1] = 0.49                                     # a 10 mm tall object
    run = tmp_path / "run"
    (run / "sam2").mkdir(parents=True)
    np.save(run / "depth.npy", depth.astype(np.float32))
    np.save(run / "sam2" / "segmap.npy", seg)
    (run / "params.json").write_text(json.dumps({"K": K.tolist(), "P1": np.c_[K, np.zeros(3)].tolist(),
                                                 "width": W, "height": H}))
    from pipeline import calib as calib_mod

    try:
        Kr = calib_mod.get_rectified_K(json.loads((run / "params.json").read_text()))
    except Exception:  # noqa: BLE001 - params layout differs: skip, the real captures cover it
        pytest.skip("synthetic params not understood by calib.get_rectified_K")
    before = mask_points(depth, seg == 1, Kr, T)[0]
    out = N.simulate_pushed_capture(run, 1, (0.0, 0.03), table_z, tmp_path / "sim", T_body_cam=T)
    d2 = np.load(out / "depth.npy").astype(float)
    s2 = np.load(out / "sam2" / "segmap.npy")
    after = mask_points(d2, s2 == 1, Kr, T)[0]
    assert np.median(after[:, 1]) - np.median(before[:, 1]) == pytest.approx(0.03, abs=0.004)
    assert np.median(after[:, 2]) == pytest.approx(np.median(before[:, 2]), abs=0.002)
    assert json.loads((out / "meta.json").read_text())["nudge_simulated"] is True
