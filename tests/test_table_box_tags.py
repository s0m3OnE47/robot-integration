#!/usr/bin/env python3
"""Per-run table init/watch, box perception + place target, table-tag camera check (synthetic, no GPU)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")
from pipeline import table_monitor as TM  # noqa: E402

H, W = 400, 640
K = np.array([[287.0, 0, 320.0], [0, 287.0, 200.0], [0, 0, 1]])


def _T_body_cam(pitch_deg=56.17, cam=(0.12, 0.04, 0.758)):
    """Camera looking forward (+x body) and down by ``pitch_deg``: cam z = optical axis."""
    p = math.radians(pitch_deg)
    z = np.array([math.cos(p), 0.0, -math.sin(p)])
    x = np.array([0.0, -1.0, 0.0])
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = cam
    return T


def _plane_depth(T, top, tilt_deg=0.0, noise=0.0, seed=0):
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    db = d @ T[:3, :3].T
    s = math.tan(math.radians(tilt_deg))
    # plane z = top + s * (x - 0.30)
    num = top + s * (T[0, 3] - 0.30) - T[2, 3]
    den = db[..., 2] - s * db[..., 0]
    t = num / den
    Z = np.where(t > 0, t, np.nan)
    return Z + np.random.default_rng(seed).normal(0, noise, Z.shape)


# ---------------------------------------------------------------- table monitor
def test_measure_table_recovers_height_tilt_and_camera_view():
    T = _T_body_cam()
    f = TM.measure_table(_plane_depth(T, 0.2385, noise=0.001), K, T)
    assert f is not None and f.top_z == pytest.approx(0.2385, abs=0.001) and f.tilt_deg < 0.3
    d, a = TM.expected_camera_view(T, 0.2385)
    assert f.cam_dist_mm == pytest.approx(d, abs=3) and f.cam_angle_deg == pytest.approx(a, abs=0.5)
    g = TM.measure_table(_plane_depth(T, 0.2385, tilt_deg=1.0), K, T)
    assert g.tilt_deg == pytest.approx(1.0, abs=0.2)
    # tilted plane z = top + tan(1 deg)(x - 0.30): height under the arm is right at both ends of the zone
    rt = TM.init_run([g, g, g], config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    for x in (0.22, 0.30, 0.34):
        assert rt.height_at(x, 0.10) == pytest.approx(0.2385 + math.tan(math.radians(1.0)) * (x - 0.30), abs=0.001)


def _fit(top, tilt=0.5, dist=520.0, ang=33.8):
    return TM.TableFit(top, tilt, 1.0, 5000, dist, ang, "synthetic")


def test_init_run_accepts_refuses_and_explains():
    T = _T_body_cam()
    ok = TM.init_run([_fit(0.2390), _fit(0.2396), _fit(0.2400)], config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    assert ok.ok and ok.top_z == pytest.approx(0.2396) and ok.spread_mm == pytest.approx(1.0)
    few = TM.init_run([_fit(0.2390), _fit(0.2396)], config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    assert not few.ok and "need 3" in few.reason
    shaky = TM.init_run([_fit(0.2390), _fit(0.2396), _fit(0.2430)], config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    assert not shaky.ok and "not stable" in shaky.reason
    desk = TM.init_run([_fit(0.1121, dist=643, ang=33.9)] * 3, config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    assert not desk.ok and "not a table drift" in desk.reason and "has not rotated" in desk.reason
    cam = TM.init_run([_fit(0.2600, dist=500, ang=37.5)] * 3, config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    assert not cam.ok and "camera head has moved" in cam.reason


def test_scene_for_run_and_watch():
    from pipeline.table_guard import StaticScene

    T = _T_body_cam()
    rt = TM.init_run([_fit(0.2390), _fit(0.2396), _fit(0.2400)], config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    sc = StaticScene.from_dict({"table": {"top_z": 0.2385, "x_near": 0.161, "x_far": 1.0, "y_min": -0.7, "y_max": 0.7}})
    assert TM.scene_for_run(sc, rt).table_top_z == pytest.approx(rt.top_z)
    bad = TM.init_run([_fit(0.20)] * 3, config_top=0.2385, T_body_cam=T, log=lambda *_: None)
    with pytest.raises(RuntimeError):
        TM.scene_for_run(sc, bad)
    w = TM.TableWatch(rt, log=lambda *_: None)
    assert w.check_fit(_fit(0.2398), stage="pre-grasp").ok
    assert not w.check_fit(_fit(0.2396 + 0.0035), stage="pre-grasp").ok
    assert not w.check_fit(_fit(0.2396, tilt=0.5 + 0.6), stage="pre-place").ok
    assert not w.check_fit(None, stage="pre-place").ok
    # cheap path: straight from a depth image
    assert w.check(_plane_depth(T, 0.2396, tilt_deg=0.5), K, T, stage="depth").ok


# ---------------------------------------------------------------- box perception
def _box_points(c=(0.30, 0.10), yaw_deg=30.0, L=0.30, Wd=0.13, Hb=0.10, top=0.2385, floor_share=0.6, seed=0):
    rng = np.random.default_rng(seed)
    yaw = math.radians(yaw_deg)
    a, b = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    pts = []
    for s in (-1, 1):                       # long walls
        u = rng.uniform(-L / 2, L / 2, 3000); z = rng.uniform(0, Hb, 3000)
        xy = np.array(c) + u[:, None] * a + (s * Wd / 2) * b
        pts.append(np.c_[xy, top + z])
        v = rng.uniform(-Wd / 2, Wd / 2, 1500); z = rng.uniform(0, Hb, 1500)   # short walls
        xy = np.array(c) + (s * L / 2) * a + v[:, None] * b
        pts.append(np.c_[xy, top + z])
    u = rng.uniform(-L / 2 + 0.01, L / 2 - 0.01, 4000); v = rng.uniform(-Wd / 2 + 0.01, Wd / 2 - 0.01, 4000)
    keep = v > Wd / 2 - floor_share * Wd   # far part of the floor visible only
    xy = np.array(c) + u[keep, None] * a + v[keep, None] * b
    pts.append(np.c_[xy, np.full(keep.sum(), top + 0.004)])
    for s in (-1, 1):                       # end flaps, hinged at the rim, sloping out and down
        r = rng.uniform(0, 0.08, 800); v = rng.uniform(-Wd / 2, Wd / 2, 800)
        xy = np.array(c) + (s * (L / 2 + r))[:, None] * a + v[:, None] * b
        pts.append(np.c_[xy, top + Hb - 0.3 * r])
    return np.concatenate(pts)


@pytest.fixture
def box(monkeypatch):
    import pipeline.grasp_sampler as gs
    from pipeline.box_perception import perceive_box

    P = _box_points()
    monkeypatch.setattr(gs, "mask_points", lambda *a, **k: (P, None, None))
    return perceive_box(np.zeros((2, 2)), np.ones((2, 2), bool), K, np.eye(4), 0.2385)


def test_box_geometry(box):
    assert box.ok, box.reason
    assert box.center_xy == pytest.approx((0.30, 0.10), abs=0.01)
    assert math.degrees(box.yaw_rad) == pytest.approx(30.0, abs=3.0)
    assert box.outer_lw_m[0] == pytest.approx(0.30, abs=0.008) and box.outer_lw_m[1] == pytest.approx(0.13, abs=0.008)
    assert box.rim_z - 0.2385 == pytest.approx(0.10, abs=0.008)
    assert box.floor_z == pytest.approx(0.2385 + 0.004, abs=0.003)
    assert box.flap_points is not None and len(box.flap_points) > 100


def test_box_collision_keeps_the_interior_free(box):
    from pipeline.box_perception import box_collision_cuboids

    cub = box_collision_cuboids(box)
    walls = [c for c in cub if "_wall_" in c["name"]]
    assert len(walls) == 4 and any("_flap_" in c["name"] for c in cub)
    p = np.array([box.center_xy[0], box.center_xy[1], box.floor_z + 0.03])
    for c in walls:
        qw, qz = c["pose"][3], c["pose"][6]
        yaw = 2 * math.atan2(qz, qw)
        d = p[:2] - np.array(c["pose"][:2])
        loc = np.array([d @ [math.cos(yaw), math.sin(yaw)], d @ [-math.sin(yaw), math.cos(yaw)]])
        assert not (abs(loc[0]) <= c["dims"][0] / 2 and abs(loc[1]) <= c["dims"][1] / 2), c["name"]


def test_place_target(box):
    from pipeline.autonomy import WorkspaceBox
    from pipeline.box_perception import PALM_ABOVE_TCP_M, place_target

    t = place_target(box, held_offset_m=0.0125, workspace=WorkspaceBox())
    assert t.ok and t.fits and t.reachable and t.mode == "inside", t.reason
    T = np.array(t.T_tcp)
    assert T[2, 2] == pytest.approx(-1.0)                                    # straight down
    short = np.array([-math.sin(box.yaw_rad), math.cos(box.yaw_rad)])
    assert abs(T[:2, 1] @ short) == pytest.approx(1.0, abs=1e-6)             # jaws across the box
    assert T[2, 3] >= box.rim_z + 0.020 - PALM_ABOVE_TCP_M - 1e-9            # palm (168 mm wide) above the rim
    assert t.drop_mm > 0 and np.array(t.T_pre)[2, 3] > box.rim_z
    far = place_target(box, held_offset_m=0.0125, workspace=WorkspaceBox(xmax=0.20))
    assert not far.ok and not far.reachable and "out of reach" in far.reason
    big = place_target(box, held_offset_m=0.0125, object_dims_m=(0.30, 0.08, 0.02))
    assert not big.fits and "does not fit" in big.reason
    # object fits, open fingers do not: release from above the rim, fingertips clear of it
    from pipeline.table_guard import FINGERTIP_Z, TIP_RADIUS

    wide = place_target(box, held_offset_m=0.0125, object_dims_m=(0.114, 0.065, 0.0146))
    assert wide.ok and wide.mode == "above_rim"
    assert wide.release_z - FINGERTIP_Z - TIP_RADIUS >= box.rim_z + 0.0099


def test_no_box_without_walls(monkeypatch):
    import pipeline.grasp_sampler as gs
    from pipeline.box_perception import perceive_box, place_target

    flat = np.c_[np.random.default_rng(0).uniform(0.2, 0.4, (2000, 2)), np.full(2000, 0.2385 + 0.003)]
    monkeypatch.setattr(gs, "mask_points", lambda *a, **k: (flat, None, None))
    b = perceive_box(np.zeros((2, 2)), np.ones((2, 2), bool), K, np.eye(4), 0.2385)
    assert not b.ok and "no box walls" in b.reason and not place_target(b, held_offset_m=0.01).ok


# ---------------------------------------------------------------- tags
def _render_tag(T_body_cam, xy, yaw_deg, size, top, tag_id=1):
    from pipeline.tag_check import tag_image

    img = np.full((H, W), 200, np.uint8)
    m = tag_image(tag_id, 400)                           # 400 px marker + 100 px quiet zone each side
    s_full = size * m.shape[0] / 400 / 2
    yaw = math.radians(yaw_deg)
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
    # tag frame as solvePnP sees it: +x right, +y up in the image of the marker -> body: x along yaw, y left
    corners_tag = np.array([[-s_full, s_full, 0], [s_full, s_full, 0], [s_full, -s_full, 0], [-s_full, -s_full, 0]])
    Pb = corners_tag @ R.T + np.array([xy[0], xy[1], top])
    Tcb = np.linalg.inv(T_body_cam)
    Pc = Pb @ Tcb[:3, :3].T + Tcb[:3, 3]
    uv = (Pc[:, :2] / Pc[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    src = np.float32([[0, 0], [m.shape[1], 0], [m.shape[1], m.shape[0]], [0, m.shape[0]]])
    Hm = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
    warped = cv2.warpPerspective(m, Hm, (W, H), borderValue=0)
    mask = cv2.warpPerspective(np.full_like(m, 255), Hm, (W, H)) > 0
    img[mask] = warped[mask]
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_tag_check_recovers_pose_and_a_camera_error():
    from pipeline.tag_check import check_tags, detect_tags

    T = _T_body_cam()
    top, size = 0.2385, 0.08
    imgs = [_render_tag(T, (0.30, 0.15), 0.0, size, top, 1), _render_tag(T, (0.30, -0.05), 0.0, size, top, 2)]
    img = np.minimum(imgs[0], imgs[1])
    obs = detect_tags(img, K, size, T)
    assert sorted(o.id for o in obs) == [1, 2]
    for o in obs:
        exp = (0.30, 0.15) if o.id == 1 else (0.30, -0.05)
        assert o.xyz_body[:2] == pytest.approx(exp, abs=0.003) and o.xyz_body[2] == pytest.approx(top, abs=0.004)
    ok = check_tags(obs, {1: (0.30, 0.15, obs[0].yaw_deg if obs[0].id == 1 else obs[1].yaw_deg),
                          2: (0.30, -0.05, obs[1].yaw_deg if obs[1].id == 2 else obs[0].yaw_deg)}, table_z=top)
    assert ok.ok, ok.reason
    # the tape says 8 mm further +x than the camera sees: the check fails and the correction finds it
    off = check_tags(obs, {o.id: (o.xyz_body[0] + 0.008, o.xyz_body[1], o.yaw_deg) for o in obs})
    assert not off.ok and off.correction["dx_mm"] == pytest.approx(8.0, abs=0.5) and off.correction["residual_mm"] < 0.5


def test_planner_contract_and_placed_check(box):
    from pipeline.box_perception import box_contract, placed_check

    d = box_contract(box)
    assert set(d) == {"centre_xyz", "yaw_rad", "inner_l_m", "inner_w_m", "wall_m", "floor_z", "rim_z"}
    assert d["inner_l_m"] < box.outer_lw_m[0] and d["floor_z"] < d["rim_z"]
    c = np.array(box.center_xy)
    inside = np.c_[c + np.random.default_rng(1).normal(0, 0.01, (200, 2)), np.full(200, box.floor_z + 0.012)]
    assert placed_check(box, inside)["inside"] is True
    outside = inside + [0.25, 0.0, -(box.floor_z - 0.2385)]
    assert placed_check(box, outside)["inside"] is False
    assert placed_check(box, None)["inside"] is None


def test_pickplace_api_on_a_recorded_capture_if_present():
    run = ROOT / "outputs" / "grasp_runs" / "20261126_174509"
    if not (run / "depth.npy").exists():
        pytest.skip("capture with a box not present")
    from pipeline import pickplace_perception as PP

    g = PP.box_geometry(run, "box_1", held_offset_m=0.0125)
    assert g["ok"] and set(PP.__dict__) and {"centre_xyz", "inner_l_m", "rim_z", "release_z"} <= set(g)
    assert g["floor_z"] < g["rim_z"] and g["release_mode"] in ("inside", "above_rim")
    rt = PP.table_init([run])
    assert not rt["ok"] and "need 3" in rt["reason"]
    pc = PP.placed_check(run, "remote control", "box")
    assert pc["inside"] is False and pc["margin_mm"] < 0     # the remote is on the table, outside the box
