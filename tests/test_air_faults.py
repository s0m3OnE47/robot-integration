"""Regressions for the review of 3bb57bb. Each fault that passed there must refuse here. No ROS graph, no robot."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pipeline import air_observation as obs, air_path as air, air_visibility as av, desk_verification as dv
from pipeline import hand_correction as hc, scene_guard, table_guard, unfold
from pipeline.air_collision import packages, run_checker
from pipeline.arm_release import BY_HAND
from pipeline.table_guard import DynamicTable, GuardError, StaticScene, fit_table
from scripts import observe_in_air as worker, preflight, verify_desk
from scripts.check_air_approach import START
from studio import real_pick
from tests import test_scene_guard as h
from tests.test_air_observation import target

ROOT = Path(__file__).resolve().parents[1]
EXP = scene_guard.load_expected_camera()
ZERO = dict(table_mm=dict(median=147., radius=1.), local_mm=dict(median=147., radius=1.), normal=[0., 0., 1.])
corrected = pytest.mark.skipif(hc.require_whole() != hc.CORRECTED, reason="air check requires corrected arm")


def desk_image(mm, slope=(0., 0.), T=EXP.T_body_cam):
    """Exact depth of a desk plane that is ``mm`` high at the middle of the patch, seen by a camera at T."""
    v, u = np.indices(EXP.shape)
    P = EXP.P1
    rays = np.stack([(u-P[0, 2])/P[0, 0], (v-P[1, 2])/P[1, 1], np.ones_like(u, float)], -1) @ T[:3, :3].T
    n = np.array([-slope[0], -slope[1], 1.])
    return (((np.array([.45, 0, mm/1000]) - T[:3, 3]) @ n) / (rays @ n)).astype(np.float32)


def measured(mm, **k):
    return dv.measure(desk_image(mm, **k), EXP.P1, EXP.T_body_cam)


# ---------------------------------------------------------------- F1: the arm must not hide the desk patch

def _meshes():
    """The installed description when this shell has the robot workspace sourced, else its sources next to the repo."""
    for find in (packages(installed=True), packages(Path.home() / "Projects/Work/openarm_ros2")):
        try:
            av.arm_shape(find)
            return find
        except (ImportError, LookupError, OSError, GuardError):
            continue
    return None


@pytest.fixture(scope="module")
def shape():
    find = _meshes()
    if find is None:
        pytest.skip("robot description meshes are not on this computer")
    return av.arm_shape(find)


def _table(mm=147):
    return air.table(replace(StaticScene.load(), measured=True), mm)


def _legs(x, y, turn=0., mm=147):
    T = target()
    T[2, 3] += (mm - 147) / 1000
    T[:3, :3] = _rot(2, turn) @ T[:3, :3]
    T[:2, 3] = x/1000, y/1000
    return air.plan(_table(mm), START, T)


@corrected
@pytest.mark.parametrize("x, y", [(250, 80), (300, 80), (300, 60)])
def test_a_remote_that_makes_the_arm_hide_the_desk_is_refused_with_advice(shape, x, y):
    with pytest.raises(GuardError, match="leg approach.*Nothing has moved.*175 to 200 mm to the robot"):
        av.check(EXP, shape, ZERO, START, _legs(x, y))


@corrected
def test_the_last_measured_remote_place_keeps_the_desk_in_view_on_the_whole_path(shape):
    legs = _legs(*(1000 * target()[:2, 3]))
    report = av.check(EXP, shape, ZERO, START, legs)
    assert report["samples"] == {leg.name: len(leg.q) + (leg.name == "unfold") for leg in legs[:5]}
    assert report["poses"] == 6 * sum(report["samples"].values()) and report["covers_return"]
    assert report["margin_mm"] == {"B": 25, "A": 20, "AB": 20}


@corrected
@pytest.mark.parametrize("x, y", [(200, 175), (300, 175), (200, 200), (300, 200)])
@pytest.mark.parametrize("turn, mm", [(-20, 147), (0, 142), (0, 152), (20, 147)])
def test_the_corners_of_the_advised_area_pass(shape, x, y, turn, mm):
    """Only the last leg depends on the place. It is checked at every sixth sample here, and at its end."""
    low = dict(ZERO, table_mm=dict(median=mm, radius=1.), local_mm=dict(median=mm, radius=1.))
    view = av.View(EXP, shape, low, START.jaw_mm)
    model = unfold.arm_model()
    residual = START.left - unfold.settled(model, START.held)
    leg = _legs(x, y, turn, mm)[4]
    for q in [*leg.q[::6], leg.q[-1]]:
        for pose in (unfold.settled(model, q), unfold.settled(model, q) + residual):
            for fit, links in model.fk_fits(pose).items():
                assert view.refusal(links, av.MARGIN_M[fit]) is None


def _hides(shape, legs, size, **bump):
    """Fits whose real arm hides the desk on the way above home, for one bad mix of joint errors and a moved camera."""
    view = av.View(EXP, shape, ZERO, START.jaw_mm)
    T = EXP.T_body_cam.copy()
    T[:3, :3] = _rot(2, bump.get("yaw", 0)) @ T[:3, :3]
    T[1, 3] += bump.get("left_mm", 0) / 1000
    view.back = np.linalg.inv(T)
    model = unfold.arm_model()
    error = size * np.array([-1, 1, 1, 1, -1, -1, -1])
    return {fit for q in legs[2].q[::6] for fit, links in model.fk_fits(unfold.settled(model, q) + error).items()
            if view.refusal(links, .001)}


@corrected
def test_joint_and_camera_errors_that_the_checks_let_through_do_not_hide_the_desk(shape, monkeypatch):
    """N1. With home 50 mm further out, as it was, these errors hid the desk, and the margin could not grow to cover them."""
    errors = [dict(size=.01, yaw=2.9), dict(size=.01, left_mm=9), dict(size=.02), dict(size=.02, yaw=2.9), dict(size=.02, left_mm=9)]
    now = _legs(250, 178)
    assert not any(_hides(shape, now, **e) for e in errors)
    monkeypatch.setattr(air, "HOME_XYZ", (.30, .30, .30))
    before = _legs(250, 178)
    assert "A" in _hides(shape, before, **errors[0]) and "A" in _hides(shape, before, **errors[1])
    with pytest.raises(GuardError, match="leg above_home"):          # and today's margin refuses that route
        av.check(EXP, shape, ZERO, START, before)


@corrected
def test_only_the_air_route_has_the_nearer_home():
    assert air.HOME_XYZ == (.25, .30, .30) and unfold.DEFAULT_HOME_XYZ == (.30, .30, .30)
    model = unfold.arm_model()
    for legs, mm in ((_legs(250, 178), 147), (_legs(250, 178, mm=152), 152)):
        assert np.allclose(1000 * model.tcp_pose(unfold.settled(model, legs[3].q[-1]))[:3, 3], [250, 300, 300], atol=1.5)
        assert np.array_equal(legs[6].q, legs[3].q[::-1])
    for path in [*(ROOT / "pipeline").glob("*.py"), *(ROOT / "scripts").glob("*.py"), *(ROOT / "studio").glob("*.py")]:
        code = path.read_text()
        assert path.name == "air_path.py" or not re.search(r"air(_path)?\.HOME_XYZ|from .*air_path import .*HOME_XYZ", code)


@corrected
@pytest.mark.parametrize("edge_mm", [100, 105, 107, 110])
def test_the_route_keeps_its_room_for_every_near_edge_that_the_tape_allows(edge_mm):
    from scripts.check_air_approach import moved_edge
    world = moved_edge(_table(152), edge_mm)
    box = world.table
    assert box.center[0] - box.size[0]/2 == pytest.approx(edge_mm/1000)
    assert box.center[0] + box.size[0]/2 == pytest.approx(_table().table.center[0] + _table().table.size[0]/2)
    report = air.verify(world, START, _legs(250, 178), lambda _scene, rows: len(rows), air=True)
    assert min(min(leg["room_mm"].values()) for leg in report["legs"].values()) > 60


@corrected
@pytest.mark.parametrize("edge_mm", [40, 42, 45, 50, 75])
def test_an_edge_near_the_robot_is_refused_with_the_arms_still_hanging(edge_mm):
    """One of the tape readings puts the lip at 42 mm. The hanging arms are then too near to the desk, even when it is low."""
    from scripts.check_air_approach import moved_edge
    with pytest.raises(GuardError, match="Stationary right arm too close to the table"):
        air.verify(moved_edge(_table(152), edge_mm), START, _legs(250, 178), lambda _scene, rows: len(rows), air=True)


@corrected
def test_a_changed_or_partial_round_trip_is_not_checked(shape):
    legs = _legs(250, 178)
    for bad in (legs[:5], [*legs[:9], replace(legs[9], q=legs[9].q + .01)]):
        with pytest.raises(GuardError, match="complete round trip"):
            av.check(EXP, shape, ZERO, START, bad)
    with pytest.raises(GuardError, match="Stopped"):
        av.check(EXP, shape, ZERO, START, legs, stopped=lambda: True)


def _box(size, step=.004):
    """A solid block of points as a stand-in for the hand. Needs no meshes."""
    axes = [np.arange(-s/2, s/2 + step/2, step) for s in size]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def _view(size=(.10, .10, .04), low=ZERO):
    return av.View(EXP, {"hand": _box(size)}, low, 80.)


def _at(x, y, z):
    T = np.eye(4)
    T[:3, 3] = x, y, z
    return {"hand": T}


def test_view_accepts_an_open_patch_and_refuses_a_covered_one():
    view = _view()
    assert view.refusal(_at(.25, .45, .40), .02) is None                         # far to the side
    assert view.refusal(_at(.45, 0, .30), .02)                                   # right above the patch
    eye = EXP.T_body_cam[:3, 3]
    between = eye + .5 * (np.array([.45, 0, .147]) - eye)
    assert abs(between[0] - .45) > .15 or between[2] > .3                       # in front of the camera, not on the desk
    assert _view((.2, .2, .04)).refusal(_at(*between), .02)


def test_the_margin_makes_the_view_stricter_and_never_looser():
    view = _view()
    places = np.linspace(.10, .45, 36)
    bare = [view.refusal(_at(.45, y, .30), .001) is not None for y in places]
    wide = [view.refusal(_at(.45, y, .30), .020) is not None for y in places]
    assert all(w or not b for b, w in zip(bare, wide)) and sum(wide) > sum(bare) and not all(wide)


def test_view_needs_a_measured_low_desk():
    for low in (dict(ZERO, normal=[0., 0.]), dict(ZERO, normal=[0., 0., float("nan")]),
                dict(ZERO, table_mm=dict(median=float("nan"), radius=1.))):
        with pytest.raises((GuardError, ValueError)):
            _view(low=low)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("row, col", [(0, 3), (2, 2)])
def test_view_refuses_a_pose_that_is_not_a_number(bad, row, col):
    """Such a pose lands nowhere in the picture, so without its own check it would count as an open view."""
    frames = _at(.25, .45, .40)
    assert _view().refusal(frames, .02) is None
    frames["hand"][row, col] = bad
    assert "not a number" in _view().refusal(frames, .02)
    assert "not a number" in _view().refusal({}, .02)


@corrected
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_view_check_refuses_a_path_that_is_not_a_number(bad):
    legs = _legs(250, 178)
    q = legs[2].q.copy()
    q[len(q) // 2, 3] = bad
    broken = [replace(leg, q=q if leg.name == "above_home" else q[::-1] if leg.name == "back_over_edge" else leg.q)
              for leg in legs]
    for start, path in ((START, broken), (replace(START, left=START.left * bad), legs), (replace(START, jaw_mm=bad), legs)):
        with pytest.raises(GuardError, match="not a number|round trip"):
            av.check(EXP, {"hand": _box((.1, .1, .04))}, ZERO, start, path)


# ---------------------------------------------------------------- F2: a second try must pass preflight

def _cloud(top, n=60000):
    g = np.random.default_rng(1)
    return np.c_[g.uniform(.15, .8, n), g.uniform(-.4, .4, n), top + g.normal(0, .0015, n)]


def _watch(tmp_path, monkeypatch, args):
    """The real watcher from start to Ctrl-C with one camera run in between. Returns the last table MoveIt was given."""
    spec = importlib.util.spec_from_file_location("publish_static_scene", ROOT / "scripts/publish_static_scene.py")
    pub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pub)
    live = tmp_path / "table_live.json"
    live.write_text("{}")                                                       # left by an earlier session
    for name, module in (("rclpy", NS(init=lambda: None, ok=lambda: False, shutdown=lambda: None)),
                         ("rclpy.node", NS(Node=lambda _n: NS(destroy_node=lambda: None))),
                         ("moveit_msgs", NS()), ("moveit_msgs.msg", NS(CollisionObject=NS(REMOVE=1)))):
        monkeypatch.setitem(sys.modules, name, module)
    moveit, ticks = [], []
    monkeypatch.setattr(StaticScene, "collision_objects", lambda self, *a: _snapshot(self))
    monkeypatch.setattr(pub, "LIVE_TABLE", live)
    monkeypatch.setattr(pub, "apply", lambda _node, objects: moveit.append(objects) or True)
    monkeypatch.setattr(pub, "live_ids", lambda *a, **k: {b.id for b in StaticScene.load().boxes})
    monkeypatch.setattr(pub, "newest_run", lambda _runs: Path("run_a" if len(ticks) < 2 else "run_b"))
    monkeypatch.setattr(pub, "fit_table_from_run", lambda _run, top: fit_table(_cloud(top + .0012), top))

    def tick(_s):
        ticks.append(1)
        if len(ticks) > 4:
            raise KeyboardInterrupt
    monkeypatch.setattr(pub, "time", NS(sleep=tick))
    assert pub.main(args) == 0
    return moveit[-1], live


def _snapshot(scene):
    return NS(boxes=[NS(id=b.id, center=tuple(b.center), size=tuple(b.size)) for b in scene.boxes], frame=scene.frame)


def _launch_args():
    line, = [l for l in (ROOT / "scripts/openarm_pick.zsh").read_text().splitlines()
             if "publish_static_scene.py" in l and not l.strip().startswith("#")]
    return line.split('.py"', 1)[1].replace("&", "").split()


def test_a_camera_run_does_not_move_the_table_and_a_second_try_passes(tmp_path, monkeypatch):
    assert _launch_args() == ["--watch"]
    scene, live = _watch(tmp_path, monkeypatch, _launch_args())
    text = h._scene_text(StaticScene.load(), frame="world", boxes=scene.boxes)
    for _attempt in range(2):
        assert h._check_world(monkeypatch, text, h._frames()) == []
    assert not live.exists(), "the guards would use another table than MoveIt"


def test_the_fault_itself_a_followed_table_is_still_refused(tmp_path, monkeypatch):
    """The 0.1 mm rule of preflight was not touched: with the old launch flag the same camera run ends in a refusal."""
    scene, live = _watch(tmp_path, monkeypatch, ["--watch", "--dynamic"])
    assert live.exists()
    text = h._scene_text(StaticScene.load(), frame="world", boxes=scene.boxes)
    assert h._check_world(monkeypatch, text, h._frames())


def test_a_leftover_live_table_of_another_height_never_wins(tmp_path):
    """Without the file the guards use the configured table, which is what the launcher puts into MoveIt."""
    cfg = StaticScene.load()
    guards = table_guard.LiveScene(live=tmp_path / "gone.json").get()
    assert guards.table_top_z == cfg.table_top_z and guards.table.center == cfg.table.center
    assert DynamicTable(StaticScene.load()).scene.table_top_z == cfg.table_top_z


# ---------------------------------------------------------------- F3: a turned or shifted camera

def _rot(axis, deg):
    a, k = np.radians(deg), np.eye(3)[axis]
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _bumped(yaw=0., d=(0., 0., 0.)):
    T = EXP.T_body_cam.copy()
    T[:3, :3] = _rot(2, yaw) @ T[:3, :3]
    T[:3, 3] += np.asarray(d) / 1000
    return T


@pytest.mark.parametrize("bump", [dict(yaw=4.), dict(yaw=-4.), dict(yaw=5.), dict(d=(30, 0, 0)), dict(d=(-30, 0, 0)),
                                  dict(d=(0, 30, 0)), dict(d=(0, -30, 0))])
def test_a_camera_bump_the_desk_check_cannot_see_is_refused_by_the_tape(bump):
    """A turn below 3 degrees moves the remote by less than 10 mm and stays unseen."""
    T = _bumped(**bump)
    ref = dv.gate_frames([measured(247 + n) for n in (0, .4, -.4, .8, -.8)])
    dv.gate_frames([measured(147 + n, T=T) for n in (0, .4, -.4, .8, -.8)], ref)       # the desk height sees nothing
    scene = replace(StaticScene.load(), measured=True)
    real, seen = target(), target()
    real[2, 3] = seen[2, 3] = .16
    seen[:3, 3] = (EXP.T_body_cam @ np.linalg.inv(T) @ real[:, 3])[:3]
    tape = dict(obs.place(scene, real), measured_before_power=True)
    assert obs.compare_place(obs.place(scene, real), tape)["distance_mm"] == 0
    with pytest.raises(GuardError, match="same spot"):
        obs.compare_place(obs.place(scene, seen), tape)


# ---------------------------------------------------------------- F4: what the ruler can and cannot show

def test_the_document_does_not_claim_that_the_ruler_finds_every_camera_height_error():
    room = dict(outer=140., inner=140., motor=250.)
    # The prediction uses the camera's own desk height, so an arm error of the same sign hides a camera error.
    assert obs.compare({k: v + 20 for k, v in room.items()}, {k: v + 12 for k, v in room.items()})["within_10_mm"]
    text = " ".join((ROOT / "docs/AIR_OBSERVATION.md").read_text().split())
    assert "do not depend on the camera" not in text and "A camera height error above 10 mm shows there" not in text
    assert "can hide a camera height error" in text


# ---------------------------------------------------------------- F6: tilt in the live check

def _station(tmp_path, monkeypatch, low=ZERO):
    monkeypatch.setattr(worker, "LIVE", tmp_path)
    w = h._fake_station(tmp_path, EXP, h.live_params())
    if low:
        w.require_low_desk(low)
    return w


def _write(tmp_path, seq, mm, **k):
    h.write_live_scene(tmp_path / "scene.npz", EXP, h.live_params(), seq, time.time(), depth=desk_image(mm, **k))


@pytest.mark.parametrize("deg, ok", [(0, True), (.8, True), (1.2, False), (3., False), (-3., False)])
@pytest.mark.parametrize("axis", [0, 1])
def test_live_check_refuses_a_tilting_desk(tmp_path, monkeypatch, deg, ok, axis):
    w = _station(tmp_path, monkeypatch)
    slope = [0., 0.]
    slope[axis] = np.tan(np.radians(deg))
    _write(tmp_path, 1, 147, slope=slope)
    if ok:
        w.check_scene()
    else:
        with pytest.raises(GuardError, match="tilt changed"):
            w.check_scene()


def test_live_tilt_limit_is_absolute_as_well_and_missing_tilt_refuses():
    leaning = dict(ZERO, normal=[-np.tan(np.radians(1.5)), 0., 1.])
    dv.check_low_frame(measured(147, slope=(np.tan(np.radians(1.6)), 0)), leaning)
    with pytest.raises(GuardError, match="tilt changed"):
        dv.check_low_frame(measured(147, slope=(np.tan(np.radians(2.1)), 0)), leaning)
    good = measured(147)
    for key in ("tilt_deg", "slope"):
        with pytest.raises(GuardError, match="Incomplete low desk tilt"):
            dv.check_low_frame({k: v for k, v in good.items() if k != key}, ZERO)
    with pytest.raises(GuardError, match="Incomplete low desk tilt"):
        dv.check_low_frame(good, {k: v for k, v in ZERO.items() if k != "normal"})
    with pytest.raises(GuardError, match="tilt changed"):
        dv.check_low_frame(dict(good, tilt_deg=float("nan")), ZERO)


# ---------------------------------------------------------------- F7: Stop and the low window during slow steps

class Slow:
    """Work that would go on for a long time. ``ended`` says how the watcher left it."""

    def __init__(self, before=lambda: None):
        self.before, self.free = before, threading.Event()

    def __call__(self, *a, **k):
        self.before()
        self.free.wait(20)
        return "late"


def _refused_early(call, match, slow):
    start = time.monotonic()
    try:
        with pytest.raises(GuardError, match=match):
            call()
        assert time.monotonic() - start < 5, "only noticed when the slow step was over"
    finally:
        slow.free.set()


STEPS = {"capture": lambda w: w.frames(), "target": lambda w: w.target(147.), "planning": lambda w: w.watched(w.slow)}


@pytest.fixture(params=STEPS)
def step(request, tmp_path, monkeypatch):
    """A station in one of the three slow steps, with the slow part replaced."""
    def make(before=lambda: None, low=ZERO):
        w = _station(tmp_path, monkeypatch, low)
        _write(tmp_path, 1, 147)
        w.slow = Slow(before)
        w.session = None
        monkeypatch.setattr(verify_desk, "capture", w.slow)
        monkeypatch.setattr("pipeline.perception_client.warm_capture_detail", w.slow)
        return w, lambda: STEPS[request.param](w)
    make.name = request.param
    return make


@pytest.mark.parametrize("low", [ZERO, None])
def test_stop_is_seen_during_every_slow_step(step, low):
    pressed = threading.Event()
    w, call = step(pressed.set, low)
    w.stopped = pressed.is_set
    _refused_early(call, "Stopped", w.slow)
    assert w.done.is_set()                      # work that looks at Stop itself ends too


def test_a_rising_desk_is_seen_during_every_slow_step(step, tmp_path):
    w, call = step(lambda: _write(tmp_path, 2, 247))
    _refused_early(call, "low phase", w.slow)


def test_a_lost_camera_is_seen_while_planning(tmp_path, monkeypatch):
    w = _station(tmp_path, monkeypatch)
    _write(tmp_path, 1, 147)
    slow = Slow((tmp_path / "scene.npz").unlink)
    _refused_early(lambda: w.watched(slow), "Lost Studio|missing|no fresh", slow)


def test_after_the_remote_capture_a_new_picture_must_confirm_the_desk(tmp_path, monkeypatch):
    """The camera worker sends no live picture while it captures the remote, so the first one afterwards decides."""
    w = _station(tmp_path, monkeypatch)
    _write(tmp_path, 1, 147)
    monkeypatch.setattr(w, "_target", lambda _mm: "where")
    threading.Timer(.8, lambda: _write(tmp_path, 2, 147.5)).start()
    assert w.target(147.) == "where"
    threading.Timer(.8, lambda: _write(tmp_path, 3, 160)).start()
    with pytest.raises(GuardError, match="low phase"):
        w.target(147.)
    clock = iter(np.arange(0, 1000, 3.))
    w = _station(tmp_path, monkeypatch)
    _write(tmp_path, 4, 147)
    monkeypatch.setattr(w, "_target", lambda _mm: "where")
    monkeypatch.setattr(worker, "time", NS(monotonic=lambda: next(clock), time_ns=time.time_ns, sleep=lambda _s: None))
    with pytest.raises(GuardError, match="No live camera picture"):
        w.target(147.)


def test_the_remote_capture_itself_must_show_the_confirmed_low_desk(tmp_path, monkeypatch):
    w = _station(tmp_path, monkeypatch)
    w.session = NS(settings=(None, None, EXP.P1.tolist()))
    monkeypatch.setattr("pipeline.perception_client.warm_capture_detail",
                        lambda *a, **k: dict(frame_ts=time.time(), run_dirs=[str(tmp_path)]))
    monkeypatch.setattr(worker.air, "from_capture", lambda *_: "where")
    for slope, ok in ((0, True), (np.tan(np.radians(3)), False)):
        monkeypatch.setattr("pipeline.calib.load_capture_depth",
                            lambda _run, s=slope: (desk_image(147, slope=(s, 0)), h.live_params()))
        if ok:
            assert w._target(147.) == "where"
        else:
            with pytest.raises(GuardError, match="tilt changed"):
                w._target(147.)


def test_errors_of_the_watched_work_come_back_unchanged(tmp_path, monkeypatch):
    w = _station(tmp_path, monkeypatch, None)

    def broken():
        raise GuardError("Desk is not stationary")
    with pytest.raises(GuardError, match="not stationary"):
        w.watched(broken)
    assert w.watched(lambda: 7) == 7


@pytest.mark.parametrize("mode, raised, said", [("air", True, True), ("air", False, False), ("full", True, False), ("full", False, False)])
def test_only_a_raised_arm_of_this_mode_gets_the_desk_warning(mode, raised, said):
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [])
    rp.state.update(mode=mode, raised=raised)
    text = rp._unwatched()
    assert ("arm falls if the robot software or the arm power goes off" in text) == raised == bool(text)
    assert ("desk height is no longer watched" in text and "Nobody moves the desk" in text and BY_HAND in text) == said


def test_there_is_one_by_hand_way_and_it_takes_two_people():
    """A Stop, a refusal and the docs must not say different things (review of 10b07f6, M2)."""
    for words in ("two people", "never under it", "another person switches the arm power off", "Leave the arm power off until",
                  "probably refuse", "both arms hang", "zsh scripts/teardown.sh", "Clear the open Stop"):
        assert words in BY_HAND, words
    for path in (*(ROOT / "studio").glob("*.py"), *(ROOT / "studio/static").glob("*.*"), *(ROOT / "pipeline").glob("air_*.py")):
        assert "one person" not in path.read_text(errors="replace"), path
    rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [])
    rp.state.update(mode="air_down", raised=True)
    rp.fail("The left jaw is under 84 mm")                   # any refusal in Studio itself, not only a missing way down
    assert rp.state["message"].count(BY_HAND) == 1


def test_the_stop_itself_puts_that_warning_on_the_page(monkeypatch):
    for confirmed in (True, False):
        rp = real_pick.RealPick(lambda *_: None, lambda: None, checks=lambda: [])
        monkeypatch.setattr(rp, "_set_latch", lambda why, r=rp: r.state.update(latch=True))
        monkeypatch.setattr(rp, "_clear_latch", lambda *a, r=rp: r.state.update(latch=False))
        monkeypatch.setattr(rp, "_helper_alive", lambda: True)
        monkeypatch.setattr(rp, "_discard_helper", lambda: None)
        monkeypatch.setattr(rp, "_ask_stop", lambda r=rp, c=confirmed: dict(kind="stop", confirmed=c, answer=r._stop_token))
        rp.state.update(mode="air", raised=True, phase="waiting", latch=True)
        rp.stop()
        assert "desk height is no longer watched" in rp.state["message"], rp.state
        assert rp.state["message"].count("arm falls if the robot software or the arm power goes off") == 1
        assert rp.state["phase"] == ("stopped" if confirmed else "failed")


PULSE = "import sys, time; sys.stdin.read(); open(sys.argv[1], 'w').write(str(__import__('os').getpid())); time.sleep(60)"


def _gone(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def _until(true, what):
    end = time.monotonic() + 10
    while not true():
        assert time.monotonic() < end, what
        time.sleep(.02)


def test_stop_ends_the_collision_program_at_once(tmp_path):
    mark = tmp_path / "pid"
    started = time.monotonic()
    with pytest.raises(GuardError, match="Stopped"):
        run_checker([sys.executable, "-c", PULSE, mark], "x\n" * 300000, lambda: mark.exists() and mark.stat().st_size > 0)
    assert time.monotonic() - started < 10 and _gone(int(mark.read_text()))
    with pytest.raises(GuardError, match="too long"):
        run_checker([sys.executable, "-c", PULSE, mark], "x", lambda: False, timeout_s=.5)
    assert run_checker([sys.executable, "-c", "import sys; print(len(sys.stdin.read())); sys.exit(3)"], "x" * 500000,
                       lambda: False)[:2] == (3, "500000\n")


LATE = ("import os, stat, sys, time; time.sleep(.5); d = sys.stdin.read(); "        # first answers after a few timeouts
        "print(len(d), d[-4:], stat.S_ISREG(os.fstat(0).st_mode))")
PY310 = next((str(p) for r in (ROOT, Path.home() / "Projects/Work/robot-integration")               # what Studio runs on
              if (p := r / "Grounded-SAM-2/.venv/bin/python").exists()), None)


def test_a_large_input_reaches_a_slow_collision_program_whole():
    # A file, not a pipe: nothing is left to send when a wait times out, on any Python.
    assert run_checker([sys.executable, "-c", LATE], "x" * 3_000_000 + "last", lambda: False) == (0, "3000004 last True\n", "")


@pytest.mark.skipif(not PY310, reason="needs Studio's own Python")
def test_a_large_input_and_stop_under_python_3_10(tmp_path):
    """Review of 1397ec9, L1: there the program got only the first part of the input."""
    code = ("import os, sys, time; assert sys.version_info[:2] == (3, 10)\n"
            "from pipeline.air_collision import run_checker; from pathlib import Path\n"
            "print(run_checker([sys.executable, '-c', sys.argv[1]], 'x' * 3000000 + 'last', lambda: False))\n"
            "mark = Path(sys.argv[3]); start = time.monotonic()\n"
            "try: run_checker([sys.executable, '-c', sys.argv[2], mark], 'x' * 3000000, lambda: mark.exists() and mark.stat().st_size)\n"
            "except Exception as e: print(e, time.monotonic() - start < 10)")
    mark = tmp_path / "pid"
    r = subprocess.run([PY310, "-c", code, LATE, PULSE, str(mark)], cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert "(0, '3000004 last True\\n', '')" in r.stdout, r.stdout + r.stderr
    assert "Stopped" in r.stdout and r.stdout.rstrip().endswith("True") and _gone(int(mark.read_text())), r.stdout


def test_the_collision_program_dies_with_a_killed_worker(tmp_path):
    """Studio's Stop kills the worker outright, so nothing in the worker can clean up."""
    mark = tmp_path / "pid"
    code = ("import sys, threading; from pipeline.air_collision import run_checker\n"
            "t = threading.Thread(target=run_checker, args=([sys.executable, '-c', sys.argv[1], sys.argv[2]], 'x', lambda: False))\n"
            "t.start(); t.join()")
    parent = subprocess.Popen([sys.executable, "-c", code, PULSE, str(mark)], cwd=ROOT)
    try:
        _until(lambda: mark.exists() and mark.stat().st_size > 0, "the stand-in never started")
        child = int(mark.read_text())
        assert not _gone(child)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(5)
        _until(lambda: _gone(child), "the collision program outlived the worker")
    finally:
        parent.kill()


def test_the_worker_hands_its_stop_to_the_collision_check(monkeypatch):
    seen = {}
    monkeypatch.setattr(worker, "paired", lambda scene, rows, **k: seen.update(k) or len(rows))
    w = object.__new__(worker.StudioStation)
    w.done, w.parent = threading.Event(), os.getppid()
    assert w.collisions(None, [1, 2]) == 2 and seen["stopped"]() is False
    w.done.set()
    assert seen["stopped"]() is True


# ---------------------------------------------------------------- hand-run tools do not measure the desk

def test_hand_run_tools_say_which_desk_height_they_assume(tmp_path):
    said = table_guard.unmeasured_desk(table_guard.LiveScene(live=tmp_path / "gone.json"))
    assert "247 mm" in said and "display at 946 mm" in said and "do not go on" in said
    assert "946" not in table_guard.unmeasured_desk(air.table(replace(StaticScene.load(), measured=True), 300))
    assert not re.search("STOP|REFUS|FAIL|GO ", said), "Studio reads these words as something else"
    for name, moves in dict(fold_arm="run_fold(executor, guard", bend_elbow="return run(Arm()", fiducial_calib="mc.run_collect(ex",
                            goto_zero="if not go(", droop_sweep="if not go(", droop_sweep_fk="if not go(",
                            joint_probe="and not go(", openarm_smoke_move="if not go(",
                            table_touchoff="if not go(").items():
        code = (ROOT / f"scripts/{name}.py").read_text()
        assert code.index("(unmeasured_desk(") < code.index(moves), name


@pytest.mark.parametrize("name, args", [("joint_probe", ["--arm", "left"]), ("openarm_smoke_move", ["--arm", "left"])])
def test_the_height_is_said_before_the_question_for_go(monkeypatch, capsys, name, args):
    """And the question comes before they even join the robot network."""
    class Asked(Exception): pass

    def ask(*_a, **_k):
        assert "247 mm" in capsys.readouterr().out
        raise Asked

    class Any(types.ModuleType):
        def __getattr__(self, n):
            if n.startswith("__"):
                raise AttributeError(n)
            return type(n, (), {})

    for m in ("rclpy", "rclpy.node", "rclpy.action", "rclpy.duration", "rclpy.qos", "rclpy.executors", "sensor_msgs", "sensor_msgs.msg",
              "control_msgs", "control_msgs.msg", "control_msgs.action", "trajectory_msgs", "trajectory_msgs.msg",
              "action_msgs", "action_msgs.msg", "builtin_interfaces", "builtin_interfaces.msg"):
        monkeypatch.setitem(sys.modules, m, Any(m))
    sys.modules["rclpy"].init = lambda *_a: pytest.fail("joined before GO")
    monkeypatch.delenv("OPENARM_NO_MOTION")
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", ask)
    spec = importlib.util.spec_from_file_location(f"{name}_said", ROOT / f"scripts/{name}.py")
    tool = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tool)
    spec.loader.exec_module(tool)
    with pytest.raises(Asked):
        tool.main(args)


def test_executing_an_instruction_without_a_measured_desk_is_refused(monkeypatch, tmp_path, capsys):
    from pipeline import pickup_guard
    from scripts import run_instruction
    monkeypatch.setattr(pickup_guard, "blocked", lambda _arm: False)       # look past the pickup lock
    monkeypatch.setattr(run_instruction, "OUT_ROOT", tmp_path / "runs")
    assert run_instruction.main(["go to the home position", "--execute"]) == 2
    assert "--run-table" in capsys.readouterr().out and not (tmp_path / "runs").exists()


# ---------------------------------------------------------------- F8: a slow /tf sender

def test_a_slash_in_front_of_the_moving_frame_name_does_not_hide_it(monkeypatch):
    code = (ROOT / "scripts/preflight.py").read_text()
    assert 'child_frame_id.lstrip("/")' in code


@pytest.mark.parametrize("period", [1., 3., 5.])
def test_a_slow_second_sender_is_heard(monkeypatch, period):
    """The real reader on a stand-in clock and message source: one static answer at once, then /tf every ``period``."""
    clock = [0.]
    subs = {}

    class Executor:
        def __init__(self, **_k): self.sent = 0

        def add_node(self, _n): pass

        def spin_once(self, timeout_sec):
            clock[0] += timeout_sec
            if clock[0] > .2 and "done" not in subs:
                subs["done"] = True
                subs["/robot_description"](NS(data="<robot/>"))
                T = NS(translation=NS(x=0, y=0, z=0), rotation=NS(x=0, y=0, z=0, w=1))
                subs["/tf_static"](NS(transforms=[NS(header=NS(frame_id="world"), child_frame_id="openarm_body_link0",
                                                     transform=T)]))
            if clock[0] > .3 + period * (self.sent + 1):             # just missed one before listening began
                self.sent += 1
                subs["/tf"](NS(transforms=[NS(child_frame_id="/openarm_body_link0")]))

        def shutdown(self, **_k): pass

        def remove_node(self, _n): pass

    node = NS(create_subscription=lambda _t, topic, fn, _q: subs.__setitem__(topic, fn), destroy_node=lambda: None,
              count_publishers=lambda _t: 1)

    class Any_(NS):
        def __getattr__(self, _k): return Any_()

        def __call__(self, *a, **k): return Any_()
    ctx = NS(init=lambda *a, **k: None, shutdown=lambda *a, **k: None, try_shutdown=lambda *a, **k: None, ok=lambda: True)
    mods = {"rclpy": NS(init=lambda *a, **k: None, shutdown=lambda *a, **k: None, create_node=lambda *a, **k: node),
            "rclpy.context": NS(Context=lambda: ctx), "rclpy.node": NS(Node=lambda *a, **k: node),
            "rclpy.executors": NS(SingleThreadedExecutor=Executor), "rclpy.qos": NS(DurabilityPolicy=Any_(), QoSProfile=Any_()),
            "std_msgs": NS(), "std_msgs.msg": NS(String=str), "tf2_msgs": NS(), "tf2_msgs.msg": NS(TFMessage=str)}
    for name, members in mods.items():
        module = types.ModuleType(name)                            # a real module: Qt's import hook reads these too
        module.__dict__.update(vars(members))
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(preflight.time, "monotonic", lambda: clock[0])
    assert preflight.read_live_frames()["moving"] == {"openarm_body_link0"}


# ---------------------------------------------------------------- the page

def test_the_page_asks_for_tape_readings_from_before_power_and_names_the_same_place():
    page = " ".join((ROOT / "studio/static/index.html").read_text().split())
    script = (ROOT / "studio/static/app.js").read_text()
    for name in (*obs.PLACE, "tapeYes", "airPlace", "handYes", "airHand"):
        assert page.count(f'id="{name}"') == 1 and name in script
    assert "measured_before_power" in script and "With the motors still off, measure with a tape" in page
    for text in ("100 to 190 mm from the", "175 to 200 mm to the", "long side pointing straight away from the robot"):
        assert text in page and text in av.ADVICE


def test_the_worker_sends_the_page_no_place_before_the_answer(tmp_path, monkeypatch, capsys):
    """What the worker prints is all the page can know. Checked on the real prompt, not on a stand-in."""
    w = _station(tmp_path, monkeypatch)
    _write(tmp_path, 1, 147)
    monkeypatch.setattr(w, "check_scene", lambda: None)
    monkeypatch.setattr(worker.secrets, "token_hex", lambda _n: "tok")
    monkeypatch.setattr(worker.select, "select", lambda r, *_: (r, [], []))
    monkeypatch.setattr(worker.sys, "stdin", NS(readline=lambda: json.dumps(dict(token="tok", data={}))))
    w.ask("place", "text", {})
    assert json.loads(capsys.readouterr().out.removeprefix("AIR ")) == dict(stage="place", text="text", token="tok")
    script = (ROOT / "studio/static/app.js").read_text()
    assert "place_mm" not in script and "place_mm" not in (ROOT / "pipeline/air_observation.py").read_text()


def test_the_page_asks_about_the_left_hand_before_the_first_go():
    page = " ".join((ROOT / "studio/static/index.html").read_text().split())
    script = (ROOT / "studio/static/app.js").read_text()
    assert "30 mm or more sideways from the left hand, neither towards the right arm nor away from it" in page
    assert "left_hand_clear: true" in script and "$('handYes').checked = false" in script
    text = " ".join((ROOT / "docs/AIR_OBSERVATION.md").read_text().split())
    assert "wrist camera" in text and "The right arm is not drawn" in text
