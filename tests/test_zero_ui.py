"""Offline V1 visual regression checks. No controller, camera, or hardware."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import zero_guide as guide

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPalette  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pipeline import zero_gui as gui, zero_view as view  # noqa: E402


@pytest.fixture(scope="module")
def app():
    yield gui.QApplication.instance() or gui.QApplication([])


@pytest.fixture(autouse=True)
def no_real_clean_up(monkeypatch):
    """A test must never stop the real robot software or touch the bus."""
    monkeypatch.setattr(gui.arm_release, "needs", lambda iface: [])
    monkeypatch.setattr(gui.arm_release, "prepare", lambda *a, **k: pytest.fail("Unexpected clean-up"))


@pytest.fixture(params=["left", "right"])
def window(app, request, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "LimpReader", lambda *a: pytest.fail("Unexpected bus access"))
    w = gui.Window(request.param, out=tmp_path)
    w.resize(1220, 858)
    w.show()
    app.processEvents()
    yield w
    w.close()


def test_housings_are_not_joint_numbers_or_child_covers(window):
    m = window.model
    arm = m.arm
    prefix = f"openarm_{arm}_"
    v = window.view
    q = guide.hanging(m)
    frames = m.fk(q)
    # Independent installed V1 body-frame centres in mm, from the motor cylinders.
    expected = np.array([[0, 61.5, 697], [0, 152.5, 697], [0, 152.5, 602.5],
                         [0, 152.5, 477], [3.6, 152.5, 404.1], [7, 152.5, 336.2],
                         [10.8, 152.5, 261.3], [14.2, 152.5, 193.9]])
    if arm == "right":
        expected[:, 1] *= -1
    for j, index in enumerate((0, 1, 3, 3, 4, 5, 6, 7), 1):
        owner, mask = v.housings[j]
        assert owner == prefix + f"link{index}"
        assert mask.any()
        assert np.allclose(view.motor_centre(frames, arm, j)*1000, expected[j-1], atol=.2)
        assert all(link.startswith(prefix) for link in v.driven[j])
        assert prefix+"hand" in v.driven[j] if j < 8 else prefix+"hand" not in v.driven[j]
    assert not (v.housings[3][1] & v.housings[4][1]).any()
    assert prefix+"link2" in v.driven[2] and prefix+"link1" not in v.driven[2]
    assert prefix+"link6" in v.driven[6] and prefix+"link5" not in v.driven[6]
    assert v.driven[8] == {prefix+"left_finger", prefix+"right_finger"}


def test_hd_visual_view_matches_annotation_projection(window, app):
    v = window.view
    assert v._hd is not None and v._hd_error is None
    assert len(v.mesh_data["camera_head"][1]) > 5000
    import math
    q = guide.hanging(window.model)
    frames = view.display_frames(window.model, q, 0.)
    active = f"openarm_{window.model.arm}_"
    sign = 1 if window.model.arm == "left" else -1
    yaw, pitch = sign*.60, .24
    c, s, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    basis = np.array([[-s, c, 0], [sp*c, sp*s, -cp], [cp*c, cp*s, sp]])
    scale, shift = 900., np.array([300., 260.])
    width, height = 600, 520
    transforms = {name: frames[name] if name.startswith(active) else v.idle[name]
                  for name in v.mesh_data}
    image = v._hd.render(width, height, basis, scale, shift, transforms, active,
                         set(), None, 0)
    assert image is not None
    rgba = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        height, image.bytesPerLine())[:, :width*4].reshape(height, width, 4)
    ys, xs = np.where(rgba[:, :, 3] > 20)
    expected = np.vstack([
        (pts @ frames[name][:3, :3].T + frames[name][:3, 3]
         if name.startswith(active) else
         pts @ v.idle[name][:3, :3].T + v.idle[name][:3, 3])
        for name, (pts, _, _, _) in v.mesh_data.items()
    ]) @ basis[:2].T * scale + shift
    lo = np.clip(expected.min(0), [1, 1], [width-1, height-1])
    hi = np.clip(expected.max(0), [1, 1], [width-1, height-1])
    assert np.allclose([xs.min(), ys.min(), xs.max(), ys.max()],
                       [lo[0], lo[1], hi[0], hi[1]], atol=2.5)


def test_j2_single_outward_then_supported_inward(window):
    rows = [r for r in window.rows if r.joint == 2 and r.kind == "move"]
    assert [r.key for r in rows] == ["move2", "move3"]
    a, b = [r.target[1]-window.model.guide_rest[1] for r in rows]
    assert a*b > 0 and abs(a) > abs(b) > 0
    assert "outward" in rows[0].title and "inward" in rows[1].title
    assert window.rows.index(rows[1]) == window.rows.index(rows[0])+1


def test_arm_view_uses_the_selected_step_and_gripper_travel(window, app):
    w = window
    side = w.model.arm
    for j, b in enumerate(w.motors, 1):
        b.click()
        app.processEvents()
        assert w.view.joint == j == w.rows[w.index].joint
        assert w.motors[j-1].isChecked()
        frame = w.view.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
        bgr = np.frombuffer(frame.constBits(), dtype=np.uint8).reshape(frame.height(), frame.width(), 4)
        blue, green, red = bgr[65:-45, :, :3].astype(int).transpose(2, 0, 1)
        # Require rendered housing and driven surface below the legend.
        assert ((red > 145) & (red > 1.5*green) & (blue < 75)).sum() > 100
        assert ((green > 80) & (blue > 75) & (green > 2*red)).sum() > 100
    assert w.rows[w.index].key == "close8"
    w.stop_jump.click()
    assert w.rows[w.index].key == "open8"
    for f in (0., .5, 1.):
        w.preview(fraction=f)
        pose = view.display_frames(w.model, w.view.target, w.view.grip)
        left, right = [pose[f"openarm_{side}_{dir}_finger"][:3, 3] for dir in ("left", "right")]
        assert np.linalg.norm(left-right) == pytest.approx(.010+.088*f)
    w.next.click()
    w.preview(fraction=1.)
    assert w.view.grip == 0.


def test_navigation_jumps_do_not_manufacture_readings(window):
    w = window
    w.next.click()
    w.motors[1].click()
    w.stop_jump.click()
    assert w.rows[w.index].key == "fixture2" and w.view.dial
    w.skip.click()
    assert w.rows[w.index].key == "fixture4"
    w.partial.click()
    assert w.summary["status"] == "INCOMPLETE"
    assert list(w.data) == ["base"] and not w.confirmed
    assert w.summary["software_offset_rad"] is None
    w.retry.click()
    assert w.rows[w.index].key == "fixture4"


def test_full_range_steps_play_on_the_whole_mounted_robot(window, app):
    """2026-12-27: these steps showed a lone housing, so nobody could tell what to do."""
    w = window
    lo, hi = guide.endpoint_references(w.model)
    for i, step in enumerate(w.rows):
        w.jump_to(i)
        assert w.view.joint == step.joint
        if step.fixture:
            j = step.joint-1
            assert w.view.dial == (lo[j], hi[j], w.examples[f"fixture{step.joint}"][j])
            assert w.demo.isEnabled() and not w.closeup.isChecked()
            w.play()
            assert w.animation.isActive()
            w.play()
            begin = step.start if step.start is not None else w.rows[i-1].target
            for f, pose in ((0., begin), (1., step.target)):
                w.preview(fraction=f)
                assert np.allclose(w.view.target, pose), (step.key, f)
            if step.kind == "fixture":               # the way there goes around the desk, not straight
                w.preview(fraction=.5)
                assert not np.allclose(w.view.target, (begin+step.target)/2, atol=.05)
        else:
            assert w.view.dial is None
        if step.kind in ("low", "high"):
            assert "Operating limit" in w.ref.text()
            assert ("Design reference" in w.ref.text()) == (
                w.model.arm == "right" or step.key in ("low1", "low2", "high2"))


def test_dark_desktop_still_gets_light_menus_and_visible_checks(app, tmp_path):
    dark = QPalette()
    dark.setColor(QPalette.ColorRole.Base, QColor("black"))
    dark.setColor(QPalette.ColorRole.Text, QColor("blue"))
    app.setPalette(dark)
    w = gui.Window("right", True, tmp_path)
    w.show()
    app.processEvents()
    for choice in (w.jump, w.viewmenu, w.side):
        palette = choice.view().palette()
        assert palette.base().color().lightness() > 225
        assert palette.text().color().lightness() < 100
        assert palette.highlightedText().color().lightness() > 225
    check = w.checks[0]
    before = check.grab().toImage()
    check.click()
    assert check.grab().toImage() != before
    assert w.reader is None and not w.start.isEnabled()
    w.close()


def test_ik_preview_undo_and_failed_target(window):
    w = window
    w.tab.click()
    w.lock.setChecked(True)
    for delta in ([0, 0, 10], [10, 0, 10], [30, 0, 20]):
        initial = w.lab_q.copy()
        original_pose = w.model.tcp_pose(initial)
        w.set_goal(w.current_xyz()+delta)
        w.solve.click()
        assert np.linalg.norm(w.goal()-w.current_xyz()) < .1
        assert np.linalg.norm(original_pose[:3, :3]-w.model.tcp_pose(w.lab_q)[:3, :3]) < .001
        assert w.undo.isEnabled()
        w.undo.click()
        assert np.allclose(w.lab_q, initial)
    w.example_goal()
    goal = w.goal().copy()
    w.nudges[1][0].click()
    assert np.allclose(w.goal()-goal, [0, -10, 0])
    initial = w.lab_q.copy()
    w.set_goal([1400, 1200, 1350])
    w.solve.click()
    assert "No solution" in w.answer.text()
    assert np.array_equal(w.lab_q, initial)
    w.side.setCurrentIndex(1-w.side.currentIndex())
    assert w.lab and not w.undo.isEnabled()
    assert np.allclose(w.goal(), w.current_xyz(), atol=.006)


@pytest.mark.parametrize("plane,hidden", [(1, 0), (2, 1), (3, 2)])
def test_click_target_keeps_hidden_axis(window, app, plane, hidden):
    w = window
    w.tab.click()
    w.viewmenu.setCurrentIndex(plane)
    app.processEvents()
    initial = w.lab_q.copy()
    goal = w.goal().copy()
    QTest.mouseClick(w.view, Qt.MouseButton.LeftButton, pos=w.view.rect().center())
    assert w.goal()[hidden] == goal[hidden]
    assert np.linalg.norm(w.goal()-goal) > 10
    assert np.array_equal(w.lab_q, initial)


def test_confirmation_is_per_observation_and_rechecked_at_capture(app, tmp_path, monkeypatch):
    w = gui.Window("right", True, tmp_path)
    now = [0.]
    monkeypatch.setattr(gui.time, "monotonic", lambda: now[0])
    reader = SimpleNamespace(read_all=lambda: w.examples[w.rows[w.index].key], close=lambda: None)
    monkeypatch.setattr(gui, "LimpReader", lambda iface: reader)
    for c in w.checks:
        c.click()
    w.start.click()
    for step in w.rows:
        for _ in range(8):
            now[0] += .11
            w.poll()
        if step.confirmation:
            assert not w.confirm.isChecked() and not w.next.isEnabled()
            w.confirm.click()
            now[0] += .11
            w.poll()
            assert w.next.isEnabled()
        w.next.click()
        if step.key == "open8":
            break
    assert w.confirmed == {"close8", "open8"}
    assert not w.confirm.isChecked()
    w.previous()
    assert w.confirmed == {"close8"} and "open8" not in w.data
    w.disconnect()
    assert not w.confirm.isChecked() and w.reader is None
    w.close()


def test_a_refused_connection_says_why_next_to_the_button(app, tmp_path, monkeypatch):
    """2026-12-27: a bring-up was still running, and Connect seemed to do nothing."""
    monkeypatch.setattr("pipeline.zero_reader.bus_is_owned", lambda: True)
    w = gui.Window("left", True, tmp_path)
    w.show()
    assert not w.connection.isVisible()
    for c in w.checks:
        c.click()
    w.start.click()
    assert w.reader is None and w.connection.isVisible()
    assert "bring-up" in w.connection.text() and "teardown.sh" in w.connection.text()
    assert not any(c.isChecked() for c in w.checks)
    w.close()


def wait_for(app, done, seconds=5):
    end = gui.time.monotonic() + seconds
    while not done() and gui.time.monotonic() < end:
        app.processEvents()
        gui.time.sleep(.01)                      # qWait would hold Python and starve the worker
    assert done()


@pytest.mark.parametrize("problem", ["", "The left arm reads as raised and could fall."])
def test_one_click_cleans_up_and_connects(app, tmp_path, monkeypatch, problem):
    todo, calls, release = ["stop", "can"], [], []

    def prepare(iface, allow_stop, say):
        calls.append((iface, allow_stop))
        say("Stopping the robot software")
        while not release:
            gui.time.sleep(.01)
        if problem:
            raise RuntimeError(problem)
        todo.clear()

    monkeypatch.setattr(gui.arm_release, "needs", lambda iface: list(todo))
    monkeypatch.setattr(gui.arm_release, "prepare", prepare)
    w = gui.Window("left", True, tmp_path)
    monkeypatch.setattr(gui, "LimpReader", lambda iface: SimpleNamespace(
        read_all=lambda: w.examples[w.rows[0].key], close=lambda: None))
    w.show()
    assert w.start.text() == "Stop the robot software and connect" and not w.start.isEnabled()
    for c in w.checks:
        c.click()
    w.start.click()
    wait_for(app, lambda: "Stopping" in w.connection.text())
    assert not w.start.isEnabled() and not any(c.isEnabled() for c in w.checks)
    w.close()                                    # not while the stop is half done
    assert w.isVisible()
    release.append(1)
    wait_for(app, lambda: w.cleaner is None)
    assert calls == [("can0", True)]
    if problem:
        assert w.reader is None and problem in w.connection.text() and w.connection.isVisible()
        assert not any(c.isChecked() for c in w.checks) and all(c.isEnabled() for c in w.checks)
    else:
        assert w.reader is not None and not w.connection.isVisibleTo(w)
        assert w.timer.isActive()
    w.close()
    assert not w.isVisible()


def test_larger_text_fits_and_can_be_changed(window, app):
    assert window.text_size == gui.TEXT_SIZE > 1
    window.resize(1600, 1120)
    for step in (0, *[1]*5):
        window.change_text_size(step) if step else None
        for index in range(len(window.rows)):
            window.index = index
            window.show_step()
            app.processEvents()
            page = window.pages.currentWidget()
            assert page.horizontalScrollBar().maximum() == 0, (window.text_size, window.rows[index].key)
            assert page.verticalScrollBar().maximum() == 0, (window.text_size, window.rows[index].key)
        for joint in range(1, 9):
            window.show_test(joint)
            window.animation.stop()
            app.processEvents()
            page = window.pages.currentWidget()
            assert page.horizontalScrollBar().maximum() == page.verticalScrollBar().maximum() == 0, joint
        window.testing = 0
    assert window.text_size == gui.TEXT_SIZES[-1]       # stops at the largest size
    window.change_text_size(-1)
    assert window.text_size == gui.TEXT_SIZES[-2]


def test_the_swing_is_shown_while_the_arm_still_moves(app, tmp_path, monkeypatch):
    w = gui.Window("left", True, tmp_path)
    row = next(i for i, r in enumerate(w.rows) if r.key == "move0")
    q = np.r_[w.model.guide_rest, 0.]
    q[0] -= 7*guide.D
    w.reader = SimpleNamespace(read_all=lambda: q, close=lambda: None)
    w.index = row
    w.show_step()
    w.poll()
    assert w.hint.text() == "J1: 7° now, aim for about 10°. Then hold still."
    assert not w.next.isEnabled()
    w.close()


@pytest.fixture
def measuring(app, tmp_path, monkeypatch):
    """A measurement window on a simulated arm: ``arm.q`` is what the encoders read."""
    clock = [0.]
    monkeypatch.setattr(gui.time, "monotonic", lambda: clock[0])
    arm = SimpleNamespace(q=np.zeros(8), sway=0.)

    def read_all():
        q = np.array(arm.q)
        q[:2] += arm.sway*np.sin(9*clock[0])      # a helper's hands are never perfectly still
        return q

    monkeypatch.setattr(gui, "LimpReader", lambda iface: SimpleNamespace(read_all=read_all, close=lambda: None))

    def connect():
        w = gui.Window("left", True, tmp_path)
        w.show()
        return w

    def hold(w):
        w.confirm.setChecked(True)
        for _ in range(9):
            clock[0] += .11
            w.poll()
        return w.next.isEnabled()

    def begin(w):
        for c in w.checks:
            c.setChecked(True)
        w.start.click()

    opened = []
    yield SimpleNamespace(arm=arm, hold=hold, begin=begin,
                          open=lambda: opened.append(connect()) or opened[-1])
    for w in opened:
        w.close()


def test_j6_alone_with_a_held_and_swaying_arm(measuring):
    """2026-12-27: with J6 selected, the guide complained about J1 and J2."""
    w = measuring.open()
    measuring.begin(w)
    w.motors[5].click()
    assert w.rows[w.index].key == "low6" and w.motors[5].isChecked()
    measuring.arm.q[:5] = [1.1, -.5, .3, .6, -.4]
    measuring.arm.sway = .05
    for degrees in (-45.1, 44.7, 0.):
        measuring.arm.q[5] = degrees*guide.D
        assert measuring.hold(w), w.hint.text()
        w.next.click()
    assert w.rows[w.index].key == "low7" and w.motors[5].text() == "J6 ✓"
    saved = gui.json.loads(w.path.read_text())
    assert saved["motors"]["J6"]["status"] == "MEASURED"
    # The motor being checked must still be steady.
    measuring.arm.q[6] = -1.57
    w.motors[0].click()
    w.jump_to(next(i for i, r in enumerate(w.rows) if r.key == "low1"))
    assert not measuring.hold(w) and "J1" in w.hint.text()


def test_choosing_a_motor_keeps_every_other_reading(measuring):
    w = measuring.open()
    measuring.begin(w)
    w.motors[1].click()                          # J2 starts from the shared relaxed pose
    assert w.rows[w.index].key == "base" and w.motors[1].isChecked() and not w.motors[0].isChecked()
    measuring.arm.q[:] = w.examples["base"]
    assert measuring.hold(w), w.hint.text()
    w.next.click()
    assert w.rows[w.index].key == "move2"
    w.data.update({r.key: w.examples[r.key] for r in w.rows if r.joint in (3, 6)})
    before = dict(w.data)
    w.motors[5].click()
    w.motors[2].click()
    assert w.data == before and "RECORDED" in w.counter.text()
    measuring.arm.q[:] = w.examples["low3"]
    assert measuring.hold(w), w.hint.text()
    w.next.click()                               # J3 starts again. J6 is untouched.
    assert "high3" not in w.data and w.rows[w.index].key == "high3"
    assert all(f"{kind}6" in w.data for kind in ("low", "high", "centre"))


def test_continue_an_unfinished_session(measuring):
    first = measuring.open()
    assert not first.keep.isVisible()
    measuring.begin(first)
    for r in first.rows[:3]:
        measuring.arm.q[:] = first.examples[r.key]
        assert measuring.hold(first), first.hint.text()
        first.next.click()
    old = first.path
    first.close()
    kept = old.read_text()
    for keep in (True, False):
        w = measuring.open()
        assert w.keep.isVisible() and "3 readings" in w.keep.text()
        w.keep.setChecked(keep)
        measuring.begin(w)
        assert list(w.data) == ([r.key for r in w.rows[:3]] if keep else [])
        assert w.index == (3 if keep else 0)
        w.disconnect()                           # a pause keeps this session, not the old one
        assert not w.keep.isVisible()
        measuring.begin(w)
        assert len(w.data) == (3 if keep else 0)
    assert old.read_text() == kept               # the first file stays as it was


def test_the_picture_only_asks_the_checked_motor_to_move(measuring):
    w = measuring.open()
    measuring.begin(w)
    w.motors[5].click()
    measuring.arm.q[:] = [1.1, -.5, .3, .6, -.4, 0., .2, -.5]
    w.poll()
    different = np.flatnonzero(~np.isclose(w.view.target, measuring.arm.q[:7]))
    assert list(different) == [5]


@pytest.mark.parametrize("elbow", [.6, 35.])
def test_the_elbow_reference_is_recorded_wherever_it_is(measuring, elbow):
    """2026-12-27: the reference was refused unless the elbow stood within 5° of the example."""
    w = measuring.open()
    measuring.begin(w)
    w.jump_to(next(i for i, r in enumerate(w.rows) if r.key == "fixture4"))
    assert "Any angle works" in w.ref.text()
    for degrees in (elbow, .5, 140.3, elbow+1):
        measuring.arm.q[3] = degrees*guide.D
        assert not w.next.isEnabled()
        assert measuring.hold(w), w.hint.text()
        if w.rows[w.index].kind in ("fixture", "centre"):
            assert w.view.actual[3] == pytest.approx(degrees*guide.D)    # the picture follows the joint
            assert w.view.dial[2] == pytest.approx((degrees if w.rows[w.index].kind == "fixture" else elbow)*guide.D)
        if w.rows[w.index].kind == "centre":
            assert f"{elbow:+.1f}°" in w.ref.text()
        w.next.click()
    assert gui.json.loads(w.path.read_text())["motors"]["J4"]["status"] == "MEASURED"


def finished(measuring):
    """A window with a complete simulated report."""
    w = measuring.open()
    measuring.begin(w)
    for r in w.rows:
        measuring.arm.q[:] = w.examples[r.key]
        assert measuring.hold(w), (r.key, w.hint.text())
        w.next.click()
    assert w.pages.currentIndex() == 2 and w.reader is None
    return w


class FakeMover:
    """Stands in for the motor program: ``said`` is what it reports, poll by poll."""
    made = []

    def __init__(self, arm, joint):
        self.arm, self.joint, self.said, self.stopped, self.alive = arm, joint, [], 0, 0
        self.made.append(self)

    def poll(self):
        self.alive += 1
        return self.said.pop(0) if self.said else []

    def stop(self):
        self.stopped += 1


@pytest.fixture
def mover(monkeypatch):
    FakeMover.made = []
    monkeypatch.setattr(gui, "Mover", FakeMover)
    return FakeMover.made


def done(move, **change):
    asked = [v/guide.D for v in move.legs]
    return [dict(dict(done=True, ok=True, off=True, switched_on=True, asked_deg=asked, reached_deg=asked,
                      peak_torque_nm=2., problem=""), **change)]


def end_demo(measuring, w):
    assert w.animation.isActive()                # the screen shows the movement first
    measuring.hold(w)
    assert not w.test_go.isEnabled()
    w.begin -= 10
    w.tick()
    assert not w.animation.isActive()
    measuring.hold(w)


def hanging(measuring):
    w = finished(measuring)
    measuring.arm.q[:] = np.r_[w.model.guide_rest, 0.]
    measuring.arm.q[1] -= 5*guide.D
    w.trial.click()                              # the checklist is still ticked: straight to the test
    assert w.reader is not None and w.pages.currentIndex() == 4 and w.testing == 1
    return w


def test_movement_test_drives_every_motor_on_the_button(measuring, mover):
    w = finished(measuring)
    report = gui.json.loads(w.path.read_text())
    assert "movement_test" not in report
    w.close()
    w = measuring.open()                         # the finished check opens again, without a new one
    assert "finished check" in w.keep.text() and w.keep.isChecked()
    measuring.begin(w)
    assert w.pages.currentIndex() == 2 and len(w.data) == len(w.rows) and w.reader is None
    measuring.arm.q[:] = np.r_[w.model.guide_rest, 0.]
    measuring.arm.q[1] -= 5*guide.D
    w.trial.click()
    for j in range(1, 9):
        assert w.testing == j and w.test_motors[j-1].isChecked()
        w.test_ready.setChecked(False)
        end_demo(measuring, w)
        assert "Tick the box" in w.test_hint.text() and not w.test_go.isEnabled()
        w.start_move()
        assert len(mover) == j-1                 # nothing moves without the tick
        w.test_ready.setChecked(True)
        assert w.test_go.isEnabled() and w.test_go.text() == f"Move J{j} by 5°"
        w.test_go.click()
        run = mover[-1]
        assert (run.arm, run.joint) == ("left", j) and w.reader is None and not w.timer.isActive()
        assert w.test_go.text() == "STOP" and all(k.isEnabled() for k in w.stops)
        assert not any(b.isEnabled() for b in (*w.test_motors, w.test_back, w.test_next, w.demo))
        test = w.moves[j-1]
        for leg in range(len(test.legs)):
            q = measuring.arm.q.copy()
            q[j-1] += test.legs[leg]
            run.said.append([dict(q=q.tolist(), leg=leg)])
            w.poll_move()
            assert np.allclose(w.view.target, q[:7])                 # the model stands as the arm does
        run.said.append(done(test))
        w.poll_move()
        assert w.mover is None and w.reader is not None and not any(k.isEnabled() for k in w.stops)
        assert "Did the real arm" in w.test_hint.text() and not w.test_same.isHidden()
        assert "5.0°" in w.test_ways[0].text() and "5.0°" in w.test_ways[1].text()
        w.test_same.click()
        assert w.test_motors[j-1].text() == f"J{j} ✓" and w.test_same.isHidden()
        w.test_next.click()
    w.show_test(8)
    assert "All 8 motors" in w.test_hint.text()
    saved = gui.json.loads(w.path.read_text())
    assert {v["status"] for v in saved.pop("movement_test").values()} == {"PASSED"}
    assert saved == report                       # the calibration result itself is untouched
    w.close_test()
    assert w.reader is None and w.pages.currentIndex() == 2 and not w.testing


def test_movement_test_needs_a_hanging_closed_arm(measuring, mover):
    w = hanging(measuring)
    end_demo(measuring, w)
    w.test_ready.setChecked(True)
    assert w.test_go.isEnabled()
    for joint, change, words in ((2, 6*guide.D, "J2"), (4, 20*guide.D, "J4"), (8, -1.2, "gripper")):
        measuring.arm.q[joint-1] += change
        measuring.hold(w)
        assert not w.test_go.isEnabled() and words in w.test_hint.text()
        measuring.arm.q[joint-1] -= change
    measuring.arm.sway = .8*guide.D
    measuring.hold(w)
    assert not w.test_go.isEnabled() and "still" in w.test_hint.text()
    w.start_move()
    assert not mover


@pytest.mark.parametrize("how", ["button", "Esc", "Space", "close"])
def test_every_stop_reaches_the_motor_program(measuring, mover, how):
    w = hanging(measuring)
    end_demo(measuring, w)
    w.test_ready.setChecked(True)
    w.test_go.click()
    for call in (w.close_test, w.switch, lambda: w.show_test(3)):
        call()                                   # nothing else gets through while it moves
        assert w.testing == 1 and w.mover is mover[0] and w.pages.currentIndex() == 4
    if how == "button":
        w.test_go.click()
    elif how == "close":
        assert not w.close() and w.isVisible()   # first the motor goes off
    else:
        next(k for k in w.stops if k.key().toString() == how).activated.emit()
    assert mover[0].stopped == 1 and len(mover) == 1
    w.poll_move()
    assert mover[0].stopped == 2                 # said again until the program ends
    mover[0].said.append(done(w.moves[0], ok=False, reached_deg=[], problem="You pressed Stop."))
    w.poll_move()
    assert w.mover is None and w.isVisible() == (how != "close")
    assert gui.json.loads(w.path.read_text())["movement_test"]["J1"]["status"] == "STOPPED"
    if how != "close":
        assert "You pressed Stop. The motor is off." == w.test_hint.text()
        assert not w.test_ready.isChecked() and not w.test_go.isEnabled()


def test_movement_test_reports_trouble(measuring, mover):
    w = hanging(measuring)
    end_demo(measuring, w)
    w.test_ready.setChecked(True)
    w.test_go.click()
    mover[0].said.append(done(w.moves[0]))
    w.poll_move()
    w.test_other.click()                         # the arm went the other way
    assert "Do not run the robot" in w.test_hint.text() and w.test_motors[0].text() == "J1 ✗"
    measuring.hold(w)
    assert "Do not run the robot" in w.test_hint.text()             # it stays on screen
    w.test_go.click()
    mover[1].said.append(done(w.moves[0], ok=False, problem="J1 did not reach 5° with the small force allowed."))
    w.poll_move()
    assert "did not reach" in w.test_hint.text() and w.test_same.isHidden()
    w.test_ready.setChecked(True)
    measuring.hold(w)
    w.test_go.click()
    w.close()
    mover[2].said.append(done(w.moves[0], ok=False, off=False, problem="The arm connection failed."))
    w.poll_move()                                # maybe still on: the window stays and says so
    assert w.isVisible() and w.reader is None and not w.test_go.isEnabled()
    assert "Press the emergency stop now" in w.test_hint.text()
    status = gui.json.loads(w.path.read_text())["movement_test"]["J1"]
    assert status["status"] == "STOPPED" and status["off"] is False


def test_practice_never_offers_a_motor(window):
    window.show_test(1)
    assert window.test_go.isHidden() and window.test_ready.isHidden()
    window.test_go.click()
    window.start_move()
    assert window.mover is None


def test_movement_test_survives_a_lost_connection(measuring, monkeypatch):
    w = hanging(measuring)
    before = dict(w.data)
    monkeypatch.setattr(w.reader, "read_all", lambda: (_ for _ in ()).throw(RuntimeError("Status fault")))
    w.poll()
    assert w.reader is None and w.pages.currentIndex() == 0 and "Status fault" in w.connection.text()
    assert not w.animation.isActive() and not w.start.isEnabled()
    measuring.begin(w)                           # the checklist again, then back to the same motor
    assert w.pages.currentIndex() == 4 and w.testing == 1 and w.data == before
    w.close_test()
    assert w.pages.currentIndex() == 2
    w.disconnect()
    w.open_test()                                # an unticked checklist always comes first
    assert w.reader is None and w.pages.currentIndex() == 0


def test_full_range_picture_follows_the_real_arm(measuring):
    w = measuring.open()
    measuring.begin(w)
    w.jump_to(next(i for i, r in enumerate(w.rows) if r.key == "fixture1"))
    measuring.arm.q[:] = np.r_[w.model.guide_rest, 0.]
    w.poll()
    assert np.allclose(w.view.target, w.rows[w.index].target)        # hold it like this
    assert np.allclose(w.view.actual[:7], measuring.arm.q[:7])       # the arm is still here
    assert w.safe.text().startswith("J") and "Watch the desk" in w.safe.text()
    assert measuring.hold(w), w.hint.text()                          # a warning, not a refusal
    measuring.arm.q[:7] = w.rows[w.index].target
    w.poll()
    assert "Two people" in w.safe.text()
    assert measuring.hold(w), w.hint.text()
    w.next.click()
    assert w.rows[w.index].key == "low1"
    measuring.arm.q[0] -= .5
    w.poll()
    assert w.view.target[0] == w.rows[w.index].target[0]
    assert np.allclose(w.view.target[1:], measuring.arm.q[1:7])
    assert w.view.dial[2] == pytest.approx(w.data["fixture1"][0])
