"""All fixtures are synthetic. Never use a hardware socket or a ROS graph."""
from collections import deque
import hashlib
import json
import os
import socket
import subprocess
import sys

import numpy as np
import pytest

from pipeline import dm_can
from pipeline import zero_guide as g
from pipeline import zero_reader as zr
from pipeline.droop import BIMANUAL_URDF


@pytest.fixture(scope="module", params=["left", "right"])
def model(request):
    return g.load_model(request.param)


def analyse(model, data, practice=False):
    return g.report(model, data, practice=practice, source_hash=model.guide_hash)


def test_model_match_and_new_zero(model):
    assert model.guide_hash == hashlib.sha256(BIMANUAL_URDF.read_bytes()).hexdigest()
    with np.load(BIMANUAL_URDF.with_name("zero_guide.npz"), allow_pickle=False) as mesh:
        assert str(mesh["digest"]) == model.guide_hash
        assert f"openarm_{model.arm}_link7" in mesh and "camera_head" in mesh
    mirrored = 1 if model.arm == "left" else -1
    q = g.hanging(model)
    assert q[0] == mirrored*.878 and q[3] == .05
    assert model.tcp_pose(q)[0, 3] == pytest.approx(.02030, abs=.00001)
    assert model.tcp_pose(np.zeros(7))[0, 3] > .47
    assert g.jc.expected_sign(model, 1, model.guide_rest) == -mirrored
    assert g.jc.expected_sign(model, 2, model.guide_rest) == -mirrored
    assert g.jc.expected_sign(model, 4, model.guide_rest) == 1


def test_guided_recovery_on_distinct_encoder_offsets(model):
    offsets = np.array([.5, -.4, -.3, .6, .2, -.1, .8])*g.D
    samples = {k: (np.array(q)+offsets).tolist() for k, q in g.example(model).items()}
    r = analyse(model, samples)
    assert r["status"] == "MEASURED", r["issues"]
    assert np.allclose(r["software_offset_rad"], offsets, atol=.01*g.D)
    assert not r["issues"]
    example = analyse(model, samples, True)
    assert example["status"] == "PRACTICE" and example["software_offset_rad"] is None
    assert json.loads(json.dumps(example))["practice"] is True


@pytest.mark.parametrize("problem", ["partial", "bent", "reversed", "other channel", "identical",
                                     "limited", "offset", "bad centre", "no clearance", "spread"])
def test_reject_suspect_measurements(model, problem):
    data = g.example(model)
    if problem == "partial":
        del data["high7"]
    if problem == "bent":
        data["rest0"][3] = .42
    if problem == "reversed":
        data["move0"] = data["move1"].copy()
    if problem == "other channel":
        data["low5"][2] = 1.
    if problem == "identical":
        for i in range(4):
            data[f"rest{i}"] = data["base"].copy()
    if problem == "limited":
        data["high6"][5] -= .35
    if problem == "offset":
        for q in data.values():
            q[2] += 2*g.D
    if problem == "bad centre":
        data["centre5"][4] += .12
    if problem == "no clearance":
        del data["back"]
    if problem == "spread":
        data["rest0"][0] += .085
    r = analyse(model, data)
    assert r["status"] in ("INCOMPLETE", "REVIEW")
    assert r["software_offset_rad"] is None and r["issues"]


def test_model_replay_failure(model):
    result = g.report(model, g.example(model), practice=False, source_hash="old")
    assert result["status"] == "INCOMPLETE"
    with pytest.raises(ValueError):
        analyse(model, {"base": [0., 0.]})
    with pytest.raises(ValueError):
        g.inverse(model, np.zeros(7), [np.nan, 0, 10])


def test_wrist_clearance_and_example_path(model):
    seq = g.steps(model)
    assert len(seq) == 27
    assert len({r.key for r in seq}) == len(seq)
    assert seq[-1].kind == "finish"
    assert next(r for r in seq if r.key == "straight").target[3] == 0.
    assert next(r for r in seq if r.key == "bend").target[3] == pytest.approx(9*g.D)
    data = g.example(model)
    data["straight"][3] = .0097   # measured left straight stop; still accepted on either arm fixture
    result = analyse(model, data, practice=False)
    assert result["status"] == "MEASURED" and result["issues"] == []
    assert result["estimates_deg"]["J4"] == pytest.approx(.5558, abs=.001)
    side = 1 if model.arm == "left" else -1
    for step in seq:
        xyz = model.tcp_pose(step.target)[:3, 3]
        assert side*xyz[1] > .13
        assert xyz[0] < .12
        if step.joint in (6, 7):
            assert step.target[1]*side < -18*g.D
            assert step.target[0]*side > 60*g.D


@pytest.mark.parametrize("locked", [True, False])
def test_fk_ik_roundtrip_and_limits(model, locked):
    lo, hi = g.limits(model)
    if model.arm == "left":
        assert hi[0] == pytest.approx(1.2) and lo[3] == pytest.approx(.04)
    seed = g.hanging(model)
    seed[3] = .65
    expected = model.tcp_pose(seed)
    goal = expected[:3, 3]*1000 + [6., 2., 3.]
    q = g.inverse(model, seed, goal, lock_orientation=locked)
    assert q is not None
    assert np.all(lo <= q) and np.all(q <= hi)
    result = model.tcp_pose(q)
    assert np.linalg.norm(result[:3, 3]*1000 - goal) < .1
    if locked:
        assert np.linalg.norm(result[:3, :3]-expected[:3, :3]) < .001
    assert g.inverse(model, seed, [1500, 1500, 1500], lock_orientation=locked) is None


class FakeBus:
    def __init__(self):
        self.rx, self.tx = deque(), []
        self.error = ""
        self.closed = False

    def bind(self, addr):
        assert addr == ("can1",)

    def setblocking(self, value):
        self.blocking = value

    def settimeout(self, timeout):
        self.blocking = True

    def send(self, message):
        self.tx.append(message)
        if len(self.tx) % 8 == 0:
            for mtype, sid, rid in reversed(dm_can.OPENARM_MOTORS):
                if self.error == "missing" and sid == 4:
                    continue
                if self.error == "absent gripper" and sid == 8:
                    continue
                joint = 5 if self.error == "wrong" and sid == 4 else sid
                state = {"fault": 9, "enabled": 1}.get(self.error, 0) if sid == 3 else 0
                data = dm_can.encode_feedback(joint, state, sid*.1, motor_type=mtype)
                frame = zr._FRAME.pack(rid, 7 if self.error == "dlc" else 8, data)
                self.rx.append(frame)
                if self.error == "duplicate" and sid == 4:
                    self.rx.append(frame)
        return len(message)

    def recv(self, n):
        if not self.rx:
            raise socket.timeout if self.blocking else BlockingIOError
        return self.rx.popleft()

    def close(self):
        self.closed = True


@pytest.mark.parametrize("problem", ["missing", "absent gripper", "wrong", "fault", "enabled", "dlc", "duplicate"])
def test_motor_status_only_and_stale_rejection(monkeypatch, problem):
    fake = FakeBus()
    monkeypatch.setattr(zr, "bus_is_owned", lambda: False)
    monkeypatch.setattr(zr.socket, "socket", lambda *a: fake)
    reader = zr.LimpReader("can1")
    assert np.allclose(reader.read(), np.arange(1, 8)*.1, atol=.0002)
    fake.error = problem
    fake.rx.append(zr._FRAME.pack(0x14, 8, dm_can.encode_feedback(4, 0, .4)))
    with pytest.raises(RuntimeError):
        reader.read()
    reader.close()
    assert fake.closed
    assert len(fake.tx) == 16
    for i, packet in enumerate(fake.tx):
        assert zr._FRAME.unpack(packet) == (0x7ff, 8, bytes([i % 8+1, 0, 0xcc, 0, 0, 0, 0, 0]))


def test_reader_respects_existing_controller(monkeypatch):
    monkeypatch.setattr(zr, "bus_is_owned", lambda: True)
    monkeypatch.setattr(zr.socket, "socket", lambda *a: pytest.fail("opened a socket"))
    with pytest.raises(RuntimeError):
        zr.LimpReader("can0")
    with pytest.raises(ValueError):
        zr.LimpReader("can2")


def test_cli_replays_only_matching_side(tmp_path):
    model = g.load_model("left")
    file = tmp_path/"example.json"
    file.write_text(json.dumps(analyse(model, g.example(model), True)))
    cmd = [sys.executable, "scripts/calibrate_zero_soft.py"]
    for args, expected in [(["--replay", str(file)], 0), (["--replay", str(file), "--arm", "right"], 2),
                           (["--canport", "can0", "--arm", "right", "--dry-run"], 2),
                           (["--measure"], 2), (["--slow", "2"], 2), (["--dry-run"], 0)]:
        res = subprocess.run(cmd+args, cwd=BIMANUAL_URDF.parents[2], capture_output=True, timeout=12)
        assert res.returncode == expected, res.stderr


@pytest.fixture(scope="module")
def gui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from pipeline import zero_gui as qt
    app = qt.QApplication.instance() or qt.QApplication([])
    yield app, qt


def test_offline_walk_both_arms(gui, monkeypatch, tmp_path):
    app, qt = gui
    monkeypatch.setattr(qt, "LimpReader", lambda *a: pytest.fail("practice opened a reader"))
    w = qt.Window(out=tmp_path)
    w.show()
    for side in [1, 0]:
        w.side.setCurrentIndex(side)
        app.processEvents()
        assert w.model.arm == ("right" if side else "left")
        w.next.click()
        w.closeup.click()
        assert w.view.focus
        w.demo.click()
        w.tick()
        assert w.animation.isActive()
        w.back.click()
        assert w.index == 0 and not w.data
        for i in range(len(w.rows)):
            assert w.index == i and w.next.isEnabled()
            w.next.click()
        assert w.summary["status"] == "PRACTICE"
        w.save_file()
        assert json.loads(w.path.read_text())["software_offset_rad"] is None
        w.tab.click()
        w.sliders[3].setValue(330)
        w.copy_xyz()
        w.inputs[0].setValue(w.inputs[0].value()+2.)
        w.ik()
        assert "FK checks" in w.answer.text()
        w.compare()
        assert "Measured" in w.answer.text()
        assert not w.view.grab().isNull()
    w.close()


def test_measurement_stability_and_disconnect(gui, monkeypatch, tmp_path):
    app, qt = gui
    q = g.example(g.load_model("right"))["base"]
    rows = [(i*.11, q) for i in range(8)]
    assert qt.stable(rows, 1.3) is None
    assert qt.stable(rows, .78) is not None
    assert qt.stable(rows[:-1]+[(.77, [0]*7)], .78) is None
    class Reader:
        closed = failed = False

        def read(self):
            if self.failed:
                raise RuntimeError("Status fault")
            return q

        def close(self):
            self.closed = True
    fake = Reader()
    monkeypatch.setattr(qt, "LimpReader", lambda iface: fake if iface == "can1" else pytest.fail())
    w = qt.Window("right", True, tmp_path)
    assert w.reader is None and not w.start.isEnabled()
    for c in w.checks:
        c.setChecked(True)
    w.start.click()
    w.poll()
    assert not w.next.isEnabled() and w.reader is fake
    fake.failed = True
    w.poll()
    assert fake.closed and w.reader is None and not w.data and not w.start.isEnabled()
    assert "Status fault" in w.connection.text()
    w.close()


def test_all_measured_steps_and_saved_report(gui, monkeypatch, tmp_path):
    """Test the complete measurement UI with a simulated reader and saved readings."""
    app, qt = gui
    w = qt.Window("left", True, tmp_path)
    readings = g.example(w.model)

    class Reader:
        closed = False

        def read(self):
            return readings[w.rows[w.index].key]

        def close(self):
            self.closed = True

    fake = Reader()
    monkeypatch.setattr(qt, "LimpReader", lambda iface: fake)
    now = [0.]
    monkeypatch.setattr(qt.time, "monotonic", lambda: now[0])
    for c in w.checks:
        c.setChecked(True)
    w.start.click()
    for n, r in enumerate(w.rows):
        assert w.index == n
        for _ in range(8):
            now[0] += .11
            w.poll()
        assert w.next.isEnabled(), w.hint.text()
        w.next.click()
    assert fake.closed and not w.timer.isActive()
    saved = json.loads(w.path.read_text())
    assert saved["status"] == "MEASURED"
    assert len(saved["samples_rad"]) == 27
    w.tab.click()
    w.offsets.click()
    assert "Corrected" in w.answer.text()
    w.close()


def test_skip_wrist_clearance_then_go_back(gui, tmp_path):
    _, qt = gui
    w = qt.Window("left", False, tmp_path)
    for key in ("out", "back"):
        while w.rows[w.index].key != key:
            w.next.click()
        w.skip.click()
        assert w.rows[w.index].key == "finish" and not w.demo.isEnabled()
        w.back.click()
        assert w.rows[w.index].key == key and w.demo.isEnabled()
        w.next.click()
    w.close()


def test_clearance_return_retraces_the_approach(model):
    poses = {r.key: r.target for r in g.steps(model)}
    assert np.allclose(poses["unback"], poses["out"])
    assert np.allclose(poses["centre7"], poses["back"])
    assert np.allclose(poses["finish"], poses["centre5"])
    assert np.allclose(poses["finish"], poses["base"])


def test_excess_swing_blocks_a_capture(model):
    data = g.example(model)
    data["move0"][0] += g.D * (-3. if model.arm == "left" else 3.)
    assert analyse(model, data)["status"] == "INCOMPLETE"
