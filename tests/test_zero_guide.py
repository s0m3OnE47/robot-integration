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


def analyse(model, data, practice=False, confirmed_endpoints=None):
    if confirmed_endpoints is None:
        confirmed_endpoints = [row.key for row in g.steps(model) if row.confirmation]
    return g.report(model, data, practice=practice, source_hash=model.guide_hash,
                    confirmed_endpoints=confirmed_endpoints)


def test_model_match_and_new_zero(model):
    assert model.guide_hash == hashlib.sha256(BIMANUAL_URDF.read_bytes()).hexdigest()
    with np.load(BIMANUAL_URDF.with_name("zero_guide.npz"), allow_pickle=False) as mesh:
        assert str(mesh["digest"]) == model.guide_hash
        for link in (f"openarm_{model.arm}_link7", f"openarm_{model.arm}_hand", "camera_head"):
            assert f"{link}__points" in mesh and f"{link}__polys" in mesh
        # Keep the detailed CAD view: the old guide used 196 triangles per
        # arm link and hid the head electronics and lenses.
        assert len(mesh[f"openarm_{model.arm}_link3__polys"]) > 3000
        head_colours = {tuple(row) for row in mesh["camera_head__colors"]}
        assert len(head_colours) > 2  # shell plus the Jetson's own materials
        face_colours = {tuple(row) for row in mesh["camera_faceplate__colors"]}
        assert any(blue > red + 20 for red, green, blue in face_colours)  # lens glass
    mirrored = 1 if model.arm == "left" else -1
    q = g.hanging(model)
    assert q[0] == mirrored*.878 and q[3] == .05
    assert model.tcp_pose(q)[0, 3] == pytest.approx(.02030, abs=.00001)
    assert model.tcp_pose(np.zeros(7))[0, 3] > .47
    assert g.jc.expected_sign(model, 1, model.guide_rest) == -mirrored
    assert g.jc.expected_sign(model, 2, model.guide_rest) == -mirrored
    assert g.jc.expected_sign(model, 4, model.guide_rest) == 1


def test_guided_recovery_on_distinct_encoder_offsets(model):
    offsets = np.array([.5, -.4, -.3, .3, .2, -.1, .8])*g.D
    data = g.example(model)
    baseline = analyse(model, data)
    assert baseline["status"] == "MEASURED", baseline["issues"]
    samples = {k: (np.array(q) + np.r_[offsets, .03]).tolist() for k, q in data.items()}
    r = analyse(model, samples)
    assert r["status"] == "MEASURED", r["issues"]
    assert np.allclose(np.array(r["software_offset_rad"]) - baseline["software_offset_rad"],
                       offsets, atol=.02*g.D)
    assert r["gripper"]["software_offset_rad"] == pytest.approx(.03)
    assert r["gripper"]["travel_rad"] == pytest.approx(abs(g.GRIPPER_OPEN_RAD))
    assert r["arm_endpoints"]["J1"]["fixture"]
    assert not r["arm_endpoints"]["J1"]["reference_low_measured"]
    assert r["arm_endpoints"]["J1"]["reference_high_measured"] == (model.arm == "left")
    assert not r["arm_endpoints"]["J3"]["fixture"]
    assert not r["issues"]
    example = analyse(model, samples, True, confirmed_endpoints=[])
    assert example["status"] == "PRACTICE" and example["software_offset_rad"] is None
    assert example["gripper"]["software_offset_rad"] is None
    assert json.loads(json.dumps(example))["practice"] is True


@pytest.mark.parametrize("problem", ["partial", "bent", "reversed", "other channel", "identical",
                                     "limited", "offset", "bad centre", "no fixture", "spread"])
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
        for key in g.SETTLES:
            data[key] = data["base"].copy()
    if problem == "limited":
        data["high6"][5] -= .35
    if problem == "offset":
        for q in data.values():
            q[2] += 2*g.D
    if problem == "bad centre":
        data["centre5"][4] += .12
    if problem == "no fixture":
        del data["fixture2"]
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


def test_fixture_endpoints_are_separate_from_in_place_paths(model):
    seq = g.steps(model)
    assert len(seq) == len({row.key for row in seq}) == 42
    assert len(g.NAMES) == 7
    assert all(row.target.shape == (7,) for row in seq)
    finish = next(i for i, row in enumerate(seq) if row.key == "finish")
    assert not any(row.fixture for row in seq[:finish + 1])
    assert all(row.fixture and row.confirmation for row in seq[finish + 1:])
    assert [row.key for row in seq if row.joint == 8] == list(g.GRIPPER_KEYS)
    poses = {row.key: row.target for row in seq}
    lo, hi = g.endpoint_references(model)
    assert poses["straight"][3] == 0.
    assert poses["bend"][3] == pytest.approx(9*g.D)
    assert all(poses[f"low{j}"][j-1] == lo[j-1] and poses[f"high{j}"][j-1] == hi[j-1]
               for j in g.FIXTURE_JOINTS)
    assert all(not row.fixture for row in seq if row.joint in g.TWOSIDED)
    assert all(key in poses for key in ("out", "back", "unback"))
    if model.arm == "left":
        assert poses["high1"][0] == pytest.approx(1.2274)
        assert poses["low4"][3] == pytest.approx(.0097)
        assert poses["high4"][3] == pytest.approx(2.4466)


def test_inward_check_uses_the_opposite_sign(model):
    data = g.example(model)
    ref = model.guide_rest[1]
    outward = data["move2"][1] - ref
    assert outward * (data["move3"][1] - data["move2"][1]) < 0
    assert outward * (data["move3"][1] - ref) > 0
    data["move3"] = data["move2"].copy()
    data["move3"][1] += .4*outward
    result = analyse(model, data)
    assert any(issue.startswith("move3") and "wrong direction" in issue for issue in result["issues"])


@pytest.mark.parametrize("joint", range(1, 8))
def test_partial_span_cannot_replace_a_physical_endpoint(model, joint):
    data = g.example(model)
    index = joint-1
    neutral = f"fixture{joint}" if joint in g.FIXTURE_JOINTS else f"centre{joint}"
    for endpoint in ("low", "high"):
        key = f"{endpoint}{joint}"
        original = data[key][index]
        data[key][index] = (original + data[neutral][index]) / 2
        result = analyse(model, data)
        assert result["software_offset_rad"] is None
        assert any(issue.startswith(key) for issue in result["issues"])
        data[key][index] = original


@pytest.mark.parametrize("practice", [False, True])
def test_skipping_any_one_observation_preserves_a_partial_report(model, practice):
    full = g.example(model)
    for missing in full:
        partial = {k: v for k, v in full.items() if k != missing}
        result = analyse(model, partial, practice=practice)
        assert result["status"] == "INCOMPLETE", missing
        assert result["software_offset_rad"] is None, missing
        assert result["samples_rad"] == partial
        if missing in g.GRIPPER_KEYS:
            assert result["gripper"]["status"] == "INCOMPLETE"
            assert result["gripper"]["software_offset_rad"] is None


def test_missing_witness_confirmation_refuses_measurement(model):
    data = g.example(model)
    keys = [row.key for row in g.steps(model) if row.confirmation and row.key != "high2"]
    r = analyse(model, data, confirmed_endpoints=keys)
    assert r["status"] == "INCOMPLETE"
    assert "independently identified" in next(issue for issue in r["issues"] if issue.startswith("high2"))
    assert r["gripper"]["status"] == "MEASURED"
    assert r["software_offset_rad"] is None


@pytest.mark.parametrize("problem", ["skipped", "wrong sign", "partial", "repeat", "offset"])
def test_gripper_has_a_separate_validated_result(model, problem):
    data = g.example(model)
    if problem == "skipped":
        del data["reopen8"]
    elif problem == "wrong sign":
        data["open8"][7] *= -1
    elif problem == "partial":
        data["open8"][7] *= .5
    elif problem == "repeat":
        data["reopen8"][7] += .03
    else:
        for key in g.GRIPPER_KEYS:
            data[key][7] += .07
    r = analyse(model, data)
    assert r["gripper"]["status"] in ("INCOMPLETE", "REVIEW")
    assert r["gripper"]["issues"]
    assert r["gripper"]["software_offset_rad"] is None
    assert r["software_offset_rad"] is None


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
    assert np.allclose(reader.read_all(), np.arange(1, 9)*.1, atol=.0002)
    fake.error = problem
    fake.rx.append(zr._FRAME.pack(0x14, 8, dm_can.encode_feedback(4, 0, .4)))
    with pytest.raises(RuntimeError):
        reader.read()
    reader.close()
    assert fake.closed
    assert len(fake.tx) == 24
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
        w.tab.click()
        assert w.pages.currentIndex() == 2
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

        def read_all(self):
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

        def read_all(self):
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
        if r.confirmation:
            w.confirm.setChecked(True)
        for _ in range(8):
            now[0] += .11
            w.poll()
        assert w.next.isEnabled(), w.hint.text()
        w.next.click()
    assert fake.closed and not w.timer.isActive()
    saved = json.loads(w.path.read_text())
    assert saved["status"] == "MEASURED"
    assert len(saved["samples_rad"]) == len(w.rows)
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


def test_clearance_samples_only_cover_in_place_checks(model):
    from scripts.check_zero_clearance import samples

    rows = g.steps(model)
    poses = {row.key: row.target for row in rows}
    assert np.allclose(poses["unback"], poses["out"])
    assert np.allclose(poses["centre7"], poses["back"])
    assert np.allclose(poses["finish"], poses["centre5"])
    assert np.allclose(poses["finish"], poses["base"])
    cases = [(key, width) for arm, key, width, *_ in samples() if arm == model.arm]
    assert {key for key, _ in cases} == {row.key for row in rows if not row.fixture}
    assert {width for key, width in cases if key == "open8"} == set(np.linspace(0., .044, 45))


def test_excess_swing_blocks_a_capture(model):
    data = g.example(model)
    data["move0"][0] += g.D * (-3. if model.arm == "left" else 3.)
    assert analyse(model, data)["status"] == "INCOMPLETE"


def test_arm_drift_does_not_block_the_gripper(model):
    """Field report, 2026-12-27: J8 steps stopped because the limp arm had moved."""
    data = g.example(model)
    for n, key in enumerate(g.GRIPPER_KEYS):
        data[key][0] += (-1)**n * 5*g.D
        data[key][5] += .1
    r = analyse(model, data)
    assert r["gripper"]["status"] == "MEASURED", r["gripper"]["issues"]


def test_joint_stops_allow_drift_but_catch_a_mixed_up_joint(model):
    data = g.example(model)
    data["low5"][0] += 6*g.D
    data["high5"][7] += .2
    r = analyse(model, data)
    assert not [i for i in r["issues"] if i.startswith(("low5", "high5"))], r["issues"]
    data["low5"][2] += 30*g.D
    issue = next(i for i in analyse(model, data)["issues"] if i.startswith("low5"))
    assert "J3 moved 30°" in issue and "only J5" in issue


def shoulder(model, degrees_forward):
    q = [*model.guide_rest, 0.]
    q[0] += g.jc.expected_sign(model, 1, model.guide_rest) * degrees_forward*g.D
    return q


def test_swings_are_large_enough_for_gravity_and_short_of_the_desk(model):
    rows = {row.key: row for row in g.steps(model)}
    check = lambda key, deg, data: g.sample_problem(rows[key], shoulder(model, deg), data, model)
    data = {"base": shoulder(model, 0)}
    assert "4° forward" in check("move0", 4, data)
    assert check("move0", 10, data) == ""
    assert "13° forward" in check("move0", 13, data)      # the hand meets the desk near 14°
    data["move0"] = shoulder(model, 10)
    assert "not dropped back" in check("rest0", 8, {**data, "move0": shoulder(model, 8.5)})
    assert "Tap" in check("rest0", 9, {**data, "move0": shoulder(model, 11.5)})
    assert check("rest0", 5, data) == ""                  # held by friction, still a gravity stop
    data["rest0"] = shoulder(model, 5)
    # The back swing counts from hanging, not from where friction left the arm.
    assert "2° back" in check("move1", -2, data)
    assert check("move1", -10, data) == ""


def test_opposite_friction_stops_cancel(model):
    """The first and last J1 readings repeat one side. They must not pull the estimate."""
    data = g.example(model)
    baseline = analyse(model, data)["estimates_deg"]["J1"]
    for key, deg in (("base", -4), ("rest0", 4), ("rest1", -4), ("move2", -4), ("move3", -4), ("rest3", -4)):
        data[key][0] = shoulder(model, deg)[0]
    r = analyse(model, data)
    assert r["findings"], r["issues"]
    assert r["estimates_deg"]["J1"] == pytest.approx(baseline, abs=.1)
    assert r["findings"]["J1"]["uncertainty_deg"] == pytest.approx(4, abs=.05)
    assert r["status"] == "REVIEW" and r["software_offset_rad"] is None


@pytest.mark.parametrize("out, back, clear", [(22, 14, True), (16, 12, True), (32, 16, True),
                                               (22, 8, False), (22, 20, False), (8, 14, False)])
def test_wrist_needs_the_checked_clearance(model, out, back, clear):
    data = g.example(model)
    row = next(row for row in g.steps(model) if row.key == "low7")
    q = np.array(data["low7"])
    signs = [-g.jc.expected_sign(model, j, model.guide_rest) for j in (1, 2)]
    q[:2] = model.guide_rest[:2] + np.array([signs[0]*back, -signs[1]*out])*g.D
    problem = g.sample_problem(row, q, data, model, confirmed=True)
    assert (problem == "") == clear, problem
