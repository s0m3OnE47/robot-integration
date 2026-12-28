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
from pipeline.hand_correction import NOMINAL_URDF


@pytest.fixture(scope="module", params=["left", "right"])
def model(request):
    return g.load_model(request.param)


@pytest.fixture(autouse=True)
def nothing_to_clean_up(monkeypatch):
    """Whatever this machine's CAN bus and robot software do, a window test must not depend on it."""
    monkeypatch.setattr("pipeline.arm_release.needs", lambda iface: [])
    monkeypatch.setattr("pipeline.arm_release.prepare", lambda *a, **k: pytest.fail("Unexpected clean-up"))


def analyse(model, data, practice=False, confirmed_endpoints=None):
    if confirmed_endpoints is None:
        confirmed_endpoints = [row.key for row in g.steps(model) if row.confirmation]
    return g.report(model, data, practice=practice, source_hash=model.guide_hash,
                    confirmed_endpoints=confirmed_endpoints)


def test_model_match_and_new_zero(model):
    assert model.guide_hash == hashlib.sha256(NOMINAL_URDF.read_bytes()).hexdigest()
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


@pytest.mark.parametrize("problem", ["partial", "bent", "reversed", "identical",
                                     "limited", "offset", "bad centre", "no fixture", "spread"])
def test_reject_suspect_measurements(model, problem):
    data = g.example(model)
    if problem == "partial":
        del data["high7"]
    if problem == "bent":
        data["rest0"][3] = .42
    if problem == "reversed":
        data["move0"] = data["move1"].copy()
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
    assert len(seq) == len({row.key for row in seq}) == 39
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


def test_clearance_samples_cover_every_step_and_the_movement_test(model):
    from scripts.check_zero_clearance import samples

    rows = g.steps(model)
    poses = {row.key: row.target for row in rows}
    assert np.allclose(poses["centre7"], poses["centre6"])
    assert np.allclose(poses["finish"], poses["centre5"])
    assert np.allclose(poses["finish"], poses["base"])
    cases = [(key, width) for arm, key, width, *_ in samples() if arm == model.arm]
    suffixes = ("", "_A", "_B", "_AB") if model.movement_model.correction else ("",)
    assert {key for key, _ in cases} == {row.key for row in rows} | {
        f"test{j}{suffix}" for j in range(1, 9) for suffix in suffixes}
    assert {width for key, width in cases if key == "open8"} == set(np.linspace(0., .044, 45))
    # The full sweeps are covered from stop to stop, and so is the way there from hanging.
    lo, hi = (np.array(v) for v in model.joint_limits())
    for j in g.FIXTURE_JOINTS:
        q = np.array([s[3:] for s in samples() if s[0] == model.arm and s[1] in (f"low{j}", f"high{j}")])
        ends = [np.clip(v[j-1], lo[j-1], hi[j-1]) for v in g.endpoint_references(model)]
        assert q[:, j-1].min() == pytest.approx(ends[0]) and q[:, j-1].max() == pytest.approx(ends[1])
        first = next(s[3:] for s in samples() if s[0] == model.arm and s[1] == f"fixture{j}")
        assert np.allclose(first, np.clip(model.guide_rest, lo, hi))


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


GRAVITY = {"base", "rest0", "rest1", "rest3"}


def test_no_step_depends_on_another_motor(model):
    """Field report, 2026-12-27: J6 stopped because the held arm had sagged at J1 and J2."""
    rng = np.random.default_rng(1)
    rows = g.steps(model)
    data = g.example(model)
    for row in rows:
        others = [k for k in range(8) if k != row.joint-1 and not (row.key in GRAVITY and k == 3)
                  and not (row.key == "base" and k == 1)]
        own = {r.key: data[r.key] for r in rows if r.joint == row.joint or r.key == "base"}
        for _ in range(20):
            q = np.array(data[row.key])
            q[others] = rng.uniform(-1.5, 1.5, len(others))
            # Neither the pose of the others nor their missing steps may matter.
            assert g.sample_problem(row, q, own, model, confirmed=True) == "", row.key


def test_hanging_steps_still_need_a_straight_elbow(model):
    """A bent elbow moves the weight, so the shoulder really does settle elsewhere."""
    data = g.example(model)
    for row in g.steps(model):
        q = np.array(data[row.key])
        q[3] += 7*g.D
        problem = g.sample_problem(row, q, data, model, confirmed=True)
        assert ("where the shoulder hangs" in problem) == (row.key in GRAVITY), row.key


def test_turning_the_wrong_motor_is_not_recorded(model):
    row = next(row for row in g.steps(model) if row.key == "low5")
    q = np.zeros(8)
    q[2] = -1.5
    assert "J5 reads +0.0°" in g.sample_problem(row, q, {}, model, confirmed=True)


@pytest.mark.parametrize("joint", [3, 5, 6, 7])
def test_one_motor_gets_its_own_result(model, joint):
    full = g.example(model)
    data = {key: full[key] for key in (f"low{joint}", f"high{joint}", f"centre{joint}")}
    for n, q in enumerate(data.values()):
        q[joint-1] += .5*g.D
        q[0] += n*40*g.D                          # the arm moved more than J6 does: harmless
    r = analyse(model, data)
    assert r["status"] == "INCOMPLETE" and r["software_offset_rad"] is None
    assert r["motors"][f"J{joint}"] == dict(status="MEASURED", issues=[])
    whole = analyse(model, g.example(model))["estimates_deg"][f"J{joint}"]
    assert r["estimates_deg"] == {f"J{joint}": pytest.approx(whole + .5, abs=.01)}
    assert all(m["status"] == "INCOMPLETE" for name, m in r["motors"].items() if name != f"J{joint}")


@pytest.mark.parametrize("joint, keys", [(1, ("base", "move0", "rest0", "move1", "rest1")),
                                           (2, ("base", "move2", "move3", "rest3"))])
def test_each_shoulder_motor_needs_only_its_own_swings(model, joint, keys):
    full = g.example(model)
    r = analyse(model, {key: full[key] for key in keys})
    assert list(r["estimates_deg"]) == [f"J{joint}"]
    assert r["motors"][f"J{joint}"]["status"] == "MEASURED", r["motors"]


def test_last_session_is_found_and_rechecked(model, tmp_path):
    def save(name, data, **change):
        report = {**analyse(model, data), **change}
        (tmp_path/f"{name}_{model.arm}_readings.json").write_text(json.dumps(report))
    assert g.last_session(model, tmp_path) is None
    full = g.example(model)
    part = {key: full[key] for key in ("base", "low6", "high6")}
    part["high6"] = [0.]*8                       # not a stop: must not come back
    save("20260101_1", {**part, "out": full["base"]})    # a step older versions had
    _, data, confirmed = g.last_session(model, tmp_path)
    assert list(data) == ["base", "low6"] and confirmed == {"low6"}
    save("20260101_2", part, urdf_sha256="old")
    save("20260101_3", part, practice=True)
    (tmp_path/f"20260101_4_{model.arm}_readings.json").write_text("{")
    assert list(g.last_session(model, tmp_path)[1]) == ["base", "low6"]
    assert g.last_session(model, tmp_path, max_age_hours=0) is None
    save("20260101_5", full)                       # finished: its report and movement test open again
    assert set(g.last_session(model, tmp_path)[1]) == {row.key for row in g.steps(model)}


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


def test_words_match_where_the_model_takes_the_hand(model):
    """The left J7 was corrected in the model on 2026-12-25, but its words were typed in by hand."""
    seen = {}
    rows = {row.key: row for row in g.steps(model)}
    for row in rows.values():
        if row.kind not in ("low", "high", "move") or row.joint in (3, 4, 5):
            continue
        i = row.joint-1
        start = model.guide_rest.copy() if row.fixture else row.target.copy()  # a sweep names the straight arm
        start[i] = model.guide_rest[i]
        nudged = start.copy()
        nudged[i] += np.sign(row.target[i]-start[i])*.05
        x, y, _ = model.tcp_pose(nudged)[:3, 3] - model.tcp_pose(start)[:3, 3]
        word = row.title.removeprefix(f"Check J{row.joint} toward ").split(" · ")[-1].split()[-1]
        seen[row.key] = word
        outward = y if model.arm == "left" else -y
        assert {"forward": x, "back": -x, "outward": outward, "inward": -outward,
                "left": y, "right": -y}[word] > .005 or row.key == "move3", row.key
    assert (seen["low7"], seen["high7"]) == ("back", "forward")   # both arms, since both turn about +Y
    assert [row.title.split()[-1] for row in g.steps(model) if row.key in ("low3", "high3", "low5", "high5")] == [
        "counterclockwise", "clockwise"]*2


@pytest.mark.parametrize("joint, angles", [(1, (-60, 0, 30)), (2, (-40, 0)), (4, (.6, 20, 45, 90))])
def test_any_marked_angle_is_a_fixture_reference(model, joint, angles):
    rows = {row.key: row for row in g.steps(model)}
    side = 1 if model.arm == "left" or joint == 4 else -1
    for angle in angles:
        data = g.example(model)
        mark = data[f"fixture{joint}"]
        mark[joint-1] = side*angle*g.D
        data[f"centre{joint}"][joint-1] = mark[joint-1] + 2*g.D
        result = analyse(model, data)
        assert result["motors"][f"J{joint}"]["status"] == "MEASURED", (angle, result["issues"])
        # The mark must still be found again, and each stop needs a real turn from it.
        data[f"centre{joint}"][joint-1] = mark[joint-1] + 6*g.D
        assert "Line up the same marks" in g.sample_problem(
            rows[f"centre{joint}"], data[f"centre{joint}"], data, model, confirmed=True)
        far = "high" if joint == 4 or model.arm == "right" else "low"
        assert "stop is expected near" in g.sample_problem(
            rows[f"{far}{joint}"], mark, data, model, confirmed=True)
    mark[joint-1] = side*300*g.D
    assert "outside its travel" in g.sample_problem(
        rows[f"fixture{joint}"], mark, data, model, confirmed=True)


def test_full_range_pictures_show_the_mounted_arm_and_a_way_there(model):
    """2026-12-27: Aniket moves the mounted arm by hand, so the model has to show the whole arm."""
    rows = {row.key: row for row in g.steps(model)}
    lo, hi = g.endpoint_references(model)
    for j in g.FIXTURE_JOINTS:
        mark, low, high, back = (rows[f"{kind}{j}"] for kind in ("fixture", "low", "high", "centre"))
        assert np.allclose(mark.start, model.guide_rest) and mark.via
        for end, value in ((low, lo[j-1]), (high, hi[j-1])):
            assert end.target[j-1] == value
            others = np.arange(7) != j-1
            assert np.allclose(end.target[others], mark.target[others])     # only the checked joint turns
        assert np.allclose(back.target, mark.target)
        assert "falls if you let go" in mark.cue
        held = np.r_[mark.target, 0.]
        assert g.pose_note(low, held) == ""
        held[j-1] += 1.
        assert g.pose_note(low, held) == ""                                 # turning the joint is the task
        other = 1 if j != 2 else 0
        held[other] += 20*g.D
        assert g.pose_note(low, held).startswith(f"J{other+1} is at")
        assert g.sample_problem(low, np.r_[low.target, 0.], {f"fixture{j}": [*mark.target, 0.]},
                                model, confirmed=True) == ""
    assert g.pose_note(rows["low7"], np.ones(8)) == ""


def test_along_goes_through_every_pose_at_an_even_speed():
    a, b, c = np.zeros(2), np.array([1., 0]), np.array([1., 3.])
    assert np.allclose(g.along((a, b, c), .25), b)
    assert np.allclose(g.along((a, b, c), .625), [1, 1.5])
    assert np.allclose(g.along((a, b, c), 1.), c) and np.allclose(g.along((a, a, c), 0.), a)
    assert np.allclose(g.along((a, a), .5), a)


def test_movement_test_words_match_the_model(model):
    side = 1 if model.arm == "left" else -1
    for move in g.movements(model):
        j = move.joint
        (first, sign), (second, back) = move.ways
        assert sign == -back and first != second
        start, out, *other, end = move.turns
        assert start == end and np.allclose(move.pose, model.guide_rest)
        assert out-start == pytest.approx(sign*5*g.D)
        assert [v-start for v in other] == ([] if j in (2, 4, 8) else [pytest.approx(back*5*g.D)])
        assert np.allclose(move.legs, np.array(move.turns[1:])-start)
        if j == 8:
            assert (first, sign) == ("open", np.sign(g.GRIPPER_OPEN_RAD))
            continue
        if j == 4:
            assert (first, sign) == ("bend", 1)
            continue
        nudged = move.pose.copy()
        nudged[j-1] += sign*.05
        if j in (3, 5):
            turn = model.fk(move.pose), model.fk(nudged)
            link = f"openarm_{model.arm}_link{j}"
            rel = turn[1][link][:3, :3] @ turn[0][link][:3, :3].T
            assert ("counterclockwise" if rel[1, 0] > 0 else "clockwise") == first
            continue
        x, y, _ = model.tcp_pose(nudged)[:3, 3] - model.tcp_pose(move.pose)[:3, 3]
        assert {"forward": x, "back": -x, "outward": y*side, "inward": -y*side,
                "robot left": y, "robot right": -y}[first] > .003, j
        if j == 2:
            assert first == "outward"                   # never inward of hanging: the stand is there


def test_motors_are_only_powered_from_hanging(model):
    side = 1 if model.arm == "left" else -1
    lo, hi = g.start_box(model)
    good = np.r_[(lo+hi)/2, 0.]
    assert not g.power_problem(model, good)
    forward = -1 if model.arm == "left" else 1
    for i, change, words in ((0, forward*9*g.D, "Move J1 about"), (0, -forward*9*g.D, "Move J1 about"),
                             (1, side*9*g.D, "J2"), (1, -side*9*g.D, "J2"), (3, 40*g.D, "straight"),
                             (4, 15*g.D, "J5"), (6, -9*g.D, "J7"), (7, -1.2, "gripper")):
        q = good.copy()
        q[i] += change
        assert words in g.power_problem(model, q), (i, change)
    # Doing what the message says ends the problem.
    q = good.copy()
    q[0] = lo[0]-3.5*g.D
    text = g.power_problem(model, q)
    assert "about 4°" in text and g.hand_direction(model, 1, model.guide_rest, 1) in text
    q[0] += 4*g.D
    assert not g.power_problem(model, q)


def test_real_hanging_readings_of_the_left_arm():
    """2026-12-27: the arm hangs a little differently each time. Friction holds it there."""
    model = g.load_model("left")
    base = [.875, -.039, .007, .031, .02, -.008, -.008, -.008]
    if model.movement_model.correction:
        assert "Move J2 about 2° outward" in g.power_problem(model, base)
        assert g.start_box(model)[1][1] == pytest.approx(model.guide_rest[1] - 4*g.D)
        base[1] = -.08
    assert not g.power_problem(model, base)
    assert g.power_problem(model, [.825, *base[1:]]).startswith(
        "The arm must hang straight and clear first. Move J1 about 2° back")
    expected = 3 if model.movement_model.correction else 1
    assert f"Move J2 about {expected}° outward" in g.power_problem(model, [base[0], -.02, *base[2:]])
    assert "gripper" in g.power_problem(model, [*base[:7], -1.205])      # as the last step leaves it
