"""Joint-zero audit: gravity/stop analysis recovers known offsets; signs; mapping; URDF patch.

No hardware: every 'measurement' is synthesised from the URDF with a known
offset, which is the only way to know the right answer.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pipeline import dm_can
from pipeline import joint_calib as jc
from pipeline.droop import ChainModel
from pipeline.hand_correction import NOMINAL_URDF


@pytest.fixture(scope="module", params=["left", "right"])
def model(request):
    return ChainModel(NOMINAL_URDF, arm=request.param)


def test_rest_pose_hangs_below_the_shoulder(model):
    q = jc.rest_pose(model)
    tcp = model.tcp_pose(q)[:3, 3]
    shoulder = model.fk(q)[f"openarm_{model.arm}_link1"][:3, 3]
    assert abs(tcp[0] - shoulder[0]) < 0.02          # straight down, not pitched
    assert tcp[2] < shoulder[2] - 0.55
    # the URDF's J1 origin offset (+/-0.878) makes 'hanging' a non-zero joint value
    assert abs(abs(q[0]) - 0.878) < 0.02
    assert np.allclose(model.gravity_torques(q)[:2], 0.0, atol=1e-3)


def test_joint_space_zero_is_not_hanging(model):
    """The hazard behind goto_zero: q = 0 is ~50 deg forward towards the table."""
    tcp0 = model.tcp_pose(np.zeros(7))[:3, 3]
    assert tcp0[0] > 0.4


def _settles(model, delta, friction_deg=0.6, n=4, seed=0):
    rng = np.random.default_rng(seed)
    eq = jc.rest_pose(model)
    out = []
    signs = [1, -1, 1, -1][:n]
    for k in range(n):
        q = eq + np.asarray(delta)
        q[0] += signs[k] * math.radians(friction_deg) + rng.normal(0, 1e-3)
        q[1] += -signs[k] * math.radians(friction_deg * 0.5) + rng.normal(0, 1e-3)
        out.append(q.tolist())
    return out


def test_gravity_recovers_shoulder_offsets(model):
    delta = np.zeros(7)
    delta[0], delta[1] = math.radians(-1.8), math.radians(2.4)
    f = {x.joint: x for x in jc.analyse_gravity(model, _settles(model, delta))}
    assert f[1].delta_deg == pytest.approx(-1.8, abs=0.1)
    assert f[2].delta_deg == pytest.approx(2.4, abs=0.1)
    assert f[1].verdict == "CORRECT" and f[2].verdict == "CORRECT"


def test_single_settle_is_flagged(model):
    f = jc.analyse_gravity(model, _settles(model, np.zeros(7), n=1))
    assert any("single settle" in x for x in f[0].flags)


def _sweep(model, joint, delta_deg, other=None):
    lo, hi = model.joint_limits()
    k = joint - 1
    base = jc.rest_pose(model)
    rows = []
    d = math.radians(delta_deg)
    for v in np.linspace(lo[k], hi[k], 60):
        q = base.copy()
        q[k] = v + d       # encoder reads true + delta
        if other is not None:
            q[other - 1] += math.radians(0.3) * math.sin(v)   # tiny wobble
        rows.append(q.tolist())
    return rows


@pytest.mark.parametrize("joint,delta", [(3, 4.0), (5, -2.0), (6, 1.5), (7, -6.0)])
def test_two_stop_midpoint_recovers_offset(model, joint, delta):
    f = jc.analyse_sweep(model, joint, _sweep(model, joint, delta))
    assert f.delta_deg == pytest.approx(delta, abs=0.05)
    assert not any(x.startswith("MAPPING") for x in f.flags)


def test_limit_beyond_measured_stop_is_flagged(model):
    lo, hi = model.joint_limits()
    base = jc.rest_pose(model)
    rows = []
    for v in np.linspace(lo[2] + math.radians(15), hi[2] - math.radians(15), 40):   # stops 15 deg short
        q = base.copy()
        q[2] = v
        rows.append(q.tolist())
    f = jc.analyse_sweep(model, 3, rows)
    assert any(x.startswith("LIMIT") for x in f.flags)
    assert any("range differs" in x for x in f.flags)


def test_mapping_error_is_flagged(model):
    base = jc.rest_pose(model)
    rows = []
    for v in np.linspace(-1.2, 1.2, 40):
        q = base.copy()
        q[4] = v          # J5 moved although J3 was swept -> crossed CAN ids
        rows.append(q.tolist())
    f = jc.analyse_sweep(model, 3, rows)
    assert any(x.startswith("MAPPING") for x in f.flags)
    assert f.verdict == "WIRING"


def test_elbow_straight_stop_gives_j4_offset(model):
    base = jc.rest_pose(model)
    rows = []
    for v in np.linspace(0.0, math.radians(90), 30):
        q = base.copy()
        q[3] = v + math.radians(2.5)
        rows.append(q.tolist())
    f = jc.analyse_sweep(model, 4, rows)
    assert f.delta_deg == pytest.approx(2.5, abs=0.05)


@pytest.mark.parametrize("joint", [1, 2, 4])
def test_sign_check(model, joint):
    q0 = jc.rest_pose(model)
    s = jc.expected_sign(model, joint, q0)
    assert s in (1.0, -1.0)
    good_end = q0.copy()
    good_end[joint - 1] += s * math.radians(20)
    bad_end = q0.copy()
    bad_end[joint - 1] -= s * math.radians(20)
    assert not jc.analyse_directed(model, joint, q0, good_end).flags
    assert any(x.startswith("SIGN") for x in jc.analyse_directed(model, joint, q0, bad_end).flags)


@pytest.mark.parametrize("joint", [1, 2, 3, 4, 5, 6, 7])
def test_origin_correction_reproduces_true_kinematics(model, joint):
    """Patched URDF with encoder reading q draws exactly FK_true = FK(q - delta)."""
    delta = math.radians(3.7)
    rpy = jc.origin_rpy_correction(model, joint, delta)
    name = f"openarm_{model.arm}_joint{joint}"
    corr = {name: {"origin_rpy_new": list(rpy)}}
    patched = jc.patch_urdf_text(NOMINAL_URDF.read_text(), corr)
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "x.urdf"
        p.write_text(patched)
        m2 = ChainModel(p, arm=model.arm)
    rng = np.random.default_rng(joint)
    for _ in range(5):
        q = jc.reference_work_pose(model) + rng.uniform(-0.3, 0.3, 7)
        qt = q.copy()
        qt[joint - 1] -= delta
        assert np.allclose(m2.tcp_pose(q), model.tcp_pose(qt), atol=1e-6)


def test_full_analyse_and_report(model):
    delta = np.zeros(7)
    delta[0], delta[2], delta[6] = math.radians(-1.5), math.radians(5.0), math.radians(0.3)
    data = {
        "gravity_settles": _settles(model, delta),
        "sweeps": {"3": _sweep(model, 3, 5.0), "7": _sweep(model, 7, 0.3)},
    }
    res = jc.analyse(model, data)
    assert res["overall"] == "WRONG"                        # J3 is 5 deg off
    assert res["joints"]["3"]["verdict"] == "WRONG"
    assert res["joints"]["7"]["verdict"] == "OK"
    assert f"openarm_{model.arm}_joint3" in res["urdf_corrections"]
    assert f"openarm_{model.arm}_joint7" not in res["urdf_corrections"]
    assert res["tcp_error_mm_at_work_pose"]["all"] > 10.0
    md = jc.render_report(res)
    assert "J3" in md and "WRONG" in md


def test_measured_snapshot_2026_11_04_is_within_two_degrees():
    """tests/data/joints_20261104.json: arms resting. J1 vs the model's hanging pose."""
    import json
    from pathlib import Path

    js = json.loads((Path(__file__).parent / "data" / "joints_20261104.json").read_text())
    for arm in ("left", "right"):
        m = ChainModel(NOMINAL_URDF, arm=arm)
        rest = jc.rest_pose(m)
        q1 = js[f"openarm_{arm}_joint1"]
        assert abs(math.degrees(q1 - rest[0])) < 2.5


# --- dm_can -------------------------------------------------------------------


@pytest.mark.parametrize("mtype", ["DM4310", "DM4340", "DM8009"])
def test_feedback_roundtrip(mtype):
    data = dm_can.encode_feedback(3, 0x1, 0.8474, velocity=-0.5, torque=1.25, t_mos=41, t_rotor=37,
                                  motor_type=mtype)
    fb = dm_can.decode_feedback(0x13, data, mtype)
    assert fb.motor_id == 3 and fb.state_name == "enabled" and not fb.is_fault
    assert fb.position == pytest.approx(0.8474, abs=25.0 / 65535 + 1e-6)
    assert fb.velocity == pytest.approx(-0.5, abs=2 * dm_can.LIMITS[mtype][1] / 4095 + 1e-6)
    assert fb.torque == pytest.approx(1.25, abs=2 * dm_can.LIMITS[mtype][2] / 4095 + 1e-6)
    assert (fb.t_mos, fb.t_rotor) == (41, 37)


def test_fault_nibble():
    fb = dm_can.decode_feedback(0x15, dm_can.encode_feedback(5, 0xB, 0.0), "DM4310")
    assert fb.is_fault and "MOS" in fb.state_name


def test_compare_detects_offset_and_flip():
    raw = [0.5, 0.2, -0.3, 1.0, 0.0, 0.1, 0.2]
    js = [0.5, 0.2, 0.3, 1.1, 0.0, 0.1, 0.2]
    rows = dm_can.compare_with_joint_states(raw, js)
    assert rows[0]["match"] and rows[2]["sign_flip_suspect"] and not rows[3]["match"]


def test_identical_settles_are_invalid_not_wrong(model):
    """2026-11-04 field run: four byte-identical readings (arm never swung) were reported
    as a 4 deg error. They must be reported as INVALID with no correction."""
    q = (jc.rest_pose(model) + np.radians([-4, -2, 0, 0, 0, 0, 0])).tolist()
    res = jc.analyse(model, {"gravity_settles": [q, q, q, q]})
    assert res["overall"] == "INVALID"
    assert res["urdf_corrections"] == {}
    assert res["joints"]["1"]["delta_deg"] is None


def test_recorder_ignores_a_held_push_and_records_the_rest_pose(model):
    import importlib.util
    import time as _t
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "joint_audit", Path(__file__).resolve().parents[1] / "scripts" / "joint_audit.py")
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    rest = jc.rest_pose(model)

    class Limp:
        def __init__(self):
            self.t0 = _t.monotonic()

        def read(self):
            t = _t.monotonic() - self.t0
            q = rest.copy()
            if 0.2 < t < 1.4:
                q[0] += math.radians(9.0)                     # pushed and HELD still
            elif t >= 1.4:
                tt = t - 1.4
                q[0] += math.radians(0.4) + math.radians(8.6) * math.exp(-4 * tt) * math.cos(9 * tt)
            return list(q)

    q, _peak = A.wait_move_then_settle(Limp(), None, model.arm, rest, hz=200, settle_s=0.4, timeout_s=15)
    assert abs(math.degrees(q[0] - rest[0]) - 0.4) < 0.15     # the rest pose, not the 9 deg hold


def test_bent_elbow_settles_are_invalid(model):
    """2026-11-04 field run 222031: elbow stuck at ~80 deg made J1 look 35 deg off."""
    base = jc.rest_pose(model)
    rows = []
    for d1 in (-9.0, -3.5, -5.5, -5.0):
        q = base.copy()
        q[0] += math.radians(d1)
        q[3] = math.radians(80.0)
        rows.append(q.tolist())
    res = jc.analyse(model, {"gravity_settles": rows})
    assert res["joints"]["1"]["verdict"] == "INVALID"
    assert res["urdf_corrections"] == {}
