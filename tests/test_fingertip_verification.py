import json

import numpy as np
import pytest

from scripts.verify_fingertips import MESH, STUDY, Study, changes, vector


@pytest.fixture(scope="module")
def model():
    if not MESH.exists() or not STUDY.exists():
        pytest.skip("local replay assets unavailable")
    return Study(json.loads(STUDY.read_text()))


def sample():
    return dict(encoder_rad=[.122, -.798, 1.043, .891, -1.207, .041, -1.112],
                width_mm=0, local_table_mm=[247, 247], gap_mm=[22, 23],
                joint_error_rad=.002, table_error_mm=1, width_error_mm=1, gap_error_mm=1)


def test_replay(model):
    data = json.loads(STUDY.read_text())
    for key in model.fits:
        expected = data["nominal_mm"] if key == "nominal" else data["models"][key]["full_mm"]
        assert min(model.gaps(model.seed, 0, 247, key)) == pytest.approx(expected[1], abs=.01)
    r = model.compare(sample())
    assert "nominal discrepancy exceeds stated inputs" in r["issues"]
    assert r["models"]["B"]["measured_minus_predicted_mm"][0] == pytest.approx(-5.185, abs=.01)


def test_matrix(model):
    rows = model.simulate()
    assert len(rows) == 27
    assert all(not r["issues"] for r in rows)
    assert all(abs(min(r["models"]["B"]["predicted_mm"])-r["target_mm"]) < .1 for r in rows)
    assert max(abs(np.diff(r["models"]["B"]["predicted_mm"])[0]) for r in rows) > 10


def test_desk():
    a = sample()
    b = dict(a, local_table_mm=[222, 222], gap_mm=[47, 48])
    assert changes(a, b) == dict(changed_above_resolution=["desk relative to base"],
                                  finger_height_change_mm=[0, 0])
    b["encoder_rad"] = [0]*7
    assert changes(a, b)["changed_above_resolution"] == ["arm", "desk relative to base"]
    assert changes(a, dict(a, width_mm=40))["changed_above_resolution"] == ["jaw"]


def test_limits(model):
    q = np.array([-.2532, -.7652, 1.5, 1.3333, 1.477, -.7265, .979])
    assert not model.limits(q, .002)
    assert "J3" in model.limits(q-model.gravity.predict(q).dq, .002)
    assert "J3" in model.limits(q, .034)
    assert any("contact" in x for x in model.compare(dict(sample(), gap_mm=[0, 5]))["issues"])


@pytest.mark.parametrize("bad", [[1], [1, np.nan], ["2", "3"]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        vector(bad, 2)


@pytest.mark.parametrize("bad", [dict(width_mm=90), dict(joint_error_rad=-1), dict(encoder_rad=[0])])
def test_refusal(model, bad):
    with pytest.raises(ValueError):
        model.compare(dict(sample(), **bad))
