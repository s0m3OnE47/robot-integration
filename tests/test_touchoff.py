"""Table touch-off: the touch loop, its aborts, the plane fit and the per-session check (offline; no robot)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import touchoff as TO  # noqa: E402

EST = 0.2355


def _plan(xy=(0.25, 0.10)):
    hover = EST + TO.HOVER_ABOVE_M
    zs = [hover - TO.STEP_M * (k + 1) for k in range(int((TO.HOVER_ABOVE_M + TO.SEARCH_BELOW_M) / TO.STEP_M))]
    return TO.PointPlan(xy=xy, yaw_deg=0.0, q_hover=[0.0] * 7, steps_q=[[float(k)] * 7 for k in range(len(zs))],
                        steps_tip_z=zs, hover_tip_z=hover, hover_guard_mm=27.0, force_n_per_mm=0.5,
                        joint_margin_rad=0.2, q_high_hover=[9.0] * 7)


class FakeArm:
    """Commands follow the plan's tip heights; a rigid table at ``table`` stops them; faults on request."""

    def __init__(self, plan, table, noise_mm=0.05, obstacle=None, lateral=0.0, jump_at=None, err_mm=0.0, seed=0):
        self.plan, self.table, self.obstacle = plan, table, obstacle
        self.rng = np.random.default_rng(seed)
        self.noise, self.lateral, self.jump_at, self.err = noise_mm * 1e-3, lateral, jump_at, err_mm * 1e-3
        self.z = None
        self.calls = []

    def goto(self, q, seconds):
        self.calls.append(list(q))
        if list(q) == self.plan.q_hover:
            self.z = self.plan.hover_tip_z
        elif list(q) == self.plan.q_high_hover:
            self.z = self.plan.hover_tip_z + 0.12
        else:
            self.z = self.plan.steps_tip_z[int(q[0])]

    def read(self):
        floor = self.table if self.obstacle is None else max(self.table, self.obstacle)
        n = len(self.calls)
        return {"tip_z_pred": self.z, "tip_z_meas": max(self.z + self.err, floor) + self.rng.normal(0, self.noise),
                "lateral_mm": self.lateral, "torque_jump": self.jump_at is not None and n >= self.jump_at}


@pytest.mark.parametrize("offset_mm", [-6.0, -2.0, 0.0, 2.0, 6.0])
def test_touch_finds_the_table_within_half_a_millimetre(offset_mm):
    p = _plan()
    arm = FakeArm(p, EST + offset_mm * 1e-3)
    r = TO.touch(arm, p, EST, log=lambda *_: None)
    assert r.ok, r.reason
    assert abs(r.table_z - (EST + offset_mm * 1e-3)) < 0.5e-3
    assert r.max_residual_mm < TO.ABORT_PRESS_MM                    # stopped before pressing hard
    assert arm.calls[-1] == p.q_high_hover                          # always ends high over the point


@pytest.mark.parametrize("kw,needle", [
    ({"obstacle": EST + 0.012}, "something is in the way"),
    ({"lateral": 3.0}, "sideways"),
    ({"jump_at": 5}, "torque"),
    ({"err_mm": 4.0}, "baseline"),
])
def test_faults_abort_and_return_high(kw, needle):
    p = _plan()
    arm = FakeArm(p, EST, **kw)
    r = TO.touch(arm, p, EST, log=lambda *_: None)
    assert not r.ok and needle in r.reason, r.reason
    assert arm.calls[-1] == p.q_high_hover


def test_no_table_in_the_search_window_aborts():
    p = _plan()
    arm = FakeArm(p, EST - 0.05)
    r = TO.touch(arm, p, EST, log=lambda *_: None)
    assert not r.ok and "no contact" in r.reason and arm.calls[-1] == p.q_high_hover


def test_plane_fit_and_camera_error():
    pts = [(0.20, 0.04), (0.29, 0.07), (0.29, 0.16), (0.20, 0.13)]
    true = {"a": 0.004, "b": -0.006, "c": 0.236}
    touches = [(x, y, true["a"] * x + true["b"] * y + true["c"]) for x, y in pts]
    pl = TO.fit_plane(touches)
    assert pl["max_residual_mm"] < 0.01 and abs(pl["c"] - 0.236) < 1e-6
    cv = TO.camera_vs_robot({"top_z": 0.2385, "plane": None}, pl, pts)
    assert all(abs(v - (0.2385 - (true["a"] * x + true["b"] * y + 0.236)) * 1e3) < 0.01
               for v, (x, y) in zip(cv["camera_minus_robot_mm"], pts))


def test_session_check_refuses_beyond_2_mm(tmp_path):
    fixed = {"plane": {"a": 0.0, "b": 0.0, "c": 0.2360}, "points_xy": [(0.2, 0.04), (0.29, 0.16)]}
    assert TO.session_check({"top_z": 0.2375}, fixed)["ok"] is True          # 1.5 mm
    bad = TO.session_check({"top_z": 0.2385}, fixed)                          # 2.5 mm
    assert bad["ok"] is False and "refuse" in bad["reason"]
    assert TO.session_check({"top_z": 0.2385}, path=tmp_path / "none.json")["ok"] is None


def test_preflight_refuses_when_the_camera_disagrees_with_the_touched_plane():
    from pipeline import layout_preflight as LP
    from pipeline.autonomy import DEFAULT_WORKSPACE, LIVE_ZONE_1127_REARRANGED

    v = LP.verdict({"fixed_table_check": {"ok": False, "reason": "camera table 2.6 mm from the touched plane"}},
                   None, {"stock": DEFAULT_WORKSPACE, "extension": LIVE_ZONE_1127_REARRANGED})
    assert not v["ok"] and "touched plane" in v["reasons"][0]


def test_execute_refuses_without_the_user_or_a_fresh_plan():
    sys.path.insert(0, str(ROOT / "scripts"))
    import table_touchoff as TT

    assert TT.main(["--execute", "--camera-session", "x"]) == 2                              # no --user-present
    assert TT.main(["--execute", "--user-present", "--camera-session", "x"]) == 2           # no plan file
