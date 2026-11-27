"""Live backend: a refused drop never leads to an executed grasp (Bunty 361f73ad).

The pick that ends in place_in is planned as one set (grasp, lift, carry, drop) before the first motion; if the
drop is refused for every grasp the loop may try, grasp() fails and nothing has moved."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pipeline import skills as S  # noqa: E402
from pipeline import place_box as PB  # noqa: E402
from test_autonomy import FakeExecutor, FakePerceiver, candidate, perception  # noqa: E402

BOX = {"centre_xyz": [0.35, -0.02, 0.354], "yaw_rad": 0.09, "inner_l_m": 0.345, "inner_w_m": 0.101,
       "wall_m": 0.005, "floor_z": 0.245, "rim_z": 0.354}


class CuroboLike(FakeExecutor):
    """select_candidate + plan_place like CuroboPickExecutor; records every motion."""

    def __init__(self, drop_ok):
        super().__init__([0.012])
        self.drop_ok = list(drop_ok)
        self.place_calls = 0
        self._cache_store = {"grasp": "cached", "drop": None}

    def select_candidate(self, perception, tried, plan_fn=None, box=None, prompt=""):
        c = perception.candidates[0]
        return c, plan_fn(c), {"cache": None}

    def plan_place(self, box, held, run_dir=None, finger_q=None):
        self.calls.append(("plan_place",))
        ok = self.drop_ok[min(self.place_calls, len(self.drop_ok) - 1)]
        self.place_calls += 1
        pp = PB.PlacePlan(ok=False)
        pp.code, pp.reason = ("ok", "planned") if ok else ("unreachable", "guard: place_descend -3.2 mm")
        pp.ok = ok
        return pp


def backend(ex):
    world = S.WorldState()
    world.objects["remote_control_1"] = S.ObjectState(id="remote_control_1", label="remote control",
                                                      xyz=(0.25, 0.0, 0.24))
    world.objects["box_2"] = S.ObjectState(id="box_2", label="box", xyz=(0.35, -0.02, 0.30))
    per = FakePerceiver([perception([candidate(0.25, 0.0, 0.25)], [0.25, 0.0, 0.24])], [[0.25, 0.0, 0.30]])
    rb = S.RealBackend(executor=ex, perceive=per, hand_eye={"placeholder": False, "path": "t.yaml"}, world=world,
                       arm="left", plan_only=False, box_geometry=lambda c: dict(BOX), support_z=lambda: 0.236,
                       log=lambda *_: None)
    rb.full_set = True
    return rb


def test_refused_drop_never_executes_the_grasp():
    ex = CuroboLike(drop_ok=[False])
    rb = backend(ex)
    with pytest.raises(S.SkillFailure):
        rb.grasp("remote_control_1")
    assert ex.place_calls >= 1
    assert [c for c in ex.calls if c[0] in ("move", "open", "close")] == []
    assert ex._cache_store["grasp"] is None              # the cached grasp is not offered again


class FirstMotion(Exception):
    pass


def test_drop_planned_before_the_first_motion():
    ex = CuroboLike(drop_ok=[True])

    def stop(*_a, **_k):                                 # the first motion ends the test: only the order matters
        ex.calls.append(("open",))
        raise FirstMotion()

    ex.open_gripper = stop
    rb = backend(ex)
    with pytest.raises(FirstMotion):
        rb.grasp("remote_control_1")
    names = [c[0] for c in ex.calls]
    assert names.index("plan_place") < names.index("open")
    assert rb._preplanned_place is not None and rb._preplanned_place["pp"].ok
